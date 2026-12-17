"""The opening: a camera falling from space onto the UK.

A pinhole camera, north up, at a height P (in earth radii) over a point, looking at a target on the surface. It
starts high over the Atlantic with the whole globe in view and dives, turning, until it sits where it draws the UK
as the film's Mercator map does (its pose fitted to the map once, by least squares), so the cross-fade to the map
does not jump. The land comes from Natural Earth (world, public domain) and, close to, from the map's own files.
Plain numpy: every pixel's ray meets the sphere or misses it.
"""

import json
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import map_coordinates

from .geo import GEO, _polygons

Z = np.array([0.0, 0.0, 1.0])
START = dict(clat=26.0, clon=-22.0, P=4.6, R=430.0, cy=1090.0)     # high over the Atlantic, the globe 860 px across
DETAIL = (-30.0, 20.0, 40.0, 66.0, 100)                            # W, E, S, N, px per degree: the map's own coasts


def unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def _raster(files, box, px):
    """Land 0..255 on a plate carree grid over box (W, E, S, N) at px per degree."""
    W, E, S, N = box
    w, h = int(round((E - W) * px)), int(round((N - S) * px))
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    for name in files:
        with open(os.path.join(GEO, name), encoding="utf8") as fh:
            feats = json.load(fh)["features"]
        for f in feats:
            for poly in _polygons(f["geometry"]):
                for k, ring in enumerate(poly):
                    pts = [((x - W) * px, (N - y) * px) for x, y in ring]
                    if len(pts) > 2:
                        d.polygon(pts, fill=0 if k else 255)
    img = img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))     # seal slivers between files
    levels = []                                       # box-filtered halvings, so a far view samples without aliasing
    while True:
        levels.append((px, np.asarray(img, np.float32) / 255.0))
        if px <= 2 or img.width < 64:
            return levels
        img = img.resize((img.width // 2, img.height // 2), Image.BOX)
        px /= 2


@lru_cache(maxsize=1)
def _world():
    return _raster(["world-land.geojson"], (-180.0, 180.0, -90.0, 90.0), 20)


@lru_cache(maxsize=1)
def _detail():
    W, E, S, N, px = DETAIL
    return _raster(["europe.geojson", "uk-counties.geojson"], (W, E, S, N), px)


@lru_cache(maxsize=1)
def _marble():
    """NASA Blue Marble Next Generation, December, topography and bathymetry (public domain), as brightness 0..1 in
    box-filtered halvings: only its light and shade is used, recoloured into the palette."""
    img = Image.open(os.path.join(GEO, "bluemarble-december.jpg")).convert("L")
    px = img.width / 360.0
    levels = []
    while True:
        levels.append((px, np.asarray(img, np.float32) / 255.0))
        if img.width < 300:
            return levels
        img = img.resize((img.width // 2, img.height // 2), Image.BOX)
        px /= 2


def _pick(levels, want):
    """The two levels either side of `want` px per degree and the blend between them (finest first)."""
    for i in range(len(levels) - 1):
        hi, lo = levels[i][0], levels[i + 1][0]
        if want >= lo:
            w = min(1.0, max(0.0, math.log(want / lo) / math.log(hi / lo)))
            return levels[i], levels[i + 1], w
    return levels[-1], levels[-1], 1.0


class Globe:
    def __init__(self, palette, box):
        self.p, self.box = palette, box
        self.W, self.H = box.size
        self.cx = self.W / 2
        self.end = _fit(box)

    # ── the camera ─────────────────────────────────────────────────────────────────────────────────
    def pose(self, s):
        """(camera position, forward, right, up, focal px, cy) at s in 0..1 of the dive."""
        return _frame(self._q(s))

    def _q(self, s):
        e = ease(s)
        q0 = dict(clat=START["clat"], clon=START["clon"], lP=math.log(START["P"]),
                  lf=math.log(START["R"] * math.sqrt(START["P"] ** 2 - 1)),
                  tlat=START["clat"], tlon=START["clon"], cy=START["cy"])
        q1 = self.end
        lerp = lambda k, w: q0[k] + (q1[k] - q0[k]) * w
        turn = ease(min(1.0, s / 0.8))                    # the globe turns first, the camera falls through the end
        fall = e ** 1.6
        q = dict(clat=lerp("clat", turn), clon=lerp("clon", turn), tlat=lerp("tlat", turn), tlon=lerp("tlon", turn),
                 lP=lerp("lP", fall), lf=lerp("lf", fall), cy=lerp("cy", e))
        return q

    def project(self, lon, lat, s):
        C, F, R, U, f, cy = self.pose(s)
        d = unit(lat, lon) - C
        return float(self.cx + f * d @ R / (d @ F)), float(cy - f * d @ U / (d @ F))

    def view(self, s):
        """Per pixel: lat, lon (nan off the globe), land coverage, the cosine of the view at the surface (for the
        rim), and the atmosphere's glow just off the limb."""
        C, F, R, U, f, cy = self.pose(s)
        xs = (np.arange(self.W, dtype=np.float32) + 0.5 - self.cx) / f
        ys = -(np.arange(self.H, dtype=np.float32) + 0.5 - cy) / f
        u, v = np.meshgrid(xs, ys)
        d = F[None, None, :] + u[..., None] * R[None, None, :] + v[..., None] * U[None, None, :]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        b = d @ C
        c = C @ C - 1.0
        disc = b * b - c
        hit = disc >= 0
        t = -b - np.sqrt(np.where(hit, disc, 0.0))
        pnt = C[None, None, :] + t[..., None] * d
        lat = np.degrees(np.arcsin(np.clip(pnt[..., 2], -1, 1)))
        lon = np.degrees(np.arctan2(pnt[..., 1], pnt[..., 0]))
        lat = np.where(hit, lat, np.nan).astype(np.float32)
        lon = np.where(hit, lon, np.nan).astype(np.float32)
        mu = np.where(hit, -(pnt * d).sum(-1), 0.0).astype(np.float32)          # 1 straight down, 0 at the limb
        miss = np.sqrt(np.maximum(c + 1 - b * b, 0))                             # how close a missing ray passes
        glow = np.where(hit, 0.0, np.clip(1 - (miss - 1) / 0.07, 0, 1) ** 2.2).astype(np.float32)
        T = unit(*self.target(s))
        scale = f * math.radians(1.0) / float(np.linalg.norm(T - C))      # screen px per degree near the target
        return lat, lon, self._land(lat, lon, hit, scale * 1.4), mu, glow, hit

    def relief(self, lat, lon, s):
        """Blue Marble's brightness at lat/lon (0 off the globe), sampled at the screen's scale."""
        C, F, R, U, f, cy = self.pose(s)
        T = unit(*self.target(s))
        want = f * math.radians(1.0) / float(np.linalg.norm(T - C)) * 1.4
        (pa, a), (pb, b), w = _pick(_marble(), want)
        la, lo = np.nan_to_num(lat), np.nan_to_num(lon)
        look = lambda px, arr: map_coordinates(arr, [(90 - la) * px - 0.5, (lo + 180) * px - 0.5], order=1,
                                                mode="grid-wrap")
        return (look(pa, a) * w + look(pb, b) * (1 - w)).astype(np.float32)

    def target(self, s):
        q = self._q(s)
        return q["tlat"], q["tlon"]

    def _land(self, lat, lon, hit, want):
        la, lo = np.nan_to_num(lat), np.nan_to_num(lon)

        def look(levels, rc):
            (pa, a), (pb, b), w = _pick(levels, want)
            ra, rb = rc(pa, a), rc(pb, b)
            return ra * w + rb * (1 - w)

        world = look(_world(), lambda px, a: map_coordinates(
            a, [(90 - la) * px - 0.5, (lo + 180) * px - 0.5], order=1, mode="grid-wrap"))
        W, E, S, N, _ = DETAIL
        det = look(_detail(), lambda px, a: map_coordinates(a, [(N - la) * px - 0.5, (lo - W) * px - 0.5], order=1, cval=0.0))
        inner = np.clip(np.minimum.reduce([lo - W, E - lo, la - S, N - la]) / 1.5, 0, 1)
        return np.where(hit, world * (1 - inner) + det * inner, 0.0).astype(np.float32)


def _frame(q):
    C = math.exp(q["lP"]) * unit(q["clat"], q["clon"])
    F = unit(q["tlat"], q["tlon"]) - C
    F /= np.linalg.norm(F)
    R = np.cross(F, Z)
    R /= np.linalg.norm(R)
    U = np.cross(R, F)
    return C, F, R, U, math.exp(q["lf"]), q["cy"]


@lru_cache(maxsize=4)
def _fit(box):
    """The camera that draws the map's UK where the map has it (least squares over a grid of places)."""
    from scipy.optimize import least_squares
    lons, lats = np.meshgrid(np.linspace(-7.5, 1.5, 7), np.linspace(50.2, 60.4, 8))
    world = unit(lats.ravel(), lons.ravel())
    mx, my = box.xy(lons.ravel(), lats.ravel())
    cx = box.size[0] / 2

    def res(v):
        q = dict(clat=v[0], clon=v[1], lP=v[2], lf=v[3], tlat=v[4], tlon=v[5], cy=box.size[1] / 2)
        C, F, R, U, f, cy = _frame(q)
        d = world - C
        x = cx + f * (d @ R) / (d @ F)
        y = cy - f * (d @ U) / (d @ F)
        return np.concatenate([x - mx, y - my])

    lon_c = (box.W + box.E) / 2
    v0 = [62.0, lon_c, math.log(1.5), math.log(4000.0), 55.4, lon_c]
    r = least_squares(res, v0, x_scale=[1, 1, 0.1, 0.1, 1, 1])
    v = r.x
    return dict(clat=v[0], clon=v[1], lP=v[2], lf=v[3], tlat=v[4], tlon=v[5], cy=box.size[1] / 2)
