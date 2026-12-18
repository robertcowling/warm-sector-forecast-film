"""The map: a Mercator box the size of the film, land and coast from Natural Earth (Europe) and the ONS county
boundaries (the UK), and a county lookup for the gust figure."""

import json
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, "..", "geo")


def merc(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def unmerc(y):
    return np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


@lru_cache(maxsize=None)
def _geojson(name):
    with open(os.path.join(GEO, name), encoding="utf8") as fh:
        return json.load(fh)


def _polygons(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    return []


class MapBox:
    """A north-up Mercator box filling `size` pixels (width, height), centred on lon_c."""

    def __init__(self, S: float, N: float, lon_c: float, size: tuple):
        self.S, self.N, self.size = S, N, size
        self.yS, self.yN = merc(S), merc(N)
        half = math.degrees((self.yN - self.yS) * size[0] / size[1]) / 2
        self.W, self.E = lon_c - half, lon_c + half

    @classmethod
    def fit(cls, lat_top, y_top, lat_bottom, y_bottom, lon_c, size):
        """The box that puts lat_top at pixel row y_top and lat_bottom at y_bottom."""
        scale = (y_bottom - y_top) / (merc(lat_top) - merc(lat_bottom))
        yN = merc(lat_top) + y_top / scale
        yS = yN - size[1] / scale
        return cls(float(unmerc(yS)), float(unmerc(yN)), lon_c, size)

    def xy(self, lon, lat):
        w, h = self.size
        x = (np.asarray(lon) - self.W) / (self.E - self.W) * w
        my = np.log(np.tan(np.pi / 4 + np.radians(np.asarray(lat, dtype=float)) / 2))
        y = (self.yN - my) / (self.yN - self.yS) * h
        return x, y

    def lonlat_grid(self, step: int = 1):
        w, h = self.size
        xs = (np.arange(0, w, step) + step / 2) / w
        ys = (np.arange(0, h, step) + step / 2) / h
        lon = self.W + xs * (self.E - self.W)
        lat = unmerc(self.yN - ys * (self.yN - self.yS))
        return np.meshgrid(lon, lat)

    def _draw_land(self, scale):
        w, h = self.size
        img = Image.new("L", (w * scale, h * scale), 0)
        d = ImageDraw.Draw(img)
        feats = _geojson("europe.geojson")["features"] + _geojson("uk-counties.geojson")["features"]
        for f in feats:
            for poly in _polygons(f["geometry"]):
                for k, ring in enumerate(poly):
                    xs, ys = self.xy([p[0] for p in ring], [p[1] for p in ring])
                    pts = list(zip((xs * scale).tolist(), (ys * scale).tolist()))
                    if len(pts) > 2:
                        d.polygon(pts, fill=0 if k else 255)
        return img

    @lru_cache(maxsize=4)
    def coverage(self, scale: int = 3):
        """Land coverage 0..1 per pixel, anti-aliased."""
        img = self._draw_land(scale)
        img = img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))      # seal slivers between files
        img = img.resize(self.size, Image.BOX)
        return np.asarray(img, dtype=np.float32) / 255.0

    def land_mask(self, scale: int = 3):
        return self.coverage(scale) > 0.5

    def coast_mask(self):
        """A soft hairline along every coast, 0..1."""
        c = Image.fromarray((self.coverage() * 255).astype(np.uint8))
        edge = np.asarray(c.filter(ImageFilter.MaxFilter(3)), np.float32) - np.asarray(c.filter(ImageFilter.MinFilter(3)), np.float32)
        return np.clip(edge / 255.0, 0, 1)


# The UK from the north coast (Dunnet Head, y ~640, under the words; Orkney runs up under them and Shetland is left
# out so the country is a quarter bigger) to the Lizard (y ~1670), full bleed below, the Atlantic to the west and the
# near continent to the east.
FILM_BOX = MapBox.fit(58.9, 610, 49.95, 1672, -3.0, (1080, 1920))


# ── counties ───────────────────────────────────────────────────────────────────────────────────────

G_W, G_E, G_S, G_N, G_D = -8.8, 2.0, 49.8, 61.0, 0.02       # the county grid: about 2 km


@lru_cache(maxsize=None)
def county_grid():
    """(ids, names, lon, lat): a regular lon/lat grid of county ids (0 = sea), north-up."""
    feats = _geojson("uk-counties.geojson")["features"]
    nx, ny = int(round((G_E - G_W) / G_D)), int(round((G_N - G_S) / G_D))
    img = Image.new("I", (nx, ny), 0)
    d = ImageDraw.Draw(img)
    names = [""]
    for f in feats:
        names.append(f["properties"].get("public_name") or f["properties"]["name"])
        for poly in _polygons(f["geometry"]):
            for k, ring in enumerate(poly):
                pts = [((p[0] - G_W) / G_D, (G_N - p[1]) / G_D) for p in ring]
                if len(pts) > 2:
                    d.polygon(pts, fill=0 if k else len(names) - 1)
    ids = np.asarray(img, dtype=np.int32)
    lon = G_W + (np.arange(nx) + 0.5) * G_D
    lat = G_N - (np.arange(ny) + 0.5) * G_D
    return ids, names, *np.meshgrid(lon, lat)


@lru_cache(maxsize=None)
def _nearest():
    ids = county_grid()[0]
    km = (G_D * 111.2, G_D * 111.2 * math.cos(math.radians(55)))
    dist, (iy, ix) = distance_transform_edt(ids == 0, sampling=km, return_indices=True)
    return dist, iy, ix


def county_at(lon: float, lat: float, within_km: float = 30.0) -> str:
    ids, names, _, _ = county_grid()
    c, r = int((lon - G_W) / G_D), int((G_N - lat) / G_D)
    if not (0 <= r < ids.shape[0] and 0 <= c < ids.shape[1]):
        return ""
    dist, iy, ix = _nearest()
    if dist[r, c] > within_km:
        return ""
    return names[ids[iy[r, c], ix[r, c]]]
