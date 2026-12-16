"""The film, frame by frame: a pastel sea and land, rain as a soft wash, hairline isobars, drifting wind particles,
the lows, and a few quiet words.

Layers, bottom to top: sea gradient and land (with a faint grain), rain, isobars, particles, coast, lows, a soft
veil of the sea colour under the words at the top, then the words. Below them the map runs full bleed. The clock runs evenly over the whole
period; the day's part ("Thursday morning") and the day's strongest gust change only at their own boundaries, with a
short cross-fade, so nothing on screen flickers.
"""

import math
import os
from collections import namedtuple
from datetime import timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import map_coordinates

from .data import LONDON, Fetcher, bracket, decode_val, sample, smooth
from .geo import FILM_BOX, merc
from .gust import daily_gusts
from .lows import low_tracks
from .particles import Flow, wind_px

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "fonts")
GLOOCK, INTER, INTER_B = (os.path.join(FONTS, f) for f in ("Gloock-Regular.ttf", "Inter-Regular.ttf", "Inter-Bold.ttf"))
MS_MPH = 2.23694
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
FADE_FRAMES = 16
WARM_UP = 60

# rain, mm/h: where each of the palette's five colours sits, and how opaque the wash is
RAIN_MM = [0.1, 0.4, 1.2, 3.0, 8.0]
RAIN_A_MM, RAIN_A = [0.05, 0.3, 1.0, 3.0, 8.0], [0.0, 0.26, 0.42, 0.55, 0.66]

# where the words sit (top band and foot), all inside Instagram's safe areas
X0, MAX_W = 60, 860
Y_KICKER, Y_TITLE, Y_DAY, Y_GUST = 236, 262, 384, 446
SLOT_W = 320                            # the open look's timeline: a third of 960 px a day
VEIL_TOP = (420, 560)
ISOBAR_ALPHA, COUNTY_ALPHA = 0.5, 0.45
LABEL_X = (110, 520, 900)               # the columns where isobars carry their value


Word = namedtuple("Word", "xy text font colour alpha slot")
VEILS = {"open": (300, 600, 0.8), "chart": (430, 600, 0.86), "serif": (540, 680, 0.88)}   # from y, to y, strongest


def _font(path, size):
    return ImageFont.truetype(path, int(size))


def part_of_day(t):
    """'Thursday morning': morning 05-12, afternoon 12-17, evening 17-21, night 21-05 (the night of the day it
    starts on)."""
    loc = t.astimezone(LONDON)
    h = loc.hour
    if h < 5:
        return f"{(loc - timedelta(days=1)):%A} night"
    part = "morning" if h < 12 else "afternoon" if h < 17 else "evening" if h < 21 else "night"
    return f"{loc:%A} {part}"


class Film:
    def __init__(self, fc, palette, seconds=18.0, hold=2.0, fps=30, fetch=None, particles=8000, box=FILM_BOX, seed=3,
                 look="open"):
        self.fc, self.p, self.box, self.fps, self.look = fc, palette, box, fps, look
        self.S = int(round(seconds * fps))
        self.n_frames = int(round((seconds + hold) * fps))
        self.fetch = fetch or Fetcher(cache_dir="cache")
        self.W, self.H = box.size
        n = len(fc.days)
        self.title = "The day ahead" if n == 1 else f"The next {WORDS.get(n, str(n))} days"
        self.gusts = daily_gusts(fc, box)
        self.lon2, self.lat2 = box.lonlat_grid(2)
        self.times = [s.valid for s in fc.steps]
        self.wind = [(sample(s.u, s.wind_spec, self.lon2, self.lat2), sample(s.v, s.wind_spec, self.lon2, self.lat2))
                     for s in fc.steps]
        self.mslp = [sample(s.mslp, s.mslp_spec, self.lon2, self.lat2).astype(np.float32) for s in fc.steps]
        self.tracks = low_tracks(fc.steps, fc.centres)
        self.rain_times = [r[0] for r in fc.rain]
        self._rain_cache, self._rain_coords = {}, {}
        self.n_particles, self.seed = particles, seed
        self._flow, self._fk = None, None
        self.labels = [part_of_day(self.time_at(k)) for k in range(self.n_frames)]
        self.days_at = [self.day_index(k) for k in range(self.n_frames)]
        names = [f"{d:%A}" for d in fc.days]
        lab_day = [names.index(l.split(" ")[0]) if l.split(" ")[0] in names else (0 if l.split(" ")[0] not in names and k < self.S // 2 else len(names) - 1)
                   for k, l in enumerate(self.labels)]
        self.slot_seq = [[(self.labels[k], True) if lab_day[k] == s else (names[s], False) for k in range(self.n_frames)]
                         for s in range(len(names))]
        self._base = self._make_base()
        self._coast = self._make_coast()
        self._veil = self._make_veil()
        self._grain = self._make_grain()
        self._chart = self._make_graticule() if look == "chart" else None
        self.f_num = _font(GLOOCK, 60)
        self.f_kicker, self.f_title = _font(INTER, 28), _font(GLOOCK, 96)
        self.f_day, self.f_gust = _font(INTER_B, 44), _font(INTER, 30)
        self.f_credit, self.f_low, self.f_iso = _font(INTER, 20), _font(INTER_B, 24), _font(INTER, 21)

    # ── time ──────────────────────────────────────────────────────────────────────────────────────
    def time_at(self, k):
        if k >= self.S - 1:
            return self.fc.end
        return self.fc.start + (self.fc.end - self.fc.start) * (k / (self.S - 1))

    def day_index(self, k):
        d = self.time_at(k).astimezone(LONDON).date()
        days = self.fc.days
        if d <= days[0]:
            return 0
        return min(len(days) - 1, days.index(d) if d in days else len(days) - 1)

    # ── static layers ─────────────────────────────────────────────────────────────────────────────
    def _make_base(self):
        t = np.linspace(0, 1, self.H)[:, None, None]
        sea = np.array(self.p.sea_top) * (1 - t) + np.array(self.p.sea_bottom) * t
        img = np.broadcast_to(sea, (self.H, self.W, 3)).astype(np.float32).copy()
        cov = self.box.coverage()[..., None]
        grain = np.random.default_rng(7).normal(0, 2.2, (self.H, self.W, 1)).astype(np.float32)
        land = np.array(self.p.land, np.float32)[None, None, :] + grain
        img = img * (1 - cov) + land * cov
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")

    def _make_coast(self):
        a = (self.box.coast_mask() * 0.85 * 255).astype(np.uint8)
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = self.p.coast
        layer[..., 3] = a
        return Image.fromarray(layer)

    def _make_veil(self):
        y = np.arange(self.H, dtype=np.float32)
        y0, y1, top = VEILS[self.look]
        a = 1 - np.clip((y - y0) / (y1 - y0), 0, 1)
        a = a * a * (3 - 2 * a) * top
        t = (y / self.H)[:, None]
        col = np.array(self.p.sea_top) * (1 - t) + np.array(self.p.sea_bottom) * t
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = col[:, None, :]
        layer[..., 3] = (a * 255)[:, None]
        return Image.fromarray(layer)

    def _make_grain(self):
        """A fixed, faint paper grain over the whole picture, words included, so it reads as a print."""
        g = np.random.default_rng(11).normal(0, 1, (self.H, self.W)).astype(np.float32)
        g = np.asarray(Image.fromarray(((g * 40) + 128).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)), np.float32)
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        light = g > 128
        layer[..., :3] = np.where(light[..., None], 255, 0)
        layer[..., 3] = (np.abs(g - 128) * 0.16).clip(0, 255).astype(np.uint8)
        return Image.fromarray(layer)

    def _make_graticule(self):
        """Hairline meridians and parallels every 5 degrees, over the veil too, like a chart."""
        sc = 3
        img = Image.new("L", (self.W * sc, self.H * sc), 0)
        d = ImageDraw.Draw(img)
        lats = np.linspace(40, 70, 301)
        for lon in range(-30, 35, 5):
            xs, ys = self.box.xy(np.full_like(lats, lon), lats)
            d.line(list(zip((xs * sc).tolist(), (ys * sc).tolist())), fill=255, width=sc)
        lons = np.linspace(-35, 35, 301)
        for lat in range(40, 75, 5):
            xs, ys = self.box.xy(lons, np.full_like(lons, lat))
            d.line(list(zip((xs * sc).tolist(), (ys * sc).tolist())), fill=255, width=sc)
        a = np.asarray(img.resize((self.W, self.H), Image.BOX), np.float32) / 255.0
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = self.p.ink
        layer[..., 3] = (a * 0.16 * 255).astype(np.uint8)
        return Image.fromarray(layer)

    # ── rain ──────────────────────────────────────────────────────────────────────────────────────
    def _rain_field(self, i):
        if i not in self._rain_cache:
            if len(self._rain_cache) > 6:
                self._rain_cache.pop(next(iter(self._rain_cache)))
            valid, url, canvas = self.fc.rain[i]
            b = self.fetch.bytes(url)
            if b is None:
                self._rain_cache[i] = None
            else:
                arr = decode_val(b)
                key = (arr.shape, tuple(sorted(canvas.items())))
                if key not in self._rain_coords:
                    hc, wc = arr.shape
                    col = (self.lon2 - canvas["W"]) / (canvas["E"] - canvas["W"]) * wc - 0.5
                    yN, yS = merc(canvas["N"]), merc(canvas["S"])
                    my = np.log(np.tan(np.pi / 4 + np.radians(self.lat2) / 2))
                    row = (yN - my) / (yN - yS) * hc - 0.5
                    self._rain_coords[key] = np.stack([row, col])
                self._rain_cache[i] = map_coordinates(arr, self._rain_coords[key], order=1, cval=0.0).astype(np.float32)
        return self._rain_cache[i]

    def rain_at(self, t):
        if not self.rain_times:
            return None
        i0, i1, a = bracket(self.rain_times, t)
        f0, f1 = self._rain_field(i0), self._rain_field(i1)
        if f0 is None or f1 is None:
            return f0 if f1 is None else f1
        return f0 * (1 - a) + f1 * a

    def rain_layer(self, t):
        rate = self.rain_at(t)
        h2, w2 = self.lon2.shape
        out = np.zeros((h2, w2, 4), np.uint8)
        if rate is not None:
            for i in range(3):
                out[..., i] = np.interp(rate, RAIN_MM, [c[i] for c in self.p.rain])
            out[..., 3] = np.interp(rate, RAIN_A_MM, RAIN_A) * 255
        img = Image.fromarray(out).resize((self.W, self.H), Image.BILINEAR)
        return img.filter(ImageFilter.GaussianBlur(5))

    # ── isobars ───────────────────────────────────────────────────────────────────────────────────
    def _pressure(self, t):
        """hPa at full resolution, eased between the 3-hourly steps; kept for the frame being drawn."""
        if getattr(self, "_p_t", None) != t:
            i0, i1, a = bracket(self.times, t)
            p2 = np.nan_to_num(self.mslp[i0] * (1 - a) + self.mslp[i1] * a, nan=1013.0).astype(np.float32)
            self._p = np.asarray(Image.fromarray(p2).resize((self.W, self.H), Image.BICUBIC), np.float32)
            self._p_t = t
        return self._p

    def isobar_layer(self, t):
        p = self._pressure(t) / 4.0
        frac = p - np.round(p)
        gy, gx = np.gradient(p)
        line = np.clip(1.0 - np.abs(frac) / (np.hypot(gx, gy) * 1.1 + 1e-6), 0, 1)
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = self.p.ink
        layer[..., 3] = (line * ISOBAR_ALPHA * 255).astype(np.uint8)
        return Image.fromarray(layer)

    def isobar_labels(self, t):
        """[(x, y, "1004")]: where each isobar crosses a few fixed columns, over the sea and below the words, so the
        numbers slide smoothly up and down with the pattern instead of jumping about."""
        p = self._pressure(t)
        land = self.box.land_mask()
        out = []
        for x in LABEL_X:
            col = p[:, x]
            lev = np.floor(col / 4.0)
            last = -999
            for y in range(VEIL_TOP[1] + 20, self.H - 30):
                if lev[y] != lev[y - 1] and y - last > 70 and not land[y - 12:y + 13, x - 30:x + 31].any():
                    out.append((x, y, f"{int(max(lev[y], lev[y - 1]) * 4)}"))
                    last = y
        return out

    def county_layer(self):
        if getattr(self, "_counties", None) is None:
            from .geo import _geojson, _polygons
            sc = 3
            img = Image.new("L", (self.W * sc, self.H * sc), 0)
            d = ImageDraw.Draw(img)
            for f in _geojson("uk-counties.geojson")["features"]:
                for poly in _polygons(f["geometry"]):
                    ring = poly[0]
                    xs, ys = self.box.xy([q[0] for q in ring], [q[1] for q in ring])
                    d.line(list(zip((xs * sc).tolist(), (ys * sc).tolist())), fill=255, width=sc)
            a = np.asarray(img.resize((self.W, self.H), Image.BOX), np.float32) / 255.0
            inner = np.asarray(Image.fromarray((self.box.coverage() * 255).astype(np.uint8))
                               .filter(ImageFilter.MinFilter(5)), np.float32) / 255.0
            layer = np.zeros((self.H, self.W, 4), np.uint8)
            layer[..., :3] = self.p.coast
            layer[..., 3] = np.clip(a * 1.6, 0, 1) * inner ** 4 * COUNTY_ALPHA * 255
            self._counties = Image.fromarray(layer)
        return self._counties

    # ── particles ─────────────────────────────────────────────────────────────────────────────────
    def _wind_at(self, t):
        i0, i1, a = bracket(self.times, t)
        u = np.nan_to_num(self.wind[i0][0] * (1 - a) + self.wind[i1][0] * a)
        v = np.nan_to_num(self.wind[i0][1] * (1 - a) + self.wind[i1][1] * a)
        return u, v

    def particle_layer(self, k):
        if self._flow is None or k < self._fk:
            self._flow = Flow((self.W, self.H), n=self.n_particles, seed=self.seed)
            u, v = self._wind_at(self.time_at(0))
            up, vp = wind_px(u, v)
            for _ in range(WARM_UP):
                self._flow.step(up, vp)
            self._fk = 0
        while self._fk < k:
            self._fk += 1
            u, v = self._wind_at(self.time_at(self._fk))
            self._flow.step(*wind_px(u, v))
        u, v = self._wind_at(self.time_at(k))
        return self._flow.draw(np.hypot(u, v) * MS_MPH, self.p.wind)

    def label_layer(self, t):
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for x, y, text in self.isobar_labels(t):
            k = y / self.H
            sea = tuple(int(self.p.sea_top[i] * (1 - k) + self.p.sea_bottom[i] * k) for i in range(3))
            d.text((x, y), text, font=self.f_iso, fill=tuple(self.p.ink) + (190,), anchor="mm",
                   stroke_width=5, stroke_fill=sea + (255,))
        return layer

    # ── lows ──────────────────────────────────────────────────────────────────────────────────────
    def lows_layer(self, t):
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for tr in self.tracks:
            idx = sorted(tr)
            ta, tb = self.times[idx[0]], self.times[idx[-1]]
            if not (ta <= t <= tb):
                continue
            i0, i1, a = bracket(self.times, t)
            c0, c1 = tr.get(i0), tr.get(i1)
            if c0 is None or c1 is None:
                c0 = c1 = c0 or c1
                if c0 is None:
                    continue
            lon, lat = c0["lon"] * (1 - a) + c1["lon"] * a, c0["lat"] * (1 - a) + c1["lat"] * a
            hpa = c0["hPa"] * (1 - a) + c1["hPa"] * a
            fade = smooth((t - ta) / timedelta(hours=4)) * smooth((tb - t) / timedelta(hours=4))
            x, y = (float(v) for v in self.box.xy(lon, lat))
            if not (30 < x < self.W - 30 and VEIL_TOP[1] < y < 1700) or fade <= 0.01:
                continue
            ink = tuple(self.p.ink) + (int(200 * fade),)
            d.ellipse([x - 14, y - 14, x + 14, y + 14], outline=ink, width=3)
            d.text((x + 22, y), f"{hpa:.0f}", font=self.f_low, fill=ink, anchor="lm")
        return layer

    # ── words ─────────────────────────────────────────────────────────────────────────────────────
    def _fade_pair(self, seq, k):
        """(shown, alpha) for a value that changes now and then: after a change the old value fades out over the
        first half of FADE_FRAMES and the new one fades in over the second, so the two never overlap."""
        cur = seq[k]
        j = k
        while j > 0 and seq[j - 1] == cur:
            j -= 1
        if j == 0 or k - j >= FADE_FRAMES:
            return cur, 1.0
        q = (k - j) / FADE_FRAMES
        return (seq[j - 1], smooth(1 - 2 * q)) if q < 0.5 else (cur, smooth(2 * q - 1))

    def _gust_text(self, i):
        g = self.gusts[i]
        what = "Strongest forecast gust" if g.kind == "gust" else "Strongest mean wind"
        return f"{what} {g.mph} mph" + (f", {g.place}" if g.place else "")

    def _fit(self, text, path, size):
        f = _font(path, size)
        while f.getlength(text) > MAX_W and size > 18:
            size -= 1
            f = _font(path, size)
        return f

    def _credit(self):
        return "warmsector.com  ·  ECMWF forecast, CC BY 4.0"

    def _words(self, k):
        """[Word] for frame k. A slot is one place on screen: when its words change, the old fade out first."""
        ink, muted = tuple(self.p.ink), tuple(self.p.muted)
        i, ga = self._fade_pair(self.days_at, k)
        g = self.gusts[i]
        out = []
        if self.look == "open":
            f = self.f_kicker
            out.append(Word(((self.W - f.getlength(self._credit())) / 2, 232), self._credit(), f, muted, 1, "kick"))
            f = _font(GLOOCK, 104)
            out.append(Word(((self.W - f.getlength(self.title)) / 2, 256), self.title, f, ink, 1, "title"))
            for s, seq in enumerate(self.slot_seq):
                (text, bold), a = self._fade_pair(seq, k)
                f = _font(INTER_B if bold else INTER, 27)
                cx = X0 + SLOT_W * (s + 0.5)
                out.append(Word((cx - f.getlength(text) / 2, 384), text, f, ink if bold else muted, a, f"day{s}"))
            num = f"{g.mph} mph"
            what = ("strongest gust" if g.kind == "gust" else "strongest mean wind") + (f", {g.place}" if g.place else "")
            fw = self._fit_w(what, INTER, 24, MAX_W - 40 - self.f_num.getlength(num))
            w = self.f_num.getlength(num) + 20 + fw.getlength(what)
            x = (self.W - w) / 2
            out.append(Word((x, 452), num, self.f_num, ink, ga, "num"))
            out.append(Word((x + self.f_num.getlength(num) + 20, 484), what, fw, muted, ga, "what"))
        elif self.look == "chart":
            out.append(Word((X0, 236), self._credit(), self.f_kicker, muted, 1, "kick"))
            out.append(Word((X0 - 4, 262), self.title, self.f_title, ink, 1, "title"))
            label, a = self._fade_pair(self.labels, k)
            out.append(Word((X0, 398), label, _font(GLOOCK, 50), ink, a, "day"))
            text = f"Gusts to {g.mph} mph" + (f", {g.place}" if g.place else "") if g.kind == "gust" else \
                f"Winds to {g.mph} mph" + (f", {g.place}" if g.place else "")
            out.append(Word((X0, 470), text, self._fit_w(text, INTER, 28, MAX_W), muted, ga, "gust"))
        else:
            words = self.title.split(" ")
            lines = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [self.title]
            out.append(Word((X0, 226), self._credit(), self.f_kicker, muted, 1, "kick"))
            f = _font(GLOOCK, 118)
            for n, line in enumerate(lines):
                out.append(Word((X0 - 6, 256 + 112 * n), line, f, ink, 1, f"title{n}"))
            y = 256 + 112 * len(lines) + 30
            label, a = self._fade_pair(self.labels, k)
            out.append(Word((X0, y), label, _font(GLOOCK, 46), muted, a, "day"))
            text = f"{g.mph} mph " + ("gusts" if g.kind == "gust" else "winds") + (f", {g.place}" if g.place else "")
            out.append(Word((X0, y + 64), text, self._fit_w(text, INTER, 26, MAX_W), muted, ga, "gust"))
        return [w for w in out if w.text]

    def _fit_w(self, text, path, size, width):
        f = _font(path, size)
        while f.getlength(text) > width and size > 16:
            size -= 1
            f = _font(path, size)
        return f

    def timeline_x(self, k):
        """Where 'now' sits on the open look's line: each day a third of it, by London clock time."""
        loc = self.time_at(k).astimezone(LONDON)
        days = self.fc.days
        if loc.date() < days[0]:
            return float(X0)
        if loc.date() > days[-1]:
            return float(X0 + SLOT_W * len(days))
        i = days.index(loc.date())
        frac = (loc.hour * 3600 + loc.minute * 60 + loc.second) / 86400
        return X0 + SLOT_W * (i + frac)

    def text_boxes(self, k):
        d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        return [tuple(int(v) for v in d.textbbox(w.xy, w.text, font=w.font)) for w in self._words(k) if w.alpha > 0]

    def _marks(self, k, img):
        """The open look's timeline and the chart look's rule."""
        d = ImageDraw.Draw(img)
        ink = tuple(self.p.ink)
        if self.look == "open":
            y = 436
            d.line([(X0, y), (X0 + SLOT_W * len(self.fc.days), y)], fill=ink + (60,), width=2)
            for s in range(1, len(self.fc.days)):
                x = X0 + SLOT_W * s
                d.line([(x, y - 7), (x, y + 7)], fill=ink + (70,), width=2)
            x = self.timeline_x(k)
            d.line([(X0, y), (x, y)], fill=ink + (200,), width=3)
            d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=ink + (40,))
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=ink + (255,))
        elif self.look == "chart":
            d.line([(X0, 380), (self.W - X0, 380)], fill=ink + (90,), width=2)

    # ── the frame ─────────────────────────────────────────────────────────────────────────────────
    def frame(self, k):
        t = self.time_at(k)
        img = self._base.copy()
        img.alpha_composite(self.rain_layer(t))
        img.alpha_composite(self.isobar_layer(t))
        img.alpha_composite(self.particle_layer(k))
        img.alpha_composite(self.county_layer())
        img.alpha_composite(self._coast)
        img.alpha_composite(self.label_layer(t))
        img.alpha_composite(self.lows_layer(t))
        img.alpha_composite(self._veil)
        if self._chart is not None:
            img.alpha_composite(self._chart)
        self._marks(k, img)
        for w in self._words(k):
            if w.alpha > 0.01:
                layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
                ImageDraw.Draw(layer).text(w.xy, w.text, font=w.font, fill=w.colour + (int(255 * w.alpha),))
                img.alpha_composite(layer)
        img.alpha_composite(self._grain)
        return img.convert("RGB")

    def cover(self, k):
        """(image, text boxes): frame k's map under a deeper veil with the title large, in two lines, inside the
        middle of the picture that the profile grid shows (y 240 to 1680)."""
        t = self.time_at(k)
        img = self._base.copy()
        img.alpha_composite(self.rain_layer(t))
        img.alpha_composite(self.isobar_layer(t))
        img.alpha_composite(self.particle_layer(k))
        img.alpha_composite(self.county_layer())
        img.alpha_composite(self._coast)
        y = np.arange(self.H, dtype=np.float32)
        a = (1 - np.clip((y - 560) / 200, 0, 1)) * 0.9
        a = a * a * (3 - 2 * a)
        veil = np.array(self._veil).copy()
        veil[..., 3] = (a * 255)[:, None]
        img.alpha_composite(Image.fromarray(veil))
        d = ImageDraw.Draw(img)
        big = _font(GLOOCK, 150)
        words = self.title.split(" ")
        lines = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [self.title]
        items = [((X0, 262), "warmsector.com", self.f_kicker, self.p.muted)]
        items += [((X0 - 6, 300 + 150 * i), line, big, self.p.ink) for i, line in enumerate(lines)]
        boxes = []
        for xy, text, f, colour in items:
            d.text(xy, text, font=f, fill=tuple(colour))
            boxes.append(tuple(int(v) for v in d.textbbox(xy, text, font=f)))
        return img.convert("RGB"), boxes

    def best_frame(self):
        """The frame on the clock's strongest day at its windiest step: the cover and the sheet's moment."""
        best, kbest = -1.0, self.S // 3
        for k in range(0, self.S, 6):
            u, v = self._wind_at(self.time_at(k))
            m = float(np.percentile(np.hypot(u, v), 98))
            if m > best:
                best, kbest = m, k
        return kbest
