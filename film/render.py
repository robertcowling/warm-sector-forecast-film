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
from datetime import datetime, time, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import map_coordinates

from .data import LONDON, Fetcher, bracket, decode_val, ease, sample, smooth
from .geo import FILM_BOX, merc
from .gust import daily_gusts
from .lows import LowPath, low_tracks
from .particles import Flow, soft_blur, wind_px

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "fonts")
GLOOCK, INTER, INTER_B = (os.path.join(FONTS, f) for f in ("Gloock-Regular.ttf", "Inter-Regular.ttf", "Inter-Bold.ttf"))
MS_MPH = 2.23694
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
FADE_FRAMES = 16
WARM_UP = 60

# rain, mm/h: where each of the palette's five colours sits, and how opaque the wash is
RAIN_MM = [0.1, 0.4, 1.2, 3.0, 8.0]
RAIN_A_MM, RAIN_A = [0.02, 0.4, 1.2, 3.0, 8.0], [0.0, 0.40, 0.64, 0.80, 0.90]

# where the words sit (top band and foot), all inside Instagram's safe areas
X0, MAX_W = 60, 860
Y_KICKER, Y_TITLE, Y_DAYS, Y_LINE, Y_NUM = 232, 256, 384, 436, 452
LINE_W = 960                            # the timeline's length, shared equally by the days
VEIL_TOP = (420, 560)
KEY_Y, KEY_W, KEY_GAP = 1832, 320, 100    # the key along the foot (under Instagram's caption, by Rob's choice)
COAST_LIFT = 0.22                       # how much the land is lifted above the wash and rain
WASH_MPH, WASH_A = [6, 15, 25, 35, 50], [0.0, 0.14, 0.24, 0.34, 0.44]
ISOBAR_ALPHA, COUNTY_ALPHA = 0.8, 0.55
LABEL_X = (110, 520, 900)               # the columns where isobars carry their value


Word = namedtuple("Word", "xy text font colour alpha slot")
VEIL = (0, 760, 0.42)                  # the veil under the words: strongest above the first y, gone by the second


def _font(path, size):
    return ImageFont.truetype(path, int(size))


def part_of_day(t):
    """'Thursday morning': early 00-05 ("Early Friday"), morning 05-12, afternoon 12-17, evening 17-21, night 21-24.
    Every label names the calendar day, so it always agrees with the timeline and the day's gust."""
    loc = t.astimezone(LONDON)
    h = loc.hour
    if h < 5:
        return f"Early {loc:%A}"
    part = "morning" if h < 12 else "afternoon" if h < 17 else "evening" if h < 21 else "night"
    return f"{loc:%A} {part}"


class Film:
    def __init__(self, fc, palette, seconds=18.0, hold=2.0, fps=30, fetch=None, particles=9000, box=FILM_BOX, seed=3):
        self.fc, self.p, self.box, self.fps = fc, palette, box, fps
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
        self.paths = [LowPath(tr, self.times) for tr in self.tracks if len(tr) >= 2]
        self.rain_times = [r[0] for r in fc.rain]
        self._rain_cache, self._rain_coords = {}, {}
        self.n_particles, self.seed = particles, seed
        self._flow, self._fk = None, None
        # a lead-in before the first day reads as its start, the closing midnight as the last day's night
        first = datetime.combine(fc.days[0], time(0), LONDON)
        last = datetime.combine(fc.days[-1], time(23, 59), LONDON)
        self.labels = [part_of_day(min(max(self.time_at(k), first), last)) for k in range(self.n_frames)]
        self.days_at = [self.day_index(k) for k in range(self.n_frames)]
        self.slot_w = LINE_W / n
        names = [f"{d:%A}" for d in fc.days]
        self.slot_seq = [[(self.labels[k], True) if self.days_at[k] == s else (names[s], False)
                          for k in range(self.n_frames)] for s in range(n)]
        # the wind lifts the sea towards a silvery tint of the coast colour (brighter where windier); rain keeps the
        # only strong colour, so the two never blur together
        sea, cool = palette.sea_bottom, palette.coast
        mix = lambda a, b, q: tuple(int(a[i] * (1 - q) + b[i] * q) for i in range(3))
        self.wash = list(zip(WASH_MPH, [sea, mix(sea, cool, 0.5), mix(sea, cool, 0.75), cool, mix(cool, (255, 255, 255), 0.4)], WASH_A))
        self._base = self._make_base()
        self._coast = self._make_coast()
        self._veil = self._make_veil()
        self._grain = self._make_grain()
        self.f_num = _font(GLOOCK, 60)
        self.f_kicker, self.f_title = _font(INTER, 28), _font(GLOOCK, 104)
        self.f_credit, self.f_low, self.f_iso = _font(INTER, 20), _font(INTER_B, 28), _font(INTER, 21)
        self.f_lowL = _font(INTER_B, 30)
        self.f_key, self.f_keys = _font(INTER_B, 22), _font(INTER, 18)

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
        """The coast, bright and a touch bold with a soft glow, over a faint lift of the land, so the UK stands
        clear of the weather laid over it."""
        c = Image.fromarray((self.box.coverage() * 255).astype(np.uint8))
        edge = (np.asarray(c.filter(ImageFilter.MaxFilter(5)), np.float32)
                - np.asarray(c.filter(ImageFilter.MinFilter(3)), np.float32)) / 255.0
        bright = tuple(int(v * 0.55 + 255 * 0.45) for v in self.p.coast)
        line = np.zeros((self.H, self.W, 4), np.uint8)
        line[..., :3] = bright
        line[..., 3] = (np.clip(edge, 0, 1) * 255).astype(np.uint8)
        glow = np.asarray(soft_blur(Image.fromarray(line), 6)).copy()
        glow[..., 3] = (glow[..., 3] * 0.55).astype(np.uint8)
        lift = np.zeros((self.H, self.W, 4), np.uint8)
        lift[..., :3] = tuple(int(v * 0.6 + 255 * 0.4) for v in self.p.land)
        lift[..., 3] = (self.box.coverage() * COAST_LIFT * 255).astype(np.uint8)
        out = Image.fromarray(lift)
        out.alpha_composite(Image.fromarray(glow))
        out.alpha_composite(Image.fromarray(line))
        return out

    def _make_veil(self):
        y = np.arange(self.H, dtype=np.float32)
        y0, y1, top = VEIL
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
        ws = ease(self.rain_times, t)
        fields = [(self._rain_field(i), w) for i, w in ws]
        if any(f is None for f, _ in fields):                 # a missing frame: the plain blend of what there is
            i0, i1, a = bracket(self.rain_times, t)
            f0, f1 = self._rain_field(i0), self._rain_field(i1)
            if f0 is None or f1 is None:
                return f0 if f1 is None else f1
            return f0 * (1 - a) + f1 * a
        return np.maximum(sum(f * w for f, w in fields), 0.0)

    def rain_layer(self, t):
        rate = self.rain_at(t)
        h2, w2 = self.lon2.shape
        out = np.zeros((h2, w2, 4), np.uint8)
        if rate is not None:
            for i in range(3):
                out[..., i] = np.interp(rate, RAIN_MM, [c[i] for c in self.p.rain])
            out[..., 3] = np.interp(rate, RAIN_A_MM, RAIN_A) * 255
        img = Image.fromarray(out).resize((self.W, self.H), Image.BILINEAR)
        return soft_blur(img, 4)

    # ── isobars ───────────────────────────────────────────────────────────────────────────────────
    def _pressure(self, t):
        """hPa at full resolution, eased between the 3-hourly steps; kept for the frame being drawn."""
        if getattr(self, "_p_t", None) != t:
            p2 = np.nan_to_num(sum(w * self.mslp[i] for i, w in ease(self.times, t)), nan=1013.0).astype(np.float32)
            self._p = np.asarray(Image.fromarray(p2).resize((self.W, self.H), Image.BICUBIC), np.float32)
            self._p_t = t
        return self._p

    def isobar_layer(self, t):
        p = self._pressure(t) / 4.0
        frac = p - np.round(p)
        gy, gx = np.gradient(p)
        line = np.clip(1.0 - np.abs(frac) / (np.hypot(gx, gy) * 1.7 + 1e-6), 0, 1)
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = self.p.ink
        layer[..., 3] = (line * ISOBAR_ALPHA * 255).astype(np.uint8)
        return Image.fromarray(layer)

    def isobar_labels(self, t):
        """[(x, y, "1004", alpha)]: where each isobar crosses a few fixed columns, so the numbers slide up and down
        with the pattern. A label fades as it nears land, the words, the foot or a neighbour, so none ever pops."""
        p = self._pressure(t)
        if getattr(self, "_sea_dist", None) is None:                # px from the nearest land, for a soft fade
            from scipy.ndimage import distance_transform_edt
            self._sea_dist = distance_transform_edt(self.box.coverage() < 0.05)
        out = []
        y0, y1 = VEIL_TOP[1] + 20, KEY_Y - 90                       # below the words, above the key
        for x in LABEL_X:
            col = p[:, x] / 4.0
            lev = np.floor(col)
            ys = [y for y in range(y0 - 60, y1 + 60) if 0 < y < self.H and lev[y] != lev[y - 1]]
            for n, y in enumerate(ys):
                gap = min([abs(y - q) for q in ys[:n] + ys[n + 1:]] or [999])
                a = (smooth((gap - 45) / 35) * smooth((self._sea_dist[y, x] - 30) / 40)
                     * smooth((y - y0) / 60) * smooth((y1 - y) / 60))
                if a > 0.01:
                    out.append((x, y, f"{int(max(lev[y], lev[y - 1]) * 4)}", a))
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

    def speed_layer(self, t):
        u, v = self._wind_at(t)
        mph = np.asarray(Image.fromarray((np.hypot(u, v) * MS_MPH).astype(np.float32))
                         .resize((self.W, self.H), Image.BICUBIC), np.float32)
        out = np.zeros((self.H, self.W, 4), np.float32)
        stops = [m for m, _, _ in self.wash]
        for i in range(3):
            out[..., i] = np.interp(mph, stops, [c[i] for _, c, _ in self.wash])
        out[..., 3] = np.interp(mph, stops, [a for _, _, a in self.wash]) * 255
        return soft_blur(Image.fromarray(out.clip(0, 255).astype(np.uint8)), 6)

    # ── particles ─────────────────────────────────────────────────────────────────────────────────
    def _wind_at(self, t):
        ws = ease(self.times, t)
        u = np.nan_to_num(sum(w * self.wind[i][0] for i, w in ws))
        v = np.nan_to_num(sum(w * self.wind[i][1] for i, w in ws))
        return u, v

    def particle_layer(self, k):
        if self._flow is None or k < self._fk:
            self._flow = Flow((self.W, self.H), n=self.n_particles, trail=26, life=(90, 160), seed=self.seed)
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
        return self._flow.draw(np.hypot(u, v) * MS_MPH, tuple(self.p.wind[0]))

    def label_layer(self, t):
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for x, y, text, a in self.isobar_labels(t):
            k = y / self.H
            sea = tuple(int(self.p.sea_top[i] * (1 - k) + self.p.sea_bottom[i] * k) for i in range(3))
            d.text((x, y), text, font=self.f_iso, fill=tuple(self.p.ink) + (int(190 * a),), anchor="mm",
                   stroke_width=5, stroke_fill=sea + (int(255 * a),))
        return layer

    # ── lows ──────────────────────────────────────────────────────────────────────────────────────
    def lows_layer(self, t):
        """Each low as Flood Forecast draws it, on its smooth path: the track so far, a ringed L and its pressure."""
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        rose = tuple(self.p.wind[4])
        dark = sum(self.p.sea_top) < sum(self.p.ink)
        for path in self.paths:
            here = path.at(t)
            if here is None:
                continue
            lon, lat, hpa = here
            fade = smooth((t - path.first) / timedelta(hours=4)) * smooth((path.last - t) / timedelta(hours=4))
            if fade <= 0.01:
                continue
            pts = [tuple(float(v) for v in self.box.xy(a, b)) for a, b in path.line(t)]
            if len(pts) > 1:
                d.line(pts, fill=rose + (int(170 * fade),), width=4, joint="curve")
            x, y = (float(v) for v in self.box.xy(lon, lat))
            edge = smooth((x - 30) / 60) * smooth((self.W - 30 - x) / 60) * smooth((y - VEIL_TOP[1]) / 60) * smooth((1700 - y) / 60)
            f = fade * edge
            if f <= 0.01:
                continue
            light = (tuple(self.p.sea_top) if dark else tuple(int(c * 0.3 + 255 * 0.7) for c in self.p.sea_top)) + (int(235 * f),)
            d.ellipse([x - 38, y - 38, x + 38, y + 38], outline=rose + (int(90 * f),), width=2)
            d.ellipse([x - 24, y - 24, x + 24, y + 24], fill=light, outline=rose + (int(255 * f),), width=4)
            d.text((x, y + 1), "L", font=self.f_lowL, fill=rose + (int(255 * f),), anchor="mm")
            d.text((x, y + 44), f"{hpa:.0f} hPa", font=self.f_low, fill=tuple(self.p.ink) + (int(255 * f),),
                   anchor="mt", stroke_width=4, stroke_fill=light)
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

    def _credit(self):
        return "warmsector.com  ·  ECMWF forecast, CC BY 4.0"

    def _words(self, k):
        """[Word] for frame k. A slot is one place on screen: when its words change, the old fade out first."""
        ink, muted = tuple(self.p.ink), tuple(self.p.muted)
        i, ga = self._fade_pair(self.days_at, k)
        g = self.gusts[i]
        out = []
        f = self.f_kicker
        out.append(Word(((self.W - f.getlength(self._credit())) / 2, Y_KICKER), self._credit(), f, muted, 1, "kick"))
        f = self.f_title
        out.append(Word(((self.W - f.getlength(self.title)) / 2, Y_TITLE), self.title, f, ink, 1, "title"))
        for s, seq in enumerate(self.slot_seq):
            (text, bold), a = self._fade_pair(seq, k)
            f = _font(INTER_B if bold else INTER, 27)
            cx = X0 + self.slot_w * (s + 0.5)
            out.append(Word((cx - f.getlength(text) / 2, Y_DAYS), text, f, ink if bold else muted, a, f"day{s}"))
        num = f"{g.mph} mph"
        what = ("strongest gust" if g.kind == "gust" else "strongest mean wind") + (f", {g.place}" if g.place else "")
        fw = self._fit_w(what, INTER, 24, MAX_W - 40 - self.f_num.getlength(num))
        w = self.f_num.getlength(num) + 20 + fw.getlength(what)
        x = (self.W - w) / 2
        out.append(Word((x, Y_NUM), num, self.f_num, ink, ga, "num"))
        out.append(Word((x + self.f_num.getlength(num) + 20, Y_NUM + 32), what, fw, muted, ga, "what"))
        # the key, low down and just clear of Instagram's caption: a bar each for rain and wind, ends named
        kx0 = (self.W - 2 * KEY_W - KEY_GAP) / 2
        for n, (name, lo, hi) in enumerate((("Rain", "light", "heavy"), ("Wind", "calm", "gale"))):
            bx = kx0 + n * (KEY_W + KEY_GAP)
            out.append(Word((bx, KEY_Y - 34), name, self.f_key, ink, 1, f"key{n}"))
            out.append(Word((bx, KEY_Y + 16), lo, self.f_keys, muted, 1, f"key{n}lo"))
            out.append(Word((bx + KEY_W - self.f_keys.getlength(hi), KEY_Y + 16), hi, self.f_keys, muted, 1, f"key{n}hi"))
        return [w for w in out if w.text]

    def _fit_w(self, text, path, size, width):
        f = _font(path, size)
        while f.getlength(text) > width and size > 16:
            size -= 1
            f = _font(path, size)
        return f

    def timeline_x(self, k):
        """Where 'now' sits on the timeline: each day a third of it, by London clock time."""
        loc = self.time_at(k).astimezone(LONDON)
        days = self.fc.days
        if loc.date() < days[0]:
            return float(X0)
        if loc.date() > days[-1]:
            return float(X0 + self.slot_w * len(days))
        i = days.index(loc.date())
        frac = (loc.hour * 3600 + loc.minute * 60 + loc.second) / 86400
        return X0 + self.slot_w * (i + frac)

    def text_boxes(self, k, key=True):
        d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        return [tuple(int(v) for v in d.textbbox(w.xy, w.text, font=w.font)) for w in self._words(k)
                if w.alpha > 0 and (key or not w.slot.startswith("key"))]

    def _key(self, img):
        """The key's bars: rain as its own colour ramp, wind as the silver wash with streaks lengthening along it."""
        if getattr(self, "_key_img", None) is None:
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            kx0 = (self.W - 2 * KEY_W - KEY_GAP) / 2
            H = 10
            t = np.linspace(0, 1, KEY_W)
            bars = np.zeros((H, KEY_W, 4), np.float32)
            mm = 0.1 * (80 ** t)                                         # light to heavy, on a log scale
            for i in range(3):
                bars[..., i] = np.interp(mm, RAIN_MM, [c[i] for c in self.p.rain])
            bars[..., 3] = 255
            rain = Image.fromarray(bars.astype(np.uint8))
            mph = np.interp(t, [0, 1], [WASH_MPH[0], WASH_MPH[-1]])
            wb = np.zeros((H, KEY_W, 4), np.float32)
            for i in range(3):
                wb[..., i] = np.interp(mph, WASH_MPH, [c[i] for _, c, _ in self.wash])
            wb[..., 3] = 255
            wind = Image.fromarray(wb.astype(np.uint8))
            wd = ImageDraw.Draw(wind)
            for x in range(6, KEY_W - 6, 14):                            # streaks, longer as the wind rises
                ln = 2 + 10 * x / KEY_W
                wd.line([(x, H / 2), (x + ln, H / 2)], fill=tuple(self.p.wind[0]) + (int(120 + 120 * x / KEY_W),), width=1)
            mask = Image.new("L", (KEY_W, H), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, KEY_W - 1, H - 1], H // 2, fill=255)
            back = Image.new("L", img.size, 0)                           # a soft dusk behind the whole key
            ImageDraw.Draw(back).rounded_rectangle([kx0 - 40, KEY_Y - 52, kx0 + 2 * KEY_W + KEY_GAP + 40,
                                                    KEY_Y + 46], 40, fill=170)
            back = back.filter(ImageFilter.GaussianBlur(18))
            dusk = Image.new("RGBA", img.size, tuple(self.p.sea_bottom) + (255,))
            dusk.putalpha(back)
            layer.alpha_composite(dusk)
            for n, bar in enumerate((rain, wind)):
                bx = int(kx0 + n * (KEY_W + KEY_GAP))
                bar.putalpha(mask)
                layer.alpha_composite(bar, (bx, KEY_Y))
            self._key_img = layer
        img.alpha_composite(self._key_img)

    def _marks(self, k, img):
        """The timeline: a hairline across the days, ticks between them, filled up to a dot at now; and the key."""
        self._key(img)
        d = ImageDraw.Draw(img)
        ink = tuple(self.p.ink)
        y = Y_LINE
        d.line([(X0, y), (X0 + self.slot_w * len(self.fc.days), y)], fill=ink + (60,), width=2)
        for s in range(1, len(self.fc.days)):
            x = X0 + self.slot_w * s
            d.line([(x, y - 7), (x, y + 7)], fill=ink + (70,), width=2)
        x = self.timeline_x(k)
        d.line([(X0, y), (x, y)], fill=ink + (200,), width=3)
        d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=ink + (40,))
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=ink + (255,))

    # ── the frame ─────────────────────────────────────────────────────────────────────────────────
    def frame(self, k):
        t = self.time_at(k)
        img = self._base.copy()
        img.alpha_composite(self.speed_layer(t))
        img.alpha_composite(self.rain_layer(t))
        img.alpha_composite(self.isobar_layer(t))
        img.alpha_composite(self.particle_layer(k))
        img.alpha_composite(self.county_layer())
        img.alpha_composite(self._coast)
        img.alpha_composite(self.label_layer(t))
        img.alpha_composite(self.lows_layer(t))
        img.alpha_composite(self._veil)
        words = [w for w in self._words(k) if w.alpha > 0.01]
        halo = Image.new("RGBA", img.size, (0, 0, 0, 0))            # a soft glow of sea behind the words
        hd = ImageDraw.Draw(halo)
        dark = sum(self.p.sea_top) < sum(self.p.ink)
        glow = tuple(self.p.sea_top) if dark else tuple(int(c * 0.45 + 255 * 0.55) for c in self.p.sea_top)
        for w in words:
            hd.text(w.xy, w.text, font=w.font, fill=glow + (int(255 * w.alpha),),
                    stroke_width=max(8, w.font.size // 4), stroke_fill=glow + (int(255 * w.alpha),))
        ha = np.asarray(soft_blur(halo, 18)).copy()
        ha[..., 3] = np.minimum(255, ha[..., 3].astype(np.int32) * 17 // 10).astype(np.uint8)
        img.alpha_composite(Image.fromarray(ha))
        self._marks(k, img)
        for w in words:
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
        img.alpha_composite(self.speed_layer(t))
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
