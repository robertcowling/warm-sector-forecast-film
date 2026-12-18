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
from .globe import Globe, ease as ease5
from .gust import daily_gusts
from .lows import LowPath, low_tracks
from .sat import Satellite
from .story import CITIES, RainStats, city_windows, day_captions, shop_captions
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
RAIN_A_MM, RAIN_A = [0.02, 0.4, 1.2, 3.0, 8.0], [0.0, 0.50, 0.72, 0.86, 0.94]

# where the words sit (top band and foot), all inside Instagram's safe areas
X0, MAX_W = 60, 860
Y_KICKER, Y_TITLE, Y_DAYS, Y_LINE, Y_NUM = 232, 256, 384, 436, 452
LINE_W = 960                            # the timeline's length, shared equally by the days
VEIL_TOP = (420, 560)
KEY_Y, KEY_W, KEY_GAP = 1832, 320, 100    # the key along the foot (under Instagram's caption, by Rob's choice)
INTRO, XF = 3.6, 18                      # the globe opening (s), and the frames it shares with the map
COAST_LIFT = 0.10                       # how much the land is lifted above the wash and rain
WASH_MPH, WASH_A = [6, 15, 25, 35, 50], [0.0, 0.10, 0.18, 0.26, 0.34]
ISOBAR_ALPHA, COUNTY_ALPHA = 0.8, 0.55
LABEL_X = (110, 520, 900)               # the columns where isobars carry their value
SIGN_AT, DIM_AT, DIM_FULL = 4.0, 5.3, 0.7   # into the close (s): the sign-off arrives, the map dims (to this much)
Y_SIGN = 1628                           # the sign-off's first line
KEY_BAND_W = 600                        # the close's banded key
Y_CAP = 1712                            # the day's caption, just above the key (below Instagram's line, Rob's choice)
END, END_XF = 7.5, 30                   # the closing map of the period's total rain (s), and its cross-fade (frames)
TOTAL_BANDS = [0, 5, 10, 20, 30, 50]    # the close: each county's average total, mm, in these bands (50 and over)
PLACES = [("Aberdeen", -2.10, 57.15), ("Inverness", -4.22, 57.48), ("Edinburgh", -3.19, 55.95),
          ("Glasgow", -4.25, 55.86), ("Newcastle", -1.61, 54.97), ("Belfast", -5.93, 54.60),
          ("Manchester", -2.24, 53.48), ("Birmingham", -1.90, 52.48), ("Norwich", 1.30, 52.63),
          ("Cardiff", -3.18, 51.48), ("London", -0.13, 51.51), ("Plymouth", -4.14, 50.37)]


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
    def __init__(self, fc, palette, seconds=24.0, hold=END, fps=30, fetch=None, particles=9000, box=FILM_BOX, seed=3,
                 satellite=True, marble=True, made=None, shopping=False):
        self.fc, self.p, self.box, self.fps = fc, palette, box, fps
        self.light = sum(palette.sea_top) > sum(palette.ink)          # a paper colourway, not a night one
        self.shopping = shopping                                      # the last-Christmas-shopping-weekend film
        self.S = int(round(seconds * fps))
        self.n_frames = int(round((seconds + hold) * fps))
        self.fetch = fetch or Fetcher(cache_dir="cache")
        self.W, self.H = box.size
        n = len(fc.days)
        self.title = ("Last Christmas shopping weekend" if shopping else
                      "Your weekend forecast" if fc.weekend else
                      "The day ahead" if n == 1 else f"The next {WORDS.get(n, str(n))} days")
        self.gusts = daily_gusts(fc, box)
        self.lon2, self.lat2 = box.lonlat_grid(2)
        self.times = [s.valid for s in fc.steps]
        self.wind = [(sample(s.u, s.wind_spec, self.lon2, self.lat2), sample(s.v, s.wind_spec, self.lon2, self.lat2))
                     for s in fc.steps]
        hourly = fc.pressure or fc.steps                     # hourly pressure where the bucket has it
        self.p_times = [s.valid for s in hourly]
        self.mslp = [sample(s.mslp, s.mslp_spec, self.lon2, self.lat2).astype(np.float32) for s in hourly]
        self.tracks = low_tracks(hourly, fc.centres)
        self.paths = [LowPath(tr, self.p_times) for tr in self.tracks if len(tr) >= 2]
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
        wash_a = [a * 0.5 for a in WASH_A] if self.light else WASH_A
        self.wash = list(zip(WASH_MPH, [sea, mix(sea, cool, 0.45), mix(sea, cool, 0.65), mix(sea, cool, 0.85), cool], wash_a))
        self.globe = Globe(palette, box)
        self.marble = marble
        made = made or min(fc.start - timedelta(hours=1), datetime.now(fc.start.tzinfo))   # when the film is made
        self.sat = Satellite(self.fetch, made) if satellite else None
        self.n_intro = int(round(INTRO * fps))
        self.xf = XF
        self.lead = self.n_intro - XF                     # video frames before map frame 0
        self.n_video = self.lead + self.n_frames
        self._base = self._make_base()
        self._coast = self._make_coast()
        self._veil = self._make_veil()
        self._grain = self._make_grain()
        self.f_num = _font(GLOOCK, 60)
        self.f_kicker = _font(INTER, 28)
        self.f_title = self._fit_w(self.title, GLOOCK, 104, 990)          # the frame's width, less a margin
        self.f_credit, self.f_low, self.f_iso = _font(INTER, 20), _font(INTER_B, 28), _font(INTER, 21)
        self.f_lowL = _font(INTER_B, 30)
        self.f_key, self.f_keys = _font(INTER_B, 22), _font(INTER, 18)
        self.f_cap, self.f_place = _font(GLOOCK, 40), _font(INTER, 22)
        self._stats = None

    # ── the story: captions and the total ─────────────────────────────────────────────────────────
    def stats(self):
        """Hourly rain over land and the period's total (fetched once, only by a runner that needs it)."""
        if self._stats is None:
            self._stats = RainStats(self.fc, self.fetch, self.lon2, self.lat2)
        return self._stats

    def captions(self):
        if getattr(self, "_caps", None) is None:
            if self.shopping:
                self._caps, self._spoken = shop_captions(self.stats(), self.gusts, self.paths, self.fc.days)
            else:
                self._caps, self._spoken = day_captions(self.stats(), self.gusts, self.paths, self.fc.days), []
        return self._caps

    def spoken(self):
        """The sentence the voice reads for each day (shopping film)."""
        self.captions()
        return self._spoken

    def end_q(self, k):
        """0 through the forecast, rising to 1 as the closing total map takes over."""
        return smooth((k - self.S) / END_XF) if k >= self.S else 0.0

    def end_out(self, k):
        """The forecast's own words leave over the first half of the close's cross-fade..."""
        return smooth(2 * (k - self.S) / END_XF) if k >= self.S else 0.0

    def sign_q(self, k):
        """The sign-off's arrival, SIGN_AT seconds into the close."""
        return smooth((k - self.S - SIGN_AT * self.fps) / 24) if k >= self.S else 0.0

    def dim_q(self, k):
        """The map's gentle fade under the sign-off, from DIM_AT to the end."""
        k0 = self.S + DIM_AT * self.fps
        return smooth((k - k0) / max(1, self.n_frames - 1 - k0)) if k >= k0 else 0.0

    def end_fade(self, k):
        """Everything but the sign-off and the name leaves over the last half second."""
        return smooth((k - (self.n_frames - 16)) / 15)

    def end_in(self, k):
        """...and the close's words arrive over the second, so the two never overlap."""
        return smooth(2 * (k - self.S) / END_XF - 1) if k >= self.S else 0.0

    def band_colours(self):
        """A colour per band: the palette's rain ramp stretched over the six, the driest a pale tint of the land."""
        if self.light:                                  # dry to wet along "When the rain arrived"'s sunrise-to-blue
            return [(238, 234, 224), (255, 224, 142), (252, 178, 112), (234, 118, 132), (178, 108, 188), (92, 118, 212)]
        land, r = np.array(self.p.land, float), [np.array(c, float) for c in self.p.rain]
        lum = lambda c: float(c @ [0.2126, 0.7152, 0.0722])
        hues = [land, r[0], r[1], r[2], r[3], r[4]]
        L0 = lum(land)
        target = [L0, L0 + 25, L0 + 60, L0 + 95, L0 + 130, 238]                # a clear step brighter each band
        out = []
        for c, L in zip(hues, target):
            c = c * (0.55 if c is not land else 1.0) + c.mean() * (0.45 if c is not land else 0.0) if False else c
            sat = c - c.mean()
            base = c.mean() + sat * 1.35                                       # a little richer than the rain
            cur = lum(np.clip(base, 0, 255))
            col = base + (L - cur)
            out.append(tuple(int(v) for v in np.clip(col, 0, 255)))
        return out

    def total_layer(self):
        """Each county filled with its band of average rain over the period; the sea left quiet."""
        if getattr(self, "_total_img", None) is None:
            from .geo import _geojson, _polygons
            tot = self.stats().county_totals()
            cols = self.band_colours()
            sc = 2
            img = Image.new("RGBA", (self.W * sc, self.H * sc), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            for n, f in enumerate(_geojson("uk-counties.geojson")["features"], start=1):
                if n not in tot:
                    continue
                band = int(np.searchsorted(TOTAL_BANDS, tot[n], side="right")) - 1
                fill = cols[max(0, band)] + (235,)
                for poly in _polygons(f["geometry"]):
                    xs, ys = self.box.xy([q[0] for q in poly[0]], [q[1] for q in poly[0]])
                    d.polygon(list(zip((xs * sc).tolist(), (ys * sc).tolist())), fill=fill)
            self._total_img = img.resize((self.W, self.H), Image.LANCZOS)
        return self._total_img

    LABEL_DRY, LABEL_WET = (70, 140, 104), (206, 84, 88)

    def place_layer(self, day=None):
        """Towns and cities: a small dot and the name, haloed in the sea colour. In the shopping film, each big
        city also carries its driest three hours of that day ('London 11-2'), 'dry' or 'wet'."""
        cache = getattr(self, "_places", None)
        if cache is None:
            cache = self._places = {}
        if day not in cache:
            layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            ink, halo = tuple(self.p.ink), tuple(self.p.sea_bottom)
            if self.shopping:
                places = list(CITIES)
                wins = city_windows(self.stats(), day) if day is not None else None
            else:
                places = [(n, lo, la, "L" if n in ("Belfast", "Glasgow", "Inverness", "Plymouth", "Cardiff") else "R")
                          for n, lo, la in PLACES]
                wins = None
            f_win = _font(INTER_B, 22)
            for i, (name, lon, lat, side) in enumerate(places):
                x, y = (float(v) for v in self.box.xy(lon, lat))
                d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=ink + (235,), outline=halo + (255,), width=2)
                label, kind = (wins[i][0], wins[i][2]) if wins else ("", "none")
                col = (self.LABEL_DRY if kind == "dry" else self.LABEL_WET if kind == "wet" else tuple(self.p.wind[2]))
                wn = self.f_place.getlength(name)
                ww = f_win.getlength(label) if label else 0
                total = wn + (10 + ww if label else 0)
                x0 = x - 12 - total if side == "L" else x + 12
                d.text((x0, y), name, font=self.f_place, fill=ink + (230,), anchor="lm", stroke_width=3,
                       stroke_fill=halo + (210,))
                if label:
                    d.text((x0 + wn + 10, y), label, font=f_win, fill=col + (255,), anchor="lm", stroke_width=3,
                           stroke_fill=halo + (210,))
            cache[day] = layer
        return cache[day]

    # ── time ──────────────────────────────────────────────────────────────────────────────────────
    def time_at(self, k):
        if k >= self.S - 1:
            return self.fc.end
        return self.fc.start + (self.fc.end - self.fc.start) * (k / (self.S - 1))

    def day_start(self, i):
        """The first map frame of day i (its caption's arrival)."""
        return next((k for k in range(self.n_frames) if self.days_at[k] == i), 0)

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

    def _make_coast(self, cov=None, bold=1.0):
        """The coast, bright and a touch bold with a soft glow, over a faint lift of the land, so the UK stands
        clear of the weather laid over it. `cov` is a land coverage in screen space (the map's, or the globe's)."""
        cov = self.box.coverage() if cov is None else cov
        c = Image.fromarray((cov * 255).astype(np.uint8))
        thin = (np.asarray(c.filter(ImageFilter.MaxFilter(3)), np.float32) - np.asarray(c, np.float32)) / 255.0
        edge = thin if (bold <= 0 or self.light) else (np.asarray(c.filter(ImageFilter.MaxFilter(5)), np.float32)
                                       - np.asarray(c.filter(ImageFilter.MinFilter(3)), np.float32)) / 255.0
        if 0 < bold < 1:                                    # from a fine line far out to the map's bold one
            edge = thin * (1 - bold) + edge * bold
        bright = tuple(self.p.coast) if self.light else tuple(int(v * 0.55 + 255 * 0.45) for v in self.p.coast)
        line = np.zeros((self.H, self.W, 4), np.uint8)
        line[..., :3] = bright
        line[..., 3] = (np.clip(edge, 0, 1) * 255).astype(np.uint8)
        glow = np.asarray(soft_blur(Image.fromarray(line), 6)).copy()
        if self.light:
            glow[..., :3] = 255                                 # a pale halo round the dark coast
        glow[..., 3] = (glow[..., 3] * (0.9 if self.light else 0.55)).astype(np.uint8)
        lift = np.zeros((self.H, self.W, 4), np.uint8)
        lift[..., :3] = tuple(int(v * 0.6 + 255 * 0.4) for v in self.p.land)
        lift[..., 3] = (cov * COAST_LIFT * 255).astype(np.uint8)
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
        out = self._rain_rgba(rate) if rate is not None else np.zeros((h2, w2, 4), np.uint8)
        img = Image.fromarray(out).resize((self.W, self.H), Image.BILINEAR)
        return soft_blur(img, 4)

    def _rain_rgba(self, rate, fade=None):
        out = np.zeros(rate.shape + (4,), np.uint8)
        for i in range(3):
            out[..., i] = np.interp(rate, RAIN_MM, [c[i] for c in self.p.rain])
        a = np.interp(rate, *self._rain_alpha())
        out[..., 3] = (a * (1 if fade is None else fade)) * 255
        return out

    def _rain_alpha(self):
        """(mm/h stops, opacity): the paper colourways keep drizzle faint so the sea stays clean, and let rain
        read in strong colour from about half a millimetre."""
        if self.light:
            return [0.05, 0.3, 1.0, 3.0, 8.0], [0.0, 0.5, 0.78, 0.92, 0.98]
        return RAIN_A_MM, RAIN_A

    # ── isobars ───────────────────────────────────────────────────────────────────────────────────
    def _pressure(self, t):
        """hPa at full resolution, eased between the 3-hourly steps; kept for the frame being drawn."""
        if getattr(self, "_p_t", None) != t:
            p2 = np.nan_to_num(sum(w * self.mslp[i] for i, w in ease(self.p_times, t)), nan=1013.0).astype(np.float32)
            self._p = np.asarray(Image.fromarray(p2).resize((self.W, self.H), Image.BICUBIC), np.float32)
            self._p_t = t
        return self._p

    def isobar_layer(self, t):
        return self._isobars(self._pressure(t))

    def _isobars(self, hpa, fade=1.0):
        p = hpa / 4.0
        frac = p - np.round(p)
        gy, gx = np.gradient(p)
        line = np.clip(1.0 - np.abs(frac) / (np.hypot(gx, gy) * 1.7 + 1e-6), 0, 1)
        layer = np.zeros((self.H, self.W, 4), np.uint8)
        layer[..., :3] = self.p.ink
        layer[..., 3] = (line * ISOBAR_ALPHA * (0.6 if self.light else 1.0) * fade * 255).astype(np.uint8)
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
        return self._flow.draw(np.hypot(u, v) * MS_MPH, tuple(self.p.wind[0]), alpha=1.0 if self.light else 0.8)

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
        return "ECMWF forecast, CC BY 4.0"

    def _corner(self, text, alpha):
        """The data's credit, small in the bottom right corner (Rob's choice, under Instagram's buttons)."""
        f = self.f_credit
        return Word((self.W - 28 - f.getlength(text), self.H - 46), text, f, tuple(self.p.muted), alpha * 0.85, "credit")

    def _globe_credit(self):
        """The kicker over the globe: the satellite's credit while its clouds are shown."""
        if self.sat is not None and self.sat.frames():
            return "Meteosat imagery, EUMETSAT"
        return self._credit()

    def _words(self, k):
        """[Word] for frame k. A slot is one place on screen: when its words change, the old fade out first."""
        ink, muted = tuple(self.p.ink), tuple(self.p.muted)
        i, ga = self._fade_pair(self.days_at, k)
        g = self.gusts[i]
        out = []
        f = self.f_kicker
        out.append(Word(((self.W - f.getlength("warmsector.com")) / 2, Y_KICKER), "warmsector.com", f, muted, 1, "kick"))
        out.append(self._corner(self._credit(), 1 - self.end_fade(k)))
        f = self.f_title
        out.append(Word(((self.W - f.getlength(self.title)) / 2, Y_TITLE), self.title, f, ink, 1, "title"))
        for s, seq in enumerate(self.slot_seq):
            (text, bold), a = self._fade_pair(seq, k)
            f = _font(INTER_B if bold else INTER, 27)
            cx = X0 + self.slot_w * (s + 0.5)
            out.append(Word((cx - f.getlength(text) / 2, Y_DAYS), text, f, ink if bold else muted,
                            a * (1 - self.end_out(k)), f"day{s}"))
        num = f"{g.mph} mph"
        what = ("strongest gust" if g.kind == "gust" else "strongest mean wind") + (f", {g.place}" if g.place else "")
        fw = self._fit_w(what, INTER, 24, MAX_W - 40 - self.f_num.getlength(num))
        w = self.f_num.getlength(num) + 20 + fw.getlength(what)
        x = (self.W - w) / 2
        q, qi = self.end_out(k), self.end_in(k)
        out.append(Word((x, Y_NUM), num, self.f_num, ink, ga * (1 - q), "num"))
        out.append(Word((x + self.f_num.getlength(num) + 20, Y_NUM + 32), what, fw, muted, ga * (1 - q), "what"))
        if self.fc.rain:                       # the day's caption, just above the key
            cap, ca = self._fade_pair([self.captions()[d] for d in self.days_at], k)
            fc_ = self._fit_w(cap, GLOOCK, 40, 820)
            out.append(Word(((self.W - fc_.getlength(cap)) / 2, Y_CAP), cap, fc_, ink, ca * (1 - q), "cap"))
        sq = self.sign_q(k)
        if sq > 0:                             # the sign-off
            lines = ((["Whatever the weather does,", "happy Christmas shopping"] if self.shopping else ["Whatever the weather does,", "have a brilliant weekend"]) if self.fc.weekend else
                     ["Whatever the weather does,", "have a brilliant few days"])
            f = _font(GLOOCK, 56)
            for j, line in enumerate(lines):
                out.append(Word(((self.W - f.getlength(line)) / 2, Y_SIGN + j * 66), line, f, ink, sq, f"sign{j}"))
        if qi > 0:                             # the close: the period's rain added up
            mm, place = self.stats().wettest()
            head = "Rain, all weekend" if self.fc.weekend else "Rain, all told"
            f = _font(INTER_B, 30)
            out.append(Word(((self.W - f.getlength(head)) / 2, Y_DAYS - 6), head, f, ink, qi, "endhead"))
            num, what = f"{mm} mm", "wettest county" + (f", {place}" if place else "")
            fw = self._fit_w(what, INTER, 24, MAX_W - 40 - self.f_num.getlength(num))
            w = self.f_num.getlength(num) + 20 + fw.getlength(what)
            x = (self.W - w) / 2
            out.append(Word((x, Y_NUM), num, self.f_num, ink, qi, "endnum"))
            out.append(Word((x + self.f_num.getlength(num) + 20, Y_NUM + 32), what, fw, muted, qi, "endwhat"))
        # the key, low down and just clear of Instagram's caption: a bar each for rain and wind, ends named
        kx0 = (self.W - 2 * KEY_W - KEY_GAP) / 2
        keys = [(0, "key0", "Rain", "light", "heavy", 1 - q), (1, "key1", "Wind", "calm", "gale", 1 - q)]
        if qi > 0:                             # the close's key: the bands, named under their edges
            bx = (self.W - KEY_BAND_W) / 2
            name = "Rain over the weekend, county average" if self.fc.weekend else "Rain, county average"
            out.append(Word((bx, KEY_Y - 34), name, self.f_key, ink, qi, "keyT"))
            seg = KEY_BAND_W / len(TOTAL_BANDS)
            for j, mm in enumerate(TOTAL_BANDS[1:], start=1):
                t = f"{mm}"
                out.append(Word((bx + seg * j - self.f_keys.getlength(t) / 2, KEY_Y + 16), t, self.f_keys, muted, qi,
                                f"keyT{j}"))
            out.append(Word((bx + KEY_BAND_W - self.f_keys.getlength("mm"), KEY_Y + 16), "mm", self.f_keys, muted, qi,
                            "keyTmm"))
        for n, tag, name, lo, hi, a in keys:
            bx = kx0 + n * (KEY_W + KEY_GAP)
            out.append(Word((bx, KEY_Y - 34), name, self.f_key, ink, a, tag))
            out.append(Word((bx, KEY_Y + 16), lo, self.f_keys, muted, a, tag + "lo"))
            out.append(Word((bx + KEY_W - self.f_keys.getlength(hi), KEY_Y + 16), hi, self.f_keys, muted, a, tag + "hi"))
        e = self.end_fade(k)
        if e > 0:
            out = [w if w.slot.startswith(("sign", "kick")) else w._replace(alpha=w.alpha * (1 - e)) for w in out]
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
                if w.alpha > 0 and (key or not w.slot.startswith(("key", "cap", "credit", "sign")))]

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
            self._key_rain = Image.new("RGBA", img.size, (0, 0, 0, 0))   # the close: the bands, side by side
            self._key_rain.alpha_composite(dusk)
            bd = ImageDraw.Draw(self._key_rain)
            bx, seg = (self.W - KEY_BAND_W) / 2, KEY_BAND_W / len(TOTAL_BANDS)
            for j, c in enumerate(self.band_colours()):
                bd.rounded_rectangle([bx + seg * j + 2, KEY_Y - 2, bx + seg * (j + 1) - 2, KEY_Y + H + 2], 4,
                                     fill=c + (255,))
        q, e = getattr(self, "_q", 0.0), getattr(self, "_e", 0.0)
        key = self._key_img if q <= 0 else Image.blend(self._key_img, self._key_rain, q)
        if e > 0:                                                        # gone with the last half second
            key = Image.blend(key, Image.new("RGBA", key.size, (0, 0, 0, 0)), e)
        img.alpha_composite(key)

    def _marks(self, k, img):
        """The timeline: a hairline across the days, ticks between them, filled up to a dot at now; and the key."""
        self._q, self._e = self.end_q(k), self.end_fade(k)
        self._key(img)
        ink = tuple(self.p.ink)
        y = Y_LINE
        a = 1 - self.end_out(k)
        if a <= 0.01:
            return
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        x1 = X0 + self.slot_w * len(self.fc.days)
        d.rounded_rectangle([X0, y - 4, x1, y + 4], 4, fill=ink + (70,))
        for s in range(1, len(self.fc.days)):
            x = X0 + self.slot_w * s
            d.line([(x, y - 11), (x, y + 11)], fill=ink + (90,), width=3)
        x = self.timeline_x(k)
        d.rounded_rectangle([X0, y - 4, max(X0 + 8, x), y + 4], 4, fill=ink + (225,))
        d.ellipse([x - 17, y - 17, x + 17, y + 17], fill=ink + (45,))
        d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=ink + (255,))
        if a < 1:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * a)))
        img.alpha_composite(layer)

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
        if self.shopping:                               # each day's best hours, cross-fading as the day changes
            di, da = self._fade_pair(self.days_at, k)
            pl = self.place_layer(self.fc.days[di])
            if da < 0.999:
                pl = pl.copy()
                pl.putalpha(pl.getchannel("A").point(lambda v: int(v * da)))
            img.alpha_composite(pl)
        else:
            img.alpha_composite(self.place_layer())
        img.alpha_composite(self.lows_layer(t))
        q = self.end_q(k)
        if q > 0:                                       # the close: the period's rain added up, on a quiet map
            end = self._base.copy()
            end.alpha_composite(self.total_layer())
            end.alpha_composite(self.county_layer())
            end.alpha_composite(self._coast)
            end.alpha_composite(self.place_layer())
            img = Image.blend(img, end, q)
        dq = self.dim_q(k)
        if dq > 0:                                      # a gentle fade under the sign-off
            img = Image.blend(img, Image.new("RGBA", img.size, tuple(self.p.sea_top) + (255,)),
                              DIM_FULL * dq + (1 - DIM_FULL) * self.end_fade(k))
        img.alpha_composite(self._veil)
        self._letter(img, [w for w in self._words(k) if w.alpha > 0.01], k)
        return img.convert("RGB")

    def _letter(self, img, words, k=None):
        """The words over the picture: a soft glow of sea behind them, the timeline and key (map frames), grain."""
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
        if k is not None:
            self._marks(k, img)
        for w in words:
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(layer).text(w.xy, w.text, font=w.font, fill=w.colour + (int(255 * w.alpha),))
            img.alpha_composite(layer)
        img.alpha_composite(self._grain)

    # ── the opening ───────────────────────────────────────────────────────────────────────────────
    def video_frame(self, v):
        """Frame v of the video: the globe, a cross-fade, then the map (whose frame numbers are its own)."""
        m = v - self.lead
        if m >= self.xf:
            return self.frame(m)
        g = self.globe_frame(v)
        if m < 0:
            return g
        return Image.blend(g, self.frame(m), ease5((m + 1) / (self.xf + 1)))

    def _start_weather(self):
        """Rain (raw, its own canvas) and hourly pressure at the film's start, for the globe."""
        if getattr(self, "_sw", None) is None:
            rain = None
            if self.rain_times:
                i = bracket(self.rain_times, self.fc.start)[0]
                _, url, canvas = self.fc.rain[i]
                b = self.fetch.bytes(url)
                rain = (decode_val(b), canvas) if b is not None else None
            hourly = self.fc.pressure or self.fc.steps
            j = bracket([s.valid for s in hourly], self.fc.start)[0]
            self._sw = (rain, hourly[j])
        return self._sw

    def globe_frame(self, v):
        s = min(1.0, v / (self.n_intro - 1))
        e = ease5(s)
        lat, lon, land, mu, glow, hit = self.globe.view(s)
        t = np.linspace(0, 1, self.H, dtype=np.float32)[:, None, None]
        sea = np.array(self.p.sea_top, np.float32) * (1 - t) + np.array(self.p.sea_bottom, np.float32) * t
        sea = np.broadcast_to(sea, (self.H, self.W, 3))
        landc = np.array(self.p.land, np.float32)
        if self.light:                                          # a pastel earth that bleaches to the paper map as it lands
            g = smooth((s - 0.5) / 0.45)
            sea = np.array((236, 196, 222), np.float32) * (1 - g) + sea * g
            landc = np.array((252, 242, 226), np.float32) * (1 - g) + landc * g
        earth = sea * (1 - land[..., None]) + landc * land[..., None]
        k = 1 - smooth((s - 0.45) / 0.45)                     # Blue Marble's relief, gone before the map takes over
        if self.marble and k > 0:
            rel = self.globe.relief(lat, lon, s)
            on_sea = np.clip(0.8 + 2.6 * (rel - 0.12), 0.65, 1.6)            # shelves light, deeps dark
            on_land = np.clip(0.62 + 1.25 * (rel - 0.25), 0.5, 1.5)          # deserts and mountains light, forest dark
            fac = on_sea * (1 - land) + on_land * land
            if self.light:                                                   # a gentle relief, not a heavy one
                fac = 1 + (fac - 1) * 0.45
            earth = earth * (1 + (fac - 1) * k)[..., None]
            snow = np.clip((rel - 0.62) / 0.25, 0, 1) * land * k             # ice and snow towards the ink
            tone = np.array((255, 252, 246) if self.light else np.array(self.p.ink) * 0.9, np.float32)
            earth = earth + (tone - earth) * (snow * 0.7)[..., None]
        shade = 1 - 0.5 * (1 - e) * (1 - mu) ** 1.6                       # rounder far out, flat as it lands
        rim = (1 - mu) ** 5 * 0.55 * (1 - e)
        rimc = np.array((255, 240, 224) if self.light else self.p.coast, np.float32)
        earth = earth * shade[..., None] + rimc * rim[..., None]
        img = np.where(hit[..., None], earth, self._sky_at(s))
        out = Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGBA")
        out.alpha_composite(self._twinkles(s, v, hit | (glow > 0.02)))
        (rain, pres) = self._start_weather()
        la, lo = np.nan_to_num(lat), np.nan_to_num(lon)
        late = smooth((s - 0.55) / 0.35)                       # the forecast's own weather comes in as it lands
        cloud = self.sat.at(s / 0.85, la, lo) if self.sat is not None else None
        if cloud is not None:                                  # the last six hours of real cloud, in the colourway
            ca = cloud * hit * (1 - 0.85 * smooth((s - 0.6) / 0.35))
            tint = (np.array((255, 255, 255), np.float32) if self.light else
                    np.array(self.p.coast, np.float32) * 0.55 + np.array(self.p.ink, np.float32) * 0.45)
            col = np.zeros((self.H, self.W, 4), np.uint8)
            col[..., :3] = (tint * (0.8 + 0.2 * cloud[..., None])).clip(0, 255)
            col[..., 3] = (ca ** 0.85 * 0.88 * 255).astype(np.uint8)
            out.alpha_composite(soft_blur(Image.fromarray(col), 0.8))
        if rain is not None:
            arr, cv = rain
            hc, wc = arr.shape
            yN, yS = merc(cv["N"]), merc(cv["S"])
            my = np.log(np.tan(np.pi / 4 + np.radians(np.clip(la, -85, 85)) / 2))
            rate = map_coordinates(arr, [(yN - my) / (yN - yS) * hc - 0.5, (lo - cv["W"]) / (cv["E"] - cv["W"]) * wc - 0.5],
                                   order=1, cval=0.0)
            edge = np.clip(np.minimum.reduce([lo - cv["W"], cv["E"] - lo, la - cv["S"], cv["N"] - la]) / 4, 0, 1)
            out.alpha_composite(soft_blur(Image.fromarray(self._rain_rgba(rate, hit * edge ** 2 * (late if cloud is not None else 1))), 3))
        sp = pres.mslp_spec
        hpa = sample(pres.mslp, sp, lo, la).astype(np.float32)
        edge = np.clip(np.minimum.reduce([lo - sp["west"], sp["east"] - lo, la - sp["south"], sp["north"] - la]) / 6, 0, 1)
        iso = np.asarray(self._isobars(hpa, (0.6 + 0.4 * e) * ((0.35 + 0.65 * late) if cloud is not None else 1))).copy()
        iso[..., 3] = (iso[..., 3] * hit * edge ** 2).astype(np.uint8)
        out.alpha_composite(Image.fromarray(iso))
        out.alpha_composite(self._make_coast(land, smooth((s - 0.6) / 0.35)))
        # the atmosphere: a thin glow all round, and a bright crescent where the sun catches it (upper left)
        ys, xs = np.nonzero(hit)
        gx, gy = (xs.mean(), ys.mean()) if len(xs) else (self.W / 2, self.H / 2)
        gr = math.sqrt(hit.sum() / math.pi) if len(xs) else 0.0
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        lit = np.clip(0.5 + 0.8 * ((gx - xx) * 0.7071 + (gy - yy) * 0.7071) / max(gr, 1.0), 0, 1) ** 1.6
        base = np.array((255, 214, 232) if self.light else self.p.coast, np.float32)
        bright = np.array((255, 238, 214), np.float32) if self.light else base * 0.4 + 255 * 0.6
        air = np.zeros((self.H, self.W, 4), np.uint8)
        air[..., :3] = (base * (1 - lit[..., None]) + bright * lit[..., None]).astype(np.uint8)
        wide = np.clip(glow * (0.55 + 1.2 * lit), 0, 1)
        inner = np.where(hit, (1 - mu) ** 6 * lit * 1.4, 0)                 # the lit limb from inside the globe
        air[..., 3] = (np.clip(wide + inner, 0, 1) * (1 - e ** 3) * 255).astype(np.uint8)
        out.alpha_composite(soft_blur(Image.fromarray(air), 2.5))
        out = self._flare(out, s, gx, gy, gr, hit)
        words = [w for w in self._words(0) if w.slot == "title"]
        f = self.f_kicker
        kick = Word(((self.W - f.getlength("warmsector.com")) / 2, Y_KICKER), "warmsector.com", f,
                    tuple(self.p.muted), 1, "kick")
        credit = self._corner(self._globe_credit(), 1 - smooth((s - 0.62) / 0.16))   # gone before the map's own
        self._letter(out, [kick] + words + ([credit] if credit.alpha > 0.01 else []))
        return out.convert("RGB")

    # ── the sun ───────────────────────────────────────────────────────────────────────────────────
    def _flare(self, img, s, gx, gy, gr, hit):
        """The sun just rising over the earth's sunlit edge: a bloom spilling over the limb, a fine starburst, a thin
        streak and faint ghosts along the line through the frame, in the colourway's warm tints, added as light. It
        sinks behind the earth as the camera dives."""
        fade = 1 - ease5(s / 0.42)
        if fade <= 0.01 or gr <= 0:
            return img
        sx, sy = gx - gr * 0.7071 * 1.015, gy - gr * 0.7071 * 1.015            # just behind the upper-left limb
        sx, sy = sx - 40 * s, sy - 40 * s
        warm = np.array(self.p.wind[2], np.float32) * 0.5 + 255 * 0.5
        cool = np.array((255, 226, 236) if self.light else np.array(self.p.coast) * 0.6 + 255 * 0.4, np.float32)
        H, W = self.H, self.W
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rr = np.hypot(xx - sx, yy - sy)
        light = np.zeros((H, W, 3), np.float32)
        light += warm * (np.exp(-(rr / 300) ** 2) * 0.38)[..., None]          # the bloom
        light += 255 * (np.exp(-(rr / 22) ** 2) * 1.0)[..., None]             # the sun itself
        light += warm * (np.exp(-(rr / 60) ** 2) * 0.55)[..., None]
        ang = np.arctan2(yy - sy, xx - sx)
        rays = np.zeros((H, W), np.float32)                                   # a fine starburst, turning slowly
        for k, (n, w) in enumerate(((6, 0.012), (14, 0.005))):
            phase = (ang * n / 2 + s * (0.6 if k else -0.4)) % math.pi - math.pi / 2
            rays += np.exp(-(phase / (w * n)) ** 2) * (0.26 if k == 0 else 0.08)
        light += cool * (rays * np.exp(-rr / 240) * 0.9)[..., None]
        streak = np.exp(-((yy - sy) / 3.2) ** 2) * np.exp(-np.abs(xx - sx) / 520)  # a thin horizontal streak
        light += cool * (streak * 0.35)[..., None]
        dx, dy = W / 2 - sx, H * 0.55 - sy                                    # ghosts along the line through the frame
        for t, rad, k, c in ((0.55, 26, 0.10, self.p.rain[2]), (1.15, 64, 0.06, self.p.rain[0]),
                             (1.55, 38, 0.08, self.p.rain[4]), (1.9, 110, 0.035, self.p.coast)):
            cx, cy = sx + dx * t, sy + dy * t
            g = np.hypot(xx - cx, yy - cy) / rad
            ring = np.clip(1 - g, 0, 1) ** 0.6 * 0.6 + np.exp(-((g - 0.92) / 0.08) ** 2) * 0.5
            light += np.array(c, np.float32) * (ring * k)[..., None]
        light *= np.where(hit, 0.3, 1.0)[..., None]                           # only a little spills onto the earth
        core = np.exp(-(rr / 30) ** 2)
        light -= (255 * core * hit)[..., None] * 0.9                           # but the disc itself is behind it
        arr = np.asarray(img.convert("RGB"), np.float32) + np.clip(light, 0, None) * fade
        out = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGBA")
        return out

    # ── the night sky ────────────────────────────────────────────────────────────────────────────
    SKY_PAD = (260, 200)                                   # the sky is larger than the frame: it drifts as we turn

    def _sky_offset(self, s):
        e = ease5(s)
        return 220 * e, 160 * (1 - e)

    def _make_sky(self):
        """The fixed night sky in the colourway: a deep gradient, faint pastel nebula, a soft Milky Way with its
        dust of tiny stars, and thousands of faint stars in several tints. Float RGB, larger than the frame."""
        if self.light:
            return self._make_sky_light()
        pw, ph = self.SKY_PAD
        W, H = self.W + pw, self.H + ph
        rng = np.random.default_rng(21)
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top, bot = np.array(self.p.sea_top, np.float32) * 0.16, np.array(self.p.sea_bottom, np.float32) * 0.34
        sky = np.broadcast_to(top * (1 - t) + bot * t, (H, W, 3)).copy()

        def noise(scale, seed):
            r = np.random.default_rng(seed).random((H // scale + 2, W // scale + 2)).astype(np.float32)
            im = Image.fromarray((r * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
            return np.asarray(im.filter(ImageFilter.GaussianBlur(scale / 3)), np.float32) / 255.0

        # the Milky Way: a luminous diagonal band, its colour drifting along it through the rain ramp's pastels,
        # mottled with clouds of stars and cut by dark dust lanes
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = (yy - (0.18 * H + 0.55 * xx)) / (0.16 * H)
        along = np.clip(xx / W, 0, 1)
        ramp = [np.array(c, np.float32) for c in (self.p.rain[0], self.p.rain[2], self.p.rain[4])]
        col = np.where((along < 0.5)[..., None], ramp[0] * (1 - along[..., None] * 2) + ramp[1] * (along[..., None] * 2),
                       ramp[1] * (2 - along[..., None] * 2) + ramp[2] * (along[..., None] * 2 - 1))
        col = col * 0.85 + np.array(self.p.ink, np.float32) * 0.15
        clouds = 0.45 + 0.55 * noise(70, 4) * np.clip(noise(28, 5) * 1.7 - 0.2, 0, 1.4)
        band = (np.exp(-d * d * 1.3) * 0.75 + np.exp(-d * d * 6) * 0.45) * clouds
        lanes = np.exp(-((d + 0.08) / 0.22) ** 2) * np.clip(noise(22, 6) * 2.2 - 0.7, 0, 1)
        band = band * (1 - 0.65 * lanes)
        halo = np.exp(-d * d * 0.35) * 0.10                               # a faint wide glow around it
        sky += (col - sky) * np.clip(band * 0.42 + halo, 0, 0.8)[..., None]
        # stars: a dust in the band, and faint ones everywhere, each a tint of the palette
        tints = [np.array(c, np.float32) for c in (self.p.ink, self.p.coast, self.p.rain[2], self.p.wind[2], self.p.rain[4])]
        n_all, n_band = 3000, 9000
        xs = np.concatenate([rng.random(n_all) * W, rng.random(n_band * 3) * W])
        ys = np.concatenate([rng.random(n_all) * H, rng.random(n_band * 3) * H])
        keep = np.ones(len(xs), bool)
        dd = (ys[n_all:] - (0.18 * H + 0.55 * xs[n_all:])) / (0.16 * H)
        keep[n_all:] = rng.random(len(dd)) < np.exp(-dd * dd * 1.5) * 0.6
        xs, ys = xs[keep], ys[keep]
        b = rng.random(len(xs)) ** 3
        layer = np.zeros((H, W, 3), np.float32)
        ix, iy = xs.astype(int).clip(0, W - 1), ys.astype(int).clip(0, H - 1)
        tint = np.stack([tints[k] for k in rng.integers(0, len(tints), len(xs))])
        np.add.at(layer, (iy, ix), tint * (0.25 + 0.75 * b)[:, None])
        soft = np.asarray(soft_blur(Image.fromarray(layer.clip(0, 255).astype(np.uint8)).convert("RGBA"), 0.7),
                          np.float32)[..., :3]
        sky = sky + np.maximum(layer, soft * 1.4) * 0.9
        self._sky = sky.clip(0, 255)
        # the bright ones, drawn each frame so they twinkle: (x, y, size, tint, phase, speed)
        self._bright = [(rng.random() * W, rng.random() * H, 0.5 + rng.random() ** 2 * 1.0,
                         tuple(int(c) for c in tints[rng.integers(0, len(tints))]), rng.random() * 6.28,
                         1.5 + rng.random() * 2.5) for _ in range(70)]
        # a dozen hero stars, spread out so no two crowd: big, crisp, sparkling
        heroes = []
        while len(heroes) < 12:
            x, y = rng.random() * W, rng.random() * H
            if all((x - a) ** 2 + (y - b) ** 2 > 230 ** 2 for a, b, *_ in heroes):
                tint = tints[rng.integers(0, len(tints))] * 0.45 + 255 * 0.55
                heroes.append((x, y, 2.2 + rng.random() * 1.2, tuple(int(c) for c in tint), rng.random() * 6.28,
                               1.2 + rng.random() * 1.6))
        self._bright += heroes

    def _make_sky_light(self):
        """A pastel dawn for the paper colourways: periwinkle fading through orchid to peach, a luminous ribbon
        of pale light, a dust of tiny sparkles and a few bright ones that twinkle."""
        pw, ph = self.SKY_PAD
        W, H = self.W + pw, self.H + ph
        rng = np.random.default_rng(21)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = (yy / H)[..., None]
        top, mid, bot = (np.array(c, np.float32) for c in ((146, 164, 224), (214, 174, 212), (252, 206, 180)))
        sky = np.where(t < 0.55, top + (mid - top) * (t / 0.55), mid + (bot - mid) * ((t - 0.55) / 0.45))

        def noise(scale, seed):
            r = np.random.default_rng(seed).random((H // scale + 2, W // scale + 2)).astype(np.float32)
            im = Image.fromarray((r * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
            return np.asarray(im.filter(ImageFilter.GaussianBlur(scale / 3)), np.float32) / 255.0

        d = (yy - (0.18 * H + 0.55 * xx)) / (0.16 * H)
        along = np.clip(xx / W, 0, 1)[..., None]
        pale = [np.array(c, np.float32) for c in ((255, 244, 222), (226, 240, 255), (255, 224, 240))]
        col = np.where(along < 0.5, pale[0] * (1 - along * 2) + pale[1] * (along * 2),
                       pale[1] * (2 - along * 2) + pale[2] * (along * 2 - 1))
        clouds = 0.45 + 0.55 * noise(70, 4) * np.clip(noise(28, 5) * 1.7 - 0.2, 0, 1.4)
        band = (np.exp(-d * d * 1.3) * 0.7 + np.exp(-d * d * 6) * 0.4) * clouds
        sky += (col - sky) * np.clip(band * 0.5 + np.exp(-d * d * 0.35) * 0.08, 0, 0.75)[..., None]
        n_all, n_band = 3500, 9000
        xs = np.concatenate([rng.random(n_all) * W, rng.random(n_band * 3) * W])
        ys = np.concatenate([rng.random(n_all) * H, rng.random(n_band * 3) * H])
        keep = np.ones(len(xs), bool)
        dd = (ys[n_all:] - (0.18 * H + 0.55 * xs[n_all:])) / (0.16 * H)
        keep[n_all:] = rng.random(len(dd)) < np.exp(-dd * dd * 1.5) * 0.6
        xs, ys = xs[keep], ys[keep]
        b = rng.random(len(xs)) ** 3
        dust = np.zeros((H, W), np.float32)
        np.add.at(dust, (ys.astype(int).clip(0, H - 1), xs.astype(int).clip(0, W - 1)), 0.3 + 0.7 * b)
        dust = np.maximum(dust, np.asarray(soft_blur(Image.fromarray((dust.clip(0, 1) * 255).astype(np.uint8)).convert("RGBA"),
                                                     0.7), np.float32)[..., 0] / 255 * 1.3)
        sky = sky + (255 - sky) * np.clip(dust * 0.85, 0, 1)[..., None]
        self._sky = sky.clip(0, 255)
        tints = [(255, 255, 255), (255, 240, 220), (228, 238, 255), (255, 228, 242)]
        self._bright = [(rng.random() * W, rng.random() * H, 0.5 + rng.random() ** 2 * 1.0,
                         tints[rng.integers(0, len(tints))], rng.random() * 6.28, 1.5 + rng.random() * 2.5)
                        for _ in range(70)]
        heroes = []
        while len(heroes) < 12:
            x, y = rng.random() * W, rng.random() * H
            if all((x - a) ** 2 + (y - b) ** 2 > 230 ** 2 for a, b, *_ in heroes):
                heroes.append((x, y, 2.2 + rng.random() * 1.2, tints[rng.integers(0, len(tints))],
                               rng.random() * 6.28, 1.2 + rng.random() * 1.6))
        self._bright += heroes

    def _sky_at(self, s):
        if getattr(self, "_sky", None) is None:
            self._make_sky()
        ox, oy = self._sky_offset(s)
        x0, y0 = int(round(ox)), int(round(oy))
        return self._sky[y0:y0 + self.H, x0:x0 + self.W]

    def _twinkles(self, s, v, covered):
        """The brightest stars: a soft glow and, on the biggest, a faint four-point sparkle, each breathing at its
        own pace; they fade as the earth fills the frame."""
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        fade = 1 - ease5(s / 0.8)
        if fade <= 0.01:
            return layer
        if getattr(self, "_sky", None) is None:
            self._make_sky()
        ox, oy = self._sky_offset(s)
        sec = v / self.fps
        glow = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        dg, dl = ImageDraw.Draw(glow), ImageDraw.Draw(layer)
        for x, y, size, tint, ph, sp in self._bright:
            px, py = x - ox, y - oy
            if not (-20 < px < self.W + 20 and -20 < py < self.H + 20):
                continue
            hero = size > 2.0
            tw = (0.35 + 0.65 * math.sin(ph + sec * sp) ** 2) if hero else (0.55 + 0.45 * math.sin(ph + sec * sp) ** 2)
            a = fade * tw
            r = 4 + 6 * size
            dg.ellipse([px - r, py - r, px + r, py + r], fill=tint + (int((150 if hero else 100) * a),))
            c = 0.8 + 0.55 * size
            dl.ellipse([px - c, py - c, px + c, py + c], fill=tint + (int(255 * min(1, a * 1.3)),))
            if hero:                                         # a crisp four-point sparkle, and a faint diagonal one
                L = 26 + 34 * size * tw
                for dx, dy, k in ((L, 0, 200), (0, L, 200), (L * 0.4, L * 0.4, 90), (L * 0.4, -L * 0.4, 90)):
                    dl.line([(px - dx, py - dy), (px + dx, py + dy)], fill=tint + (int(k * a),), width=1)
        out = soft_blur(glow, 6)
        out.alpha_composite(soft_blur(layer, 0.8))
        m = np.asarray(out).copy()
        m[..., 3] = (m[..., 3] * ~covered).astype(np.uint8)
        return Image.fromarray(m)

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
        words = self.title.split(" ")
        lines = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [self.title]
        big = self._fit_w(max(lines, key=len), GLOOCK, 150, 990)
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
