"""What the weekend does, in words and one map: a short caption for each day (rain, wind, any low), worked out
from the forecast's own fields, and the rain added up over the whole period.

Captions say only what the fields show: how much of the UK gets rain and when (spreading in, clearing, all day,
showers, dry), which side it comes from or leaves by, a word for the day's strongest gust, and a deep low's side of
the country at midday."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta

import numpy as np
from scipy.ndimage import map_coordinates

from .data import LONDON, decode_val
from .geo import county_grid, merc

WET_MM = 0.2                       # mm/h that counts as raining
UK_LON, UK_LAT = -3.0, 54.5        # the middle of the country, for "from the west", "a low to the south"

# the shopping version: the big cities (name, lon, lat, side the label sits), in the order a voice-over lists them
CITIES = [("London", -0.13, 51.51, "R"), ("Birmingham", -1.90, 52.48, "R"), ("Manchester", -2.24, 53.48, "L"),
          ("Glasgow", -4.25, 55.86, "L"), ("Leeds", -1.55, 53.80, "R"), ("Edinburgh", -3.19, 55.95, "R"),
          ("Newcastle", -1.61, 54.97, "R"), ("Cardiff", -3.18, 51.48, "L"), ("Bristol", -2.59, 51.45, "R"),
          ("Belfast", -5.93, 54.60, "L"), ("Plymouth", -4.14, 50.37, "L")]
SHOP = (9, 18)                      # the hours (local) the shoppers are out: 9am to 6pm
SPAN = 3                            # the driest stretch worth naming: three hours
DRY_MM = 0.15                       # mm/h under which a place counts as dry


def _sample(arr, canvas, lon, lat):
    hc, wc = arr.shape
    col = (lon - canvas["W"]) / (canvas["E"] - canvas["W"]) * wc - 0.5
    yN, yS = merc(canvas["N"]), merc(canvas["S"])
    row = (yN - np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))) / (yN - yS) * hc - 0.5
    return map_coordinates(arr, [row, col], order=1, cval=0.0).astype(np.float32)


class RainStats:
    """Hourly rain over UK land (a thinned county grid) and the period's total on the film's own grid."""

    def __init__(self, fc, fetch, grid_lon, grid_lat):
        ids, names, lon, lat = county_grid()
        land = ids > 0
        self.names = names
        self.lon, self.lat, self.ids = lon[land], lat[land], ids[land]
        self.hours, self.land = [], []                 # [(valid, mm/h at each land point)]
        self.total = np.zeros(grid_lon.shape, np.float32)
        self.land_total = np.zeros(self.lon.shape, np.float32)
        self.city_mm = []                              # [mm/h at each city, in CITIES order], one row per hour
        cl = np.array([c[1] for c in CITIES])
        ca = np.array([c[2] for c in CITIES])
        around = [(0, 0), (0.12, 0), (-0.12, 0), (0, 0.08), (0, -0.08)]    # a town is more than one grid point
        wanted = [r for r in fc.rain if fc.start <= r[0] <= fc.end]
        with ThreadPoolExecutor(8) as pool:
            blobs = list(pool.map(lambda r: fetch.bytes(r[1]), wanted))
        for (valid, url, canvas), b in zip(wanted, blobs):
            if b is None:
                continue
            arr = decode_val(b)
            v = _sample(arr, canvas, self.lon, self.lat)
            self.hours.append(valid)
            self.land.append(v)
            self.total += _sample(arr, canvas, grid_lon, grid_lat)
            self.land_total += v
            self.city_mm.append(np.mean([_sample(arr, canvas, cl + dx, ca + dy) for dx, dy in around], axis=0))

    def county_totals(self):
        """{county index: the period's rain averaged over the county, mm}."""
        n = len(self.names)
        cells = np.bincount(self.ids, minlength=n)
        mm = np.bincount(self.ids, weights=self.land_total, minlength=n)
        return {i: float(mm[i] / cells[i]) for i in range(1, n) if cells[i]}

    def wettest(self):
        """(mm, county): the county with the most rain on average over the period."""
        tot = self.county_totals()
        if not tot or not self.hours:
            return 0, ""
        i = max(tot, key=tot.get)
        return int(round(tot[i])), self.names[i]


def _side(lon, lat):
    dx = (lon - UK_LON) * np.cos(np.radians(UK_LAT))
    dy = lat - UK_LAT
    if abs(dx) > abs(dy):
        return "west" if dx < 0 else "east"
    return "south" if dy < 0 else "north"


def rain_phrase(hours, land, lon, lat):
    """The day's rain in a few words, from its hourly fields over land."""
    if not hours:
        return "Mostly dry"
    wet = np.array([(v > WET_MM).mean() for v in land])
    n = len(wet)
    early, late = wet[: max(1, n // 4)].mean(), wet[-max(1, n // 4):].mean()
    day = wet.mean()
    peak = int(np.argmax(wet))
    if day < 0.05:
        return "Mostly dry"
    if early < 0.15 and wet.max() > 0.3:              # it arrives: from where it first falls
        k = next(i for i, w in enumerate(wet) if w >= 0.15)
        m = land[k] > WET_MM
        return f"Rain spreads in from the {_side(float(lon[m].mean()), float(lat[m].mean()))}"
    if early > 0.3 and late < 0.12:                    # it leaves: by where it last falls
        k = max(i for i, w in enumerate(wet) if w >= 0.12)
        m = land[k] > WET_MM
        side = _side(float(lon[m].mean()), float(lat[m].mean())) if m.any() else "east"
        return f"Rain clears to the {side}"
    if day > 0.4:
        return "Wet for many"
    if day > 0.15:
        return "Spells of rain" if wet[peak] > 0.35 else "Showers"
    return "A few showers"


def wind_word(mph):
    return "stormy" if mph >= 70 else "very windy" if mph >= 58 else "windy" if mph >= 45 else \
        "breezy" if mph >= 32 else ""


def low_phrase(paths, day, deep=1000):
    """'a low to the south' when a deep low is near the UK at midday."""
    noon = datetime.combine(day, time(12), LONDON)
    best = None
    for p in paths:
        here = p.at(noon)
        if here is None:
            continue
        lon, lat, hpa = here
        if hpa > deep or not (-30 <= lon <= 15 and 42 <= lat <= 68):
            continue
        if best is None or hpa < best[2]:
            best = here
    if best is None:
        return ""
    return f"a low to the {_side(best[0], best[1])}"


def caption(rain, wind, low):
    """'Rain spreads in from the west, windy' / 'Wet and windy, a low to the south'."""
    if wind and rain in ("Wet for many", "Spells of rain"):
        text = f"Wet and {wind}"
    elif wind and rain == "Mostly dry":
        text = f"Dry but {wind}"
    else:
        text = rain + (f", {wind}" if wind else "")
    return text + (f", {low}" if low else "")


def day_captions(stats, gusts, paths, days):
    out = []
    for d, g in zip(days, gusts):
        idx = [i for i, t in enumerate(stats.hours) if t.astimezone(LONDON).date() == d]
        rain = rain_phrase([stats.hours[i] for i in idx], [stats.land[i] for i in idx], stats.lon, stats.lat)
        out.append(caption(rain, wind_word(g.mph), low_phrase(paths, d)))
    return out


# ── the shopping version: the best hours to be out, city by city ─────────────────────────────────────────────────


def _hour12(h):
    return str((h - 1) % 12 + 1)


def shop_hours(stats, day):
    """{local hour: [mm/h at each city]} for the shopping hours of `day`."""
    out = {}
    for t, row in zip(stats.hours, stats.city_mm):
        loc = t.astimezone(LONDON)
        if loc.date() == day and SHOP[0] <= loc.hour < SHOP[1]:
            out[loc.hour] = row
    return out


def city_windows(stats, day):
    """[(label, spoken, kind)] for each city: its driest three hours of the shopping day ('10-1', 'ten till one'),
    or 'dry' when the whole shopping day is dry there, or 'wet' when even its best three hours are."""
    hrs = shop_hours(stats, day)
    out = []
    for i, _ in enumerate(CITIES):
        mm = {h: float(r[i]) for h, r in hrs.items()}
        if len(mm) < SPAN + 1:
            out.append(("", "", "none"))
            continue
        total = sum(mm.values())
        starts = sorted(h for h in mm if all(h + j in mm for j in range(SPAN)))
        sums = {h: sum(mm[h + j] for j in range(SPAN)) for h in starts}
        best = min(starts, key=lambda h: (round(sums[h], 2), h))
        if total < 0.6:
            out.append(("dry", "dry all day", "dry"))
        elif sums[best] > 2.5:
            out.append(("wet", "wet, so take a brolly", "wet"))
        else:
            h0, h1 = best, best + SPAN
            out.append((f"{_hour12(h0)}-{_hour12(h1)}", f"{SAY[h0 % 12 or 12]} till {SAY[h1 % 12 or 12]}", "window"))
    return out


SAY = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten", 11: "eleven", 12: "twelve"}


def best_time(stats, day):
    """The stretch of the shopping day when most cities are dry, as ('on-screen', 'spoken'), or a plain verdict."""
    hrs = shop_hours(stats, day)
    n = len(CITIES)
    if len(hrs) < SPAN + 1:
        return "", ""
    dry = {h: int((r < DRY_MM).sum()) for h, r in hrs.items()}
    if min(dry.values()) >= 0.7 * n:
        return "dry for the shops", "dry for the shops"
    if max(dry.values()) < 0.25 * n:
        return "take a brolly", "wet nearly everywhere, so take a brolly"
    starts = sorted(h for h in dry if all(h + j in dry for j in range(SPAN)))
    best = max(starts, key=lambda h: (sum(dry[h + j] for j in range(SPAN)), -h))
    h0, h1 = best, best + SPAN
    return (f"best {_hour12(h0)} till {_hour12(h1)}",
            f"best for the shops, {SAY[h0 % 12 or 12]} till {SAY[h1 % 12 or 12]}")


def shop_captions(stats, gusts, paths, days):
    """One on-screen caption per day for the shopping film, and the sentence the voice reads for it."""
    base = day_captions(stats, gusts, paths, days)
    shown, spoken = [], []
    for d, g, cap in zip(days, gusts, base):
        idx = [i for i, t in enumerate(stats.hours) if t.astimezone(LONDON).date() == d]
        rain = rain_phrase([stats.hours[i] for i in idx], [stats.land[i] for i in idx], stats.lon, stats.lat)
        when, say = best_time(stats, d)
        wind = wind_word(g.mph) if g.mph >= 58 else ""
        shown.append(", ".join(x for x in (rain, wind, when) if x))
        wins = city_windows(stats, d)
        notable = [f"{CITIES[i][0]}, {w[1]}" for i, w in enumerate(wins) if w[2] in ("window", "wet")][:3]
        n_dry = sum(1 for w in wins if w[2] == "dry")
        tail = (". ".join(notable) + ".") if notable else ("Dry in every big city." if n_dry == len(wins) else "")
        spoken.append(f"{d:%A}: {rain.lower()}. " + (say[0].upper() + say[1:] + ". " if say else "") + tail)
    return shown, spoken
