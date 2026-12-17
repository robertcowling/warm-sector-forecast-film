"""What the weekend does, in words and one map: a short caption for each day (rain, wind, any low), worked out
from the forecast's own fields, and the rain added up over the whole period.

Captions say only what the fields show: how much of the UK gets rain and when (spreading in, clearing, all day,
showers, dry), which side it comes from or leaves by, a word for the day's strongest gust, and a deep low's side of
the country at midday."""

from datetime import datetime, time, timedelta

import numpy as np
from scipy.ndimage import map_coordinates

from .data import LONDON, decode_val
from .geo import county_grid, merc

WET_MM = 0.2                       # mm/h that counts as raining
UK_LON, UK_LAT = -3.0, 54.5        # the middle of the country, for "from the west", "a low to the south"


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
        for valid, url, canvas in fc.rain:
            if not (fc.start <= valid <= fc.end):
                continue
            b = fetch.bytes(url)
            if b is None:
                continue
            arr = decode_val(b)
            v = _sample(arr, canvas, self.lon, self.lat)
            self.hours.append(valid)
            self.land.append(v)
            self.total += _sample(arr, canvas, grid_lon, grid_lat)
            self.land_total += v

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
