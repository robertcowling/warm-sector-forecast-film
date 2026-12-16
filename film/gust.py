"""One gust figure per day: that day's strongest forecast gust over UK land and the county it is in. Shown while
the day is on screen, so the number never flicks from frame to frame."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

from .data import LONDON, sample
from .geo import county_grid

MS_MPH = 2.23694


@dataclass
class DayGust:
    day: date
    mph: int
    lon: float
    lat: float
    place: str
    kind: Literal["gust", "mean"]


def daily_gusts(fc, box=None) -> list:
    ids, names, lon, lat = county_grid()
    land = ids > 0
    llon, llat, lid = lon[land], lat[land], ids[land]
    out = []
    for day in fc.days:
        steps = [s for s in fc.steps if s.valid.astimezone(LONDON).date() == day]
        gusty = [s for s in steps if s.gust is not None]
        kind = "gust" if gusty else "mean"
        best = (-1.0, 0)
        for s in (gusty or steps):
            if kind == "gust":
                v = sample(s.gust, s.gust_spec, llon, llat)
            else:
                v = np.hypot(sample(s.u, s.wind_spec, llon, llat), sample(s.v, s.wind_spec, llon, llat))
            k = int(np.argmax(v))
            if v[k] > best[0]:
                best = (float(v[k]), k)
        mph, k = best
        out.append(DayGust(day, int(round(mph * MS_MPH)), float(llon[k]), float(llat[k]), names[lid[k]], kind))
    return out
