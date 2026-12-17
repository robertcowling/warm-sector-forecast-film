from datetime import datetime, timezone

import numpy as np

from film.story import caption, rain_phrase, wind_word

LON = np.linspace(-8, 2, 200)
LAT = np.full(200, 54.0)
HOURS = [datetime(2026, 12, 18, h, tzinfo=timezone.utc) for h in range(24)]


def field(h, front):
    """Rain west of a front that sweeps from 10W to 4E through the day (front(h) gives its longitude)."""
    return np.where(LON < front(h), 2.0, 0.0).astype(np.float32)


def test_rain_arriving_from_the_west():
    land = [field(h, lambda h: -10 + h * 0.6) for h in range(24)]
    assert rain_phrase(HOURS, land, LON, LAT) == "Rain spreads in from the west"


def test_rain_clearing_east():
    land = [np.where(LON > -8 + h * 0.5, 2.0, 0.0).astype(np.float32) for h in range(24)]
    assert rain_phrase(HOURS, land, LON, LAT) == "Rain clears to the east"


def test_dry_day():
    assert rain_phrase(HOURS, [np.zeros(200, np.float32)] * 24, LON, LAT) == "Mostly dry"


def test_wet_all_day():
    assert rain_phrase(HOURS, [np.full(200, 3.0, np.float32)] * 24, LON, LAT) == "Wet for many"


def test_captions_read_naturally():
    assert caption("Rain spreads in from the west", wind_word(50), "") == "Rain spreads in from the west, windy"
    assert caption("Wet for many", wind_word(50), "a low to the south") == "Wet and windy, a low to the south"
    assert caption("Mostly dry", wind_word(20), "") == "Mostly dry"
    assert caption("Mostly dry", wind_word(62), "") == "Dry but very windy"
