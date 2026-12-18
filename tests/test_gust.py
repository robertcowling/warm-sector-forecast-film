from datetime import timedelta

import numpy as np

from film.data import load_forecast
from film.geo import FILM_BOX, MapBox, county_at
from film.gust import daily_gusts
from tests.fake_bucket import FakeFetcher, WIND_SPEC, utc

NOW = utc(2026, 12, 17, 6, 20)
RUN = utc(2026, 12, 17, 0)


def _node(lon, lat):
    return int(round(WIND_SPEC["north"] - lat)), int(round(lon - WIND_SPEC["west"]))      # the fake grid is 1 degree


def _gusts_at(valid_times, cells):
    g = np.full((WIND_SPEC["ny"], WIND_SPEC["nx"]), 5.0)
    for (lon, lat), ms in cells.items():
        g[_node(lon, lat)] = ms
    return {t: {"gust": g} for t in valid_times}


def test_one_gust_per_day():
    fc = load_forecast(FakeFetcher([(RUN, 132, 90)]), NOW)
    out = daily_gusts(fc, FILM_BOX)
    assert [d.day for d in out] == fc.days
    assert all(d.kind == "gust" for d in out)


def test_peak_is_over_land_only():
    times = [RUN + timedelta(hours=h) for h in range(3, 91, 3)]
    fields = _gusts_at(times, {(-3.0, 51.0): 22.35, (-15.0, 55.0): 40.0})     # 50 mph in Somerset, 90 at sea
    fc = load_forecast(FakeFetcher([(RUN, 132, 90)], fields), NOW)
    d0 = daily_gusts(fc, FILM_BOX)[0]
    assert abs(d0.mph - 50) <= 2
    assert d0.place == "Somerset"


def test_coast_pixel_gets_nearest_county():
    assert county_at(-5.78, 50.07).startswith("Cornwall")       # about 5 km off Land's End
    assert county_at(-5.2, 49.4) == ""                         # 60 km out in the Channel
    assert county_at(-1.27, 60.3) == "Shetland Islands"


def test_mean_wind_fallback_labelled():
    fc = load_forecast(FakeFetcher([(RUN, 132, 90)]), NOW)
    for s in fc.steps:
        if s.valid >= utc(2026, 12, 18, 0):
            s.gust, s.gust_spec = None, None
    out = daily_gusts(fc, FILM_BOX)
    assert out[0].kind == "gust" and out[1].kind == "mean" and out[2].kind == "mean"
    assert abs(out[1].mph - 22) <= 1                       # the fake's 10 m/s westerly


def test_mapbox_round_trip_and_uk_placement():
    lon, lat = -1.5, 53.0
    x, y = FILM_BOX.xy(lon, lat)
    gl, ga = FILM_BOX.lonlat_grid(1)
    assert abs(gl[int(y), int(x)] - lon) < 0.05 and abs(ga[int(y), int(x)] - lat) < 0.05
    assert 590 <= FILM_BOX.xy(-3.4, 58.65)[1] <= 680          # Dunnet Head under the words (Shetland is off the top)
    assert 1650 <= FILM_BOX.xy(-5.2, 49.95)[1] <= 1690         # the Lizard, map full bleed below


def test_land_mask_has_britain_and_ireland_not_sea():
    m = FILM_BOX.land_mask()
    assert m.shape == (1920, 1080)
    for lon, lat in ((-1.5, 53.0), (-8.0, 53.0), (-4.2, 57.2)):
        x, y = FILM_BOX.xy(lon, lat)
        assert m[int(y), int(x)]
    for lon, lat in ((-11.0, 54.0), (2.5, 54.5)):
        x, y = FILM_BOX.xy(lon, lat)
        assert not m[int(y), int(x)]
