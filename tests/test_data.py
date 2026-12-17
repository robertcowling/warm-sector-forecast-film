import urllib.error
from datetime import date, timedelta

import numpy as np
import pytest

from film.data import (DataError, Fetcher, decode_gust, decode_mslp, decode_val, decode_wind, load_forecast,
                       sample)
from tests.fake_bucket import (FakeFetcher, MSLP_SPEC, gust_png, mslp_png, utc, val_png, wind_png)


def test_decoders_round_trip():
    hpa = np.array([[960.0, 1001.3], [1032.5, 1013.0]])
    assert np.allclose(decode_mslp(mslp_png(hpa)), hpa, atol=0.05)
    u, v = decode_wind(wind_png(np.array([[10.0, -6.5]]), np.array([[3.0, -12.0]])))
    assert np.allclose(u, [[10.0, -6.5]]) and np.allclose(v, [[3.0, -12.0]])
    assert np.allclose(decode_gust(gust_png(np.array([[22.5, 0.0]]))), [[22.5, 0.0]])
    assert np.allclose(decode_val(val_png(np.array([[0.2, 3.0, 12.0]]))), [[0.2, 3.0, 12.0]], atol=0.05)


def test_sample_is_bilinear():
    g = np.tile(np.arange(MSLP_SPEC["nx"], dtype=float), (MSLP_SPEC["ny"], 1))   # value == column index
    lon = np.array([MSLP_SPEC["west"] + 2.5])
    assert np.allclose(sample(g, MSLP_SPEC, lon, np.array([50.0])), [2.5])


NOW = utc(2026, 12, 17, 6, 20)        # a film made at 06:20 UTC on Thursday 17 December


def test_three_london_days_from_the_next_hour():
    fc = load_forecast(FakeFetcher([(utc(2026, 12, 17, 0), 132, 90)]), NOW)
    assert fc.start == utc(2026, 12, 17, 7)
    assert fc.days == [date(2026, 12, 17), date(2026, 12, 18), date(2026, 12, 19)]
    assert fc.end == utc(2026, 12, 20, 0)          # midnight London (GMT in December)


def test_picks_run_covering_three_days():
    # the newest run (06Z) is short: wind to 48 h; the 00Z run covers the three days
    f = FakeFetcher([(utc(2026, 12, 17, 6), 48, 48), (utc(2026, 12, 17, 0), 132, 90)])
    fc = load_forecast(f, NOW)
    assert fc.run_time == utc(2026, 12, 17, 0)
    assert len(fc.days) == 3


def test_shrinks_days_when_no_run_covers():
    f = FakeFetcher([(utc(2026, 12, 17, 0), 51, 51)])     # wind and gusts end 03:00 Saturday
    fc = load_forecast(f, NOW)
    assert fc.days == [date(2026, 12, 17), date(2026, 12, 18)]
    assert fc.end == utc(2026, 12, 19, 0)


def test_every_step_has_wind_and_gust_to_the_end():
    fc = load_forecast(FakeFetcher([(utc(2026, 12, 17, 0), 132, 90)]), NOW)
    assert all(s.u is not None and s.v is not None for s in fc.steps)
    assert all(s.gust is not None for s in fc.steps)
    assert fc.steps[0].valid <= fc.start and fc.steps[-1].valid >= fc.end
    assert all((b.valid - a.valid) == timedelta(hours=3) for a, b in zip(fc.steps, fc.steps[1:]))


def test_rain_files_cover_the_film():
    fc = load_forecast(FakeFetcher([(utc(2026, 12, 17, 0), 132, 90)]), NOW)
    assert fc.rain[0][0] <= fc.start and fc.rain[-1][0] >= fc.end
    assert fc.rain[0][1].endswith("_rate_val.png")


def test_no_usable_run_is_an_error():
    with pytest.raises(DataError):
        load_forecast(FakeFetcher([(utc(2026, 12, 17, 0), 6, 6)]), NOW)


class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_404_is_none_and_errors_raise(tmp_path):
    def gone(url, headers=None, timeout=None):
        raise urllib.error.HTTPError(url, 404, "nf", {}, None)
    assert Fetcher("https://x", None, opener=gone, sleep=lambda s: None).bytes("a.png") is None

    calls = []

    def down(url, headers=None, timeout=None):
        calls.append(url)
        raise ConnectionError("down")
    with pytest.raises(DataError):
        Fetcher("https://x", None, retries=4, opener=down, sleep=lambda s: None).bytes("a.png")
    assert len(calls) == 5


def test_cache_saves_a_second_download(tmp_path):
    calls = []

    def ok(url, headers=None, timeout=None):
        calls.append(url)
        return _Resp(b'{"a": 1}')
    f = Fetcher("https://x", str(tmp_path), opener=ok, sleep=lambda s: None)
    assert f.json("m.json") == {"a": 1} and f.json("https://x/m.json") == {"a": 1}
    assert calls == ["https://x/m.json"]


def test_packed_frame_is_read_from_its_pack():
    """A model frame that 404s is found through its run's pack index and a Range GET (radarvps frame_pack)."""
    import gzip
    import json
    frame = b"PNGDATA-mslp"
    pack = b"x" * 10 + frame + b"y" * 5
    index = gzip.compress(json.dumps({"v": 1, "packs": ["main.mslp_grid.0.bin"],
                                      "files": {"PT0009H00M_mslp_grid.png": [0, 10, len(frame), "image/png", ""]}}).encode())
    files = {"https://b/ecmwf/20261216T1200Z/pack/main.json": index,
             "https://b/ecmwf/20261216T1200Z/pack/main.mslp_grid.0.bin": pack}
    ranges = []

    def opener(url, headers=None, timeout=None):
        if url not in files:
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)
        body = files[url]
        if headers and "Range" in headers:
            a, b = (int(v) for v in headers["Range"].split("=")[1].split("-"))
            ranges.append((a, b))
            body = body[a:b + 1]
        return _Resp(body)
    f = Fetcher("https://b", None, opener=opener, sleep=lambda s: None)
    assert f.bytes("https://b/ecmwf/20261216T1200Z/PT0009H00M_mslp_grid.png") == frame
    assert ranges == [(10, 10 + len(frame) - 1)]
    assert f.bytes("https://b/ecmwf/20261216T1200Z/PT0010H00M_mslp_grid.png") is None


def test_r2_dev_urls_read_through_the_public_domain():
    seen = []

    def opener(url, headers=None, timeout=None):
        seen.append(url)
        return _Resp(b"ok")
    f = Fetcher("https://radarvps.floodforecast.co.uk", None, opener=opener, sleep=lambda s: None)
    f.bytes("https://pub-a66d245f4fce4fcba892d7c0311b43ce.r2.dev/wind/x.png")
    assert seen == ["https://radarvps.floodforecast.co.uk/wind/x.png"]


def test_late_start_counts_days_from_tomorrow():
    """At 21:30 less than six hours of today are left: the three days are tomorrow and the two after."""
    fc = load_forecast(FakeFetcher([(utc(2026, 12, 17, 12), 132, 90)]), utc(2026, 12, 17, 21, 30))
    assert fc.start == utc(2026, 12, 17, 22)
    assert fc.days == [date(2026, 12, 18), date(2026, 12, 19), date(2026, 12, 20)]
    assert fc.end == utc(2026, 12, 21, 0)


def test_a_pinned_run_is_used_even_when_a_newer_one_arrives():
    from tests.fake_bucket import FakeFetcher, utc
    from film.data import load_forecast
    old, new = utc(2026, 12, 17, 0), utc(2026, 12, 17, 6)
    f = FakeFetcher([(new, 132, 132), (old, 132, 132)])
    now = utc(2026, 12, 17, 9, 20)
    assert load_forecast(f, now).run_time == new
    assert load_forecast(f, now, run_time=old).run_time == old


def test_ease_glides_through_the_steps():
    """Fields are blended with a curve through the steps (Catmull-Rom), so their pace never jolts at a step."""
    from datetime import timedelta
    from film.data import ease
    from tests.fake_bucket import utc
    t0 = utc(2026, 12, 17, 0)
    times = [t0 + timedelta(hours=3 * i) for i in range(8)]
    vals = [(i * 3.0) ** 2 / 10 for i in range(8)]                    # a field speeding up
    f = lambda t: sum(w * vals[i] for i, w in ease(times, t))
    ts = [t0 + timedelta(minutes=10 * m) for m in range(6 * 3, 6 * 18)]
    y = [f(t) for t in ts]
    d1 = [b - a for a, b in zip(y, y[1:])]
    d2 = [abs(b - a) for a, b in zip(d1, d1[1:])]
    assert max(d2) < 0.05 * max(abs(d) for d in d1)                   # linear blending jolts here (about 0.3)
    for i, t in enumerate(times):
        assert abs(f(t) - vals[i]) < 1e-9                              # and it still passes through every step


def test_pressure_is_hourly():
    """Pressure (and so the isobars and lows) comes hourly, as the bucket has it; wind stays 3-hourly."""
    fc = load_forecast(FakeFetcher([(utc(2026, 12, 17, 0), 132, 132)]), utc(2026, 12, 17, 9, 20))
    ts = [p.valid for p in fc.pressure]
    assert ts[0] <= fc.start and ts[-1] >= fc.end
    assert all(b - a == timedelta(hours=1) for a, b in zip(ts, ts[1:]))
    assert all(b.valid - a.valid == timedelta(hours=3) for a, b in zip(fc.steps, fc.steps[1:]))


def test_the_weekend_from_a_thursday():
    """The weekend film made on Thursday: Friday, Saturday and Sunday, from Friday's first hour (London)."""
    f = FakeFetcher([(utc(2026, 12, 17, 0), 132, 132)])
    fc = load_forecast(f, utc(2026, 12, 17, 12, 30), weekend=True)
    assert fc.days == [date(2026, 12, 18), date(2026, 12, 19), date(2026, 12, 20)]
    assert fc.start == utc(2026, 12, 18, 0) and fc.end == utc(2026, 12, 21, 0)
    assert fc.weekend


def test_the_weekend_made_on_the_friday_starts_from_now():
    f = FakeFetcher([(utc(2026, 12, 18, 0), 132, 132)])
    fc = load_forecast(f, utc(2026, 12, 18, 7, 20), weekend=True)
    assert fc.days[0] == date(2026, 12, 18) and fc.days[-1] == date(2026, 12, 20)
    assert fc.start == utc(2026, 12, 18, 8)
