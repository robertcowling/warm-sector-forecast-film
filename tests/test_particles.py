import numpy as np

from film.palettes import PALETTES
from film.particles import Flow, beaufort_mph, wind_px

SIZE = (360, 640)
RAMP = PALETTES["sea-glass"].wind


def _uniform(mph, size=SIZE):
    h, w = size[1] // 2, size[0] // 2
    ms = mph / 2.23694
    u, v = np.full((h, w), ms), np.zeros((h, w))
    return u, v, np.full((h, w), float(mph))


def test_no_pop_in_or_out():
    f = Flow(SIZE, n=500, seed=1)
    f.age[:] = 0
    assert f.life_alpha().max() <= 0.06
    f.age[:] = f.life - 1
    assert f.life_alpha().max() <= 0.06
    f.age[:] = f.life // 2
    assert f.life_alpha().min() > 0.9


def test_calm_still_moves():
    u, v, spd = _uniform(5)
    up, vp = wind_px(u, v)
    f = Flow(SIZE, n=3000, trail=28, seed=2)
    for _ in range(60):
        f.step(up, vp)
    old = f.age >= f.trail
    travel = np.hypot(*(f.hist[old, -1] - f.hist[old, 0]).T)
    assert np.median(travel) > 3
    img = np.asarray(f.draw(spd, RAMP))
    assert (img[..., 3] > 10).sum() > 2000


def test_colour_follows_speed():
    for mph, want, other in ((60, RAMP[-1], RAMP[-2]), (8, RAMP[0], RAMP[1])):
        u, v, spd = _uniform(mph)
        up, vp = wind_px(u, v)
        f = Flow(SIZE, n=2000, seed=3)
        for _ in range(40):
            f.step(up, vp)
        img = np.asarray(f.draw(spd, RAMP)).astype(float)
        on = img[..., 3] > 120
        mean = img[on, :3].mean(0)
        assert np.abs(mean - want).max() <= 8 or np.linalg.norm(mean - want) < np.linalg.norm(mean - other), mph
    assert np.allclose(np.asarray(Flow(SIZE, n=10).ramp_colour(np.array([60.0]), RAMP))[0], RAMP[-1], atol=8)


def test_storm_drifts_slower_than_flood_forecast():
    u, v, _ = _uniform(50)
    up, _ = wind_px(u, v)
    assert 2.5 <= up.mean() <= 4.5            # px per frame at 50 mph (Flood Forecast: 7.5)


def test_beaufort_stops():
    assert [round(beaufort_mph(b)) for b in (2, 6, 10)] == [5, 27, 59]
