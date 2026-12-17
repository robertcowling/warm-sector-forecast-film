import numpy as np

from film.palettes import PALETTES
from film.particles import Flow, beaufort_mph, wind_px

SIZE = (360, 640)
RAMP = PALETTES["night-teal"].wind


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
    img = np.asarray(f.draw(spd, (255, 255, 255)))
    assert (img[..., 3] > 10).sum() > 2000


def test_trails_are_unbroken_lines():
    """Like Windy: a fast particle leaves a continuous streak, not a row of dashes."""
    u, v, spd = _uniform(60)
    up, vp = wind_px(u, v)
    f = Flow(SIZE, n=1, trail=24, seed=5)
    f.x[:], f.y[:], f.age[:], f.life[:] = 40.0, 300.0, 50, 400
    f.hist[:] = [40.0, 300.0]
    for _ in range(30):
        f.step(up, vp)
    a = np.asarray(f.draw(spd, (255, 255, 255)))[..., 3].max(axis=0)
    x0, x1 = int(f.hist[0, 0, 0]) + 3, int(f.hist[0, -1, 0]) - 1
    assert x1 - x0 > 40
    assert (a[x0:x1] > 0).all()                       # no gaps anywhere along it
    mid = (x0 + x1) // 2
    assert (a[mid:x1] > 60).all()                     # and solid over the half nearer the head


def test_particles_one_colour():
    u, v, spd = _uniform(40)
    up, vp = wind_px(u, v)
    f = Flow(SIZE, n=2000, seed=3)
    for _ in range(40):
        f.step(up, vp)
    img = np.asarray(f.draw(spd, (250, 246, 236))).astype(float)
    on = img[..., 3] > 60
    assert np.abs(img[on, :3].mean(0) - (250, 246, 236)).max() <= 4


def test_storm_drifts_slower_than_flood_forecast():
    u, v, _ = _uniform(50)
    up, _ = wind_px(u, v)
    assert 2.5 <= up.mean() <= 4.5            # px per frame at 50 mph (Flood Forecast: 7.5)


def test_beaufort_stops():
    assert [round(beaufort_mph(b)) for b in (2, 6, 10)] == [5, 27, 59]


def test_soft_blur_keeps_colour_at_the_edges():
    """Blurring a white dot on transparency must not darken its fringe (premultiplied blur)."""
    from PIL import Image
    from film.particles import soft_blur
    img = np.zeros((41, 41, 4), np.uint8)
    img[18:23, 18:23] = (255, 240, 230, 255)
    out = np.asarray(soft_blur(Image.fromarray(img), 4))
    fringe = out[20, 27]
    assert fringe[3] > 5 and fringe[0] >= 250 and fringe[1] >= 235
