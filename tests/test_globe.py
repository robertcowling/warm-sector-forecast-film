"""The opening: from the whole globe in the film's colourway down onto the UK, handing over to the map."""

import numpy as np
import pytest

from film.data import load_forecast
from film.geo import FILM_BOX
from film.globe import Globe
from film.palettes import PALETTES
from film.render import Film
from tests.fake_bucket import FakeFetcher, utc

RUN = utc(2026, 12, 17, 0)


@pytest.fixture(scope="module")
def film():
    f = FakeFetcher([(RUN, 132, 90)])
    return Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=300)


def test_the_film_opens_on_the_globe(film):
    """The video is the globe, then the map: the globe's frames come first and the map keeps all of its own."""
    assert film.lead > 60
    assert film.n_video == film.lead + film.n_frames
    img = np.asarray(film.video_frame(0).convert("RGB"), np.float32)
    space = img[1880, 20].sum()
    earth = img[1100, 540].sum()
    assert space < sum(film.p.sea_top) * 0.8                          # the corner is space, darker than the sea
    assert earth > space + 40                                       # the globe in the middle


def test_the_globe_lands_where_the_map_is():
    """At the end of the dive the globe puts places where the map has them, so the cross-fade does not jump."""
    g = Globe(PALETTES["night-teal"], FILM_BOX)
    for lon, lat in [(-0.13, 51.5), (-3.2, 55.95), (-5.7, 50.07), (-1.3, 60.3)]:
        gx, gy = g.project(lon, lat, 1.0)
        mx, my = FILM_BOX.xy(lon, lat)
        assert abs(gx - mx) < 30 and abs(gy - my) < 30, (lon, lat, gx, gy, float(mx), float(my))


def test_the_globe_hands_over_to_the_map(film):
    """A short cross-fade, after which the video is the map exactly."""
    assert 10 <= film.xf <= 24
    k = film.lead + film.xf                                         # the first frame that is all map
    assert np.array_equal(np.asarray(film.video_frame(k)), np.asarray(film.frame(film.xf)))
    mid = film.lead + film.xf // 2
    a = np.asarray(film.video_frame(mid).convert("RGB"), np.float32)
    b = np.asarray(film.frame(film.xf // 2).convert("RGB"), np.float32)
    assert np.abs(a - b).mean() > 1.0                               # still partly globe half-way through


def test_the_globe_turns_smoothly():
    """The camera glides: London's place on screen never lurches from one frame to the next."""
    g = Globe(PALETTES["night-teal"], FILM_BOX)
    n = 120
    pts = [g.project(-0.13, 51.5, i / (n - 1)) for i in range(40, n)]
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    step = np.hypot(np.diff(xs), np.diff(ys))
    assert np.abs(np.diff(step)).max() < 6


def test_the_sky_is_starry_and_alive(film):
    """Space is a night sky: many stars in more than one tint, a few bright ones that twinkle, never on the earth."""
    a = np.asarray(film.globe_frame(0), np.float32)
    b = np.asarray(film.globe_frame(8), np.float32)
    sky = a[1600:1900, :, :]                                           # below the globe: all sky
    lum = sky.mean(-1)
    stars = sky[lum > np.median(lum) + 40]
    assert len(stars) > 400
    tint = stars[:, 2] - stars[:, 0]                                   # bluish and warm stars both
    assert (tint > 12).sum() > 20 and (tint < -12).sum() > 20
    assert np.abs(a[1600:1900] - b[1600:1900]).max() > 30            # the sky twinkles and drifts
