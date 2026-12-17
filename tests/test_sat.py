"""The last six hours of real cloud (Meteosat infrared) on the opening's globe."""

import io

import numpy as np
from PIL import Image

from film.data import load_forecast
from film.palettes import PALETTES
from film.render import Film
from film.sat import Satellite, cloud_alpha, sat_times
from tests.fake_bucket import FakeFetcher, utc

RUN = utc(2026, 12, 17, 0)


def _png(grey, alpha=255, size=(64, 64)):
    a = np.zeros(size + (4,), np.uint8)
    a[..., :3] = grey
    a[..., 3] = alpha
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


class SatFetch:
    """The forecast bucket, plus every Meteosat picture as thick cold cloud."""

    def __init__(self, inner, grey=235):
        self.inner, self.png = inner, _png(grey)

    def bytes(self, url):
        return self.png if "eumetsat" in url else self.inner.bytes(url)

    def json(self, url):
        return self.inner.json(url)


def test_cold_cloud_shows_and_the_warm_ground_does_not():
    arr = np.asarray(Image.open(io.BytesIO(_png(60))).convert("RGBA"))
    assert cloud_alpha(arr).max() < 0.05                               # the sea and land, warm and dark
    arr = np.asarray(Image.open(io.BytesIO(_png(235))).convert("RGBA"))
    assert cloud_alpha(arr).min() > 0.8                                # high cloud, cold and bright
    arr = np.asarray(Image.open(io.BytesIO(_png(235, alpha=0))).convert("RGBA"))
    assert cloud_alpha(arr).max() == 0                                 # off the disc


def test_six_hours_of_pictures_ending_before_now():
    ts = sat_times(utc(2026, 12, 17, 10, 20))
    assert ts[-1] <= utc(2026, 12, 17, 9, 35)                          # the service needs a little while
    assert ts[-1] - ts[0] >= __import__("datetime").timedelta(hours=6)
    assert all(t.minute in (0, 30) for t in ts)


def test_the_globe_carries_the_clouds():
    f = FakeFetcher([(RUN, 132, 90)])
    fc = load_forecast(f, utc(2026, 12, 17, 6, 20))
    plain = Film(fc, PALETTES["night-teal"], fetch=f, particles=100, satellite=False)
    cloudy = Film(fc, PALETTES["night-teal"], fetch=SatFetch(f), particles=100)
    p = cloudy.p
    tint = np.array(p.coast, np.float32) * 0.55 + np.array(p.ink, np.float32) * 0.45
    far = lambda film: np.abs(np.asarray(film.video_frame(0), np.float32)[900:1300, 300:800] - tint).mean()
    assert far(cloudy) < far(plain) - 25                               # the globe takes on the cloud's colour
    assert "EUMETSAT" in cloudy._globe_credit() and "EUMETSAT" not in plain._globe_credit()


def test_no_satellite_is_no_harm():
    """The service down: the globe opens without clouds and nothing claims EUMETSAT."""
    f = FakeFetcher([(RUN, 132, 90)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=100)
    assert film.video_frame(0).size == (1080, 1920)
    assert "EUMETSAT" not in film._globe_credit()
    assert not Satellite(f, utc(2026, 12, 17, 6)).frames()


def test_clouds_are_from_before_the_film_is_made():
    """The weekend film made on Thursday starts at Friday midnight: its clouds are still the six hours before it is
    made, never pictures from the future."""
    f = FakeFetcher([(RUN, 132, 132)])
    made = utc(2026, 12, 17, 13, 56)
    film = Film(load_forecast(f, made, weekend=True), PALETTES["night-teal"], fetch=f, particles=100, made=made)
    assert film.sat.times[-1] <= made and film.sat.times[0] >= made - __import__("datetime").timedelta(hours=7)
