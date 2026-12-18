from datetime import timedelta

import numpy as np
import pytest
from PIL import Image, ImageDraw

from film.data import load_forecast
from film.palettes import PALETTES
from film.render import Film
from tests.fake_bucket import FakeFetcher, utc

RUN = utc(2026, 12, 17, 0)


@pytest.fixture(scope="module")
def film3():
    f = FakeFetcher([(RUN, 132, 90)])
    return Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=800)


def test_frame_size_and_count(film3):
    assert film3.n_frames == 945                     # 24 s of forecast and the 7.5 s close (rain total, sign-off)
    assert film3.frame(0).size == (1080, 1920)


def test_clock_is_even(film3):
    gaps = {round((film3.time_at(k + 1) - film3.time_at(k)).total_seconds()) for k in range(0, film3.S - 2)}
    assert max(gaps) - min(gaps) <= 1
    assert film3.time_at(0) == film3.fc.start
    assert film3.time_at(film3.S - 1) == film3.fc.end == film3.time_at(film3.n_frames - 1)


def test_words_inside_safe_areas(film3):
    for k in (0, 150, 300, 450, 599):
        for x0, y0, x1, y1 in film3.text_boxes(k, key=False):           # the key lives at the foot by choice
            assert 220 <= y0 and y1 <= 1540, (k, (x0, y0, x1, y1))
            assert not (x1 > 940 and y1 > 1000), (k, (x0, y0, x1, y1))


def test_title_matches_days():
    f = FakeFetcher([(RUN, 51, 51)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    assert film.title == "The next two days"


def test_gust_line_matches_clock_day():
    f = FakeFetcher([(utc(2026, 12, 17, 12), 132, 90)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 21, 30)), PALETTES["night-teal"], fetch=f, particles=200)
    assert film.day_index(0) == 0                       # tonight's lead-in shows the first day's figure
    assert film.gusts[0].day == film.fc.days[0]
    last = film.n_frames - 1
    assert film.day_index(last) == len(film.fc.days) - 1


def test_calm_film_still_has_moving_particles():
    """No low under 1000 hPa and 3 m/s everywhere: the particles still show."""
    times = [RUN + timedelta(hours=h) for h in range(3, 133, 3)]
    calm = {t: {"u": np.full((26, 41), 3.0), "gust": np.full((26, 41), 5.0)} for t in times}
    f = FakeFetcher([(RUN, 132, 90)], calm)
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=2000)
    a, b = np.asarray(film.particle_layer(100)), np.asarray(film.particle_layer(140))
    assert (a[..., 3] > 20).sum() > 3000
    assert np.abs(a.astype(int) - b.astype(int)).sum() > 0


def test_isobars_are_labelled_with_their_pressure():
    """A pressure field falling 1 hPa per degree north (the tighter map holds fewer): labels are multiples of 4 hPa, clear of the words, over sea."""
    times = [RUN + timedelta(hours=h) for h in range(1, 133)]
    lat = np.linspace(65.0, 40.0, 26)[:, None] * np.ones((1, 41))
    fields = {t: {"mslp": 1060.0 - lat} for t in times}
    f = FakeFetcher([(RUN, 132, 90)], fields)
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    labels = film.isobar_labels(film.time_at(100))
    assert len(labels) >= 3
    land = film.box.land_mask()
    for x, y, text, _a in labels:
        assert int(text) % 4 == 0
        assert y > 560 and not land[int(y), int(x)]


def test_county_lines_drawn_on_land_only():
    f = FakeFetcher([(RUN, 132, 90)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    a = np.asarray(film.county_layer())[..., 3]
    land = film.box.coverage() > 0.01
    assert (a > 40).sum() > 5000
    assert (a[~land] > 40).sum() == 0


def test_changing_words_never_overlap(film3):
    """When the part of day or the day's gust changes, the old words fade out before the new ones fade in."""
    for k in range(film3.n_frames):
        slots = {}
        for w in film3._words(k):
            if w.alpha > 0.01:
                slots.setdefault(w.slot, set()).add(w.text)
        assert all(len(v) == 1 for v in slots.values()), (k, slots)


def test_timeline_dot_moves_across_the_days(film3):
    xs = [film3.timeline_x(k) for k in range(0, film3.n_frames, 30)]
    assert xs == sorted(xs) and 60 <= xs[0] and xs[-1] <= 1020
    assert xs[-1] - xs[0] > 600


def test_timeline_fills_the_width_for_two_days():
    f = FakeFetcher([(RUN, 51, 51)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    assert len(film.fc.days) == 2
    assert abs(film.timeline_x(film.n_frames - 1) - 1020) < 2
    assert len(film.slot_seq) == 2


def test_small_hours_belong_to_the_new_day():
    from film.render import part_of_day
    assert part_of_day(utc(2026, 12, 18, 2)) == "Early Friday"
    assert part_of_day(utc(2026, 12, 17, 22)) == "Thursday night"
    assert part_of_day(utc(2026, 12, 18, 9)) == "Friday morning"


def test_bright_day_matches_the_gust_day(film3):
    """The day in bold on the timeline is always the day whose gust is shown."""
    for k in range(film3.n_frames):
        bright = [s for s, seq in enumerate(film3.slot_seq) if seq[k][1]]
        assert bright == [film3.days_at[k]], k
        assert film3.slot_seq[bright[0]][k][0].replace("Early ", "").startswith(f"{film3.fc.days[bright[0]]:%A}")


def test_speed_wash_rises_with_wind():
    """Windy's coloured ground: the wind speed as a soft wash, clear in calm air, strongest in a storm."""
    times = [RUN + timedelta(hours=h) for h in range(3, 133, 3)]
    for ms, lo, hi in ((1.0, 0, 10), (25.0, 80, 255)):          # a storm's wash: 0.34 since the richer ground
        fields = {t: {"u": np.full((26, 41), ms), "gust": np.full((26, 41), ms)} for t in times}
        f = FakeFetcher([(RUN, 132, 90)], fields)
        film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=100)
        a = np.asarray(film.speed_layer(film.time_at(100)))[800:1200, 200:800, 3]
        assert lo <= np.median(a) <= hi, ms


def test_a_section_starts_exactly_where_the_long_render_is():
    """Parallel runners each render a section: a fresh film jumping to frame k draws the very same picture."""
    f = FakeFetcher([(RUN, 132, 90)])
    fc = load_forecast(f, utc(2026, 12, 17, 6, 20))
    a = Film(fc, PALETTES["night-teal"], fetch=f, particles=400)
    for k in range(0, 15):
        a.particle_layer(k)
    b = Film(fc, PALETTES["night-teal"], fetch=f, particles=400)
    assert np.array_equal(np.asarray(a.frame(15)), np.asarray(b.frame(15)))


def test_lows_glide():
    """A low whose model centres zigzag step to step moves along one smooth curve, close to the centres."""
    from film.lows import LowPath
    times = [RUN + timedelta(hours=3 * i) for i in range(12)]
    raw = {i: {"lon": -20 + 1.5 * i, "lat": 55 + (0.35 if i % 2 else -0.35), "hPa": 980 - i} for i in range(12)}
    path = LowPath(raw, times)
    pts = [path.at(RUN + timedelta(minutes=10 * m)) for m in range(0, 6 * 33)]
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    assert np.abs(np.diff(ys, 2)).max() < 0.004                        # no kinks: the zigzag is gone
    assert np.abs(np.diff(xs, 2)).max() < 0.004
    for i, c in raw.items():
        lon, lat, _ = path.at(times[i])
        assert abs(lat - c["lat"]) < 0.6 and abs(lon - c["lon"]) < 0.6  # still the model's low (within ~60 km)


def test_isobar_labels_never_pop():
    """A label fades in and out; one never appears or vanishes at full strength."""
    times = [RUN + timedelta(hours=h) for h in range(1, 133)]
    lat = np.linspace(65.0, 40.0, 26)[:, None] * np.ones((1, 41))
    lon = np.ones((26, 1)) * np.linspace(-20.0, 20.0, 41)[None, :]
    fields = {t: {"mslp": 1040.0 - 1.2 * lat + 0.15 * lon * np.sin(i / 9) + 0.12 * i}
              for i, t in enumerate(times)}
    f = FakeFetcher([(RUN, 132, 90)], fields)
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=100)
    prev, seen = film.isobar_labels(film.time_at(0)), 0
    for k in range(2, 540, 2):
        cur = film.isobar_labels(film.time_at(k))
        seen += len(cur)
        for x, y, text, a in cur:
            near = [q for q in prev if q[0] == x and q[2] == text and abs(q[1] - y) < 25]
            if not near:
                assert a < 0.35, (k, x, y, text, a)
        prev = cur
    assert seen > 200


def test_key_sits_at_the_foot(film3):
    """The key along the very bottom, clear of the UK (Rob: it may sit under Instagram's caption)."""
    words = [w for w in film3._words(300) if w.slot.startswith("key")]
    assert {w.text for w in words} >= {"Rain", "Wind"}
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for w in words:
        x0, y0, x1, y1 = d.textbbox(w.xy, w.text, font=w.font)
        assert 1760 <= y0 and y1 <= 1900 and 40 <= x0 and x1 <= 1040


def test_hourly_low_ignores_a_second_minimum():
    """Hourly centres hop to a second minimum for a few hours; the low keeps gliding along its own path."""
    from film.lows import LowPath
    times = [RUN + timedelta(hours=i) for i in range(36)]
    raw = {i: {"lon": -20 + 0.3 * i, "lat": 55.0, "hPa": 970.0} for i in range(36)}
    for i in (14, 15, 16, 17):
        raw[i] = {"lon": raw[i]["lon"] + 2.5, "lat": 56.6, "hPa": 971.0}
    path = LowPath(raw, times)
    pts = [path.at(RUN + timedelta(minutes=5 * m)) for m in range(0, 12 * 35)]
    ys = np.array([p[1] for p in pts])
    assert np.abs(ys - 55.0).max() < 0.3                                # never pulled towards the other minimum


def test_hourly_tracks_never_jump_between_minima():
    """A low that moves 240 km in an hour is a second minimum, not the same low: hourly tracks never join them."""
    from types import SimpleNamespace
    from film.lows import _km, low_tracks
    steps = [SimpleNamespace(valid=RUN + timedelta(hours=i), offset=f"h{i}") for i in range(40)]
    centres = {}
    for i in range(40):
        lat = 57.2 if i < 20 else 59.4                                   # the jump at hour 20 (about 240 km)
        centres[f"h{i}"] = [{"type": "L", "lon": -14 + 0.2 * i, "lat": lat, "hPa": 975.0}]
    for tr in low_tracks(steps, centres):
        ks = sorted(tr)
        assert all(_km(tr[a], tr[b]) < 160 for a, b in zip(ks, ks[1:]))


def test_the_weekend_film_is_titled_so():
    f = FakeFetcher([(RUN, 132, 132)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 12, 30), weekend=True), PALETTES["night-teal"], fetch=f,
                particles=100, satellite=False)
    assert film.title == "Your weekend forecast"
    words = {w.slot: w for w in film._words(300)}
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    x0, _, x1, _ = d.textbbox(words["title"].xy, words["title"].text, font=words["title"].font)
    assert 30 <= x0 and x1 <= 1050                                     # it fits the frame
    assert [words[f"day{i}"].text.split()[0] for i in (1, 2)] == ["Saturday", "Sunday"]
