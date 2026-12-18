from datetime import date, timedelta

from film.palettes import PALETTES, contrast, pick_palette

NIGHT = [p for n, p in PALETTES.items() if n != "paper"]


def test_four_palettes_named():
    assert set(PALETTES) == {"night-blue", "night-plum", "night-teal", "night-rose", "paper"}


def test_rotation_never_repeats_on_consecutive_films():
    d = date(2026, 12, 17)
    for k in range(0, 60, 2):
        assert pick_palette(d + timedelta(days=k)) != pick_palette(d + timedelta(days=k + 7))   # weekly films


def test_rotation_uses_every_palette():
    d = date(2026, 12, 17)
    assert {pick_palette(d + timedelta(days=k)).name for k in range(0, 28, 7)} == set(PALETTES) - {"paper"}


def test_text_and_heavy_ends_readable():
    for p in NIGHT:
        assert contrast(p.ink, p.sea_top) >= 4.5, p.name
        assert contrast(p.ink, p.sea_bottom) >= 4.5, p.name
        assert contrast(p.wind[0], p.land) >= 3.0, p.name          # the particles read on land
        assert contrast(p.rain[-1], p.land) >= 3.0, p.name


def test_ramps_have_five_stops():
    for p in NIGHT:
        assert len(p.wind) == 5 and len(p.rain) == 5


def test_contrast_is_wcag():
    assert round(contrast((0, 0, 0), (255, 255, 255)), 1) == 21.0
    assert contrast((10, 20, 30), (10, 20, 30)) == 1.0


def test_night_ground_with_light_particles():
    """Flood Forecast's look in pastels: a deep sea, pale light-wind particles that glow on it."""
    for p in NIGHT:
        assert sum(p.sea_top) < 300 and sum(p.sea_bottom) < 330, p.name
        assert contrast(p.wind[0], p.sea_top) >= 7, p.name
        assert contrast(p.land, p.sea_top) >= 1.4, p.name           # land reads apart from the sea


def test_rain_stands_apart_from_the_sea():
    """Rain is the only strong colour on the map: even light rain reads against the sea and the land."""
    for p in NIGHT:
        assert contrast(p.rain[0], p.sea_bottom) >= 3.0, p.name
        assert contrast(p.rain[0], p.land) >= 1.8, p.name


def test_paper_is_light_and_readable():
    p = PALETTES["paper"]
    assert sum(p.sea_top) > 600
    assert contrast(p.ink, p.sea_top) >= 4.5
    assert contrast(p.wind[0], p.land) >= 3
