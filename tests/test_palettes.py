from datetime import date, timedelta

from film.palettes import PALETTES, contrast, pick_palette


def test_four_palettes_named():
    assert set(PALETTES) == {"sugared-almond", "sea-glass", "lavender-dusk", "powder-blue"}


def test_rotation_never_repeats_on_consecutive_films():
    d = date(2026, 12, 17)
    for k in range(0, 60, 2):
        assert pick_palette(d + timedelta(days=k)) != pick_palette(d + timedelta(days=k + 2))


def test_rotation_uses_every_palette():
    d = date(2026, 12, 17)
    assert {pick_palette(d + timedelta(days=k)).name for k in range(0, 16, 2)} == set(PALETTES)


def test_text_and_heavy_ends_readable():
    for p in PALETTES.values():
        assert contrast(p.ink, p.sea_top) >= 4.5, p.name
        assert contrast(p.ink, p.sea_bottom) >= 4.5, p.name
        assert contrast(p.wind[-1], p.land) >= 3.0, p.name
        assert contrast(p.rain[-1], p.land) >= 3.0, p.name


def test_ramps_have_five_stops():
    for p in PALETTES.values():
        assert len(p.wind) == 5 and len(p.rain) == 5


def test_contrast_is_wcag():
    assert round(contrast((0, 0, 0), (255, 255, 255)), 1) == 21.0
    assert contrast((10, 20, 30), (10, 20, 30)) == 1.0
