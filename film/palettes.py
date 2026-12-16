"""Pastel colourways for the film, one per film, rotating so two films in a row never share one.

Each is a whole palette: the sea (a soft gradient, top to bottom), the land, the coast line, a five-stop rain ramp
(light to heavy) and a five-stop wind ramp (calm to storm), and the ink for the words. The heavy end of each ramp is
kept dark enough to read on the land (3:1), and the ink on the sea (4.5:1).
"""

from dataclasses import dataclass
from datetime import date

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Palette:
    name: str
    sea_top: RGB
    sea_bottom: RGB
    land: RGB
    coast: RGB
    rain: list
    wind: list
    ink: RGB
    muted: RGB


PALETTES = {p.name: p for p in [
    Palette("sugared-almond", sea_top=(246, 222, 226), sea_bottom=(238, 212, 230), land=(255, 248, 240),
            coast=(196, 150, 160),
            rain=[(226, 214, 246), (200, 184, 240), (170, 150, 228), (138, 112, 208), (108, 78, 184)],
            wind=[(236, 196, 178), (240, 170, 140), (236, 140, 110), (214, 100, 86), (176, 62, 76)],
            ink=(84, 40, 62), muted=(140, 98, 116)),
    Palette("sea-glass", sea_top=(214, 238, 230), sea_bottom=(200, 228, 232), land=(250, 250, 240),
            coast=(128, 170, 162),
            rain=[(208, 222, 232), (170, 192, 212), (132, 160, 190), (98, 128, 166), (66, 96, 140)],
            wind=[(246, 228, 160), (248, 204, 120), (244, 172, 92), (230, 132, 64), (196, 90, 40)],
            ink=(30, 70, 72), muted=(82, 120, 120)),
    Palette("lavender-dusk", sea_top=(228, 220, 244), sea_bottom=(242, 222, 236), land=(252, 249, 252),
            coast=(160, 146, 190),
            rain=[(208, 220, 248), (176, 194, 242), (140, 164, 230), (104, 130, 212), (72, 96, 186)],
            wind=[(250, 214, 184), (246, 186, 160), (236, 150, 150), (214, 108, 132), (170, 66, 112)],
            ink=(58, 40, 90), muted=(116, 100, 146)),
    Palette("powder-blue", sea_top=(214, 230, 246), sea_bottom=(226, 236, 248), land=(253, 253, 255),
            coast=(120, 146, 190),
            rain=[(204, 228, 240), (166, 208, 230), (120, 182, 216), (76, 150, 196), (40, 114, 170)],
            wind=[(246, 220, 200), (244, 192, 176), (236, 156, 156), (212, 112, 140), (160, 70, 120)],
            ink=(28, 44, 86), muted=(90, 106, 140)),
]}

ORDER = ["sugared-almond", "sea-glass", "lavender-dusk", "powder-blue"]


def pick_palette(day: date) -> Palette:
    """Films go out every other day; consecutive films get consecutive colourways."""
    return PALETTES[ORDER[(day.toordinal() // 2) % len(ORDER)]]


def _lum(c: RGB) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: RGB, b: RGB) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
