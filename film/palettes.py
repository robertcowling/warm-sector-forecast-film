"""Night colourways for the film: a deep sea and land with pastel particles and rain glowing on them (Flood
Forecast's look, softened). One per film, one per film, rotating so two films in a row never share one.

Each is a whole palette: the sea (a soft gradient, top to bottom), the land, the coast line, a five-stop rain ramp
(light to heavy) and a five-stop wind ramp (near-white in light air, coloured as the wind strengthens), and the ink for the words. The heavy end of each ramp is
kept bright enough to read on the land (3:1), and the ink on the sea (4.5:1).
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
    Palette("night-blue", sea_top=(26, 38, 72), sea_bottom=(36, 46, 88), land=(70, 84, 124),
            coast=(164, 186, 228),
            rain=[(64, 86, 140), (84, 106, 172), (118, 126, 204), (168, 136, 212), (226, 160, 222)],
            wind=[(236, 240, 250), (236, 240, 250), (252, 228, 168), (250, 182, 150), (246, 140, 172)],
            ink=(248, 242, 232), muted=(188, 198, 224)),
    Palette("night-plum", sea_top=(44, 30, 62), sea_bottom=(56, 36, 76), land=(96, 76, 120),
            coast=(214, 180, 224),
            rain=[(92, 70, 132), (112, 86, 172), (142, 102, 204), (192, 122, 212), (238, 152, 212)],
            wind=[(244, 238, 250), (244, 238, 250), (252, 226, 172), (250, 184, 160), (242, 142, 180)],
            ink=(250, 242, 240), muted=(208, 190, 216)),
    Palette("night-teal", sea_top=(16, 46, 56), sea_bottom=(22, 56, 68), land=(54, 90, 98),
            coast=(150, 214, 206),
            rain=[(40, 92, 124), (52, 112, 164), (92, 122, 204), (152, 132, 212), (222, 152, 222)],
            wind=[(236, 250, 244), (236, 250, 244), (252, 234, 172), (250, 192, 152), (244, 146, 162)],
            ink=(244, 248, 240), muted=(178, 212, 206)),
    Palette("night-rose", sea_top=(54, 32, 50), sea_bottom=(68, 38, 58), land=(108, 78, 98),
            coast=(234, 188, 204),
            rain=[(92, 72, 122), (112, 92, 162), (142, 112, 204), (192, 132, 212), (240, 162, 212)],
            wind=[(252, 242, 238), (252, 242, 238), (252, 228, 172), (250, 188, 152), (244, 154, 132)],
            ink=(252, 244, 236), muted=(222, 198, 206)),
]}

ORDER = ["night-blue", "night-plum", "night-teal", "night-rose"]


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
