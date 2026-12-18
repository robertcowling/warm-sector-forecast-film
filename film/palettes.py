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
    Palette("night-blue", sea_top=(24, 34, 80), sea_bottom=(32, 42, 98), land=(66, 80, 138),
            coast=(172, 198, 248),
            rain=[(132, 214, 206), (150, 222, 196), (176, 180, 240), (222, 160, 228), (255, 194, 218)],
            wind=[(236, 240, 250), (236, 240, 250), (252, 228, 168), (250, 182, 150), (246, 140, 172)],
            ink=(248, 242, 232), muted=(188, 198, 224)),
    Palette("night-plum", sea_top=(48, 28, 76), sea_bottom=(60, 34, 92), land=(102, 74, 138),
            coast=(228, 188, 242),
            rain=[(132, 212, 210), (150, 222, 200), (176, 182, 242), (222, 162, 230), (255, 194, 218)],
            wind=[(244, 238, 250), (244, 238, 250), (252, 226, 172), (250, 184, 160), (242, 142, 180)],
            ink=(250, 242, 240), muted=(208, 190, 216)),
    Palette("night-teal", sea_top=(14, 52, 68), sea_bottom=(18, 64, 82), land=(50, 100, 112),
            coast=(150, 232, 220),
            rain=[(176, 184, 244), (190, 172, 244), (210, 160, 236), (238, 160, 218), (255, 198, 208)],
            wind=[(236, 250, 244), (236, 250, 244), (252, 234, 172), (250, 192, 152), (244, 146, 162)],
            ink=(244, 248, 240), muted=(178, 212, 206)),
    Palette("night-rose", sea_top=(62, 28, 60), sea_bottom=(78, 34, 72), land=(120, 78, 110),
            coast=(248, 192, 214),
            rain=[(132, 212, 210), (150, 222, 200), (178, 184, 242), (214, 166, 232), (250, 196, 172)],
            wind=[(252, 242, 238), (252, 242, 238), (252, 228, 172), (250, 188, 152), (244, 154, 132)],
            ink=(252, 244, 236), muted=(222, 198, 206)),
]}


PALETTES["paper"] = Palette(
    # Warm Sector's paper look: a rose-pink sea round cream land, a plum coast and ink, rain in sea-glass teal
    # through cobalt to indigo (the colours the pink sea does not have), wind in deep plum
    "paper", sea_top=(247, 212, 224), sea_bottom=(240, 198, 214), land=(255, 251, 245), coast=(104, 44, 92),
    rain=[(64, 196, 190), (38, 150, 206), (44, 96, 204), (84, 62, 186), (50, 24, 120)],
    wind=[(120, 40, 112), (120, 40, 112), (196, 70, 70), (212, 60, 98), (146, 40, 140)],
    ink=(56, 24, 50), muted=(128, 80, 116))

ORDER = ["night-blue", "night-plum", "night-teal", "night-rose"]


def pick_palette(day: date) -> Palette:
    """The film goes out weekly (the weekend forecast); each week gets the next colourway."""
    return PALETTES[ORDER[(day.toordinal() // 7) % len(ORDER)]]


def _lum(c: RGB) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: RGB, b: RGB) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
