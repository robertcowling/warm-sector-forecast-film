"""make_film.py: the Warm Sector forecast film.

    python make_film.py OUTDIR                          film.mp4, cover.jpg, meta.json
    python make_film.py OUTDIR --sheet                  sheet.jpg: the same moment in every colourway
    python make_film.py OUTDIR --stills 2,7,12          stills at those seconds (film's own colourway)
    python make_film.py OUTDIR --palette sea-glass      a colourway by name, not the day's rotation
"""

import argparse
import os
import sys
import time
from datetime import datetime, timezone

from PIL import Image

from film.data import DataError, Fetcher, LONDON, load_forecast
from film.palettes import PALETTES, pick_palette
from film.render import Film


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--palette", default="")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--stills", default="")
    ap.add_argument("--audio", default="")
    ap.add_argument("--seconds", type=float, default=18.0)
    ap.add_argument("--particles", type=int, default=8000)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--look", default="open", choices=["open", "chart", "serif"])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    now = datetime.now(timezone.utc)
    fetch = Fetcher(cache_dir=a.cache or None)
    try:
        fc = load_forecast(fetch, now)
    except DataError as e:
        print(f"no film: {e}", file=sys.stderr)
        return 2
    print(f"run {fc.run_label}; {fc.start:%a %H:%M} to {fc.end:%a %H:%M} UTC; days {[str(d) for d in fc.days]}")
    palette = PALETTES[a.palette] if a.palette else pick_palette(now.astimezone(LONDON).date())

    if a.sheet:
        film0 = None
        frames = []
        for p in PALETTES.values():
            film = Film(fc, p, seconds=a.seconds, fetch=fetch, particles=a.particles, look=a.look)
            k = film.best_frame() if film0 is None else film0.best_frame()
            film0 = film0 or film
            t = time.time()
            img = film.frame(k)
            print(f"  {p.name}: frame {k} in {time.time() - t:.1f}s")
            img.save(os.path.join(a.out, f"still-{p.name}.jpg"), quality=92)
            frames.append(img)
        w, h = frames[0].size
        sheet = Image.new("RGB", (len(frames) * (w // 2 + 20) - 20, h // 2), "white")
        for i, f in enumerate(frames):
            sheet.paste(f.resize((w // 2, h // 2), Image.LANCZOS), (i * (w // 2 + 20), 0))
        sheet.save(os.path.join(a.out, "sheet.jpg"), quality=90)
        print(os.path.join(a.out, "sheet.jpg"))
        return 0

    film = Film(fc, palette, seconds=a.seconds, fetch=fetch, particles=a.particles, look=a.look)
    if a.stills:
        for s in a.stills.split(","):
            k = min(film.n_frames - 1, int(round(float(s) * film.fps)))
            film.frame(k).save(os.path.join(a.out, f"still-{palette.name}-{a.look}-{s}s.jpg"), quality=92)
        return 0
    from film.encode import write_outputs
    return write_outputs(film, a.out, audio=a.audio or None)


if __name__ == "__main__":
    sys.exit(main())
