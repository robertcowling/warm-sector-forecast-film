"""make_film.py: the Warm Sector forecast film.

    python make_film.py OUTDIR                          film.mp4, cover.jpg, meta.json
    python make_film.py OUTDIR --sheet                  sheet.jpg: the same moment in every colourway
    python make_film.py OUTDIR --stills 2,7,12          stills at those seconds (film's own colourway)
    python make_film.py OUTDIR --palette night-teal      a colourway by name, not the day's rotation
"""

import argparse
import glob
import json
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
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--particles", type=int, default=9000)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--weekend", action="store_true", help="Your weekend forecast: the coming Friday to Sunday")
    ap.add_argument("--shopping", action="store_true", help="Last Christmas shopping weekend: paper look, city dry windows")
    ap.add_argument("--stride", type=int, default=1, help="a rough render: every nth frame, played back to the same length")
    ap.add_argument("--scale", type=float, default=1.0, help="a rough render: frames shrunk by this")
    ap.add_argument("--sat", action="store_true", help="start on Saturday (Friday is over by the time it is posted)")
    ap.add_argument("--plan", action="store_true", help="print the film's start time, run and colourway as JSON")
    ap.add_argument("--now", default="", help="the planned start time (ISO), so every runner makes the same film")
    ap.add_argument("--run", default="", help="the planned ECMWF run (ISO)")
    ap.add_argument("--part", default="", help="render section i of n frames, e.g. 2/6, to OUT/part-2.mp4")
    ap.add_argument("--finish", default="", help="join these sections (a folder of part-*.mp4) and write the cover")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    now = datetime.fromisoformat(a.now) if a.now else datetime.now(timezone.utc)
    fetch = Fetcher(cache_dir=a.cache or None)
    try:
        fc = load_forecast(fetch, now, run_time=datetime.fromisoformat(a.run) if a.run else None, weekend=a.weekend or a.shopping, from_saturday=a.sat)
    except DataError as e:
        print(f"no film: {e}", file=sys.stderr)
        return 2
    print(f"run {fc.run_label}; {fc.start:%a %H:%M} to {fc.end:%a %H:%M} UTC; days {[str(d) for d in fc.days]}",
          file=sys.stderr)
    palette = (PALETTES[a.palette] if a.palette else PALETTES["paper"] if a.shopping
               else pick_palette(now.astimezone(LONDON).date()))

    if a.sheet:
        film0 = None
        frames = []
        for p in PALETTES.values():
            film = Film(fc, p, seconds=a.seconds, fetch=fetch, particles=a.particles, made=now, shopping=a.shopping)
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

    if a.plan:
        print(json.dumps({"now": now.isoformat(), "run": fc.run_time.isoformat(), "palette": palette.name}))
        return 0
    film = Film(fc, palette, seconds=a.seconds, fetch=fetch, particles=a.particles, made=now, shopping=a.shopping)
    if a.part:
        from film.encode import write_part
        i, n = (int(v) for v in a.part.split("/"))
        return write_part(film, a.out, i, n, stride=a.stride, scale=a.scale)
    if a.finish:
        from film.encode import finish
        parts = sorted(glob.glob(os.path.join(a.finish, "**", "part-*.mp4"), recursive=True),
                       key=lambda p: int(os.path.basename(p)[5:-4]))
        print(f"joining {len(parts)} sections")
        return finish(film, a.out, parts, audio=a.audio or None)
    if a.stills:
        for s in a.stills.split(","):
            k = min(film.n_video - 1, int(round(float(s) * film.fps)))
            film.video_frame(k).save(os.path.join(a.out, f"still-{palette.name}-{s}s.jpg"), quality=92)
        return 0
    from film.encode import write_outputs
    return write_outputs(film, a.out, audio=a.audio or None)


if __name__ == "__main__":
    sys.exit(main())
