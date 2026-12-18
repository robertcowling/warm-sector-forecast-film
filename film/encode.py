"""The MP4, the cover and the facts.

H.264 through the ffmpeg that imageio-ffmpeg bundles: yuv420p, BT.709, +faststart, 30 fps. Silent unless an audio
file is given; then it is cut to the film's length, evened out (loudness -14 LUFS) and faded out over the last two
seconds. A film must stay under 20 MB (the Shopify CDN the Instagram poster uses): if it is not, it is encoded
again a little more coarsely.
"""

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

import imageio_ffmpeg
from PIL import Image

from .data import LONDON
from .story import CITIES, city_windows

MAX_BYTES = 20 * 1024 * 1024 - 256 * 1024


def _ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()


def _video_args(crf):
    return ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart"]


def _audio_args(audio, seconds):
    if not audio:
        return [], ["-an"]
    fade = max(0.0, seconds - 2.0)
    return (["-i", audio],
            ["-map", "0:v", "-map", "1:a", "-t", f"{seconds:.3f}",
             "-af", f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=out:st={fade:.3f}:d=2",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])


def encode(frames, path, fps=30, audio=None, crf=20):
    """Write frames (PIL images, all one size) to an MP4; returns the number of frames."""
    frames = iter(frames)
    first = next(frames)
    w, h = first.size
    with tempfile.TemporaryDirectory() as tmp:
        video = os.path.join(tmp, "video.mp4") if audio else path
        p = subprocess.Popen([_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                              "-r", str(fps), "-i", "-", *_video_args(crf), "-an", video], stdin=subprocess.PIPE)
        p.stdin.write(first.convert("RGB").tobytes())
        n = 1
        for fr in frames:
            p.stdin.write(fr.convert("RGB").tobytes())
            n += 1
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        if audio:
            ins, outs = _audio_args(audio, n / fps)
            subprocess.run([_ffmpeg(), "-v", "error", "-y", "-i", video, *ins, "-c:v", "copy", *outs,
                            "-movflags", "+faststart", path], check=True)
    return n


def join(parts, path, audio=None, seconds=None):
    """Sections rendered on separate runners, joined end to end without re-encoding (all share one encoding);
    the audio, if any, laid over the whole."""
    with tempfile.TemporaryDirectory() as tmp:
        lst = os.path.join(tmp, "parts.txt")
        with open(lst, "w", encoding="utf8") as fh:
            for p in parts:
                fh.write(f"file '{os.path.abspath(p)}'\n")
        video = os.path.join(tmp, "video.mp4") if audio else path
        subprocess.run([_ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                        "-movflags", "+faststart", video], check=True)
        if audio:
            ins, outs = _audio_args(audio, seconds)
            subprocess.run([_ffmpeg(), "-v", "error", "-y", "-i", video, *ins, "-c:v", "copy", *outs,
                            "-movflags", "+faststart", path], check=True)


def shrink(path, crf):
    """Re-encode an MP4 more coarsely in place (audio copied)."""
    tmp = path + ".tmp.mp4"
    subprocess.run([_ffmpeg(), "-v", "error", "-y", "-i", path, *_video_args(crf), "-c:a", "copy", tmp], check=True)
    shutil.move(tmp, path)


def facts(film):
    """What is in the film, for the caption and the release notes: every figure a model value."""
    low = None
    for tr in film.tracks:
        for i, c in tr.items():
            if low is None or c["hPa"] < low["hPa"]:
                when = film.p_times[i].astimezone(LONDON)
                low = {"hPa": int(round(c["hPa"])), "when": f"{when:%A} {when:%H}:00", "lat": c["lat"], "lon": c["lon"]}
    return {
        "made": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "run": film.fc.run_label,
        "palette": film.p.name,
        "title": film.title,
        "days": [d.isoformat() for d in film.fc.days],
        "gusts": [{"day": g.day.isoformat(), "mph": g.mph, "place": g.place, "kind": g.kind} for g in film.gusts],
        "deepest_low": low,
        "seconds": round(film.n_video / film.fps, 2),
        "captions": film.captions() if film.fc.rain else [],
        "spoken": film.spoken() if film.fc.rain else [],
        "cities": ({d.isoformat(): [{"city": c[0], "window": w[0], "say": w[1], "kind": w[2]}
                                    for c, w in zip(CITIES, city_windows(film.stats(), d))] for d in film.fc.days}
                   if film.shopping and film.fc.rain else None),
        "wettest": dict(zip(("mm", "county"), film.stats().wettest())) if film.fc.rain else None,
        "day_starts_s": [round((film.lead + film.day_start(i)) / film.fps, 2) for i in range(len(film.fc.days))],
        "close_s": round((film.lead + film.S) / film.fps, 2),
    }


def write_part(film, out, i, n, crf=20, progress=print, stride=1, scale=1.0):
    """Section i of n (frames split evenly) as out/part-i.mp4. A rough render takes every `stride`th frame, played
    back at fps/stride so the film keeps its length, shrunk by `scale`."""
    os.makedirs(out, exist_ok=True)
    ks = list(range(0, film.n_video, stride))
    a, b = len(ks) * i // n, len(ks) * (i + 1) // n

    def frames():
        for j, k in enumerate(ks[a:b]):
            if j % 15 == 0:
                progress(f"  frame {k} (part {i}: {a}-{b - 1} of {len(ks)})")
            img = film.video_frame(k)
            if scale != 1.0:
                img = img.resize((int(img.width * scale) // 2 * 2, int(img.height * scale) // 2 * 2), Image.LANCZOS)
            yield img
    encode(frames(), os.path.join(out, f"part-{i}.mp4"), fps=film.fps / stride, crf=crf if scale == 1.0 else 26)
    return 0


def finish(film, out, parts, audio=None, crf=20, progress=print):
    """Join the sections into film.mp4 (under 20 MB), then cover.jpg and meta.json."""
    path = os.path.join(out, "film.mp4")
    join(parts, path, audio=audio, seconds=film.n_video / film.fps)
    while os.path.getsize(path) >= MAX_BYTES and crf < 35:
        crf += 3
        progress(f"  {os.path.getsize(path) / 1e6:.1f} MB: again at crf {crf}")
        shrink(path, crf)
    img, _ = film.cover(film.best_frame())
    img.save(os.path.join(out, "cover.jpg"), quality=92)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf8") as fh:
        json.dump(facts(film), fh, indent=1)
    progress(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")
    return 0


def write_outputs(film, out, audio=None, crf=20, progress=print):
    """film.mp4, cover.jpg and meta.json in `out`; returns 0."""
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "film.mp4")

    def frames():
        for k in range(film.n_video):
            if k % 60 == 0:
                progress(f"  frame {k}/{film.n_video}")
            yield film.video_frame(k)
    encode(frames(), path, fps=film.fps, audio=audio, crf=crf)
    while os.path.getsize(path) >= MAX_BYTES and crf < 35:
        crf += 3
        progress(f"  {os.path.getsize(path) / 1e6:.1f} MB: again at crf {crf}")
        shrink(path, crf)
    img, _ = film.cover(film.best_frame())
    img.save(os.path.join(out, "cover.jpg"), quality=92)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf8") as fh:
        json.dump(facts(film), fh, indent=1)
    progress(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")
    return 0
