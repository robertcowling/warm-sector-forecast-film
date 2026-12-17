import json
import os

import imageio_ffmpeg
import numpy as np
from PIL import Image

from film.data import load_forecast
from film.encode import encode, facts
from film.palettes import PALETTES
from film.render import Film
from tests.fake_bucket import FakeFetcher, utc


def _probe(path):
    gen = imageio_ffmpeg.read_frames(path)
    meta = next(gen)
    gen.close()
    return meta


def test_encode_short_clip(tmp_path):
    frames = (Image.fromarray(np.full((1920, 1080, 3), (i * 5) % 255, np.uint8)) for i in range(45))
    out = str(tmp_path / "clip.mp4")
    encode(frames, out, fps=30)
    meta = _probe(out)
    assert tuple(meta["size"]) == (1080, 1920)
    assert abs(meta["fps"] - 30) < 0.01
    assert abs(meta["duration"] - 1.5) < 0.1
    assert not meta.get("audio_codec")


def test_encode_with_audio_fades_to_the_film_length(tmp_path):
    tone = str(tmp_path / "tone.wav")
    import subprocess
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=5", tone], check=True)
    frames = (Image.fromarray(np.zeros((1920, 1080, 3), np.uint8)) for _ in range(60))
    out = str(tmp_path / "clip.mp4")
    encode(frames, out, fps=30, audio=tone)
    meta = _probe(out)
    assert meta.get("audio_codec")
    assert abs(meta["duration"] - 2.0) < 0.15


def test_meta_has_facts():
    f = FakeFetcher([(utc(2026, 12, 17, 0), 132, 90)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    m = facts(film)
    json.dumps(m)
    assert m["palette"] == "night-teal"
    assert len(m["gusts"]) == 3 and {"day", "mph", "place", "kind"} <= set(m["gusts"][0])
    assert m["days"] == ["2026-12-17", "2026-12-18", "2026-12-19"]
    assert m["deepest_low"]["hPa"] == 980
    assert m["title"] == "The next three days"


def test_cover_has_a_big_title_inside_the_grid_crop():
    f = FakeFetcher([(utc(2026, 12, 17, 0), 132, 90)])
    film = Film(load_forecast(f, utc(2026, 12, 17, 6, 20)), PALETTES["night-teal"], fetch=f, particles=200)
    img, boxes = film.cover(film.S // 2)
    assert img.size == (1080, 1920)
    big = [b for b in boxes if b[3] - b[1] >= 100]
    assert big and all(240 <= b[1] and b[3] <= 1680 for b in big)


def test_sections_join_into_one_film(tmp_path):
    from film.encode import join
    parts = []
    for i in range(3):
        p = str(tmp_path / f"part-{i}.mp4")
        encode((Image.fromarray(np.full((1920, 1080, 3), 40 * i, np.uint8)) for _ in range(20)), p, fps=30)
        parts.append(p)
    out = str(tmp_path / "film.mp4")
    join(parts, out)
    meta = _probe(out)
    assert abs(meta["duration"] - 2.0) < 0.1
