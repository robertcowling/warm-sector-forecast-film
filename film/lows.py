"""Lows near the UK followed from step to step (ported from radarvps jobs/social/video.py)."""

import math


def _km(a, b):
    return math.hypot((a["lon"] - b["lon"]) * 111 * math.cos(math.radians((a["lat"] + b["lat"]) / 2)),
                      (a["lat"] - b["lat"]) * 111)


def _clean_track(track, max_off_km=220):
    """Drop a centre far off the line between the centres either side of it: the model's low can jump to a second
    minimum for a step and back."""
    pts = dict(track)
    idx = sorted(pts)
    changed = True
    while changed and len(idx) >= 3:
        changed = False
        for a, b, c in zip(idx, idx[1:], idx[2:]):
            w = (b - a) / (c - a)
            exp = {"lat": pts[a]["lat"] * (1 - w) + pts[c]["lat"] * w, "lon": pts[a]["lon"] * (1 - w) + pts[c]["lon"] * w}
            if _km(pts[b], exp) > max_off_km:
                del pts[b]
                idx.remove(b)
                changed = True
                break
    return pts


def low_tracks(steps, centres, region=(43.0, 66.0, -16.0, 10.0), keep=3, deep=1000):
    """[{step index: centre}] for the `keep` deepest tracks that span at least four steps and reach `deep` hPa."""
    S, N, Wl, E = region
    tracks = []
    for i, s in enumerate(steps):
        lows = [c for c in centres.get(s.offset) or [] if c["type"] == "L" and S <= c["lat"] <= N and Wl <= c["lon"] <= E]
        used = set()
        for tr in tracks:
            prev = tr.get(i - 1)
            if not prev:
                continue
            near = min((c for c in lows if id(c) not in used), key=lambda c: _km(c, prev), default=None)
            if near and _km(near, prev) < 520:
                tr[i] = near
                used.add(id(near))
        tracks += [{i: c} for c in lows if id(c) not in used]
    tracks = [_clean_track(t) for t in tracks if len(t) >= 4 and min(c["hPa"] for c in t.values()) <= deep]
    tracks = [t for t in tracks if len(t) >= 4]
    tracks.sort(key=lambda t: min(c["hPa"] for c in t.values()))
    return sorted(tracks[:keep], key=lambda t: min(t))
