"""Lows near the UK followed from step to step (ported from radarvps jobs/social/video.py)."""

import math

import numpy as np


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


def low_tracks(steps, centres, region=(43.0, 66.0, -16.0, 10.0), keep=3, deep=1000, min_hours=12):
    """[{step index: centre}] for the `keep` deepest tracks that last at least `min_hours` and reach `deep` hPa."""
    gap = (steps[1].valid - steps[0].valid).total_seconds() / 3600 if len(steps) > 1 else 3.0
    need = max(4, int(round(min_hours / gap)))
    reach = 520 if gap >= 3 else 150                       # how far a low may move in a step (real lows: <100 km/h)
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
            if near and _km(near, prev) < reach:
                tr[i] = near
                used.add(id(near))
        tracks += [{i: c} for c in lows if id(c) not in used]
    tracks = [_clean_track(t) for t in tracks if len(t) >= need and min(c["hPa"] for c in t.values()) <= deep]
    tracks = [t for t in tracks if len(t) >= need]
    tracks.sort(key=lambda t: min(c["hPa"] for c in t.values()))
    return sorted(tracks[:keep], key=lambda t: min(t))


OUTLIER_LAM, OUTLIER_KM = 3e3, 90   # the heavy smoothing an hour-to-hour hop is judged against, and how far off it may be
SNAP_KM = 50          # how far smoothing may pull the drawn low off the model's centre (ECMWF grid ~ 10 km)


class LowPath:
    """A low's track as one smooth curve (Warm Sector's storm-map method, studio/six_panel smooth_track): a
    smoothing spline in km through its centres, as smooth as it can be while staying within SNAP_KM of every one,
    so the low glides at a steady pace instead of hopping step to step. Pressure on its own smooth curve."""

    def __init__(self, track, times):
        from scipy.interpolate import CubicSpline, make_smoothing_spline
        idx = sorted(track)
        self.t0 = times[idx[0]]
        self.first, self.last = times[idx[0]], times[idx[-1]]
        h = np.array([(times[i] - self.t0).total_seconds() / 3600 for i in idx])
        lat0 = float(np.mean([track[i]["lat"] for i in idx]))
        self.kx = 111.32 * math.cos(math.radians(lat0))
        x = np.array([track[i]["lon"] * self.kx for i in idx])
        y = np.array([track[i]["lat"] * 111.32 for i in idx])
        p = np.array([track[i]["hPa"] for i in idx])
        if len(idx) < 5:
            k = "natural"
            self.cx, self.cy, self.cp = (CubicSpline(h, v, bc_type=k) if len(idx) > 2 else
                                         (lambda q, v=v: np.interp(q, h, v)) for v in (x, y, p))
            return

        # hourly centres can hop to a second minimum for a few hours: drop centres far off a heavily smoothed
        # path (two passes), so the line follows the low itself
        keep = np.ones(len(h), bool)
        for _ in range(2):
            rx = make_smoothing_spline(h[keep], x[keep], lam=OUTLIER_LAM)
            ry = make_smoothing_spline(h[keep], y[keep], lam=OUTLIER_LAM)
            off = np.hypot(rx(h) - x, ry(h) - y)
            keep = off <= max(OUTLIER_KM, float(np.median(off[keep])) * 3)
            if keep.sum() < 5:
                keep[:] = True
                break
        h, x, y, p = h[keep], x[keep], y[keep], p[keep]

        def fit(lam):
            cx, cy = make_smoothing_spline(h, x, lam=lam), make_smoothing_spline(h, y, lam=lam)
            return cx, cy, float(np.max(np.hypot(cx(h) - x, cy(h) - y)))

        lo, hi = -2.0, 8.0                                  # log10 lam: the smoothest line within SNAP_KM
        best = fit(10 ** lo)
        for _ in range(30):
            mid = (lo + hi) / 2
            f = fit(10 ** mid)
            if f[2] <= SNAP_KM:
                best, lo = f, mid
            else:
                hi = mid
        self.cx, self.cy, _ = best
        self.cp = make_smoothing_spline(h, p, lam=10 ** min(lo, 3.0))

    def _h(self, t):
        return (t - self.t0).total_seconds() / 3600

    def at(self, t):
        """(lon, lat, hPa) at time t, or None outside the track."""
        if not (self.first <= t <= self.last):
            return None
        h = self._h(t)
        return float(self.cx(h)) / self.kx, float(self.cy(h)) / 111.32, float(self.cp(h))

    def line(self, t, every_h=0.5):
        """[(lon, lat)] along the curve from its start to t."""
        h1 = self._h(min(t, self.last))
        if h1 <= 0:
            return []
        hs = np.append(np.arange(0.0, h1, every_h), h1)
        return list(zip((self.cx(hs) / self.kx).tolist(), (self.cy(hs) / 111.32).tolist()))
