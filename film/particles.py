"""The wind as a few thousand drifting particles, each leaving a long soft trail.

Slower than Flood Forecast's flow (0.07 px per frame for each mph, not 0.15), so the air drifts rather than streaks.
Trails are splatted bilinearly (anti-aliased without drawing at double size), fade towards the tail, and carry a
soft glow. A particle fades in over its first 20 frames and out over its last 20, so nothing pops. Colour follows
the wind speed at the particle's head on the palette's five-stop ramp, force 2 to force 10.
"""

import numpy as np
from PIL import Image, ImageFilter

MS_MPH = 2.23694
PX_PER_MPH = 0.07
FLOOR_MPH = 6.0                       # light air still drifts at this pace, its own direction kept
FADE = 20
GLOW_RADIUS, GLOW = 5, 0.7


def beaufort_mph(b):
    return 0.836 * b ** 1.5 * MS_MPH


RAMP_MPH = [beaufort_mph(b) for b in (2, 4, 6, 8, 10)]


def wind_px(u, v, box=None):
    """m/s on the film's half-resolution grid -> px per frame (east, down) at full resolution."""
    u = np.nan_to_num(np.asarray(u, dtype=np.float32))
    v = np.nan_to_num(np.asarray(v, dtype=np.float32))
    mph = np.hypot(u, v) * MS_MPH
    pace = np.maximum(mph, FLOOR_MPH) * PX_PER_MPH / np.maximum(mph, 1e-3)
    return (u * MS_MPH * pace).astype(np.float32), (-v * MS_MPH * pace).astype(np.float32)


class Flow:
    def __init__(self, size, n=6000, trail=40, life=(100, 180), seed=3):
        self.size, self.n, self.trail = size, n, trail
        self.rng = np.random.default_rng(seed)
        w, h = size
        self.x = self.rng.uniform(0, w, n).astype(np.float32)
        self.y = self.rng.uniform(0, h, n).astype(np.float32)
        self.life = self.rng.integers(life[0], life[1], n).astype(np.int32)
        self.lifespan = life
        self.age = (self.rng.random(n) * self.life).astype(np.int32)
        self.hist = np.repeat(np.stack([self.x, self.y], -1)[:, None, :], trail, 1).copy()

    def life_alpha(self):
        a = np.minimum(1.0, self.age / FADE) * np.minimum(1.0, (self.life - 1 - self.age) / FADE)
        return np.clip(a, 0.0, 1.0)

    def step(self, u_px, v_px):
        w, h = self.size
        xi = np.clip((self.x * 0.5).astype(np.int32), 0, u_px.shape[1] - 1)
        yi = np.clip((self.y * 0.5).astype(np.int32), 0, u_px.shape[0] - 1)
        self.x += u_px[yi, xi]
        self.y += v_px[yi, xi]
        self.age += 1
        self.hist[:, :-1] = self.hist[:, 1:]
        self.hist[:, -1, 0], self.hist[:, -1, 1] = self.x, self.y
        out = (self.x < -20) | (self.x >= w + 20) | (self.y < -20) | (self.y >= h + 20)
        dead = (self.age >= self.life) | out | ~np.isfinite(self.x)
        k = int(dead.sum())
        if k:
            self.x[dead] = self.rng.uniform(0, w, k)
            self.y[dead] = self.rng.uniform(0, h, k)
            self.age[dead] = 0
            self.life[dead] = self.rng.integers(self.lifespan[0], self.lifespan[1], k)
            self.hist[dead] = np.stack([self.x[dead], self.y[dead]], -1)[:, None, :]

    @staticmethod
    def ramp_colour(mph, ramp):
        mph = np.asarray(mph, dtype=np.float32)
        return np.stack([np.interp(mph, RAMP_MPH, [c[i] for c in ramp]) for i in range(3)], -1)

    def draw(self, speed_mph, ramp, alpha=0.85):
        """RGBA image of every trail; speed_mph is the half-resolution wind speed."""
        w, h = self.size
        hx = np.clip((self.hist[:, -1, 0] * 0.5).astype(np.int32), 0, speed_mph.shape[1] - 1)
        hy = np.clip((self.hist[:, -1, 1] * 0.5).astype(np.int32), 0, speed_mph.shape[0] - 1)
        head = speed_mph[hy, hx]
        col = self.ramp_colour(head, ramp)                                  # (n, 3)
        life = self.life_alpha() * alpha * np.interp(head, [5.0, 40.0], [0.55, 1.0])   # light air is fainter
        depth = np.minimum(self.age, self.trail - 1)                        # a young particle's trail is short
        j = np.arange(self.trail - 1)
        f = ((j + 1) / (self.trail - 1)) ** 1.3
        idxs, was, cols = [], [], []
        for s in (0.0, 0.5):
            px = self.hist[:, :-1, 0] * (1 - s) + self.hist[:, 1:, 0] * s          # (n, trail-1)
            py = self.hist[:, :-1, 1] * (1 - s) + self.hist[:, 1:, 1] * s
            a = life[:, None] * f[None, :] * (j[None, :] >= (self.trail - 1 - depth)[:, None])
            ok = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1) & (a > 0.004)
            px, py, a = px[ok], py[ok], a[ok]
            cc = np.broadcast_to(col[:, None, :], ok.shape + (3,))[ok]
            x0, y0 = px.astype(np.int32), py.astype(np.int32)
            fx, fy = px - x0, py - y0
            for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                               (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                idxs.append((y0 + dy) * w + (x0 + dx))
                was.append(a * wt)
                cols.append(cc)
        acc_a = np.zeros(w * h)
        acc_c = np.zeros((3, w * h))
        if idxs:
            idx, wa, cc = np.concatenate(idxs), np.concatenate(was), np.concatenate(cols)
            acc_a = np.bincount(idx, wa, w * h)
            for i in range(3):
                acc_c[i] = np.bincount(idx, wa * cc[:, i], w * h)
        A = np.minimum(1.0, acc_a)
        C = acc_c / np.maximum(acc_a, 1e-6)
        img = np.zeros((h, w, 4), np.uint8)
        img[..., :3] = np.clip(C.T.reshape(h, w, 3), 0, 255)
        img[..., 3] = (A.reshape(h, w) * 255).astype(np.uint8)
        sharp = Image.fromarray(img)
        glow = sharp.filter(ImageFilter.GaussianBlur(GLOW_RADIUS))
        ga = np.asarray(glow).copy()
        ga[..., 3] = (ga[..., 3] * GLOW).astype(np.uint8)
        out = Image.fromarray(ga)
        out.alpha_composite(sharp)
        return out
