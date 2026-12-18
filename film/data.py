"""The forecast, read from the public files Flood Forecast publishes (https://radarvps.floodforecast.co.uk).

ECMWF IFS (open data, CC BY 4.0): each run's mean sea level pressure grids and low centres, hourly rain rate, and the
10 m wind and gust grids 3-hourly. The decoders are those of the radarvps social jobs, ported; nothing is estimated.

The film covers whole London days from the next whole hour: today, tomorrow and the day after (or, with under
six hours of today left, tomorrow and the two days after it). It uses the newest
run whose own wind and gust grids reach the end of the last day; if none does, the run that reaches furthest, with
as many whole days as it covers.
"""

import gzip
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

LONDON = ZoneInfo("Europe/London")
BASE = "https://radarvps.floodforecast.co.uk"


class DataError(RuntimeError):
    pass


R2_DEV = "https://pub-a66d245f4fce4fcba892d7c0311b43ce.r2.dev"
MODELS = ("ukv", "dmi", "gfs", "ecmwf", "ukmo", "aifs", "aigfs", "arome")
FRAME_RE = re.compile(r"^(?P<run>(?:%s)/\d{8}T\d{4}Z)/(?P<file>[^/]+\.(?:png|svg))$" % "|".join(MODELS))
UA = {"User-Agent": "Mozilla/5.0 (warm-sector-forecast-film)"}


def _tag_of(filename):
    """Which writer's pack index holds a frame (radarvps frame_pack.tag_of, by the layer after the offset)."""
    stem = filename.rsplit(".", 1)[0]
    layer = stem.split("_", 1)[1] if "_" in stem else stem
    if layer.startswith(("wind_", "gust_")):
        return "wind"
    if layer.startswith("wbpt"):
        return "upper"
    if layer.startswith("ensp"):
        return "ens"
    if layer.startswith(("ptype_", "snow24_", "snowtot_", "snowdepth_")):
        return "snow"
    return "main"


def _urlopen(url, headers=None, timeout=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=timeout)


class Fetcher:
    """GETs from the public bucket with retries and an optional disk cache. A model frame stored in a pack (radarvps
    frame_pack: the run's frames back to back, with a gzipped index per writer) is read with a Range GET."""

    def __init__(self, base: str = BASE, cache_dir: str | None = None, retries: int = 4, opener=None, sleep=time.sleep):
        self.base, self.cache_dir, self.retries = base.rstrip("/"), cache_dir, retries
        self.open = opener or _urlopen
        self.sleep = sleep
        self.indexes = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _url(self, url):
        if url.startswith(R2_DEV):
            url = self.base + url[len(R2_DEV):]
        return url if url.startswith("http") else f"{self.base}/{url.lstrip('/')}"

    def _http(self, url, headers=None):
        """Bytes, or None for a 403/404; other faults retried, then DataError."""
        for k in range(self.retries + 1):
            try:
                with self.open(url, headers=headers, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                err = e
            except Exception as e:  # noqa: BLE001 - any network fault is retried
                err = e
            if k == self.retries:
                raise DataError(f"could not fetch {url}: {err}")
            self.sleep(min(60, 5 * 2 ** k))

    def _from_pack(self, url):
        key = url[len(self.base) + 1:] if url.startswith(self.base + "/") else ""
        m = FRAME_RE.match(key)
        if not m:
            return None
        run, filename = m.group("run"), m.group("file")
        ik = (run, _tag_of(filename))
        if ik not in self.indexes:
            body = self._http(f"{self.base}/{run}/pack/{ik[1]}.json")
            if body and body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            self.indexes[ik] = json.loads(body) if body else None
        idx = self.indexes[ik]
        ent = idx and (idx.get("files") or {}).get(filename)
        if not ent:
            return None
        pi, off, length, _ctype, enc = ent
        body = self._http(f"{self.base}/{run}/pack/{idx['packs'][pi]}", {"Range": f"bytes={off}-{off + length - 1}"})
        return gzip.decompress(body) if body and enc == "gzip" else body

    def _get(self, url):
        url = self._url(url)
        path = None
        if self.cache_dir:
            path = os.path.join(self.cache_dir, hashlib.sha1(url.encode()).hexdigest())
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    return fh.read()
        body = self._http(url)
        if body is None:
            body = self._from_pack(url)
        if body is not None and path:
            with open(path, "wb") as fh:
                fh.write(body)
        return body

    def json(self, url):
        b = self._get(url)
        return json.loads(b) if b else None

    def bytes(self, url):
        return self._get(url)


# ── decoders (radarvps jobs/social video.py and motion.py) ──────────────────────────────────────────────

def decode_val(png_bytes):
    """value_png.py's exact-value sidecar -> mm/h float32 (0 where there is no data)."""
    a = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"), dtype=np.int32)
    code = a[..., 0] * 256 + a[..., 1]
    v = np.where(code < 100, code / 100.0, np.where(code < 1090, 1 + (code - 100) / 10.0, 100.0 + (code - 1090)))
    v[a[..., 3] == 0] = 0
    return v.astype(np.float32)


def decode_mslp(png):
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), dtype=np.float32)
    hpa = 850.0 + (a[..., 0] * 256 + a[..., 1]) * 0.1
    hpa[a[..., 3] == 0] = np.nan
    return hpa


def decode_wind(png):
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), dtype=np.float32)
    u, v = (a[..., 0] - 128) * 0.5, (a[..., 1] - 128) * 0.5
    bad = a[..., 2] < 128
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v


def decode_gust(png):
    """Gust in m/s (nan where there is no data); row 0 is north."""
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float32)
    g = a[..., 0] * 0.5
    g[a[..., 2] < 128] = np.nan
    return g


def sample(grid, spec, lon, lat):
    """Bilinear sample of a north-up regular lat/lon grid (spec: west, east, south, north, nx, ny as cell centres)."""
    ny, nx = grid.shape
    fx = (lon - spec["west"]) / (spec["east"] - spec["west"]) * (nx - 1)
    fy = (spec["north"] - lat) / (spec["north"] - spec["south"]) * (ny - 1)
    fx = np.clip(fx, 0, nx - 1.001)
    fy = np.clip(fy, 0, ny - 1.001)
    x0, y0 = fx.astype(int), fy.astype(int)
    ax, ay = fx - x0, fy - y0
    g = np.nan_to_num(grid, nan=np.nanmean(grid))
    return (g[y0, x0] * (1 - ax) * (1 - ay) + g[y0, x0 + 1] * ax * (1 - ay) +
            g[y0 + 1, x0] * (1 - ax) * ay + g[y0 + 1, x0 + 1] * ax * ay)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def bracket(times, t):
    """(i0, i1, fraction) of t between the times either side of it, clamped at the ends."""
    if t <= times[0]:
        return 0, 0, 0.0
    for i in range(len(times) - 1):
        if times[i] <= t <= times[i + 1]:
            return i, i + 1, (t - times[i]).total_seconds() / (times[i + 1] - times[i]).total_seconds()
    return len(times) - 1, len(times) - 1, 0.0


def ease(times, t):
    """[(index, weight)]: t's blend of the steps around it on a Catmull-Rom curve through all of them, so a field
    passes through every step and its pace changes smoothly (a straight blend jolts at each step)."""
    i0, i1, a = bracket(times, t)
    if i0 == i1:
        return [(i0, 1.0)]
    n = len(times)
    a2, a3 = a * a, a * a * a
    ws = {}
    for i, w in ((i0 - 1, (-a + 2 * a2 - a3) / 2), (i0, (2 - 5 * a2 + 3 * a3) / 2),
                 (i1, (a + 4 * a2 - 3 * a3) / 2), (i1 + 1, (-a2 + a3) / 2)):
        j = min(max(i, 0), n - 1)
        ws[j] = ws.get(j, 0.0) + w
    return list(ws.items())


# ── the forecast ─────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Step:
    valid: datetime
    offset: str
    mslp: np.ndarray
    mslp_spec: dict
    u: np.ndarray
    v: np.ndarray
    wind_spec: dict
    gust: np.ndarray | None
    gust_spec: dict | None


@dataclass
class Pressure:
    valid: datetime
    offset: str
    mslp: np.ndarray
    mslp_spec: dict


@dataclass
class Forecast:
    run_label: str
    run_time: datetime
    start: datetime
    end: datetime
    days: list
    steps: list
    rain: list                      # [(valid, url of the _rate_val.png, canvas box S/W/N/E)]
    centres: dict = field(default_factory=dict)
    pressure: list = field(default_factory=list)   # [Pressure] hourly: isobars and lows move hour by hour
    weekend: bool = False                          # Friday to Sunday: "Your weekend forecast"


def _ts(s):
    return datetime.strptime(s, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)


def _floor3(t):
    return t.replace(minute=0, second=0, microsecond=0) - timedelta(hours=t.hour % 3)


def _ceil3(t):
    f = _floor3(t)
    return f if f == t else f + timedelta(hours=3)


def _day_end(start, n):
    """UTC time of London midnight at the end of the n-th London day counted from start's day."""
    d = start.astimezone(LONDON).date() + timedelta(days=n)
    return datetime(d.year, d.month, d.day, tzinfo=LONDON).astimezone(timezone.utc)


def _cover(wrun, need_from):
    """The last valid time up to which a wind run has wind and gust every 3 hours from need_from, or None."""
    t0 = _ts(wrun["run_ts"])
    have = {t0 + timedelta(hours=s["offset_hours"]) for s in wrun["steps"]
            if (s.get("wind") or {}).get("grid") and (s.get("gust") or {}).get("grid")}
    if need_from not in have:
        return None
    t = need_from
    while t + timedelta(hours=3) in have:
        t += timedelta(hours=3)
    return t


def load_forecast(f, now: datetime, days: int = 3, run_time: datetime | None = None, weekend: bool = False,
                  from_saturday: bool = False) -> Forecast:
    start = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    skip = 1 if _day_end(start, 1) - start < timedelta(hours=6) else 0   # too little of today left: begin tomorrow
    if weekend:                                   # the coming Friday to Sunday (this one's rest, made at the weekend)
        today = start.astimezone(LONDON).date()
        fri = today + timedelta(days=(4 - today.weekday()) % 7) if today.weekday() <= 4 else \
            today - timedelta(days=today.weekday() - 4)
        first_day = fri + timedelta(days=1) if from_saturday else fri       # a late film drops the Friday
        start = max(start, datetime(first_day.year, first_day.month, first_day.day, tzinfo=LONDON).astimezone(timezone.utc))
        skip = 0
        days = (fri + timedelta(days=2) - start.astimezone(LONDON).date()).days + 1
    first = _floor3(start)
    em = f.json("ecmwf_meta.json") or {}
    wm = f.json("wind/wind_meta.json") or {}
    wind_runs = {w["run_ts"]: w for w in wm.get("runs") or []}
    runs = sorted((r for r in em.get("runs") or [] if r.get("mslp_centres") and r.get("mslp_grid")
                   and r["run_ts"] in wind_runs), key=lambda r: r["run_ts"], reverse=True)
    if run_time is not None:                      # parallel runners all use the run the first one chose
        runs = [r for r in runs if _ts(r["run_ts"]) == run_time]
    covers = [(r, _cover(wind_runs[r["run_ts"]], first)) for r in runs]
    covers = [(r, c) for r, c in covers if c is not None]
    if not covers:
        raise DataError("no ECMWF run has wind and gusts from the start of the film")
    chosen = next(((r, c) for r, c in covers if c >= _ceil3(_day_end(start, skip + days))), None)
    if chosen is None:
        chosen = max(covers, key=lambda rc: rc[1])
        n = max((k for k in range(1, days + 1) if chosen[1] >= _ceil3(_day_end(start, skip + k))), default=0)
        if n == 0:
            raise DataError("no ECMWF run covers a whole day ahead")
        days = n
    run, _ = chosen
    end = _day_end(start, skip + days)
    t0 = _ts(run["run_ts"])
    wrun = wind_runs[run["run_ts"]]
    wsteps = {t0 + timedelta(hours=s["offset_hours"]): s for s in wrun["steps"]}
    msteps = {t0 + timedelta(hours=s["offset_hours"]): s for s in run["steps"]}

    steps = []
    t = first
    while t <= _ceil3(end):
        ms, ws = msteps.get(t), wsteps[t]
        mb = ms and (ms.get("mslp") or {}).get("grid") and f.bytes(ms["mslp"]["grid"])
        wb, gb = f.bytes(ws["wind"]["grid"]), f.bytes(ws["gust"]["grid"])
        if not (mb and wb and gb):
            raise DataError(f"missing grids for {t:%Y-%m-%d %H:%M}")
        u, v = decode_wind(wb)
        steps.append(Step(t, ms["offset"], decode_mslp(mb), run["mslp_grid"], u, v, wrun["wind_grid"],
                          decode_gust(gb), wrun["wind_grid"]))
        t += timedelta(hours=3)

    pressure = []
    for valid in sorted(msteps):
        if first - timedelta(hours=3) <= valid <= _ceil3(end) + timedelta(hours=3):
            ms = msteps[valid]
            mb = (ms.get("mslp") or {}).get("grid") and f.bytes(ms["mslp"]["grid"])
            if mb:
                pressure.append(Pressure(valid, ms["offset"], decode_mslp(mb), run["mslp_grid"]))

    c = run.get("canvas") or {}
    canvas = dict(S=float(c.get("lat_min", 43.0)), W=float(c.get("lon_min", -26.0)),
                  N=float(c.get("lat_max", 63.0)), E=float(c.get("lon_max", 17.0)))
    rain = []
    for s in run["steps"]:
        valid = t0 + timedelta(hours=s["offset_hours"])
        url = ((s.get("rainfall_rate") or {}).get("norm") or "").replace("_rate_norm.png", "_rate_val.png")
        if url and start - timedelta(hours=6) <= valid <= end + timedelta(hours=6):
            rain.append((valid, url, canvas))

    loc = t0.astimezone(LONDON)
    label = f"{t0:%H}Z {loc:%A} {loc.day} {loc:%B}"
    london_day0 = start.astimezone(LONDON).date() + timedelta(days=skip)
    return Forecast(label, t0, start, end, [london_day0 + timedelta(days=k) for k in range(days)], steps, rain,
                    f.json(run["mslp_centres"]) or {}, pressure, weekend)
