"""A tiny in-memory copy of the radarvps bucket for tests: manifests and grid PNGs encoded the bucket's way."""

import io
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image

MSLP_SPEC = dict(west=-30.0, east=10.0, south=40.0, north=65.0, nx=41, ny=26, offset_hpa=850.0, scale_hpa=0.1,
                 order="north-up")
WIND_SPEC = dict(west=-30.0, east=10.0, south=40.0, north=65.0, nx=41, ny=26, order="north-up", offset=128,
                 scale_ms=0.5, height_m=10)
CANVAS = dict(id="europe", lon_min=-26, lon_max=42, lat_min=34, lat_max=63, width=60, height=40)


def png(a, mode):
    b = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def mslp_png(hpa):
    code = np.round((np.asarray(hpa, float) - 850) * 10).astype(int)
    return png(np.dstack([code // 256, code % 256, np.zeros_like(code), np.full_like(code, 255)]), "RGBA")


def wind_png(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return png(np.dstack([u * 2 + 128, v * 2 + 128, np.full(u.shape, 255), np.full(u.shape, 255)]), "RGBA")


def gust_png(g):
    g = np.asarray(g, float)
    return png(np.dstack([g * 2, np.zeros(g.shape), np.full(g.shape, 255)]), "RGB")


def val_png(mm):
    mm = np.asarray(mm, float)
    code = np.where(mm < 1, np.round(mm * 100), np.round(100 + (mm - 1) * 10)).astype(int)
    return png(np.dstack([code // 256, code % 256, np.zeros_like(code), np.full_like(code, 255)]), "RGBA")


def off(h):
    return f"PT{h:04d}H00M"


class FakeFetcher:
    """Serves a bucket with the given runs: [(run time, wind hours, gust hours)]. Every grid is uniform: 1000 hPa,
    a 10 m/s westerly, 15 m/s gusts, 1 mm/h rain, unless `fields` overrides a valid time."""

    def __init__(self, runs, fields=None):
        self.files, self.fields = {}, fields or {}
        em, wm = {"runs": []}, {"runs": []}
        ny, nx = MSLP_SPEC["ny"], MSLP_SPEC["nx"]
        for t0, wind_h, gust_h in sorted(runs, reverse=True):
            ts = t0.strftime("%Y%m%dT%H%MZ")
            steps = []
            for h in range(1, 133):
                valid = t0 + timedelta(hours=h)
                f = self.fields.get(valid, {})
                g = f"ecmwf/{ts}/{off(h)}_mslp_grid.png"
                self.files[g] = mslp_png(f.get("mslp", np.full((ny, nx), 1000.0)))
                r = f"ecmwf/{ts}/{off(h)}_rate_val.png"
                self.files[r] = val_png(f.get("rain", np.full((CANVAS["height"], CANVAS["width"]), 1.0)))
                steps.append({"offset": off(h), "offset_hours": h, "mslp": {"grid": g},
                              "rainfall_rate": {"norm": r.replace("_rate_val.png", "_rate_norm.png")}})
            self.files[f"ecmwf/{ts}/centres.json"] = {off(h): [{"type": "L", "lat": 58.0, "lon": -20.0 + h * 0.1,
                                                                "hPa": 980.0}] for h in range(3, 133, 3)}
            em["runs"].append({"run_ts": ts, "mslp_grid": MSLP_SPEC, "mslp_centres": f"ecmwf/{ts}/centres.json",
                               "canvas": CANVAS, "steps": steps})
            wsteps = []
            for h in range(3, wind_h + 1, 3):
                valid = t0 + timedelta(hours=h)
                f = self.fields.get(valid, {})
                w = f"wind/{ts}/{off(h)}_wind_grid.png"
                self.files[w] = wind_png(f.get("u", np.full((ny, nx), 10.0)), f.get("v", np.zeros((ny, nx))))
                s = {"offset": off(h), "offset_hours": h, "wind": {"grid": w}}
                if h <= gust_h:
                    gg = f"wind/{ts}/{off(h)}_gust_grid.png"
                    self.files[gg] = gust_png(f.get("gust", np.full((ny, nx), 15.0)))
                    s["gust"] = {"grid": gg}
                wsteps.append(s)
            wm["runs"].append({"run_ts": ts, "wind_grid": WIND_SPEC, "steps": wsteps})
        self.files["ecmwf_meta.json"] = em
        self.files["wind/wind_meta.json"] = wm

    def json(self, url):
        v = self.files.get(url)
        return v if isinstance(v, dict) else None

    def bytes(self, url):
        v = self.files.get(url)
        return v if isinstance(v, bytes) else None


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)
