"""The last six hours of real cloud for the opening: Meteosat's 10.8 micron infrared, full disc, every half hour.

From EUMETSAT's public view service (view.eumetsat.int, WMS layer msg_fes:ir108, the same source as radarvps's
storm_sat.py), in plain lat/lon over the whole disc (80 W to 80 E, 80 S to 80 N). Pictures are fetched several at
a time (the service takes about 20 s each), and only by a runner that draws the globe. Infrared looks the same by day and night: cold high cloud bright, the warm sea and
land dark. Only the cloud is kept (as an alpha), so the globe's own sea and land show through in the colourway.

Credit: "Contains modified EUMETSAT Meteosat data" (here, in the kicker: "Meteosat, EUMETSAT"). A picture the
service does not give is left out; with none at all the globe opens without cloud and no credit is claimed.
"""

import io
import sys
from datetime import timedelta

import numpy as np
from PIL import Image

from .data import DataError

WMS = "https://view.eumetsat.int/geoserver/wms"
DISC = (-80.0, 80.0, -80.0, 80.0, 2000, 2000)            # W, E, S, N, width, height (12.5 px a degree)
HOURS, STEP_MIN, DELAY_MIN = 6, 30, 45


def sat_times(now, hours=HOURS):
    """Half-hourly picture times over the `hours` before now, the last one at least DELAY_MIN old."""
    t = now - timedelta(minutes=DELAY_MIN)
    t = t.replace(minute=0 if t.minute < 30 else 30, second=0, microsecond=0)
    n = hours * 60 // STEP_MIN
    return [t - timedelta(minutes=STEP_MIN * k) for k in range(n, -1, -1)]


def url(t, box):
    W, E, S, N, w, h = box
    return (f"{WMS}?service=WMS&version=1.3.0&request=GetMap&layers=msg_fes:ir108&styles=&crs=EPSG:4326"
            f"&bbox={S},{W},{N},{E}&width={w}&height={h}&format=image/png&time={t:%Y-%m-%dT%H:%M:00Z}")


def cloud_alpha(rgba):
    """0..1 cloud from an infrared picture: grey above the warm ground rises to full for cold high tops."""
    v = rgba[..., 0].astype(np.float32)
    a = np.clip((v - 95.0) / 115.0, 0, 1)
    a = a * a * (3 - 2 * a)
    return a * (rgba[..., 3].astype(np.float32) / 255.0)


class Satellite:
    def __init__(self, fetch, now):
        self.fetch, self.times = fetch, sat_times(now)
        self._frames = None

    def _get(self, t, box):
        try:
            b = self.fetch.bytes(url(t, box))
        except DataError as e:
            print(f"satellite {t:%H:%M}: {e}", file=sys.stderr)
            return None
        if not b:
            print(f"satellite {t:%H:%M}: refused or missing (403/404)", file=sys.stderr)
            return None
        try:
            arr = np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))
        except Exception:  # noqa: BLE001 - an error page instead of a picture
            print(f"satellite {t:%H:%M}: not a picture: {b[:160]!r}", file=sys.stderr)
            return None
        return cloud_alpha(arr).astype(np.float32)

    def frames(self):
        """[(time, disc alpha, near alpha or None)], oldest first; empty if the service gave nothing."""
        if self._frames is None:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(7) as ex:
                discs = list(ex.map(lambda t: self._get(t, DISC), self.times))
            self._frames = [(t, d, None) for t, d in zip(self.times, discs) if d is not None]
            print(f"satellite: {len(self._frames)} of {len(self.times)} pictures", file=sys.stderr)
        return self._frames

    def at(self, w, lat, lon):
        """Cloud 0..1 at lat/lon arrays, w of the way (0..1) through the six hours, blending neighbouring pictures."""
        fr = self.frames()
        if not fr:
            return None
        x = min(max(w, 0.0), 1.0) * (len(fr) - 1)
        i = int(x)
        j = min(i + 1, len(fr) - 1)
        a = x - i
        out = self._sample(fr[i], lat, lon) * (1 - a)
        if a > 0:
            out += self._sample(fr[j], lat, lon) * a
        return out

    @staticmethod
    def _sample(frame, lat, lon):
        from scipy.ndimage import map_coordinates
        _, disc, near = frame

        def look(arr, box):
            W, E, S, N, _, _ = box
            h, w = arr.shape                                   # the picture's own size, whatever was served
            return map_coordinates(arr, [(N - lat) / (N - S) * h - 0.5, (lon - W) / (E - W) * w - 0.5],
                                   order=1, cval=0.0)
        return look(disc, DISC)
