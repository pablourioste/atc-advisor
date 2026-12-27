"""Recorded traffic, moment by moment, with the alerts of the network (SI units).

At each moment the predictor only gets the last minute of each aircraft and the ones that passed
earlier. The recording also says what happened afterwards, so each alert can be judged.
"""

import math

import numpy as np

from ..alerts import _plane, find_alerts
from ..prediction.windows import HORIZONS, N_PAST, STEP, cut, to_latlon
from ..rules import EN_ROUTE, Minima
from ..units import FT

AHEAD = round(HORIZONS[-1] / STEP)
VERTICAL = 900 * FT  # 1000 ft less the error of the data: ADS-B altitudes come in steps of 25 ft for each aircraft
MINIMA = Minima(EN_ROUTE.horizontal, VERTICAL)


class Recorded:
    def __init__(self, tracks, names, predictors, types=None, numbers=None):
        """`predictors` is {label: Predictor}. They must share the network and the memory.

        `numbers(names, time)` returns the flight number of each aircraft at that time, or "".
        """
        self.numbers = numbers
        self.tracks, self.names, self.predictors, self.types = tracks, names, predictors, types or {}
        self.start = min(t[0, 0] for t in tracks)
        self.end = max(t[-1, 0] for t in tracks)

    def moment(self, time):
        """Return (aircraft, {label: alerts}) at a time that is a multiple of STEP."""
        pieces, names, unwatched = [], [], []
        for track, name in zip(self.tracks, self.names):
            i = round((time - track[0, 0]) / STEP)
            if not 0 <= i < len(track):
                continue
            if i < N_PAST - 1:
                unwatched.append(self._aircraft(name, track[i], None))
                continue
            # The future is hidden: `cut` needs those rows, and here they are empty.
            hidden = np.full((AHEAD, track.shape[1]), np.nan)
            pieces.append(np.vstack([track[i - N_PAST + 1 : i + 1], hidden]))
            names.append(name)
        if not pieces:
            return unwatched, {label: [] for label in self.predictors}
        windows, alerts = cut(pieces, names, every=1), {}
        if self.numbers:
            windows.number = self.numbers(names, time)
        for label, predictor in self.predictors.items():
            prediction, margins = predictor(windows)
            alerts[label] = [self._judged(a, time) for a in find_alerts(windows, prediction, margins, MINIMA)]
        lat, lon = to_latlon(prediction[:, :, :2], windows.now)
        watched = [
            self._aircraft(name, piece[N_PAST - 1], np.column_stack([lat[n], lon[n]]))
            | {"number": "" if windows.number is None else str(windows.number[n])}
            for n, (name, piece) in enumerate(zip(names, pieces))
        ]
        return watched + unwatched, alerts

    def _aircraft(self, name, row, path):
        return {"id": name, "type": self.types.get(name, ""), "row": row, "path": path}

    def _judged(self, alert, time):
        now = self._really(alert.a, alert.b, time, 0)
        return {"alert": alert, "now": now, "really": self._really(alert.a, alert.b, time, AHEAD)}

    def _really(self, a, b, time, rows):
        """What the recording says of a pair in the next `rows` rows.

        Returns {"distance", "height"} at the moment with the smallest separation, comparing both
        with the minima, and "complete": False if one of them left the recording before.
        """
        first, second = self._rows(a, time, rows), self._rows(b, time, rows)
        n = min(len(first), len(second))
        first, second = first[:n], second[:n]
        gaps = [_plane(q[1:2], q[2:3], p[1], p[2]) for p, q in zip(first, second)]
        distance = np.array([math.hypot(x[0], y[0]) for x, y in gaps])
        height = np.abs(first[:, 3] - second[:, 3])
        k = int(np.argmin(np.maximum(distance / EN_ROUTE.horizontal, height / VERTICAL)))
        return {"distance": float(distance[k]), "height": float(height[k]), "complete": n == rows + 1}

    def _rows(self, name, time, rows):
        for track, other in zip(self.tracks, self.names):
            i = round((time - track[0, 0]) / STEP)
            if other == name and 0 <= i < len(track):
                return track[i : i + rows + 1]
        raise KeyError(name)
