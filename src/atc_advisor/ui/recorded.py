"""Recorded traffic, moment by moment, with the alerts of the network (SI units).

At each moment the predictor only gets the last minute of each aircraft and the ones that passed
earlier. The recording also says what happened afterwards, so each alert can be judged.
"""

import math

import numpy as np

from ..alerts import RED, _plane, find_alerts
from ..prediction.feed import bad_feed
from ..prediction.windows import HORIZONS, N_PAST, STEP, cut, to_latlon
from ..rules import EN_ROUTE, Minima
from ..units import FT

AHEAD = round(HORIZONS[-1] / STEP)
VERTICAL = 900 * FT  # 1000 ft less the error of the data: ADS-B altitudes come in steps of 25 ft for each aircraft
MINIMA = Minima(EN_ROUTE.horizontal, VERTICAL)


def offers(advice):
    """What can be shown: the plans or, if there are none, the least bad one."""
    return advice.plans or ([advice.least_bad] if advice.least_bad else [])


class Recorded:
    def __init__(self, tracks, names, predictors, types=None, numbers=None, winds=None):
        """`predictors` is {label: Predictor}. They must share the network and the memory.

        `numbers(names, time)` returns the flight number of each aircraft at that time, or "". `winds` is a
        `WindMemory`, for the proposals and for the predictors that use it.
        """
        self.winds = winds
        self.numbers = numbers
        self.tracks, self.names, self.predictors, self.types = tracks, names, predictors, types or {}
        self.last = None, None
        self.start = min(t[0, 0] for t in tracks)
        self.end = max(t[-1, 0] for t in tracks)

    def moment(self, time):
        """Return (aircraft, {label: alerts}) at a time that is a multiple of STEP."""
        names, pieces, unwatched, windows, answers = self._watch(time)
        if not pieces:
            return unwatched, {label: [] for label in self.predictors}
        alerts = {label: [self._judged(a, time) for a in find_alerts(windows, *answer, MINIMA)] for label, answer in answers.items()}
        prediction = next(reversed(answers.values()))[0]
        lat, lon = to_latlon(prediction[:, :, :2], windows.now)
        watched = [
            self._aircraft(name, piece[N_PAST - 1], np.column_stack([lat[n], lon[n]]))
            | {"number": "" if windows.number is None else str(windows.number[n])}
            for n, (name, piece) in enumerate(zip(names, pieces))
        ]
        return watched + unwatched, alerts

    def wrong_clocks(self, time):
        """True if the positions of that moment cannot be trusted (see prediction/feed.py)."""
        *_, windows, _ = self._watch(time)
        return windows is not None and bool(bad_feed(windows).any())

    def proposal(self, time, a, b, margins="95"):
        """The resolver, for the red alert between `a` and `b`: (advice, {id: path of each plan}), or None without alert.

        Each path is (latitude, longitude) every 10 s, one dictionary for each plan of `offers`.
        """
        from ..joined import SETTINGS, problem_of, propose  # needs openap: the rest of the screen does not
        from ..optimization.resolver import fly

        *_, windows, answers = self._watch(time)
        prediction, margin = answers[margins]
        alerts = find_alerts(windows, prediction, margin, MINIMA)
        chosen = [x for x in alerts if x.level == RED and {x.a, x.b} == {a, b}]
        if not chosen:
            return None
        found = {}
        if self.winds is not None:
            blowing = self.winds.at(windows.now[:, 0], windows.now[:, 1], windows.now[:, 2], windows.altitude)
            found = {n: w for n, w in zip(windows.group, blowing) if np.isfinite(w).all()}
        problem = problem_of(chosen[0], alerts, windows, prediction, self.types, found, margin)
        advice, s = propose(problem), SETTINGS
        origin, paths = np.array([[0.0, *problem.centre, 0.0]]), []
        for plan in offers(advice):
            flown = {}
            for name, order in plan.manoeuvres.items():
                flight = problem.airspace.flights[name]
                back = tuple(fly(flight, None, None, s.horizon, 1.0, 0.0)[round(s.look_ahead)])
                east, north = fly(flight, order, back, s.horizon, 1.0, s.reaction)[:: int(STEP), :2].T
                lat, lon = to_latlon(np.column_stack([north, east])[None], origin)
                flown[name] = np.column_stack([lat[0], lon[0]])
            paths.append(flown)
        return advice, paths

    def _watch(self, time):
        """(names, last rows, aircraft that are too new, windows, {label: (prediction, margins)}). Keeps the last one."""
        if self.last[0] != time:
            self.last = time, self._predict(time)
        return self.last[1]

    def _predict(self, time):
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
            return names, pieces, unwatched, None, {}
        windows = cut(pieces, names, every=1)
        if self.numbers:
            windows.number = self.numbers(names, time)
        return names, pieces, unwatched, windows, {k: p(windows) for k, p in self.predictors.items()}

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
