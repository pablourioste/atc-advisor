"""Alerts for real traffic: the trajectory network joined to the exact detector.

RED     the expected paths lose separation: "it will happen".
YELLOW  they do if the errors use up the margins: "it could happen". Only for the next two minutes,
        because further away the margins are so large that almost everything is yellow. The horizontal
        and the vertical margin share one budget: all of one, or half of each, but never all of both,
        because two rare errors at the same time are much rarer. `need` says how much of the budget
        it takes, so the ones that need little can be shown first.

The network only predicts. Separation is always decided by `conflict.time_to_conflict`, along
the whole path and not only at the predicted instants: head-on aircraft close 15 NM in a minute.
"""

from dataclasses import dataclass

import numpy as np

from .conflict import time_to_conflict
from .prediction.windows import EARTH, HORIZONS, to_latlon
from .rules import EN_ROUTE, Minima

RED, YELLOW = "red", "yellow"
PARTS = 8  # the budget of the margins is spent in eighths


@dataclass(frozen=True)
class Alert:
    a: str
    b: str
    level: str
    start: float  # seconds until separation is, or could be, lost
    need: float = 0.0  # share of the margins that the errors must use up: 0 for red, up to 1 for yellow


def find_alerts(windows, prediction, margins, minima=EN_ROUTE, yellow_until=120.0):
    """Return the alerts for aircraft observed at the same time, the most urgent first.

    `prediction` has shape (aircraft, horizons, 3) and `margins` (aircraft, horizons, 2).
    """
    n = len(windows)
    times = np.array([0.0, *HORIZONS])
    lat, lon = to_latlon(prediction[:, :, :2], windows.now)
    lat = np.column_stack([windows.now[:, 1], lat])
    lon = np.column_stack([windows.now[:, 2], lon])
    height = np.column_stack([windows.altitude, windows.altitude[:, None] + prediction[:, :, 2]])
    margins = np.concatenate([np.zeros((n, 1, 2)), margins], axis=1)

    alerts = []
    for i in range(n):
        # Every pair once, in a plane around aircraft i.
        x, y = _plane(lat[i:], lon[i:], lat[i, 0], lon[i, 0])
        path = np.stack([x, y, height[i:]], axis=-1)
        gap = path[1:] - path[0]
        both = np.hypot(margins[i + 1 :], margins[i])  # independent errors add as squares
        for j in np.flatnonzero(_can_meet(gap, both, minima)):
            level, start, need = _worst(gap[j], both[j], times, minima, yellow_until)
            if level:
                alerts.append(Alert(windows.group[i], windows.group[i + 1 + j], level, start, need))
    return sorted(alerts, key=lambda alert: (alert.level != RED, alert.start))


def _worst(gap, margin, times, minima, yellow_until):
    red = _first_loss(gap, times, minima)
    if red is not None:
        return RED, red, 0.0
    soon = times <= yellow_until
    gap, times, margin = gap[soon], times[soon], margin[soon]
    if _first_loss(gap, times, minima, margin) is None:  # not even with all of both: the usual case
        return None, None, None
    starts = [s for s in _spend(PARTS, gap, times, minima, margin) if s is not None]
    if not starts:
        return None, None, None
    spent = next(n for n in range(PARTS + 1) if any(s is not None for s in _spend(n, gap, times, minima, margin)))
    return YELLOW, min(starts), spent / PARTS


def _spend(spent, gap, times, minima, margin):
    """First loss for each way to share `spent` parts between the horizontal and the vertical margin."""
    for n in range(spent + 1):
        yield _first_loss(gap, times, minima, margin * (np.array([n, spent - n]) / PARTS))


def _first_loss(gap, times, minima, margin=None):
    """First time below the minima on a path made of straight pieces, or None."""
    for k in range(len(times) - 1):
        extra = np.zeros(2) if margin is None else np.maximum(margin[k], margin[k + 1])
        dt = times[k + 1] - times[k]
        start = time_to_conflict(
            np.zeros(3),
            np.zeros(3),
            gap[k],
            (gap[k + 1] - gap[k]) / dt,
            look_ahead=dt,
            horizontal_min=minima.horizontal + extra[0],
            vertical_min=minima.vertical + extra[1],
        )
        if start is not None:
            return float(times[k] + start)
    return None


def _can_meet(gap, margin, minima):
    """Quickly discard pairs that cannot get close in any piece. It never discards a real one."""
    distance = np.linalg.norm(gap[:, :, :2], axis=2)
    step = np.linalg.norm(np.diff(gap[:, :, :2], axis=1), axis=2)
    nearest = np.minimum(distance[:, :-1], distance[:, 1:]) - step / 2
    return (nearest < minima.horizontal + np.maximum(margin[:, :-1, 0], margin[:, 1:, 0])).any(axis=1)


def _plane(lat, lon, lat0, lon0):
    """Azimuthal equidistant (east, north) around a point."""
    dlon = lon - lon0
    h = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin(dlon / 2) ** 2
    distance = 2 * EARTH * np.arcsin(np.sqrt(np.minimum(h, 1.0)))
    bearing = np.arctan2(
        np.sin(dlon) * np.cos(lat), np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dlon)
    )
    return distance * np.sin(bearing), distance * np.cos(bearing)
