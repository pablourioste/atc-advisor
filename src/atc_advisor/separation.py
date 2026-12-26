"""Find losses of separation along the paths that the aircraft will really fly (SI units).

`conflict.time_to_conflict` is exact for straight flight, but it cannot see that an aircraft is
turning or will level off. Here the engine flies a copy of the traffic, with its active
clearances, and each short piece of the paths is checked with that same exact function.

Checking only the sampled points could miss a short loss between two of them. Within one piece
the paths are treated as straight, and the horizontal minimum is widened by the largest possible
error of that approximation, so a horizontal loss is never missed.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .conflict import time_to_conflict
from .rules import EN_ROUTE

# A path with acceleration A leaves its chord by at most A dt^2 / 8. Two aircraft at 30 degrees
# of bank accelerate at most 5.7 m/s^2 each, plus speed changes: 12 m/s^2 between them.
MAX_RELATIVE_ACCELERATION = 12.0
# Two aircraft 1000 ft apart are legal, but a level is captured with an error of centimetres.
VERTICAL_TOLERANCE = 1.0  # m, assumed


@dataclass(frozen=True)
class Conflict:
    """A loss of separation. Times are seconds from now."""

    a: str
    b: str
    start: float
    end: float  # the look-ahead time if it has not finished by then
    distance: float  # smallest horizontal distance during the loss [m]


def predict(airspace, look_ahead, dt):
    """Fly a copy of the traffic. Return the ids and positions, shape (flights, times, 3)."""
    future = airspace.copy()
    ids = sorted(future.flights)
    path = []
    for step in range(round(look_ahead / dt) + 1):
        if step:
            future.advance(dt)
        states = [future.flights[i].state for i in ids]
        path.append([(s.x, s.y, s.altitude) for s in states])
    return ids, np.array(path, dtype=float).reshape(len(path), len(ids), 3).swapaxes(0, 1)


def find_conflicts(airspace, look_ahead=600.0, dt=1.0, minima=EN_ROUTE):
    """Return every predicted Conflict, the most urgent first."""
    if not dt > 0 or abs(look_ahead / dt - round(look_ahead / dt)) > 1e-9:
        raise ValueError("look_ahead must be a multiple of dt")
    return conflicts_along(*predict(airspace, look_ahead, dt), dt, minima)


def conflicts_along(ids, path, dt, minima=EN_ROUTE):
    """The same, for positions that are already known: shape (flights, times, 3)."""
    found = []
    for i, j in combinations(range(len(ids)), 2):
        found += _pair_conflicts(ids[i], ids[j], path[j] - path[i], dt, minima)
    return sorted(found, key=lambda c: c.start)


def _pair_conflicts(a, b, gap, dt, minima=EN_ROUTE):
    """`gap` is the relative position at every time, shape (times, 3)."""
    horizontal = minima.horizontal + MAX_RELATIVE_ACCELERATION * dt**2 / 8
    vertical = minima.vertical - VERTICAL_TOLERANCE

    # Discard at once the pieces that start too far away to lose separation before they end.
    move = np.diff(gap, axis=0)
    distance = np.linalg.norm(gap[:, :2], axis=1)
    near = distance[:-1] - np.linalg.norm(move[:, :2], axis=1) < horizontal
    near &= np.abs(gap[:-1, 2]) - np.abs(move[:, 2]) < vertical

    conflicts, zero = [], np.zeros(3)
    start = end = smallest = None
    for n in np.flatnonzero(near):
        limits = {"horizontal_min": horizontal, "vertical_min": vertical}
        velocity = move[n] / dt
        first = time_to_conflict(zero, zero, gap[n], velocity, look_ahead=dt, **limits)
        if first is None:
            continue
        # Fly the same piece backwards to know when the loss ends.
        last = dt - time_to_conflict(zero, zero, gap[n + 1], -velocity, look_ahead=dt, **limits)
        closest = _smallest_distance(gap[n], velocity, first, last)
        if end is not None and n * dt + first - end < 1e-6:  # it continues the previous piece
            end, smallest = n * dt + last, min(smallest, closest)
            continue
        if end is not None:
            conflicts.append(Conflict(a, b, start, end, smallest))
        start, end, smallest = n * dt + first, n * dt + last, closest
    if end is not None:
        conflicts.append(Conflict(a, b, start, end, smallest))
    return [Conflict(c.a, c.b, float(c.start), float(c.end), c.distance) for c in conflicts]


def _smallest_distance(gap, velocity, first, last):
    """Smallest horizontal distance on a straight piece between two times."""
    r, v = gap[:2], velocity[:2]
    speed_sq = float(v @ v)
    t = min(max(-float(r @ v) / speed_sq, first), last) if speed_sq else first
    return float(np.linalg.norm(r + v * t))
