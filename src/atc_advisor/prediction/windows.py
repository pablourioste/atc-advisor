"""Turn tracks into training examples: what the aircraft did, and where it was later (SI units).

A track is an array with one row every STEP seconds and the columns
    time, latitude, longitude, altitude, ground speed, track angle, vertical rate   (radians, SI)
and, if the source has it, the altitude that the pilot has selected in the autopilot (NaN where it
is not known). The selected heading was also tried, and it did not improve anything: many aircraft
follow their route with an old value still there.

Each example is seen from the aircraft: its last position is the origin, x points forward along
its track and y to the right. The projection is azimuthal equidistant around that position, so a
great circle that passes through the aircraft becomes a straight line and distances along it are
exact. In this frame "constant velocity" is simply x = V t, y = 0.
"""

import math
from dataclasses import dataclass

import numpy as np

STEP = 10.0  # s between rows
N_PAST = 7  # rows the predictor sees: the last 60 s
HORIZONS = (60, 120, 180, 240, 300)  # s
EARTH = 6371000.0


@dataclass
class Windows:
    past: np.ndarray  # (examples, N_PAST, 6): x, y, altitude - now, speed, track - now, vertical rate
    altitude: np.ndarray  # (examples,) present altitude
    future: np.ndarray  # (examples, horizons, 3): x, y, altitude - now
    group: np.ndarray  # (examples,) id of the aircraft, to split without leaks
    now: np.ndarray  # (examples, 4): time, latitude, longitude, track angle
    intent: np.ndarray | None = None  # (examples,): selected altitude - present one, or NaN

    def __len__(self):
        return len(self.past)

    def pick(self, mask):
        intent = None if self.intent is None else self.intent[mask]
        return Windows(self.past[mask], self.altitude[mask], self.future[mask], self.group[mask], self.now[mask], intent)


def cut(tracks, groups, every=3):
    """Cut every track into examples, one each `every` rows."""
    past, altitude, future, group, present, intent = [], [], [], [], [], []
    ahead = [round(h / STEP) for h in HORIZONS]
    for track, name in zip(tracks, groups):
        for i in range(N_PAST - 1, len(track) - ahead[-1], every):
            now = track[i]
            rows = track[i - N_PAST + 1 : i + 1]
            x, y = to_frame(rows[:, 1], rows[:, 2], now)
            past.append(np.column_stack([x, y, rows[:, 3] - now[3], rows[:, 4], rows[:, 5] - now[5], rows[:, 6]]))
            later = track[[i + a for a in ahead]]
            x, y = to_frame(later[:, 1], later[:, 2], now)
            future.append(np.column_stack([x, y, later[:, 3] - now[3]]))
            altitude.append(now[3])
            group.append(name)
            present.append(now[[0, 1, 2, 5]])
            intent.append(now[7] - now[3] if len(now) > 7 else np.nan)
    return Windows(*map(np.array, (past, altitude, future, group, present, intent)))


def to_frame(lat, lon, now):
    """Project positions to (forward, right) of the aircraft in the row `now`."""
    lat0, lon0, track = now[1], now[2], now[5]
    dlon = lon - lon0
    h = np.sin((lat - lat0) / 2) ** 2 + math.cos(lat0) * np.cos(lat) * np.sin(dlon / 2) ** 2
    distance = 2 * EARTH * np.arcsin(np.sqrt(h))
    bearing = np.arctan2(
        np.sin(dlon) * np.cos(lat), math.cos(lat0) * np.sin(lat) - math.sin(lat0) * np.cos(lat) * np.cos(dlon)
    )
    return distance * np.cos(bearing - track), distance * np.sin(bearing - track)


def to_latlon(xy, now):
    """The inverse of `to_frame` for many examples: xy (examples, ..., 2) and `Windows.now`."""
    shape = (len(now),) + (1,) * (xy.ndim - 2)
    lat0, lon0, track = (now[:, c].reshape(shape) for c in (1, 2, 3))
    d = np.hypot(xy[..., 0], xy[..., 1]) / EARTH
    bearing = track + np.arctan2(xy[..., 1], xy[..., 0])
    lat = np.arcsin(np.sin(lat0) * np.cos(d) + np.cos(lat0) * np.sin(d) * np.cos(bearing))
    lon = lon0 + np.arctan2(np.sin(bearing) * np.sin(d) * np.cos(lat0), np.cos(d) - np.sin(lat0) * np.sin(lat))
    return lat, lon


def split(windows, seed=0, shares=(0.70, 0.15)):
    """Split by aircraft into train, validation and test: no aircraft is in two of them."""
    names = np.unique(windows.group)
    np.random.default_rng(seed).shuffle(names)
    a = round(shares[0] * len(names))
    b = a + round(shares[1] * len(names))
    return tuple(windows.pick(np.isin(windows.group, part)) for part in (names[:a], names[a:b], names[b:]))


# --- Physics baselines: positions (examples, horizons, 3) ---


def constant_velocity(windows):
    speed, climb = windows.past[:, -1, 3], windows.past[:, -1, 5]
    t = np.array(HORIZONS, dtype=float)
    x = speed[:, None] * t
    return np.stack([x, np.zeros_like(x), climb[:, None] * t], axis=-1)


def physics(windows):
    """Constant velocity, but a climb or descent stops at the altitude that the pilot has selected."""
    result = constant_velocity(windows)
    if windows.intent is not None:
        left, z = windows.intent[:, None], result[:, :, 2]
        towards = left * z > 0  # False if it is not known
        result[:, :, 2] = np.where(towards & (np.abs(z) > np.abs(left)), left, z)
    return result


def tuned_physics(windows, turn_time, climb_time):
    """Turn, and climb or descend, only for some more seconds. Then fly straight and level."""
    t = np.array(HORIZONS, dtype=float)
    rate, speed = _turn_rate(windows)[:, None], windows.past[:, -1, 3][:, None]
    angle = rate * np.minimum(t, turn_time)
    safe = np.where(rate == 0, 1.0, rate)
    x = np.where(rate == 0, speed * np.minimum(t, turn_time), speed / safe * np.sin(angle))
    y = np.where(rate == 0, 0.0, speed / safe * (1 - np.cos(angle)))
    rest = speed * np.maximum(t - turn_time, 0)
    z = windows.past[:, -1, 5][:, None] * np.minimum(t, climb_time)
    return np.stack([x + rest * np.cos(angle), y + rest * np.sin(angle), z], axis=-1)


def tune_physics(windows):
    """Choose the two times that give the smallest mean error on these (validation) flights."""
    times = [0.001, *range(5, 65, 5), 75, 90, 120, 180, 240, 300]

    def error(turn, climb, axes):
        gap = (tuned_physics(windows, turn, climb) - windows.future)[:, :, axes]
        return np.linalg.norm(gap, axis=2).mean()

    turn = min(times, key=lambda v: error(v, 0.001, [0, 1]))
    return turn, min(times, key=lambda v: error(0.001, v, [2]))


def _turn_rate(windows, memory=2):
    """Mean rate of the last steps, or 0 if it is only noise (below 0.05 deg/s)."""
    rate = -windows.past[:, -1 - memory, 4] / (memory * STEP)
    return np.where(np.abs(rate) > math.radians(0.05), rate, 0.0)


def constant_turn(windows):
    """Keep turning for ever at the present rate."""
    straight = constant_velocity(windows)
    rate = _turn_rate(windows)
    speed, t = windows.past[:, -1, 3], np.array(HORIZONS, dtype=float)
    turning = rate != 0
    w = np.where(turning, rate, 1.0)[:, None]
    x, y = speed[:, None] / w * np.sin(w * t), speed[:, None] / w * (1 - np.cos(w * t))
    result = straight.copy()
    result[turning, :, 0], result[turning, :, 1] = x[turning], y[turning]
    return result
