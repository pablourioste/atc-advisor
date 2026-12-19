"""Conflict detection for aircraft flying at constant velocity (SI units).

Positions are [east, north, altitude] in metres and velocities are in m/s.
"""

import math

import numpy as np

from .units import FT, NM

HORIZONTAL_MIN = 5 * NM
VERTICAL_MIN = 1000 * FT
# Exactly the minimum is legal, but rounding can make 1000 ft look like 999.9999 ft.
TOLERANCE = 1e-6  # metres


def closest_approach(pos_a, vel_a, pos_b, vel_b):
    """Return (time, distance) of the closest horizontal approach, from now on."""
    r = np.subtract(pos_b, pos_a)[:2]
    v = np.subtract(vel_b, vel_a)[:2]
    speed_sq = float(v @ v)
    # With no relative motion the distance never changes, so "now" is the answer.
    t = max(0.0, -float(r @ v) / speed_sq) if speed_sq > 0 else 0.0
    return t, float(np.linalg.norm(r + v * t))


def _horizontal_interval(r, v, minimum):
    """Times when |r + v t| < minimum, as (start, end), or None."""
    a = float(v @ v)
    b = 2 * float(r @ v)
    c = float(r @ r) - minimum**2
    if a == 0:
        return (-math.inf, math.inf) if c < 0 else None
    disc = b * b - 4 * a * c
    if disc <= 0:
        return None
    root = math.sqrt(disc)
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


def _vertical_interval(dz, dvz, minimum):
    """Times when |dz + dvz t| < minimum, as (start, end), or None."""
    if dvz == 0:
        return (-math.inf, math.inf) if abs(dz) < minimum else None
    t1, t2 = (-minimum - dz) / dvz, (minimum - dz) / dvz
    return min(t1, t2), max(t1, t2)


def time_to_conflict(
    pos_a,
    vel_a,
    pos_b,
    vel_b,
    look_ahead=600.0,
    horizontal_min=HORIZONTAL_MIN,
    vertical_min=VERTICAL_MIN,
):
    """Return the seconds until separation is lost, or None.

    Separation is lost only while BOTH distances are below their minima, so we
    intersect the horizontal and vertical time intervals with [0, look_ahead].
    """
    r = np.subtract(pos_b, pos_a).astype(float)
    v = np.subtract(vel_b, vel_a).astype(float)
    horizontal = _horizontal_interval(r[:2], v[:2], horizontal_min - TOLERANCE)
    vertical = _vertical_interval(float(r[2]), float(v[2]), vertical_min - TOLERANCE)
    if horizontal is None or vertical is None:
        return None
    start = max(0.0, horizontal[0], vertical[0])
    end = min(look_ahead, horizontal[1], vertical[1])
    return start if start < end else None
