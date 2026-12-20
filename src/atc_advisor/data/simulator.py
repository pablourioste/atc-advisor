"""Traffic simulator (SI units, local east/north plane).

Heading is clockwise from north: vx = V sin(heading) (east), vy = V cos(heading) (north).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Aircraft:
    id: str
    position: np.ndarray  # [east, north, altitude] in metres at t = 0
    speed: float  # horizontal ground speed [m/s]
    heading: float  # [rad], clockwise from north
    vertical_rate: float = 0.0  # [m/s], positive = climbing
    turn_rate: float = 0.0  # [rad/s], positive = clockwise (right turn). Used in step 2.


def velocity(aircraft: Aircraft) -> np.ndarray:
    """Return [vx, vy, vz] in m/s at t = 0."""
    vx = aircraft.speed * np.sin(aircraft.heading)
    vy = aircraft.speed * np.cos(aircraft.heading)
    vz = aircraft.vertical_rate
    return np.array([vx, vy, vz])


def simulate_track(aircraft: Aircraft, times: np.ndarray) -> np.ndarray:
    """Return the positions at each time, shape (len(times), 3), constant velocity.

    Hint: `times[:, None]` has shape (T, 1) and `velocity(...)` has shape (3,),
    so their product broadcasts to (T, 3). Same trick as in phase1_python_basics.py.
    """
    return aircraft.position + delta_position(aircraft, times)


def delta_position(aircraft: Aircraft, times: np.ndarray) -> np.ndarray:
    """Return the change in position at each time, shape (len(times), 3).

    Horizontal: straight line or constant-rate turn. Vertical: constant rate.
    """
    times = np.asarray(times, dtype=float)  # accept lists and integer arrays
    horizontal = turn_delta_horizontal(aircraft, times)  # (T, 2)
    vertical = times[:, None] * aircraft.vertical_rate  # (T, 1)
    return np.hstack([horizontal, vertical])  # (T, 3)


def turn_delta_horizontal(aircraft: Aircraft, times: np.ndarray) -> np.ndarray:
    """Return the change in [east, north] at each time, shape (len(times), 2), for a constant-rate turn.

    Heading grows linearly: h(t) = h0 + w t, with w = aircraft.turn_rate.
    Integrate vx = V sin(h(t)) and vy = V cos(h(t)) from 0 to t:

        dx = V/w * (cos(h0) - cos(h0 + w t))
        dy = V/w * (sin(h0 + w t) - sin(h0))

    (Differentiate them to check they give back vx and vy.)
    Watch out: w = 0 divides by zero. For w == 0 fall back to the straight line.
    """
    times = np.asarray(times, dtype=float)  # accept lists and integer arrays
    w = aircraft.turn_rate
    h0 = aircraft.heading
    V = aircraft.speed

    if abs(w) < 1e-9:  # V/w would lose precision, so use the straight line
        # dx = V sin(h0) t, dy = V cos(h0) t. Not delta_position: it calls this function.
        return times[:, None] * velocity(aircraft)[:2]

    dx = V / w * (np.cos(h0) - np.cos(h0 + w * times))
    dy = V / w * (np.sin(h0 + w * times) - np.sin(h0))
    return np.column_stack((dx, dy))


def simulate_traffic(aircraft_list: list[Aircraft], times: np.ndarray) -> pd.DataFrame:
    """Simulate all aircraft and return one row per (aircraft, time).

    Columns, as in docs/02-architecture-and-scope.md (SI units):
        id, time, x, y, alt, vx, vy, vz

    The velocity is not constant in a turn: the heading at time t is h0 + w t.
    """
    times = np.asarray(times, dtype=float)  # lists and int arrays would break the maths below
    frames = []
    for aircraft in aircraft_list:
        track = simulate_track(aircraft, times)  # (T, 3)
        headings = aircraft.heading + aircraft.turn_rate * times  # (T,)
        frames.append(
            pd.DataFrame(
                {
                    "id": aircraft.id,  # a scalar is repeated on every row
                    "time": times,
                    "x": track[:, 0],
                    "y": track[:, 1],
                    "alt": track[:, 2],
                    "vx": aircraft.speed * np.sin(headings),
                    "vy": aircraft.speed * np.cos(headings),
                    "vz": aircraft.vertical_rate,
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(["id", "time"]).reset_index(drop=True)
