"""The bridge to cpp/flight.cpp: the same flights as `resolver.fly`, many times faster.

`fly` returns None when it cannot do it (the library is not built, or the flight has a wind that changes with the
place, or it is of another class), and then Python flies it. Set ATC_NATIVE=0 to use only Python.
"""

import ctypes
import os
import platform
from dataclasses import astuple
from functools import lru_cache
from pathlib import Path

import numpy as np

from .atmosphere import Steady, calm
from .point_mass import PointMassFlight
from .predicted_flight import PredictedFlight

SUFFIX = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")
FILE = Path(__file__).parents[2] / "build" / f"atc_flight{SUFFIX}"
NONE = float("nan")
POINTER = ctypes.POINTER(ctypes.c_double)
NOTHING = np.zeros(1)


@lru_cache(1)
def _library():
    if os.environ.get("ATC_NATIVE") == "0" or not FILE.exists():
        return None
    function = ctypes.CDLL(str(FILE)).atc_fly
    function.argtypes = [POINTER] * 6 + [ctypes.c_int, POINTER, POINTER, ctypes.c_int, POINTER, ctypes.c_int, ctypes.c_double, POINTER]
    return function


@lru_cache(None)
def _tables(kind):
    climb, idle, fuel = (np.array(t, dtype=float) for t in (kind._climb, kind._idle, kind._fuel))
    head = [kind.area, kind.cd0, kind.k, kind.ceiling, kind.max_mach, kind.max_cas, kind.descent_rate, kind._heights[0], *climb.shape, len(fuel)]
    return np.array(head, dtype=float), climb, idle, fuel


def fly(flight, orders, duration, dt):
    """Return the positions, shape (times, 3), or None. Raise ValueError if the aircraft is unable."""
    library = _library()
    if library is None or type(flight) not in (PointMassFlight, PredictedFlight) or not (flight.wind is calm or type(flight.wind) is Steady):
        return None
    head, climb, idle, fuel = _tables(flight.type)
    route = getattr(flight, "route", None)
    extra = (flight.clock, _or_nan(flight.before), flight.on_route, flight.joining, flight.own_level, flight.able) if route else (0.0, NONE, 0, 0, 0, 1)
    state = np.array([*astuple(flight.state), *_goal(flight.target), *flight.wind(0.0, 0.0, 0.0), flight.max_step, *extra], dtype=float)
    times, points = (np.array(route.times), np.array(route.points)) if route else (NOTHING, NOTHING)
    table = [[o.start, _or_nan(o.manoeuvre.hold), o.rejoin[0], o.rejoin[1], *_goal(o.manoeuvre.clearance)] for o in orders]
    table = np.array(table, dtype=float) if table else NOTHING
    path = np.empty((round(duration / dt) + 1, 3))
    a = [_pointer(v) for v in (head, climb, idle, fuel, np.array(astuple(flight.autopilot)), state)]
    if library(*a, len(times) if route else 0, _pointer(times), _pointer(points), len(orders), _pointer(table), len(path), dt, _pointer(path)):
        raise ValueError(f"{flight.id}: unable")
    return path


def _goal(c):
    return [_or_nan(v) for v in (c.heading, c.altitude, c.mach, c.speed)]


def _or_nan(value):
    return NONE if value is None else value


def _pointer(array):
    return array.ctypes.data_as(POINTER)
