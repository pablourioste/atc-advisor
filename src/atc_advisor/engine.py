"""Closed-loop traffic engine: aircraft that obey clearances within their limits (SI units).

`data/simulator.py` flies a path that is fixed at t = 0. Here the loop is closed:

    observe (states) -> instruct (clear) -> advance -> observe ...

Equations of motion, with heading h clockwise from north and horizontal speed V:

    x' = V sin(h)    y' = V cos(h)    h' = k / V    V' = a    altitude' = w

k = g tan(bank) is the lateral acceleration of a coordinated level turn. While k, a and w
are constant, the motion has an exact solution. With z = y + i x (north + i east):

    V1 = V0 + a t
    h1 = h0 + (k / a) ln(V1 / V0)                          (k t / V0 when a = 0)
    z1 = z0 + (V1^2 e^(i h1) - V0^2 e^(i h0)) / (2 a + i k)

To check z1, differentiate it with respect to t: V' = a and h' = k / V give z' = V e^(i h).

`advance` splits each step at the instants when a target is captured, so k, a and w really are
constant in every piece. The result does not depend on the step size, apart from rounding.

Simplifications of this first version:
(`point_mass.py` removes most of these at a higher computing cost.)
- No wind, so ground speed equals true airspeed. Flat Earth, local east/north plane.
- Bank, acceleration and vertical rate change instantly (no roll-in, no gradual level-off).
- Limits are constants: they do not depend on altitude, mass or on the other manoeuvres.
"""

import cmath
import math
from dataclasses import dataclass, replace

import pandas as pd

from .units import FPM, FT, KT

G = 9.80665  # standard gravity [m/s^2]
ROUNDING = 1e-9  # relative slack, so that unit conversions never break a limit
COLUMNS = ["id", "time", "x", "y", "alt", "vx", "vy", "vz"]  # same as data/simulator.py


@dataclass(frozen=True)
class Performance:
    """Limits of an aircraft. Every rate is a positive magnitude."""

    min_speed: float  # [m/s]
    max_speed: float  # [m/s]
    max_altitude: float  # [m]
    bank: float  # bank angle used in turns [rad]
    acceleration: float  # [m/s^2]
    deceleration: float  # [m/s^2]
    climb_rate: float  # [m/s]
    descent_rate: float  # [m/s]

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("every performance value must be positive and finite")
        if self.min_speed > self.max_speed:
            raise ValueError("min_speed is greater than max_speed")
        if self.bank >= math.pi / 2:
            raise ValueError("bank must be below 90 degrees (it is in radians)")


# Assumed round numbers for a generic jet in cruise, NOT data of a real type. To verify.
GENERIC_JET = Performance(
    min_speed=380 * KT,
    max_speed=470 * KT,
    max_altitude=39000 * FT,
    bank=math.radians(25),
    acceleration=0.2,
    deceleration=0.3,
    climb_rate=1000 * FPM,
    descent_rate=1500 * FPM,
)


@dataclass(frozen=True)
class State:
    x: float  # east [m]
    y: float  # north [m]
    altitude: float  # [m]
    speed: float  # horizontal [m/s]
    heading: float  # [rad], clockwise from north


@dataclass(frozen=True)
class Clearance:
    """What the controller asks for. None means "no change to the previous target"."""

    heading: float | None = None  # [rad], reached by the shortest turn
    speed: float | None = None  # [m/s]
    altitude: float | None = None  # [m]
    mach: float | None = None  # only for `point_mass.PointMassFlight`, instead of speed


@dataclass(frozen=True)
class Flight:
    """One aircraft and its active targets. It is immutable: every change returns a new one."""

    id: str
    state: State
    target: Clearance
    performance: Performance

    @classmethod
    def cruising(cls, id, state, performance=GENERIC_JET):
        """A flight that keeps its present heading, speed and altitude."""
        if not all(math.isfinite(v) for v in vars(state).values()):
            raise ValueError(f"{id}: the state has a value that is not finite")
        target = Clearance(state.heading, state.speed, state.altitude)
        _check(id, target, performance)
        return cls(id, state, target, performance)

    def clear(self, clearance):
        """Accept a clearance. An impossible one raises ValueError ("unable"), never a silent clip."""
        _check(self.id, clearance, self.performance)
        changes = {name: v for name, v in vars(clearance).items() if v is not None}
        return replace(self, target=replace(self.target, **changes))

    def rates(self):
        """Return (k, a, w): lateral and longitudinal acceleration and vertical rate, right now."""
        p, s = self.performance, self.state
        turn = heading_change(s.heading, self.target.heading)
        dv = self.target.speed - s.speed
        dz = self.target.altitude - s.altitude
        k = math.copysign(G * math.tan(p.bank), turn) if turn else 0.0
        a = (p.acceleration if dv > 0 else -p.deceleration) if dv else 0.0
        w = (p.climb_rate if dz > 0 else -p.descent_rate) if dz else 0.0
        return k, a, w

    def velocity(self):
        """Return (vx, vy, vz) in m/s."""
        s = self.state
        return s.speed * math.sin(s.heading), s.speed * math.cos(s.heading), self.rates()[2]

    def advance(self, dt):
        """Return the flight dt seconds later."""
        if not (math.isfinite(dt) and dt >= 0):
            raise ValueError("dt must be finite and not negative")
        s, goal = self.state, self.target
        while dt > 0:
            k, a, w = replace(self, state=s).rates()
            captures = {}  # time until each target is reached
            if k:
                captures["heading"] = _turn_time(s.speed, heading_change(s.heading, goal.heading), k, a)
            if a:
                captures["speed"] = (goal.speed - s.speed) / a
            if w:
                captures["altitude"] = (goal.altitude - s.altitude) / w
            step = min([dt, *captures.values()])
            s = _move(s, k, a, w, step)
            # Land exactly on the captured targets, so that rounding leaves no residue.
            s = replace(s, **{name: getattr(goal, name) for name, t in captures.items() if t <= step})
            dt -= step
        return replace(self, state=s)


class Airspace:
    """All the flights and one clock."""

    def __init__(self, flights, time=0.0):
        flights = list(flights)
        self.flights = {f.id: f for f in flights}
        if len(self.flights) != len(flights):
            raise ValueError("two flights share the same id")
        self.time = time

    def copy(self):
        """An independent copy, to try a clearance without touching the real traffic."""
        return Airspace(self.flights.values(), self.time)

    def clear(self, id, clearance):
        self.flights[id] = self.flights[id].clear(clearance)

    def advance(self, dt):
        self.flights = {id: f.advance(dt) for id, f in self.flights.items()}
        self.time += dt

    def states(self):
        """One row per flight, with the same columns as `simulate_traffic`."""
        rows = [
            (f.id, self.time, f.state.x, f.state.y, f.state.altitude, *f.velocity())
            for _, f in sorted(self.flights.items())
        ]
        return pd.DataFrame(rows, columns=COLUMNS)

    def run(self, steps, dt):
        """Advance `steps` times and return every state, including the initial one."""
        frames = [self.states()]
        for _ in range(steps):
            self.advance(dt)
            frames.append(self.states())
        table = pd.concat(frames, ignore_index=True)
        return table.sort_values(["id", "time"]).reset_index(drop=True)


def heading_change(start, end):
    """Shortest signed turn from start to end, in (-pi, pi]. Positive is a right turn."""
    change = (end - start + math.pi) % math.tau - math.pi
    # Exactly 180 degrees is a tie. Always turn right, whatever the rounding says.
    return change + math.tau if change <= -math.pi + ROUNDING else change


def _check(id, clearance, p):
    if clearance.mach is not None:
        raise ValueError(f"{id}: unable, the kinematic model has no atmosphere, so no Mach number")
    limits = {
        "heading": (-math.inf, math.inf),
        "speed": (p.min_speed, p.max_speed),
        "altitude": (0.0, p.max_altitude),
    }
    for name, (low, high) in limits.items():
        value = getattr(clearance, name)
        if value is None:
            continue
        slack = ROUNDING * abs(value)
        if not (math.isfinite(value) and low - slack <= value <= high + slack):
            raise ValueError(f"{id}: unable, {name} {value:.6g} is outside [{low:.6g}, {high:.6g}] (SI)")


def _turn_time(speed, change, k, a):
    """Seconds to turn by `change`: solve h1 - h0 = (k / a) ln(1 + a t / V0) for t."""
    if a == 0:
        return speed * change / k
    return speed * math.expm1(a * change / k) / a


def _move(s, k, a, w, t):
    """Exact motion during t seconds with constant k, a and w."""
    speed = s.speed + a * t
    if k == 0 and a == 0:
        heading, dz = s.heading, s.speed * t * cmath.exp(1j * s.heading)
    else:
        turn = k / a * math.log1p(a * t / s.speed) if a else k * t / s.speed
        heading = s.heading + turn
        dz = (cmath.rect(speed**2, heading) - cmath.rect(s.speed**2, s.heading)) / complex(2 * a, k)
    return State(s.x + dz.imag, s.y + dz.real, s.altitude + w * t, speed, heading % math.tau)
