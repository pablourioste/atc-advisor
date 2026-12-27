"""Wake turbulence in cruise: where the wake of an aircraft is, and who flies into it (SI units).

An aircraft leaves two vortices that sink, drift with the wind and fade. En route there is no legal
wake separation: 5 NM or 1000 ft are enough for the rules. But wakes are met below and behind heavy
aircraft, so this is a WARNING and a cost for the resolver, never a replacement of `conflict.py`.

Facts from EASA SIB 2017-10R1 (2 September 2021): a wake typically lasts 2-3 min and sinks at
about 400 ft/min, it is met up to 25 NM behind and the most significant ones within 15 NM.

Model: section 2 of "Sensitivity Analysis of Maximum Circulation of Wake Vortex Encountered by
En-Route Aircraft", Aerospace 2021, 8(7), 194. https://mdpi.com/2226-4310/8/7/194
    circulation at the start     G0 = m g / (rho V b0),  b0 = pi/4 span
    Sarpkaya decay               G(t) = G0 exp(-0.55 t / tc)
    sink speed                   w(t) = G(t) / (2 pi b0)
The paper itself warns that no decay model has been validated in cruise.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .atmosphere import G, density
from .units import FT

LIFE = 180.0  # s, the long end of the 2-3 min of EASA
# Turbulence of the air [m^2/s^3]. With it an A380 keeps 74 % after 2.6 min and 49 % after 6.2 min,
# as in the paper. Its two sink distances (1000 and 2000 ft) are then reproduced without adjusting.
DISSIPATION = 5.5e-7

# How well we know where the wake is. Assumed, to be discussed with a controller.
WIDTH, WIDTH_GROWTH = 300.0, 3.0  # m, and m/s of wind error
HEIGHT, HEIGHT_GROWTH = 60.0, 0.25  # m, and part of the distance that it has sunk
# Strength for the follower: circulation / (its speed x its span), related to the roll it causes. The limit
# is what happens every day with legal separation: an A320 5 NM behind another A320. Assumed.
LIMIT = 0.028


@dataclass(frozen=True)
class Encounter:
    generator: str
    follower: str
    start: float  # s from now
    seconds: float  # how long the follower is inside
    age: float  # of the wake when it is strongest for the follower [s]
    strength: float  # 1 is an A320 5 NM behind another A320


class Wake:
    """The wake of one flight: strength and sink for each age."""

    def __init__(self, mass, speed, altitude, span):
        self.spacing = math.pi / 4 * span
        self.start = mass * G / (density(altitude) * speed * self.spacing)
        self.demise = _demise(self.start, span)

    def circulation(self, age):
        return self.start * np.exp(-0.55 * np.asarray(age) / self.demise)

    def sunk(self, age):
        """Distance below the path of the aircraft: the integral of the sink speed."""
        rate = 0.55 / self.demise
        return self.start / (2 * math.pi * self.spacing) * (1 - np.exp(-rate * np.asarray(age))) / rate


def _demise(start, span):
    """Time of the fast collapse of the vortices, equations 4 to 7 of the paper."""
    turbulence = 2 * math.pi / start * (DISSIPATION * span**4) ** (1 / 3)
    if turbulence < 0.0121:
        scaled = 9.18 - 180 * turbulence
    elif turbulence > 0.2535:
        scaled = 0.804 * turbulence**-0.75
    else:  # t^(1/4) exp(-0.70 t) = turbulence, which only goes down after t = 0.36
        low, high = 0.36, 12.0
        for _ in range(40):
            scaled = (low + high) / 2
            low, high = (scaled, high) if scaled**0.25 * math.exp(-0.70 * scaled) > turbulence else (low, scaled)
    return 2 * math.pi * span**2 / start * scaled


@lru_cache(maxsize=1024)
def _wake(mass, speed, altitude, span):
    return Wake(mass, speed, altitude, span)


def wake_of(flight):
    """The `Wake` of a flight, or None if its weight or type is not known."""
    s, kind = flight.state, getattr(flight, "type", None)
    if kind is None or not hasattr(s, "mass"):
        return None
    return _wake(round(s.mass, -2), round(s.speed), round(s.altitude, -2), kind.span)


def find_encounter(generator, follower, ahead, behind, dt):
    """Return the `Encounter` of `follower` with the wake of `generator`, or None.

    `ahead` and `behind` are their paths, shape (times, 3), sampled every `dt` from now. The wake
    left before now is not known, so it is not found.
    """
    wake = wake_of(generator)
    if wake is None or getattr(follower, "type", None) is None:
        return None
    ages = np.arange(0, LIFE + dt / 2, dt)
    strength = wake.circulation(ages) / (follower.state.speed * follower.type.span) / LIMIT
    ages = ages[strength >= 1.0]
    if len(ages) < 2:
        return None
    sunk = wake.sunk(ages)
    height = HEIGHT + HEIGHT_GROWTH * sunk
    # Quickly discard pairs whose altitudes never allow it.
    if behind[:, 2].min() > ahead[:, 2].max() + HEIGHT or behind[:, 2].max() < ahead[:, 2].min() - (sunk + height).max():
        return None

    now = np.arange(len(behind))[:, None]
    left = now - np.arange(len(ages))[None, :]  # when that piece of the wake was made: (times, ages)
    known = left >= 0
    left = np.maximum(left, 0)
    drift = _wind(generator, ahead)
    x = ahead[left, 0] + drift[left, 0] * ages
    y = ahead[left, 1] + drift[left, 1] * ages
    # Distance from the follower to each piece of the wake, taken as straight between two ages.
    x, y = x - behind[:, 0:1], y - behind[:, 1:2]
    dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
    u = np.clip(-(x[:, :-1] * dx + y[:, :-1] * dy) / np.maximum(dx**2 + dy**2, 1e-9), 0, 1)
    distance = np.hypot(x[:, :-1] + u * dx, y[:, :-1] + u * dy)
    level = ahead[left, 2] - sunk - behind[:, 2:3]
    low, high = np.minimum(level[:, :-1], level[:, 1:]), np.maximum(level[:, :-1], level[:, 1:])
    inside = (distance < WIDTH + WIDTH_GROWTH * ages[1:]) & (low < height[1:]) & (high > -height[1:]) & known[:, 1:]
    when = np.flatnonzero(inside.any(axis=1))
    if not len(when):
        return None
    first = int(np.flatnonzero(inside.any(axis=0))[0]) + 1  # the youngest is the strongest
    return Encounter(
        generator.id, follower.id, float(when[0] * dt), float(len(when) * dt), float(ages[first]), float(strength[first])
    )


def _wind(flight, path, every=20):
    """Wind along a path, (times, 2). It changes slowly: ask it now and then, and interpolate."""
    if not hasattr(flight, "wind"):
        return np.zeros((len(path), 2))
    at = np.unique([*range(0, len(path), every), len(path) - 1])
    known = np.array([flight.wind(*path[n]) for n in at], dtype=float)
    return np.column_stack([np.interp(np.arange(len(path)), at, known[:, c]) for c in (0, 1)])


def describe(e):
    return (
        f"{e.follower} would cross the wake of {e.generator} in {e.start:.0f} s "
        f"({e.age:.0f} s old, {e.strength:.1f} times that of an A320 5 NM ahead of another)"
    )


def sunk_feet(flight, age):
    """For people: how far below the aircraft its wake is after some seconds [ft]."""
    return float(wake_of(flight).sunk(age)) / FT
