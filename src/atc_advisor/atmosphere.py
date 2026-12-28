"""Standard atmosphere (ISA), airspeed conversions and wind. SI units.

ISA constants: ICAO Doc 7488. Valid up to 20 km. Altitude means pressure altitude, as in
flight levels, and the day is assumed to be standard (no temperature deviation).
"""

import math
from dataclasses import dataclass
from functools import lru_cache

G = 9.80665  # [m/s^2]
R = 287.05287  # specific gas constant of air [J/(kg K)]
GAMMA = 1.4
T0, P0 = 288.15, 101325.0  # sea level [K], [Pa]
LAPSE = 0.0065  # [K/m] in the troposphere
TROPOPAUSE = 11000.0  # [m]
A0 = math.sqrt(GAMMA * R * T0)  # sea level speed of sound [m/s]


def temperature(altitude):
    return T0 - LAPSE * min(altitude, TROPOPAUSE)


@lru_cache(4096)  # exact: level flight asks for the same altitude again and again
def pressure(altitude):
    t = temperature(altitude)
    p = P0 * (t / T0) ** (G / (R * LAPSE))
    if altitude > TROPOPAUSE:
        p *= math.exp(-G * (altitude - TROPOPAUSE) / (R * t))
    return p


@lru_cache(4096)
def density(altitude):
    return pressure(altitude) / (R * temperature(altitude))


@lru_cache(4096)
def speed_of_sound(altitude):
    return math.sqrt(GAMMA * R * temperature(altitude))


@lru_cache(4096)
def cas_to_tas(cas, altitude):
    """True airspeed for a calibrated airspeed (subsonic, compressible)."""
    impact = P0 * ((1 + 0.2 * (cas / A0) ** 2) ** 3.5 - 1)  # pitot minus static pressure
    mach = math.sqrt(5 * ((impact / pressure(altitude) + 1) ** (2 / 7) - 1))
    return mach * speed_of_sound(altitude)


def calm(x, y, altitude):
    """No wind. A wind is any function (x, y, altitude) -> (east, north) in m/s."""
    return 0.0, 0.0


@dataclass(frozen=True)
class Steady:
    """The same wind everywhere: a class, so that it can be sent to other processes."""

    east: float
    north: float

    def __call__(self, x, y, altitude):
        return self.east, self.north


def uniform_wind(from_direction, speed):
    """Wind with the meteorological convention: the direction (rad) it blows FROM."""
    east, north = -speed * math.sin(from_direction), -speed * math.cos(from_direction)
    return Steady(east, north)
