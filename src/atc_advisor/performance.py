"""Forces on a real aircraft type, with the data of OpenAP (TU Delft). SI units.

Sun, Hoekstra, Ellerbroek (2020), OpenAP: An Open-Source Aircraft Performance Model for Air
Transportation Studies and Simulations, Aerospace 7(8), 104. doi:10.3390/aerospace7080104

Needs `pip install openap`. Its data files are GPL-3.0, so they are read from the installed
package and never copied into this repository.
"""

import math
import warnings
from functools import lru_cache

import numpy as np

from .atmosphere import G, cas_to_tas, density, speed_of_sound
from .units import FPM, FT, KT

# OpenAP has no cruise thrust for the engines of many large aircraft and uses a general formula, so
# with it they cannot reach the levels where they fly every day. These factors make the climb rate
# at 75 % of the maximum weight (assumed) equal to the median of real climbs of that type. They
# hide errors of thrust AND of drag, so the fuel burnt by these types is less reliable.
# Made by examples/fleet_calibration.py with data of adsb.lol (ODbL), and checked with other aircraft.
THRUST_FACTOR = {
    "A21N": 0.839, "A332": 1.15, "A333": 1.149, "A359": 1.176, "A388": 1.227, "B744": 1.265, "B748": 1.285,
    "B763": 1.201, "B772": 1.257, "B77W": 1.221, "B788": 1.269, "B789": 1.187, "E170": 0.895,
    "A306": 1.259, "A339": 1.126, "A35K": 1.177, "B77L": 1.285, "B78X": 1.17,
}  # fmt: skip

# Types that OpenAP does not have at all. They fly with every number of the most similar one (our
# choice, assumed): weights, wing and limits are NOT theirs. Only the thrust is adjusted to them.
STAND_IN = {
    "A306": "A332", "A339": "A333", "A35K": "A359", "B77L": "B77W", "B78X": "B789",
    "BCS3": "A319", "CRJ7": "CRJ9", "E295": "E195", "E75S": "E75L",
}  # fmt: skip

FLOOR = 10000 * FT  # below this the en-route thrust and clean configuration stop being valid


class AircraftType:
    """Drag, thrust and speed limits of one type in clean configuration."""

    def __init__(self, code, thrust_factor=1.0):
        from openap import WRAP, Drag, FuelFlow, Thrust, prop

        self.code, stand_in = code, STAND_IN.get(code)
        code = stand_in or code
        data = prop.aircraft(code)
        # Some types have no drag data of their own. OpenAP says which similar aircraft to use, for
        # example the A320neo for the A321neo. `borrowed` is that aircraft, or None.
        drag, self.borrowed = _with_synonym(Drag, code)
        self.borrowed = stand_in or self.borrowed
        climbs, _ = _with_synonym(WRAP, code)
        fuel, _ = _with_synonym(FuelFlow, code)
        self.area = data["wing"]["area"]
        self.span = data["wing"]["span"]
        self.min_mass, self.max_mass = data["oew"], data["mtow"]
        self.ceiling = data["ceiling"]
        self.max_mach, self.max_cas = data["mmo"], data["vmo"] * KT
        polar = drag.polar["clean"]
        self.cd0, self.k = polar["cd0"], polar["k"]
        # Mean descent rate at constant Mach in real flights (positive number).
        self.descent_rate = -climbs.descent_vs_conmach()["default"]

        # OpenAP is slow to call one value at a time, so tabulate thrust once.
        self._heights = np.arange(FLOOR, self.ceiling + 200, 100.0)
        self._machs = np.arange(0.30, self.max_mach + 0.03, 0.02)
        h, mach = np.meshgrid(self._heights, self._machs, indexing="ij")
        sound = np.array([speed_of_sound(v) for v in self._heights])[:, None]
        tas = (mach * sound / KT).ravel()
        thrust, feet = Thrust(code), h.ravel() / FT
        self.thrust_factor = thrust_factor
        self._climb = np.reshape(thrust_factor * thrust.climb(tas, feet, 0), h.shape).tolist()
        self._idle = np.reshape(thrust.descent_idle(tas, feet), h.shape).tolist()

        self._fuel = np.asarray(fuel.at_thrust(np.arange(0, 250001, 500.0))).tolist()

    def fuel_flow(self, thrust):
        """Fuel burnt by all the engines [kg/s]."""
        i, u = _cell(thrust, 0.0, 500.0, len(self._fuel))
        return (1 - u) * self._fuel[i] + u * self._fuel[i + 1]

    def thrust(self, speed, altitude):
        """Return (idle, maximum climb) thrust in newtons, by bilinear interpolation."""
        i, u = _cell(altitude, self._heights[0], 100.0, len(self._heights))
        j, v = _cell(speed / speed_of_sound(altitude), 0.30, 0.02, len(self._machs))
        a, b, c, d = (1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v
        low, high = self._idle[i], self._idle[i + 1]
        idle = a * low[j] + b * low[j + 1] + c * high[j] + d * high[j + 1]
        low, high = self._climb[i], self._climb[i + 1]
        return idle, a * low[j] + b * low[j + 1] + c * high[j] + d * high[j + 1]

    def drag(self, mass, speed, altitude, bank=0.0):
        """Parabolic polar. In a level turn the lift, and so the induced drag, is higher."""
        q_area = 0.5 * density(altitude) * speed**2 * self.area
        cl = mass * G / math.cos(bank) / q_area
        return (self.cd0 + self.k * cl**2) * q_area

    def excess_power(self, mass, speed, altitude, bank=0.0):
        """Return specific excess power (idle, maximum climb thrust) in m/s.

        P = (T - D) V / (m g) = altitude' + V V' / g: it is all the energy there is to climb
        AND accelerate, so doing both at once makes each one slower.
        """
        return self.forces(mass, speed, altitude, bank)[1:]

    def forces(self, mass, speed, altitude, bank=0.0):
        """Return the drag [N] and the two values of `excess_power`, computed together."""
        drag = self.drag(mass, speed, altitude, bank)
        idle, climb = self.thrust(speed, altitude)
        scale = speed / (mass * G)
        return drag, (idle - drag) * scale, (climb - drag) * scale

    def speed_limits(self, mass, altitude):
        """Return (minimum, maximum) true airspeed.

        Minimum: best lift-to-drag speed, which Airbus calls "green dot". Maximum: MMO or VMO.
        """
        cl = math.sqrt(self.cd0 / self.k)
        slow = math.sqrt(2 * mass * G / (density(altitude) * self.area * cl))
        fast = min(self.max_mach * speed_of_sound(altitude), cas_to_tas(self.max_cas, altitude))
        return slow, fast

    def can_reach(self, mass, speed, altitude):
        """True if it can still climb at 300 ft/min there (usual margin for a maximum altitude)."""
        return (
            FLOOR <= altitude <= self.ceiling
            and self.excess_power(mass, speed, altitude)[1] >= 300 * FPM
        )


def _with_synonym(kind, code):
    """Return (the OpenAP object, the similar type it had to use or None)."""
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        found = kind(code, use_synonym=True)
    words = [str(n.message) for n in notes if "synonym" in str(n.message)]
    return found, words[0].split("synonym ")[1].split()[0].upper() if words else None


@lru_cache
def aircraft_type(code):
    """Load each type only once, for example aircraft_type("A320")."""
    return AircraftType(code, THRUST_FACTOR.get(code, 1.0))


def _cell(value, start, step, size):
    """Index of the table cell that contains the value, and the position inside it."""
    position = (value - start) / step
    i = min(max(int(position), 0), size - 2)
    return i, min(max(position - i, 0.0), 1.0)
