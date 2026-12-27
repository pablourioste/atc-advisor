"""Realistic flight: a point mass with thrust, drag, wind and roll dynamics (SI units).

`engine.Flight` is the fast kinematic model with constant limits. `PointMassFlight` has the same
interface, so both work inside `engine.Airspace`, but here the limits come from the forces:

    x'  = V cos(g) sin(h) + wind east        h'  = G tan(bank) / V
    y'  = V cos(g) cos(h) + wind north       bank' : limited roll rate
    z'  = w,   sin(g) = w / V                w'    : limited vertical acceleration
    m'  = -fuel flow (thrust)
    V'  = G / V * (P - w),   P = (T - D) V / (m G) between idle and maximum climb thrust

V is the TRUE AIRSPEED. A simple autopilot chooses bank, w and V' to reach the targets. There
is no closed solution, so it is integrated with Runge-Kutta 4.

Still simplified: standard day, no engine spool-up, no gusts, no pilot reaction
time, and the effect of wind shear on airspeed is ignored.
"""

import math
from dataclasses import astuple, dataclass, replace

from .atmosphere import G, calm, speed_of_sound
from .engine import Clearance, heading_change
from .performance import AircraftType, aircraft_type
from .units import FPM, FT

MAX_STEP = 0.5  # s, default internal integration step


@dataclass(frozen=True)
class Autopilot:
    """The bank comes from real traffic. The rest is assumed, typical of airliners: to verify."""

    # Median of the real turns of more than 45 degrees in examples/real_traffic_report.py: 19-20.
    # Small turns are gentler (10 to 16 degrees).
    bank: float = math.radians(20)
    roll_rate: float = math.radians(3)  # [rad/s]
    vertical_acceleration: float = 0.5  # [m/s^2], about 0.05 g for comfort
    acceleration: float = 0.5  # [m/s^2], maximum change of airspeed
    climb_share: float = 0.3  # power kept for climbing while it also accelerates
    # Real level changes of up to 4000 ft go down at about 1000 ft/min in every type, and longer
    # descents at 1500-2200 (examples/fleet_validation.py). The engines at idle can still limit it.
    long_descent: float = 1800 * FPM  # [m/s]
    long_way: float = 4100 * FT  # still to go down, for that rate [m]
    # Time constants of the captures [s]
    heading_time: float = 10.0
    roll_time: float = 1.0
    speed_time: float = 5.0
    altitude_time: float = 5.0
    vertical_time: float = 1.0


@dataclass(frozen=True)
class PointMassState:
    x: float  # east [m]
    y: float  # north [m]
    altitude: float  # pressure altitude [m]
    speed: float  # true airspeed [m/s]
    heading: float  # [rad], clockwise from north
    mass: float  # [kg], it falls as fuel is burnt
    vertical_rate: float = 0.0  # [m/s]
    bank: float = 0.0  # [rad], positive to the right


@dataclass(frozen=True)
class PointMassFlight:
    """One aircraft and its targets. Immutable, like `engine.Flight`."""

    id: str
    state: PointMassState
    target: Clearance  # it holds either a Mach number or a true airspeed
    type: AircraftType
    wind: object = calm
    autopilot: Autopilot = Autopilot()
    max_step: float = MAX_STEP  # [s]

    @classmethod
    def cruising(cls, id, x, y, altitude, mach, heading, mass, code="A320", wind=calm, autopilot=Autopilot()):
        """A level flight that holds its heading, Mach number and altitude."""
        if not all(math.isfinite(v) for v in (x, y, altitude, mach, heading, mass)):
            raise ValueError(f"{id}: the state has a value that is not finite")
        kind = aircraft_type(code)
        if not kind.min_mass <= mass <= kind.max_mass:
            raise ValueError(f"{id}: mass {mass:.0f} kg is outside [{kind.min_mass}, {kind.max_mass}]")
        state = PointMassState(x, y, altitude, mach * speed_of_sound(altitude), heading, mass)
        target = Clearance(heading=heading, altitude=altitude, mach=mach)
        flight = cls(id, state, target, kind, wind, autopilot)
        flight._check_speed(state.speed)
        flight._check_altitude(altitude, state.speed)
        return flight

    def clear(self, clearance):
        """Accept a clearance, or raise ValueError ("unable") if the aircraft cannot do it."""
        if clearance.speed is not None and clearance.mach is not None:
            raise ValueError(f"{self.id}: give a speed or a Mach number, not both")
        changes = {name: v for name, v in vars(clearance).items() if v is not None}
        if not all(math.isfinite(v) for v in changes.values()):
            raise ValueError(f"{self.id}: unable, a value is not finite")
        if "speed" in changes:
            changes["mach"] = None
        if "mach" in changes:
            changes.setdefault("speed", None)
        flight = replace(self, target=replace(self.target, **changes))
        if clearance.speed is not None or clearance.mach is not None:
            flight._check_speed(flight._wanted_speed(self.state.altitude))
        if clearance.altitude is not None:
            z = clearance.altitude
            flight._check_altitude(z, flight._protected_speed(z, self.state.mass))
        return flight

    def advance(self, dt):
        """Return the flight dt seconds later."""
        if not (math.isfinite(dt) and dt >= 0):
            raise ValueError("dt must be finite and not negative")
        s, steps = astuple(self.state), math.ceil(dt / self.max_step)
        for _ in range(steps):
            if self._is_steady(s):
                s = self._cruise(s, dt / steps)
            else:
                s = self._runge_kutta(s, dt / steps)
        state = PointMassState(*s)
        return replace(self, state=replace(state, heading=state.heading % math.tau))

    def velocity(self):
        """Velocity over the ground (vx, vy, vz): this is what separation depends on."""
        return self._derivative(astuple(self.state))[:3]

    # --- Dynamics ---

    def _derivative(self, s):
        x, y, z, v, heading, mass, w, bank = s
        pilot, goal = self.autopilot, self.target

        # Roll: bank in proportion to the heading that is left, within the limits.
        turn = heading_change(heading, goal.heading)
        bank_goal = _clip(math.atan(v * turn / (pilot.heading_time * G)), pilot.bank)
        roll = _clip((bank_goal - bank) / pilot.roll_time, pilot.roll_rate)

        # What the autopilot would like. The square root brakes with half of the comfort limit.
        a_goal = _clip((self._protected_speed(z, mass) - v) / pilot.speed_time, pilot.acceleration)
        dz = goal.altitude - z
        gentle = math.sqrt(pilot.vertical_acceleration * abs(dz))
        w_goal = math.copysign(min(abs(dz) / pilot.altitude_time, gentle), dz)
        w_goal = max(w_goal, -max(self.type.descent_rate, pilot.long_descent if -dz > pilot.long_way else 0.0))

        # What the engines and the drag allow: w + V a / G = P, with P in [idle, climb].
        drag, idle, climb = self.type.forces(mass, v, z, bank)
        spent = v * a_goal / G
        if w_goal > 0:
            share = pilot.climb_share * climb if a_goal > 0 else 0.0
            w_goal = min(w_goal, max(0.0, climb - spent, share))
        else:
            share = pilot.climb_share * idle if a_goal < 0 else 0.0
            w_goal = max(w_goal, min(0.0, idle - spent, share))
        a = min(max(a_goal, (idle - w) * G / v), (climb - w) * G / v)
        w_dot = _clip((w_goal - w) / pilot.vertical_time, pilot.vertical_acceleration)

        # The thrust that this climb and acceleration really need.
        thrust = drag + (w + v * a / G) * mass * G / v

        level = math.sqrt(v * v - w * w)  # horizontal part of the airspeed
        east, north = self.wind(x, y, z)
        return (
            level * math.sin(heading) + east,
            level * math.cos(heading) + north,
            w,
            a,
            G * math.tan(bank) / v,
            -self.type.fuel_flow(thrust),
            w_dot,
            roll,
        )

    def _is_steady(self, s):
        """True when every target is captured, so the aircraft just flies straight and level."""
        _, _, z, v, heading, mass, w, bank = s
        return (
            abs(bank) < 1e-6
            and abs(w) < 1e-5
            and abs(z - self.target.altitude) < 1e-4
            and abs(heading_change(heading, self.target.heading)) < 1e-6
            and abs(v - self._protected_speed(z, mass)) < 1e-5
            and self.type.excess_power(mass, v, z)[1] >= 0  # it can hold the speed
        )

    def _cruise(self, s, dt):
        """A steady step. It saves most of the time and changes the path by centimetres."""
        x, y, z, v, heading, mass, w, bank = s
        vx, vy = v * math.sin(heading), v * math.cos(heading)
        east, north = self.wind(x, y, z)
        east, north = self.wind(x + (vx + east) * dt / 2, y + (vy + north) * dt / 2, z)  # midpoint
        burnt = self.type.fuel_flow(self.type.drag(mass, v, z)) * dt
        return x + (vx + east) * dt, y + (vy + north) * dt, z, v, heading, mass - burnt, w, bank

    def _runge_kutta(self, s, dt):
        def shifted(k, h):
            return tuple(a + h * b for a, b in zip(s, k))

        k1 = self._derivative(s)
        k2 = self._derivative(shifted(k1, dt / 2))
        k3 = self._derivative(shifted(k2, dt / 2))
        k4 = self._derivative(shifted(k3, dt))
        return tuple(
            v + dt / 6 * (a + 2 * b + 2 * c + d) for v, a, b, c, d in zip(s, k1, k2, k3, k4)
        )

    # --- Limits ---

    def _wanted_speed(self, altitude):
        goal = self.target
        return goal.speed if goal.mach is None else goal.mach * speed_of_sound(altitude)

    def _protected_speed(self, altitude, mass):
        """The target, kept inside the envelope of the present altitude."""
        slow, fast = self.type.speed_limits(mass, altitude)
        return min(max(self._wanted_speed(altitude), slow), fast)

    def _check_speed(self, speed):
        slow, fast = self.type.speed_limits(self.state.mass, self.state.altitude)
        if not slow <= speed <= fast * (1 + 1e-9):
            raise ValueError(f"{self.id}: unable, speed {speed:.1f} is outside [{slow:.1f}, {fast:.1f}] m/s")

    def _check_altitude(self, altitude, speed):
        if not self.type.can_reach(self.state.mass, speed, altitude):
            raise ValueError(f"{self.id}: unable, cannot fly at {altitude:.0f} m with {self.state.mass:.0f} kg")


def _clip(value, limit):
    return min(max(value, -limit), limit)
