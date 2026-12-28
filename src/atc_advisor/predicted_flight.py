"""A real aircraft for the resolver: it follows the path that the network predicts until it gets an order (SI units).

`point_mass.PointMassFlight` keeps its heading for ever. A real one follows a route with turns and climbs, and nobody
sends us that route: the network predicts it. So `PredictedFlight` has two ways to fly, apart for the horizontal
and the vertical part:

    own navigation   exactly the predicted path, the same one that raised the alert
    ordered          the physics of `point_mass`, from the state that it had when the order started

After a vector it returns to the predicted route and follows it, some seconds late. A new speed moves it along the same
route faster or slower. After the last horizon (5 min) the route goes on straight and level: that part is a guess.

The weight is not transmitted, so it is assumed, and the resolver already tries lighter and heavier aircraft.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass, field, replace

import numpy as np

from .atmosphere import Steady, speed_of_sound
from .engine import Clearance
from .fleet import FLEET
from .performance import aircraft_type
from .point_mass import PointMassFlight, PointMassState

AHEAD = 40.0  # s: to join the route again it aims at the point where the route will be after this time (assumed)
LATE = 120.0  # s: more than any vector of the resolver can lose
USUAL_WEIGHT = 0.75  # of the maximum take-off weight, the middle of `fleet.random_mass` (assumed)
SLOWEST = 0.7  # of its normal minimum speed: near the stall, whatever the exact number is (assumed)
STANDARD = "A320"  # for the types without a performance model


class Route:
    """Straight pieces between (time, x, y, altitude). After the last one it goes on straight and level."""

    def __init__(self, times, points):
        self.times, self.points = [float(t) for t in times], [tuple(map(float, p)) for p in points]
        last = self._velocity(len(self.times) - 2)
        self.velocities = [self._velocity(k) for k in range(len(self.times) - 1)] + [(last[0], last[1], 0.0)]

    def _velocity(self, k):
        dt = self.times[k + 1] - self.times[k]
        return tuple((b - a) / dt for a, b in zip(self.points[k], self.points[k + 1]))

    def at(self, t):
        """Return (position, velocity)."""
        k = max(0, bisect_right(self.times, t) - 1)
        rest, v = t - self.times[k], self.velocities[k]
        return tuple(p + rest * u for p, u in zip(self.points[k], v)), v

    def nearest(self, x, y, start):
        """The time of the closest point of the route, not before `start`."""
        best = (math.inf, start)
        for k, (t, p, v) in enumerate(zip(self.times, self.points, self.velocities)):
            end = self.times[k + 1] if k + 1 < len(self.times) else math.inf
            speed_sq = v[0] ** 2 + v[1] ** 2
            if end < start or speed_sq == 0:
                continue
            when = min(max(t + ((x - p[0]) * v[0] + (y - p[1]) * v[1]) / speed_sq, start, t), end)
            gap = math.hypot(p[0] + (when - t) * v[0] - x, p[1] + (when - t) * v[1] - y)
            best = min(best, (gap, when))
        return best[1]


@dataclass(frozen=True)
class PredictedFlight(PointMassFlight):
    route: Route = field(default=None, compare=False, repr=False)
    doubt: np.ndarray | None = field(default=None, compare=False, repr=False)  # margins at the times of the route [m]
    clock: float = 0.0  # where it is on its route [s]
    on_route: bool = True  # own navigation, horizontal
    joining: bool = False  # after a vector: flying back along the route
    own_level: bool = True
    before: float | None = None  # airspeed when a new one was ordered
    able: bool = True  # False: it is there, but we do not know how it flies, so it gets no orders

    def clear(self, clearance):
        if not self.able:
            raise ValueError(f"{self.id}: no performance data, so it gets no orders")
        if clearance.heading is not None and not self.on_route and clearance.heading == self.route_heading():
            # "Resume own navigation". The vector was longer than the route, so it is behind its clock.
            here = self.route.nearest(self.state.x, self.state.y, max(0.0, self.clock - LATE))
            return replace(self, joining=True, clock=here)
        flight = super().clear(clearance)
        if clearance.heading is not None:
            flight = replace(flight, on_route=False, joining=False)
        if clearance.altitude is not None:
            flight = replace(flight, own_level=False)
        if clearance.mach is not None or clearance.speed is not None:
            flight = replace(flight, before=self.state.speed if self.before is None else self.before)
        return flight

    def route_heading(self):
        """The heading on its route at the start: the resolver uses it as the name of "your route"."""
        return _heading(self.route.velocities[0], self.wind(0, 0, 0))

    def advance(self, dt):
        if self.on_route and self.own_level and self.before is None:
            return self._on_its_route(self.state, self.clock + dt)
        flight = self
        if self.on_route:  # the physics only has to change its level or its speed
            flight = replace(self, target=replace(self.target, heading=self.state.heading))
        if self.joining:
            here = self.route.nearest(self.state.x, self.state.y, self.clock)
            aim, _ = self.route.at(here + AHEAD)
            track = (aim[0] - self.state.x, aim[1] - self.state.y)
            speed = self.state.speed / math.hypot(*track)
            goal = _heading((track[0] * speed, track[1] * speed), self.wind(0, 0, 0))
            flight = replace(self, clock=here, target=replace(self.target, heading=goal))
        if self.own_level:  # its altitude comes from the route: the model does not have to be able to climb it
            level = replace(flight.state, vertical_rate=0.0)
            flight = replace(flight, state=level, target=replace(flight.target, altitude=level.altitude))
        moved = PointMassFlight.advance(flight, dt).state
        if not moved.speed > SLOWEST * self.type.speed_limits(moved.mass, moved.altitude)[0]:
            raise ValueError(f"{self.id}: unable, it cannot hold its speed")
        clock = flight.clock + (0.0 if self.joining else dt)
        if self.on_route:
            if self.before is not None:  # the change of airspeed, seen as a change of ground speed
                _, v = self.route.at(self.clock)
                gained = (self.state.speed + moved.speed) / 2 - self.before
                clock += dt * gained / max(math.hypot(v[0], v[1]), 1.0)
            return flight._on_its_route(moved, clock)
        if self.own_level:
            when = clock if not self.joining else self.route.nearest(moved.x, moved.y, clock)
            point, v = self.route.at(when)
            moved = replace(moved, altitude=point[2], vertical_rate=v[2])
        return replace(flight, state=moved, clock=clock)

    def _on_its_route(self, state, clock):
        point, v = self.route.at(clock)
        state = replace(state, x=point[0], y=point[1], heading=_heading(v, self.wind(0, 0, 0)), bank=0.0)
        if self.own_level:
            state = replace(state, altitude=point[2], vertical_rate=v[2])
        return replace(self, state=state, clock=clock)

    def velocity(self):
        if self.on_route and self.own_level and self.before is None:
            return self.route.at(self.clock)[1]
        return super().velocity()


def from_prediction(id, code, times, points, goal=None, wind=None, doubt=None):
    """The flight of one real aircraft.

    `points` are (x, y, altitude) at `times`, the first one now. `goal` is the altitude that its pilot has selected,
    if we know it, and `wind` the measured (east, north). Without a wind, it is the one that explains the ground
    speed of an aircraft of this type at its usual Mach number: right along the track, unknown across it.
    `doubt` are the margins (horizontal, vertical) of each point.
    """
    route = Route(times, points)
    x, y, altitude = route.points[0]
    known, code = code in FLEET, code if code in FLEET else STANDARD
    kind, mach = aircraft_type(code), FLEET[code][1]
    vx, vy, climb = route.velocities[0]
    ground = math.hypot(vx, vy)
    if goal is None or not math.isfinite(goal):
        goal = route.points[-1][2]
    for measured in ([wind] if wind is not None else []) + [None]:
        if measured is None:
            extra = (ground - mach * speed_of_sound(altitude)) / max(ground, 1.0)
            measured = (vx * extra, vy * extra)
        blowing = Steady(*map(float, measured))
        speed, heading = math.hypot(vx - blowing.east, vy - blowing.north), _heading((vx, vy), measured)
        for share in (USUAL_WEIGHT, 0.68, 0.60, 0.0):  # it is there, so it has a weight that can fly there
            mass = max(kind.min_mass, share * kind.max_mass)
            slow, fast = kind.speed_limits(mass, altitude)
            if slow <= speed <= fast and kind.can_reach(mass, speed, altitude):
                state = PointMassState(x, y, altitude, speed, heading, mass, climb)
                target = Clearance(heading=heading, altitude=float(goal), mach=speed / speed_of_sound(altitude))
                return PredictedFlight(id, state, target, kind, blowing, route=route, doubt=doubt), known
    state = PointMassState(x, y, altitude, speed, heading, USUAL_WEIGHT * kind.max_mass, climb)
    target = Clearance(heading=heading, altitude=float(goal), mach=speed / speed_of_sound(altitude))
    return PredictedFlight(id, state, target, kind, blowing, route=route, doubt=doubt, able=False), False


def _heading(velocity, wind):
    """Where the nose points to move over the ground with that velocity in that wind."""
    return math.atan2(velocity[0] - wind[0], velocity[1] - wind[1]) % math.tau
