"""Conflict resolution: find the cheapest safe manoeuvres and explain them (SI units).

1. Catalogue. Each aircraft in conflict gets a list of realistic manoeuvres: a vector that later
   returns to the route, a new level, or a new speed. All are flown by the engine.
2. Compatibility. Two manoeuvres are compatible if the aircraft stay separated for the whole
   horizon, for every weight inside the uncertainty and with an extra buffer. This must also hold
   if one pilot, or both, start late. Plans that need quick pilots are a last resort, and say so.
   Aircraft that are already inside the buffer only have to keep the part that they have.
3. Search. Choose one option per aircraft ("do nothing" is free) with the lowest total cost and
   every pair compatible. Plans are explored in order of cost, so the first one found is the
   global optimum OF THE CATALOGUE. There are no local minima, unlike IPOPT.
   If no plan is safe, `least_bad` has the one that keeps the aircraft as far apart as possible.
   A plan that takes somebody into a wake costs more, and says so. It is not forbidden: the
   rules do not ask for more separation en route (see `wake.py`).
4. Independent check. Each plan is flown again with a finer step, and `conflict.py` decides.

All the numbers in `Settings` are assumed, to be discussed with a controller.
"""

import heapq
import math
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import combinations, count, product

import numpy as np

from .. import native
from ..atmosphere import G
from ..engine import Clearance, heading_change
from ..rules import EN_ROUTE, Minima
from ..separation import MAX_RELATIVE_ACCELERATION, VERTICAL_TOLERANCE, conflicts_along
from ..units import FT, KT, NM
from ..wake import describe, find_encounter


@dataclass(frozen=True)
class Settings:
    minima: Minima = EN_ROUTE
    look_ahead: float = 600.0  # a conflict that starts later than this is not treated yet [s]
    horizon: float = 900.0  # a plan must be safe for this long [s]
    dt: float = 3.0  # step of the search [s]
    reaction: float = 15.0  # from the advice until the aircraft starts to move [s]
    late_reaction: float = 60.0  # the plan must also work if a pilot is this slow [s]
    mass_error: float = 0.10  # relative; use 0 when the aircraft reports its weight
    buffer: float = 1 * NM  # added to the horizontal minimum
    own_room: bool = False  # True: two aircraft that are already nearer than that only keep the buffer that they have
    # Catalogue
    turns_deg: tuple = (10, 20, 30)
    holds: tuple = (60.0, 120.0, 180.0, 240.0)  # time on the vector before it returns [s]
    levels_ft: tuple = (1000, 2000)
    machs: tuple = (0.02, 0.04)
    speeds_kt: tuple = (10, 20)  # only for flights without a Mach number
    # Cost, in equivalent seconds of delay
    per_aircraft: float = 60.0  # one more instruction: work for the controller and the pilot
    per_1000_ft: float = 30.0
    wrong_level: float = 30.0  # level reserved for the opposite direction (ICAO Annex 2, RVSM)
    wake: float = 120.0  # crossing a wake as strong as an A320 5 NM ahead; a stronger one costs more
    # Search
    suggestions: int = 3
    max_plans: int = 200_000
    # Only for flights with a `doubt`, the margins of their prediction: it looks for a plan that holds with all of
    # it and, if there is none, with these smaller parts.
    doubts: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)
    doubt: float = 0.0  # the part in use
    worth_it: float = 0.1  # an unsafe plan must recover this part of the minima to be proposed


@dataclass(frozen=True)
class Manoeuvre:
    kind: str  # "heading", "level" or "speed"
    text: str
    clearance: Clearance
    hold: float | None = None  # only for vectors: seconds until it returns to the route


@dataclass(frozen=True)
class Plan:
    manoeuvres: dict  # flight id -> Manoeuvre
    cost: float  # equivalent seconds
    delay: float  # sum of the time gained or lost by the aircraft [s]
    closest: float  # smallest horizontal distance with less than 1000 ft, or inf [m]
    reason: str = ""
    needs_quick_pilots: bool = False  # True if a pilot who reacts late could lose separation
    wakes: tuple = ()  # the `wake.Encounter`s of the aircraft that it moves
    holds: float | None = None  # part of the margins of the predictions that it can take, if they have margins


@dataclass(frozen=True)
class Advice:
    conflicts: list  # what happens if nobody acts
    plans: list = field(default_factory=list)  # the cheapest first
    message: str = ""
    least_bad: Plan | None = None  # NOT SAFE. Only when there are no plans and it helps clearly
    wakes: list = field(default_factory=list)  # the wakes that will be met if nobody acts


@dataclass
class _Option:
    manoeuvre: Manoeuvre | None  # None is "do nothing"
    path: np.ndarray  # (times, 3), with the expected weight
    radius: np.ndarray  # (times,), how far the other weights are horizontally
    low: np.ndarray  # lowest and highest altitude among all the weights
    high: np.ndarray
    cost: float = 0.0
    delay: float = 0.0
    doubt: np.ndarray | None = None  # (times, 2): margin of the prediction, horizontal and vertical
    before: np.ndarray | None = None  # the path without this order
    parts: dict = field(default_factory=dict, init=False, repr=False)  # see `_compatible`
    late: object = None  # the same manoeuvre started late, or a function that flies it if needed

    def starts(self):
        """The option as planned and, if it has one, with the late start."""
        if callable(self.late):
            self.late = self.late()
        return (self, self.late) if self.late else (self,)


def advise(airspace, settings=Settings(), orders=None, refused=frozenset(), movers=None):
    """`_advise`, and again with `own_room` if there was no plan that also works with slow pilots.

    Two aircraft side by side at 5.5 NM can never have 6 NM in the first minute, so with the whole buffer every plan
    is refused, also a turn away from each other. The minimum itself is never reduced.
    """
    advice = _advise(airspace, settings, orders, refused, movers)
    if advice.message == CLEAR or any(not p.needs_quick_pilots for p in advice.plans) or settings.own_room:
        return advice
    other = _advise(airspace, replace(settings, own_room=True), orders, refused, movers)
    if advice.plans and all(p.needs_quick_pilots for p in other.plans):
        return advice
    other = replace(other, plans=[replace(p, reason=p.reason + LESS_ROOM) for p in other.plans])
    return other if other.plans or other.least_bad else advice


TURNING = 30.0  # s that a turn needs to open some distance (assumed)
CLEAR = "No conflict expected."
LESS_ROOM = " They are already near the minimum: this plan keeps it, with less than the usual buffer."


def _advise(airspace, settings, orders, refused, movers):
    """Return an `Advice` with up to `settings.suggestions` different plans.

    `orders` ({flight id: [Order]}) are the instructions still being followed: "do nothing" then
    means to continue with them. `refused` has the (flight id, clearance) pairs that a pilot could
    not accept. While a flight is on a vector, `flight.target.heading` must be its route.

    With `movers`, only those flights can get orders, and what happens between two of the others is not
    looked at: in real traffic there is always another problem somewhere, and it has its own advice.
    """
    s, orders = settings, orders or {}
    flights = airspace.flights
    ids = sorted(flights)
    options = {i: [_option(flights[i], None, None, s, orders.get(i, ()))] for i in ids}
    soon = round(s.look_ahead / s.dt) + 1
    pairs = [p for p in combinations(ids, 2) if movers is None or not movers.isdisjoint(p)]
    ahead = [e for a, b in pairs for e in _wakes(flights, a, options[a][0], b, options[b][0], s)]
    ahead = sorted((e for e in ahead if e.start < s.look_ahead), key=lambda e: e.start)
    if all(_compatible(options[a][0], options[b][0], 0.0, s, soon) for a, b in pairs):
        return Advice([], message=CLEAR, wakes=ahead)

    conflicts = conflicts_along(ids, np.array([options[i][0].path for i in ids]), s.dt, s.minima)
    in_time = [c for c in conflicts if c.start < s.look_ahead and (c.a, c.b) in pairs]
    # Every pair that is not clean over the whole horizon, with the buffer.
    unsafe = [p for p in pairs if not _compatible(options[p[0]][0], options[p[1]][0], None, s)]
    movable = sorted({i for pair in unsafe for i in pair if movers is None or i in movers})
    fixed = [i for i in ids if i not in movable]
    for i in movable:
        nominal = options[i][0]
        for m in catalogue(flights[i], s):
            if (i, m.clearance) in refused:
                continue
            option = _option(flights[i], m, nominal, s, orders.get(i, ()))
            if option and all(_compatible(option, options[j][0], None, s) for j in fixed):
                options[i].append(option)

    @cache  # they are the same with any part of the margins
    def wakes(i, a, j, b):  # of two chosen options, if one of them is an order
        x, y = options[i][a], options[j][b]
        return _wakes(flights, i, x, j, y, s) if x.manoeuvre or y.manoeuvre else ()

    def solve(options, s):
        known, others = {}, {j: options[j][0] for j in fixed}  # known: flights already flown by the check
        verify = partial(_verified, airspace, s=s, known=known, orders=orders, pairs=pairs)
        plans, complete = _search(movable, options, others, s, verify, wakes)
        return [replace(p, reason=_explain(p, in_time)) for p in plans], complete

    if any(o[0].doubt is not None for o in options.values()):
        for part in s.doubts[:-1]:
            plans, _ = solve(options, replace(s, doubt=part))
            if plans:
                plans = [replace(p, holds=part) for p in plans]
                return Advice(in_time, plans, f"{len(plans)} safe option(s).", wakes=ahead)
    plans, complete = solve(options, s)
    if plans:
        return Advice(in_time, plans, f"{len(plans)} safe option(s).", wakes=ahead)
    if s.late_reaction > s.reaction:  # the last resort: the same manoeuvres, only with quick pilots
        quick = {i: [replace(o, late=None) for o in found] for i, found in options.items()}
        plans, _ = solve(quick, replace(s, late_reaction=s.reaction))
        plans = [replace(p, needs_quick_pilots=True, reason=p.reason + QUICK) for p in plans]
        if plans:
            return Advice(in_time, plans, f"{len(plans)} option(s), only if the pilots react quickly.", wakes=ahead)
    if complete:
        message = "NO SAFE MANOEUVRE FOUND in the catalogue. The controller must act."
    else:
        message = "SEARCH LIMIT REACHED without a safe plan. The controller must act."
    return Advice(in_time, [], message, _least_bad(options, s, in_time) if in_time else None, ahead)


QUICK = " WARNING: separation could be lost if a pilot reacts late."


# --- 1. Catalogue ---


def catalogue(flight, s):
    """Every manoeuvre worth trying. The aircraft may still refuse some of them."""
    goal, options = flight.target, []
    for degrees in s.turns_deg:
        for side, name in ((1, "right"), (-1, "left")):
            heading = (goal.heading + side * math.radians(degrees)) % math.tau
            shown = round(math.degrees(heading)) % 360 or 360
            for hold in s.holds:
                text = f"turn {name} heading {shown:03d}, back to the route after {hold:.0f} s"
                options.append(Manoeuvre("heading", text, Clearance(heading=heading), hold))

    present, target = flight.state.altitude / FT, goal.altitude / FT
    levels = {target + side * change for change in s.levels_ft for side in (1, -1)}
    # A climb or descent in progress can also stop at any level on the way.
    low, high = sorted((present, target))
    levels |= {f for f in range(math.ceil(low / 1000) * 1000, math.floor(high / 1000) * 1000 + 1, 1000)}
    for feet in sorted(levels):
        if abs(feet - target) > 1:
            verb = "climb" if feet > present + 1 else "descend" if feet < present - 1 else "stay"
            name = "at" if verb == "stay" else "to"
            text = f"{verb} {name} FL{feet / 100:03.0f}"
            options.append(Manoeuvre("level", text, Clearance(altitude=feet * FT)))

    for side in (1, -1):
        if goal.mach is not None:
            for change in s.machs:
                mach = goal.mach + side * change
                options.append(Manoeuvre("speed", f"fly Mach {mach:.2f}", Clearance(mach=mach)))
        else:
            for change in s.speeds_kt:
                speed = goal.speed + side * change * KT
                options.append(Manoeuvre("speed", f"fly {speed / KT:.0f} kt", Clearance(speed=speed)))
    return options


@dataclass(frozen=True)
class Order:
    """A manoeuvre given to a pilot. `start` is relative to now: negative if already started."""

    start: float  # [s]
    manoeuvre: Manoeuvre
    rejoin: tuple  # where a vector returns to the route [m]


class Follower:
    """A flight that obeys orders: it starts each one on time and returns to its route."""

    def __init__(self, flight, orders=()):
        self.flight, self.route, self.time = flight, flight.target.heading, 0.0
        self.waiting = sorted(orders, key=lambda order: order.start)
        self.vector = None  # the heading order in progress

    def obey(self, dt):
        """Do what has to be done now. Raise ValueError if the aircraft is unable."""
        while self.waiting and self.waiting[0].start - self.time < dt / 2:
            order = self.waiting.pop(0)
            self.flight = self.flight.clear(order.manoeuvre.clearance)
            if order.manoeuvre.hold is not None:  # a new vector replaces the old one
                self.vector = order
        if self.vector and self.vector.start + self.vector.manoeuvre.hold - self.time < dt / 2:
            s, flight = self.flight.state, self.flight
            bank = (flight.autopilot if hasattr(flight, "autopilot") else flight.performance).bank
            heading, distance = _direct_to(flight, self.vector.rejoin)
            turn = abs(heading_change(s.heading, self.route))
            # Start the last turn early: half of its arc, plus the time to roll in and out.
            lead = s.speed**2 / (G * math.tan(bank)) * math.tan(turn / 2) + 5 * s.speed * turn
            if distance <= lead + s.speed * dt:
                self.vector, heading = None, self.route
            self.flight = flight.clear(Clearance(heading=heading))

    def advance(self, dt):
        self.flight = self.flight.advance(dt)
        self.time += dt


def fly(flight, manoeuvre, rejoin, duration, dt, reaction, orders=()):
    """Fly a manoeuvre, after the `orders` already given. Return positions, shape (times, 3)."""
    new = (Order(reaction, manoeuvre, rejoin),) if manoeuvre else ()
    path = native.fly(flight, (*orders, *new), duration, dt)
    if path is not None:
        return path
    follower = Follower(flight, (*orders, *new))
    path = []
    for step in range(round(duration / dt) + 1):
        if step:
            follower.advance(dt)
        s = follower.flight.state
        path.append((s.x, s.y, s.altitude))
        follower.obey(dt)
    return np.array(path)


def _direct_to(flight, point):
    """Return (heading, distance) to a point, correcting the drift of the wind."""
    s = flight.state
    dx, dy = point[0] - s.x, point[1] - s.y
    track = math.atan2(dx, dy)
    east, north = flight.wind(s.x, s.y, s.altitude) if hasattr(flight, "wind") else (0.0, 0.0)
    across = east * math.cos(track) - north * math.sin(track)  # wind towards the right of the track
    drift = math.asin(max(-1.0, min(1.0, across / s.speed)))
    return (track - drift) % math.tau, math.hypot(dx, dy)


def _weights(flight, error):
    """The flight with its expected weight, and with the lightest and the heaviest possible."""
    mass = getattr(flight.state, "mass", None)
    if mass is None or error == 0:
        return [flight]
    low, high = flight.type.min_mass, flight.type.max_mass
    others = (max(mass * (1 - error), low), min(mass * (1 + error), high))
    return [flight] + [replace(flight, state=replace(flight.state, mass=m)) for m in others]


def _option(flight, manoeuvre, nominal, s, orders=()):
    """Fly a manoeuvre with every weight. Return None if the aircraft is unable."""
    if hasattr(flight, "max_step"):
        flight = replace(flight, max_step=1.5)  # within 1 m of the default step, which the final check uses
    level = manoeuvre.clearance.altitude if manoeuvre else None
    changes_level = level is not None or abs(flight.target.altitude - flight.state.altitude) > 1
    changes_level = changes_level or any(o.manoeuvre.clearance.altitude is not None for o in orders)
    # Weight only matters when climbing or descending.
    versions = _weights(flight, s.mass_error) if changes_level else [flight]
    rejoin = nominal.path[round(s.look_ahead / s.dt)] if nominal else None
    try:
        paths = np.array([fly(f, manoeuvre, rejoin, s.horizon, s.dt, s.reaction, orders) for f in versions])
    except ValueError:  # "unable"
        return None
    path = paths[0]
    radius = np.linalg.norm(paths[:, :, :2] - path[:, :2], axis=2).max(axis=0)
    option = _Option(manoeuvre, path, radius, paths[:, :, 2].min(axis=0), paths[:, :, 2].max(axis=0), doubt=_doubt(flight, level, s))
    option.before = nominal.path if nominal else path
    if manoeuvre:
        # Every manoeuvre ends on the route, so the gap at the end is time gained or lost.
        option.delay = float(np.linalg.norm(path[-1, :2] - nominal.path[-1, :2])) / flight.state.speed
        option.cost = s.per_aircraft + option.delay
        if level is not None:
            option.cost += s.per_1000_ft * abs(level - flight.target.altitude) / (1000 * FT)
            option.cost += s.wrong_level * _is_wrong_level(level, flight.target.heading)
        if s.late_reaction > s.reaction:
            option.late = partial(_started_late, flight, manoeuvre, nominal, option, s, orders)
    return option


def _doubt(flight, level, s):
    """The margins of the prediction at every step, or None. After the last horizon they stay the same."""
    if getattr(flight, "doubt", None) is None:
        return None
    times = np.arange(round(s.horizon / s.dt) + 1) * s.dt
    found = np.column_stack([np.interp(times, flight.route.times, m) for m in np.transpose(flight.doubt)])
    if level is not None:
        found[:, 1] = 0.0  # with an order, its altitude is not a guess any more
    return found


def _started_late(flight, manoeuvre, nominal, option, s, orders):
    """The same manoeuvre with the slow reaction, or None if the aircraft is unable."""
    wait = round((s.late_reaction - s.reaction) / s.dt)
    if np.abs(np.diff(nominal.path, n=2, axis=0)).max() > 1.0:  # turning or changing level
        slow = replace(s, reaction=s.reaction + wait * s.dt, late_reaction=0.0)
        return _option(flight, manoeuvre, nominal, slow, orders)
    # In straight and level flight it is the same path, further along the route. The point where
    # it returns to the route also moves, a small error: the final check flies it exactly.
    first, moved = nominal.path[:wait], nominal.path[wait] - nominal.path[0]
    return _Option(
        manoeuvre,
        np.vstack([first, option.path[:-wait] + moved]),
        np.concatenate([np.zeros(wait), option.radius[:-wait]]),
        np.concatenate([first[:, 2], option.low[:-wait]]),
        np.concatenate([first[:, 2], option.high[:-wait]]),
        doubt=option.doubt,
        before=nominal.path,
    )


def _is_wrong_level(altitude, track):
    """RVSM cruising levels: odd (FL290, 310...) for tracks 000-179, even (FL300, 320...) for 180-359."""
    thousands = round(altitude / FT / 1000)
    eastbound = track % math.tau < math.pi
    return 29 <= thousands <= 41 and (thousands % 2 == 1) != eastbound


# --- 2. Compatibility ---


def _compatible(a, b, buffer, s, times=None):
    """True if both stay separated with any weight, and with the part `s.doubt` of the margins of their predictions.

    `buffer` None: the usual one. Then the answer for every part is kept, because the search asks many times.
    """
    if buffer is not None or times is not None:
        return s.doubt <= _largest_part(a, b, buffer or 0.0, s, times)
    known = a.parts.get(id(b))
    if known is None:
        known = a.parts[id(b)] = (_largest_part(a, b, _room(a, b, s) if s.own_room else s.buffer, s), b)  # b stays alive
    return s.doubt <= known[0]


def _largest_part(a, b, buffer, s, times=None):
    """The part of the margins with which they still are separated: negative if not even without margins.

    It is conservative inside each step. Between two samples the relative path is treated as straight. The altitudes
    of all the weights form a band, so the weights between the extremes are covered too. Independent errors add as
    squares.
    """
    distance, vertical = _separations(a, b)
    left = distance - (s.minima.horizontal + buffer + MAX_RELATIVE_ACCELERATION * s.dt**2 / 8)
    above = vertical - (s.minima.vertical - VERTICAL_TOLERANCE)
    if a.doubt is None and b.doubt is None:
        sideways, up = _part(left, 0.0), _part(above, 0.0)
    else:
        both = np.sqrt(sum(o.doubt**2 for o in (a, b) if o.doubt is not None))
        sideways, up = _part(left, np.maximum(both[:-1, 0], both[1:, 0])), _part(above, both[:, 1])
    # In each step one of the two separations is enough.
    enough = np.maximum(sideways, np.minimum(up[:-1], up[1:]))
    return enough[: times and times - 1].min()


def _part(left, margin):
    """How many times the margin fits in what is left."""
    none = np.where(left >= 0, np.inf, -np.inf)
    return np.where(margin > 0, left / np.where(margin > 0, margin, 1.0), none)


def _room(a, b, s):
    """The buffer that two aircraft have before any order can change it, `s.buffer` at most."""
    steps = round((s.late_reaction + TURNING) / s.dt) + 1
    gap = b.before[:steps] - a.before[:steps]
    level = np.abs(gap[:, 2]) < s.minima.vertical
    if not level.any():
        return s.buffer
    nearest = np.linalg.norm(gap[level, :2], axis=1).min() - s.minima.horizontal - MAX_RELATIVE_ACCELERATION * s.dt**2 / 8
    return min(max(float(nearest), 0.0), s.buffer)


def _separations(a, b):
    """Smallest horizontal distance in each step, and vertical one at each moment, for the worst weights."""
    gap = (b.path - a.path)[:, :2]
    start, move = gap[:-1], gap[1:] - gap[:-1]
    speed_sq = np.einsum("ij,ij->i", move, move)
    t = np.clip(-np.einsum("ij,ij->i", start, move) / np.maximum(speed_sq, 1e-12), 0, 1)
    nearest = start + t[:, None] * move
    distance = np.sqrt(np.einsum("ij,ij->i", nearest, nearest))
    radius = a.radius + b.radius
    return distance - np.maximum(radius[:-1], radius[1:]), np.maximum(a.low - b.high, b.low - a.high)


def _always_compatible(a, b, s):
    """Compatible if both start on time, if one starts late and if both do."""
    return all(
        _compatible(x, y, None, s)
        for x in a.starts()
        for y in b.starts()
    )


def _wakes(flights, i, a, j, b, s):
    """The wakes that one of the two finds behind the other, with the expected weights and times."""
    both = (find_encounter(flights[i], flights[j], a.path, b.path, s.dt), find_encounter(flights[j], flights[i], b.path, a.path, s.dt))
    return [e for e in both if e]


# --- 3. Search ---


def _search(ids, options, others, s, verify, wakes):
    """Explore plans from the cheapest. Return (plans, True if the search was exhaustive).

    The cost of the wakes is slow to calculate, so a plan enters the queue without it. When its turn
    comes it is added, and the plan goes back to the queue. It never lowers the cost, so the first
    complete plan that comes out with its full cost is still the cheapest.
    """
    @cache
    def compatible(i, a, j, b):
        return _compatible(options[i][a], options[j][b], None, s)

    # Slow pilots are only checked when a plan is the next candidate: flying them takes time.
    @cache
    def alone_ok(i, a):
        return all(_always_compatible(options[i][a], other, s) for other in others.values())

    @cache
    def late_ok(i, a, j, b):
        return _always_compatible(options[i][a], options[j][b], s)

    @cache
    def met(i, a, j, b):
        return tuple(wakes(i, a, j, b))

    def wakes_of_last(chosen):
        i, a = ids[len(chosen) - 1], chosen[-1]
        found = [met(ids[k], c, i, a) for k, c in enumerate(chosen[:-1])] + [met(i, a, j, 0) for j in others]
        return [e for encounters in found for e in encounters]

    plans, signatures, order = [], [], count()
    queue = [(0.0, next(order), (), True)]  # cost, tie-break, option index of the first aircraft, wakes counted
    for _ in range(s.max_plans):
        if not queue:
            return plans, True
        cost, _, chosen, counted = heapq.heappop(queue)
        n = len(chosen)
        if not counted and s.wake and (extra := s.wake * sum(e.strength for e in wakes_of_last(chosen))):
            heapq.heappush(queue, (cost + extra, next(order), chosen, True))
            continue
        if n and not alone_ok(ids[n - 1], chosen[-1]):
            continue
        if not all(late_ok(ids[k], c, ids[n - 1], chosen[-1]) for k, c in enumerate(chosen[:-1])):
            continue
        if n < len(ids):
            for index, option in enumerate(options[ids[n]]):
                if all(compatible(ids[k], c, ids[n], index) for k, c in enumerate(chosen)):
                    heapq.heappush(queue, (cost + option.cost, next(order), (*chosen, index), False))
            continue
        picked = {i: options[i][c] for i, c in zip(ids, chosen)}
        moved = {i: o for i, o in picked.items() if o.manoeuvre}
        # Offer different ideas: skip a plan that repeats another, or adds orders to it.
        signature = {(i, o.manoeuvre.kind) for i, o in moved.items()}
        if any(old <= signature for old in signatures):
            continue
        manoeuvres = {i: o.manoeuvre for i, o in moved.items()}
        closest = verify(manoeuvres)
        if closest is None:
            continue
        signatures.append(signature)
        plans.append(Plan(manoeuvres, cost, sum(o.delay for o in moved.values()), closest,
                          wakes=tuple(e for n in range(len(chosen)) for e in wakes_of_last(chosen[: n + 1]))))
        if len(plans) == s.suggestions:
            return plans, True
    return plans, False


def _least_bad(options, s, conflicts):
    """The plan with the smallest loss of separation, or None if none is clearly better than nothing.

    It is compared by: the worst moment, then the seconds without separation, then the cost. The
    first two are the mean of quick and slow pilots, because sometimes only the quick ones help.
    None of them can go down when one more aircraft is added, so the first complete plan is the best.
    """
    ids = sorted(options)

    @cache
    def loss(i, a, j, b):
        starts = [(x, y) for x in options[i][a].starts() for y in options[j][b].starts()]
        worst, seconds = np.mean([_shortfall(x, y, s)[:2] for x, y in starts], axis=0)
        return math.ceil(worst / 0.02) * 0.02, seconds  # 0.02 is 0.1 NM: less is not a difference

    order = count()
    queue = [((0.0, 0.0, 0.0), next(order), ())]
    for _ in range(s.max_plans):
        if not queue:
            return None
        (worst, seconds, cost), _, chosen = heapq.heappop(queue)
        n = len(chosen)
        if n == len(ids):
            break
        for index, option in enumerate(options[ids[n]]):
            losses = [loss(ids[k], c, ids[n], index) for k, c in enumerate(chosen)] or [(0.0, 0.0)]
            key = (max(worst, *(x[0] for x in losses)), seconds + sum(x[1] for x in losses), cost + option.cost)
            heapq.heappush(queue, (key, next(order), (*chosen, index)))
    else:
        return None
    nothing = max(loss(i, 0, j, 0)[0] for i, j in combinations(ids, 2))
    moved = {i: options[i][c] for i, c in zip(ids, chosen) if options[i][c].manoeuvre}
    if nothing - worst < s.worth_it:
        return None
    manoeuvres = {i: o.manoeuvre for i, o in moved.items()}
    picked = [options[i][c] for i, c in zip(ids, chosen)]

    def moment(when):  # when: 0 quick pilots, -1 slow ones
        return max(_shortfall(a.starts()[when], b.starts()[when], s) for a, b in combinations(picked, 2))[2:]

    (near, height), (near_late, height_late) = moment(0), moment(-1)
    orders = "; ".join(f"{i}: {m.text}" for i, m in manoeuvres.items())
    reason = (
        f"NOT SAFE, but the best one found. {_problem(conflicts)}. {orders}. Worst moment: {near / NM:.1f} NM and "
        f"{height / FT:.0f} ft with quick pilots, {near_late / NM:.1f} NM and {height_late / FT:.0f} ft with slow ones."
    )
    return Plan(manoeuvres, cost, sum(o.delay for o in moved.values()), near, reason)


def _shortfall(a, b, s):
    """(part of the minima missing at the worst moment, seconds lost, distance and height then).

    0 is separated and 1 is a collision. At each moment the better of the two separations counts.
    """
    distance, height = _separations(a, b)
    distance, vertical = np.maximum(distance, 0.0), np.maximum(np.minimum(height[:-1], height[1:]), 0.0)
    ratio = np.maximum(distance / s.minima.horizontal, vertical / (s.minima.vertical - VERTICAL_TOLERANCE))
    k = int(ratio.argmin())
    return max(0.0, 1.0 - float(ratio[k])), s.dt * float((ratio < 1).sum()), float(distance[k]), float(vertical[k])


# --- 4. Independent check and explanation ---


def _verified(airspace, manoeuvres, s, known, orders, pairs=None, dt=1.0):
    """Fly the plan again, finely. Return the closest distance, or None if separation is lost."""
    ids, closest = sorted(airspace.flights), math.inf
    versions = {i: _weights(airspace.flights[i], s.mass_error) for i in ids}

    def path(i, n, late):
        n, m = min(n, len(versions[i]) - 1), manoeuvres.get(i)
        reaction = s.late_reaction if late and m else s.reaction
        if (i, n, None) not in known:
            known[i, n, None] = fly(versions[i][n], None, None, s.horizon, dt, 0.0, orders.get(i, ()))
        if m and (i, n, m, reaction) not in known:
            rejoin = known[i, n, None][round(s.look_ahead / dt)]
            known[i, n, m, reaction] = fly(versions[i][n], m, rejoin, s.horizon, dt, reaction, orders.get(i, ()))
        return known[(i, n, m, reaction) if m else (i, n, None)]

    speeds = (False, True) if s.late_reaction > s.reaction else (False,)
    for n in range(max(map(len, versions.values()))):
        for a, b in combinations(ids, 2) if pairs is None else pairs:
            for late_a, late_b in product(speeds if a in manoeuvres else (False,), speeds if b in manoeuvres else (False,)):
                try:
                    pair = np.array([path(a, n, late_a), path(b, n, late_b)])
                except ValueError:  # "unable"
                    return None
                if conflicts_along([a, b], pair, dt, s.minima):
                    return None
                gap = pair[0] - pair[1]
                level = np.abs(gap[:, 2]) < s.minima.vertical - VERTICAL_TOLERANCE
                if level.any():
                    closest = min(closest, float(np.linalg.norm(gap[level, :2], axis=1).min()))
    return closest


def _problem(conflicts):
    return "; ".join(
        f"{c.a} and {c.b} will be {c.distance / NM:.1f} NM apart (separation lost in {c.start:.0f} s)"
        for c in conflicts
    ) or "Separation could be lost, depending on the weight of the aircraft"


def _explain(plan, conflicts):
    problem = _problem(conflicts)
    orders = "; ".join(f"{i}: {m.text}" for i, m in plan.manoeuvres.items())
    if math.isinf(plan.closest):
        result = "at least 1000 ft between all aircraft at every moment"
    else:
        result = f"at least {plan.closest / NM:.1f} NM between aircraft at the same level"
    caution = " CAUTION, wake turbulence: " + "; ".join(map(describe, plan.wakes)) + "." if plan.wakes else ""
    return f"{problem}. {orders}. Result: {result}, no new conflicts. Cost: {plan.delay:.0f} s of schedule change.{caution}"
