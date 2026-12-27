"""A simulation where a person decides (SI units). It has no graphics: the screen only draws it.

    sim = Simulation(airspace)
    sim.step()              # fly one second
    if sim.must_look():     # every LOOK_EVERY seconds, or at once if a pilot refuses an order
        sim.look()          # slow: it may take some seconds
    if sim.waiting:         # there is a problem: sim.advice has the plans
        sim.accept(plan)    # or sim.ignore()

The pilots are slow, each time a different number of seconds, as in reality. The optimizer does not
know how many.
"""

import math
from dataclasses import replace
from itertools import combinations

import numpy as np

from ..controller import Controller
from ..optimization.resolver import Follower, Settings, fly
from ..rules import EN_ROUTE
from ..separation import VERTICAL_TOLERANCE

LOOK_EVERY = 30  # s
IGNORE_FOR = 60  # s until the same problem is shown again
PILOT_DELAY = (15, 46)  # s, assumed


class Simulation:
    def __init__(self, airspace, settings=Settings(), seed=0):
        self.settings, self.controller = settings, Controller(settings)
        self.followers = {i: Follower(f) for i, f in sorted(airspace.flights.items())}
        self.rng = np.random.default_rng(seed)
        self.time, self.next_look = 0, 0
        self.advice, self.waiting = None, False
        self.started = {i: [] for i in self.followers}
        self.trails = {i: [] for i in self.followers}
        self.paths = {}  # what each flight will do with the orders it already has
        self.closest = math.inf  # smallest distance until now with less than the vertical minimum [m]
        self.lost = False
        self.log = []  # (time, kind, flight id or None, Manoeuvre or None)
        self._measure()

    def seen(self):
        """What the controller knows. While a flight is on a vector, its target is its route."""
        return {i: replace(f.flight, target=replace(f.flight.target, heading=f.route)) for i, f in self.followers.items()}

    def must_look(self):
        return self.time >= self.next_look and not self.waiting

    def look(self):
        """Ask the optimizer. If there is a problem, wait for the person."""
        self.advice = advice = self.controller.look(self.time, self.seen())
        self.next_look = self.time + LOOK_EVERY
        self.waiting = bool(advice.conflicts or advice.plans)
        self.paths = {i: self._path(i, None) for i in self.followers}
        if self.waiting:
            self.log.append((self.time, "problem", None, None))

    def path_of(self, plan):
        """{flight id: positions} of the flights that a plan moves, to draw it before accepting."""
        return {i: self._path(i, m) for i, m in plan.manoeuvres.items()}

    def accept(self, plan):
        if not self.waiting:
            raise ValueError("there is nothing to decide")
        for i, manoeuvre in self.controller.accept(self.time, self.seen(), plan).items():
            order = self.controller.orders[i][-1][1]
            real = replace(order, start=self.time + float(self.rng.integers(*PILOT_DELAY)))
            self.followers[i].waiting = sorted([*self.followers[i].waiting, real], key=lambda o: o.start)
            self.log.append((self.time, "order", i, manoeuvre))
        self.waiting = False
        self.paths = {i: self._path(i, None) for i in self.followers}

    def ignore(self):
        if not self.waiting:
            raise ValueError("there is nothing to decide")
        self.waiting, self.next_look = False, self.time + IGNORE_FOR
        self.log.append((self.time, "ignored", None, None))

    def step(self):
        """Fly one second."""
        for i, f in self.followers.items():
            due = [o for o in f.waiting if o.start - f.time < 0.5]
            try:
                f.obey(1.0)
                self.started[i] += due
                self.log += [(self.time, "started", i, o.manoeuvre) for o in due]
            except ValueError:  # "unable"
                self.controller.unable(i, due[-1].manoeuvre)
                self.next_look = self.time
                self.log.append((self.time, "unable", i, due[-1].manoeuvre))
            for order in [o for o in self.started[i] if o is not f.vector]:
                self.controller.finished(i, order.manoeuvre)
                self.started[i].remove(order)
                if order.manoeuvre.hold is not None:
                    self.log.append((self.time, "back", i, order.manoeuvre))
        for f in self.followers.values():
            f.advance(1.0)
        self.time += 1
        self._measure()

    def _path(self, i, manoeuvre):
        s, flight, orders = self.settings, self.seen()[i], self.controller.pending(self.time, i)
        path = fly(flight, None, None, s.look_ahead, s.dt, 0.0, orders)
        if manoeuvre is None:
            return path
        return fly(flight, manoeuvre, tuple(path[-1]), s.look_ahead, s.dt, s.reaction, orders)

    def _measure(self):
        """Measured on the real positions, not on the predictions of the optimizer."""
        states = {i: f.flight.state for i, f in self.followers.items()}
        if self.time % 5 == 0:
            for i, s in states.items():
                self.trails[i].append((s.x, s.y))
        for a, b in combinations(states.values(), 2):
            if abs(a.altitude - b.altitude) < EN_ROUTE.vertical - VERTICAL_TOLERANCE:
                distance = math.hypot(a.x - b.x, a.y - b.y)
                self.closest = min(self.closest, distance)
                self.lost = self.lost or distance < EN_ROUTE.horizontal
