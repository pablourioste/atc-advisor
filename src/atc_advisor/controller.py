"""Closed loop: look again every few seconds and correct the plan (SI units).

A plan is a prediction, and reality differs: pilots are slow and the wind is not the forecast.
`Controller` remembers the orders it gave. At every radar update it checks whether they are
still safe, and asks the resolver for a new plan only if they are not.
"""

from dataclasses import replace

from .engine import Airspace
from .optimization.resolver import Order, Settings, advise, fly


class Controller:
    def __init__(self, settings=Settings()):
        self.settings = settings
        self.orders = {}  # flight id -> [(time given, Order with start relative to that time)]
        self.refused = set()
        self.advice = None  # the last one

    def pending(self, time, flight_id):
        """The orders of a flight, with `start` relative to `time`."""
        return [replace(o, start=o.start - (time - given)) for given, o in self.orders.get(flight_id, [])]

    def update(self, time, flights):
        """Return the new orders, {flight id: Manoeuvre}, or {} if nothing has to change.

        If there is no safe plan it gives the least bad one: look at `advice.plans` to know it.

        `flights` ({id: flight}) is what the radar sees now. The target of each one has the
        heading of its ROUTE, and the level and speed that its pilot has selected.
        """
        advice = self.look(time, flights)
        plan = advice.plans[0] if advice.plans else advice.least_bad
        return self.accept(time, flights, plan) if plan else {}

    def look(self, time, flights):
        """Return the `Advice` for this moment, without giving any order: a person decides."""
        orders = {i: self.pending(time, i) for i in flights}
        self.advice = advise(Airspace(flights.values()), self.settings, orders, frozenset(self.refused))
        return self.advice

    def accept(self, time, flights, plan):
        """Give the orders of a plan. `time` and `flights` must be the ones it was made for."""
        for i, manoeuvre in plan.manoeuvres.items():
            route = _route_point(flights[i], self.pending(time, i), self.settings)
            self.orders.setdefault(i, []).append((time, Order(self.settings.reaction, manoeuvre, route)))
        return plan.manoeuvres

    def finished(self, flight_id, manoeuvre):
        """The pilot reports it done: back on the route, or the new level or speed selected."""
        orders = self.orders[flight_id]
        orders.remove(next(entry for entry in orders if entry[1].manoeuvre == manoeuvre))  # the oldest

    def unable(self, flight_id, manoeuvre):
        """The pilot cannot accept it: forget the order and do not propose it again."""
        self.finished(flight_id, manoeuvre)
        self.refused.add((flight_id, manoeuvre.clearance))


def _route_point(flight, orders, s):
    """Where a vector given now must return to the route: the same point that the resolver used."""
    path = fly(flight, None, None, s.look_ahead, 1.0, 0.0, orders)
    return tuple(path[-1])
