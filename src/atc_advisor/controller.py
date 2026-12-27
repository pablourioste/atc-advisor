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
        s, airspace = self.settings, Airspace(flights.values())
        orders = {i: self.pending(time, i) for i in flights}
        self.advice = advise(airspace, s, orders, frozenset(self.refused))
        plan = self.advice.plans[0] if self.advice.plans else self.advice.least_bad
        if plan is None:
            return {}
        chosen = plan.manoeuvres
        for i, manoeuvre in chosen.items():
            route = _route_point(flights[i], orders[i], s)
            self.orders.setdefault(i, []).append((time, Order(s.reaction, manoeuvre, route)))
        return chosen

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
