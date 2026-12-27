"""Does correcting the plan on the way help? The same bad conditions, with and without a second look.

"one plan": the first advice is flown to the end, whatever happens. "closed loop": the controller
looks again every 30 s and gives new orders if the present ones are no longer safe. The pilots
are slow, the wind is not the forecast, the turns are gentle and the weight is wrong.

Run from the project folder:  python examples/closed_loop.py [cases] [processes] [first seed]
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations

import numpy as np
from break_the_resolver import disturbed
from stress_test import S, random_traffic

from atc_advisor.controller import Controller
from atc_advisor.optimization.resolver import Follower
from atc_advisor.units import FT, KT, NM

LOOK_AGAIN = 30  # [s]


def seen_by_radar(expected, follower):
    """What the controller knows: real position, speed and wind (from Mode S), assumed weight and bank."""
    real, s = follower.flight, follower.flight.state
    ratio = expected.state.mass / follower.first_mass
    mass = min(max(s.mass * ratio, real.type.min_mass), real.type.max_mass)
    offset = np.subtract(real.wind(s.x, s.y, s.altitude), expected.wind(s.x, s.y, s.altitude))

    def wind(x, y, z):
        east, north = expected.wind(x, y, z)
        return east + offset[0], north + offset[1]

    target = replace(real.target, heading=follower.route)
    return replace(real, state=replace(s, mass=mass), target=target, wind=wind, autopilot=expected.autopilot)


def fly_real(traffic, seed, look_again, vertical=False):
    """Return (closest distance [NM], number of orders, number refused).

    With `vertical` it is the part of the minima that is kept at the worst moment, from 0 to 1.
    """
    rng = np.random.default_rng([seed, 1])  # the same reality with and without the second look
    wind_error = rng.normal(size=4) * [15 * KT, 15 * KT, 8 * KT, 8 * KT]
    expected, followers = traffic.flights, {}
    for i, flight in sorted(expected.items()):
        followers[i] = Follower(disturbed(flight, "everything", rng, wind_error)[0])
        followers[i].first_mass = followers[i].flight.state.mass
    controller, given, refused, worst = Controller(S), 0, 0, math.inf
    started = {i: [] for i in followers}
    for time in range(int(S.horizon) + 1):
        if time == 0 or (look_again and time % LOOK_AGAIN == 0):
            seen = {i: seen_by_radar(expected[i], f) for i, f in followers.items()}
            for i, manoeuvre in controller.update(time, seen).items():
                order = controller.orders[i][-1][1]
                real = replace(order, start=time + float(rng.integers(20, 61)))
                followers[i].waiting = sorted([*followers[i].waiting, real], key=lambda o: o.start)
                given += 1
        for i, f in followers.items():
            due = [o for o in f.waiting if o.start - time < 0.5]
            try:
                f.obey(1.0)
                started[i] += due
            except ValueError:
                refused += 1
                controller.unable(i, due[-1].manoeuvre)
            for order in [o for o in started[i] if o is not f.vector]:
                controller.finished(i, order.manoeuvre)
                started[i].remove(order)
        for a, b in combinations([f.flight.state for f in followers.values()], 2):
            if vertical:
                kept = max(math.hypot(a.x - b.x, a.y - b.y) / (5 * NM), abs(a.altitude - b.altitude) / (1000 * FT))
                worst = min(worst, kept, 1.0)
            elif abs(a.altitude - b.altitude) < 990 * FT:
                worst = min(worst, math.hypot(a.x - b.x, a.y - b.y) / NM)
        for f in followers.values():
            f.advance(1.0)
    return worst, given, refused


def one_case(seed):
    traffic = random_traffic(np.random.default_rng(seed))
    start = [f.state for f in traffic.flights.values()]
    if any(math.hypot(a.x - b.x, a.y - b.y) < 12 * NM for a, b in combinations(start, 2)):
        return None
    once = fly_real(traffic, seed, False)
    return (seed, once, fly_real(traffic, seed, True))


def main(cases=100, processes=14, first=20000):
    with ProcessPoolExecutor(processes) as pool:
        done = [r for r in pool.map(one_case, range(first, first + cases)) if r]
    print(f"{len(done)} cases of random traffic, everything goes wrong at the same time")
    for name, k in (("one plan", 1), ("closed loop", 2)):
        d, orders, refused = np.array([r[k] for r in done]).T
        print(f"{name:12s} below 5 NM {(d < 5).sum():3d}  below 4 NM {(d < 4).sum():3d}  smallest {d.min():5.2f} NM"
              f"  orders per case {orders.mean():.2f}  refused {refused.sum():.0f}")
    for seed, a, b in done:
        if min(a[0], b[0]) < 5:
            print(f"  seed {seed}: one plan {a[0]:.2f} NM, closed loop {b[0]:.2f} NM ({b[1]} orders)")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
