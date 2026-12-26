"""Try to break the plans: what happens when reality is WORSE than the resolver assumed?

Each plan is flown under one kind of trouble at a time, and then under all of them. Distances
are measured directly, and nobody corrects the plan on the way, which a controller would do.

Run from the project folder:  python examples/break_the_resolver.py [cases] [processes] [first seed] [late reaction, s]
"""

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import combinations

import numpy as np
from stress_test import S, random_traffic

from atc_advisor.optimization.resolver import advise, fly
from atc_advisor.units import FT, KT, NM

TROUBLES = ("as assumed", "slow pilots", "wrong wind", "gentle turns", "wrong weight", "everything")


def disturbed(flight, trouble, rng, wind_error):
    """Return the real flight and its real reaction time."""
    every = trouble == "everything"
    reaction = S.reaction
    if every or trouble == "slow pilots":
        reaction = float(rng.integers(20, 61))
    if every or trouble == "gentle turns":
        flight = replace(flight, autopilot=replace(flight.autopilot, bank=math.radians(rng.uniform(10, 16))))
    if every or trouble == "wrong weight":
        mass = flight.state.mass * rng.uniform(0.80, 1.20)
        mass = min(max(mass, flight.type.min_mass), flight.type.max_mass)
        flight = replace(flight, state=replace(flight.state, mass=mass))
    if every or trouble == "wrong wind":
        expected, (e, n, de, dn) = flight.wind, wind_error

        def wind(x, y, z):  # the error is different at each level
            east, north = expected(x, y, z)
            level = (z - 34000 * FT) / 1000
            return east + e + de * level, north + n + dn * level

        # On its route the real aircraft holds its TRACK, so the autopilot corrects the crosswind
        # error. On a vector it holds the ordered heading and really drifts.
        s = flight.state
        track = np.array([math.sin(s.heading), math.cos(s.heading)]) * s.speed + expected(s.x, s.y, s.altitude)
        track /= np.hypot(*track)
        east, north = wind(s.x, s.y, s.altitude)
        across = east * track[1] - north * track[0]
        fix = math.atan2(*track) - math.asin(across / s.speed) - s.heading
        target = replace(flight.target, heading=(flight.target.heading + fix) % math.tau)
        flight = replace(flight, wind=wind, target=target, state=replace(s, heading=(s.heading + fix) % math.tau))
    return flight, reaction


def closest(traffic, manoeuvres, trouble, rng):
    wind_error = rng.normal(size=4) * [15 * KT, 15 * KT, 8 * KT, 8 * KT]
    paths = []
    for name, flight in sorted(traffic.flights.items()):
        route = fly(flight, None, None, S.look_ahead, 1.0, 0.0)[-1]
        real, reaction = disturbed(flight, trouble, rng, wind_error)
        try:
            paths.append(fly(real, manoeuvres.get(name), route, S.horizon, 1.0, reaction))
        except ValueError:  # the pilot answers "unable": the controller has to ask for another plan
            return math.nan
    worst = math.inf
    for a, b in combinations(paths, 2):
        level = np.abs(a[:, 2] - b[:, 2]) < 990 * FT
        if level.any():
            worst = min(worst, float(np.hypot(*(a - b)[level, :2].T).min()) / NM)
    return worst


def one_case(seed, late=60):
    rng = np.random.default_rng(seed)
    traffic = random_traffic(rng)
    start = [f.state for f in traffic.flights.values()]
    if any(math.hypot(a.x - b.x, a.y - b.y) < 12 * NM for a, b in combinations(start, 2)):
        return None
    began = time.perf_counter()
    advice = advise(traffic, replace(S, late_reaction=late))
    seconds = time.perf_counter() - began
    if not advice.plans:
        return (len(traffic.flights), seconds, [], seed, False) if "No conflict" not in advice.message else None
    best = advice.plans[0]
    return len(traffic.flights), seconds, [closest(traffic, best.manoeuvres, t, rng) for t in TROUBLES], seed, best.needs_quick_pilots


def main(cases=200, processes=14, first=10000, late=60):
    with ProcessPoolExecutor(processes) as pool:
        done = [r for r in pool.map(partial(one_case, late=late), range(first, first + cases)) if r]
    solved = np.array([r[2] for r in done if r[2]])
    print(f"{len(done)} cases with a conflict, {len(solved)} solved. The best plan, flown in bad conditions:")
    print(f"{'trouble':15s}{'below 5 NM':>12s}{'below 4 NM':>12s}{'smallest':>10s}{'typical':>9s}{'refused':>9s}")
    for n, trouble in enumerate(TROUBLES):
        d = solved[:, n]
        refused = np.isnan(d).sum()
        d = d[~np.isnan(d)]
        print(f"{trouble:15s}{(d < 5).mean():12.1%}{(d < 4).mean():12.1%}{d.min():7.2f} NM{np.median(d):6.1f} NM{refused:9d}")
    for r in done:
        if r[2] and np.nanmin(r[2]) < 5:
            print(f"  failed: seed {r[3]}, needs quick pilots: {r[4]}, " + " ".join(f"{d:.2f}" for d in r[2]))
    print(f"{sum(r[4] for r in done)} plans need quick pilots")
    print(f"Time per case: median {np.median([r[1] for r in done]):.0f} s")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
