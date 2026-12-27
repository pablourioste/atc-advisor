"""Give the resolver random traffic and check its plans in conditions that it did not assume.

Every plan is flown again with a different real weight and reaction time for each aircraft, and
the distances are measured directly, without the code of the resolver or of `conflict.py`.

Run from the project folder:  python examples/stress_test.py [cases] [processes] [1 for the types of the real traffic]
"""

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import combinations

import numpy as np

from atc_advisor.atmosphere import speed_of_sound, uniform_wind
from atc_advisor.engine import Airspace, Clearance
from atc_advisor.fleet import FLEET, random_mass, random_type
from atc_advisor.optimization.resolver import Settings, advise, fly
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FT, KT, NM

S = Settings()


def random_traffic(rng, mixed=False):
    """3 to 8 A320s, or aircraft of the types of the real traffic, that pass within 25 NM of the same point, at 5 levels. A third change level."""
    wind = uniform_wind(rng.uniform(0, math.tau), rng.uniform(0, 80) * KT)
    flights = []
    for n in range(rng.integers(3, 9)):
        altitude = 1000 * FT * rng.integers(32, 37)
        heading, mach = rng.uniform(0, math.tau), rng.uniform(0.75, 0.80)
        code, mass = "A320", None
        if mixed:
            code = random_type(rng)
            mach, mass = FLEET[code][1] + rng.uniform(-0.02, 0.01), random_mass(code, rng)
        away = mach * speed_of_sound(altitude) * rng.uniform(150, 550)
        side = rng.uniform(-25, 25) * NM
        x = -away * math.sin(heading) + side * math.cos(heading)
        y = -away * math.cos(heading) - side * math.sin(heading)
        mass = mass or rng.uniform(56000, 70000)
        try:
            flight = PointMassFlight.cruising(f"F{n}", x, y, altitude, mach, heading, mass, code, wind=wind)
            if rng.random() < 1 / 3:
                flight = flight.clear(Clearance(altitude=1000 * FT * rng.integers(31, 37)))
        except ValueError:  # too heavy for that level: in reality it would not be there
            continue
        flights.append(flight)
    return Airspace(flights)


def worst_distance(traffic, manoeuvres, rng=None, duration=S.horizon):
    """Smallest horizontal distance [NM] while the altitudes differ by less than 990 ft."""
    paths = []
    for name, flight in sorted(traffic.flights.items()):
        route = fly(flight, None, None, S.look_ahead, 1.0, 0.0)[-1]  # what the controller expects
        reaction = S.reaction
        if rng is not None:
            reaction = float(rng.integers(5, 31))
            mass = flight.state.mass * rng.uniform(1 - S.mass_error, 1 + S.mass_error)
            flight = replace(flight, state=replace(flight.state, mass=mass))
        paths.append(fly(flight, manoeuvres.get(name), route, duration, 1.0, reaction))
    worst = math.inf
    for a, b in combinations(paths, 2):
        close = np.abs(a[:, 2] - b[:, 2]) < 990 * FT
        if close.any():
            worst = min(worst, float(np.hypot(*(a - b)[close, :2].T).min()) / NM)
    return worst


def one_case(seed, mixed=False):
    rng = np.random.default_rng(seed)
    traffic = random_traffic(rng, mixed)
    # Traffic that starts in conflict, or nearly, is not a fair question.
    start = [f.state for _, f in sorted(traffic.flights.items())]
    if any(math.hypot(a.x - b.x, a.y - b.y) < 12 * NM for a, b in combinations(start, 2)):
        return None
    began = time.perf_counter()
    advice = advise(traffic, S)
    seconds = time.perf_counter() - began
    truth = worst_distance(traffic, {}, duration=S.look_ahead) if not advice.conflicts and not advice.plans else None
    results = [worst_distance(traffic, p.manoeuvres, rng) for p in advice.plans for _ in range(3)]
    quiet = "No conflict" in advice.message
    return seed, len(traffic.flights), quiet, truth, results, seconds, advice.message


def main(cases=100, processes=10, mixed=0):
    with ProcessPoolExecutor(processes) as pool:
        done = [r for r in pool.map(partial(one_case, mixed=bool(mixed)), range(cases)) if r]
    quiet = [r for r in done if r[2]]
    asked = [r for r in done if not r[2]]
    solved = [r for r in asked if r[4]]
    flown = [(d, r[0]) for r in solved for d in r[4]]
    print(f"{len(done)} valid cases: {len(quiet)} without conflict, {len(asked)} with a possible conflict")
    print(f"Solved: {len(solved)} of {len(asked)}")
    for r in asked:
        if not r[4]:
            print(f"  seed {r[0]} ({r[1]} aircraft): {r[6]}")
    missed = [r for r in quiet if r[3] is not None and r[3] < 5]
    print(f"Said 'no conflict' but separation is lost within 10 min: {len(missed)} {[r[0] for r in missed]}")
    below = [x for x in flown if x[0] < 5]
    print(f"Plans flown with random weights and reactions: {len(flown)}, below 5 NM: {len(below)} {below[:9]}")
    if flown:
        print(f"Smallest distance: {min(flown)[0]:.2f} NM")
    times = sorted(r[5] for r in asked)
    if times:
        print(f"Time per case: median {times[len(times) // 2]:.0f} s, longest {times[-1]:.0f} s")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
