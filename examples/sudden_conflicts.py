"""Conflicts that appear suddenly, when it is too late for a safe plan: does the least bad one help?

Two A320 at the same level will pass within 2 NM, and lose separation 15-60 s after they are first
seen. Pilots, wind, turns and weight are as bad as in closed_loop.py. The last barrier of real
aircraft (TCAS) is not simulated.

Run from the project folder:  python examples/sudden_conflicts.py [cases] [processes]
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from closed_loop import fly_real

from atc_advisor import controller as controller_module
from atc_advisor.atmosphere import speed_of_sound
from atc_advisor.engine import Airspace
from atc_advisor.optimization.resolver import advise
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FT, NM


def sudden(rng):
    """Return a pair that loses separation soon."""
    z, seconds = 35000 * FT, rng.uniform(15, 60)
    speed = 0.78 * speed_of_sound(z)
    angle = rng.uniform(math.radians(40), math.pi) * rng.choice([1, -1])
    miss = rng.uniform(-2, 2) * NM
    closing = 2 * speed * abs(math.sin(angle / 2))
    to_go = seconds + math.sqrt((5 * NM) ** 2 - miss**2) / closing  # until the closest point
    flights = []
    for name, heading, side in (("A", 0.0, 0.0), ("B", angle, miss)):
        # B is moved across the relative velocity, so that the closest distance is `miss`.
        across = angle / 2
        x = -speed * to_go * math.sin(heading) + side * math.sin(across)
        y = -speed * to_go * math.cos(heading) + side * math.cos(across)
        flights.append(PointMassFlight.cruising(name, x, y, z, 0.78, heading, rng.uniform(58000, 68000)))
    return Airspace(flights)


def without(*args, **kwargs):
    from dataclasses import replace

    return replace(advise(*args, **kwargs), least_bad=None)


def one_case(seed):
    traffic = sudden(np.random.default_rng(seed))
    first = advise(traffic)
    results = []
    for how in (without, advise):
        controller_module.advise = how
        results.append(fly_real(traffic, seed, True, vertical=True)[0])
    controller_module.advise = advise
    return bool(first.plans), first.least_bad is not None, *results


def main(cases=60, processes=10):
    with ProcessPoolExecutor(processes) as pool:
        done = list(pool.map(one_case, range(cases)))
    plans, least, before, after = np.array(done, dtype=float).T
    print(f"{cases} sudden conflicts: {plans.sum():.0f} still had a plan, {least.sum():.0f} only a least bad one")
    pick = plans == 0
    print("Of those without a safe plan, separation kept at the worst moment (1 = all, 0 = collision):")
    for name, v in (("no advice", before[pick]), ("least bad plan", after[pick])):
        print(f"  {name:15s} median {np.median(v):.2f}, below half {(v < 0.5).mean():.0%}, below a quarter {(v < 0.25).mean():.0%}")
    print(f"  better in {(after > before + 0.02)[pick].sum()}, the same in {(abs(after - before) <= 0.02)[pick].sum()}, "
          f"worse in {(after < before - 0.02)[pick].sum()}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
