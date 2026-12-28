"""What to do when no plan is safe any more."""

import math
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest
from test_controller import crossing
from test_resolver import SMALL, S, flown, meeting

from atc_advisor.controller import Controller
from atc_advisor.engine import Airspace
from atc_advisor.optimization.resolver import _least_bad, _option, _shortfall, advise, catalogue
from atc_advisor.separation import conflicts_along
from atc_advisor.units import FT, NM


def worst_moment(traffic, manoeuvres):
    """Largest missing part of the minima with quick pilots, measured on the flown paths."""

    class Fake:
        pass

    fake = Fake()
    fake.manoeuvres = manoeuvres
    _, paths = flown(traffic, fake)
    gap = np.abs(paths[0] - paths[1])
    ratio = np.maximum(np.hypot(gap[:, 0], gap[:, 1]) / (5 * NM), gap[:, 2] / (1000 * FT))
    return 1 - ratio.min()


def test_it_only_appears_when_nothing_is_safe():
    assert advise(crossing()).least_bad is None
    for seconds in (110.0, 70.0):  # there are plans for quick pilots; in the second one, with less buffer
        advice = advise(crossing(seconds))
        assert advice.least_bad is None and all(p.needs_quick_pilots for p in advice.plans)
        assert conflicts_along(*flown(crossing(seconds), advice.plans[0]), 1.0) == []


@pytest.mark.parametrize("seconds", [60.0, 50.0, 35.0])
def test_it_is_marked_as_not_safe_and_really_helps(seconds):
    traffic = crossing(seconds)
    advice = advise(traffic)
    assert advice.plans == [] and "NO SAFE" in advice.message
    plan = advice.least_bad
    assert plan.reason.startswith("NOT SAFE")
    assert worst_moment(traffic, {}) > 0.95
    assert worst_moment(traffic, plan.manoeuvres) < worst_moment(traffic, {}) - 0.15


def test_nothing_is_proposed_when_no_manoeuvre_changes_anything():
    # Together and at the same level, side by side: the worst moment is already now.
    traffic = Airspace([meeting("A", 0), meeting("B", 0, offset=500.0)])
    advice = advise(traffic)
    assert advice.plans == [] and advice.least_bad is None


@pytest.mark.parametrize("arrivals", [(60, 60, 60), (45, 60, 75), (40, 40, 70), (30, 55, 50)])
def test_it_is_the_best_of_all_the_combinations(arrivals):
    flights = [meeting(str(n), 120 * n, float(t)) for n, t in enumerate(arrivals)]
    options = {}
    for f in flights:
        nominal = _option(f, None, None, SMALL)
        options[f.id] = [nominal] + [_option(f, m, nominal, SMALL) for m in catalogue(f, SMALL)]
    plan = _least_bad(options, SMALL, [])

    def key(chosen):
        worst, seconds = 0.0, 0.0
        for a, b in combinations(chosen, 2):
            losses = [_shortfall(x, y, SMALL)[:2] for x in a.starts() for y in b.starts()]
            w, t = np.mean(losses, axis=0)
            worst, seconds = max(worst, math.ceil(w / 0.02) * 0.02), seconds + t
        return worst, seconds, sum(o.cost for o in chosen)

    best = min(key(c) for c in product(*options.values()))
    mine = [next(o for o in options[i] if o.manoeuvre == plan.manoeuvres.get(i)) for i in sorted(options)]
    assert key(mine) == pytest.approx(best)


def test_shortfall_takes_the_better_separation_at_each_moment():
    a, b = (_option(meeting(i, 0, offset=x), None, None, S) for i, x in (("A", 0.0), ("B", 2.5 * NM)))
    missing, seconds, distance, height = _shortfall(a, b, S)
    assert missing == pytest.approx(0.5, abs=0.01) and distance == pytest.approx(2.5 * NM, rel=0.01)
    assert seconds == pytest.approx(S.horizon) and height == 0
    above = replace(b, path=b.path + [0, 0, 1000 * FT], low=b.low + 1000 * FT, high=b.high + 1000 * FT)
    assert _shortfall(a, above, S)[:2] == (0.0, 0.0)


def test_the_controller_gives_it_as_an_order():
    controller = Controller()
    orders = controller.update(0.0, crossing(50.0).flights)
    assert orders and orders == controller.advice.least_bad.manoeuvres
    assert controller.advice.plans == []
