"""The resolver with realistic aircraft. Slower, so it lives in its own file."""

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("openap")
from atc_advisor import scenarios
from atc_advisor.atmosphere import uniform_wind
from atc_advisor.optimization.resolver import Settings, advise, catalogue, fly
from atc_advisor.separation import conflicts_along

S = Settings()


def paths_with_mass(traffic, plan, factor):
    ids, paths = sorted(traffic.flights), []
    for i in ids:
        f = traffic.flights[i]
        f = replace(f, state=replace(f.state, mass=f.state.mass * factor))
        rejoin = fly(f, None, None, S.look_ahead, 1.0, S.reaction)[-1]
        paths.append(fly(f, plan.manoeuvres.get(i), rejoin, S.horizon, 1.0, S.reaction))
    return ids, np.array(paths)


@pytest.mark.parametrize("name", [n for n in scenarios.ALL if n != "no_conflict"])
def test_every_scenario_is_solved_for_weights_never_tried(name):
    traffic = scenarios.ALL[name]()
    advice = advise(traffic)
    assert advice.conflicts and advice.plans
    for plan in advice.plans:
        for factor in (0.93, 1.06):  # between the ones that the resolver used
            assert conflicts_along(*paths_with_mass(traffic, plan, factor), 1.0) == []


def test_the_legal_scenario_is_left_alone():
    assert advise(scenarios.no_conflict()).plans == []


def test_a_vector_returns_to_the_route_with_side_wind():
    wind = uniform_wind(math.radians(270), 40.0)
    f = scenarios._flight("A", 350, 0, wind=wind)
    nominal = fly(f, None, None, 900, 3, 15)
    order = next(m for m in catalogue(f, S) if m.kind == "heading" and m.hold == 180)
    path = fly(f, order, nominal[200], 900, 3, 15)
    # The route drifts with the wind. The distance to it is measured across its direction.
    along = (nominal[-1] - nominal[0])[:2] / np.linalg.norm((nominal[-1] - nominal[0])[:2])
    gap = (path - nominal)[:, :2]
    across = np.abs(gap[:, 0] * along[1] - gap[:, 1] * along[0])
    assert across.max() > 5000
    assert across[-60:].max() < 400


def test_the_last_turn_starts_early_enough():
    # The sharpest return of the catalogue must end within 300 m of the route.
    f = scenarios._flight("A", 350, 0)
    rejoin = fly(f, None, None, 600, 3, 15)[-1]
    order = next(m for m in catalogue(f, S) if m.hold == 240 and "right heading 030" in m.text)
    assert np.abs(fly(f, order, rejoin, 900, 3, 15)[-20:, 0]).max() < 300
