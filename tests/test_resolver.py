import math
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest

from atc_advisor.conflict import HORIZONTAL_MIN
from atc_advisor.engine import Airspace, Clearance, Flight, State
from atc_advisor.optimization.resolver import (
    Manoeuvre,
    Settings,
    _always_compatible,
    _compatible,
    _direct_to,
    _is_wrong_level,
    _Option,
    _option,
    advise,
    catalogue,
    fly,
)
from atc_advisor.separation import conflicts_along
from atc_advisor.units import FT, NM

V = 230.0
S = Settings()
SMALL = replace(S, turns_deg=(20,), holds=(180.0,), levels_ft=(1000,), speeds_kt=(20,))


def meeting(id, heading_deg, seconds=300.0, level=350, offset=0.0):
    """A simple flight that passes the origin after some seconds."""
    h = math.radians(heading_deg)
    x = -V * seconds * math.sin(h) + offset * math.cos(h)
    y = -V * seconds * math.cos(h) - offset * math.sin(h)
    return Flight.cruising(id, State(x, y, level * 100 * FT, V, h))


def flown(traffic, plan, s=S, dt=1.0):
    ids = sorted(traffic.flights)
    paths = []
    for i in ids:
        f = traffic.flights[i]
        rejoin = fly(f, None, None, s.look_ahead, dt, s.reaction)[-1]
        paths.append(fly(f, plan.manoeuvres.get(i), rejoin, s.horizon, dt, s.reaction))
    return ids, np.array(paths)


def test_no_conflict_gives_no_advice():
    advice = advise(Airspace([meeting("A", 90), meeting("B", 0, level=360)]))
    assert (advice.conflicts, advice.plans) == ([], [])
    assert "No conflict" in advice.message


def test_plans_are_safe_different_and_sorted():
    traffic = Airspace([meeting("A", 90), meeting("B", 0), meeting("FAR", 0, offset=90 * NM)])
    advice = advise(traffic)
    assert len(advice.plans) == 3
    assert [p.cost for p in advice.plans] == sorted(p.cost for p in advice.plans)
    ideas = [{(i, m.kind) for i, m in p.manoeuvres.items()} for p in advice.plans]
    for old, new in combinations(ideas, 2):
        assert not old <= new
    for plan in advice.plans:
        assert conflicts_along(*flown(traffic, plan), 1.0) == []
        assert plan.closest >= HORIZONTAL_MIN + S.buffer
        assert "FAR" not in plan.manoeuvres


@pytest.mark.parametrize("headings", [(90, 0), (0, 120, 240)])
def test_the_first_plan_is_the_optimum_of_the_catalogue(headings):
    # Compare with trying every combination, one by one.
    flights = [meeting(str(n), h) for n, h in enumerate(headings)]
    options = []
    for f in flights:
        nominal = _option(f, None, None, SMALL)
        options.append([nominal] + [o for m in catalogue(f, SMALL) if (o := _option(f, m, nominal, SMALL))])
    safe = {
        (i, a, j, b)
        for i, j in combinations(range(len(flights)), 2)
        for a, b in product(range(len(options[i])), range(len(options[j])))
        if _always_compatible(options[i][a], options[j][b], SMALL)
    }
    costs = [
        sum(options[i][c].cost for i, c in enumerate(chosen))
        for chosen in product(*(range(len(o)) for o in options))
        if all((i, chosen[i], j, chosen[j]) in safe for i, j in combinations(range(len(chosen)), 2))
    ]
    assert advise(Airspace(flights), SMALL).plans[0].cost == pytest.approx(min(costs))


def test_a_plan_never_moves_the_problem_to_a_third_aircraft():
    # Neighbours above and below, so changing level is not possible.
    near = [meeting("UP", 90, level=360), meeting("DOWN", 90, level=340)]
    traffic = Airspace([meeting("A", 90), meeting("B", 270), *near])
    advice = advise(traffic)
    assert advice.plans
    for plan in advice.plans:
        assert conflicts_along(*flown(traffic, plan), 1.0) == []
        assert plan.closest >= HORIZONTAL_MIN + S.buffer
        assert not ("A" in plan.manoeuvres and plan.manoeuvres["A"].kind == "level" and len(plan.manoeuvres) == 1)


def test_too_late_says_so_clearly():
    advice = advise(Airspace([meeting("A", 90, 25), meeting("B", 270, 25)]))
    assert advice.conflicts and advice.plans == []
    assert "NO SAFE MANOEUVRE" in advice.message


def test_the_search_limit_is_reported():
    advice = advise(Airspace([meeting("A", 90), meeting("B", 0)]), replace(SMALL, max_plans=1))
    assert advice.plans == [] and "LIMIT" in advice.message


def test_a_vector_returns_to_the_route():
    f = meeting("A", 0)
    rejoin = fly(f, None, None, 600, 3, 15)[-1]
    order = next(m for m in catalogue(f, S) if m.kind == "heading" and m.hold == 240)
    path = fly(f, order, rejoin, 900, 3, 15)
    assert np.abs(path[:, 0]).max() > 4 * NM  # it really left the route...
    assert np.abs(path[-60:, 0]).max() < 300  # ...and came back to it
    assert path[:6, 0] == pytest.approx(0, abs=1e-6)  # nothing moves before the reaction time


def test_the_reason_answers_the_questions():
    plan = advise(Airspace([meeting("A", 90), meeting("B", 0)]), SMALL).plans[0]
    for text in ("A and B will be", "separation lost in", "Result: at least", "no new conflicts", "Cost:"):
        assert text in plan.reason


def test_levels_for_each_direction():
    assert not _is_wrong_level(35000 * FT, math.radians(90))
    assert _is_wrong_level(36000 * FT, math.radians(90))
    assert not _is_wrong_level(36000 * FT, math.radians(270))
    assert _is_wrong_level(35000 * FT, math.radians(180))


# --- Each piece alone. The final check would hide a mistake in them. ---


def still(x, low, high, radius=0.0):
    """An aircraft that does not move, with a band of possible altitudes."""
    low, high = np.broadcast_to(low, 3).astype(float), np.broadcast_to(high, 3).astype(float)
    path = np.column_stack([np.full(3, float(x)), np.zeros(3), (low + high) / 2])
    return _Option(None, path, np.full(3, float(radius)), low, high)


def test_compatibility_uses_the_whole_band_of_altitudes():
    a = still(0, 10000, 10000)
    assert _compatible(a, still(5000, 10400, 10500), 0, S)
    assert not _compatible(a, still(5000, 10200, 11000), 0, S)  # the middle is 600 m away
    assert not _compatible(still(5000, 10200, 11000), a, 0, S)


def test_compatibility_uses_the_worst_altitude_of_each_step():
    # Too close vertically only at the second sample.
    dip = still(5000, [10400, 10100, 10400], [10400, 10100, 10400])
    far = still(5000, 10400, 10400)
    assert _compatible(still(0, 10000, 10000), far, 0, S)
    assert not _compatible(still(0, 10000, 10000), dip, 0, S)


def test_compatibility_includes_the_horizontal_uncertainty():
    a, x = still(0, 10000, 10000), HORIZONTAL_MIN + 500
    assert _compatible(a, still(x, 10000, 10000), 0, S)
    assert not _compatible(a, still(x, 10000, 10000, radius=600), 0, S)


def test_an_opposite_direction_level_costs_more():
    f = meeting("A", 90)
    nominal = _option(f, None, None, S)

    def cost(feet):
        o = _option(f, Manoeuvre("level", "", Clearance(altitude=feet * FT)), nominal, S)
        return o.cost - o.delay

    assert cost(36000) == pytest.approx(60 + 30 + 30)  # one aircraft, 1000 ft, wrong level
    assert cost(37000) == pytest.approx(60 + 60)


def test_flying_direct_in_wind_keeps_the_ground_track():
    class Windy:
        state = State(0, 0, 10000, 230.0, 0.0)

        def wind(self, x, y, altitude):
            return 30.0, -20.0

    heading, distance = _direct_to(Windy(), (30000, 40000))
    vx, vy = 230 * math.sin(heading) + 30, 230 * math.cos(heading) - 20
    assert distance == pytest.approx(50000)
    assert math.atan2(vx, vy) == pytest.approx(math.atan2(30000, 40000))


@pytest.mark.parametrize("miles", [-14, -13.5, -13, 13, 13.5, 14])
def test_the_buffer_also_protects_aircraft_that_are_not_moved(miles):
    # A neighbour flies parallel to A, about as far as a vector plus the 5 NM.
    traffic = Airspace([meeting("A", 90), meeting("B", 0), meeting("SIDE", 90, offset=miles * NM)])
    for plan in advise(traffic, SMALL).plans:
        assert "SIDE" not in plan.manoeuvres
        assert plan.closest >= HORIZONTAL_MIN + SMALL.buffer


def side_by_side(miles, converging_deg):
    """Same level, one to the north of the other, and it slowly comes nearer."""
    a = Flight.cruising("A", State(0, 0, 35000 * FT, V, math.radians(90)))
    b = Flight.cruising("B", State(0, miles * NM, 35000 * FT, V, math.radians(90 + converging_deg)))
    return Airspace([a, b])


def test_aircraft_already_inside_the_buffer_get_a_safe_plan_and_it_says_so():
    traffic = side_by_side(5.6, 0.5)
    advice = advise(traffic, SMALL)
    assert advice.plans and not advice.plans[0].needs_quick_pilots
    for plan in advice.plans:
        assert "less than the usual buffer" in plan.reason
        assert plan.closest >= HORIZONTAL_MIN
        for delay in (SMALL.reaction, SMALL.late_reaction):
            assert conflicts_along(*flown(traffic, plan, replace(SMALL, reaction=delay)), 1.0) == []


def test_the_whole_buffer_is_kept_when_there_is_time_for_it():
    plans = advise(side_by_side(8.0, 3.0), SMALL).plans
    assert plans and all(p.closest >= HORIZONTAL_MIN + SMALL.buffer - 1 for p in plans)
    assert not any("less than" in p.reason for p in plans)
