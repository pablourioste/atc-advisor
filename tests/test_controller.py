"""Slow pilots and the closed loop, with simple flights."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from test_resolver import S, meeting

from atc_advisor.controller import Controller
from atc_advisor.engine import Airspace, Clearance
from atc_advisor.optimization.resolver import (
    Follower,
    Manoeuvre,
    Order,
    _always_compatible,
    _option,
    _search,
    _verified,
    advise,
    catalogue,
    fly,
)
from atc_advisor.separation import conflicts_along


def crossing(seconds=300.0):
    return Airspace([meeting("A", 90, seconds), meeting("B", 0, seconds)])


def test_plans_are_safe_with_any_mix_of_quick_and_slow_pilots():
    traffic = crossing()
    advice = advise(traffic)
    assert advice.plans and not any(p.needs_quick_pilots for p in advice.plans)
    for plan in advice.plans:
        for reactions in product((15.0, 40.0, 60.0), repeat=2):
            paths = []
            for (i, f), reaction in zip(sorted(traffic.flights.items()), reactions):
                rejoin = fly(f, None, None, S.look_ahead, 1.0, 0.0)[-1]
                paths.append(fly(f, plan.manoeuvres.get(i), rejoin, S.horizon, 1.0, reaction))
            assert conflicts_along(["A", "B"], np.array(paths), 1.0) == []


def test_a_conflict_too_close_for_slow_pilots_carries_a_warning():
    advice = advise(crossing(110.0))
    assert advice.plans and all(p.needs_quick_pilots for p in advice.plans)
    assert all("WARNING" in p.reason for p in advice.plans) and "quickly" in advice.message


@pytest.mark.parametrize("wait", [9.0, 60.0, 201.0, 300.0])
def test_a_flight_seen_in_the_middle_of_a_vector_continues_the_same_path(wait):
    f = meeting("A", 90)
    order = next(m for m in catalogue(f, S) if m.kind == "heading" and m.hold == 180)
    rejoin = tuple(fly(f, None, None, 600.0, 1.0, 0.0)[-1])
    whole = fly(f, order, rejoin, 900.0, 1.0, 15.0)
    pilot = Follower(f, [Order(15.0, order, rejoin)])
    for _ in range(int(wait)):
        pilot.obey(1.0)
        pilot.advance(1.0)
    seen = replace(pilot.flight, target=replace(pilot.flight.target, heading=pilot.route))
    rest = fly(seen, None, None, 900.0 - wait, 1.0, 0.0, [Order(15.0 - wait, order, rejoin)])
    assert np.abs(rest - whole[int(wait):]).max() < 1.0


def run(ignore_until=0.0, seconds=700):
    """Fly a crossing under a controller. Orders given before `ignore_until` are never obeyed."""
    controller, given = Controller(), []
    pilots = {i: Follower(f) for i, f in crossing(400.0).flights.items()}
    closest = math.inf
    for time in range(seconds):
        if time % 30 == 0:
            seen = {i: replace(p.flight, target=replace(p.flight.target, heading=p.route)) for i, p in pilots.items()}
            for i, manoeuvre in controller.update(time, seen).items():
                given.append(time)
                order = controller.orders[i][-1][1]
                if time >= ignore_until:
                    pilots[i].waiting.append(replace(order, start=time + order.start))
                else:
                    controller.finished(i, manoeuvre)  # the radar shows that nothing changed
        for p in pilots.values():
            p.obey(1.0)
        a, b = (p.flight.state for p in pilots.values())
        if abs(a.altitude - b.altitude) < 300:
            closest = min(closest, math.hypot(a.x - b.x, a.y - b.y))
        for p in pilots.values():
            p.advance(1.0)
    return given, closest


def test_the_controller_speaks_once_if_the_pilots_obey():
    given, closest = run()
    assert len(given) == 1
    assert closest > S.minima.horizontal


def test_the_controller_insists_if_the_order_was_ignored():
    given, closest = run(ignore_until=60.0)
    assert given[:3] == [0, 30, 60]
    assert closest > S.minima.horizontal


def test_a_refused_clearance_is_not_proposed_again():
    traffic = crossing()
    first = advise(traffic).plans[0]
    (i, manoeuvre), *_ = first.manoeuvres.items()
    controller = Controller()
    controller.update(0, traffic.flights)
    controller.unable(i, manoeuvre)
    assert controller.orders[i] == []
    controller.update(0, traffic.flights)
    assert controller.advice.plans
    for plan in controller.advice.plans:
        assert i not in plan.manoeuvres or plan.manoeuvres[i].clearance != manoeuvre.clearance


# The search and the final check protect each other, so each one is also tested alone.


def test_the_search_rejects_a_pair_that_fails_only_if_one_is_late():
    good, far = (_option(meeting(i, 0, offset=x), None, None, S) for i, x in (("A", 0.0), ("B", 20000.0)))
    near = _option(meeting("B", 0, offset=5000.0), None, None, S)
    assert _always_compatible(good, far, S)
    late = replace(far, late=near)
    assert not _always_compatible(good, late, S)
    assert not _always_compatible(late, good, S)


def test_the_final_check_flies_slow_pilots_too():
    traffic = crossing(110.0)
    quick = advise(traffic).plans[0].manoeuvres
    assert _verified(traffic, quick, replace(S, late_reaction=S.reaction), {}, {}) is not None
    assert _verified(traffic, quick, S, {}, {}) is None


def test_a_late_start_is_the_same_path_further_along():
    f = meeting("A", 90)
    nominal = _option(f, None, None, S)
    for order in (m for m in catalogue(f, S) if m.kind != "heading"):
        option = _option(f, order, nominal, S)
        late = option.starts()[1]
        exact = fly(f, order, None, S.horizon, S.dt, S.late_reaction)
        assert np.abs(late.path - exact).max() < 1.0


def test_the_controller_remembers_when_each_order_was_given():
    controller = Controller()
    (i, _), *_ = controller.update(100.0, crossing().flights).items()
    assert controller.pending(100.0, i)[0].start == S.reaction
    assert controller.pending(160.0, i)[0].start == S.reaction - 60.0


@pytest.mark.parametrize("b_can_move", [True, False])
def test_the_search_skips_the_cheap_plan_that_fails_if_the_pilot_is_late(b_can_move):
    near, far = (_option(meeting("A", 0, offset=x), None, None, S) for x in (5000.0, 20000.0))
    other = _option(meeting("B", 0), None, None, S)
    cheap = replace(far, manoeuvre=Manoeuvre("speed", "cheap", Clearance(speed=1.0)), cost=1.0, late=near)
    good = replace(far, manoeuvre=Manoeuvre("level", "good", Clearance(altitude=1.0)), cost=2.0)
    options = {"A": [near, cheap, good], "B": [other]}
    ids, others = (["A", "B"], {}) if b_can_move else (["A"], {"B": other})
    plans, complete = _search(ids, options, others, S, lambda manoeuvres: 1e6, lambda *pair: ())
    assert complete and [p.manoeuvres["A"].text for p in plans] == ["good"]
