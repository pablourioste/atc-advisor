"""Real aircraft in the resolver: they follow the predicted path until they get an order."""

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("openap")
from atc_advisor.engine import Airspace, Clearance
from atc_advisor.optimization.resolver import Settings, advise, catalogue, fly
from atc_advisor.predicted_flight import Route, from_prediction
from atc_advisor.separation import conflicts_along
from atc_advisor.units import FT, NM

TIMES = (0, 60, 120, 180, 240, 300)
S = Settings(look_ahead=480.0, horizon=600.0)
FL360 = 36000 * FT


def points(x=0.0, y=0.0, speed=230.0, course=0.0, turn=0.0, turn_at=120, climb=0.0, altitude=FL360):
    """One point a minute. After `turn_at` the course changes."""
    result = [(x, y, altitude)]
    for t in TIMES[1:]:
        c = course + (turn if t > turn_at else 0.0)
        x, y, altitude = x + 60 * speed * math.sin(c), y + 60 * speed * math.cos(c), altitude + 60 * climb
        result.append((x, y, altitude))
    return result


def flight(id="A", code="A320", goal=None, wind=None, **path):
    return from_prediction(id, code, TIMES, points(**path), goal, wind)[0]


def order(f, kind, text):
    return next(m for m in catalogue(f, S) if m.kind == kind and text in m.text)


def flown(f, manoeuvre=None):
    nominal = fly(f, None, None, S.horizon, 1.0, 0.0)
    return nominal, fly(f, manoeuvre, tuple(nominal[480]), S.horizon, 1.0, S.reaction) if manoeuvre else None


@pytest.mark.parametrize("wind", [None, (30.0, -20.0)])
def test_without_orders_it_flies_exactly_the_predicted_path(wind):
    path = points(turn=math.radians(40), climb=3.0)
    nominal, _ = flown(from_prediction("A", "B738", TIMES, path, None, wind)[0])
    assert np.allclose(nominal[list(TIMES)], path, atol=1e-6)
    assert np.allclose(nominal[150], (np.array(path[2]) + path[3]) / 2, atol=1e-6)
    assert np.ptp(nominal[301:, 2]) == 0  # level after the last one


@pytest.mark.parametrize("wind", [None, (30.0, -20.0)])
@pytest.mark.parametrize("turn", [0.0, math.radians(30), math.radians(-30)])
def test_a_vector_leaves_the_route_and_comes_back_later(turn, wind):
    f = flight(turn=turn, turn_at=180, wind=wind)
    nominal, moved = flown(f, order(f, "heading", "turn right heading 020" if wind is None else "turn right"))
    away = np.linalg.norm(moved[:, :2] - nominal[:, :2], axis=1)
    assert away[:15].max() < 1 and away.max() > 1500
    where = f.route.at(f.route.nearest(*moved[-1, :2], 300.0))[0]  # it can be ahead: the vector may cut the corner
    assert math.dist(where[:2], moved[-1, :2]) < 300 and np.allclose(moved[:, 2], nominal[:, 2], atol=1)


def test_a_new_level_changes_only_the_altitude():
    f = flight(turn=math.radians(30))
    nominal, moved = flown(f, order(f, "level", "FL350"))
    assert np.allclose(moved[:, :2], nominal[:, :2], atol=1e-6)
    assert moved[300, 2] == pytest.approx(35000 * FT, abs=1)


def test_a_new_speed_changes_only_the_moment():
    f = flight(turn=math.radians(30))
    nominal, moved = flown(f, order(f, "speed", "Mach 0.75"))
    behind = np.linalg.norm(moved[-1, :2] - nominal[-1, :2])
    assert 300 < behind < 6000
    assert min(np.linalg.norm(nominal[:, :2] - moved[-1, :2], axis=1)) < 130  # on the route, between two seconds


def test_the_measured_wind_gives_the_airspeed():
    f = flight(speed=250.0, wind=(0.0, 20.0))
    assert f.state.speed == pytest.approx(230.0) and f.velocity()[1] == pytest.approx(250.0)


def test_a_turn_that_only_the_network_sees_is_a_conflict_and_is_solved():
    """Parallel aircraft 12 NM apart: only the predicted turn of one of them puts it in front of the other."""
    a = flight("A", turn=math.radians(35), turn_at=60)
    b = flight("B", "B738", x=12 * NM, y=-4 * NM)
    ids, paths = ["A", "B"], np.array([flown(a)[0], flown(b)[0]])
    assert conflicts_along(ids, paths, 1.0)
    straight = np.array([flown(flight("A"))[0], paths[1]])
    assert not conflicts_along(ids, straight, 1.0)
    advice = advise(Airspace([a, b]), S)
    assert advice.plans
    plan = advice.plans[0]
    after = np.array([flown(f, plan.manoeuvres[f.id])[1] if f.id in plan.manoeuvres else flown(f)[0] for f in (a, b)])
    assert not conflicts_along(ids, after, 1.0)


def test_only_the_movers_get_orders_and_other_problems_are_ignored():
    pair = [flight("A", turn=math.radians(35), turn_at=60), flight("B", x=12 * NM, y=-4 * NM)]
    others = [flight("C", x=100 * NM), flight("D", x=102 * NM)]  # already lost, far away
    advice = advise(Airspace(pair + others), S, movers=frozenset("A"))
    assert {(c.a, c.b) for c in advice.conflicts} == {("A", "B")}
    assert advice.plans and all(set(p.manoeuvres) == {"A"} for p in advice.plans)


def test_an_unknown_type_or_an_impossible_speed_is_said():
    assert from_prediction("A", "ZZZZ", TIMES, points())[1] is False
    slow, known = from_prediction("A", "A320", TIMES, points(speed=20.0), None, (0.0, 0.0))
    assert known and slow.able  # an absurd wind is replaced by the usual one
    high = flight(altitude=60000 * FT)
    assert not high.able
    with pytest.raises(ValueError):
        high.clear(Clearance(heading=1.0))


def test_a_climb_that_the_model_cannot_do_does_not_break_it():
    """Found on 27 December 2026: a slow aircraft of unknown type climbs to FL430, too high for the standard one."""
    f = flight(speed=187.0, climb=7.0, altitude=33000 * FT, goal=43000 * FT, wind=(0.0, 0.0))
    heavy = replace(f, state=replace(f.state, mass=f.type.max_mass))
    for m in catalogue(heavy, S):
        try:
            assert np.isfinite(flown(heavy, m)[1]).all()
        except ValueError as refusal:
            assert "unable" in str(refusal)


def test_the_nearest_point_of_a_route():
    route = Route(TIMES, points(turn=math.radians(90)))
    assert route.nearest(500.0, 230.0 * 60, 0.0) == pytest.approx(60.0)
    assert route.nearest(0.0, 0.0, 30.0) == 30.0
