import math

import numpy as np
import pytest

pytest.importorskip("openap")
from atc_advisor.alerts import RED, find_alerts
from atc_advisor.joined import MINIMA, SETTINGS, problem_of, propose
from atc_advisor.optimization.resolver import fly
from atc_advisor.prediction.windows import EARTH, HORIZONS, Windows
from atc_advisor.separation import conflicts_along
from atc_advisor.units import FT, NM


def traffic(*aircraft, altitude=36000 * FT, lat0=0.8):
    """Each aircraft is (id, east, north, course, change of course after a minute). Return windows and prediction."""
    n = len(aircraft)
    past, now, prediction = np.zeros((n, 7, 6)), np.zeros((n, 4)), np.zeros((n, len(HORIZONS), 3))
    for k, (_, east, north, course, turn) in enumerate(aircraft):
        past[k, :, 0], past[k, :, 3] = 230.0 * np.arange(-60, 1, 10), 230.0
        now[k] = 0.0, lat0 + north / EARTH, 0.1 + east / EARTH / math.cos(lat0), course
        after = np.array(HORIZONS) - 60.0
        prediction[k, :, 0] = 230.0 * (60 + after * math.cos(turn))
        prediction[k, :, 1] = 230.0 * after * math.sin(turn)
    names = np.array([a[0] for a in aircraft])
    return Windows(past, np.full(n, altitude), prediction.copy(), names, now, np.zeros(n)), prediction


CROSSING = (("A", 0, 0, 0.0, math.radians(35)), ("B", 12 * NM, -4 * NM, 0.0, 0.0))
FAR = (("C", 200 * NM, 0, 0.0, 0.0), ("D", 230 * NM, 0, 0.0, 0.0))


def alerts_of(windows, prediction):
    return find_alerts(windows, prediction, np.zeros((len(windows), len(HORIZONS), 2)), MINIMA)


def test_from_the_alert_to_a_safe_plan():
    windows, prediction = traffic(*CROSSING, *FAR)
    alerts = alerts_of(windows, prediction)
    assert [(a.a, a.b, a.level) for a in alerts] == [("A", "B", RED)]
    problem = problem_of(alerts[0], alerts, windows, prediction, {"A": "A320", "B": "B738"})
    assert set(problem.airspace.flights) == {"A", "B"} == problem.movers and problem.guessed == ()
    advice = propose(problem)
    assert advice.plans and advice.conflicts[0].start == pytest.approx(alerts[0].start, abs=3)
    paths, s = [], SETTINGS
    for i, f in sorted(problem.airspace.flights.items()):
        nominal = fly(f, None, None, s.horizon, 1.0, 0.0)
        paths.append(fly(f, advice.plans[0].manoeuvres.get(i), nominal[480], s.horizon, 1.0, s.reaction))
    assert not conflicts_along(["A", "B"], np.array(paths), 1.0, MINIMA)


def test_the_neighbours_are_there_but_get_no_orders():
    near = ("N", 30 * NM, 0, 0.0, 0.0)
    windows, prediction = traffic(*CROSSING, near)
    alerts = alerts_of(windows, prediction)
    problem = problem_of(alerts[0], alerts, windows, prediction)
    assert "N" in problem.airspace.flights and "N" not in problem.movers
    assert set(problem.guessed) == {"A", "B", "N"}  # without the types it says that it guesses
    assert all("N" not in plan.manoeuvres for plan in propose(problem).plans)


def test_alerts_with_an_aircraft_in_common_are_one_problem():
    windows, prediction = traffic(CROSSING[0], ("B", 12 * NM, -2 * NM, 0.0, 0.0), ("E", 12 * NM, -7.2 * NM, 0.0, 0.0))
    alerts = alerts_of(windows, prediction)
    assert len(alerts) >= 2
    assert problem_of(alerts[0], alerts, windows, prediction).movers == {"A", "B", "E"}


def with_margins(windows, prediction, sideways, up=0.0):
    """The margins grow with the horizon, up to these values at 5 minutes."""
    margins = np.zeros((len(windows), len(HORIZONS), 2))
    margins[:] = (np.array(HORIZONS) / HORIZONS[-1])[None, :, None] * [sideways, up]
    alerts = alerts_of(windows, prediction)
    return propose(problem_of(alerts[0], alerts, windows, prediction, {"A": "A320", "B": "A320"}, margins=margins))


def test_a_plan_leaves_room_for_the_errors_of_the_network():
    windows, prediction = traffic(*CROSSING)
    sure, unsure = (with_margins(windows, prediction, m).plans[0] for m in (0.0, 1.5 * NM))
    assert sure.holds == unsure.holds == 1.0
    # Both errors together at 5 minutes: 1.5 NM x sqrt(2). The nearest moment can be earlier, with a smaller margin.
    assert unsure.closest > sure.closest or unsure.closest == math.inf
    assert unsure.closest >= MINIMA.horizontal + SETTINGS.buffer


def test_with_margins_too_large_it_says_which_part_of_them_the_plan_can_take():
    windows, prediction = traffic(*CROSSING)
    windows.altitude[:] = 36000 * FT
    parts = [with_margins(windows, prediction, m, up=5000 * FT).plans[0].holds for m in (1 * NM, 60 * NM)]
    assert parts[0] == 1.0 and (parts[1] is None or parts[1] < 1.0)
