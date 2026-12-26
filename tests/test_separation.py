import math
from itertools import combinations

import numpy as np
import pytest

from atc_advisor.conflict import HORIZONTAL_MIN, VERTICAL_MIN, time_to_conflict
from atc_advisor.engine import Airspace, Clearance, Flight, State
from atc_advisor.separation import VERTICAL_TOLERANCE, _pair_conflicts, find_conflicts, predict
from atc_advisor.units import FT, NM

LEVEL = 35000 * FT


def simple(id, x, y, speed, heading, altitude=LEVEL):
    return Flight.cruising(id, State(x, y, altitude, speed, heading))


def brute_force(airspace, look_ahead, dt=0.05):
    """An independent answer: only compare distances at very close instants."""
    ids, path = predict(airspace, look_ahead, dt)
    found = {}
    for i, j in combinations(range(len(ids)), 2):
        gap = path[j] - path[i]
        horizontal = np.hypot(gap[:, 0], gap[:, 1])
        lost = (horizontal < HORIZONTAL_MIN) & (np.abs(gap[:, 2]) < VERTICAL_MIN - VERTICAL_TOLERANCE)
        if lost.any():
            when = np.flatnonzero(lost) * dt
            found[ids[i], ids[j]] = when[0], when[-1], horizontal[lost].min()
    return found


def assert_same(airspace, look_ahead=600.0):
    ours = {(c.a, c.b): (c.start, c.end, c.distance) for c in find_conflicts(airspace, look_ahead)}
    expected = brute_force(airspace, look_ahead)
    assert ours.keys() == expected.keys()
    for pair, values in expected.items():
        assert ours[pair][:2] == pytest.approx(values[:2], abs=0.2)  # s
        assert ours[pair][2] == pytest.approx(values[2], abs=12)  # m
    return ours


def test_straight_flight_agrees_with_the_exact_detector():
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 60000, 60000, 220, -math.pi / 2)])
    a, b = (f.state for f in traffic.flights.values())
    exact = time_to_conflict([a.x, a.y, LEVEL], [0, 230, 0], [b.x, b.y, LEVEL], [-220, 0, 0])
    (conflict,) = find_conflicts(traffic)
    assert conflict.start == pytest.approx(exact, abs=0.05)


def test_a_loss_much_shorter_than_the_step_is_found():
    # Head on, 4.9999 NM to the side: lost for about 0.5 s only, between samples 20 s apart.
    offset = 4.99999 * NM
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", offset, 230 * 2 * 110, 230, math.pi)])
    assert len(find_conflicts(traffic, look_ahead=600, dt=20.0)) == 1


def test_a_turn_can_remove_or_create_a_conflict():
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 0, 100000, 230, math.pi)])
    assert find_conflicts(traffic)
    traffic.clear("A", Clearance(heading=math.pi / 2))
    assert not find_conflicts(traffic)

    parallel = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 12 * NM, 0, 230, 0.0)])
    assert not find_conflicts(parallel)
    parallel.clear("A", Clearance(heading=math.radians(40)))
    assert len(find_conflicts(parallel)) == 1


def test_two_separate_losses_of_the_same_pair():
    # Relative position that goes away and comes back: 0, 20 km and 0 again, at 200 m/s.
    x = np.concatenate([np.arange(0, 20000, 200.0), np.arange(20000, -1, -200.0)])
    gap = np.column_stack([x, 0 * x, 0 * x])
    first, second = _pair_conflicts("A", "B", gap, 1.0)
    assert (first.start, first.end) == pytest.approx((0, 9260 / 200), abs=0.01)
    assert (second.start, second.end) == pytest.approx((200 - 9260 / 200, 200), abs=0.01)


def test_level_change_into_an_occupied_level():
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 0, 0, 230, 0.0, LEVEL + 2000 * FT)])
    traffic.clear("B", Clearance(altitude=LEVEL + 1500 * FT))
    assert find_conflicts(traffic) == []
    traffic.clear("B", Clearance(altitude=LEVEL + 500 * FT))
    (conflict,) = find_conflicts(traffic)
    assert conflict.end == 600  # still going on at the end of the look-ahead
    # 1000 ft (plus the 1 m of tolerance) at 1500 ft/min
    assert conflict.start == pytest.approx(40, abs=0.2)


def test_random_traffic_matches_brute_force():
    rng = np.random.default_rng(1)
    total = 0
    for _ in range(24):
        flights = []
        for i in range(6):
            x, y = rng.uniform(-60000, 60000, 2)
            f = simple(str(i), x, y, rng.uniform(200, 240), rng.uniform(0, 6.28), LEVEL + 1000 * FT * rng.integers(0, 3))
            order = Clearance(rng.uniform(0, 6.28), rng.uniform(200, 240), LEVEL + 1000 * FT * rng.integers(0, 3))
            flights.append(f.clear(order))
        traffic = Airspace(flights)
        ids = {(c.a, c.b) for c in find_conflicts(traffic, 200)}
        expected = brute_force(traffic, 200, dt=0.1)
        assert set(expected) <= ids  # nothing is missed
        for a, b in ids - set(expected):  # an extra one can only be a graze inside the margin
            i, j = int(a), int(b)
            _, path = predict(traffic, 200, 0.1)
            gap = path[j] - path[i]
            low = np.abs(gap[:, 2]) < VERTICAL_MIN - VERTICAL_TOLERANCE
            assert np.hypot(gap[low, 0], gap[low, 1]).min() < HORIZONTAL_MIN + 2
        total += len(expected)
    assert total > 10  # the test really contains conflicts


def test_prediction_does_not_move_the_real_traffic():
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 9000, 0, 230, 0.0)])
    before = dict(traffic.flights)
    find_conflicts(traffic)
    assert (traffic.time, traffic.flights) == (0, before)


def test_the_look_ahead_must_fit_the_step():
    with pytest.raises(ValueError):
        find_conflicts(Airspace([]), look_ahead=10, dt=3)


# --- The six scenarios, with realistic aircraft ---

EXPECTED = {
    "head_on": {("A", "B")},
    "crossing": {("A", "B")},
    "overtaking": {("FAST", "SLOW")},
    "climb_through": {("A", "B")},
    "three_way": {("A", "B"), ("A", "C"), ("B", "C")},
    "no_conflict": set(),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_scenario(name):
    pytest.importorskip("openap")
    from atc_advisor import scenarios

    assert set(assert_same(scenarios.ALL[name]())) == EXPECTED[name]


def test_the_straight_line_detector_is_wrong_when_an_aircraft_will_level_off():
    pytest.importorskip("openap")
    from atc_advisor import scenarios

    traffic = scenarios.no_conflict()
    traffic.advance(20)  # C is now climbing
    rows = {r["id"]: r for r in traffic.states().to_dict("records")}
    a, c = ([[rows[i][n] for n in names] for names in (("x", "y", "alt"), ("vx", "vy", "vz"))] for i in "AC")
    assert time_to_conflict(*a, *c) is not None  # false alarm: it thinks the climb never stops
    assert find_conflicts(traffic) == []


def test_the_most_urgent_conflict_comes_first():
    traffic = Airspace(
        [simple("A", 0, 0, 230, 0.0), simple("B", 0, 150000, 230, math.pi), simple("C", 0, 60000, 230, math.pi)]
    )
    conflicts = find_conflicts(traffic, 400)
    assert len(conflicts) == 2
    assert (conflicts[0].a, conflicts[0].b) == ("A", "C")
    assert [c.start for c in conflicts] == sorted(c.start for c in conflicts)


@pytest.mark.parametrize("error, expected", [(0.5, 0), (2.0, 1)])
def test_a_tiny_error_in_a_captured_level_is_not_a_conflict(error, expected):
    traffic = Airspace([simple("A", 0, 0, 230, 0.0), simple("B", 0, 0, 230, 0.0, LEVEL + 1000 * FT - error)])
    assert len(find_conflicts(traffic, 60)) == expected
