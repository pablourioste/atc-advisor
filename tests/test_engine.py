import math

import numpy as np
import pytest

from atc_advisor.conflict import HORIZONTAL_MIN, time_to_conflict
from atc_advisor.data.simulator import Aircraft, simulate_track, simulate_traffic
from atc_advisor.engine import GENERIC_JET, Airspace, Clearance, Flight, State, heading_change
from atc_advisor.units import FPM, FT, KT, NM

LEVEL = 35000 * FT
V = 230.0
RIGHT_90 = Clearance(heading=math.pi / 2)


def flight(speed=V, heading=0.0, x=0.0, y=0.0, altitude=LEVEL, id="A"):
    return Flight.cruising(id, State(x, y, altitude, speed, heading))


def as_array(f):
    s = f.state
    return np.array([s.x, s.y, s.altitude, s.speed, s.heading])


# --- Physics, against numbers and code that do not come from the engine ---


def test_turn_radius_and_time_by_hand():
    # R = V^2 / (g tan 25) = 230^2 / 4.57292 = 11568 m. A 90 degree turn takes (pi/2) R / V = 79.0 s.
    f = flight().clear(RIGHT_90)
    assert f.advance(78.9).state.heading < math.pi / 2
    done = f.advance(79.1)
    assert done.state.heading == math.pi / 2
    assert done.state.y == pytest.approx(11568, abs=1)  # one radius north of the start


@pytest.mark.parametrize("side", [1, -1])
def test_steady_turn_and_climb_match_the_open_loop_simulator(side):
    order = Clearance(heading=0.4 + side * 3.0, altitude=LEVEL + 1000)
    f = flight(heading=0.4).clear(order)
    rate = side * 9.80665 * math.tan(math.radians(25)) / V
    reference = Aircraft("A", np.array([0, 0, LEVEL]), V, 0.4, vertical_rate=1000 * FPM, turn_rate=rate)
    times = [0, 10, 60, 140]  # before any capture
    ours = [as_array(f.advance(t))[:3] for t in times]
    assert np.array(ours) == pytest.approx(simulate_track(reference, times), abs=1e-6)


@pytest.mark.parametrize("speed, order, a", [(200, 235, 0.2), (240, 200, -0.3)])
def test_turn_with_speed_change_matches_runge_kutta(speed, order, a):
    # No textbook formula here, so integrate the equations of motion numerically.
    k = 9.80665 * math.tan(math.radians(25))

    def derivative(s):
        return np.array([s[3] * math.sin(s[4]), s[3] * math.cos(s[4]), 0, a, k / s[3]])

    f = flight(speed).clear(Clearance(heading=3.0, speed=order))
    s, dt = as_array(f), 0.1
    for _ in range(1000):
        k1 = derivative(s)
        k2 = derivative(s + dt / 2 * k1)
        k3 = derivative(s + dt / 2 * k2)
        k4 = derivative(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert as_array(f.advance(100)) == pytest.approx(s, abs=1e-6)


@pytest.mark.parametrize("dt", [0.1, 0.7, 5.0, 60.0])
def test_result_does_not_depend_on_the_step(dt):
    # 420 s contain the three captures, which never fall on the steps.
    f = flight(200).clear(Clearance(heading=2.5, speed=235, altitude=LEVEL + 700))
    stepped = f
    for _ in range(round(420 / dt)):
        stepped = stepped.advance(dt)
    assert as_array(stepped) == pytest.approx(as_array(f.advance(420)), abs=1e-6)


# --- Behaviour of clearances ---


def test_targets_are_reached_exactly_and_then_held():
    f = flight(200).clear(Clearance(heading=5.0, speed=235, altitude=LEVEL - 2000 * FT)).advance(1000)
    assert (f.state.heading, f.state.speed, f.state.altitude) == (5.0, 235, LEVEL - 2000 * FT)
    assert f.rates() == (0, 0, 0)


def test_many_different_targets_leave_no_residue():
    # Rounding depends on the numbers, so one example is not enough.
    rng = np.random.default_rng(0)
    for _ in range(300):
        order = Clearance(rng.uniform(0, 2 * math.pi), rng.uniform(200, 240), rng.uniform(9000, 11000))
        f = flight(rng.uniform(200, 240)).clear(order).advance(2000)
        assert (f.state.heading, f.state.speed, f.state.altitude) == (order.heading, order.speed, order.altitude)


def test_descent_uses_its_own_rate():
    f = flight().clear(Clearance(altitude=LEVEL - 2000 * FT)).advance(60)  # 1500 ft/min for one minute
    assert f.state.altitude == pytest.approx(LEVEL - 1500 * FT)


def test_limits_hold_and_nothing_overshoots():
    p = GENERIC_JET
    f = flight(200).clear(Clearance(heading=2.0, speed=240, altitude=LEVEL + 300))
    track = np.array([as_array(f.advance(t)) for t in np.arange(0, 400, 0.5)])
    rates = np.diff(track, axis=0) / 0.5
    assert track[:, 2].max() <= LEVEL + 300
    assert track[:, 3].max() <= 240
    assert track[:, 4].max() <= 2.0
    assert rates[:, 2].max() == pytest.approx(p.climb_rate)
    assert rates[:, 3].max() == pytest.approx(p.acceleration)
    lateral = rates[:, 4] * (track[1:, 3] + track[:-1, 3]) / 2  # h' V
    assert lateral.max() == pytest.approx(9.80665 * math.tan(p.bank), rel=1e-4)


def test_turns_take_the_shortest_side():
    deg = math.radians
    assert heading_change(deg(350), deg(10)) == pytest.approx(deg(20))
    assert heading_change(deg(10), deg(350)) == pytest.approx(deg(-20))
    for start in range(0, 360, 7):  # a 180 degree tie always goes right
        assert heading_change(deg(start), deg(start + 180)) == pytest.approx(math.pi)
        assert heading_change(deg(start), deg(start - 180)) == pytest.approx(math.pi)


def test_a_partial_clearance_keeps_the_other_targets():
    f = flight().clear(RIGHT_90).advance(10).clear(Clearance(altitude=LEVEL + 600))
    assert f.target == Clearance(math.pi / 2, V, LEVEL + 600)


def test_a_new_clearance_replaces_a_turn_in_progress():
    f = flight().clear(RIGHT_90).advance(20)
    back = f.clear(Clearance(heading=0.0)).advance(20)
    assert heading_change(back.state.heading, 0.0) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize(
    "order",
    [
        Clearance(speed=100),
        Clearance(speed=400),
        Clearance(altitude=45000 * FT),
        Clearance(altitude=-1),
        Clearance(heading=math.nan),
        Clearance(speed=math.nan),
    ],
)
def test_impossible_clearances_are_refused(order):
    with pytest.raises(ValueError, match="unable"):
        flight().clear(order)


def test_limits_themselves_are_accepted():
    flight().clear(Clearance(speed=470 * KT, altitude=390 * 100 * FT))


@pytest.mark.parametrize("dt", [-1, math.nan, math.inf])
def test_impossible_time_steps_are_refused(dt):
    with pytest.raises(ValueError):
        flight().advance(dt)


# --- The closed loop ---


def crossing():
    """Two flights that would meet at the origin after 400 s, at the same level."""
    return Airspace([flight(heading=math.pi / 2, x=-400 * V, id="E"), flight(y=-400 * V, id="N")])


def smallest_distance(table):
    a, b = (table.loc[table["id"] == name, ["x", "y"]].to_numpy() for name in ("E", "N"))
    return np.linalg.norm(a - b, axis=1).min()


def test_states_have_the_same_layout_as_the_open_loop_simulator():
    fleet = [
        Aircraft("N", np.array([0, -400 * V, LEVEL]), V, 0.0),
        Aircraft("E", np.array([-400 * V, 0, LEVEL]), V, math.pi / 2),
    ]
    ours, reference = crossing().run(3, 10.0), simulate_traffic(fleet, [0, 10, 20, 30])
    assert list(ours.columns) == list(reference.columns)
    assert list(ours["id"]) == list(reference["id"])
    numbers = list(ours.columns[1:])
    assert ours[numbers].to_numpy() == pytest.approx(reference[numbers].to_numpy(), abs=1e-6)


def test_a_clearance_solves_a_conflict_that_the_detector_predicts():
    traffic = crossing()
    a, b = (row[1:].to_numpy(float) for _, row in traffic.states().drop(columns="time").iterrows())
    assert time_to_conflict(a[:3], a[3:], b[:3], b[3:]) == pytest.approx(
        400 - 5 * NM / (V * math.sqrt(2))
    )

    what_if = traffic.copy()
    what_if.clear("N", Clearance(heading=math.radians(30)))  # pass behind E
    assert smallest_distance(what_if.run(800, 1.0)) > HORIZONTAL_MIN

    assert traffic.time == 0  # the copy did not touch the original
    assert smallest_distance(traffic.run(800, 1.0)) == pytest.approx(0, abs=1e-6)


def test_vertical_rate_in_the_table_goes_back_to_zero():
    traffic = Airspace([flight()])
    traffic.clear("A", Clearance(altitude=LEVEL + 100 * FT))  # 6 s at 1000 ft/min
    assert list(traffic.run(4, 2.0)["vz"]) == pytest.approx([1000 * FPM] * 3 + [0, 0])


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="same id"):
        Airspace([flight(), flight()])
