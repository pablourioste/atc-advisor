import numpy as np
import pytest

from atc_advisor.data.simulator import Aircraft, simulate_track, simulate_traffic

LEVEL = 10000.0  # metres


def test_flying_north_does_not_change_x():
    # Worked example. Pattern: build the input, call the function, assert the result.
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=0.0)
    track = simulate_track(aircraft, [0, 10, 20])

    assert track.shape == (3, 3)
    # Floats: never use ==. approx() allows tiny rounding errors.
    # When the expected value is 0, give an absolute tolerance with abs=.
    assert track[:, 0] == pytest.approx(0, abs=1e-6)  # x (east) stays 0
    assert track[:, 1] == pytest.approx([0, 2500, 5000])  # y (north) = speed * t


def test_flying_east():
    # Assert x after 10 s is 2500 m, y is about 0 (use abs=), altitude is unchanged.
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=np.pi / 2)
    track = simulate_track(aircraft, [0, 10])

    assert track[:, 0] == pytest.approx([0, 2500], abs=1e-6)  # x (east) = speed * t
    assert track[:, 1] == pytest.approx([0, 0], abs=1e-6)  # y (north) stays 0
    assert track[:, 2] == pytest.approx([LEVEL, LEVEL], abs=1e-6)  # altitude is unchanged


def test_climb():
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=0.0, vertical_rate=10.0)
    track = simulate_track(aircraft, [0, 10])

    assert track[:,0] == pytest.approx([0, 0], abs=1e-6)  # x (east) stays 0
    assert track[:,1] == pytest.approx([0, 2500], abs=1e-6)  # y (north) = speed * t
    assert track[:,2] == pytest.approx([LEVEL, LEVEL + 100], abs=1e-6)  # altitude grows 10 m/s * 10 s = 100 m

def test_descend():
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=0.0, vertical_rate=-10.0)
    track = simulate_track(aircraft, [0, 10])

    assert track[:,0] == pytest.approx([0, 0], abs=1e-6)  # x (east) stays 0
    assert track[:,1] == pytest.approx([0, 2500], abs=1e-6)  # y (north) = speed * t
    assert track[:,2] == pytest.approx([LEVEL, LEVEL - 100], abs=1e-6)  # altitude decreases 10 m/s * 10 s = -100 m

def test_full_circle_returns_to_start():
    # One full turn in 60 s: w = 2 pi / 60.
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=0.3, turn_rate=2 * np.pi / 60)
    track = simulate_track(aircraft, [0, 60])

    assert track[-1] == pytest.approx(track[0], abs=1e-6)  # back at the start


def test_turn_keeps_constant_speed():
    aircraft = Aircraft("N", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=np.pi / 4, turn_rate=0.05)
    track = simulate_track(aircraft, np.arange(0, 61, 1.0))

    step = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1)  # distance between points
    assert step == pytest.approx(step[0])  # all equal: a turn changes direction, not speed
    assert step[0] < 250.0  # a chord is shorter than the arc, so the speed is V only in the limit


def test_turn_radius_is_speed_over_rate():
    # The circle centre is at distance R = V / w, to the right of the heading.
    aircraft = Aircraft("N", np.zeros(3), speed=250.0, heading=0.0, turn_rate=0.05)
    track = simulate_track(aircraft, np.arange(0, 126.0, 5.0))

    radius = 250.0 / 0.05
    centre = np.array([radius, 0.0])  # heading north, turning right: centre is east
    assert np.linalg.norm(track[:, :2] - centre, axis=1) == pytest.approx(radius)


def test_traffic_table_layout():
    fleet = [
        Aircraft("B", np.array([0.0, 0.0, LEVEL]), speed=250.0, heading=0.0),
        Aircraft("A", np.array([1000.0, 0.0, LEVEL]), speed=200.0, heading=np.pi / 2, turn_rate=0.03),
    ]
    table = simulate_traffic(fleet, [0, 10, 20])  # a list of ints must work

    assert list(table.columns) == ["id", "time", "x", "y", "alt", "vx", "vy", "vz"]
    assert len(table) == 6
    assert list(table["id"]) == ["A", "A", "A", "B", "B", "B"]  # sorted by id, then time
    assert list(table.index) == [0, 1, 2, 3, 4, 5]


def test_traffic_table_matches_track_and_velocity():
    turning = Aircraft(
        "T", np.array([0.0, 0.0, LEVEL]), speed=220.0, heading=0.5, vertical_rate=5.0, turn_rate=0.04
    )
    times = np.arange(0, 100, 10)
    table = simulate_traffic([turning], times)

    assert table[["x", "y", "alt"]].to_numpy() == pytest.approx(simulate_track(turning, times))
    # The speed stays constant in a turn, but the direction (vx, vy) changes.
    vx, vy, vz = (table[c].to_numpy() for c in ("vx", "vy", "vz"))  # approx wants arrays, not Series
    assert np.hypot(vx, vy) == pytest.approx(220.0)
    assert vx[0] == pytest.approx(220.0 * np.sin(0.5))
    assert vx[-1] != pytest.approx(vx[0])
    assert vz == pytest.approx(5.0)


def test_velocity_columns_are_the_derivative_of_position():
    # A check that does not repeat the formulas: finite differences of x, y must match vx, vy.
    turning = Aircraft("T", np.zeros(3), speed=220.0, heading=0.5, turn_rate=0.04)
    dt = 0.01
    table = simulate_traffic([turning], np.arange(0, 50, dt))
    dx = np.gradient(table["x"].to_numpy(), dt)
    dy = np.gradient(table["y"].to_numpy(), dt)
    assert dx == pytest.approx(table["vx"].to_numpy(), abs=0.05)
    assert dy == pytest.approx(table["vy"].to_numpy(), abs=0.05)