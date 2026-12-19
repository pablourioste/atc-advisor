import pytest

from atc_advisor.conflict import closest_approach, time_to_conflict
from atc_advisor.units import FT, NM

LEVEL = 35000 * FT


def test_head_on_conflict_time():
    # 100 NM apart, closing at 500 m/s: lost when 95 NM have been closed.
    t = time_to_conflict([0, 0, LEVEL], [250, 0, 0], [100 * NM, 0, LEVEL], [-250, 0, 0])
    assert t == pytest.approx(95 * NM / 500)


def test_vertical_separation_avoids_conflict():
    above = LEVEL + 1000 * FT
    assert time_to_conflict([0, 0, LEVEL], [250, 0, 0], [100 * NM, 0, above], [-250, 0, 0]) is None


def test_diverging_aircraft():
    assert time_to_conflict([0, 0, LEVEL], [-250, 0, 0], [10 * NM, 0, LEVEL], [250, 0, 0]) is None


def test_climb_through_occupied_level():
    # Same track and speed, 2000 ft below, climbing at 10 m/s.
    t = time_to_conflict([0, 0, LEVEL - 2000 * FT], [250, 0, 10], [0, 0, LEVEL], [250, 0, 0])
    assert t == pytest.approx(1000 * FT / 10)


def test_conflict_beyond_look_ahead_is_ignored():
    args = ([0, 0, LEVEL], [250, 0, 0], [100 * NM, 0, LEVEL], [-250, 0, 0])
    assert time_to_conflict(*args, look_ahead=60) is None


def test_closest_approach_of_crossing_tracks():
    t, d = closest_approach([0, 0, 0], [200, 0, 0], [20000, -20000, 0], [0, 200, 0])
    assert t == pytest.approx(100)
    assert d == pytest.approx(0, abs=1e-6)
