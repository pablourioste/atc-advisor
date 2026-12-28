import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from join_report import ROWS, really_flown  # noqa: E402

T = 10.0 * np.arange(ROWS)


def model(height, east=0.0):
    return np.column_stack([np.broadcast_to(east, ROWS), 230.0 * T, np.broadcast_to(height, ROWS)])


def real(height):
    return np.column_stack([0.7 + 230.0 * T / 6371000, np.zeros(ROWS), np.broadcast_to(height, ROWS)])


def test_an_aircraft_told_to_stop_stays_at_that_level_also_if_it_descends_faster_than_the_model():
    path, nominal = real(11000 - 12.0 * T), model(11000 - 8.0 * T)
    moved = model(np.maximum(11000 - 8.0 * T, 10000))
    flown = really_flown(path, nominal, moved, True, 15.0)
    assert np.allclose(flown[:2, 2], path[:2, 2])  # nothing before the pilot reacts
    assert np.allclose(flown[T >= 125, 2], 10000)
    assert np.abs(np.diff(flown[:, 2])).max() < 200  # no jumps


def test_a_heading_moves_it_to_the_side_and_leaves_its_real_climb():
    path = real(10000 + 5.0 * T)
    flown = really_flown(path, model(10000), model(10000, east=10.0 * T), False, 15.0)
    assert np.allclose(flown[:, 2], path[:, 2])
    assert (flown[-1, 1] * 6371000 * np.cos(path[-1, 0])) == pytest.approx(3000)
