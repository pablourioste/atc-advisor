import numpy as np
import pytest

from atc_advisor.prediction.wind_push import MOST, WindPush, fit_push, pushes
from atc_advisor.prediction.windows import HORIZONS, Windows

T = np.array(HORIZONS, float)


class Wind:
    """The wind of a function of (time, lat, lon, altitude)."""

    def __init__(self, rule):
        self.rule = rule

    def at(self, time, lat, lon, altitude, known=None):
        return np.stack(np.broadcast_arrays(*self.rule(time, lat, lon, altitude), np.zeros(len(lat)))[:2], axis=-1).astype(float)


def cruise(n=1, speed=230.0, track=0.0):
    """Aircraft at 45 N, straight and level."""
    past = np.zeros((n, 7, 6))
    past[:, :, 0], past[:, :, 3] = speed * np.arange(-60, 1, 10), speed
    now = np.column_stack([np.zeros(n), np.full(n, np.radians(45)), np.zeros(n), np.broadcast_to(track, n)])
    future = np.zeros((n, 5, 3))
    future[..., 0] = speed * T
    return Windows(past, np.full(n, 11000.0), future, np.arange(n).astype(str), now)


def test_the_same_wind_everywhere_does_not_push_a_straight_flight():
    w = cruise(track=1.0)
    push, _ = pushes(w, w.future, Wind(lambda t, lat, lon, z: (30.0, -20.0)))
    assert np.allclose(push, 0)


def test_a_tail_wind_that_grows_with_time_gains_its_integral():
    w = cruise(track=np.pi / 2)  # to the east
    push, _ = pushes(w, w.future, Wind(lambda t, lat, lon, z: (0.1 * t, 0.0)))
    assert np.allclose(push[0, :, 0], 0.1 * T**2 / 2)
    assert np.allclose(push[0, :, 1], 0)


def test_a_wind_from_the_side_does_not_push():
    w = cruise(track=0.0)  # to the north
    push, _ = pushes(w, w.future, Wind(lambda t, lat, lon, z: (0.1 * t, 0.0)))
    assert np.allclose(push, 0, atol=1e-6)


def test_turning_against_the_wind_loses_ground():
    w = cruise(track=0.0)
    path = np.zeros((1, 5, 3))
    path[..., 1] = 230.0 * T  # at once to the right: to the east
    push, direction = pushes(w, path, Wind(lambda t, lat, lon, z: (-20.0, 0.0)))
    assert np.allclose(direction, [0, 1])
    assert push[0, -1, 1] == pytest.approx(-20 * 300 + 20 * 30)  # the first minute turns little by little
    assert np.allclose(push[..., 0], 0, atol=1e-6)


def test_nothing_changes_where_the_wind_is_not_known_or_before_training():
    w = cruise(3)
    nobody = Wind(lambda t, lat, lon, z: (np.nan, np.nan))
    assert np.array_equal(pushes(w, w.future, nobody)[0], np.zeros((3, 5, 2)))
    assert np.array_equal(WindPush().correct(w, w.future, Wind(lambda t, lat, lon, z: (0.1 * t, 0.0))), w.future)


def test_it_learns_how_much_of_the_push_is_missing():
    rng = np.random.default_rng(0)
    slope = rng.uniform(-0.1, 0.1, 2000)
    w = cruise(2000, track=np.pi / 2)
    w.now[:, 2] = slope  # the longitude carries the slope of the wind of each one
    predicted = w.future.copy()
    w.future[..., 0] += 0.7 * slope[:, None] * T**2 / 2

    wind = Wind(lambda t, lat, lon, z: (lon * t, 0.0))
    net = fit_push(w, predicted, wind, w, predicted, epochs=15)
    before, after = (np.abs(p - w.future)[..., 0].mean() for p in (predicted, net.correct(w, predicted, wind)))
    assert after < 0.35 * before


def test_a_wrong_wind_cannot_move_an_aircraft_far():
    w = cruise(2, track=np.pi / 2)
    net = WindPush()
    net.net[-1].bias.data[:] = 5.0  # a network that makes the push much larger
    moved = net.correct(w, w.future, Wind(lambda t, lat, lon, z: (2.0 * t, 0.0))) - w.future
    assert np.allclose(moved[..., 0], MOST * T)
