import math

import numpy as np
import pytest

from atc_advisor.prediction.windows import (
    EARTH,
    HORIZONS,
    N_PAST,
    STEP,
    constant_turn,
    constant_velocity,
    cut,
    split,
    tune_physics,
    tuned_physics,
)

torch = pytest.importorskip("torch")
from atc_advisor.prediction.model import Corrector, predict, train


def track(rate=0.0, speed=230.0, climb=0.0, rows=60, heading=0.7, lat=0.0):
    """A track with a constant turn, small enough around the equator to be almost flat."""
    t = STEP * np.arange(rows)
    angle = heading + rate * t
    if rate:
        east = speed / rate * (math.cos(heading) - np.cos(angle))
        north = speed / rate * (np.sin(angle) - math.sin(heading))
    else:
        east, north = speed * t * math.sin(heading), speed * t * math.cos(heading)
    ones = np.ones(rows)
    return np.column_stack([t, lat + north / EARTH, east / EARTH, 10000 + climb * t, speed * ones, angle, climb * ones])


def test_the_frame_points_forward_and_right():
    w = cut([track(rate=0.01)], ["A"])  # a right turn
    assert w.past.shape[1:] == (N_PAST, 6) and w.future.shape[1:] == (len(HORIZONS), 3)
    assert np.abs(w.past[:, -1, :3]).max() == 0  # the aircraft is the origin
    assert (w.past[:, 0, 0] < 0).all()  # the past is behind
    assert (w.future[:, 0, 1] > 0).all()  # and it goes to the right


def test_baselines_are_exact_for_their_own_motion():
    straight = cut([track(climb=5.0)], ["A"])
    assert constant_velocity(straight) == pytest.approx(straight.future, abs=15)
    assert constant_turn(straight) == pytest.approx(straight.future, abs=15)
    for rate in (0.01, -0.01):
        turn = cut([track(rate=rate)], ["A"])
        assert constant_turn(turn) == pytest.approx(turn.future, abs=15)
        assert np.abs(constant_velocity(turn) - turn.future).max() > 10000


def test_tuned_physics_joins_the_two_baselines():
    turn = cut([track(rate=0.01, climb=5.0)], ["A"])
    assert tuned_physics(turn, 1000, 1000) == pytest.approx(constant_turn(turn))
    assert tuned_physics(turn, 1e-6, 1000) == pytest.approx(constant_velocity(turn), abs=0.01)
    # 60 s turning and then straight: check the last horizon by hand.
    x, y, z = tuned_physics(turn, 60, 60)[0, -1]
    radius, rest = 230 / 0.01, 230 * 240
    assert x == pytest.approx(radius * math.sin(0.6) + rest * math.cos(0.6), rel=1e-3)
    assert y == pytest.approx(radius * (1 - math.cos(0.6)) + rest * math.sin(0.6), rel=1e-3)
    assert z == pytest.approx(300)
    assert tune_physics(turn) == (300, 300)


def test_no_aircraft_is_in_two_sets():
    names = [str(n % 20) for n in range(40)]  # each aircraft has two tracks
    parts = split(cut([track() for _ in names], names))
    groups = [set(p.group) for p in parts]
    assert groups[0] | groups[1] | groups[2] == set(names)
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_an_untrained_model_is_the_physics():
    w = cut([track(rate=0.005)], ["A"])
    assert predict(Corrector(), w) == pytest.approx(constant_velocity(w))


def test_left_and_right_are_mirror_images():
    torch.manual_seed(0)
    model = Corrector()
    torch.nn.init.normal_(model.net[-1].weight, std=0.1)
    w = cut([track(rate=0.005)], ["A"])
    mirrored = cut([track(rate=0.005)], ["A"])
    mirrored.past[:, :, [1, 4]] *= -1
    assert predict(model, mirrored) == pytest.approx(predict(model, w) * [1, -1, 1], rel=1e-4, abs=1e-2)


def test_training_learns_turns():
    rng = np.random.default_rng(0)
    tracks = [track(rate=r, speed=v) for r, v in zip(rng.uniform(-0.01, 0.01, 200), rng.uniform(200, 250, 200))]
    learn, check, test = split(cut(tracks, [str(n) for n in range(200)]))
    model, _ = train(learn, check, epochs=40)
    error = np.linalg.norm(predict(model, test) - test.future, axis=2).mean()
    physics = np.linalg.norm(constant_velocity(test) - test.future, axis=2).mean()
    assert error < 0.1 * physics
