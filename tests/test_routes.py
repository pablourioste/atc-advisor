"""Earlier aircraft on the same route, with tracks made by hand: 25 deg turn at a waypoint."""

import math

import numpy as np
import pytest

from atc_advisor.prediction.routes import Blend, RouteMemory, fit_blend, follow_routes
from atc_advisor.prediction.windows import EARTH, HORIZONS, STEP, constant_velocity, cut

TURN = math.radians(25)


def track(start, speed=230.0, side=1, reverse=False, rows=90, altitude=10000.0, turn_at=80000.0):
    """Fly north along the Greenwich meridian near the equator, then turn at a waypoint."""
    t = start + STEP * np.arange(rows)
    d = speed * (t - start)
    after = np.maximum(d - turn_at, 0)
    x, y = side * after * math.sin(TURN), np.minimum(d, turn_at) + after * math.cos(TURN)
    course = np.where(d > turn_at, side * TURN, 0.0)
    if reverse:
        x, y, course = x[::-1], y[::-1], course[::-1] + math.pi
    still = np.zeros(rows)
    return np.column_stack([t, y / EARTH, x / EARTH, still + altitude, still + speed, course, still])


def before_the_turn(tracks, names, who):
    """The example of `who` 40 s before the turn: nothing in its past shows it."""
    windows = cut(tracks, names, every=1)
    mine = windows.group == who
    d = windows.now[:, 1] * EARTH
    pick = np.flatnonzero(mine & (d < 80000 - 40 * windows.past[:, -1, 3]))[-1]
    return windows.pick(np.arange(len(windows)) == pick)


@pytest.mark.parametrize("speed, mine", [(200.0, 230.0), (230.0, 230.0), (250.0, 230.0), (230.0, 210.0)])
@pytest.mark.parametrize("side", [1, -1])
def test_the_turn_is_seen_in_an_earlier_aircraft_even_if_it_flew_faster_or_slower(speed, mine, side):
    tracks, names = [track(0, speed, side), track(700, mine, side)], ["old", "me"]
    me = before_the_turn(tracks, names, "me")
    paths = RouteMemory(tracks, names).ahead(me)
    assert np.isnan(paths[0, 1:]).all()
    error = np.linalg.norm(paths[0, 0] - me.future[0, :, :2], axis=1)
    assert error.max() < 600
    straight = np.linalg.norm((constant_velocity(me) - me.future)[0, :, :2], axis=1)
    assert straight[-1] > 20000


@pytest.mark.parametrize(
    "other",
    [
        track(701),  # behind: what it does is still the future
        track(0, reverse=True),
        track(0, altitude=6000.0),
    ],
)
def test_aircraft_that_say_nothing_are_ignored(other):
    tracks, names = [other, track(700)], ["other", "me"]
    assert np.isnan(RouteMemory(tracks, names).ahead(before_the_turn(tracks, names, "me"))).all()


def test_an_aircraft_never_learns_from_itself():
    tracks, names = [track(0), track(2000)], ["me", "me"]
    me = before_the_turn(tracks, names, "me")
    late = me.pick(np.array([True]))
    late.now[0, 0] += 5000  # even when its whole flight is in the past
    assert np.isnan(RouteMemory(tracks, names).ahead(late)).all()


def test_only_what_was_known_at_that_moment_is_used():
    # The aircraft before is 150 s ahead: only its first 150 s of path are known.
    tracks, names = [track(550), track(700)], ["old", "me"]
    paths = RouteMemory(tracks, names).ahead(before_the_turn(tracks, names, "me"))
    known = ~np.isnan(paths[0, 0, :, 0])
    assert known.tolist() == [h <= 150 for h in HORIZONS]


def test_the_blend_changes_nothing_without_earlier_aircraft_and_learns_to_trust_them():
    tracks = [track(700.0 * n, 220.0 + 5 * n) for n in range(5)]
    names = [str(n) for n in range(5)]
    windows = cut(tracks, names)
    paths, guess = RouteMemory(tracks, names).ahead(windows), constant_velocity(windows)
    blend = fit_blend(guess, windows, paths)
    better = follow_routes(blend, guess, windows, paths)
    known = ~np.isnan(paths[:, 0, :, 0])
    assert known.any() and not known.all()
    assert np.array_equal(better[~known], guess[~known])
    assert np.array_equal(better[..., 2], guess[..., 2])

    def error(p):
        return np.linalg.norm((p - windows.future)[..., :2], axis=-1)[known].mean()

    assert error(better) < 0.2 * error(guess)
    assert isinstance(blend, Blend)
