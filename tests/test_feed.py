import numpy as np

from atc_advisor.prediction.feed import LATE, bad_feed, clock_error, more_margin
from atc_advisor.prediction.windows import cut
from test_routes import track


def traffic(late=0.0, share=1.0, count=60, seed=0):
    """`share` of the aircraft arrive with clocks that are wrong by about `late` seconds."""
    rng, tracks = np.random.default_rng(seed), []
    for n in range(count):
        t = track(0.0, rng.uniform(200, 260), side=rng.choice([1, -1]))
        if n < share * count:
            true = t[:, 0] + rng.normal(0, late, len(t))
            t[:, 1], t[:, 2] = np.interp(true, t[:, 0], t[:, 1]), np.interp(true, t[:, 0], t[:, 2])
        tracks.append(t)
    return cut(tracks, [str(n) for n in range(count)])


def test_good_clocks_change_nothing_even_in_a_turn():
    windows = traffic()
    assert clock_error(windows).max() < LATE and not bad_feed(windows).any() and (more_margin(windows) == 0).all()


def test_a_late_position_is_measured_in_seconds():
    windows = traffic(count=1)
    windows.past[:, 3, 0] += 2.0 * windows.past[:, 3, 3]
    before_the_turn = np.abs(windows.past[:, :, 4]).max(axis=1) == 0
    assert np.allclose(clock_error(windows)[before_the_turn], 2.0, atol=0.02)


def test_wrong_clocks_are_seen_and_everybody_gets_more_margin():
    windows = traffic(late=1.0)
    assert bad_feed(windows).all() and (more_margin(windows) > 200.0).all()


def test_a_few_bad_aircraft_are_not_a_bad_feed():
    assert not bad_feed(traffic(late=1.0, share=0.1)).any()


def test_too_few_aircraft_to_judge():
    assert not bad_feed(traffic(late=1.0, count=1).pick(np.arange(10))).any()


def test_only_the_bad_minutes_are_marked():
    good, bad = traffic(), traffic(late=1.0)
    bad.now[:, 0] += 3600.0
    both = good.pick(np.arange(len(good)))
    for k in ("past", "now"):
        setattr(both, k, np.concatenate([getattr(good, k), getattr(bad, k)]))
    marked = bad_feed(both)
    assert not marked[: len(good)].any() and marked[len(good) :].all()
