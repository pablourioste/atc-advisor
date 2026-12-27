"""The exam with shifted traffic: does it count what it says?"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from shifted_traffic import one_shifted, shifted_tasks

from atc_advisor.prediction.windows import EARTH, HORIZONS, constant_velocity, cut


def straight(north, east, speed_east, rows=60, altitude=10000.0):
    t = 10.0 * np.arange(rows)
    ones = np.ones(rows)
    track = np.pi / 2 if speed_east > 0 else -np.pi / 2
    return np.column_stack([t, north / EARTH * ones, (east + speed_east * t) / EARTH, altitude * ones, abs(speed_east) * ones, track * ones, 0 * ones])


def count(tracks, moves):
    names = [f"A{i}" for i in range(len(tracks))]
    w = cut(tracks, names, every=1)
    w = w.pick(w.now[:, 0] == w.now[0, 0])
    i = int(w.now[0, 0] / 10)
    paths = np.array([k[i : i + 31, 1:4] for k in tracks])
    guess = constant_velocity(w), np.zeros((len(w), len(HORIZONS), 2))
    return one_shifted((w, {"physics": guess}, paths, names, moves))


def test_a_head_on_conflict_is_real_and_the_red_alert_is_right():
    total = count([straight(0, 0, 230), straight(0, 100_000, -230)], [0, 1])
    assert sum(n for k, n in total.items() if k[2] == "real") == 1
    assert sum(n for k, n in total.items() if k[2] == "red") == 1
    assert sum(n for k, n in total.items() if k[2] == "right") == 1
    assert not any(k[2] == "wrong" for k in total)


def test_an_alert_is_wrong_if_the_real_path_goes_away():
    away = straight(0, 100_000, -230)
    away[12:, 3] += 1000.0  # it climbs out of the way after the prediction
    total = count([straight(0, 0, 230), away], [0, 1])
    assert [k[2] for k in total] == ["wrong"]


def test_pairs_that_really_met_are_left_out():
    assert count([straight(0, 0, 230), straight(0, 100_000, -230)], [1, 1]) == {}


def test_every_aircraft_keeps_its_own_path_and_prediction():
    tracks, names = [straight(i * 50_000.0, 0, 200 + i, rows=120) for i in range(6)], list("ABCDEF")
    w = cut(tracks, names, every=1)
    times = np.unique(w.now[:, 0])[::30]
    w = w.pick(np.isin(w.now[:, 0], times))
    guess = constant_velocity(w)
    for now, some, paths, ids, _ in shifted_tasks(w, {"p": (guess, np.zeros((len(w), len(HORIZONS), 2)))}, tracks, names, times):
        assert list(now.group) == ids and len(set(ids)) == len(ids)
        assert np.allclose(paths[:, 0, 0], now.now[:, 1]) and np.allclose(paths[:, 0, 1], now.now[:, 2])
        assert np.allclose(some["p"][0], constant_velocity(now))
