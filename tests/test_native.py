"""The C++ flight must be the Python one. Skipped if it is not built (python cpp/build.py)."""

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("openap")
from atc_advisor import native
from atc_advisor.atmosphere import uniform_wind
from atc_advisor.optimization.resolver import Order, Settings, catalogue, fly
from atc_advisor.performance import aircraft_type
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FT
from test_predicted_flight import flight as predicted

pytestmark = pytest.mark.skipif(native._library() is None, reason="cpp/flight.cpp is not built")
S = Settings(look_ahead=480.0, horizon=600.0)


def same(monkeypatch, *question):
    """Fly it with both. They must give the same path, or refuse both."""
    answers = []
    for wanted in (True, False):
        with monkeypatch.context() as m:
            if not wanted:
                m.setattr(native, "fly", lambda *_: None)
            try:
                answers.append(fly(*question))
            except (ValueError, OverflowError):
                answers.append(None)
    fast, slow = answers
    assert (fast is None) == (slow is None), question[1]
    if fast is None:
        return 0
    assert np.abs(fast - slow).max() < 1e-4, question[1]  # a tenth of a millimetre
    return 1


def random_flight(rng):
    code = rng.choice(["A320", "B738", "A388", "E75L", "B77W", "A20N"])
    wind = uniform_wind(rng.uniform(0, math.tau), rng.uniform(0, 50))
    if rng.random() < 0.4:
        mass = aircraft_type(code).max_mass * rng.uniform(0.6, 0.8)
        f = PointMassFlight.cruising("A", 0.0, 0.0, rng.uniform(29000, 34000) * FT, 0.77, rng.uniform(0, math.tau), mass, code, wind)
        return replace(f, target=replace(f.target, altitude=f.target.altitude + rng.choice([0, 1000, -2000]) * FT))
    return predicted(code=code, speed=rng.uniform(200, 250), course=rng.uniform(0, math.tau), turn=rng.normal(0, 0.6), turn_at=int(rng.choice([60, 120, 180])),
                  climb=rng.choice([0.0, 0.0, 6.0, -8.0]), altitude=rng.uniform(29000, 38000) * FT, wind=wind(0, 0, 0))  # fmt: skip


@pytest.mark.parametrize("seed", range(12))
def test_random_flights_and_orders_are_the_same(monkeypatch, seed):
    rng, done = np.random.default_rng(seed), 0
    for _ in range(4):
        f = random_flight(rng)
        f = replace(f, max_step=rng.choice([0.5, 1.5]))
        done += same(monkeypatch, f, None, None, S.horizon, 3.0, 0.0)
        there = fly(f, None, None, S.horizon, 3.0, 0.0)[160]
        choices = catalogue(f, S)
        for n in rng.choice(len(choices), 4, replace=False):
            done += same(monkeypatch, f, choices[n], tuple(there), S.horizon, float(rng.choice([1.0, 3.0])), float(rng.choice([15.0, 60.0])))
        first = next(m for m in choices if m.kind == "heading")  # an order in progress and another one after it
        earlier = (Order(-20.0, first, tuple(there)),)
        done += same(monkeypatch, f, choices[int(rng.integers(len(choices)))], tuple(there), S.horizon, 3.0, 15.0, earlier)
    assert done >= 10


def test_a_wind_that_changes_is_left_to_python():
    f = PointMassFlight.cruising("A", 0.0, 0.0, 10000.0, 0.77, 0.0, 60000.0, "A320", lambda x, y, z: (z / 1000, 0.0))
    assert native.fly(f, (), 60.0, 3.0) is None
