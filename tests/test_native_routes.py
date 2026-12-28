"""The C++ search of paths must be the Python one. Skipped if it is not built (python cpp/build.py)."""

import numpy as np
import pytest

from atc_advisor.prediction import native_routes
from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import EARTH, cut
from test_route_book import day

pytestmark = pytest.mark.skipif(native_routes._library() is None, reason="cpp/routes.cpp is not built")


def flights(seed, count=60, place=(0.7, -0.05)):
    """Flights that cross a small area in some directions, with turns. In the last case, over the 180 deg meridian."""
    rng = np.random.default_rng(seed)
    result = []
    for n in range(count):
        t = np.arange(0, 1500, 10.0) + 10 * rng.integers(0, 200)
        course = rng.integers(0, 6) * np.pi / 3 + rng.normal(0, 0.02) + np.where(np.arange(150) > rng.integers(40, 110), rng.normal(0, 0.4), 0)
        speed = rng.uniform(190, 260)
        north = np.cumsum(speed * 10 * np.cos(course)) + rng.normal(0, 3000)
        east = np.cumsum(speed * 10 * np.sin(course)) + rng.normal(0, 3000)
        lat = place[0] + (north - north[60]) / EARTH
        lon = (place[1] + (east - east[60]) / EARTH / np.cos(place[0]) + np.pi) % (2 * np.pi) - np.pi
        height = np.full(150, 9000 + 300.0 * rng.integers(0, 12))
        result.append(np.column_stack([t, lat, lon, height, np.full(150, speed), np.broadcast_to(course, 150) % (2 * np.pi), np.zeros(150)]))
    return result


@pytest.mark.parametrize("place", [(0.7, -0.05), (1.2, 3.1), (-0.5, np.pi - 0.005)])
def test_the_book_and_the_memory_find_the_same_paths(place):
    today, before = flights(1, place=place), flights(2, 150, place)
    windows = cut(today, [f"a{n}" for n in range(60)], every=9)
    book = RouteBook([day(*((f"F{n % 40}", f"b{n}", t) for n, t in enumerate(before)))])
    numbers = np.array([book.number_of.get(f"F{int(g[1:])}", -1) if int(g[1:]) % 3 else -1 for g in windows.group], np.int32)
    for fast, slow in zip(native_routes.book(book, windows, numbers, 16), book._ahead(windows, numbers)):
        assert (~np.isnan(slow)).sum() > 100
        assert np.allclose(fast, slow, atol=0.05, equal_nan=True)

    # The same name twice: after a gap in the data, an aircraft has two tracks, and none of them is another aircraft.
    memory = RouteMemory(today, [f"a{n % 50}" for n in range(60)])
    windows.group = np.array([f"a{int(g[1:]) % 50}" for g in windows.group])
    near = memory.tree.query_ball_point(np.column_stack([EARTH * f for f in _sphere(windows.now)]), memory.radius)
    fast, slow = native_routes.memory(memory, windows, near, 8), memory._ahead(windows, near)
    assert (~np.isnan(slow)).sum() > 100
    assert np.allclose(fast, slow, atol=1e-6, equal_nan=True)


def _sphere(now):
    lat, lon = now[:, 1], now[:, 2]
    return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)


def test_python_answers_when_the_library_is_not_there(monkeypatch):
    windows = cut(flights(3, 5), list("abcde"), every=30)
    monkeypatch.setattr(native_routes, "_library", lambda: None)
    assert RouteMemory(flights(4), [f"b{n}" for n in range(60)]).ahead(windows).shape == (len(windows), 8, 5, 2)
