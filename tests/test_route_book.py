"""Routes of other days, with flights made by hand: 25 deg turn at a waypoint."""

import math

import numpy as np
import pytest

from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.windows import EARTH, HORIZONS, constant_velocity
from test_routes import before_the_turn, track


YESTERDAY = -86400.0


def day(*flights):
    """Each flight is (number, aircraft, track). In degrees, as in the files, and one day before."""
    columns = {c: [] for c in ("flight", "id", "time", "lat", "lon", "alt")}
    for number, who, t in flights:
        t = t[::3]  # one position every 30 s
        for name, values in zip(columns, ([number] * len(t), [who] * len(t), t[:, 0] + YESTERDAY, *np.degrees(t[:, 1:3]).T, t[:, 3])):
            columns[name].extend(values)
    return {k: np.array(v) for k, v in columns.items()}


ME = before_the_turn([track(0)], ["me"], "me")


def error(path):
    return np.linalg.norm(path - ME.future[0, :, :2], axis=1).max()


@pytest.mark.parametrize("speed", [200.0, 230.0, 255.0])
@pytest.mark.parametrize("shift", [0.0, 7.0, 21.0])
def test_the_same_flight_of_another_day_shows_the_turn(speed, shift):
    own, others = RouteBook([day(("IBE123", "x", track(shift, speed)))]).ahead(ME, ["IBE123"])
    assert np.isnan(others).all() and np.isnan(own[0, 1:]).all()
    # One position a minute cuts the corner of the turn: up to 1.4 km here.
    assert error(own[0, 0]) < 2000
    assert np.linalg.norm((constant_velocity(ME) - ME.future)[0, -1, :2]) > 20000


def test_other_numbers_go_to_the_other_list():
    book = RouteBook([day(("VLG1", "x", track(0))), day(("VLG1", "x", track(0)), ("RYR2", "y", track(50)))])
    own, others = book.ahead(ME, ["IBE123"])
    assert np.isnan(own).all()
    assert (~np.isnan(others[0, :, 0, 0])).sum() == 3  # the same flight on two days counts twice
    own, others = book.ahead(ME, ["VLG1"])
    assert [(~np.isnan(v[0, :, 0, 0])).sum() for v in (own, others)] == [2, 1]
    assert np.isnan(book.ahead(ME)[0]).all()  # without a number


@pytest.mark.parametrize("other", [track(0, reverse=True), track(0, altitude=6000.0)])
def test_flights_that_say_nothing_are_ignored(other):
    own, others = RouteBook([day(("VLG1", "x", other))]).ahead(ME, ["IBE123"])
    assert np.isnan(own).all() and np.isnan(others).all()


def test_the_same_number_counts_at_another_altitude_and_some_miles_beside():
    beside = track(0, altitude=7600.0)
    beside[:, 2] += 6000 / EARTH
    own, others = RouteBook([day(("IBE123", "x", beside))]).ahead(ME, ["IBE123"])
    assert error(own[0, 0]) < 2000
    assert np.isnan(RouteBook([day(("VLG1", "x", beside))]).ahead(ME, ["IBE123"])[1]).all()


def test_the_same_day_is_never_used():
    today = day(("IBE123", "x", track(0)), ("VLG1", "y", track(0)))
    today["time"] = today["time"] - YESTERDAY
    own, others = RouteBook([today]).ahead(ME, ["IBE123"])
    assert np.isnan(own).all() and np.isnan(others).all()


def test_a_path_ends_where_its_data_end():
    d = ME.now[0, 1] * EARTH
    short = track(0)
    short = short[short[:, 1] * EARTH < d + 230 * 130]
    own, _ = RouteBook([day(("IBE123", "x", short))]).ahead(ME, ["IBE123"])
    known = ~np.isnan(own[0, 0, :, 0])
    assert known[0] and not known[2:].any() and len(known) == len(HORIZONS)


def test_two_flights_of_one_number_are_never_joined():
    """The same number twice in a day: there is a gap, and the path must not jump over it."""
    first, second = track(0, rows=33), track(20000)
    own, _ = RouteBook([day(("IBE123", "x", np.vstack([first, second])))]).ahead(ME, ["IBE123"])
    good = own[0][~np.isnan(own[0, :, 0, 0])]
    assert all(np.nanmax(np.linalg.norm(p - ME.future[0, :, :2], axis=1)) < 2000 for p in good)


@pytest.mark.parametrize("lat, lon", [(60, 179.99), (60, -179.95), (-45, 0.0), (42, 2.0), (68, 20.0)])
@pytest.mark.parametrize("late", [600, 615, 655])
def test_it_works_everywhere_on_the_globe(lat, lon, late):
    """Straight to the east across the 180 meridian: the path ahead is straight too."""
    lat, lon = math.radians(lat), math.radians(lon)
    t = 60.0 * np.arange(40)
    where = lon + (230 * t - 230 * late) / EARTH / math.cos(lat)
    columns = {"flight": ["A1"] * 40, "id": ["x"] * 40, "time": t + YESTERDAY, "lat": np.full(40, math.degrees(lat)),
               "lon": (np.degrees(where) + 180) % 360 - 180, "alt": np.full(40, 10000.0)}  # fmt: skip
    me = ME.pick(np.array([True]))
    me.now = np.array([[0.0, lat, lon, math.pi / 2]])
    _, others = RouteBook([columns]).ahead(me)
    assert others[0, 0, 0] == pytest.approx([13800, 0], abs=250)
