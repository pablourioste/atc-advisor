"""Wake turbulence against published numbers and cases with a known answer."""

import math

import numpy as np
import pytest

from atc_advisor.atmosphere import density, uniform_wind
from atc_advisor.performance import aircraft_type
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FT, KT, NM
from atc_advisor.wake import Wake, find_encounter, wake_of

DT = 3.0


def cruise(code, level=350, x=0.0, y=0.0, heading=90, mach=None, share=0.8, wind=None):
    kind = aircraft_type(code)
    options = {"wind": wind} if wind else {}
    mach = mach or (0.84 if kind.span > 50 else 0.78)
    return PointMassFlight.cruising(code, x, y, level * 100 * FT, mach, math.radians(heading), share * kind.max_mass, code, **options)


def path(flight, seconds=600):
    """Straight and level."""
    t = np.arange(0, seconds + 1, DT)[:, None]
    return np.array([flight.state.x, flight.state.y, flight.state.altitude]) + t * np.array(flight.velocity())


def meet(generator, follower, seconds=600):
    return find_encounter(generator, follower, path(generator, seconds), path(follower, seconds), DT)


def test_the_published_a380():
    """Aerospace 2021, 8(7), 194: 864 m2/s at 3 NM; 1000 ft and 74 % after 2.6 min; 2000 ft and 49 % after 6.2."""
    speed, altitude, span = 250.0, 39500 * FT, aircraft_type("A388").span
    mass = 890 * density(altitude) * speed * math.pi / 4 * span / 9.80665
    wake = Wake(mass, speed, altitude, span)
    assert wake.circulation(3 * NM / speed) == pytest.approx(864, rel=0.03)
    assert wake.circulation(2.6 * 60) / wake.start == pytest.approx(0.74, abs=0.02)
    assert wake.circulation(6.2 * 60) / wake.start == pytest.approx(0.49, abs=0.02)
    assert wake.sunk(2.6 * 60) / FT == pytest.approx(1000, rel=0.05)
    assert wake.sunk(6.2 * 60) / FT == pytest.approx(2000, rel=0.05)


@pytest.mark.parametrize("code", ["A320", "B738", "B77W", "A388", "A333"])
def test_the_sink_rate_is_about_the_one_of_easa(code):
    """EASA SIB 2017-10R1: typically about 400 ft/min. Lighter aircraft are slower."""
    rate = float(wake_of(cruise(code)).sunk(60)) / FT
    assert 200 < rate < 500


def test_sunk_is_the_integral_of_the_circulation():
    wake = wake_of(cruise("B77W"))
    t = np.linspace(0, 180, 20001)
    speed = wake.circulation(t) / (2 * math.pi * wake.spacing)
    assert wake.sunk(180) == pytest.approx(np.sum((speed[1:] + speed[:-1]) / 2 * np.diff(t)), rel=1e-6)


def test_heavier_is_stronger_and_a_heavier_follower_suffers_less():
    behind = {"level": 347, "x": -6 * NM, "mach": 0.78}  # after 50 s the wake is some 250 ft lower
    by_heavy, by_light = meet(cruise("B77W", 350, mach=0.78), cruise("E190", **behind)), meet(cruise("A320"), cruise("E190", **behind))
    big = meet(cruise("B77W", 350, mach=0.78), cruise("B77W", **behind))
    assert by_heavy.strength > 1.5 * by_light.strength > 0
    assert big is None or big.strength < by_heavy.strength


def test_a_wake_goes_down_not_up():
    heavy = cruise("A388", 370, mach=0.80)
    below = cruise("A320", 360, x=-19 * NM, mach=0.80, share=0.75)
    above = cruise("A320", 380, x=-19 * NM, mach=0.80, share=0.75)
    found = meet(heavy, below)
    assert found and found.generator == "A388" and found.follower == "A320"
    assert 100 < found.age <= 180  # it needs this time to sink almost 1000 ft
    assert meet(heavy, above) is None
    assert meet(below, heavy) is None


def test_two_thousand_feet_below_is_free():
    assert meet(cruise("A388", 370, mach=0.80), cruise("A320", 350, x=-19 * NM, mach=0.80)) is None


def test_right_below_there_is_no_wake_yet():
    assert meet(cruise("A388", 370, mach=0.80), cruise("A320", 360, x=0, mach=0.80, share=0.75)) is None


def test_the_wind_takes_the_wake_away_and_brings_it_to_others():
    # Both fly east, one behind the other over the same GROUND track, and the wind blows to the south.
    wind = uniform_wind(0.0, 60 * KT)
    speed = path(cruise("A388", 370, mach=0.80, wind=wind))
    drift = 60 * KT * 150  # m to the south in 150 s
    assert speed[-1, 1] < speed[0, 1]  # without correction they also drift
    heavy = cruise("A388", 370, mach=0.80, wind=wind)
    follower = cruise("A320", 360, x=-19 * NM, mach=0.80, share=0.75, wind=wind)
    assert meet(heavy, follower)  # in the moving air nothing changes: both drift as much as the wake
    # A follower that keeps the ground track of the heavy one (no drift) leaves the wake to the south.
    still_heavy, still = path(cruise("A388", 370, mach=0.80)), path(cruise("A320", 360, x=-19 * NM, mach=0.80, share=0.75))
    assert find_encounter(heavy, follower, still_heavy, still, DT) is None
    assert find_encounter(heavy, follower, still_heavy, still - [0, drift, 0], DT)


def test_crossing_behind_is_short_and_in_trail_is_long():
    heavy = cruise("B77W", 350)
    trail = meet(heavy, cruise("E190", 347, x=-7 * NM, mach=0.80))
    # Crosses the track of the heavy one 60 s after it passed.
    t, speed = 300, 0.78 * 296
    crossing = cruise("E190", 347, x=heavy.state.speed * (t - 60), y=-speed * t, heading=0)
    found = meet(heavy, crossing)
    assert found and abs(found.start - t) < 15 and found.age == pytest.approx(60, abs=12)
    assert trail.seconds > 10 * found.seconds


def test_level_behind_the_wake_is_already_lower():
    assert meet(cruise("B77W", 350, mach=0.80), cruise("E190", 350, x=-10 * NM, mach=0.80)) is None


def test_in_front_there_is_nothing():
    assert meet(cruise("B77W", 350, mach=0.80), cruise("E190", 350, x=6 * NM, mach=0.80)) is None


def test_simple_flights_have_no_wake():
    from atc_advisor.scenarios import crossing

    a, b = crossing().flights.values()

    class Plain:
        state, id = a.state, "P"

    assert find_encounter(Plain(), b, path(a), path(b), DT) is None


def test_the_drift_of_a_wind_from_the_west():
    """The same as above, flying north: the wake goes to the east."""
    wind = uniform_wind(math.radians(270), 60 * KT)
    options = {"heading": 0, "mach": 0.80}
    heavy = cruise("A388", 370, wind=wind, **options)
    follower = cruise("A320", 360, y=-19 * NM, share=0.75, wind=wind, **options)
    still_heavy, still = path(cruise("A388", 370, **options)), path(cruise("A320", 360, y=-19 * NM, share=0.75, **options))
    drift = 60 * KT * 150
    assert find_encounter(heavy, follower, still_heavy, still + [drift, 0, 0], DT)
    assert find_encounter(heavy, follower, still_heavy, still - [drift, 0, 0], DT) is None
