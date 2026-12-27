"""Every aircraft type that can appear in the traffic. The comparison with real flights, that needs
the recordings, is in examples/fleet_validation.py."""

import math

import numpy as np
import pytest

pytest.importorskip("openap")
from atc_advisor.atmosphere import speed_of_sound
from atc_advisor.engine import Airspace, Clearance
from atc_advisor.fleet import FLEET, random_mass, random_type
from atc_advisor.optimization.resolver import advise
from atc_advisor.performance import THRUST_FACTOR, AircraftType, aircraft_type
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FPM, FT, NM


def cruising(code, id="A", x=0.0, y=0.0, heading=0.0, level=None):
    typical, mach, _ = FLEET[code]
    kind = aircraft_type(code)
    mass = max(0.72 * kind.max_mass, kind.min_mass)
    return PointMassFlight.cruising(id, x, y, (level or typical) * 100 * FT, mach, heading, mass, code)


@pytest.mark.parametrize("code", FLEET)
def test_every_type_holds_its_real_cruise_and_changes_level(code):
    f = cruising(code)
    steady = f.advance(300)
    assert steady.state.speed == pytest.approx(f.state.speed, rel=2e-3)
    assert steady.state.altitude == pytest.approx(f.state.altitude, abs=1)
    for change in (-2000, 1000):
        there = f.clear(Clearance(altitude=f.state.altitude + change * FT)).advance(400)
        assert there.state.altitude == pytest.approx(f.state.altitude + change * FT, abs=5)


@pytest.mark.parametrize("code", THRUST_FACTOR)
def test_the_factor_changes_the_thrust_and_nothing_else(code):
    plain, ours = AircraftType(code), aircraft_type(code)
    speed, z = 0.8 * speed_of_sound(10500), 10500
    assert ours.thrust(speed, z)[1] == pytest.approx(THRUST_FACTOR[code] * plain.thrust(speed, z)[1])
    assert ours.thrust(speed, z)[0] == plain.thrust(speed, z)[0]
    assert ours.drag(ours.min_mass, speed, z) == plain.drag(ours.min_mass, speed, z)


def test_borrowed_data_are_declared():
    assert aircraft_type("A320").borrowed is None
    assert (aircraft_type("A21N").borrowed, aircraft_type("CRJ9").borrowed) == ("A20N", "E75L")


def test_long_descents_are_faster_than_the_ones_of_a_controller():
    f = cruising("A320", level=370)

    def rate(feet):
        return -f.clear(Clearance(altitude=(37000 - feet) * FT)).advance(60).state.vertical_rate / FPM

    assert rate(4000) == pytest.approx(1134, abs=2)
    assert 1500 < rate(12000) <= 1801


def test_a_conflict_between_different_aircraft_is_solved():
    # A B77W, an E190 and an A20N at the same level, with very different speeds and weights.
    flights = []
    for n, code in enumerate(("B77W", "E190", "A20N")):
        heading = math.radians(120 * n)
        x, y = (-math.sin(heading) * 50 * NM, -math.cos(heading) * 50 * NM)
        flights.append(cruising(code, code, x, y, heading, level=350))
    advice = advise(Airspace(flights))
    assert advice.conflicts and advice.plans
    assert all(plan.closest >= 5 * NM for plan in advice.plans)


def test_random_aircraft_follow_the_real_frequencies():
    rng = np.random.default_rng(0)
    codes = [random_type(rng) for _ in range(4000)]
    total = sum(seen for _, _, seen in FLEET.values())
    assert codes.count("B738") / 4000 == pytest.approx(FLEET["B738"][2] / total, abs=0.02)
    for code in FLEET:
        kind = aircraft_type(code)
        assert kind.min_mass <= random_mass(code, rng) <= kind.max_mass
