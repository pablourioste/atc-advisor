import math
from dataclasses import astuple, replace

import numpy as np
import pytest

pytest.importorskip("openap")
from openap import WRAP, Drag, FuelFlow, Thrust, aero

from atc_advisor.atmosphere import cas_to_tas, density, pressure, speed_of_sound, uniform_wind
from atc_advisor.conflict import HORIZONTAL_MIN
from atc_advisor.engine import Airspace, Clearance, Flight, State
from atc_advisor.performance import aircraft_type
from atc_advisor.point_mass import MAX_STEP, Autopilot, PointMassFlight
from atc_advisor.units import FPM, FT, KT

LEVEL = 35000 * FT
MASS = 65000
A320 = aircraft_type("A320")


def flight(mach=0.78, heading=0.0, altitude=LEVEL, mass=MASS, x=0.0, y=0.0, id="A", **options):
    return PointMassFlight.cruising(id, x, y, altitude, mach, heading, mass, **options)


def mach_of(f):
    return f.state.speed / speed_of_sound(f.state.altitude)


def history(f, seconds, dt=1.0):
    """States every dt, as an array: x, y, altitude, speed, heading, mass, vertical rate, bank."""
    rows = [astuple(f.state)]
    for _ in range(round(seconds / dt)):
        f = f.advance(dt)
        rows.append(astuple(f.state))
    return np.array(rows)


# --- Atmosphere and forces, against tables and OpenAP ---


def test_standard_atmosphere_at_the_tropopause():
    # Published ISA table, 11 km.
    assert pressure(11000) == pytest.approx(22632, rel=1e-4)
    assert density(11000) == pytest.approx(0.3639, rel=1e-3)
    assert speed_of_sound(11000) == pytest.approx(295.07, rel=1e-4)


@pytest.mark.parametrize("altitude", [4000, 9000, 11000, 12400])
def test_airspeed_conversion_and_pressure_match_openap(altitude):
    assert cas_to_tas(140, altitude) == pytest.approx(float(aero.cas2tas(140, altitude)), rel=1e-3)
    assert pressure(altitude) == pytest.approx(float(aero.pressure(altitude)), rel=1e-3)


@pytest.mark.parametrize("feet", [12345, 25060, 31017, 34987, 39333])
@pytest.mark.parametrize("mach", [0.655, 0.78, 0.813])
def test_forces_match_openap(feet, mach):
    speed = mach * speed_of_sound(feet * FT)
    idle, climb = A320.thrust(speed, feet * FT)
    thrust = Thrust("A320")
    assert climb == pytest.approx(float(thrust.climb(speed / KT, feet, 0)), rel=2e-3)
    assert idle == pytest.approx(float(thrust.descent_idle(speed / KT, feet)), rel=2e-3)
    drag = A320.drag(MASS, speed, feet * FT)
    assert drag == pytest.approx(float(Drag("A320").clean(MASS, speed / KT, feet)), rel=2e-3)


def test_minimum_speed_is_the_speed_of_least_drag():
    slow, _ = A320.speed_limits(MASS, LEVEL)
    drag = [A320.drag(MASS, slow * factor, LEVEL) for factor in (0.98, 1, 1.02)]
    assert min(drag) == drag[1]


def test_climb_rate_is_inside_the_range_of_real_flights():
    # WRAP: statistics of real A320 climbs at constant Mach, which start near 8.8 km.
    real = WRAP("A320").climb_vs_conmach()
    for mass in (60000, 65000, 70000):
        f = flight(mach=0.78, altitude=8800, mass=mass).clear(Clearance(altitude=10800))
        track = history(f, 900)
        reached = np.argmax(track[:, 2] > 10700)
        assert reached > 0
        assert real["minimum"] < (10700 - 8800) / reached < real["maximum"]


# --- Dynamics ---


def test_steady_turn_has_the_textbook_rate():
    track = history(flight().clear(Clearance(heading=3.0)), 60)
    rate = (track[60, 4] - track[30, 4]) / 30
    assert rate == pytest.approx(9.80665 * math.tan(math.radians(25)) / track[30, 3], rel=1e-4)


ORDERS = {
    "turn right": Clearance(heading=1.5),
    "turn left": Clearance(heading=-1.5),
    "climb": Clearance(altitude=LEVEL + 2000 * FT),
    "descend": Clearance(altitude=LEVEL - 4000 * FT),
    "accelerate": Clearance(mach=0.80),
    "slow down": Clearance(mach=0.72),
    "everything up": Clearance(heading=2.0, altitude=LEVEL + 2000 * FT, mach=0.80),
    "everything down": Clearance(heading=4.0, altitude=LEVEL - 4000 * FT, mach=0.72),
}


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS.keys())
def test_targets_are_captured_inside_every_limit(order):
    pilot, dt = Autopilot(), 0.5
    f = flight(mach=0.76).clear(order)
    track = history(f, 900, dt)
    end = f.advance(900)
    assert end.state.heading == pytest.approx(f.target.heading % math.tau, abs=1e-6)
    assert end.state.altitude == pytest.approx(f.target.altitude, abs=0.01)
    assert mach_of(end) == pytest.approx(f.target.mach, abs=1e-6)

    rates = np.abs(np.diff(track, axis=0) / dt).max(axis=0)
    assert np.abs(track[:, 7]).max() <= pilot.bank + 1e-9
    assert rates[7] <= pilot.roll_rate + 1e-9
    assert rates[6] <= pilot.vertical_acceleration + 1e-9
    assert rates[3] <= pilot.acceleration + 1e-9
    # No overshoot worth mentioning: 1 ft in altitude, 0.1 degrees in heading.
    low, high = sorted((LEVEL, f.target.altitude))
    assert low - 1 * FT < track[:, 2].min() and track[:, 2].max() < high + 1 * FT
    heading = np.unwrap(track[:, 4])
    sign = np.sign(heading[-1] - heading[0])
    assert (sign * (heading - heading[-1])).max() < math.radians(0.1)


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS.keys())
def test_energy_comes_only_from_the_engines(order):
    # Measured from the trajectory alone: d/dt (z + V^2 / 2g) must fit between idle and climb power.
    dt = 0.1
    track = history(flight(mach=0.76).clear(order), 200, dt)
    energy = track[:, 2] + track[:, 3] ** 2 / (2 * 9.80665)
    power = np.diff(energy) / dt
    for i in range(0, len(power), 20):
        middle = (track[i] + track[i + 1]) / 2
        idle, climb = A320.excess_power(middle[5], middle[3], middle[2], middle[7])
        assert idle - 0.01 <= power[i] <= climb + 0.01


def test_fuel_burn_in_cruise_matches_openap():
    f = flight()
    burnt = MASS - f.advance(600).state.mass
    knots, feet = f.state.speed / KT, LEVEL / FT
    assert burnt == pytest.approx(600 * float(FuelFlow("A320").enroute(MASS, knots, feet)), rel=3e-3)


def test_climbing_burns_more_and_descending_less():
    up, level, down = (
        flight().clear(Clearance(altitude=LEVEL + d * FT)).advance(60).state.mass for d in (2000, 0, -2000)
    )
    assert up < level < down


def test_accelerating_makes_the_climb_slower():
    up = Clearance(altitude=LEVEL + 2000 * FT)
    f = flight(mach=0.74)
    only_climb = f.clear(up).advance(60).state.altitude
    both = f.clear(replace(up, mach=0.80)).advance(60).state.altitude
    assert LEVEL < both < LEVEL + 0.5 * (only_climb - LEVEL)


def test_a_heavy_aircraft_climbs_slower():
    up = Clearance(altitude=LEVEL + 1000 * FT)
    light, heavy = (flight(mass=m).clear(up).advance(60).state.altitude for m in (55000, 70000))
    assert light > heavy


def test_true_airspeed_is_the_length_of_the_3d_velocity():
    f = flight().clear(ORDERS["descend"]).advance(30)
    assert f.state.vertical_rate < -5
    assert math.hypot(*f.velocity()) == pytest.approx(f.state.speed, abs=1e-9)


def test_descent_rate_is_the_mean_of_real_flights():
    f = flight().clear(ORDERS["descend"]).advance(60)
    assert f.state.vertical_rate == pytest.approx(WRAP("A320").descent_vs_conmach()["default"], abs=1e-3)


def test_a_turn_needs_the_lift_of_a_heavier_aircraft():
    # In a level turn the lift is weight / cos(bank).
    speed, bank = 0.78 * speed_of_sound(LEVEL), math.radians(25)
    heavier = A320.drag(MASS / math.cos(bank), speed, LEVEL)
    assert A320.drag(MASS, speed, LEVEL, bank) == pytest.approx(heavier)
    assert heavier > 1.05 * A320.drag(MASS, speed, LEVEL)


def test_right_and_left_turns_are_mirror_images():
    right = flight().clear(Clearance(heading=1.0)).advance(100).state
    left = flight().clear(Clearance(heading=-1.0)).advance(100).state
    assert (right.x, right.y) == pytest.approx((-left.x, left.y))


def test_the_integration_has_converged():
    f = flight(mach=0.76).clear(ORDERS["everything up"])
    fine = history(f, 400, MAX_STEP / 16)[-1]
    assert np.abs(astuple(f.advance(400).state) - fine)[:3].max() < 1.0  # metres


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS.keys())
def test_the_steady_shortcut_changes_nothing_important(order, monkeypatch):
    def shear(x, y, z):  # a wind that changes from place to place
        return 30 + x / 20000, -20 + y / 30000

    f = flight(mach=0.76, wind=shear).clear(order)
    quick = np.array(astuple(f.advance(900).state))
    assert f.advance(900)._is_steady(tuple(quick))
    monkeypatch.setattr(PointMassFlight, "_is_steady", lambda self, s: False)
    full = np.array(astuple(f.advance(900).state))
    assert np.abs(quick - full)[:3].max() < 0.5  # metres after 15 minutes
    assert quick[5] == pytest.approx(full[5], abs=0.01)  # kg


# --- Wind ---


def test_wind_moves_the_whole_path():
    # In a uniform wind the path is the calm one plus wind times time, turns included.
    wind = uniform_wind(math.radians(270), 50.0)  # from the west, so it pushes to the east
    order = ORDERS["everything up"]
    calm = flight().clear(order).advance(300).state
    windy = flight(wind=wind).clear(order).advance(300).state
    assert (windy.x - calm.x, windy.y - calm.y) == pytest.approx((50 * 300, 0), abs=1e-6)


def test_ground_velocity_includes_the_wind():
    f = flight(wind=uniform_wind(0.0, 30.0))  # headwind for a flight to the north
    assert f.velocity() == pytest.approx((0, f.state.speed - 30, 0), abs=1e-9)


# --- Clearances ---


@pytest.mark.parametrize(
    "order",
    [
        Clearance(mach=0.85),
        Clearance(mach=0.50),
        Clearance(speed=100),
        Clearance(altitude=42000 * FT),
        Clearance(altitude=5000 * FT),
        Clearance(heading=math.nan),
        Clearance(altitude=math.nan),
    ],
)
def test_impossible_clearances_are_refused(order):
    with pytest.raises(ValueError, match="unable"):
        flight().clear(order)


def test_the_maximum_level_depends_on_the_weight():
    up = Clearance(altitude=39000 * FT)
    flight(mass=60000).clear(up)
    with pytest.raises(ValueError, match="unable"):
        flight(mass=75000).clear(up)


def test_speed_and_mach_replace_each_other():
    f = flight().clear(Clearance(speed=225.0))
    assert (f.target.speed, f.target.mach) == (225.0, None)
    f = f.clear(Clearance(mach=0.77))
    assert (f.target.speed, f.target.mach) == (None, 0.77)
    with pytest.raises(ValueError, match="not both"):
        f.clear(Clearance(speed=225.0, mach=0.77))


def test_a_descent_at_constant_mach_respects_vmo():
    f = flight(mach=0.81, altitude=31000 * FT).clear(Clearance(altitude=20000 * FT)).advance(1500)
    assert f.state.altitude == pytest.approx(20000 * FT, abs=0.1)
    assert f.state.speed <= cas_to_tas(350 * KT, f.state.altitude) + 0.01


def test_the_kinematic_model_refuses_mach():
    with pytest.raises(ValueError, match="Mach"):
        Flight.cruising("K", State(0, 0, LEVEL, 230, 0)).clear(Clearance(mach=0.78))


# --- Inside the airspace ---


def test_a_vector_solves_a_crossing_conflict():
    distance = 0.78 * speed_of_sound(LEVEL) * 400
    traffic = Airspace(
        [flight(heading=math.pi / 2, x=-distance, id="E"), flight(y=-distance, id="N")]
    )

    def closest(airspace):
        table = airspace.run(160, 5.0)
        e, n = (table.loc[table["id"] == i, ["x", "y"]].to_numpy() for i in ("E", "N"))
        return np.linalg.norm(e - n, axis=1).min()

    solved = traffic.copy()
    solved.clear("N", Clearance(heading=math.radians(30)))
    assert closest(traffic) == pytest.approx(0, abs=1)
    assert closest(solved) > HORIZONTAL_MIN


def test_velocity_in_the_table_is_the_derivative_of_position():
    traffic = Airspace([flight(wind=uniform_wind(1.0, 40.0))])
    traffic.clear("A", ORDERS["everything up"])
    table = traffic.run(1000, 0.1)
    for position, rate in (("x", "vx"), ("y", "vy"), ("alt", "vz")):
        slope = np.gradient(table[position].to_numpy(), 0.1)[1:-1]
        assert slope == pytest.approx(table[rate].to_numpy()[1:-1], abs=0.05)
    assert 1000 * FPM > table["vz"].max() > 0
