"""The resolver avoids wakes when it can, and says it when it cannot."""

import math

import pytest

from atc_advisor.engine import Airspace, Clearance
from atc_advisor.optimization.resolver import Settings, advise
from atc_advisor.performance import aircraft_type
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FT, NM

# Only changes of level: up or down 1000 ft. Fewer options make the answer known.
LEVELS = Settings(turns_deg=(), machs=(), levels_ft=(1000,))


def flight(name, code, level, x, heading, mach=0.80, share=0.72):
    mass = share * aircraft_type(code).max_mass
    return PointMassFlight.cruising(name, x, 0.0, level * 100 * FT, mach, math.radians(heading), mass, code)


def meeting():
    """SMALL is 20 NM behind HEAVY. A slower one, 9 NM ahead of SMALL, forces it to change level."""
    return Airspace([
        flight("HEAVY", "A388", 350, 20 * NM, 90, mach=0.80),
        flight("SLOW", "A320", 350, 8 * NM, 90, mach=0.74),
        flight("SMALL", "A320", 350, 0, 90, mach=0.80),
    ])  # fmt: skip


def small_only(settings, *also_refused):
    space = meeting()
    refused = set(also_refused)
    for name in ("SLOW", "HEAVY"):
        target = space.flights[name].target.altitude
        refused |= {(name, Clearance(altitude=round(target / FT + d) * FT)) for d in (-1000, 1000)}
        refused |= {(name, Clearance(altitude=(target / FT + d) * FT)) for d in (-1000, 1000)}
    return advise(space, settings, refused=frozenset(refused))


def test_it_climbs_instead_of_descending_into_the_wake():
    (plan,) = small_only(LEVELS).plans
    assert set(plan.manoeuvres) == {"SMALL"}
    assert plan.manoeuvres["SMALL"].text == "climb to FL360"
    assert plan.wakes == () and "wake" not in plan.reason


def test_if_there_is_nothing_else_it_descends_and_says_it():
    up = next(iter(small_only(LEVELS).plans)).manoeuvres["SMALL"].clearance
    (plan,) = small_only(LEVELS, ("SMALL", up)).plans
    assert plan.manoeuvres["SMALL"].text == "descend to FL340"
    (met,) = plan.wakes
    assert (met.generator, met.follower) == ("HEAVY", "SMALL") and met.strength > 1
    assert "CAUTION, wake turbulence: SMALL would cross the wake of HEAVY" in plan.reason
    (free,) = small_only(Settings(turns_deg=(), machs=(), levels_ft=(1000,), wake=0.0), ("SMALL", up)).plans
    assert plan.cost == pytest.approx(free.cost + LEVELS.wake * met.strength)


def test_a_wake_without_conflict_is_only_a_warning():
    space = Airspace([flight("HEAVY", "A388", 370, 20 * NM, 90), flight("SMALL", "A320", 360, 0, 90)])
    advice = advise(space)
    assert not advice.conflicts and not advice.plans
    assert [(e.generator, e.follower) for e in advice.wakes] == [("HEAVY", "SMALL")]
