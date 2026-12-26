"""The six test scenarios of phases/phase-4-optimizer.md, flown by realistic A320s.

Each function returns an `Airspace`. Every flight can also be given another mass or wind.
"""

import math

from .atmosphere import calm, speed_of_sound
from .engine import Airspace, Clearance
from .point_mass import PointMassFlight
from .units import FT, NM

MACH = 0.78
MASS = 65000.0  # kg, assumed


def _flight(id, level, heading_deg, x=0.0, y=0.0, mach=MACH, mass=MASS, wind=calm):
    heading = math.radians(heading_deg)
    return PointMassFlight.cruising(id, x, y, level * 100 * FT, mach, heading, mass, wind=wind)


def _towards_origin(id, level, heading_deg, seconds, **options):
    """A flight that would pass over the origin after some seconds (without wind)."""
    distance = options.get("mach", MACH) * speed_of_sound(level * 100 * FT) * seconds
    heading = math.radians(heading_deg)
    x, y = -distance * math.sin(heading), -distance * math.cos(heading)
    return _flight(id, level, heading_deg, x, y, **options)


def head_on(**options):
    """Opposite headings, same level."""
    return Airspace([_towards_origin("A", 350, 90, 300, **options), _towards_origin("B", 350, 270, 300, **options)])


def crossing(**options):
    """Tracks at 90 degrees, same level and same time over the origin."""
    return Airspace([_towards_origin("A", 350, 90, 300, **options), _towards_origin("B", 350, 0, 300, **options)])


def overtaking(**options):
    """A faster aircraft 8 NM behind a slower one: a slow conflict."""
    return Airspace(
        [_flight("FAST", 350, 90, mach=0.80, **options), _flight("SLOW", 350, 90, x=8 * NM, mach=0.74, **options)]
    )


def climb_through(**options):
    """A climbs from FL330 to FL370 across the level of B, which flies the opposite way."""
    traffic = Airspace([_towards_origin("A", 330, 90, 150, **options), _towards_origin("B", 350, 270, 150, **options)])
    traffic.clear("A", Clearance(altitude=37000 * FT))
    return traffic


def three_way(**options):
    """Three aircraft at 120 degrees that meet at one point."""
    return Airspace([_towards_origin(id, 350, h, 300, **options) for id, h in (("A", 0), ("B", 120), ("C", 240))])


def no_conflict(**options):
    """Looks dangerous but is legal: a crossing 1000 ft apart, and a climb that stops below."""
    traffic = Airspace(
        [
            _towards_origin("A", 350, 90, 300, **options),
            _towards_origin("B", 360, 0, 300, **options),
            _towards_origin("C", 330, 270, -80, **options),  # already past the origin: meets A after 110 s
        ]
    )
    traffic.clear("C", Clearance(altitude=34000 * FT))
    return traffic


ALL = {f.__name__: f for f in (head_on, crossing, overtaking, climb_through, three_way, no_conflict)}
