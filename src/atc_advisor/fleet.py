"""The aircraft that really fly: how common each type is and how it cruises.

Counted in the traffic above 7500 m of 15 December 2026, whole world, five hours of the day. Source:
adsb.lol, https://github.com/adsblol/globe_history_2026, Open Database License (ODbL 1.0).
"""

from .performance import aircraft_type

# type: (typical cruise level, median Mach number, aircraft seen)
FLEET = {
    "A319": (360, 0.76, 444),
    "A320": (360, 0.77, 1460),
    "A20N": (360, 0.77, 1115),
    "A321": (340, 0.78, 769),
    "A21N": (350, 0.78, 1283),
    "A332": (380, 0.81, 168),
    "A333": (380, 0.81, 319),
    "A359": (390, 0.85, 409),
    "A388": (380, 0.85, 114),
    "B734": (330, 0.74, 58),
    "B737": (370, 0.78, 359),
    "B738": (360, 0.78, 2124),
    "B739": (350, 0.78, 353),
    "B38M": (360, 0.78, 1308),
    "B39M": (350, 0.78, 253),
    "B744": (360, 0.84, 143),
    "B748": (360, 0.84, 95),
    "B752": (360, 0.79, 236),
    "B763": (350, 0.80, 465),
    "B772": (360, 0.83, 148),
    "B77W": (360, 0.83, 468),
    "B788": (390, 0.85, 227),
    "B789": (390, 0.84, 506),
    "E170": (350, 0.76, 67),
    "E75L": (350, 0.76, 531),
    "E190": (360, 0.78, 153),
    "E195": (360, 0.77, 51),
    "CRJ9": (350, 0.78, 203),
    "A306": (330, 0.78, 86),
    "A339": (380, 0.82, 113),
    "A35K": (370, 0.85, 90),
    "B77L": (340, 0.83, 281),
    "B78X": (370, 0.85, 112),
    "BCS3": (360, 0.77, 240),
    "CRJ7": (350, 0.78, 160),
    "E295": (370, 0.78, 127),
}


def random_type(rng):
    """A type chosen with the frequency of the real traffic."""
    codes = list(FLEET)
    seen = [FLEET[c][2] for c in codes]
    return codes[rng.choice(len(codes), p=[n / sum(seen) for n in seen])]


def random_mass(code, rng):
    """Between 62 and 88 % of the maximum take-off weight (assumed: the real one is unknown) [kg]."""
    kind = aircraft_type(code)
    return max(kind.min_mass, kind.max_mass * rng.uniform(0.62, 0.88))
