"""Separation rules, apart from the code that uses them.

The detector, the resolver and the alerts receive a `Minima`. Another phase of flight, such as
the approach, needs its own values (and later wake turbulence, which depends on the pair), but
not another detector. Only en-route values are here: add others when their source is verified.
"""

from dataclasses import dataclass

from .conflict import HORIZONTAL_MIN, VERTICAL_MIN


@dataclass(frozen=True)
class Minima:
    horizontal: float  # [m]
    vertical: float  # [m]

    def __post_init__(self):
        if not (self.horizontal > 0 and self.vertical > 0):
            raise ValueError("the minima must be positive")


EN_ROUTE = Minima(HORIZONTAL_MIN, VERTICAL_MIN)
