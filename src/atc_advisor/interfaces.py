"""The contracts between the pieces. A new piece only has to respect one of them.

They are `typing.Protocol`: a class fulfils a contract by having these members, without
inheriting from anything. The map of the whole system is in docs/06-growing-the-system.md.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from .engine import Clearance


@runtime_checkable
class FlightModel(Protocol):
    """An aircraft that obeys clearances. It is immutable: every method returns a new flight.

    `state` has at least x, y, altitude, speed and heading (SI, heading clockwise from north).
    Today: `engine.Flight` (fast) and `point_mass.PointMassFlight` (realistic). In the future:
    an aircraft with flaps and gear on approach, or a helicopter.
    """

    id: str
    state: object
    target: Clearance

    def clear(self, clearance: Clearance) -> "FlightModel":
        """Accept a clearance, or raise ValueError if the aircraft is unable."""

    def advance(self, dt: float) -> "FlightModel": ...

    def velocity(self) -> tuple[float, float, float]:
        """Over the ground, wind included."""


@runtime_checkable
class MarginModel(Protocol):
    """The size of the possible error of a prediction, shape (aircraft, horizons, 2) in metres."""

    def __call__(self, windows) -> np.ndarray: ...
