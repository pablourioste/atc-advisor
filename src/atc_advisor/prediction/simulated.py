"""Simulated tracks for the predictor, flown by the realistic A320 with random clearances."""

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..atmosphere import uniform_wind
from ..engine import Clearance
from ..point_mass import Autopilot, PointMassFlight
from ..units import FPM, FT, KT
from .windows import EARTH, STEP

DURATION = 720  # s, like the real recordings


def simulated_track(seed):
    """One track in the format of `windows`, with 0 to 2 clearances and sensor errors."""
    rng = np.random.default_rng(seed)
    wind = uniform_wind(rng.uniform(0, math.tau), rng.uniform(0, 100) * KT)
    level, mach = int(rng.integers(30, 38)), rng.uniform(0.75, 0.80)
    pilot = Autopilot(bank=math.radians(rng.uniform(10, 25)))  # the range of real turns
    heading, mass = rng.uniform(0, math.tau), rng.uniform(55000, 70000)
    flight = PointMassFlight.cruising(
        "SIM", 0, 0, level * 1000 * FT, mach, heading, mass, wind=wind, autopilot=pilot
    )
    orders = {}
    for _ in range(rng.integers(0, 3)):
        kind = rng.choice(["heading", "altitude", "mach"], p=[0.5, 0.4, 0.1])
        if kind == "heading":
            change = math.radians(rng.exponential(25) + 5) * rng.choice([-1, 1])
            order = Clearance(heading=(flight.target.heading + change) % math.tau)
        elif kind == "altitude":
            order = Clearance(altitude=int(rng.integers(28, 39)) * 1000 * FT)
        else:
            order = Clearance(mach=rng.uniform(0.74, 0.80))
        orders[int(rng.integers(0, DURATION / STEP))] = order

    rows = []
    for n in range(int(DURATION / STEP) + 1):
        if n in orders:
            try:
                flight = flight.clear(orders[n])
            except ValueError:  # the aircraft is unable: it continues as before
                pass
        (vx, vy, vz), s = flight.velocity(), flight.state
        rows.append((n * STEP, s.y, s.x, s.altitude, math.hypot(vx, vy), math.atan2(vx, vy), vz))
        flight = flight.advance(STEP)
    track = np.array(rows)
    noise = rng.normal(size=track.shape) * [0, 15, 15, 0, 0.3, math.radians(0.15), 0.15]
    track[:, 5] = np.unwrap(track[:, 5])
    track += noise
    # ADS-B sends altitude in steps of 25 ft and vertical rate in steps of 64 ft/min.
    track[:, 3] = np.round(track[:, 3] / (25 * FT)) * 25 * FT
    track[:, 6] = np.round(track[:, 6] / (64 * FPM)) * 64 * FPM
    track[:, 1:3] /= EARTH  # a local plane around the equator
    return track


def simulated_tracks(count, processes=10):
    with ProcessPoolExecutor(processes) as pool:
        return list(pool.map(simulated_track, range(count), chunksize=20))
