"""Adjust the thrust of the types that cannot climb like the real ones (see THRUST_FACTOR).

It only uses half of the aircraft of each type. examples/fleet_validation.py uses the other half.

Run from the project folder:  python examples/fleet_calibration.py [processes]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from examine_session import ROOT
from fleet_validation import ENOUGH, half, pieces, real_climbs

from atc_advisor.atmosphere import speed_of_sound
from atc_advisor.performance import AircraftType
from atc_advisor.units import FPM, FT


def rate(kind, mass, mach):
    """Mean climb rate from FL290 to FL370, or 0 if it cannot arrive [m/s]."""
    rates = [kind.excess_power(mass, mach * speed_of_sound(z), z)[1] for z in np.linspace(29000, 37000, 9) * FT]
    return 9 / sum(1 / r for r in rates) if min(rates) > 0.3 else 0.0


def fit(file):
    table = half(pd.read_csv(file, dtype={"id": "category"}), 0)
    if not len(table):
        return None
    code, climbs, machs = table["type"].iloc[0], [], []
    for track, rows in pieces(table):
        climbs += real_climbs(track)
        level = (rows["vz"].abs() < 0.5) & (rows["alt"] > 28500 * FT)
        if rows.loc[level, "mach"].notna().sum() > 5:
            machs.append(rows.loc[level, "mach"].median())
    if len(climbs) < ENOUGH or len(machs) < ENOUGH:
        return None
    real, mach, plain = np.median(climbs), np.median(machs), AircraftType(code)
    slow, fast = (rate(plain, share * plain.max_mass, mach) for share in (0.9, 0.6))
    if slow <= real <= fast:
        return code, len(climbs), real, None  # it is already realistic: do not touch it
    low, high = 0.6, 1.8
    for _ in range(12):
        middle = (low + high) / 2
        if rate(AircraftType(code, middle), 0.75 * plain.max_mass, mach) < real:
            low = middle
        else:
            high = middle
    return code, len(climbs), real, round(middle, 3)


def main(processes=6):
    files = sorted((ROOT / "data" / "adsblol").glob("fleet_*.csv.gz"), key=lambda f: -f.stat().st_size)
    with ProcessPoolExecutor(processes) as pool:
        found = [r for r in pool.map(fit, files) if r]
    for code, n, real, factor in sorted(found):
        print(f"{code}: {n} real climbs, {real / FPM:.0f} ft/min: " + (f"factor {factor}" if factor else "not needed"))
    print("THRUST_FACTOR =", {code: factor for code, _, _, factor in sorted(found) if factor})


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
