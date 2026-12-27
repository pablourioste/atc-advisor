"""Is the engine realistic for each aircraft type? Compare it with real flights of that same type.

The criteria were written before looking at any result:
  envelope  the engine accepts at least 95 % of the real cruise levels and Mach numbers, at 75 % of
            the maximum take-off weight (the real weight is unknown)
  climb     the median real climb rate, FL290-FL370, is between the ones of the engine at 90 % and
            60 % of that weight
  descent   the engine is within 25 % of the median real descent rate, FL370-FL290, in descents of
            4000 ft or more
  short     the same for whole descents of 1000 to 4000 ft, those that a controller orders. This one
            was added after the first results, when all the types failed the one above
  bank      the median real bank of the large turns is within 5 deg of the 20 deg of the autopilot
  turns     whole real turns flown again: median of the largest error below 0.6 NM
  levels    whole real level changes flown again: median of the largest error below 300 ft

Only half of the aircraft of each type are used here. The other half adjusted THRUST_FACTOR.

"-" means fewer than 15 real cases: not checked, which is not the same as correct.

Needs examples/import_adsblol.py first.  Run:  python examples/fleet_validation.py [processes]
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from examine_session import ROOT
from real_manoeuvres import compare, find
from real_traffic_report import resample

from atc_advisor.atmosphere import speed_of_sound
from atc_advisor.engine import Clearance
from atc_advisor.performance import aircraft_type
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.units import FPM, FT, NM

ENOUGH = 15
WANTED = 60  # whole manoeuvres of each kind


def pieces(table):
    """Tracks every 10 s (as in real_traffic_report) and the rows that they come from."""
    for _, g in table.groupby("id", observed=True):
        t = g["time"].to_numpy()
        for part in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 25) + 1):
            if t[part[-1]] - t[part[0]] >= 300:
                g_part = g.iloc[part]
                track = resample(g_part)
                if track is not None:
                    yield track, g_part


def climb_rate(code, mass, mach, low=29000, high=37000):
    """Mean climb rate of the engine between two levels, or 0 if it cannot arrive [m/s]."""
    kind = aircraft_type(code)
    rates = [kind.excess_power(mass, mach * speed_of_sound(z), z)[1] for z in np.linspace(low, high, 9) * FT]
    return 9 / sum(1 / r for r in rates) if min(rates) > 0.3 else 0.0


def half(table, which):
    """The aircraft of one half: 0 to adjust the engine, 1 to check it."""
    return table[table["id"].astype(str).map(lambda name: int(name.strip("~"), 16) % 2 == which)]


def real_climbs(track, sign=1, low=29000, high=37000):
    """Mean rates of the continuous climbs (or descents) of 4000 ft or more between two levels."""
    z, vz = track[:, 3], track[:, 6]
    going = np.flatnonzero((z > low * FT) & (z < high * FT) & (sign * vz > 1.5))
    parts = np.split(going, np.flatnonzero(np.diff(going) > 1) + 1)
    return [abs(z[p[-1]] - z[p[0]]) / (10 * (len(p) - 1)) for p in parts if len(p) > 6 and abs(z[p[-1]] - z[p[0]]) > 4000 * FT]


def short_descents(track):
    """Rates of whole descents of 1000 to 4000 ft, from level to level."""
    z, vz, rates = track[:, 3], track[:, 6], []
    going = np.flatnonzero(vz < -1.0)
    for p in np.split(going, np.flatnonzero(np.diff(going) > 1) + 1):
        if len(p) > 2 and p[0] > 2 and p[-1] < len(z) - 3 and 800 * FT < z[p[0] - 1] - z[p[-1] + 1] < 4150 * FT:
            rates.append(np.quantile(-vz[p], 0.75))
    return rates


def long_descent(code, mass, mach):
    """Mean descent rate of the engine from FL370 to FL290 on its way to FL250 [m/s]."""
    flight = PointMassFlight.cruising("A", 0, 0, 37000 * FT, mach, 0, mass, code).clear(Clearance(altitude=25000 * FT))
    seconds = 0
    while flight.state.altitude > 29000 * FT:
        flight, seconds = flight.advance(5.0), seconds + 5
    return 8000 * FT / seconds


def study(file):
    table = half(pd.read_csv(file, dtype={"id": "category"}), 1)
    code = table["type"].iloc[0]
    if table["id"].nunique() < ENOUGH:
        return None
    kind = aircraft_type(code)
    heavy = kind.max_mass
    tracks, banks, climbs, descents, short, cruise = [], [], [], [], [], []
    for track, rows in pieces(table):
        tracks.append(track)
        climbs += real_climbs(track)
        descents += real_climbs(track, -1)
        short += short_descents(track)
        level = (np.abs(rows["vz"]) < 0.5) & (rows["alt"] > 28500 * FT) & rows["mach"].notna()
        if level.sum() > 5:
            cruise.append([rows.loc[level, "alt"].median(), rows.loc[level, "mach"].median()])
        course = np.unwrap(np.radians(rows["track"].to_numpy()))
        bank = rows["bank"].abs().to_numpy()
        turning = np.flatnonzero(bank > 5)
        for part in np.split(turning, np.flatnonzero(np.diff(turning) > 1) + 1):
            if len(part) > 2 and abs(course[part[-1]] - course[part[0]]) > math.radians(30):
                banks.append(np.nanmax(bank[part]))
    cruise = np.array(cruise).reshape(-1, 2)
    result = {"type": code, "aircraft": table["id"].nunique(), "borrowed": kind.borrowed or ""}
    machs = cruise[:, 1]
    mach = float(np.median(machs)) if len(machs) >= ENOUGH else 0.78

    def accepted(z, m):
        try:
            PointMassFlight.cruising("A", 0, 0, z, m, 0, max(0.75 * heavy, kind.min_mass), code)
            return True
        except ValueError:
            return False

    if len(cruise) >= ENOUGH:
        share = np.mean([accepted(*c) for c in cruise])
        result |= {"mach": mach, "envelope": f"{share:.0%}", "envelope ok": share >= 0.95}
    if len(climbs) >= ENOUGH:
        real, slow, fast = np.median(climbs), climb_rate(code, 0.9 * heavy, mach), climb_rate(code, 0.6 * heavy, mach)
        result |= {"climb": f"{real / FPM:.0f} in {slow / FPM:.0f}-{fast / FPM:.0f}", "climb ok": slow <= real <= fast}
    if len(descents) >= ENOUGH:
        real, ours = np.median(descents), long_descent(code, max(0.7 * heavy, kind.min_mass), min(mach, 0.8))
        result |= {"descent": f"{real / FPM:.0f} vs {ours / FPM:.0f}", "descent ok": abs(ours / real - 1) <= 0.25}
    if len(short) >= ENOUGH:
        real = np.median(short)
        result |= {"short desc": f"{real / FPM:.0f} vs {kind.descent_rate / FPM:.0f}",
                   "short desc ok": abs(kind.descent_rate / real - 1) <= 0.25}
    if len(banks) >= ENOUGH:
        result |= {"bank": f"{np.median(banks):.0f}", "bank ok": abs(np.median(banks) - 20) <= 5}
    limits = (np.quantile(machs, 0.05), np.quantile(machs, 0.95)) if len(machs) >= ENOUGH else (0.74, 0.80)
    mass = max(0.75 * heavy, kind.min_mass)
    for what, unit, most in (("turn", NM, 0.6), ("level", FT, 300)):
        done = [r for p in find(tracks, what, WANTED) if (r := compare(p, what, code=code, mass=mass, machs=limits))]
        if len(done) >= ENOUGH:
            worst = np.median([e.max() for e, _, _ in done]) / unit
            result |= {what: f"{worst:.2f}" if unit == NM else f"{worst:.0f}", f"{what} ok": worst < most}
    return result


def main(processes=6):
    files = sorted((ROOT / "data" / "adsblol").glob("fleet_*.csv.gz"), key=lambda f: -f.stat().st_size)
    with ProcessPoolExecutor(processes) as pool:
        results = [r for r in pool.map(study, files) if r]
    checks = ("envelope", "climb", "descent", "short desc", "bank", "turn", "level")
    print(f"{'type':6s}{'aircraft':>9s}{'drag of':>9s}{'Mach':>6s}" + "".join(f"{c:>18s}" for c in checks) + "   passed")
    for r in sorted(results, key=lambda r: -r["aircraft"]):
        cells = "".join(f"{r.get(c, '-') + ('' if r.get(c + ' ok', True) else ' X'):>18s}" for c in checks)
        known = [r[c + " ok"] for c in checks if c + " ok" in r]
        print(f"{r['type']:6s}{r['aircraft']:9d}{r['borrowed']:>9s}{r.get('mach', 0):6.2f}{cells}   {sum(known)}/{len(known)}")
    pd.DataFrame(results).to_csv(ROOT / "outputs" / "fleet_validation.csv", index=False)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
