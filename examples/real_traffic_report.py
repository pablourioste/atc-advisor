"""Compare our assumptions with real traffic recorded by `collect_opensky.py`.

1. How do real aircraft turn en route? The bank angle is estimated from ground speed and the
   rate of change of the track: tan(bank) = V * rate / g. Wind makes it approximate.
2. How fast do they climb and descend?
3. How large is the error of the two physics predictions that a network has to beat?

Run from the project folder:  python examples/real_traffic_report.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from atc_advisor.units import FPM, FT, NM

G, EARTH = 9.80665, 6371000.0
STEP = 10.0  # s
HORIZONS = (60, 120, 300, 600)  # s


def load(files=None):
    """Return (tracks, aircraft ids). A track is an array with t, east, north, alt, speed, track angle, vz every 10 s."""
    files = files or sorted((Path(__file__).parents[1] / "data" / "opensky").glob("states_*.csv.gz"))
    if not files:
        raise SystemExit("No data. Run examples/collect_opensky.py first.")
    tracks, names = [], []
    for file in files:
        for name, g in pd.read_csv(file).groupby("id"):
            t = g["time"].to_numpy(float)
            # Cut at gaps longer than 25 s, and keep pieces of 3 minutes or more.
            for piece in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 25) + 1):
                if t[piece[-1]] - t[piece[0]] < 180:
                    continue
                track = resample(g.iloc[piece])
                if track is not None:
                    tracks.append(track)
                    names.append(name)
    return tracks, names


def resample(g):
    t = g["time"].to_numpy(float)
    lat, lon = np.radians(g["lat"].to_numpy()), np.unwrap(np.radians(g["lon"].to_numpy()))
    if np.abs(lat).max() > math.radians(70):  # the local plane is poor near the poles
        return None
    grid = np.arange(math.ceil(t[0] / STEP) * STEP, t[-1] + 0.1, STEP)  # the same clock for all
    angle = np.unwrap(np.radians(g["track"].to_numpy()))
    values = [np.interp(grid, t, v) for v in (lat, lon, g["alt"], g["speed"], angle, g["vz"])]
    # The altitude that the pilot has selected jumps: take the last value sent, never the next.
    last = np.searchsorted(t, grid, side="right") - 1
    chosen = g["sel_alt"].to_numpy(float)[last] if "sel_alt" in g else np.full(len(grid), np.nan)
    track = np.column_stack([grid, *values, chosen])
    # Impossible jumps are errors of the data: compare the distance flown with the speed.
    moved = distance(track[:-1], track[1:])
    if np.abs(moved / STEP - track[:-1, 4]).max() > 60 or not 120 < track[:, 4].min() < 350:
        return None
    return track


def distance(a, b):
    """Great-circle distance between rows of two tracks [m]."""
    h = np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    h += np.cos(a[:, 1]) * np.cos(b[:, 1]) * np.sin((b[:, 2] - a[:, 2]) / 2) ** 2
    return 2 * EARTH * np.arcsin(np.sqrt(h))


def turns(tracks):
    """Largest bank [deg] and total change of track [deg] of every clear turn."""
    found = []
    for k in tracks:
        # The track over the ground changes slowly even in a straight great circle: ignore it.
        rate = np.diff(k[:, 5]) / STEP
        bank = np.degrees(np.arctan(k[:-1, 4] * rate / G))
        busy = np.abs(bank) > 4
        for run in np.split(np.arange(len(bank)), np.flatnonzero(np.diff(busy.astype(int))) + 1):
            total = abs(math.degrees(k[run[-1] + 1, 5] - k[run[0], 5]))
            if busy[run[0]] and total > 15 and len(run) >= 3 and run[0] > 0 and run[-1] < len(bank) - 1:
                found.append((np.abs(bank[run]).max(), total))
    return np.array(found).reshape(-1, 2)


def prediction_errors(tracks, horizon):
    """Position errors [m] of constant velocity and constant turn, and if the aircraft turned."""
    steps, past = round(horizon / STEP), 3
    rows = []
    for k in tracks:
        for i in range(past, len(k) - steps, 6):  # a new start every minute
            now, later = k[i], k[i + steps]
            rate = (now[5] - k[i - past, 5]) / (past * STEP)
            errors = [
                gap(later, ahead(now, horizon, w)) for w in (0.0, rate if abs(rate) > 1e-3 else 0.0)
            ]
            straight = math.degrees(abs(later[5] - now[5])) < 5
            climbing = abs(later[3] - now[3]) > 150
            rows.append((*errors, straight, climbing, abs(now[3] + now[6] * horizon - later[3])))
    return np.array(rows)


def ahead(now, seconds, rate):
    """Predicted (lat, lon) after a great circle, or a turn at constant rate."""
    lat, lon, speed, track = now[1], now[2], now[4], now[5]
    parts = max(1, int(seconds / STEP)) if rate else 1
    for _ in range(parts):
        d, a = speed * seconds / parts / EARTH, track + rate * seconds / parts / 2
        new = math.asin(math.sin(lat) * math.cos(d) + math.cos(lat) * math.sin(d) * math.cos(a))
        lon += math.atan2(math.sin(a) * math.sin(d) * math.cos(lat), math.cos(d) - math.sin(lat) * math.sin(new))
        lat, track = new, track + rate * seconds / parts
    return lat, lon


def gap(row, point):
    other = np.array([[0, point[0], point[1]]])
    return distance(row[None, :3], other)[0]


def main():
    tracks, _ = load()
    hours = sum(k[-1, 0] - k[0, 0] for k in tracks) / 3600
    print(f"{len(tracks)} clean tracks, {hours:.0f} flight hours above 7500 m\n")

    found = turns(tracks)
    print(f"1. Turns of more than 15 degrees: {len(found)}, one every {hours / max(len(found), 1):.1f} flight hours")
    if len(found):
        p = np.percentile(found[:, 0], [10, 50, 90, 99])
        print(f"   largest bank: 10% {p[0]:.0f}, median {p[1]:.0f}, 90% {p[2]:.0f}, 99% {p[3]:.0f} degrees")
        print(f"   change of track: median {np.median(found[:, 1]):.0f} degrees")

    vz = np.concatenate([k[:, 6] for k in tracks]) / FPM
    alt = np.concatenate([k[:, 3] for k in tracks]) / FT
    print("\n2. Vertical rate [ft/min] at 10%, 50% and 90%")
    for low, high in ((29000, 33000), (33000, 37000), (37000, 41000)):
        inside = (alt > low) & (alt < high)
        for name, values in (("climb", vz[inside & (vz > 300)]), ("descent", -vz[inside & (vz < -300)])):
            if len(values) > 50:
                p = np.percentile(values, [10, 50, 90])
                print(f"   FL{low // 100}-{high // 100} {name:8s}{p[0]:6.0f}{p[1]:6.0f}{p[2]:6.0f}  ({len(values)} samples)")

    print("\n3. Error of the physics predictions [NM]: median and 95%")
    print(f"   {'ahead':>7s} {'motion':10s}{'samples':>8s}{'constant velocity':>20s}{'constant turn':>18s}")
    for horizon in HORIZONS:
        rows = prediction_errors(tracks, horizon)
        if not len(rows):
            continue
        straight = rows[:, 2] == 1
        for name, mask in (("straight", straight), ("turning", ~straight)):
            if mask.sum() > 20:
                cv, ct = (np.percentile(rows[mask, c], [50, 95]) / NM for c in (0, 1))
                print(f"   {horizon:5d} s {name:10s}{mask.sum():8d}{cv[0]:12.2f}{cv[1]:8.2f}{ct[0]:10.2f}{ct[1]:8.2f}")


if __name__ == "__main__":
    main()
