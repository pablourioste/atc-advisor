"""Fly whole real manoeuvres again with the engine, and measure how far it ends from reality.

Turns: the aircraft was straight for a minute, turned 15-90 deg at constant level, and was straight
for another minute. Level changes: 1000, 2000 or 4000 ft from level to level. Only the moment when
the pilot started is fitted (nobody recorded it). Everything else is the default autopilot and an
A320 at 64 t, although the real aircraft are of many types, so this is a test of realism and not
of one aircraft. There is no wind data: the ground speed is used as the airspeed.

Run from the project folder:  python examples/real_manoeuvres.py [number of each kind]
"""

import math
import sys

import numpy as np
from examine_session import ROOT
from real_traffic_report import load

from atc_advisor.atmosphere import speed_of_sound
from atc_advisor.engine import Clearance
from atc_advisor.point_mass import PointMassFlight
from atc_advisor.prediction.windows import STEP, to_frame
from atc_advisor.units import FT, NM

STEADY = 6  # rows: one minute
MASS = 64000.0


def find(tracks, kind, wanted, seed=0):
    """Return pieces of track with one whole manoeuvre, from a minute before to a minute after."""
    found = []
    for n in np.random.default_rng(seed).permutation(len(tracks)):
        t = tracks[n]
        turn, level = np.abs(np.gradient(t[:, 5], STEP)), np.abs(t[:, 6])
        moving = turn > math.radians(0.1) if kind == "turn" else level > 1.0
        other = level > 0.8 if kind == "turn" else turn > math.radians(0.1)
        rows = np.flatnonzero(moving)
        if not len(rows):
            continue
        for part in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            a, b = part[0] - STEADY, part[-1] + STEADY + 1
            if a < 0 or b > len(t) or other[a:b].any() or moving[a : part[0]].any() or moving[part[-1] + 1 : b].any():
                continue
            piece = t[a:b]
            if kind == "turn":
                good = math.radians(15) < abs(piece[-1, 5] - piece[0, 5]) < math.radians(90)
            else:
                change = abs(piece[-1, 3] - piece[0, 3]) / FT
                good = min(abs(change - c) for c in (1000, 2000, 4000)) < 60
            if good and 8800 < piece[:, 3].min() and piece[:, 3].max() < 11600:
                found.append(piece)
                break
        if len(found) == wanted:
            break
    return found


def fly_again(piece, kind, start, code="A320", mass=MASS, machs=(0.74, 0.80)):
    """The engine from the first row, with the order given after `start` seconds. (rows, 3)"""
    z, v = piece[0, 3], piece[0, 4]
    mach = min(max(v / speed_of_sound(z), machs[0]), machs[1])
    flight = PointMassFlight.cruising("A", 0.0, 0.0, z, mach, 0.0, mass, code)
    scale = v / flight.state.speed  # wind along the track, as seen in the ground speed
    order = Clearance(heading=piece[-1, 5] - piece[0, 5]) if kind == "turn" else Clearance(altitude=piece[-1, 3])
    path, given = [], False
    for k in range(int((len(piece) - 1) * STEP / 5) + 1):
        if not given and k * 5 >= start:
            flight, given = flight.clear(order), True
        s = flight.state
        path.append((s.y * scale, s.x * scale, s.altitude))  # forward, right
        flight = flight.advance(5.0)
    return np.array(path)[:: int(STEP / 5)]


def compare(piece, kind, **aircraft):
    x, y = to_frame(piece[:, 1], piece[:, 2], piece[0])
    real = np.column_stack([x, y, piece[:, 3]])
    axes = [0, 1] if kind == "turn" else [2]
    best = None
    for start in range(20, 75, 5):
        try:
            path = fly_again(piece, kind, start, **aircraft)
        except ValueError:
            return None
        error = np.linalg.norm((path - real)[:, axes], axis=1)
        if best is None or error.mean() < best[0].mean():
            best = error, path, real
    return best


def main(wanted=150):
    files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    tracks, _ = load(files[-1:])
    for kind, unit, name in (("turn", NM, "NM"), ("level", FT, "ft")):
        done = [r for piece in find(tracks, kind, wanted) if (r := compare(piece, kind))]
        worst = np.array([e.max() for e, _, _ in done]) / unit
        print(f"{len(done)} whole real manoeuvres, {kind}. Largest error along each one [{name}]:")
        print("  half of them below {:.2f}, 9 of 10 below {:.2f}, the worst {:.2f}".format(
            np.median(worst), np.quantile(worst, 0.9), worst.max()))
        if kind == "level":
            for up in (True, False):
                pick = [(p, r) for _, p, r in done if (r[-1, 2] > r[0, 2]) == up]
                seconds = [[STEP * (np.abs(q[:, 2] - q[-1, 2]) > 0.05 * abs(q[-1, 2] - q[0, 2])).sum()
                            - STEP * (np.abs(q[:, 2] - q[0, 2]) < 0.05 * abs(q[-1, 2] - q[0, 2])).sum() for q in pair] for pair in pick]
                a, b = np.median(np.array(seconds), axis=0)
                print(f"  {'climb' if up else 'descent'} ({len(pick)}): the engine takes {a:.0f} s, reality {b:.0f} s (medians)")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
