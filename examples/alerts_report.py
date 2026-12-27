"""How good are the red and yellow alerts with real traffic?

The networks are trained outside the region (or the recording) used for the test. Truth is the
recorded path every 10 s. Real losses of 5 NM are very rare, so 10 NM is also tested as "danger".

"network" only looks at the last minute of each aircraft. "whole" also uses the aircraft that passed
earlier by the same place. 95 and 99 are the sizes of the margins: smaller ones give fewer false
alerts and miss more real ones.

Run from the project folder:
    python examples/alerts_report.py [minutes between instants] [processes]
    python examples/alerts_report.py <minutes> <processes> <test> <train> ...    choose the files, inside
        data/adsblol (* is allowed), and compare without and with the routes of other days
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from examine_session import ROOT
from real_traffic_report import load

from atc_advisor.alerts import RED, YELLOW, _plane, find_alerts
from atc_advisor.conflict import time_to_conflict
from atc_advisor.prediction.model import predict
from atc_advisor.prediction.predictor import fit_predictor
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import HORIZONS, STEP, constant_velocity, cut
from atc_advisor.rules import Minima
from atc_advisor.units import FT, NM

LOOK = 300  # s
WEST = math.radians(-100)


KEYS = ("0-60 s", "60-120 s", "120-300 s")


def positions(tracks, names, time, known):
    """The real path of the `known` aircraft for the next LOOK seconds: (rows, ids)."""
    rows, ids = [], []
    for track, name in zip(tracks, names):
        i = round((time - track[0, 0]) / STEP)
        if name in known and i >= 0 and i + LOOK / STEP < len(track):
            rows.append(track[i : i + int(LOOK / STEP) + 1, 1:4])
            ids.append(name)
    return np.array(rows), ids


def real_losses(rows, ids, minima):
    """{pair: seconds until separation is really lost}."""
    losses, zero = {}, np.zeros(3)
    for i in range(len(rows) - 1):
        x, y = _plane(rows[i:, :, 0], rows[i:, :, 1], rows[i, 0, 0], rows[i, 0, 1])
        path = np.stack([x, y, rows[i:, :, 2]], axis=-1)
        gap = path[1:] - path[0]
        near = np.linalg.norm(gap[:, :, :2], axis=2).min(axis=1) < minima.horizontal + 5000
        for j in np.flatnonzero(near):
            for k in range(gap.shape[1] - 1):
                start = time_to_conflict(
                    zero, zero, gap[j, k], (gap[j, k + 1] - gap[j, k]) / STEP, STEP, minima.horizontal, minima.vertical
                )
                if start is not None:
                    losses[frozenset((ids[i], ids[i + 1 + j]))] = k * STEP + start
                    break
    return losses


def one_instant(task):
    """Count, for each limit and method, what was found and what was false."""
    now, guesses, rows, ids = task
    count = {}
    for limit in LIMITS:
        # 100 ft of tolerance: ADS-B altitude comes in steps of 25 ft for each aircraft.
        minima = Minima(limit * NM, 900 * FT)
        truth = real_losses(rows, ids, minima)
        for method, (guess, margin) in guesses.items():
            alerts = {frozenset((a.a, a.b)): a.level for a in find_alerts(now, guess, margin, minima)}
            for pair, start in truth.items():
                if start == 0:  # already lost: nothing to predict
                    continue
                key = KEYS[0] if start <= 60 else KEYS[1] if start <= 120 else KEYS[2]
                for what in ("real", *([alerts[pair]] if pair in alerts else [])):
                    count[limit, method, key, what] = count.get((limit, method, key, what), 0) + 1
            for pair, level in alerts.items():
                if pair not in truth:
                    count[limit, method, "false", level] = count.get((limit, method, "false", level), 0) + 1
    return count


LIMITS = (5, 10)


def compare_book(every, processes, test, *train):
    from route_book_report import FOLDER, book_of, flight_numbers, routes

    files = [f for pattern in train for f in sorted(FOLDER.glob(pattern))]
    old_tracks, old_names = load(files)
    tracks, names = load([FOLDER / test])
    # Nobody that the networks have seen, but everybody that passed earlier.
    memory, windows = RouteMemory(tracks, names), cut(old_tracks, old_names, every=9)
    learned, exam = RouteMemory(old_tracks, old_names), test.split("_")[1]
    windows.number = np.full(len(windows), "", "U8")
    for date in {f.name.split("_")[1] for f in files}:
        table = routes(date)
        mine = np.isin(windows.now[:, 0] // 86400, table["time"].iloc[:1] // 86400)
        windows.number[mine] = flight_numbers(windows.group[mine], table, windows.now[mine, 0])
    days = sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
    book, _ = book_of(days, exam)
    methods = {
        f"{name} {level * 100:.0f}": fit_predictor(windows, learned, level, intent=True, book=some)
        for name, some in (("today", None), ("+ other days", book))
        for level in (0.95, 0.99)
    }
    book, used = book_of([d for d in days if d < exam], exam)
    print(f"The book has {used}", flush=True)
    methods = {m: p.remember(memory, book if p.habits else None) for m, p in methods.items()}
    now = cut(tracks, names, every=1)
    times = np.unique(now.now[:, 0])
    times = times[(times % (60 * every) == 0) & (times >= times[0] + 600)]
    now = now.pick(np.isin(now.now[:, 0], times))
    now.number = flight_numbers(now.group, routes(exam), now.now[:, 0])
    tasks, aircraft = [], 0
    for time in times:
        here = now.pick(now.now[:, 0] == time)
        guesses = {"physics": (constant_velocity(here), np.zeros((len(here), len(HORIZONS), 2)))}
        tasks.append((here, guesses | {m: p(here) for m, p in methods.items()}, *positions(tracks, names, time, set(here.group))))
        aircraft += len(here)
    print(f"Test on {test}: {len(times)} instants, {aircraft / len(times):.0f} aircraft in each one", flush=True)
    report(count_all(tasks, processes), ("physics", *methods), aircraft)


def count_all(tasks, processes):
    total = {}
    with ProcessPoolExecutor(processes) as pool:
        for count in pool.map(one_instant, tasks):
            for key, n in count.items():
                total[key] = total.get(key, 0) + n
    return total


def main(every=5, processes=12):
    files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    if len(files) > 1:  # train with the older recordings, test with the newest
        old_tracks, old_names = load(files[:-1])
        tracks, names = load(files[-1:])
    else:
        everything, all_names = load(files)
        west = {n for k, n in zip(everything, all_names) if k[0, 2] < WEST}
        inside = [n in west for n in all_names]
        old_tracks, old_names = zip(*[(k, n) for k, n, i in zip(everything, all_names, inside) if not i])
        tracks, names = zip(*[(k, n) for k, n, i in zip(everything, all_names, inside) if i])
    memory = RouteMemory([*old_tracks, *tracks], [*old_names, *names])
    windows = cut(old_tracks, old_names, every=6)
    normal, strict = (fit_predictor(windows, memory, level) for level in (0.95, 0.99))  # same network

    test = cut(tracks, names, every=1)
    times = np.unique(test.now[:, 0])
    # Leave the first ten minutes (less in a short recording): before that few have passed earlier.
    skip = min(600, (times[-1] - times[0]) / 3) if len(files) > 1 else 0
    times = times[(times % (60 * every) == 0) & (times >= times[0] + skip)]
    tasks, aircraft = [], []
    for time in times:
        now = test.pick(test.now[:, 0] == time)
        network = predict(normal.model, now)
        guesses = {
            "physics": (constant_velocity(now), np.zeros((*network.shape[:2], 2))),
            "network 95": (network, normal.base(now)),
            "network 99": (network, strict.base(now)),
            "whole 95": normal(now),
            "whole 99": strict(now),
        }
        tasks.append((now, guesses, *positions(tracks, names, time, set(now.group))))
        aircraft.append(len(now))
    print(f"Test on {files[-1].name}: {len(times)} instants, {np.mean(aircraft):.0f} aircraft in each one")
    methods = ("physics", "network 95", "network 99", "whole 95", "whole 99")
    report(count_all(tasks, processes), methods, sum(aircraft))


def report(total, methods, aircraft):
    for limit in LIMITS:
        print(f"\nDanger = {limit} NM. Found of the real ones, by the time that was left")
        for method in methods:
            line = f"  {method:14s}"
            for key in KEYS:
                real, red, yellow = (total.get((limit, method, key, w), 0) for w in ("real", RED, YELLOW))
                if real:
                    line += f" | {key}: {real} real, red {red / real:4.0%}, red+yellow {(red + yellow) / real:4.0%}"
            false = [1000 * total.get((limit, method, "false", w), 0) / aircraft for w in (RED, YELLOW)]
            print(line + f" | false per 1000 aircraft: red {false[0]:.1f}, yellow {false[1]:.1f}")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        compare_book(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
    else:
        main(*map(int, sys.argv[1:]))
