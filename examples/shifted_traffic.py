"""Real flights moved in time, to have conflicts that no controller has solved.

In recorded traffic almost nobody loses separation, because somebody separated them. So an alert that was
right looks false, and there is nothing to find. The FAA and NASA move every flight by a different time:
    Paglione, Oaks and Ryan, "Methodology for evaluating and regression testing a conflict probe"
    Bilimoria, Paglione and Lee, "Performance analysis of a conflict probe utilizing only state vector
    information", ICAS 2004
Every aircraft keeps its real path and its own prediction, made with what was known at its own time. Only the
pairs are new. Pairs moved by the same time are left out: they did meet, and somebody separated them.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from alerts_report import KEYS, LOOK, STEP, real_losses

from atc_advisor.alerts import RED, find_alerts
from atc_advisor.rules import Minima
from atc_advisor.units import FT, NM

MINIMA = Minima(5 * NM, 900 * FT)  # 100 ft of tolerance, like alerts_report.py


def key_of(seconds):
    return KEYS[0] if seconds <= 60 else KEYS[1] if seconds <= 120 else KEYS[2]


def shifted_tasks(windows, guesses, tracks, names, times, repeat=2, seed=0):
    """One task for each invented instant. `guesses`: {method: (prediction, margins)} of all the windows."""
    at = {(n, t): i for i, (n, t) in enumerate(zip(windows.group, windows.now[:, 0]))}
    pieces, rng, tasks = {}, np.random.default_rng(seed), []
    for track, name in zip(tracks, names):
        pieces.setdefault(name, []).append(track)

    def path(name, time):
        for track in pieces[name]:
            i = round((time - track[0, 0]) / STEP)
            if i >= 0 and i + LOOK / STEP < len(track):
                return track[i : i + int(LOOK / STEP) + 1, 1:4]

    everybody = sorted(set(windows.group))
    for _ in range(repeat):
        move = {n: int(rng.integers(len(times))) for n in everybody}
        for i in range(len(times)):
            here = [(n, times[(i + k) % len(times)]) for n, k in move.items()]
            here = [(n, t, path(n, t)) for n, t in here if (n, t) in at]
            here = [h for h in here if h[2] is not None]
            rows = np.array([at[n, t] for n, t, _ in here])
            some = {m: (g[rows], margin[rows]) for m, (g, margin) in guesses.items()}
            ids = [n for n, _, _ in here]
            tasks.append((windows.pick(rows), some, np.array([p for _, _, p in here]), ids, [move[n] for n in ids]))
    return tasks


def one_shifted(task):
    """Count real conflicts and how they were found, and the red alerts that were right and wrong."""
    now, guesses, paths, ids, moves = task
    move, count = dict(zip(ids, moves)), {}

    def add(*key):
        count[key] = count.get(key, 0) + 1

    truth = {p: s for p, s in real_losses(paths, ids, MINIMA).items() if len({move[n] for n in p}) == 2}
    for method, (guess, margin) in guesses.items():
        alerts = {frozenset((a.a, a.b)): a for a in find_alerts(now, guess, margin, MINIMA)}
        for pair, start in truth.items():
            if start > 0:  # not already lost
                add(method, key_of(start), "real")
                if pair in alerts:
                    add(method, key_of(start), alerts[pair].level)
        for pair, alert in alerts.items():
            if alert.level == RED and len({move[n] for n in pair}) == 2 and truth.get(pair) != 0:
                add(method, key_of(alert.start), "right" if pair in truth else "wrong")
    return count


def count_shifted(tasks, processes=5):
    total = {}
    with ProcessPoolExecutor(processes) as pool:
        for count in pool.map(one_shifted, tasks):
            for key, n in count.items():
                total[key] = total.get(key, 0) + n
    return total
