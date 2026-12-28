"""Would the proposals have solved real conflicts? The network and the resolver together, with shifted traffic.

Recorded traffic cannot answer it: somebody already separated those aircraft. In shifted traffic (shifted_traffic.py)
nobody did, and we know the path that every aircraft really flew. For each group of red alerts:

1. The resolver makes its best plan, with what the network expected.
2. Each aircraft with an order flies its REAL path, plus the difference that the order makes in the model. With a
   new level, it goes to that level and stays there (`really_flown`).
3. Everybody else flies its real path. Is separation lost in the next 5 minutes, or not?

So the plan has to survive the errors of the network, not only its own expectations. It is still an estimate: the
effect of the order comes from a model, the weights are assumed, and only 5 minutes can be judged.

Use a day that is not kept for an exam. Run from the project folder:
    python examples/join_report.py <file with the answers of the network> <winds .csv.gz> <traffic .csv.gz, for the types> [problems]
"""

import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from alerts_report import real_losses
from shifted_traffic import key_of, shifted_tasks

from atc_advisor.alerts import RED, _plane, find_alerts
from atc_advisor.joined import MINIMA, SETTINGS, problem_of, propose
from atc_advisor.optimization.resolver import fly
from atc_advisor.prediction.windows import EARTH, STEP
from atc_advisor.prediction.wind import from_table
from atc_advisor.units import NM

ROWS = 31  # 5 minutes
PILOTS = (15.0, 45.0)  # seconds until the aircraft starts to move
JOIN = 60.0  # s (assumed)


def solve(task):
    """One group of red alerts. Return a dictionary with what was proposed and what would have happened."""
    problem, before, paths, ids, settings = task
    began = time.perf_counter()
    advice = propose(problem, settings)
    result = {"seconds": time.perf_counter() - began, "movers": len(problem.movers), "others": len(problem.airspace.flights),
              "start": min(before.values()) if before else None, "pairs": len(before)}  # fmt: skip
    plan = advice.plans[0] if advice.plans else advice.least_bad
    quick = advice.plans and advice.plans[0].needs_quick_pilots
    result["plan"] = "none" if plan is None else "not safe" if not advice.plans else "quick pilots" if quick else "safe"
    if plan is None:
        return result
    result["holds"], result["cost"] = plan.holds, plan.cost
    result["text"] = "; ".join(m.text for m in plan.manoeuvres.values())
    result["kinds"] = [m.kind for m in plan.manoeuvres.values()]
    for delay in PILOTS:
        flown = paths.copy()
        for name, manoeuvre in plan.manoeuvres.items():
            flight, s = problem.airspace.flights[name], SETTINGS
            nominal = fly(flight, None, None, s.horizon, 1.0, 0.0)
            moved = fly(flight, manoeuvre, tuple(nominal[round(s.look_ahead)]), s.horizon, 1.0, delay)
            n, every = ids.index(name), slice(None, None, int(STEP))
            level = manoeuvre.clearance.altitude is not None
            flown[n] = really_flown(paths[n], nominal[every][:ROWS], moved[every][:ROWS], level, delay)
        after = real_losses(flown, ids, MINIMA)
        result[delay] = [start for pair, start in after.items() if pair & problem.movers and before.get(pair) != 0]
    return result


def really_flown(path, nominal, moved, new_level, delay):
    """What an aircraft would have flown with the order: latitude, longitude, altitude, one row every STEP seconds.

    To the sides, its real path plus the difference that the order makes in the model. The altitude cannot be added like
    that: "stop at FL360" ends at FL360, also if that day the aircraft descended faster than the model. So with a
    new level it is the one of the model, and the difference when the pilot reacts disappears in JOIN seconds.
    """
    lat, lon, height = path.T
    change = moved - nominal
    if new_level:
        seconds = STEP * np.arange(len(path))
        then = np.interp(delay, seconds, height - moved[:, 2])
        rest = moved[:, 2] + then * np.clip(1 - (seconds - delay) / JOIN, 0, 1)
        height = np.where(seconds <= delay, height, rest)
    else:
        height = height + change[:, 2]
    return np.column_stack([lat + change[:, 1] / EARTH, lon + change[:, 0] / (EARTH * np.cos(lat)), height])


def problems(answers, winds, types, most, margins=None, settings=SETTINGS, seed=0):
    """`margins` are the ones of 95 % of the same windows. Without them the resolver believes the network."""
    windows, answer, tracks, names, times = answers
    if margins is not None:
        answer = answer[0], np.concatenate([answer[1], margins], axis=2)
    memory, tasks = from_table(winds), []
    for now, guesses, paths, ids, moves in shifted_tasks(windows, {"99": answer}, tracks, names, times, repeat=1):
        move, (guess, both) = dict(zip(ids, moves)), guesses["99"]
        margin, usual = both[..., :2], both[..., 2:] if margins is not None else None
        alerts = [a for a in find_alerts(now, guess, margin, MINIMA) if a.level == RED and a.start > 0 and move[a.a] != move[a.b]]
        blowing = memory.at(now.now[:, 0], now.now[:, 1], now.now[:, 2], now.altitude)
        wind = {n: w for n, w in zip(now.group, blowing) if np.isfinite(w).all()}
        truth, done = real_losses(paths, ids, MINIMA), set()
        for alert in alerts:
            if {alert.a, alert.b} & done:
                continue
            problem = problem_of(alert, alerts, now, guess, types, wind, usual)
            done |= problem.movers
            some = [n for n, i in enumerate(ids) if i in problem.airspace.flights]
            here = [str(ids[n]) for n in some]
            before = {frozenset(map(str, p)): t for p, t in truth.items() if p & problem.movers and p <= set(here)}
            tasks.append((problem, before, paths[some], here, settings))
    order = np.random.default_rng(seed).permutation(len(tasks))
    print(f"{len(tasks)} groups of red alerts, {min(most, len(tasks))} of them tried")
    return [tasks[n] for n in order[:most]]


def report(results):
    def share(some, delay):
        return f"{sum(not r.get(delay, [1]) for r in some)} of {len(some)}"

    print("Median time to answer {:.1f} s, slowest {:.1f} s".format(*np.quantile([r["seconds"] for r in results], [0.5, 1.0])))
    print("Aircraft around: median {:.0f}, most {:.0f}".format(*np.quantile([r["others"] for r in results], [0.5, 1.0])))
    real = [r for r in results if any(True for _ in range(r["pairs"])) and r["start"]]
    print("\nConflicts that really happen if nobody acts, by the time left:")
    for key in ("0-60 s", "60-120 s", "120-300 s"):
        some = [r for r in real if key_of(r["start"]) == key]
        if some:
            print(f"  {key}: solved {share(some, PILOTS[0])} with quick pilots, {share(some, PILOTS[1])} with slow ones"
                  f" | plans: {dict(Counter(r['plan'] for r in some))}")  # fmt: skip
    false = [r for r in results if not r["pairs"]]
    created = [r for r in false if any(r.get(d) for d in PILOTS)]
    print(f"\nAlerts where nothing would have happened: {len(false)}. The plan creates a loss in {len(created)} of them")
    print("Mean cost of a plan {:.0f} s. Part of the margins that it can take:".format(np.mean([r["cost"] for r in results if "cost" in r])),
          dict(sorted(Counter(str(r["holds"]) for r in results if r["plan"] == "safe").items())))
    print("Orders:", dict(Counter(k for r in results for k in r.get("kinds", []))))


def main(answers, winds, types, most=60, margins=None):
    with open(answers, "rb") as file:  # our own file
        answers = pickle.load(file)
    kinds = pd.read_csv(types, usecols=["id", "type"], dtype=str, keep_default_na=False).drop_duplicates("id")
    tasks = problems(answers, pd.read_csv(winds), dict(zip(kinds["id"], kinds["type"])), int(most), margins)
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(solve, tasks))
    report(results)
    return results


if __name__ == "__main__":
    main(*sys.argv[1:])
