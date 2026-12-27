"""The exam that the saved networks must pass before they are joined to the resolver.

The limits were written before looking at any of the exam days, and nothing is trained here. The days
must be new: not used to train, to choose anything or to find a mistake. A day that has been used to
correct something is no longer an exam.

Run from the project folder:  python examples/final_exam.py <day> <hours, with commas> [minutes between instants]
"""

import hashlib
import sys

import numpy as np
import torch
from alerts_report import count_all, positions
from examine_session import ROOT
from real_traffic_report import load
from route_book_report import FOLDER, book_of, flight_numbers, routes
from train_predictor import motions, paired_gain

from atc_advisor.alerts import RED, YELLOW
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.uncertainty import errors
from atc_advisor.prediction.windows import HORIZONS, constant_velocity, cut, tuned_physics
from atc_advisor.units import NM

GAIN = 15.0  # % over tuned physics, at the low end of its interval
INSIDE = {"95": (0.94, 0.97), "99": (0.985, 1.0)}  # share of the errors inside the margins, at each horizon
FALSE_RED = 1.0  # per 1000 aircraft, with the real minima (5 NM)
WARNED = 0.98  # of the approaches below 10 NM, with 2 minutes or less left, margins of 99 %
TUNED = (15, 120)  # s that a turn and a climb go on, for the physics to beat: `tune_physics` on 10 December, 16 h


def main(day, hours, every=5):
    days = sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
    book, used = book_of([d for d in days if d < day], day)
    predictors = {}
    for level in ("95", "99"):
        file = ROOT / "outputs" / f"predictor_{level}.pt"
        print(f"{file.name}: {hashlib.sha256(file.read_bytes()).hexdigest()[:12]}")
        predictors[level] = torch.load(file, weights_only=False)
    print(f"Exam {day}, book of {used}", flush=True)
    today, total, aircraft, parts = routes(day), {}, 0, []
    for hour in hours.split(","):
        tracks, names = load([FOLDER / f"traffic_{day}_{hour}.csv.gz"])
        windows = cut(tracks, names, every=1)
        times = np.unique(windows.now[:, 0])
        times = times[(times % (60 * every) == 0) & (times >= times[0] + 600)]
        windows = windows.pick(np.isin(windows.now[:, 0], times))
        windows.number = flight_numbers(windows.group, today, windows.now[:, 0])
        memory = RouteMemory(tracks, names)
        answers = {k: p.remember(memory, book)(windows) for k, p in predictors.items()}
        physics = constant_velocity(windows), np.zeros((len(windows), len(HORIZONS), 2))
        tasks = []
        for t in times:
            here = windows.now[:, 0] == t
            now = windows.pick(here)
            guesses = {k: (g[here], m[here]) for k, (g, m) in (answers | {"physics": physics}).items()}
            tasks.append((now, guesses, *positions(tracks, names, t, set(now.group))))
        for key, n in count_all(tasks, 5).items():
            total[key] = total.get(key, 0) + n
        aircraft += len(windows)
        parts.append((windows, answers))
        print(f"{hour} UTC: {len(times)} instants, {len(windows)} examples", flush=True)
    verdict(parts, total, aircraft)


def verdict(parts, total, aircraft):
    results = []

    def judge(name, value, good):
        results.append(good)
        print(f"{'PASS' if good else 'FAIL'}  {name}: {value}")

    print()
    gains = []
    for windows, answers in parts:
        gains.append(paired_gain(windows, answers["95"][0], tuned_physics(windows, *TUNED)))
    judge(f"gain over tuned physics, low end >= {GAIN}%", ", ".join(f"{g:.1f} [{a:.1f}, {b:.1f}]" for g, a, b, _ in gains),
          all(g[1] >= GAIN for g in gains))  # fmt: skip
    for level, (low, high) in INSIDE.items():
        inside = np.concatenate([errors(answers[level][0], w) <= answers[level][1] for w, answers in parts]).mean(axis=0)
        for c, name in enumerate(("horizontal", "vertical")):
            judge(f"{level} % margin, {name}, between {low} and {high}", np.round(inside[:, c], 3), bool(((inside[:, c] >= low) & (inside[:, c] <= high)).all()))
    false = {m: 1000 * total.get((5, m, "false", RED), 0) / aircraft for m in ("99", "physics")}
    judge(f"false red per 1000 aircraft <= {FALSE_RED}", f"{false['99']:.2f} (physics {false['physics']:.2f})", false["99"] <= FALSE_RED)
    soon = ("0-60 s", "60-120 s")

    def warned(limit, method, keys):
        real, *found = (sum(total.get((limit, method, k, w), 0) for k in keys) for w in ("real", RED, YELLOW))
        return real, sum(found), found[0]

    real, found, red = warned(10, "99", soon)
    judge(f"approaches below 10 NM warned with 2 min or less >= {WARNED:.0%}", f"{found} of {real}, {red} in red", found >= WARNED * real)

    print("\nOnly to know, without a limit:")
    print("  real losses of 5 NM:", *(f"{k}: {warned(5, '99', [k])[1]} of {warned(5, '99', [k])[0]} warned;" for k in (*soon, "120-300 s")))
    print("  below 10 NM, 2 to 5 min before: {1} of {0} warned, {2} in red".format(*warned(10, "99", ["120-300 s"])))
    for level in INSIDE:
        print(f"  false yellow per 1000 aircraft, margins of {level} %: {1000 * total.get((5, level, 'false', YELLOW), 0) / aircraft:.1f}")
    windows, answers = parts[0]
    for name, mask in motions(windows).items():
        error = errors(answers["95"][0], windows)[mask, -1, 0] / NM
        print(f"  {name}: mean {error.mean():.2f} NM and median {np.median(error):.2f} NM at 5 min")
    print("\nREADY to be joined" if all(results) else "\nNOT READY")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
