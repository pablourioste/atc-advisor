"""Train the network that chooses among the paths of the others, and save it for 95 and 99 %.

The examples of each hour (at most 40,000) and their paths are kept in data/chooser/, because looking for the
paths takes 6 minutes for each hour. The book never has the day of the example, nor the days in KEPT: those
are for the exam (examples/final_exam.py), and this program refuses to open them.

Run from the project folder:
    python examples/train_chooser.py <days, with commas> [name of the files] [hidden units] [epochs] [day to judge]
"""

import gc
import sys
import time

import numpy as np
import torch
from examine_session import ROOT
from import_wind import load_winds
from real_traffic_report import load
from route_book_report import FOLDER, book_of, flight_numbers, routes
from train_predictor import motions, paired_gain

from atc_advisor.prediction.chooser import fit_choosers, gaps_of
from atc_advisor.prediction.feed import bad_feed
from atc_advisor.prediction.predictor import all_paths
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.uncertainty import errors
from atc_advisor.prediction.windows import Windows, cut, tuned_physics
from atc_advisor.units import NM

KEPT = ("20260916", "20260917")  # never used for anything but the exam
HOURS = ("04", "12", "20")
MOST = 40_000  # examples of each hour
TOGETHER = 900_000  # examples that fit in memory: with more days, fewer of each hour
BAD = 0.05  # share of an hour with wrong clocks that is enough not to learn from it, as in the exam
CACHE = ROOT / "data" / "chooser"


def examples_of(days):
    """Return the windows and the gaps of their paths, from the cache if they are there."""
    book, windows, gaps = None, [], []
    CACHE.mkdir(exist_ok=True)
    most = min(MOST, TOGETHER // (len(days) * len(HOURS)))
    for day in days:
        for hour in HOURS:
            file = CACHE / f"{day}_{hour}.npz"
            if not (FOLDER / f"traffic_{day}_{hour}.csv.gz").exists():
                continue
            if not file.exists():
                if book is None:
                    known = sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
                    book, used = book_of([d for d in known if d not in KEPT], "")
                    print(f"book of {used}", flush=True)
                _prepare(day, hour, book, file)
            saved = np.load(file)
            some = Windows(**{k: saved[k] for k in saved.files if k != "gaps"})
            if bad_feed(some).mean() > BAD:
                print(f"{day} {hour} UTC: wrong clocks, not used", flush=True)
                continue
            pick = np.sort(np.random.default_rng(2).permutation(len(some))[:most])
            windows.append(some.pick(pick))
            gaps.append(saved["gaps"][pick])
    del book
    gc.collect()
    together = Windows(**{k: np.concatenate([vars(w)[k] for w in windows]) for k in vars(windows[0])})
    return together, np.concatenate(gaps)


def _prepare(day, hour, book, file):
    tracks, names = load([FOLDER / f"traffic_{day}_{hour}.csv.gz"])
    windows = cut(tracks, names, every=12)
    pick = np.random.default_rng(1).choice(len(windows), min(MOST, len(windows)), replace=False)
    windows = windows.pick(np.sort(pick))
    windows.number = flight_numbers(windows.group, routes(day), windows.now[:, 0])
    gaps = gaps_of(windows, all_paths(windows, book, RouteMemory(tracks, names)))
    text = {k: v.astype(str) if k in ("group", "number") else v for k, v in vars(windows).items()}
    np.savez(file, **text, gaps=gaps)
    print(f"{day} {hour} UTC: {len(windows)} examples", flush=True)


def main(days, name="chooser", hidden=128, epochs=15, judge=None):
    days = days.split(",")
    assert not set(days) & set(KEPT) and judge not in KEPT, "these days are for the exam"
    assert judge not in days
    windows, gaps = examples_of(days)
    print(f"{len(windows)} examples of {len(np.unique(windows.group))} aircraft, {days}", flush=True)
    began = time.perf_counter()
    fitted = fit_choosers(windows, gaps, hidden=int(hidden), epochs=int(epochs), wind=load_winds(days, HOURS),
                          tell=lambda n, v: print(f"  {n}: {v:.4f}, {time.perf_counter() - began:.0f} s", flush=True))  # fmt: skip
    for level, predictor in fitted.items():
        torch.save(predictor, ROOT / "outputs" / f"{name}_{level * 100:.0f}.pt")
    print(f"Saved {name}_95.pt and {name}_99.pt", flush=True)
    if judge:
        del windows, gaps
        windows, gaps = examples_of([judge])
        for name, wind in (("Without wind", None), ("With wind", load_winds([judge], HOURS))):
            print(f"\n{name}. Day {judge}")
            report({k: p.remember(None, None, wind) for k, p in fitted.items()}, windows, gaps)


def report(fitted, windows, gaps):
    """Not an exam: these days have been used to choose the network."""
    from atc_advisor.prediction.model import start_from

    paths = [start_from(windows, True)[:, None, :, :2] + 1000 * gaps.astype(np.float32)]
    guess, _ = fitted[0.95].with_paths(windows, paths)
    print("Gain over tuned physics: {:.1f}% [{:.1f}, {:.1f}]".format(*paired_gain(windows, guess, tuned_physics(windows, 15, 120))))
    for level, predictor in fitted.items():
        guess, margins = predictor.with_paths(windows, paths)
        error = errors(guess, windows)
        print(f"margins of {level:.0%}: inside {np.round((error <= margins).mean(axis=0).T, 3).tolist()}")
        print(f"  mean size at 2 and 5 min: {margins[:, 1, 0].mean() / NM:.2f} and {margins[:, 4, 0].mean() / NM:.2f} NM")
    for kind, mask in motions(windows).items():
        e = error[mask, 4, 0] / NM
        print(f"  {kind}: mean {e.mean():.2f} NM and median {np.median(e):.2f} NM at 5 min")


if __name__ == "__main__":
    main(*sys.argv[1:])
