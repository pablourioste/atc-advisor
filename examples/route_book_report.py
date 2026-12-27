"""Do the routes of other days help to predict the turns that have not started?

Both predictors have the same network and the same margins. One of them also has a `RouteBook`. The
book never has the day that is predicted, neither in the training nor in the exam.

Files of examples/import_adsblol.py and examples/import_routes.py. Run from the project folder:
    python examples/route_book_report.py <test day> <hour> <train day> <hour> [days of the book, with commas]
"""

import sys
import time

import numpy as np
import pandas as pd
from examine_session import ROOT
from real_traffic_report import load
from train_predictor import motions, paired_gain

from atc_advisor.prediction.model import predict
from atc_advisor.prediction.predictor import fit_predictor
from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import HORIZONS, cut, tune_physics, tuned_physics
from atc_advisor.units import NM

FOLDER = ROOT / "data" / "adsblol"


def routes(day):
    return pd.read_csv(FOLDER / f"routes_{day}.csv.gz", dtype={"flight": str, "id": str}, keep_default_na=False)


def flight_numbers(names, table, times):
    """The number that each aircraft was sending at that moment, or ""."""
    names = np.asarray(names).astype(str)
    wanted = table[table["id"].isin(np.unique(names))]
    ask = pd.DataFrame({"id": names, "time": np.broadcast_to(times, len(names)).astype(float), "n": range(len(names))})
    found = pd.merge_asof(ask.sort_values("time"), wanted.sort_values("time")[["time", "id", "flight"]], on="time", by="id", tolerance=120)
    return found.sort_values("n")["flight"].fillna("").to_numpy(str)


def book_of(days, never):
    days = [d for d in days if d != never]
    return RouteBook(routes(d) for d in days), days


def main(test_day, test_hour, train_day, train_hour, days=""):
    days = days.split(",") if days else sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
    old_tracks, old_names = load([FOLDER / f"traffic_{train_day}_{train_hour}.csv.gz"])
    old = cut(old_tracks, old_names, every=9)
    old.number = flight_numbers(old.group, routes(train_day), old.now[:, 0])
    memory = RouteMemory(old_tracks, old_names)
    # The test day stays out of this book too: nothing of the exam is seen before.
    book, used = book_of([d for d in days if d != test_day], train_day)
    print(f"Train {train_day} {train_hour} h, book of {used}", flush=True)
    began = time.perf_counter()
    plain = fit_predictor(old, memory, intent=True)
    print(f"Without the book: {time.perf_counter() - began:.0f} s", flush=True)
    began = time.perf_counter()
    whole = fit_predictor(old, memory, intent=True, book=book)
    print(f"With the book: {time.perf_counter() - began:.0f} s", flush=True)
    del book

    tracks, names = load([FOLDER / f"traffic_{test_day}_{test_hour}.csv.gz"])
    new = cut(tracks, names, every=12)
    new = new.pick(~np.isin(new.group, np.unique(old.group)))
    new.number = flight_numbers(new.group, routes(test_day), new.now[:, 0])
    memory = RouteMemory(tracks, names)
    book, used = book_of([d for d in days if d < test_day], test_day)
    print(f"\nTest {test_day} {test_hour} h: {len(np.unique(new.group))} unseen aircraft, book of {used}")
    physics = tuned_physics(new, *tune_physics(old))
    answers = {"network": (predict(plain.model, new), plain.base(new)), "today": plain.remember(memory)(new),
               "today+book": whole.remember(memory, book)(new)}  # fmt: skip
    for name, (guess, _) in answers.items():
        print("{:11s} over tuned physics: {:+.1f}% [{:+.1f}, {:+.1f}]".format(name, *paired_gain(new, guess, physics)))
    print("The book over today: {:+.1f}% [{:+.1f}, {:+.1f}]".format(*paired_gain(new, answers["today+book"][0], answers["today"][0])))
    print("\nHorizontal: mean and median error [NM] | inside the 95 % margin, and its median size [NM]")
    for name, mask in motions(new).items():
        for h in (120, 300):
            n, line = HORIZONS.index(h), f"{name:24s}{mask.mean():4.0%}{h:5d} s"
            for guess, margin in answers.values():
                error = np.linalg.norm((guess - new.future)[mask, n, :2], axis=1)
                line += f" | {error.mean() / NM:5.2f} {np.median(error) / NM:5.2f}  {(error <= margin[mask, n, 0]).mean():4.0%} {np.median(margin[mask, n, 0]) / NM:5.1f}"
            print(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
