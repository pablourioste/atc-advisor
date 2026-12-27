"""Train the whole predictor with the recordings of both sources and save it for the next programs.

Only adsb.lol has the altitude selected by the pilot and the flight number. OpenSky teaches what to
do without them. The routes of other days come from examples/import_routes.py.

There is no exam here, because no recording is left aside: the exam is examples/full_exam.py.
The memory of earlier aircraft and the book of routes are not saved. Give it the traffic of the moment with `remember`.

Run from the project folder:  python examples/train_final.py [files inside data/, * is allowed]
"""

import sys

import numpy as np
import torch
from examine_session import ROOT
from real_traffic_report import load
from route_book_report import FOLDER, flight_numbers, routes

from atc_advisor.prediction.predictor import fit_predictor
from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import cut


FILES = ("opensky/states_*.csv.gz", "adsblol/traffic_20261210_16.csv.gz", "adsblol/traffic_20261215_08.csv.gz",
         "adsblol/traffic_20261215_20.csv.gz")  # fmt: skip


def main(*patterns):
    tracks, names = load([f for p in patterns or FILES for f in sorted((ROOT / "data").glob(p))])
    memory, windows = RouteMemory(tracks, names), cut(tracks, names, every=9)
    del tracks
    days = sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
    windows.number = np.full(len(windows), "", "U8")
    for day in days:
        table = routes(day)
        mine = windows.now[:, 0] // 86400 == table["time"].iloc[0] // 86400
        if mine.any():
            windows.number[mine] = flight_numbers(windows.group[mine], table, windows.now[mine, 0])
    book = RouteBook(routes(day) for day in days)  # it never uses the day of each example
    print(f"{len(windows)} examples, {(windows.number != '').mean():.0%} with flight number, book of {days}", flush=True)
    for level in (0.95, 0.99):
        file = ROOT / "outputs" / f"predictor_{level * 100:.0f}.pt"
        torch.save(fit_predictor(windows, memory, level, intent=True, book=book).remember(None), file)
        print(f"Saved {file.name}: {len(set(names))} aircraft, {len(windows)} examples", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
