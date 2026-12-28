"""Does the detector of wrong clocks mark the bad hours, and only them? And do the margins hold there?

Run from the project folder:
    python examples/feed_report.py                       every recorded hour of data/adsblol
    python examples/feed_report.py <day> <hours> [name]  the margins of a saved network, with and without the detector
"""

import sys

import numpy as np
import torch
from examine_session import ROOT
from real_traffic_report import load
from route_book_report import FOLDER, book_of, flight_numbers, routes

from atc_advisor.prediction.feed import BLOCK, LATE, bad_feed, clock_error, more_margin
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.uncertainty import errors
from atc_advisor.prediction.windows import cut


def every_hour():
    for file in sorted(FOLDER.glob("traffic_*.csv.gz")):
        windows = cut(*load([file]), every=12)
        late, block = clock_error(windows) > LATE, windows.now[:, 0] // BLOCK
        share = [late[block == b].mean() for b in np.unique(block) if (block == b).sum() >= 300]
        print(f"{file.name[8:19]}  over {LATE} s: {min(share):4.0%} to {max(share):4.0%} of the aircraft"
              f"  marked: {bad_feed(windows).mean():4.0%}", flush=True)  # fmt: skip


def margins(day, hours, name="chooser"):
    days = sorted(f.name[7:15] for f in FOLDER.glob("routes_*.csv.gz"))
    book, _ = book_of([d for d in days if d < day], day)
    for hour in hours.split(","):
        tracks, names = load([FOLDER / f"traffic_{day}_{hour}.csv.gz"])
        windows = cut(tracks, names, every=12)
        windows.number = flight_numbers(windows.group, routes(day), windows.now[:, 0])
        for level in ("95", "99"):
            predictor = torch.load(ROOT / "outputs" / f"{name}_{level}.pt", weights_only=False)
            guess, size = predictor.remember(RouteMemory(tracks, names), book)(windows)
            error, extra = errors(guess, windows)[..., 0], more_margin(windows)[:, None]
            before, after = ((error <= size[..., 0] - e).mean(axis=0) for e in (extra, 0))
            print(f"{hour} UTC, {level} %, inside: {np.round(before, 3)} without the detector, {np.round(after, 3)} with it", flush=True)


if __name__ == "__main__":
    margins(*sys.argv[1:]) if len(sys.argv) > 1 else every_hour()
