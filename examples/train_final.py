"""Train the whole predictor with ALL the recordings and save it for the next programs.

There is no exam here, because no recording is left aside: the exam is examples/full_exam.py.
The memory of earlier aircraft is not saved. Give it the traffic of the moment with `remember`.

Run from the project folder:  python examples/train_final.py
"""

import torch
from examine_session import ROOT
from real_traffic_report import load

from atc_advisor.prediction.predictor import fit_predictor
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import cut


def main():
    tracks, names = load()
    memory, windows = RouteMemory(tracks, names), cut(tracks, names)
    for level in (0.95, 0.99):
        file = ROOT / "outputs" / f"predictor_{level * 100:.0f}.pt"
        torch.save(fit_predictor(windows, memory, level).remember(None), file)
        print(f"Saved {file.name}: {len(set(names))} aircraft, {len(windows)} examples", flush=True)


if __name__ == "__main__":
    main()
