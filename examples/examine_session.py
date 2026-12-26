"""Examine the network with the newest recording: other day or hour, and other aircraft.

It trains with all the older recordings and is tested on the newest one, without the aircraft
that were used to train. With a single recording, it separates only by aircraft. The results are
added to outputs/exam_history.txt.

Run from the project folder:  python examples/examine_session.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np
from real_traffic_report import load
from train_predictor import motions, paired_gain

from atc_advisor.prediction.model import predict, train
from atc_advisor.prediction.uncertainty import errors, fit_margins
from atc_advisor.prediction.windows import HORIZONS, cut, split, tune_physics, tuned_physics
from atc_advisor.units import FT, NM

ROOT = Path(__file__).parents[1]


def main():
    files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    if len(files) > 1:
        old, new = cut(*load(files[:-1])), cut(*load(files[-1:]))
        new = new.pick(~np.isin(new.group, np.unique(old.group)))
    else:
        old, _, new = split(cut(*load(files)), shares=(0.85, 0.0))
    learn, check, calibration = split(old, seed=1, shares=(0.65, 0.15))
    model, _ = train(learn, check)
    times = tune_physics(check)
    guess, physics = predict(model, new), tuned_physics(new, *times)
    lines = [
        f"=== {datetime.now():%Y-%m-%d %H:%M}  test: {files[-1].name}, training recordings: {max(len(files) - 1, 1)}",
        f"{len(np.unique(old.group))} aircraft to train, {len(np.unique(new.group))} new ones in the test",
    ]
    gain = paired_gain(new, guess, physics)
    lines.append(f"Gain over tuned physics: {gain[0]:+.1f}% [{gain[1]:+.1f}, {gain[2]:+.1f}]")
    error = errors(guess, new)
    lines.append(f"{'motion':25s}{'level':>6s}" + "".join(f"{f'{h} s':>21s}" for h in (60, 120, 300)))
    for level in (0.95, 0.99):
        size = fit_margins(model, learn, check, calibration, level=level)(new)
        for name, mask in motions(new).items():
            if mask.sum() < 30:
                continue
            cells = ""
            for h in (60, 120, 300):
                n = HORIZONS.index(h)
                inside = (error <= size)[mask, n].mean(axis=0)
                m = np.median(size[mask, n], axis=0)
                cells += f"{inside[0]:6.1%}{m[0] / NM:5.1f}|{inside[1]:4.0%}{m[1] / FT:5.0f}"
            lines.append(f"{name:25s}{level:6.0%}{cells}")
    lines.append("(each cell: inside and margin in NM | inside and margin in ft)\n")
    text = "\n".join(lines)
    print(text)
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / "exam_history.txt", "a", encoding="utf8") as history:
        history.write(text + "\n")


if __name__ == "__main__":
    main()
