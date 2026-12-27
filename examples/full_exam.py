"""The exam of the whole predictor (network + earlier aircraft + margins) with a recording never used.

Everything is learned from the older recordings. The test only has aircraft that are not in them.

Run from the project folder:
    python examples/full_exam.py                          train with all but the newest of data/opensky
    python examples/full_exam.py <test> <train> ...       choose the files, inside data/ (* is allowed).
                                                          Here it also knows the altitude selected by the pilot
"""

import sys

import numpy as np
from examine_session import ROOT
from real_traffic_report import load
from train_predictor import motions, paired_gain

from atc_advisor.prediction.model import predict
from atc_advisor.prediction.predictor import AGREE, LEAVE, NOBODY, earlier_say, fit_predictor
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.uncertainty import errors
from atc_advisor.prediction.windows import HORIZONS, cut, tune_physics, tuned_physics
from atc_advisor.prediction.windows import physics as stops_at_selected
from atc_advisor.units import FT, NM


def main(test="", *train):
    if test:
        files = [f for pattern in (*train, test) for f in sorted((ROOT / "data").glob(pattern))]
    else:
        files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    old_tracks, old_names = load(files[:-1])
    new_tracks, new_names = load(files[-1:])
    old, new = cut(old_tracks, old_names, every=9 if test else 6), cut(new_tracks, new_names, every=6)
    new = new.pick(~np.isin(new.group, np.unique(old.group)))
    memory = RouteMemory([*old_tracks, *new_tracks], [*old_names, *new_names])
    predictor = fit_predictor(old, memory, level=0.95, intent=bool(test))
    physics, network = tuned_physics(new, *tune_physics(old)), predict(predictor.model, new)
    full, margins = predictor(new)
    print(f"Test on {files[-1].name}, trained on {len(files) - 1}: {len(np.unique(new.group))} unseen aircraft")
    for name, p in (("network", network), ("whole predictor", full)):
        print("{} over tuned physics: {:+.1f}% [{:+.1f}, {:+.1f}]".format(name, *paired_gain(new, p, physics)))

    climbing = motions(new)["climbing/descending now"]
    for name, p in (("tuned physics", physics), ("stops at the selected altitude", stops_at_selected(new)), ("network", network)):
        error = np.abs(p - new.future)[:, -1, 2] / FT
        print(f"Vertical error at 5 min, {name}: mean {error.mean():.0f} ft, climbing or descending {error[climbing].mean():.0f} ft")

    said = earlier_say(network, memory.ahead(new))
    alone, before = predictor.base(new), errors(network, new)
    after = errors(full, new)
    groups = {**motions(new), "nobody before": said == NOBODY, "earlier ones agree": said == AGREE,
              "earlier ones leave": said == LEAVE}
    inside = (after <= margins)[:, :, 1]
    print("Vertical margin holds:", *(f"{h} s {inside[:, n].mean():.1%}" for n, h in enumerate(HORIZONS)))
    print("\n95 % margin. Each cell: inside and typical size [NM], network alone -> whole predictor")
    for name, mask in groups.items():
        cells = ""
        for h in (60, 120, 300):
            n = HORIZONS.index(h)
            a, b = (before <= alone)[mask, n, 0].mean(), (after <= margins)[mask, n, 0].mean()
            x, y = (np.median(m[mask, n, 0]) / NM for m in (alone, margins))
            cells += f" | {h:3d} s {a:4.0%} {x:4.1f} -> {b:4.0%} {y:4.1f}"
        print(f"{name:24s}{mask.mean():5.0%}{cells}")


if __name__ == "__main__":
    main(*sys.argv[1:])
