"""Do the aircraft that passed earlier help to predict turns that have not started?

The network, the trust in the earlier aircraft and the final test use different aircraft. With
several recordings, everything is learned from the older ones and tested on the newest.

Run from the project folder:  python examples/routes_report.py [newest recordings to ignore]
"""

import sys
from pathlib import Path

import numpy as np
from real_traffic_report import load
from train_predictor import motions, paired_gain

from atc_advisor.prediction.model import predict, train
from atc_advisor.prediction.routes import RouteMemory, fit_blend, follow_routes
from atc_advisor.prediction.windows import HORIZONS, cut, split, tune_physics, tuned_physics
from atc_advisor.units import NM

ROOT = Path(__file__).parents[1]


def main(ignore=0):
    files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    files = files[: len(files) - ignore]
    tracks, names = load(files)
    memory = RouteMemory(tracks, names)
    if len(files) > 1:
        old, new = cut(*load(files[:-1])), cut(*load(files[-1:]))
        new = new.pick(~np.isin(new.group, np.unique(old.group)))
    else:
        old, _, new = split(cut(tracks, names), shares=(0.80, 0.0))
    learn, check, trust = split(old, seed=1, shares=(0.60, 0.15))
    model, _ = train(learn, check)
    physics = tuned_physics(new, *tune_physics(check))
    blend = fit_blend(predict(model, trust), trust, memory.ahead(trust))
    network, paths = predict(model, new), memory.ahead(new)
    routes = follow_routes(blend, network, new, paths)

    print(f"Recordings: {len(files)}, test on {files[-1].name}: {len(np.unique(new.group))} unseen aircraft, {len(new)} examples")
    for name, p in (("network", network), ("network + routes", routes)):
        print("{} over tuned physics: {:+.1f}% [{:+.1f}, {:+.1f}]".format(name, *paired_gain(new, p, physics)))
    print("routes over the network alone: {:+.1f}% [{:+.1f}, {:+.1f}]".format(*paired_gain(new, routes, network)))

    known = ~np.isnan(paths[:, :, :, 0]).all(axis=1)
    print(f"\nMean horizontal error [NM]\n{'motion':25s}{'ahead':>7s}{'physics':>9s}{'network':>9s}{'+routes':>9s}"
          f"{'covered':>9s}  only the covered: {'network':>8s}{'+routes':>9s}{'examples':>10s}")
    errors = [np.linalg.norm((p - new.future)[..., :2], axis=-1) / NM for p in (physics, network, routes)]
    for name, mask in motions(new).items():
        for n, h in enumerate(HORIZONS):
            if h not in (60, 120, 180, 240, 300) or mask.sum() < 30:
                continue
            seen = mask & known[:, n]
            row = "".join(f"{e[mask, n].mean():9.2f}" for e in errors) + f"{seen.sum() / mask.sum():9.0%}"
            if seen.sum() >= 20:
                row += f"{'':20s}{errors[1][seen, n].mean():8.2f}{errors[2][seen, n].mean():9.2f}{seen.sum():10d}"
            print(f"{name:25s}{h:5d} s{row}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
