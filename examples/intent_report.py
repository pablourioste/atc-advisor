"""Does it help to know the altitude that the pilot has selected?

The same network is trained twice with the same aircraft, without and with it, and examined with
another day and aircraft that it has never seen.

Run from the project folder:
    python examples/intent_report.py <test file> <train file> ...    inside data/adsblol (* is allowed)
"""

import sys

import numpy as np
from examine_session import ROOT
from real_traffic_report import load
from train_predictor import motions, paired_gain

from atc_advisor.prediction.model import predict, train
from atc_advisor.prediction.windows import HORIZONS, constant_velocity, cut, physics, split
from atc_advisor.units import FT, NM


def main(test, *patterns):
    folder = ROOT / "data" / "adsblol"
    files = [f for p in patterns for f in sorted(folder.glob(p))]
    old = cut(*load(files), every=9)
    new = cut(*load([folder / test]), every=6)
    new = new.pick(~np.isin(new.group, np.unique(old.group)))
    learn, check, _ = split(old, shares=(0.85, 0.15))
    print(f"{len(learn)} examples to train, test on {len(new)} of {len(np.unique(new.group))} unseen aircraft of {test}", flush=True)
    guesses = {"const. velocity": constant_velocity(new), "same + selected": physics(new)}
    for name, intent in (("network", False), ("network+selected", True)):
        model, history = train(learn, check, intent=intent)
        guesses[name] = predict(model, new)
        print(f"{name}: {len(history)} epochs", flush=True)

    now = new.past[:, -1, 5]
    later = new.future[:, -1, 2]
    groups = motions(new) | {
        "levels off within 5 min": (np.abs(now) > 2.5) & (np.abs(new.future[:, -1, 2] - new.future[:, -2, 2]) < 30),
        "level, will climb/descend": (np.abs(now) < 0.5) & (np.abs(later) > 200),
        "selected altitude unknown": np.isnan(new.intent),
    }
    for title, unit, c in (("Vertical error [ft]", FT, slice(2, 3)), ("Horizontal error [NM]", NM, slice(0, 2))):
        print(f"\n{title}: mean and 95th percentile\n{'':28s}{'share':>6s}{'ahead':>7s}" + "".join(f"{g:>19s}" for g in guesses))
        for name, mask in groups.items():
            for h in (60, 120, 300):
                n = HORIZONS.index(h)
                cells = ""
                for guess in guesses.values():
                    error = np.linalg.norm((guess - new.future)[mask, n, c], axis=1) / unit
                    cells += f"{error.mean():10.2f}{np.percentile(error, 95):9.2f}"
                print(f"{name:28s}{mask.mean():6.1%}{h:5d} s{cells}")
    print("\nHorizontal gain: {:+.2f}% [{:+.2f}, {:+.2f}] ({} aircraft)".format(
        *paired_gain(new, guesses["network+selected"], guesses["network"])))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
