"""Train the trajectory network and compare it with physics on REAL aircraft it has never seen.

Three networks: trained on simulated flights, on real flights, and on simulated then real.
Run examples/collect_opensky.py first.

Run from the project folder:  python examples/train_predictor.py
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
from real_traffic_report import load

from atc_advisor.prediction.model import predict, train
from atc_advisor.prediction.simulated import simulated_tracks
from atc_advisor.prediction.windows import (
    HORIZONS,
    constant_velocity,
    cut,
    split,
    tune_physics,
    tuned_physics,
)
from atc_advisor.units import FT, NM


def motions(windows):
    """What each flight is doing now, and what it does later (only to group the results)."""
    turned = np.abs(np.arctan2(*(windows.future[:, -1, :2] - windows.future[:, -2, :2]).T[::-1])) > math.radians(8)
    turning = np.abs(windows.past[:, -3, 4]) > math.radians(2)
    climbing = np.abs(windows.past[:, -1, 5]) > 1.5
    return {
        "all": np.ones(len(windows), bool),
        "keeps straight": ~turned & ~turning,
        "turning now": turning,
        "will turn, no sign yet": turned & ~turning,
        "climbing/descending now": climbing,
    }


def table(title, test, predictions, vertical=False):
    print(f"\n{title}")
    print(f"{'motion':25s}{'ahead':>7s}{'samples':>9s}" + "".join(f"{n:>17s}" for n in predictions))
    for name, mask in motions(test).items():
        if mask.sum() < 30:
            continue
        for n, horizon in enumerate(HORIZONS):
            if horizon not in (60, 120, 300):
                continue
            cells = ""
            for p in predictions.values():
                gap = (p - test.future)[mask, n]
                error = np.abs(gap[:, 2]) / FT if vertical else np.hypot(gap[:, 0], gap[:, 1]) / NM
                cells += f"{error.mean():9.{0 if vertical else 2}f}{np.percentile(error, 95):8.{0 if vertical else 2}f}"
            print(f"{name:25s}{horizon:6d}s{mask.sum():9d}{cells}")


def paired_gain(test, ours, reference, repeats=1000):
    """Mean improvement over a reference with its 95% interval, resampling whole aircraft."""
    def error(p):
        return np.linalg.norm((p - test.future)[:, :, :2], axis=2).mean(axis=1)

    names, index = np.unique(test.group, return_inverse=True)
    count = np.bincount(index)
    a, b = np.bincount(index, error(ours)), np.bincount(index, error(reference))
    picks = np.random.default_rng(0).integers(0, len(names), (repeats, len(names)))
    gains = 100 * (1 - a[picks].sum(1) / b[picks].sum(1))
    return 100 * (1 - a.sum() / b.sum()), *np.percentile(gains, [2.5, 97.5]), len(count)


def main():
    began = time.perf_counter()
    tracks, names = load()
    learn, check, test = split(cut(tracks, names))
    print(f"Real examples: {len(learn)} to train, {len(check)} to validate, {len(test)} for the final test")
    sim_tracks = simulated_tracks(3000)
    sim_learn, sim_check, _ = split(cut(sim_tracks, [f"sim{n}" for n in range(len(sim_tracks))]))
    print(f"Simulated examples: {len(sim_learn)} to train ({time.perf_counter() - began:.0f} s)")

    from_sim, _ = train(sim_learn, sim_check)
    from_real, history = train(learn, check)
    both, _ = train(learn, check, start=from_sim, rate=3e-4)
    print(f"Trained ({time.perf_counter() - began:.0f} s). Real only stopped after {len(history)} epochs")

    times = tune_physics(check)
    print(f"Tuned physics: turns last {times[0]:.0f} s more, climbs {times[1]:.0f} s more")
    predictions = {
        "const. velocity": constant_velocity(test),
        "tuned physics": tuned_physics(test, *times),
        "net: simulated": predict(from_sim, test),
        "net: real": predict(from_real, test),
        "net: both": predict(both, test),
    }
    table("Horizontal error on real aircraft never seen [NM]: mean and 95%", test, predictions)
    table("Vertical error [ft]: mean and 95%", test, predictions, vertical=True)
    print("\nImprovement of the mean horizontal error, all horizons, with 95% interval by aircraft")
    for ours in ("net: simulated", "net: real", "net: both"):
        for reference in ("const. velocity", "tuned physics"):
            g = paired_gain(test, predictions[ours], predictions[reference])
            print(f"  {ours:15s} over {reference:16s}{g[0]:+6.1f}%  [{g[1]:+.1f}, {g[2]:+.1f}]  ({g[3]} aircraft)")
    folder = Path(__file__).parents[1] / "outputs"
    folder.mkdir(exist_ok=True)
    torch.save(both.state_dict(), folder / "predictor.pt")


if __name__ == "__main__":
    main()
