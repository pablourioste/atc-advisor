"""How good are the red and yellow alerts with real traffic?

The networks are trained outside the region (or the recording) used for the test. Truth is the
recorded path every 10 s. Real losses of 5 NM are very rare, so 10 NM is also tested as "danger".

Run from the project folder:  python examples/alerts_report.py
"""

import math

import numpy as np
from examine_session import ROOT
from real_traffic_report import load
from uncertainty_report import fit

from atc_advisor.alerts import RED, _plane, find_alerts
from atc_advisor.conflict import time_to_conflict
from atc_advisor.prediction.model import predict
from atc_advisor.prediction.windows import STEP, constant_velocity, cut
from atc_advisor.rules import Minima
from atc_advisor.units import FT, NM

LOOK = 300  # s
WEST = math.radians(-100)


def real_losses(tracks, names, time, minima, known):
    """{pair: seconds until separation is really lost} for the `known` aircraft at that time."""
    rows, ids = [], []
    for track, name in zip(tracks, names):
        i = round((time - track[0, 0]) / STEP)
        if name in known and i >= 0 and i + LOOK / STEP < len(track):
            rows.append(track[i : i + int(LOOK / STEP) + 1, 1:4])
            ids.append(name)
    if len(rows) < 2:
        return {}
    rows, losses, zero = np.array(rows), {}, np.zeros(3)
    for i in range(len(rows) - 1):
        x, y = _plane(rows[i:, :, 0], rows[i:, :, 1], rows[i, 0, 0], rows[i, 0, 1])
        path = np.stack([x, y, rows[i:, :, 2]], axis=-1)
        gap = path[1:] - path[0]
        near = np.linalg.norm(gap[:, :, :2], axis=2).min(axis=1) < minima.horizontal + 5000
        for j in np.flatnonzero(near):
            for k in range(gap.shape[1] - 1):
                start = time_to_conflict(
                    zero, zero, gap[j, k], (gap[j, k + 1] - gap[j, k]) / STEP, STEP, minima.horizontal, minima.vertical
                )
                if start is not None:
                    losses[frozenset((ids[i], ids[i + 1 + j]))] = k * STEP + start
                    break
    return losses


def main():
    files = sorted((ROOT / "data" / "opensky").glob("states_*.csv.gz"))
    if len(files) > 1:  # train with the older recordings, test with the newest
        train_windows = cut(*load(files[:-1]))
        tracks, names = load(files[-1:])
    else:
        everything, all_names = load(files)
        west = {n for k, n in zip(everything, all_names) if k[0, 2] < WEST}
        inside = [n in west for n in all_names]
        train_windows = cut(
            [k for k, i in zip(everything, inside) if not i], [n for n, i in zip(all_names, inside) if not i]
        )
        tracks = [k for k, i in zip(everything, inside) if i]
        names = [n for n, i in zip(all_names, inside) if i]
    model, margins, _ = fit(train_windows, level=0.99)
    test = cut(tracks, names, every=1)
    times = np.unique(test.now[:, 0])
    times = times[times % 60 == 0]
    print(f"{len(set(names))} aircraft, {len(times)} instants, one per minute")

    for limit in (5, 10):
        # 100 ft of tolerance: ADS-B altitude comes in steps of 25 ft for each aircraft.
        minima = Minima(limit * NM, 900 * FT)
        count = {k: [0, 0, 0] for k in ("0-60 s", "60-120 s", "120-300 s")}  # real, red, red or yellow
        false = {"physics": 0, "red": 0, "yellow": 0}
        physics_found = dict.fromkeys(count, 0)
        for time in times:
            now = test.pick(test.now[:, 0] == time)
            if len(now) < 2:
                continue
            truth = real_losses(tracks, names, time, minima, set(now.group))
            guess, size = predict(model, now), margins(now)
            alerts = {frozenset((a.a, a.b)): a.level for a in find_alerts(now, guess, size, minima)}
            plain = find_alerts(now, constant_velocity(now), 0 * size, minima)
            plain = {frozenset((a.a, a.b)) for a in plain}
            for pair, start in truth.items():
                if start == 0:  # already lost: nothing to predict
                    continue
                key = "0-60 s" if start <= 60 else "60-120 s" if start <= 120 else "120-300 s"
                count[key][0] += 1
                count[key][1] += alerts.get(pair) == RED
                count[key][2] += pair in alerts
                physics_found[key] += pair in plain
            for pair, level in alerts.items():
                false[level] += pair not in truth
            false["physics"] += len(plain - truth.keys())
        print(f"\nDanger = {limit} NM. Found of the real ones, by the time that was left")
        for key, (real, red, any_) in count.items():
            if real:
                print(f"  {key:10s}{real:5d} real | physics {physics_found[key] / real:4.0%} | red {red / real:4.0%} | red or yellow {any_ / real:4.0%}")
        per = {k: v / len(times) for k, v in false.items()}
        print(f"  false alerts per instant: physics {per['physics']:.1f}, red {per['red']:.1f}, yellow {per['yellow']:.1f}")


if __name__ == "__main__":
    main()
