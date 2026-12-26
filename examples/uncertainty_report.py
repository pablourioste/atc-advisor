"""Do the 95 % margins hold on real traffic, and do they help to find conflicts?

Run from the project folder:  python examples/uncertainty_report.py
"""

import math

import numpy as np
from real_traffic_report import load
from train_predictor import motions

from atc_advisor.prediction.model import predict, train
from atc_advisor.prediction.uncertainty import conformal_quantile, errors, fit_margins
from atc_advisor.prediction.windows import EARTH, HORIZONS, cut, split, to_latlon
from atc_advisor.units import FT, NM

WEST = math.radians(-100)  # the pairs are tested in a region that is not used for training


def fit(windows, seed=0, level=0.95):
    learn, check, calibration = split(windows, seed, shares=(0.65, 0.15))
    model, _ = train(learn, check)
    return model, fit_margins(model, learn, check, calibration, level=level), calibration


def coverage(windows):
    train_part, _, test = split(windows, shares=(0.85, 0.0))
    model, margins, calibration = fit(train_part, seed=1)
    fixed = conformal_quantile(errors(predict(model, calibration), calibration))  # one size for all
    error = errors(predict(model, test), test)
    ours = margins(test)
    print(f"{len(np.unique(test.group))} aircraft never seen. Goal: 95% inside the margin")
    print(f"{'':25s}{'':>6s}{'--- horizontal [NM] ---':>32s}{'--- vertical [ft] ---':>32s}")
    print(f"{'motion':25s}{'ahead':>6s}" + f"{'inside':>9s}{'margin':>8s}{'fixed inside':>15s}" * 2)
    for name, mask in motions(test).items():
        for n in (0, 1, 4):
            line = f"{name:25s}{HORIZONS[n]:5d}s"
            for axis, unit, digits in ((0, NM, 2), (1, FT, 0)):
                inside = (error <= ours)[mask, n, axis].mean()
                same = (error <= fixed)[mask, n, axis].mean()
                line += f"{inside:9.1%}{np.median(ours[mask, n, axis]) / unit:8.{digits}f}{same:15.1%}"
            print(line)
    print("fixed margins: " + ", ".join(f"{h}s {f[0] / NM:.2f} NM {f[1] / FT:.0f} ft" for h, f in zip(HORIZONS, fixed)))


def pairs(windows, limit_nm, limit_ft=1000):
    """Alerts for real pairs in a region that the networks have never seen."""
    west = windows.now[:, 2] < WEST
    names = set(windows.group[west])
    outside = windows.pick(~np.isin(windows.group, list(names)))
    model, margins, _ = fit(outside)
    test = windows.pick(west)
    guess, size = predict(model, test), margins(test)
    glat, glon = to_latlon(guess[:, :, :2], test.now)
    tlat, tlon = to_latlon(test.future[:, :, :2], test.now)
    galt, talt = (test.altitude[:, None] + v[:, :, 2] for v in (guess, test.future))
    a, b = [], []
    for t in np.unique(test.now[:, 0]):
        index = np.flatnonzero(test.now[:, 0] == t)
        i, j = np.triu_indices(len(index), 1)
        a.append(index[i])
        b.append(index[j])
    a, b = np.concatenate(a), np.concatenate(b)
    print(f"\nPairs in a new region ({len(names)} aircraft). Danger here means {limit_nm} NM and {limit_ft} ft")
    print(f"{'ahead':>6s}{'pairs':>9s}{'real':>6s} |{'line: found':>13s}{'false':>7s} |{'with margin: found':>20s}{'false':>7s}")
    for n, horizon in enumerate(HORIZONS):
        apart = distance(tlat[a, n], tlon[a, n], tlat[b, n], tlon[b, n]) / NM
        close = (apart < limit_nm) & (np.abs(talt[a, n] - talt[b, n]) < (limit_ft - 100) * FT)
        seen = distance(glat[a, n], glon[a, n], glat[b, n], glon[b, n]) / NM
        height = np.abs(galt[a, n] - galt[b, n]) / FT
        both = np.hypot(size[a, n], size[b, n])  # independent errors add as squares
        plain = (seen < limit_nm) & (height < limit_ft - 100)
        wide = (seen < limit_nm + both[:, 0] / NM) & (height < limit_ft - 100 + both[:, 1] / FT)
        if close.sum():
            found = [(p & close).sum() / close.sum() for p in (plain, wide)]
            false = [(p & ~close).sum() for p in (plain, wide)]
            print(f"{horizon:5d}s{len(a):9d}{close.sum():6d} |{found[0]:13.0%}{false[0]:7d} |{found[1]:20.0%}{false[1]:7d}")


def distance(lat1, lon1, lat2, lon2):
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH * np.arcsin(np.sqrt(h))


if __name__ == "__main__":
    data = cut(*load())
    coverage(data)
    pairs(data, limit_nm=10)
