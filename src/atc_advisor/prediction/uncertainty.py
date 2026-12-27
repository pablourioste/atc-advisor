"""How much a prediction can be wrong: a margin that should hold 95 % of the time.

1. A second network looks at the same last 60 s and estimates the 95 % quantile of the error,
   horizontal and vertical, for every horizon. A steady cruise gets a small margin and an
   aircraft in a turn or a climb a large one.
2. Calibration (split conformal prediction). On aircraft that no network has seen, count how
   often the margins hold and scale them until they do so 95 % of the time. This is done apart
   for aircraft that are now steady, turning, or climbing or descending. It does not trust the
   network: if it is too optimistic, the scale corrects it.

The 95 % holds on average for each of those three groups, in traffic like that of the
calibration. It does NOT hold for the aircraft that are about to get a new order: today they
look like any other, and nobody knows which ones they are.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import MIRROR, N_EXTRA, inputs, predict, uses_intent
from .windows import HORIZONS, N_PAST

LEVEL = 0.95
SMALLEST_GROUP = 200  # examples needed to calibrate a group on its own
SIZE = torch.tensor([1000.0, 100.0])  # metres: horizontal, vertical


def errors(prediction, windows):
    """Horizontal and vertical error [m], shape (examples, horizons, 2)."""
    gap = prediction - windows.future
    return np.stack([np.hypot(gap[..., 0], gap[..., 1]), np.abs(gap[..., 2])], axis=-1)


class MarginNet(nn.Module):
    def __init__(self, hidden=128, intent=False):
        super().__init__()
        self.intent = intent
        self.net = nn.Sequential(
            nn.Linear(N_PAST * 6 + N_EXTRA[intent], hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, len(HORIZONS) * 2),
        )

    def forward(self, past, extra):
        """Margins divided by SIZE. A flight and its mirror image get the same one."""
        both = (torch.cat([p.flatten(1), extra], dim=1) for p in (past, past * MIRROR))
        raw = sum(self.net(x) for x in both) / 2
        return torch.exp(raw).reshape(len(past), len(HORIZONS), 2)


@dataclass
class Margins:
    """A calibrated estimator of the 95 % margin."""

    net: MarginNet
    scale: np.ndarray  # (groups of `motion_now`, horizons, 2)

    def __call__(self, windows):
        """Margins [m], shape (examples, horizons, 2)."""
        return _raw(self.net, windows) * self.scale[motion_now(windows)]


def fit_margins(model, train_set, validation_set, calibration_set, seed=0, epochs=60, patience=8, level=LEVEL):
    """Train the margins of an existing predictor and calibrate them."""
    torch.manual_seed(seed)
    net = MarginNet(intent=uses_intent(model))
    x, extra = inputs(train_set, net.intent)
    y = torch.tensor(errors(predict(model, train_set), train_set), dtype=torch.float32) / SIZE
    vx, vextra = inputs(validation_set, net.intent)
    vy = torch.tensor(errors(predict(model, validation_set), validation_set), dtype=torch.float32) / SIZE
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_weights, waited = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for batch in torch.randperm(len(x)).split(512):
            loss = pinball(net(x[batch], extra[batch]), y[batch], level)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            validation = pinball(net(vx, vextra), vy, level).item()
        if validation < best:
            best, waited = validation, 0
            best_weights = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited > patience:
                break
    net.load_state_dict(best_weights)
    ratio = errors(predict(model, calibration_set), calibration_set) / _raw(net, calibration_set)
    everyone, group = conformal_quantile(ratio, level), motion_now(calibration_set)
    scale = [
        conformal_quantile(ratio[group == g], level) if (group == g).sum() >= SMALLEST_GROUP else everyone
        for g in range(3)
    ]
    return Margins(net, np.array(scale))


def motion_now(windows):
    """0 steady, 1 turning, 2 climbing or descending. Only uses what is already known."""
    turning = np.abs(windows.past[:, -3, 4]) > math.radians(2)
    vertical = np.abs(windows.past[:, -1, 5]) > 1.5
    return np.where(turning, 1, np.where(vertical, 2, 0))


def pinball(margin, error, level=LEVEL):
    """The loss whose minimum is that quantile. At 95 % being short costs 19 times more than long."""
    gap = error - margin
    return torch.maximum(level * gap, (level - 1) * gap).mean()


def conformal_quantile(ratio, level=LEVEL):
    """The value that covers a new example with probability `level`, for finite samples."""
    n = len(ratio)
    return np.quantile(ratio, min(1.0, np.ceil((n + 1) * level) / n), axis=0, method="higher")


def _raw(net, windows):
    net.eval()
    with torch.no_grad():
        return (net(*inputs(windows, uses_intent(net))) * SIZE).numpy().astype(float)
