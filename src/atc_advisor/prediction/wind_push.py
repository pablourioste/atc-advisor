"""How much the wind ahead pushes an aircraft along its predicted path (SI units).

An aircraft in cruise holds its airspeed, so its ground speed is about airspeed + w·d, with the wind w and the
direction d of its path. From now on it changes for two reasons:

    push(t) = integral of (w(t) - w(0))·d(t)      the wind is not the same ahead
            + integral of w(0)·(d(t) - d(0))      the aircraft turns, and the same wind comes from another side

A wind from the side does not move it away from its path: the pilot corrects the heading. The predicted path comes
partly from aircraft that flew there with a similar wind, so a small network learns, from the last minute, how much of
each push is still missing. It can only multiply the push: without wind, or before training, nothing changes. What it
adds has a limit: with a wrong wind, on 15 September, a network without it moved an aircraft 1100 km.
"""

import numpy as np
import torch
from torch import nn

from .model import MIRROR, N_EXTRA, inputs
from .windows import HORIZONS, N_PAST, to_latlon

H = len(HORIZONS)
MOST = 30.0  # m/s: the wind never moves a prediction faster than this (assumed: 99.9 % of the good ones are below 9)


def pushes(windows, prediction, wind):
    """Return (metres gained by each reason (examples, horizons, 2), direction of the path (examples, horizons, 2)).

    `wind` is a `WindMemory`. The push is 0 where the wind is not known.
    """
    now, track = windows.now[:, 0], windows.now[:, 3]
    lat, lon = to_latlon(prediction[..., :2], windows.now)
    height = windows.altitude[:, None] + prediction[..., 2]
    winds = [wind.at(now, windows.now[:, 1], windows.now[:, 2], windows.altitude)]
    winds += [wind.at(now + h, lat[:, k], lon[:, k], height[:, k], known=now) for k, h in enumerate(HORIZONS)]
    east, north = np.moveaxis(np.stack(winds, axis=1), -1, 0)
    sin, cos = np.sin(track)[:, None], np.cos(track)[:, None]
    w = np.stack([east * sin + north * cos, east * cos - north * sin], axis=-1)  # forward, right

    steps = np.diff(prediction[..., :2], axis=1, prepend=0.0)
    long = np.linalg.norm(steps, axis=-1, keepdims=True)
    forward = np.broadcast_to([1.0, 0.0], (len(windows), 1, 2))
    d = np.concatenate([forward, np.where(long > 1.0, steps / np.maximum(long, 1.0), forward)], axis=1)

    faster = np.stack([((w - w[:, :1]) * d).sum(-1), (w[:, :1] * (d - d[:, :1])).sum(-1)], axis=-1)
    seconds = np.diff((0, *HORIZONS))[None, :, None]
    gained = np.cumsum((faster[:, 1:] + faster[:, :-1]) / 2 * seconds, axis=1)
    known = np.isfinite(gained).all(axis=(1, 2))
    return np.where(known[:, None, None], gained, 0.0), d[:, 1:]


class WindPush(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        last = nn.Linear(hidden, 2 * H)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(nn.Linear(N_PAST * 6 + N_EXTRA[True] + 2 * H, hidden), nn.SiLU(), last)

    def forward(self, past, extra, push):
        """Kilometres to add along the path. `push` is in kilometres too."""
        part = sum(self.net(torch.cat([p.flatten(1), extra, push.flatten(1)], dim=1)) for p in (past, past * MIRROR)) / 2
        limit = MOST * torch.tensor(HORIZONS, dtype=push.dtype) / 1000
        return torch.clamp((part.reshape(push.shape) * push).sum(dim=-1), -limit, limit)

    def correct(self, windows, prediction, wind):
        """Return the prediction (examples, horizons, 3) with the push of the wind."""
        push, direction = pushes(windows, prediction, wind)
        with torch.no_grad():
            more = self(*inputs(windows, intent=True), torch.tensor(push / 1000, dtype=torch.float32)).numpy()
        result = prediction.copy()
        result[..., :2] += 1000.0 * more[..., None] * direction
        return result


def fit_push(windows, prediction, wind, check, check_prediction, seed=0, epochs=30):
    """Learn from `windows`, and keep the weights that are best on the aircraft of `check`."""
    torch.manual_seed(seed)
    net = WindPush()
    learn, judge = (_examples(w, p, wind) for w, p in ((windows, prediction), (check, check_prediction)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    best, best_weights = float("inf"), None
    for epoch in range(epochs + 1):
        with torch.no_grad():  # before any training too: if the wind does not help, nothing changes
            value = _loss(net, judge).item()
        if value < best:
            best, best_weights = value, {k: v.clone() for k, v in net.state_dict().items()}
        if epoch < epochs:
            for rows in torch.randperm(len(windows)).split(512):
                loss = _loss(net, [x[rows] for x in learn])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    net.load_state_dict(best_weights)
    return net


def _examples(windows, prediction, wind):
    push, direction = pushes(windows, prediction, wind)
    missing = (windows.future - prediction)[..., :2] / 1000
    return (*inputs(windows, intent=True), *(torch.tensor(x, dtype=torch.float32) for x in (push / 1000, direction, missing)))


def _loss(net, examples):
    past, extra, push, direction, missing = examples
    moved = net(past, extra, push)[..., None] * direction
    return torch.sqrt(((moved - missing) ** 2).sum(-1) + 1e-3).mean()
