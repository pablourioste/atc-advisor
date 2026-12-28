"""Predict a turn that has not started, from the aircraft that passed earlier (SI units).

Airliners follow published routes. If the last aircraft here turned 20 deg to the right in ten
miles, the next one will probably do the same, and nothing in its own last minute shows it.
`RouteMemory` looks for earlier aircraft at the same place, with the same direction and a similar
altitude, and returns the path that each one flew afterwards.

It only uses what was already known at the time of the prediction, and never the same aircraft.
"""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import native_routes
from .windows import EARTH, HORIZONS, to_frame

MAX_PATHS = 8


class RouteMemory:
    def __init__(self, tracks, names, radius=2000.0, angle=math.radians(4), height=1500.0):
        self.tracks, self.names = tracks, np.array(names)
        self.radius, self.angle, self.height = radius, angle, height
        self.along = [np.concatenate([[0.0], np.cumsum(_step_length(t))]) for t in tracks]
        self.track_of = np.concatenate([np.full(len(t), n) for n, t in enumerate(tracks)])
        self.row_of = np.concatenate([np.arange(len(t)) for t in tracks])
        self.rows = np.concatenate(tracks)
        self.tree = cKDTree(_on_the_sphere(self.rows[:, 1], self.rows[:, 2]))

    def ahead(self, windows):
        """Paths of the earlier aircraft, (examples, MAX_PATHS, horizons, 2), in the frame of each example.

        Missing ones are NaN. Each path is read at the distance that this aircraft will have flown
        at its present speed, so a faster or slower aircraft before it is not a problem.
        """
        _, lat, lon, _ = windows.now.T
        near = self.tree.query_ball_point(_on_the_sphere(lat, lon), self.radius, workers=4)
        fast = native_routes.memory(self, windows, near, MAX_PATHS)
        return self._ahead(windows, near) if fast is None else fast

    def _ahead(self, windows, near):
        """The same in Python, the reference for cpp/routes.cpp."""
        result = np.full((len(windows), MAX_PATHS, len(HORIZONS), 2), np.nan)
        time, lat, lon, course = windows.now.T
        speed = windows.past[:, -1, 3]
        for n, points in enumerate(near):
            points = np.array(points, dtype=int)
            if not len(points):
                continue
            rows = self.rows[points]
            turn = np.angle(np.exp(1j * (rows[:, 5] - course[n])))
            good = (np.abs(turn) < self.angle) & (np.abs(rows[:, 3] - windows.altitude[n]) < self.height)
            good &= (rows[:, 0] < time[n]) & (self.names[self.track_of[points]] != windows.group[n])
            points = points[good]
            # The latest aircraft first, each one once, from its closest point.
            x, y = _project(self.rows[points, 1], self.rows[points, 2], lat[n], lon[n], course[n])
            points = points[np.argsort(np.hypot(x, y), kind="stable")]
            _, first = np.unique(self.track_of[points], return_index=True)
            points = points[first]
            points = points[np.argsort(-self.rows[points, 0], kind="stable")]
            found = 0
            for p in points:
                path = self._continue(p, time[n], speed[n] * np.array(HORIZONS), lat[n], lon[n], course[n])
                if path is not None:
                    result[n, found] = path
                    found += 1
                    if found == MAX_PATHS:
                        break
        return result

    def _continue(self, point, time, distances, lat, lon, course):
        track, row = self.track_of[point], self.row_of[point]
        known = np.searchsorted(self.tracks[track][:, 0], time)  # what happened before `time`
        along = self.along[track][row:known] - self.along[track][row]
        if len(along) < 2 or along[-1] < distances[0]:
            return None
        rows = self.tracks[track][row:known]
        x, y = _project(rows[:, 1], rows[:, 2], lat, lon, course)
        # Start from this aircraft: keep the shape of the path, not the few hundred metres beside it.
        path = np.column_stack([np.interp(distances, along, x - x[0]), np.interp(distances, along, y - y[0])])
        path[distances > along[-1]] = np.nan
        return path


def _on_the_sphere(lat, lon):
    return EARTH * np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _step_length(track):
    return np.linalg.norm(np.diff(_on_the_sphere(track[:, 1], track[:, 2]), axis=0), axis=1)


def _project(lat, lon, lat0, lon0, course):
    return to_frame(lat, lon, (0.0, lat0, lon0, 0.0, 0.0, course))


# --- How much to trust the earlier aircraft ---


class Blend(nn.Module):
    """prediction = guess + w (route - guess), with w between 0 and 1.

    A very small network chooses w for each horizon from how many aircraft passed, how much they
    agree and how far they are from the guess. Without earlier aircraft w = 0: nothing changes.
    Only distances go in, so left and right are treated alike.
    """

    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.0)

    def forward(self, features):
        return torch.sigmoid(self.net(features))


def _evidence(guess, windows, paths):
    """Return (features, route - guess, mask of the horizons with earlier aircraft)."""
    count = (~np.isnan(paths[..., 0])).sum(axis=1)  # (examples, horizons)
    known = count > 0
    filled = np.where(known[:, None, :, None], paths, 0.0)
    route = np.nanmedian(filled, axis=1)
    spread = np.nanmean(np.linalg.norm(filled - route[:, None], axis=-1), axis=1) / 1000
    gap = np.where(known[..., None], route - guess[..., :2], 0.0)
    away = np.linalg.norm(gap, axis=-1) / 1000
    horizon = np.broadcast_to(np.array(HORIZONS) / 300, count.shape)
    turning = np.broadcast_to(np.abs(windows.past[:, -3, 4])[:, None] * 10, count.shape)
    several = (count > 1).astype(float)
    features = np.stack(
        [count / MAX_PATHS, several, np.log1p(spread), np.log1p(away), np.log1p(away / (spread + 0.3)), horizon, turning],
        axis=-1,
    )
    return torch.tensor(features, dtype=torch.float32), gap, known


def follow_routes(blend, guess, windows, paths):
    """Return the guess corrected with the earlier aircraft, same shape."""
    features, gap, _ = _evidence(guess, windows, paths)  # the gap is 0 without earlier aircraft
    with torch.no_grad():
        weight = blend(features).numpy().astype(float)
    result = guess.copy()
    result[..., :2] += weight * gap
    return result


def fit_blend(guess, windows, paths, seed=0, steps=400):
    """Learn the trust. `guess` must come from a network that did NOT train with these aircraft."""
    torch.manual_seed(seed)
    blend = Blend()
    features, gap, known = _evidence(guess, windows, paths)
    known = torch.tensor(known)
    x = features[known]
    move = torch.tensor(gap / 1000, dtype=torch.float32)[known]
    needed = torch.tensor((windows.future - guess)[..., :2] / 1000, dtype=torch.float32)[known]
    optimizer = torch.optim.AdamW(blend.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        # The mean distance, the same measure used to judge it.
        loss = torch.sqrt(((blend(x) * move - needed) ** 2).sum(dim=1) + 1e-4).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return blend
