"""Where aircraft go after this place, learned from OTHER days: a home-made flight plan (SI units).

Nothing in the last minute of an aircraft shows a turn that has not started. But airlines repeat
their flights, and others fly the same routes. `RouteBook` answers two questions:

    own     where did the same flight number go from here, on other days?
    others  where did everybody else go from here, with this direction and a similar altitude?

`routes.RouteMemory` does the same with the last hour of today. This one has far fewer positions
of each flight (one a minute) and many more flights, so it looks at the pieces between positions.

It never uses the (UTC) day of the example itself, so a flight cannot find its own future.
"""

import math

import numpy as np

from . import native_routes
from .windows import HORIZONS, to_frame

MAX_PATHS = 16
CELL = math.radians(0.18)  # 20 km: more than the fastest aircraft flies between two positions
ROWS = 12  # pieces of path that are read from each flight: 5 min and some more
DAY = 86400.0  # s
GAP = 300.0  # s without data: the path is cut there


class RouteBook:
    def __init__(self, days, every=60.0):
        """`days` are arrays or tables with flight, id, time, lat, lon [deg] and alt [m], one for each day."""
        # Small types and one column at a time: ten days are 50 million positions.
        parts, numbers, legs = [], [], 0
        for day in days:
            names, flight = np.unique(np.asarray(day["flight"]).astype("U8"), return_inverse=True)
            who = np.unique(np.asarray(day["id"]).astype("U8"), return_inverse=True)[1]
            time = np.asarray(day["time"], float)
            seen = flight.astype(np.int64) * (who.max() + 1) + who
            order = np.lexsort((time, seen))
            seen, time = seen[order], time[order]
            # One position every `every` seconds, from the start of each flight.
            slot = np.floor(time / every)
            keep = np.r_[True, (slot[1:] != slot[:-1]) | (seen[1:] != seen[:-1])]
            order, seen, time = order[keep], seen[keep], time[keep]
            new = np.r_[True, (seen[1:] != seen[:-1]) | (np.diff(time) > GAP)]
            leg = legs + np.cumsum(new)
            legs = int(leg[-1])
            lat, lon = (np.radians(np.asarray(day[c], float)[order]) for c in ("lat", "lon"))
            alt = np.asarray(day["alt"], float)[order]
            small = (v.astype(np.float32) for v in (lat, lon, alt))
            parts.append([*small, leg.astype(np.int32), (time // DAY).astype(np.int32), _cell(lat, lon)])
            numbers.append((names, flight[order].astype(np.int32)))
        self.lat, self.lon, self.alt, self.leg, self.date, cell = (np.concatenate([p.pop(0) for p in parts]) for _ in range(6))
        self.end = np.searchsorted(self.leg, self.leg, side="right").astype(np.int32)
        self.by_cell = np.argsort(cell, kind="stable").astype(np.int32)
        self.cells = cell[self.by_cell]
        names = np.unique(np.concatenate([n for n, _ in numbers]))
        self.number_of = {n: i for i, n in enumerate(names)}
        self.number = np.concatenate([np.searchsorted(names, n).astype(np.int32)[f] for n, f in numbers])

    def ahead(self, windows, numbers=None):
        """Return (own, others), each (examples, MAX_PATHS, horizons, 2) in the frame of each example.

        Missing paths are NaN. `numbers` are the flight numbers of the examples ("" if not known).
        """
        numbers = [""] * len(windows) if numbers is None else numbers
        mine = np.array([self.number_of.get(n, -1) for n in numbers], np.int32)
        fast = native_routes.book(self, windows, mine, MAX_PATHS)
        return self._ahead(windows, mine) if fast is None else fast

    def _ahead(self, windows, numbers):
        """The same in Python, the reference for cpp/routes.cpp."""
        shape = (len(windows), MAX_PATHS, len(HORIZONS), 2)
        own, others = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
        for n in range(len(windows)):
            now, distances = windows.now[n], windows.past[n, -1, 3] * np.array(HORIZONS, dtype=float)
            near = self._near(now)
            if not len(near):
                continue
            mine = self.number[near] == numbers[n]
            # The same flight may be higher or lower on another day, and some miles beside.
            similar = np.abs(self.alt[near] - windows.altitude[n]) < 1500.0
            self._read(near[mine], now, distances, 8000.0, math.radians(12), own[n])
            self._read(near[~mine & similar], now, distances, 2500.0, math.radians(4), others[n])
        return own, others

    def _near(self, now):
        """Positions in the cells around, only of flights that go more or less the same way.

        A cell is narrower far from the equator, so there more of them are needed to the sides."""
        lat, lon = now[1], now[2]
        wide = math.ceil(1 / math.cos(lat))
        cells = {int(_cell(lat + a * CELL, lon + b * CELL)) for a in (-1, 0, 1) for b in range(-wide, wide + 1)}
        cells = np.array(sorted(cells))
        low, high = np.searchsorted(self.cells, cells), np.searchsorted(self.cells, cells, side="right")
        rows = np.concatenate([self.by_cell[a:b] for a, b in zip(low, high)])
        after = np.minimum(rows + 1, self.end[rows] - 1)
        east = ((self.lon[after] - self.lon[rows] + math.pi) % math.tau - math.pi) * math.cos(lat)
        north = self.lat[after] - self.lat[rows]
        return rows[(east * math.sin(now[3]) + north * math.cos(now[3]) > 0) & (self.date[rows] != now[0] // DAY)]

    def _read(self, rows, now, distances, beside, angle, out):
        """Fill `out` with the paths of the flights whose piece after one of `rows` passes by here."""
        if not len(rows):
            return
        index = rows[:, None] + np.arange(ROWS)
        index = np.minimum(index, self.end[rows][:, None] - 1)  # repeats the last position at the end
        x, y = to_frame(self.lat[index].astype(float), self.lon[index].astype(float), (0.0, now[1], now[2], 0.0, 0.0, now[3]))
        dx, dy = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]
        length = np.maximum(dx**2 + dy**2, 1.0)
        u = -(x[:, 0] * dx + y[:, 0] * dy) / length
        side = np.abs(x[:, 0] * dy - y[:, 0] * dx) / np.sqrt(length)
        good = (u > -0.01) & (u < 1.01) & (side < beside) & (np.abs(np.arctan2(dy, dx)) < angle)
        good = np.flatnonzero(good)
        good = good[np.argsort(side[good], kind="stable")]
        _, once = np.unique(self.leg[rows[good]], return_index=True)
        good = good[np.sort(once)][:MAX_PATHS]  # each flight once, the closest first
        for k, g in enumerate(good):
            steps = np.hypot(np.diff(x[g]), np.diff(y[g]))
            along = np.concatenate([[0.0], np.cumsum(steps)])
            passed = u[g] * steps[0]
            at = passed + distances
            # Start from this aircraft: keep the shape of the path, not the distance beside it.
            out[k, :, 0] = np.interp(at, along, x[g]) - (x[g, 0] + u[g] * dx[g])
            out[k, :, 1] = np.interp(at, along, y[g]) - (y[g, 0] + u[g] * dy[g])
            out[k, at > along[-1]] = np.nan


def _cell(lat, lon):
    row = np.floor(np.asarray(lat, float) / CELL).astype(np.int64)
    return row * 100_000 + np.floor(((np.asarray(lon, float) + math.pi) % math.tau) / CELL).astype(np.int64)
