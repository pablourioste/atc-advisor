"""The wind at any place, from what other aircraft have just measured there (SI units).

Half of the traffic transmits its airspeed and heading, and with them the archive calculates the wind (see
examples/import_wind.py). The wind changes slowly, so the mean of the nearest measurements of the last hour is a good
estimate for everybody. It only uses what was already known at that moment.
"""

import numpy as np
from scipy.spatial import cKDTree

from .routes import _on_the_sphere

# Two measurements are as "far" for 100 km as for 300 m of altitude or half an hour (assumed: checked in wind_report.py).
ACROSS, UP, OLD = 100e3, 300.0, 1800.0
NEAREST = 64
FARTHEST = 3.0


class WindMemory:
    def __init__(self, time, lat, lon, altitude, east, north):
        """Arrays with one measurement in each row. Angles in radians."""
        self.time, self.wind = np.asarray(time, float), np.column_stack([east, north]).astype(float)
        self.tree = cKDTree(self._place(time, lat, lon, altitude))

    @staticmethod
    def _place(time, lat, lon, altitude):
        return np.column_stack([_on_the_sphere(np.asarray(lat), np.asarray(lon)) / ACROSS, np.asarray(altitude) / UP, np.asarray(time) / OLD])

    def at(self, time, lat, lon, altitude, known=None):
        """Wind (examples, 2): where it goes to, east and north. NaN if nobody has measured it near.

        `known` is the moment from which nothing is known yet, by default `time`: ask for a place ahead with the
        time when the aircraft will be there, and `known` now.
        """
        time = np.asarray(time, float)
        known = time if known is None else np.asarray(known, float)
        far, rows = self.tree.query(self._place(np.minimum(time, known), lat, lon, altitude), k=min(NEAREST, len(self.time)), distance_upper_bound=FARTHEST, workers=4)
        far, rows = far.reshape(len(time), -1), rows.reshape(len(time), -1)
        good = np.isfinite(far)
        good[good] = self.time[rows[good]] < np.broadcast_to(known[:, None], rows.shape)[good]
        weight = np.where(good, np.exp(-(np.where(good, far, 0.0) ** 2)) + 1e-9, 0.0)
        total = weight.sum(axis=1)
        value = (weight[..., None] * self.wind[np.where(good, rows, 0)]).sum(axis=1)
        return np.where(total[:, None] > 0, value / np.maximum(total, 1e-12)[:, None], np.nan)


def from_table(table):
    """`WindMemory` of a table with the columns of examples/import_wind.py (degrees)."""
    return WindMemory(table["time"], np.radians(table["lat"]), np.radians(table["lon"]), table["alt"], table["east"], table["north"])
