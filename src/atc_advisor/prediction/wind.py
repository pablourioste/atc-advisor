"""The wind at any place, from what other aircraft have just measured there (SI units).

Half of the traffic transmits its airspeed and heading, and with them the archive calculates the wind (see
examples/import_wind.py). The wind changes slowly, so the nearest measurements of the last hour are a good estimate for
everybody. It only uses what was already known at that moment.

Some messages are decoded wrongly and give winds of 100 m/s where there is almost none. So the estimate is a median, and
`plausible` rejects the measurements that imply an impossible temperature.
"""

import numpy as np
from scipy.spatial import cKDTree

from .routes import _on_the_sphere

# Two measurements are as "far" for 100 km as for 300 m of altitude or half an hour (assumed).
ACROSS, UP, OLD = 100e3, 300.0, 1800.0
NEAREST = 64
FARTHEST = 3.0
WARMEST = 30.0  # K away from the standard atmosphere: more is an error (assumed: 99.8 % of the real ones are within 22 K)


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
        found = self.wind[np.where(good, rows, 0)]
        value = np.column_stack([_median(found[..., k], weight) for k in (0, 1)])
        return np.where(good.any(axis=1)[:, None], value, np.nan)


def _median(values, weight):
    """Weighted median of each row, between the two middle ones, so that it changes smoothly."""
    order = np.argsort(values, axis=1)
    values, weight = np.take_along_axis(values, order, 1), np.take_along_axis(weight, order, 1)
    total = np.cumsum(weight, axis=1)
    middle = total - weight / 2  # where the centre of each one is
    half = total[:, -1:] / 2
    # The ones without weight never count: they are moved out of the way, to the nearest useful neighbour.
    useful = weight > 0
    low = np.where(useful & (middle <= half), middle, -np.inf).argmax(axis=1)
    high = np.where(useful & (middle >= half), middle, np.inf).argmin(axis=1)
    row = np.arange(len(values))
    a, b = middle[row, low], middle[row, high]
    part = np.where(b > a, (half[:, 0] - a) / np.where(b > a, b - a, 1.0), 0.0)
    return values[row, low] + part * (values[row, high] - values[row, low])


def plausible(altitude, tas, mach):
    """False for the measurements without Mach, or whose airspeed and Mach imply an impossible temperature."""
    with np.errstate(divide="ignore", invalid="ignore"):
        temperature = (np.asarray(tas, float) / np.asarray(mach, float)) ** 2 / (1.4 * 287.05)
    standard = np.maximum(288.15 - 0.0065 * np.asarray(altitude, float), 216.65)
    return np.abs(temperature - standard) <= WARMEST  # False too for NaN


def from_table(table):
    """`WindMemory` of a table with the columns of examples/import_wind.py (degrees), without the wrong measurements."""
    table = table[plausible(table["alt"], table["tas"], table["mach"])]
    return WindMemory(table["time"], np.radians(table["lat"]), np.radians(table["lon"]), table["alt"], table["east"], table["north"])
