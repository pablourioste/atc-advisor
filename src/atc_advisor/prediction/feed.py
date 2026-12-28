"""Do the positions arrive with the right time? A check of the data, without any network (SI units).

On 18 December 2026, at 16 and 20 h UTC, the recordings had wrong clocks: the aircraft were on their
line, but seconds before or after the place that their own speed said. No prediction can be precise
with that, and the margins did not hold. An aircraft cannot tell if it is only one bad receiver, but
the whole feed can:

    clock error of an aircraft = how much (distance flown - its own speed x time) changes in the last minute, / speed

In 5-minute blocks of 43 normal hours, up to 16 % of the aircraft had more than 0.5 s. In the two bad hours, from 28
to 83 % (examples/feed_report.py). LIMIT was chosen between them with 8 of those hours; there are only two bad ones.

A feed with wrong clocks is not used in silence: the margins of everybody grow with the clock error, and
`bad_feed` says so, for the screen and for the person.
"""

import numpy as np

from .windows import STEP

LATE = 0.5  # s
LIMIT = 0.25  # share of the aircraft with more than LATE
ENOUGH = 30  # aircraft needed to judge the feed
BLOCK = 300.0  # s that are judged together


def clock_error(windows):
    """Seconds, one for each example. Only uses the last minute."""
    past = windows.past
    flown = np.hypot(np.diff(past[:, :, 0]), np.diff(past[:, :, 1]))
    said = (past[:, 1:, 3] + past[:, :-1, 3]) / 2 * STEP
    gap = np.concatenate([np.zeros((len(past), 1)), np.cumsum(flown - said, axis=1)], axis=1)
    return np.ptp(gap, axis=1) / past[:, -1, 3]


def bad_feed(windows):
    """True for the examples of the moments in which the clocks of the whole feed are wrong."""
    return _judge(windows, clock_error(windows))[0]


def more_margin(windows):
    """Metres to add to the horizontal margins: 0 for everybody if the clocks are right."""
    return _judge(windows, clock_error(windows))[1] * windows.past[:, -1, 3]


def _judge(windows, late):
    bad, seconds = np.zeros(len(windows), bool), np.zeros(len(windows))
    block = windows.now[:, 0] // BLOCK
    for b in np.unique(block):
        here = block == b
        if here.sum() >= ENOUGH and (late[here] > LATE).mean() > LIMIT:
            bad[here] = True
            # Where it will be is measured with the same clocks, so also the ones that look right get it.
            seconds[here] = np.maximum(late[here], np.quantile(late[here], 0.95))
    return bad, seconds
