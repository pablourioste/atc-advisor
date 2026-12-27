"""The whole predictor in one piece: network + routes of other days + earlier aircraft + margins (SI units).

    predictor = fit_predictor(windows, memory)
    prediction, margins = predictor(windows)

The margins also use the earlier aircraft. If they all did what the network expects, this one will
probably do it too, and its margin is smaller. If some of them went another way, it is larger.
That is known at the time of the prediction, unlike "this aircraft is going to turn".

With a `RouteBook` it also knows the routes of other days. It corrects the network in three steps,
from the least to the most specific: everybody on other days, the same flight number on other
days, and the aircraft that passed earlier today. Each step learns when it can be trusted.
"""

from dataclasses import dataclass, replace

import numpy as np

from .model import Corrector, predict, train
from .route_book import RouteBook
from .routes import Blend, RouteMemory, fit_blend, follow_routes
from .uncertainty import Margins, conformal_quantile, errors, fit_margins, motion_now
from .windows import HORIZONS, split

NOBODY, AGREE, LEAVE = 0, 1, 2  # what the earlier aircraft say
LEAVING = 12.0  # [m/s] a path that separates faster from the network's goes another way (2 NM in 5 min)
SMALLEST_GROUP = 300
SMALLEST = 1.0  # [m] or a margin of zero could never be scaled


@dataclass
class Predictor:
    model: Corrector
    memory: RouteMemory
    blend: Blend
    base: Margins  # from the last minute of the aircraft alone
    scale: np.ndarray  # (what the earlier ones say, motion now, horizons, 2)
    book: RouteBook | None = None  # never with the day that is predicted
    habits: tuple | None = None  # the two `Blend`s of the book: everybody, and the same flight number

    def __call__(self, windows):
        """Return positions (examples, horizons, 3) and margins (examples, horizons, 2)."""
        if getattr(self, "habits", None):  # predictors saved before the book existed do not have it
            paths = all_paths(windows, self.book, self.memory)
            prediction = follow_all((*self.habits, self.blend), predict(self.model, windows), windows, paths)
            said = share_leaving(prediction, paths)
            return prediction, np.maximum(self.base(windows), SMALLEST) * self.scale[said, motion_now(windows)]
        network, paths = predict(self.model, windows), self.memory.ahead(windows)
        prediction = follow_routes(self.blend, network, windows, paths)
        said = earlier_say(network, paths)
        return prediction, np.maximum(self.base(windows), SMALLEST) * self.scale[said, motion_now(windows)]

    def remember(self, memory, book=None):
        """The same predictor with newer traffic in its memory. Nothing is trained again."""
        return replace(self, memory=memory, book=book)


def all_paths(windows, book, memory):
    """(everybody on other days, same number on other days, earlier today)."""
    own, others = book.ahead(windows, windows.number)
    return others, own, memory.ahead(windows)


def follow_all(blends, guess, windows, paths):
    for blend, some in zip(blends, paths):
        guess = follow_routes(blend, guess, windows, some)
    return guess


def share_leaving(prediction, paths):
    """0 if nobody passed; 1, 2 or 3 if few, some or many of the ones that did go another way."""
    paths = np.concatenate(paths, axis=1)
    gap = np.linalg.norm(paths - prediction[:, None, :, :2], axis=-1) / np.array(HORIZONS)
    known = ~np.isnan(gap[:, :, 0])
    leaves = (np.where(np.isnan(gap), 0.0, gap).max(axis=2) > LEAVING) & known
    share = leaves.sum(axis=1) / np.maximum(known.sum(axis=1), 1)
    return np.where(known.any(axis=1), 1 + (share > 0.1) + (share > 0.4), 0)


def earlier_say(network, paths):
    """NOBODY, AGREE or LEAVE for each example."""
    gap = np.linalg.norm(paths - network[:, None, :, :2], axis=-1) / np.array(HORIZONS)
    fastest = np.where(np.isnan(gap), -1.0, gap).max(axis=(1, 2))
    return np.where(fastest < 0, NOBODY, np.where(fastest > LEAVING, LEAVE, AGREE))


def fit_predictor(windows, memory, level=0.95, seed=1, intent=False, book=None):
    """Train on aircraft of `windows`. Each step uses aircraft that the ones before did not see."""
    learn, check, rest = split(windows, seed, shares=(0.50, 0.12))
    trust, _, calibration = split(rest, seed + 1, shares=(0.50, 0.0))
    model, _ = train(learn, check, intent=intent)
    base = fit_margins(model, learn, check, calibration, level=level)
    if book is not None:
        guess, blends, paths = predict(model, trust), [], all_paths(trust, book, memory)
        for some in paths:
            blends.append(fit_blend(guess, trust, some))
            guess = follow_routes(blends[-1], guess, trust, some)
        paths = all_paths(calibration, book, memory)
        prediction = follow_all(blends, predict(model, calibration), calibration, paths)
        ratio = errors(prediction, calibration) / np.maximum(base(calibration), SMALLEST)
        scale = _calibrate(ratio, share_leaving(prediction, paths), motion_now(calibration), level, groups=4)
        return Predictor(model, memory, blends[2], base, scale, book, tuple(blends[:2]))
    blend = fit_blend(predict(model, trust), trust, memory.ahead(trust))

    network, paths = predict(model, calibration), memory.ahead(calibration)
    ratio = errors(follow_routes(blend, network, calibration, paths), calibration) / np.maximum(base(calibration), SMALLEST)
    return Predictor(model, memory, blend, base, _calibrate(ratio, earlier_say(network, paths), motion_now(calibration), level))


def _calibrate(ratio, said, motion, level, groups=3):
    scale = np.empty((groups, 3, *ratio.shape[1:]))
    for s in range(groups):
        for m in range(3):
            # The most precise group that has enough examples.
            choices = ((said == s) & (motion == m), said == s, np.ones(len(said), bool))
            group = next((c for c in choices if c.sum() >= SMALLEST_GROUP), choices[-1])
            scale[s, m] = conformal_quantile(ratio[group], level)
    return scale
