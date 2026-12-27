"""The whole predictor in one piece: network + earlier aircraft + margins (SI units).

    predictor = fit_predictor(windows, memory)
    prediction, margins = predictor(windows)

The margins also use the earlier aircraft. If they all did what the network expects, this one will
probably do it too, and its margin is smaller. If some of them went another way, it is larger.
That is known at the time of the prediction, unlike "this aircraft is going to turn".
"""

from dataclasses import dataclass, replace

import numpy as np

from .model import Corrector, predict, train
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

    def __call__(self, windows):
        """Return positions (examples, horizons, 3) and margins (examples, horizons, 2)."""
        network, paths = predict(self.model, windows), self.memory.ahead(windows)
        prediction = follow_routes(self.blend, network, windows, paths)
        said = earlier_say(network, paths)
        return prediction, np.maximum(self.base(windows), SMALLEST) * self.scale[said, motion_now(windows)]

    def remember(self, memory):
        """The same predictor with newer traffic in its memory. Nothing is trained again."""
        return replace(self, memory=memory)


def earlier_say(network, paths):
    """NOBODY, AGREE or LEAVE for each example."""
    gap = np.linalg.norm(paths - network[:, None, :, :2], axis=-1) / np.array(HORIZONS)
    fastest = np.where(np.isnan(gap), -1.0, gap).max(axis=(1, 2))
    return np.where(fastest < 0, NOBODY, np.where(fastest > LEAVING, LEAVE, AGREE))


def fit_predictor(windows, memory, level=0.95, seed=1, intent=False):
    """Train on aircraft of `windows`. Each step uses aircraft that the ones before did not see."""
    learn, check, rest = split(windows, seed, shares=(0.50, 0.12))
    trust, _, calibration = split(rest, seed + 1, shares=(0.50, 0.0))
    model, _ = train(learn, check, intent=intent)
    blend = fit_blend(predict(model, trust), trust, memory.ahead(trust))
    base = fit_margins(model, learn, check, calibration, level=level)

    network, paths = predict(model, calibration), memory.ahead(calibration)
    ratio = errors(follow_routes(blend, network, calibration, paths), calibration) / np.maximum(base(calibration), SMALLEST)
    return Predictor(model, memory, blend, base, _calibrate(ratio, earlier_say(network, paths), motion_now(calibration), level))


def _calibrate(ratio, said, motion, level):
    scale = np.empty((3, 3, *ratio.shape[1:]))
    for s in range(3):
        for m in range(3):
            # The most precise group that has enough examples.
            choices = ((said == s) & (motion == m), said == s, np.ones(len(said), bool))
            group = next((c for c in choices if c.sum() >= SMALLEST_GROUP), choices[-1])
            scale[s, m] = conformal_quantile(ratio[group], level)
    return scale
