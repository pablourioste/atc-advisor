"""One network that sees the paths of the others and chooses among them (SI units).

`predictor.Predictor` first predicts from the last minute, and then corrects that with the routes in
three steps. Each step sees only the median of its paths: if half of the flights turn and half go
straight on, the median is a path that nobody flew. Here the network sees every path:

    prediction = w0 (physics + correction) + w1 path1 + w2 path2 + ...      w >= 0, sum = 1

The weights come from a softmax, one for each horizon, and depend on the last minute of the aircraft
and on the shape and the source of each path. So a prediction is close to paths that somebody really
flew, unless the last minute says something else. Without any path only the correction is left.
Left and right are mirror images, as in `model.Corrector`.

    fitted = fit_choosers(windows, gaps_of(windows, all_paths(windows, book, memory)))
    predictor = fitted[0.99].remember(memory, book)
    prediction, margins = predictor(windows)
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from .feed import more_margin
from .model import MIRROR, MIRROR_OUT, N_EXTRA, TARGET_SCALE, inputs, start_from, up_to_selected
from .predictor import SMALLEST, _calibrate, all_paths, share_leaving
from .route_book import MAX_PATHS as OF_OTHER_DAYS
from .route_book import RouteBook
from .routes import MAX_PATHS as OF_TODAY
from .routes import RouteMemory
from .uncertainty import SIZE, errors, motion_now, pinball
from .wind import WindMemory
from .wind_push import WindPush, fit_push
from .windows import HORIZONS, N_PAST

H = len(HORIZONS)
SOURCES = (OF_OTHER_DAYS, OF_OTHER_DAYS, OF_TODAY)  # everybody and the same number on other days; earlier today
FORGET = 0.1  # share of the training examples that lose each source, to learn to live without it
BATCH = 1024
SHARES = (0.70, 0.76, 0.88)  # aircraft up to here: network, when to stop, margins; the rest, calibration


class Chooser(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.register_buffer("source", torch.eye(3).repeat_interleave(torch.tensor(SOURCES), dim=0))
        self.state = _two_layers(N_PAST * 6 + N_EXTRA[True], hidden)
        self.path = _two_layers(H * 3 + 3, hidden)
        self.score = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, H))
        self.alone = nn.Linear(hidden, H)
        self.correct = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * H))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, past, extra, gap, known):
        """Return (scaled correction of the physics, weights of [the aircraft alone, path 1, path 2...]).

        `gap` is path - physics [km], shape (examples, paths, horizons, 2), and `known` its mask.
        """
        one, w1 = self._raw(past, extra, gap, known)
        other, w2 = self._raw(past * MIRROR, extra, gap * MIRROR[:2], known)
        return (one + other * MIRROR_OUT) / 2, (w1 + w2) / 2

    def _raw(self, past, extra, gap, known):
        state = self.state(torch.cat([past.flatten(1), extra], dim=1))
        # Most of the places are empty, so only the paths that exist go through the network.
        example, place = known.any(-1).nonzero(as_tuple=True)
        g, k = gap[example, place], known[example, place]
        small = torch.sign(g) * torch.log1p(2 * g.abs())
        path = self.path(torch.cat([small.flatten(1), k.float(), self.source[place]], dim=1))
        count = torch.zeros(len(past)).index_add(0, example, torch.ones(len(example)))
        mean = torch.zeros_like(state).index_add(0, example, path) / count.clamp(min=1)[:, None]
        score = self.score(torch.cat([path, state[example], mean[example]], dim=1)).masked_fill(~k, -1e4)
        table = torch.full(known.shape, -1e4).index_put((example, place), score)
        weight = torch.softmax(torch.cat([self.alone(state)[:, None], table], dim=1), dim=1)
        time = torch.arange(1.0, H + 1)[None, :, None]
        out = self.correct(torch.cat([state, mean], dim=1)).reshape(len(past), H, 3) * time
        route = (weight[:, 1:, :, None] * gap).sum(dim=1)
        return torch.cat([out[..., :2] + route, out[..., 2:]], dim=-1), weight


class ChoiceMargins(nn.Module):
    """The size of the error, from the last minute and from how much the chosen paths disagree."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(_two_layers(N_PAST * 6 + N_EXTRA[True] + 3 * H, hidden), nn.Linear(hidden, 2 * H))
        self.register_buffer("largest", torch.full((H, 2), float("inf")))  # error of the training, scaled

    def forward(self, past, extra, doubt):
        both = (torch.cat([p.flatten(1), extra, doubt], dim=1) for p in (past, past * MIRROR))
        return torch.exp(sum(self.net(x) for x in both) / 2).reshape(len(past), H, 2)


@dataclass
class ChoicePredictor:
    """Used like `predictor.Predictor`: call it with windows, and give it new traffic with `remember`."""

    net: Chooser
    margins: ChoiceMargins
    scale: np.ndarray  # (how many of the others leave, motion now, horizons, 2)
    memory: RouteMemory | None = None
    book: RouteBook | None = None  # never with the day that is predicted
    push: WindPush | None = None
    wind: WindMemory | None = None  # without it, the prediction is the one of the network alone

    def __call__(self, windows):
        """Return positions (examples, horizons, 3) and margins (examples, horizons, 2)."""
        return self.with_paths(windows, all_paths(windows, self.book, self.memory))

    def with_paths(self, windows, paths):
        prediction, doubt = choose(self.net, windows, gaps_of(windows, paths))
        prediction = _pushed(prediction, windows, self.push, self.wind)
        size = np.maximum(_size(self.margins, windows, doubt), SMALLEST)
        size = size * self.scale[share_leaving(prediction, paths), motion_now(windows)]
        size[..., 0] += more_margin(windows)[:, None]  # 0, unless the clocks of the whole feed are wrong
        return prediction, size

    def remember(self, memory, book=None, wind=None):
        return replace(self, memory=memory, book=book, wind=wind)


def choose(net, windows, gaps):
    """Return positions (examples, horizons, 3) and the doubt that the margins need."""
    net.eval()
    moves, doubts = [], []
    past, extra = inputs(windows, intent=True)
    with torch.no_grad():
        for rows in torch.arange(len(windows)).split(4096):
            gap, known = _tensors(gaps, rows)
            move, weight = net(past[rows], extra[rows], gap, known)
            # Mean distance from the chosen paths to the prediction, weight of the aircraft alone, paths known.
            away = (gap - move[:, None, :, :2]).norm(dim=-1)
            spread = (weight[:, 1:] * away).sum(dim=1)
            moves.append(move)
            doubts.append(torch.cat([torch.log1p(5 * spread), weight[:, 0], known.sum(dim=1) / 10], dim=1))
    prediction = start_from(windows, True) + (torch.cat(moves) * TARGET_SCALE).numpy().astype(float)
    return up_to_selected(prediction, windows), torch.cat(doubts)


def fit_choosers(windows, gaps, levels=(0.95, 0.99), seed=1, epochs=15, hidden=128, tell=None, net=None, wind=None):
    """Train one network (or take `net`, trained before with the same examples and seed) and, for each level, its
    margins. With `wind`, a `WindMemory` of the same days, it also learns what the wind ahead changes.
    Return {level: ChoicePredictor}, without memory.

    The network, the margins and the calibration learn from different aircraft.
    """
    aircraft, which = np.unique(windows.group, return_inverse=True)
    place = np.random.default_rng(seed).permutation(len(aircraft))[which] / len(aircraft)
    parts = []
    for low, high in zip((0.0, *SHARES), (*SHARES, 1.0)):
        mask = (place >= low) & (place < high)
        parts.append((windows.pick(mask), gaps[mask]))
    learn, check, (seen, some), (new, others) = parts
    net = net or train_chooser(*learn, *check, epochs=epochs, hidden=hidden, tell=tell)
    guess, doubt = choose(net, seen, some)
    prediction, unsure = choose(net, new, others)
    push = None
    if wind is not None:
        push = fit_push(learn[0], choose(net, *learn)[0], wind, check[0], choose(net, *check)[0])
        guess, prediction = _pushed(guess, seen, push, wind), _pushed(prediction, new, push, wind)
    paths = [start_from(new, True)[:, None, :, :2] + 1000 * others.astype(np.float32)]
    result = {}
    for level in levels:
        sizes = _train_margins(seen, doubt, errors(guess, seen), level)
        ratio = errors(prediction, new) / np.maximum(_size(sizes, new, unsure), SMALLEST)
        scale = _calibrate(ratio, share_leaving(prediction, paths), motion_now(new), level, groups=4)
        result[level] = ChoicePredictor(net, sizes, scale, push=push)
    return result


def _pushed(prediction, windows, push, wind):
    return prediction if push is None or wind is None else push.correct(windows, prediction, wind)


def train_chooser(windows, gaps, check, check_gaps, seed=0, epochs=15, hidden=128, rate=2e-3, tell=None):
    """Keep the weights that are best on the aircraft of `check`."""
    torch.manual_seed(seed)
    net = Chooser(hidden)
    sets = []
    for w, g in ((windows, gaps), (check, check_gaps)):
        goal = torch.tensor(w.future - start_from(w, True), dtype=torch.float32) / TARGET_SCALE
        sets.append((*inputs(w, intent=True), g, goal))
    past, extra, gaps, goal = sets[0]
    size = min(BATCH, max(32, len(windows) // 50))  # with few examples, smaller batches: at least some steps
    steps = max(1, len(windows) // size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps * epochs, pct_start=0.1)
    source = net.source.argmax(dim=1)
    best, best_weights = float("inf"), None
    for epoch in range(epochs):
        net.train()
        for rows in torch.randperm(len(windows))[: steps * size].chunk(steps):
            gap, known = _tensors(gaps, rows)
            known &= (torch.rand(len(rows), 3) > FORGET)[:, source, None]
            gap = gap * known[..., None]
            loss = _loss(net(past[rows], extra[rows], gap, known)[0], goal[rows]).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        net.eval()
        x, e, g, y = sets[1]
        with torch.no_grad():
            parts = [_loss(net(x[r], e[r], *_tensors(g, r))[0], y[r]) for r in torch.arange(len(x)).split(4096)]
        value = torch.cat(parts).mean().item()
        if tell:
            tell(epoch + 1, value)
        if value < best:
            best, best_weights = value, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_weights)
    return net


def _train_margins(windows, doubt, error, level, seed=0, epochs=40, patience=6):
    torch.manual_seed(seed)
    net = ChoiceMargins()
    learn = torch.tensor(np.unique(windows.group, return_inverse=True)[1] % 5 > 0)  # one of each five says when to stop
    past, extra = inputs(windows, intent=True)
    goal = torch.tensor(error, dtype=torch.float32) / SIZE
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rows, check = learn.nonzero()[:, 0], (~learn).nonzero()[:, 0]
    best, best_weights, waited = float("inf"), None, 0
    for _ in range(epochs):
        for some in rows[torch.randperm(len(rows))].split(512):
            loss = pinball(net(past[some], extra[some], doubt[some]), goal[some], level)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            value = pinball(net(past[check], extra[check], doubt[check]), goal[check], level).item()
        if value < best:
            best, waited, best_weights = value, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited > patience:
                break
    net.load_state_dict(best_weights)
    net.largest = goal.amax(dim=0)
    return net


def _size(net, windows, doubt):
    """The size [m]. An aircraft unlike all the others could get thousands of miles from the exponential:
    it never gets more than the largest error of the training."""
    with torch.no_grad():
        size = torch.minimum(net(*inputs(windows, intent=True), doubt), net.largest)
    return (size * SIZE).numpy().astype(float)


def _loss(out, goal):
    """The mean distance, the same measure used to judge it, and the usual one for the altitude."""
    flat = torch.sqrt(((out - goal)[..., :2] ** 2).sum(dim=-1) + 1e-3)
    return (flat + nn.functional.huber_loss(out[..., 2], goal[..., 2], delta=0.5, reduction="none")).mean(dim=1)


def gaps_of(windows, paths):
    """Path - physics [km]. Half precision: these arrays are the largest ones of the training."""
    start = start_from(windows, True)[:, None, :, :2]
    return np.concatenate([((p - start) / 1000).astype(np.float16) for p in paths], axis=1)


def _tensors(gaps, rows):
    gap = torch.tensor(gaps[rows.numpy()].astype(np.float32))
    known = ~torch.isnan(gap[..., 0])
    return torch.where(known[..., None], gap, 0.0), known


def _two_layers(inside, hidden):
    return nn.Sequential(nn.Linear(inside, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
