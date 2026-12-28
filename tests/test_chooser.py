import math

import numpy as np
import torch

from atc_advisor.prediction import predictor as module
from atc_advisor.prediction.chooser import SOURCES, Chooser, choose, fit_choosers, gaps_of
from atc_advisor.prediction.model import MIRROR, MIRROR_OUT, start_from
from atc_advisor.prediction.predictor import all_paths
from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import HORIZONS, cut
from test_route_book import day
from test_routes import track

H = len(HORIZONS)


def some(n=6, seed=0):
    torch.manual_seed(seed)
    known = torch.rand(n, sum(SOURCES), H) > 0.5
    known[0] = False
    return torch.randn(n, 7, 6), torch.randn(n, 5), torch.randn(n, sum(SOURCES), H, 2) * known[..., None], known


def awake(seed=0):
    torch.manual_seed(seed)
    net = Chooser(16)
    torch.nn.init.normal_(net.correct[-1].weight)
    return net


def test_left_and_right_are_mirror_images():
    net, (past, extra, gap, known) = awake(), some()
    out, weight = net(past, extra, gap, known)
    other, same = net(past * MIRROR, extra, gap * MIRROR[:2], known)
    assert torch.allclose(other, out * MIRROR_OUT, atol=1e-5) and torch.allclose(same, weight, atol=1e-6)


def test_the_weights_are_shares_and_a_path_that_does_not_exist_has_none():
    past, extra, gap, known = some()
    _, weight = awake()(past, extra, gap, known)
    assert torch.allclose(weight.sum(dim=1), torch.ones(6, H), atol=1e-5) and (weight >= 0).all()
    assert (weight[:, 1:][~known] == 0).all()
    assert torch.allclose(weight[0, 0], torch.ones(H))  # nobody passed: the aircraft alone


def test_the_order_of_the_paths_of_one_source_does_not_matter():
    net, (past, extra, gap, known) = awake(), some()
    order = torch.arange(sum(SOURCES))
    order[: SOURCES[0]] = order[: SOURCES[0]].flip(0)
    assert torch.allclose(net(past, extra, gap, known)[0], net(past, extra, gap[:, order], known[:, order])[0], atol=1e-5)


def test_without_training_and_without_paths_it_is_the_physics():
    tracks, names = [track(0.0)], ["a"]
    windows = cut(tracks, names)
    empty = np.full((len(windows), sum(SOURCES), H, 2), np.nan)
    guess, _ = choose(Chooser(16), windows, gaps_of(windows, [empty]))
    assert np.allclose(guess[..., :2], start_from(windows, True)[..., :2], atol=1e-3)


def flights(rng, both_ways, start, tag):
    """The flights with an odd number turn at a waypoint. With `both_ways` a flight does it on some days only."""
    result = []
    for n in range(150):
        turns = rng.random() < 0.5 if both_ways else n % 2
        result.append((f"F{n}", f"{tag}{n}", track(start + 4000.0 * n, rng.uniform(220, 240), turn_at=80000.0 if turns else 1e9)))
    return result


def test_the_same_flight_number_shows_the_turn_and_the_margins_hold(monkeypatch):
    monkeypatch.setattr(module, "SMALLEST_GROUP", 100)
    rng = np.random.default_rng(2)
    book = RouteBook([day(*flights(rng, False, 0.0, "x"))])
    today = flights(rng, False, 7 * 86400.0, "y")
    tracks, names = [t for *_, t in today], [f for f, *_ in today]
    windows, empty = cut(tracks, names), RouteMemory(tracks[:1], ["none"])
    windows.number = windows.group
    old, new = (windows.pick(np.isin(windows.group, some)) for some in (names[:110], names[110:]))
    fitted = fit_choosers(old, gaps_of(old, all_paths(old, book, empty)), epochs=40, hidden=32)
    assert fitted[0.95].net is fitted[0.99].net
    before = np.abs(new.now[:, 1] * 6371000 - 60000) < 15000
    alone = np.linalg.norm((start_from(new, True) - new.future)[before, 4, :2], axis=1).mean()
    inside = {}
    for level, p in fitted.items():
        guess, margins = p.remember(empty, book)(new)
        gap = np.linalg.norm((guess - new.future)[..., :2], axis=-1)
        assert gap[before, 4].mean() < 0.35 * alone
        inside[level] = (gap <= margins[..., 0]).mean()
    assert inside[0.95] > 0.88 and inside[0.99] > 0.95


def test_the_doubt_makes_the_margin_larger_where_the_paths_disagree(monkeypatch):
    """Nobody can know who turns. Before the waypoint the margin must be much larger than after it."""
    monkeypatch.setattr(module, "SMALLEST_GROUP", 100)
    rng = np.random.default_rng(3)
    book = RouteBook([day(*flights(rng, True, k * 86400.0 * 7, f"{k}x")) for k in range(3)])
    today = flights(rng, True, 28 * 86400.0, "y")
    tracks, names = [t for *_, t in today], [f for f, *_ in today]
    windows, empty = cut(tracks, names), RouteMemory(tracks[:1], ["none"])
    windows.number = np.full(len(windows), "")
    p = fit_choosers(windows, gaps_of(windows, all_paths(windows, book, empty)), levels=(0.95,), epochs=20, hidden=32)[0.95]
    _, margins = p.remember(empty, book)(windows)
    strange = windows.pick(np.arange(len(windows)))
    strange.past = strange.past * 40.0  # nothing like the training: large margins, but not absurd
    _, wide = p.remember(empty, book)(strange)
    assert (wide <= p.margins.largest.numpy() * [1000, 100] * p.scale.max(axis=(0, 1)) + 1e-3).all()
    place = windows.now[:, 1] * 6371000
    before, after = np.abs(place - 60000) < 15000, (place > 90000) & (np.abs(windows.now[:, 3]) < math.radians(1))
    assert np.median(margins[before, 4, 0]) > 3 * np.median(margins[after, 4, 0])


def test_the_wind_is_used_only_if_it_is_there(monkeypatch):
    """Each flight, one every 4000 s, has a tail wind that grows at its own rate."""
    monkeypatch.setattr(module, "SMALLEST_GROUP", 100)
    rng = np.random.default_rng(4)
    rate = rng.uniform(-0.1, 0.1, 200)

    class Growing:
        def at(self, time, lat, lon, altitude, known=None):
            return np.column_stack([np.zeros(len(time)), rate[(time // 4000).astype(int)] * (time % 4000)])

    windows = cut([track(k * 4000.0, rng.uniform(220, 240), turn_at=1e9) for k in range(200)], [f"{k}" for k in range(200)])
    windows.future[..., 0] += rate[(windows.now[:, 0] // 4000).astype(int)][:, None] * np.array(HORIZONS) ** 2 / 2
    paths = [np.full((len(windows), sum(SOURCES), H, 2), np.nan)]
    p = fit_choosers(windows, gaps_of(windows, paths), levels=(0.95,), epochs=5, hidden=16, wind=Growing())[0.95]
    without, _ = p.with_paths(windows, paths)
    guess, margins = p.remember(None, wind=Growing()).with_paths(windows, paths)
    error, worse = (np.linalg.norm((g - windows.future)[..., :2], axis=-1) for g in (guess, without))
    assert error[:, 4].mean() < 0.6 * worse[:, 4].mean()
    assert (error <= margins[..., 0]).mean() > 0.93
    assert np.allclose(without, choose(p.net, windows, gaps_of(windows, paths))[0])
