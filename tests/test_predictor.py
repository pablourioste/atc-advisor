import numpy as np

from atc_advisor.prediction import predictor as module
from atc_advisor.prediction.predictor import AGREE, LEAVE, NOBODY, _calibrate, earlier_say, fit_predictor
from atc_advisor.prediction.route_book import RouteBook
from atc_advisor.prediction.routes import RouteMemory
from atc_advisor.prediction.windows import HORIZONS, cut
from test_routes import track


def test_what_the_earlier_aircraft_say():
    network = np.zeros((4, len(HORIZONS), 3))
    paths = np.full((4, 8, len(HORIZONS), 2), np.nan)
    paths[1, 0] = 500.0  # beside, nearly the same
    paths[2, :3] = 0.0
    paths[2, 1, 4] = 5000.0  # one of three goes another way
    paths[3, 0, 0] = 1000.0  # known for one minute only, but it is already leaving
    assert earlier_say(network, paths).tolist() == [NOBODY, AGREE, LEAVE, LEAVE]


def test_each_group_gets_its_own_scale_and_small_ones_use_a_larger_group():
    rng = np.random.default_rng(0)
    said, motion = np.repeat([NOBODY, AGREE, LEAVE], 2000), np.zeros(6000, int)
    motion[:100] = 1  # too few
    size = np.array([1.0, 0.5, 4.0])[said]
    ratio = np.broadcast_to((size * rng.uniform(size=6000))[:, None, None], (6000, 5, 2))
    scale = _calibrate(ratio, said, motion, 0.95)
    assert np.allclose(scale[:, 0, 0, 0], [0.95, 0.475, 3.8], rtol=0.03)
    group = ratio[said == NOBODY, 0, 0]
    assert abs((group <= scale[NOBODY, 1, 0, 0]).mean() - 0.95) < 0.01


def test_margins_hold_and_shrink_when_the_earlier_aircraft_agree(monkeypatch):
    # In one place all go straight on. In the other, half of them turn at a waypoint.
    monkeypatch.setattr(module, "SMALLEST_GROUP", 100)
    rng = np.random.default_rng(1)
    tracks, names = [], []
    for n in range(120):
        turns = n % 2 and rng.random() < 0.5
        t = track(400.0 * n, rng.uniform(220, 240), turn_at=80000.0 if turns else 1e9)
        t[:, 2] += (n % 2) * 0.1
        tracks.append(t)
        names.append(str(n))
    memory, windows = RouteMemory(tracks, names), cut(tracks, names)
    fitted = fit_predictor(windows.pick(windows.now[:, 0] < 400.0 * 90), memory)
    new = windows.pick(windows.now[:, 0] >= 400.0 * 90)
    prediction, margins = fitted(new)
    error = np.linalg.norm((prediction - new.future)[..., :2], axis=-1)
    assert (error <= margins[..., 0]).mean() > 0.90
    unclear = new.now[:, 2] > 0.05
    before = np.abs(new.now[:, 1] * 6371000 - 60000) < 15000
    assert margins[before & unclear, 4, 0].mean() > 2 * margins[before & ~unclear, 4, 0].mean()


def test_remember_changes_only_the_memory():
    tracks, names = [track(400.0 * n) for n in range(12)], [str(n) for n in range(12)]
    fitted = fit_predictor(cut(tracks, names), RouteMemory(tracks, names))
    empty = fitted.remember(RouteMemory(tracks[:1], ["none"]))
    assert empty.model is fitted.model and empty.memory is not fitted.memory


def test_the_routes_of_other_days_show_the_turns_and_shrink_the_margins(monkeypatch):
    """Half of the flights turn at a waypoint. Only their number says which ones."""
    from test_route_book import day

    monkeypatch.setattr(module, "SMALLEST_GROUP", 100)
    rng = np.random.default_rng(2)
    tracks, names, before = [], [], []
    for n in range(120):
        turn_at = 80000.0 if n % 2 else 1e9
        tracks.append(track(4000.0 * n, rng.uniform(220, 240), turn_at=turn_at))
        names.append(f"F{n}")
        before.append((f"F{n}", f"x{n}", track(4000.0 * n, rng.uniform(220, 240), turn_at=turn_at)))
    for t in tracks:
        t[:, 0] += 7 * 86400  # after every day of the book
    windows = cut(tracks, names)
    windows.number = windows.group
    empty, book = RouteMemory(tracks[:1], ["none"]), RouteBook([day(*before)])
    old = windows.pick(np.isin(windows.group, names[:90]))
    new = windows.pick(np.isin(windows.group, names[90:]))
    alone, whole = fit_predictor(old, empty), fit_predictor(old, empty, book=book)
    will_turn = new.pick(np.abs(new.now[:, 1] * 6371000 - 60000) < 15000)
    error = {}
    for name, p in (("alone", alone), ("whole", whole)):
        guess, margin = p(will_turn)
        gap = np.linalg.norm((guess - will_turn.future)[:, 4, :2], axis=1)
        error[name] = gap.mean()
        guess, margin = p(new)
        assert (np.linalg.norm((guess - new.future)[..., :2], axis=-1) <= margin[..., 0]).mean() > 0.90
    assert error["whole"] < 0.35 * error["alone"]
    # Saved without the book and the memory, and used again with them.
    again = whole.remember(None).remember(empty, book)
    assert np.array_equal(again(new)[0], whole(new)[0])
