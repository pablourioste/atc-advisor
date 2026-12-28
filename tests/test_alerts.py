import math

import numpy as np
import pytest

from atc_advisor.alerts import RED, YELLOW, find_alerts
from atc_advisor.conflict import time_to_conflict
from atc_advisor.engine import Airspace, Flight, State
from atc_advisor.prediction.windows import EARTH, HORIZONS, N_PAST, Windows, constant_velocity
from atc_advisor.rules import EN_ROUTE, Minima
from atc_advisor.separation import find_conflicts
from atc_advisor.units import FT, NM

V = 230.0
NONE = np.zeros((2, len(HORIZONS), 2))


def observed(*aircraft):
    """Straight flights given as (east, north, altitude, heading, vertical rate).

    Around the equator, where a flat map of 40 km has errors of less than one metre.
    """
    n = len(aircraft)
    past, now = np.zeros((n, N_PAST, 6)), np.zeros((n, 4))
    for i, (x, y, _, heading, climb) in enumerate(aircraft):
        past[i, :, 3], past[i, :, 5] = V, climb
        now[i] = 0, y / EARTH, x / EARTH, heading
    altitude = np.array([a[2] for a in aircraft], float)
    return Windows(past, altitude, np.zeros((n, len(HORIZONS), 3)), np.array(list("ABCDEF")[:n]), now)


def alerts(w, margins=NONE, **options):
    return find_alerts(w, constant_velocity(w), margins, **options)


def test_head_on_between_two_predicted_instants():
    # They meet after 90 s and are 7.5 NM apart at 60 and at 120 s: the instants alone miss it.
    w = observed((-90 * V, 0, 10000, math.pi / 2, 0), (90 * V, 0, 10000, -math.pi / 2, 0))
    (alert,) = alerts(w)
    assert alert.level == RED
    assert alert.start == pytest.approx(90 - 5 * NM / (2 * V), abs=0.2)


def test_the_answer_is_that_of_the_exact_detector():
    # The local plane is an approximation, so cases that depend on 5 m may go either way.
    rng = np.random.default_rng(0)
    found = 0
    for _ in range(1000):
        rows = [
            (*rng.uniform(-40000, 40000, 2), rng.uniform(9500, 10500), rng.uniform(0, 6.28), rng.uniform(-5, 5))
            for _ in range(2)
        ]
        states = [v for x, y, z, h, c in rows for v in ([x, y, z], [V * math.sin(h), V * math.cos(h), c])]
        smaller, larger = (
            time_to_conflict(*states, look_ahead=300, horizontal_min=5 * NM + d) for d in (-5, 5)
        )
        ours = alerts(observed(*rows))
        if smaller is not None:
            (alert,) = ours
            assert alert.level == RED
            assert larger - 0.1 <= alert.start <= smaller + 0.1
            found += 1
        elif larger is None:
            assert ours == []
    assert found > 40


def test_yellow_needs_the_margin_and_is_only_for_the_next_minutes():
    # Parallel flights 7 NM apart.
    w = observed((0, 0, 10000, 0, 0), (7 * NM, 0, 10000, 0, 0))
    assert alerts(w) == []
    margins = np.zeros((2, len(HORIZONS), 2))
    margins[:, :, 0] = 2 * NM  # both together: 2.8 NM
    (alert,) = alerts(w, margins)
    assert alert.level == YELLOW
    late = margins.copy()
    late[:, :2] = 0  # uncertain only after three minutes
    assert alerts(w, late) == []


def test_vertical_margin():
    w = observed((0, 0, 10000, 0, 0), (0, 5000, 10000 + 1200 * FT, 0, 0))
    assert alerts(w) == []
    margins = np.zeros((2, len(HORIZONS), 2))
    margins[:, :, 1] = 200 * FT
    assert alerts(w, margins)[0].level == YELLOW


def test_both_margins_share_one_budget():
    margins = np.zeros((2, len(HORIZONS), 2))
    margins[:] = 4 * NM / math.sqrt(2), 800 * FT / math.sqrt(2)  # of the pair: 4 NM and 800 ft
    # 1 NM and 200 ft too many: a quarter of each margin, half of the budget (and a bit, to be below the minima).
    (alert,) = alerts(observed((0, 0, 10000, 0, 0), (5.9 * NM, 0, 10000 + 1190 * FT, 0, 0)), margins)
    assert alert.level == YELLOW and alert.need == pytest.approx(0.5)
    # 3 NM and 600 ft too many: it would take three quarters of both at the same time.
    assert alerts(observed((0, 0, 10000, 0, 0), (7.9 * NM, 0, 10000 + 1590 * FT, 0, 0)), margins) == []
    # Only one of the two, however large, is still an alert.
    (alert,) = alerts(observed((0, 0, 10000, 0, 0), (8.9 * NM, 0, 10000, 0, 0)), margins)
    assert alert.need == pytest.approx(1.0)


def test_red_goes_first():
    w = observed(
        (0, 0, 10000, 0, 0), (7 * NM, 0, 10000, 0, 0), (0, 200 * V, 10000, math.pi, 0)
    )
    margins = np.full((3, len(HORIZONS), 2), 1.5 * NM)
    margins[:, :, 1] = 0
    found = alerts(w, margins)
    assert [a.level for a in found][0] == RED
    assert YELLOW in [a.level for a in found]


def test_other_rules_can_be_used_without_changing_the_code():
    smaller = Minima(3 * NM, 1000 * FT)
    w = observed((0, 0, 10000, 0, 0), (4 * NM, 0, 10000, 0, 0))
    assert alerts(w)[0].level == RED
    assert alerts(w, minima=smaller) == []

    pair = [Flight.cruising(i, State(x, 0, 10000, V, 0.0)) for i, x in (("A", 0), ("B", 4 * NM))]
    assert find_conflicts(Airspace(pair), 60)
    assert find_conflicts(Airspace(pair), 60, minima=smaller) == []
    with pytest.raises(ValueError):
        Minima(0, 1)
    assert EN_ROUTE.horizontal == 5 * NM
