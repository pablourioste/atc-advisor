"""The recorded traffic behind the screen, with invented tracks and a predictor of straight lines."""

import math

import numpy as np
import pytest

from atc_advisor.prediction.windows import EARTH, constant_velocity
from atc_advisor.ui.recorded import Recorded
from atc_advisor.units import FT, NM

EAST, WEST = math.pi / 2, 3 * math.pi / 2


def track(x, altitude, course, start=0, rows=60, speed=230.0):
    """Along the equator, from x metres."""
    t = start + 10.0 * np.arange(rows)
    lon = (x + math.sin(course) * speed * (t - start)) / EARTH
    return np.column_stack([t, 0 * t, lon, 0 * t + altitude, 0 * t + speed, 0 * t + course, 0 * t])


def straight(windows):
    assert np.isnan(windows.future).all(), "the predictor can see the future"
    return constant_velocity(windows), np.zeros((len(windows), 5, 2))


def recorded(*tracks):
    return Recorded(list(tracks), [f"T{n}" for n in range(len(tracks))], {"x": straight})


def test_head_on_is_red_and_really_happened():
    level = 35000 * FT
    traffic = recorded(track(0, level, EAST), track(100_000, level, WEST))
    aircraft, alerts = traffic.moment(100)
    (found,) = alerts["x"]
    # 100 km less 46 km already flown, until 5 NM, closing at 460 m/s
    assert found["alert"].level == "red" and found["alert"].start == pytest.approx((54000 - 5 * NM) / 460, abs=1)
    assert found["now"]["distance"] == pytest.approx(54000, rel=1e-3)
    assert found["really"]["distance"] < 5 * NM and found["really"]["complete"]
    assert len(aircraft) == 2 and all(a["path"].shape == (5, 2) for a in aircraft)


def test_a_thousand_feet_with_the_error_of_the_data_is_legal():
    traffic = recorded(track(0, 35000 * FT, EAST), track(100_000, 35950 * FT, WEST))
    assert traffic.moment(100)[1]["x"] == []


def test_the_alert_can_be_false():
    level = 35000 * FT
    climbs = track(100_000, level, WEST)
    climbs[12:, 3] += 2000 * FT
    (found,) = recorded(track(0, level, EAST), climbs).moment(100)[1]["x"]
    assert found["alert"].level == "red"
    assert found["really"]["height"] >= 900 * FT or found["really"]["distance"] >= 5 * NM


def test_new_and_leaving_aircraft():
    level = 35000 * FT
    new, leaving = track(0, level, EAST, start=80), track(100_000, level, WEST, rows=15)
    aircraft, alerts = recorded(track(-30_000, level, EAST), new, leaving).moment(100)
    paths = {a["id"]: a["path"] for a in aircraft}
    assert paths["T1"] is None and paths["T2"] is not None  # one is not watched yet, the other still is
    assert not any(a["really"]["complete"] for a in alerts["x"] if "T2" in (a["alert"].a, a["alert"].b))


def test_a_red_alert_gets_a_proposal_that_starts_where_the_aircraft_is():
    pytest.importorskip("openap")
    level = 35000 * FT
    traffic = recorded(track(0, level, EAST), track(150_000, level, WEST))
    traffic.predictors["95"] = straight
    advice, paths = traffic.proposal(100, "T0", "T1")
    assert advice.plans and len(paths) == len(advice.plans)
    for plan, flown in zip(advice.plans, paths):
        assert set(flown) == set(plan.manoeuvres)
        for name, line in flown.items():
            row = traffic.tracks[int(name[1])][10]
            assert np.linalg.norm(line[0] - row[1:3]) * EARTH < 50
            assert np.linalg.norm(line[1] - row[1:3]) * EARTH == pytest.approx(2300, rel=0.02)
    assert traffic.proposal(100, "T0", "T9") is None
    assert not traffic.wrong_clocks(100)
