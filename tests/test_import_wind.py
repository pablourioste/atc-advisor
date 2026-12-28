import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from import_wind import winds  # noqa: E402


def raw(*points):
    trace = [[t, 45.0, 1.0, alt, 450.0, 90.0, 0, 0, more] for t, alt, more in points]
    return gzip.compress(json.dumps({"icao": "a", "timestamp": 1000, "trace": trace}).encode())


def test_a_west_wind_pushes_to_the_east_and_only_one_row_a_minute():
    west = {"ws": 100, "wd": 270, "tas": 450, "mach": 0.78}
    rows = winds([raw((0, 35000, west), (30, 35000, west), (60, 35000, west))])
    assert [r[1] for r in rows] == [1000, 1060]
    assert rows[0][5] == pytest.approx(51.44, abs=0.01) and rows[0][6] == pytest.approx(0, abs=0.01)


def test_low_turning_and_impossible_ones_are_left_out():
    wind = {"ws": 50, "wd": 270, "tas": 450}
    assert not winds([raw((0, 5000, wind), (100, 35000, wind | {"roll": 20}), (200, 35000, wind | {"ws": 400}), (300, "ground", wind), (400, 35000, None))])
