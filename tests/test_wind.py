import numpy as np

from atc_advisor.prediction.wind import WindMemory


def memory(n=4000, seed=0):
    """A wind that grows with the altitude and turns to the north."""
    r = np.random.default_rng(seed)
    time, lat, lon, alt = r.uniform(0, 3600, n), r.uniform(0.80, 0.84, n), r.uniform(0.0, 0.04, n), r.uniform(9000, 12000, n)
    return WindMemory(time, lat, lon, alt, *truth(lat, alt))


def truth(lat, alt):
    return (alt - 9000) / 100, 500 * (lat - 0.80)


def test_it_finds_the_wind_between_the_measurements():
    lat, alt = np.array([0.81, 0.82, 0.83]), np.array([10000.0, 10500.0, 11000.0])
    found = memory().at(np.full(3, 3600.0), lat, np.full(3, 0.02), alt)
    assert np.abs(found - np.column_stack(truth(lat, alt))).max() < 1.5


def test_it_never_uses_the_future():
    m = WindMemory([100.0, 200.0], [0.8, 0.8], [0.0, 0.0], [1e4, 1e4], [10.0, 99.0], [0.0, 0.0])
    place = (np.array([0.8]), np.array([0.0]), np.array([1e4]))
    assert np.allclose(m.at(np.array([150.0]), *place), [[10.0, 0.0]])
    assert np.allclose(m.at(np.array([450.0]), *place, known=np.array([150.0])), [[10.0, 0.0]])
    assert np.isnan(m.at(np.array([50.0]), *place)).all()


def test_nobody_near_is_nan():
    assert np.isnan(memory().at(np.array([3600.0]), np.array([0.0]), np.array([1.0]), np.array([1e4]))).all()
