import pytest

from atc_advisor.engine import Flight, State
from atc_advisor.interfaces import FlightModel, MarginModel


def test_the_simple_flight_fulfils_the_contract():
    assert isinstance(Flight.cruising("A", State(0, 0, 10000, 230, 0)), FlightModel)


def test_the_realistic_flight_fulfils_the_contract():
    pytest.importorskip("openap")
    from atc_advisor.point_mass import PointMassFlight

    assert isinstance(PointMassFlight.cruising("A", 0, 0, 10668, 0.78, 0, 65000), FlightModel)


def test_the_margins_fulfil_the_contract():
    pytest.importorskip("torch")
    from atc_advisor.prediction.uncertainty import MarginNet, Margins

    assert isinstance(Margins(MarginNet(), None), MarginModel)
    assert not isinstance(3, MarginModel)
