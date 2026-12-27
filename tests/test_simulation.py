"""The simulation behind the screen."""

import pytest

from atc_advisor import scenarios
from atc_advisor.ui.simulation import IGNORE_FOR, PILOT_DELAY, Simulation
from atc_advisor.units import NM


def run(sim, seconds, decide):
    for _ in range(seconds):
        if sim.must_look():
            sim.look()
            if sim.waiting:
                decide(sim)
        sim.step()


def first(sim):
    sim.accept(sim.advice.plans[0])


def test_nobody_acts_and_separation_is_lost():
    sim = Simulation(scenarios.crossing())
    for _ in range(400):
        sim.step()
    assert sim.lost and sim.closest < 1 * NM


@pytest.mark.parametrize("name", ["crossing", "head_on", "climb_through"])
def test_accepting_the_first_plan_keeps_separation(name):
    sim = Simulation(scenarios.ALL[name](), seed=3)
    run(sim, 700, first)
    assert not sim.lost and sim.closest >= 5 * NM
    kinds = [entry[1] for entry in sim.log]
    assert kinds.count("order") == kinds.count("started") >= 1
    assert not any(sim.controller.orders.values())  # every order was completed


def test_legal_traffic_never_asks():
    sim = Simulation(scenarios.no_conflict())
    run(sim, 400, lambda s: pytest.fail("it asked"))
    assert not sim.lost and not sim.log


def test_the_pilot_starts_late_but_does_start():
    sim = Simulation(scenarios.crossing(), seed=1)
    sim.look()
    first(sim)
    run(sim, 60, first)
    given, started = ([t for t, kind, *_ in sim.log if kind == k] for k in ("order", "started"))
    assert PILOT_DELAY[0] <= started[0] - given[0] < PILOT_DELAY[1]


def test_ignoring_asks_again_later():
    sim = Simulation(scenarios.crossing())
    sim.look()
    sim.ignore()
    for _ in range(IGNORE_FOR):
        assert not sim.must_look()
        sim.step()
    assert sim.must_look()
    sim.look()
    assert sim.waiting


def test_a_refused_order_makes_it_look_again_at_once():
    sim = Simulation(scenarios.crossing(), seed=1)
    sim.look()
    first(sim)
    (name, manoeuvre), = [(i, o.manoeuvre) for i, f in sim.followers.items() for o in f.waiting]
    follower = sim.followers[name]

    def unable(dt):
        if follower.waiting and follower.waiting[0].start - follower.time < 0.5:
            follower.waiting.pop(0)
            raise ValueError("unable")

    follower.obey = unable
    while not any(entry[1] == "unable" for entry in sim.log):
        assert sim.time < PILOT_DELAY[1]
        sim.step()
    assert sim.must_look()
    assert (name, manoeuvre.clearance) in sim.controller.refused
    assert not sim.controller.orders[name]


def test_the_preview_is_the_plan():
    sim = Simulation(scenarios.crossing())
    sim.look()
    plan = sim.advice.plans[0]
    paths = sim.path_of(plan)
    assert set(paths) == set(plan.manoeuvres)
    for i, path in paths.items():
        assert abs(path - sim.paths[i]).max() > 100


def test_there_must_be_something_to_decide():
    sim = Simulation(scenarios.no_conflict())
    sim.look()
    with pytest.raises(ValueError):
        sim.ignore()
