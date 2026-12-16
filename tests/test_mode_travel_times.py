"""Travel times learned per mode (MATSim's travelTimeCalculator.separateModes)."""

import numpy as np
import pytest

from mobslim import (
    Controller,
    ControllerParams,
    Plan,
    Population,
    Scenario,
    grid_network,
)
from mobslim.events import EventsManager
from mobslim.mobsim import QSim
from mobslim.mobsim.base import run_mobsim
from mobslim.replanning import ReplanningContext
from mobslim.routing import ModeTravelTimes, TravelTimeTable


def scenario(sources=None):
    """300 cars from (0,0) to (3,0) at 07:00 on a narrow grid; 10 trucks
    the same way at 05:00, before the jam."""
    net = grid_network(3, spacing=500.0, freespeed=15.0, capacity=200.0,
                       modes=("car", "truck", "ride", "freight"))
    o, d = net.node_index((0, 0)), net.node_index((3, 0))
    plans = {}
    for i in range(310):
        car = i < 300
        plans[i] = (Plan.builder().act("h", o, end_time=(7 if car else 5) * 3600 + i)
                    .leg("car" if car else "truck").act("w", d).build())
    return Scenario(net, Population.from_plans(plans), travel_time_sources=sources)


SOURCES = {"car": "car", "ride": "car", "truck": "truck"}


@pytest.fixture(scope="module")
def run():
    return Controller(scenario(SOURCES), params=ControllerParams(iterations=1)).run()


def congested(table, net):
    return table.times > np.ceil(net.free_speed_travel_times())[:, None]


def test_each_source_learns_from_its_own_vehicles(run):
    tt = run.travel_time
    assert isinstance(tt, ModeTravelTimes) and sorted(tt.tables) == ["car", "truck"]
    net = run.scenario.network
    assert congested(tt.tables["car"], net).any()
    # the trucks went before the jam: they queue only among themselves
    car, truck = tt.tables["car"].times, tt.tables["truck"].times
    assert truck.max() < car.max() / 5
    assert congested(tt.tables["truck"], net).sum() < congested(tt.tables["car"], net).sum()
    # as one TravelTime: the first source's
    assert tt.times is tt.tables["car"].times


def test_shared_table_mixes_them():
    r = Controller(scenario(), params=ControllerParams(iterations=1)).run()
    assert isinstance(r.travel_time, TravelTimeTable)
    assert congested(r.travel_time, r.scenario.network).any()


def test_routers_use_their_source(run):
    sc, tt = run.scenario, run.travel_time
    ctx = ReplanningContext.from_scenario(sc, tt, 1)
    net = sc.network
    o, d = net.node_index((0, 0)), net.node_index((3, 0))
    free = sum(np.ceil(net.free_speed_travel_times()[:3]))  # three links, rounded as tables are
    t = 7 * 3600 + 600.0
    car = ctx.router("car").route(o, d, t).travel_time
    assert ctx.router("ride").route(o, d, t).travel_time == pytest.approx(car)
    assert car > free + 60
    assert ctx.router("truck").route(o, d, t).travel_time <= free + 1e-6
    # freight has no source: free flow
    assert ctx.router("freight").route(o, d, t).travel_time <= free + 1e-6


def test_traversal_aggregate_by_mode(run):
    sc = run.scenario
    traj = run_mobsim(QSim(), sc, EventsManager(), link_times=True)
    net = sc.network
    every = traj.traversal_aggregate(net)
    car = traj.traversal_aggregate(net, modes={"car"})
    truck = traj.traversal_aggregate(net, modes={"truck"})
    assert car.count.sum() + truck.count.sum() == every.count.sum()
    assert car.count.sum() == 300 * 3 and truck.count.sum() == 10 * 3
    np.testing.assert_allclose(car.total + truck.total, every.total)
    assert traj.traversal_aggregate(net, modes={"ride"}).count.sum() == 0


def test_mobslim_config_sources(tmp_path):
    from mobslim.config.mobslim import ConfigError, MobslimConfig
    from tests.test_mobslim_config import _config

    cfg = MobslimConfig.load(_config(tmp_path, "travel_time: {sources: {car: car}}"))
    sc = cfg.build_scenario()
    assert sc.travel_time_sources == {"car": "car"}
    assert sc.modes.travel_time_groups() == {"car": {"car"}}
    bad = MobslimConfig.load(_config(tmp_path, "travel_time: {sources: {car: truck}}"))
    with pytest.raises(ConfigError, match="'truck' is not a network mode"):
        bad.build_scenario()
    assert MobslimConfig.load(_config(tmp_path)).build_scenario().travel_time_sources is None


def test_weave_refuses_sources():
    from mobslim.weave import Weave

    with pytest.raises(ValueError, match="travel_time_sources"):
        Weave(scenario(SOURCES))


def test_mode_travel_times_checks_sources():
    t = TravelTimeTable(np.ones((2, 1)))
    with pytest.raises(ValueError, match="source"):
        ModeTravelTimes({"car": t}, {"ride": "truck"})
    assert ModeTravelTimes({"car": t}, {"ride": "car"}).for_mode("bike") is None
