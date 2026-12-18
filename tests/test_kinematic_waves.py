"""Kinematic waves (``traffic_dynamics="kinematic_waves"``, MATSim's
``kinematicWaves``).

* the inflow rule takes vehicles at MATSim's seconds;
* a hole takes the link's length at 15 km/h to free the space upstream,
  and the inflow capacity spaces entries from upstream, in every mobsim
  that has kinematic waves;
* storage is raised so that holes do not restrict a link's flow;
* the compiled kernels equal their Python references (HermesSim, PSim),
  the whole-second QSim equals HermesSim, and PSim's and DSim's results do
  not depend on the number of threads;
* AgentSim refuses kinematic waves; the configs set them.
"""

import math

import numpy as np
import pytest

from mobslim import (
    DSim,
    DSimParams,
    HermesSim,
    HermesSimParams,
    NetworkBuilder,
    PSim,
    PSimParams,
    QSim,
    QSimParams,
    Scenario,
)
from mobslim.config import MatsimConfig
from mobslim.events import LinkEnter, LinkLeave
from mobslim.mobsim import AgentSimParams, dsim, hermes, psim
from mobslim.mobsim._common import (
    HOLE_SPEED,
    Inflow,
    inflow_ready,
    kinematic_wave_parameters,
    link_parameters,
)
from tests.conftest import FIXTURES, commuters, routed
from tests.test_hermes import (
    CONGESTION,
    assert_same,
    assert_same_transit,
    random_corridor,
    random_grid,
    random_weights,
    run,
    run_weighted,
)

KW = dict(traffic_dynamics="kinematic_waves")
needs_hermes = pytest.mark.skipif(not hermes.rust_available(), reason="mobslim_hermes not built")
needs_psim = pytest.mark.skipif(not psim.rust_available(), reason="mobslim_psim not built")
needs_dsim = pytest.mark.skipif(not dsim.variants_available(),  # kinematic waves' kernels
                                reason="mobslim_dsim_variants not built")

# every mobsim with kinematic waves, in whole seconds
WHOLE = {
    "hermes_py": lambda **kw: HermesSim(HermesSimParams(backend="python", **kw)),
    "qsim_whole": lambda **kw: QSim(QSimParams(continuous_time=False, **kw)),
    "psim_py": lambda **kw: PSim(PSimParams(backend="python", **kw)),
    "hermes": pytest.param(lambda **kw: HermesSim(HermesSimParams(backend="rust", **kw)),
                           marks=needs_hermes),
    "psim": pytest.param(lambda **kw: PSim(PSimParams(backend="rust", threads=2, **kw)),
                         marks=needs_psim),
    "dsim": pytest.param(lambda **kw: DSim(DSimParams(threads=2, partitioner="morton",
                                                      junction_delays=False,
                                                      rounding="nearest", **kw)),
                         marks=needs_dsim),
}


def entries(events, link):
    return [e.time for e in events if isinstance(e, LinkEnter) and e.link == link]


def leaves(events, link):
    return [e.time for e in events if isinstance(e, LinkLeave) and e.link == link]


# ------------------------------------------------------------ the rules


def test_inflow_rule_takes_vehicles_at_matsims_seconds():
    """0.4 veh/s from full, a vehicle always waiting: MATSim's
    accumulator (refilled after the node step, at most one second's worth)
    takes vehicles at seconds 0, 2, 5, 7, 10."""
    izero, taken = -math.inf, []
    for t in range(12):
        while Inflow.accepts(izero, t):
            taken.append(t)
            izero = Inflow.take(izero, t, 1.0, 1 / 0.4)
    assert taken == [0, 2, 5, 7, 10]
    # several a second when the capacity allows: one second's worth at most
    izero, taken = -math.inf, []
    for t in range(3):
        while Inflow.accepts(izero, t):
            taken.append(t)
            izero = Inflow.take(izero, t, 1.0, 1 / 2.0)
    assert taken == [0, 0, 1, 1, 2, 2]
    assert inflow_ready(4.0) == 5 and inflow_ready(3.5) == 4
    assert inflow_ready(4.0 - 1e-12) == 5  # float noise: still at zero


def test_parameters():
    """Hole time: length at 15 km/h; inflow capacity from the fundamental
    diagram, unscaled; storage at least the flow over free-speed and hole times."""
    b = NetworkBuilder()
    for i in range(3):
        b.add_node(i, 100.0 * i, 0.0)
    b.add_link(0, 0, 1, 75.0, 10.0, 3600.0, 2.0)
    b.add_link(1, 1, 2, 7.5, 10.0, 7200.0, 1.0)
    net = b.build()
    hole, inflow_headway = kinematic_wave_parameters(net, 7.5)
    np.testing.assert_allclose(hole, [18.0, 1.8])
    # not scaled by the flow capacity factor (as MATSim's QueueWithBuffer)
    r = np.array([2.0, 1.0]) / 7.5 / (1 / HOLE_SPEED + 1 / 10.0)
    np.testing.assert_allclose(inflow_headway, 1 / r)
    _, _, queue = link_parameters(net, 0.5, 1.0, 7.5)
    _, _, waves = link_parameters(net, 0.5, 1.0, 7.5, "kinematic_waves")
    assert waves[0] == queue[0] == 20.0  # 75 m x 2 lanes: enough
    assert queue[1] == 1.0 and waves[1] == pytest.approx(1.0 * (0.75 + 1.8))


def bottleneck():
    """A wide link, a one-car link of 75 m (10 s, a car every 100 s; a hole
    takes 18 s back), a wide link: two cars leaving together."""
    b = NetworkBuilder()
    for i in range(4):
        b.add_node(i, 100.0 * i, 0.0)
    b.add_link("a", 0, 1, 100.0, 100.0, 36000.0, 100.0)
    b.add_link("b", 1, 2, 75.0, 7.5, 36.0, 1.0)
    b.add_link("c", 2, 3, 100.0, 100.0, 36000.0, 100.0)
    return routed(Scenario(b.build(), commuters(2, 0, 3)))


@pytest.mark.parametrize("sim", WHOLE.values(), ids=WHOLE.keys())
def test_a_hole_frees_the_space_upstream_later(sim):
    """The second car enters the full link when the first one's hole is
    back: 18 s after it left (the queue model: at once, or a second later)."""
    scenario = bottleneck()
    cfg = dict(stuck_time=math.inf, storage_capacity_factor=0.1)
    for dynamics, delay in (("queue", None), ("kinematic_waves", 18.0)):
        _, events = run(sim(traffic_dynamics=dynamics, **cfg), scenario)
        first_left = leaves(events, 1)[0]
        second_in = entries(events, 1)[1]
        if delay is None:
            assert second_in - first_left <= 1.0
        else:
            assert second_in - first_left == delay


def test_a_hole_in_continuous_time():
    scenario = bottleneck()
    _, events = run(QSim(QSimParams(stuck_time=math.inf, storage_capacity_factor=0.1, **KW)),
                    scenario)
    assert entries(events, 1)[1] - leaves(events, 1)[0] == pytest.approx(75.0 / HOLE_SPEED)


def inflow_link():
    """Five cars from a wide link into one whose inflow capacity is 0.4
    veh/s (free speed 75/7 m/s: 1 / 7.5 / (1/v_hole + 1/v) = 0.4)."""
    b = NetworkBuilder()
    for i in range(4):
        b.add_node(i, 300.0 * i, 0.0)
    b.add_link("a", 0, 1, 100.0, 100.0, 36000.0, 100.0)
    b.add_link("b", 1, 2, 300.0, 1 / (1 / 3 - 1 / HOLE_SPEED), 36000.0, 1.0)
    b.add_link("c", 2, 3, 100.0, 100.0, 36000.0, 100.0)
    return routed(Scenario(b.build(), commuters(5, 0, 3)))


@pytest.mark.parametrize("sim", WHOLE.values(), ids=WHOLE.keys())
def test_inflow_capacity_spaces_entries(sim):
    scenario = inflow_link()
    _, events = run(sim(stuck_time=math.inf, **KW), scenario)
    t = entries(events, 1)
    assert np.diff(t).tolist() == [2.0, 3.0, 2.0, 3.0]
    _, events = run(sim(stuck_time=math.inf), scenario)  # queue: as they come
    assert max(np.diff(entries(events, 1))) <= 1.0


def test_agentsim_has_queue_dynamics_only():
    with pytest.raises(ValueError, match="queue traffic dynamics only"):
        AgentSimParams(**KW)
    with pytest.raises(ValueError, match="traffic_dynamics must be one of"):
        HermesSimParams(traffic_dynamics="holes")


# ------------------------------------------------- kernels and threads


@needs_hermes
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("flow,storage", CONGESTION + [(0.05, 0.02)])
@pytest.mark.parametrize("stuck_time", [math.inf, 30.0])
@pytest.mark.parametrize("link_dynamics", ["fifo", "passing"])
def test_hermes_rust_matches_python(seed, flow, storage, stuck_time, link_dynamics):
    scenario = random_grid(seed)
    cfg = dict(flow_capacity_factor=flow, storage_capacity_factor=storage,
               stuck_time=stuck_time, link_dynamics=link_dynamics, **KW)
    py = run(HermesSim(HermesSimParams(backend="python", **cfg)), scenario)
    rs = run(HermesSim(HermesSimParams(backend="rust", **cfg)), scenario)
    assert_same(py, rs)
    # the whole-second QSim follows HermesSim's rules
    assert_same(py, run(QSim(QSimParams(continuous_time=False, **cfg)), scenario))


@needs_hermes
@pytest.mark.parametrize("seed", [1, 2])
def test_hermes_rust_matches_python_with_weights(seed):
    """Fractional PCE: the compiled kernel releases holes lazily, with the
    same comparisons."""
    scenario = random_grid(seed)
    w = random_weights(len(scenario.population), seed)
    for flow, storage in CONGESTION:
        cfg = dict(flow_capacity_factor=flow, storage_capacity_factor=storage,
                   stuck_time=30.0, **KW)
        assert_same(run_weighted(HermesSim(HermesSimParams(backend="python", **cfg)), scenario, w),
                    run_weighted(HermesSim(HermesSimParams(backend="rust", **cfg)), scenario, w))


@needs_hermes
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("blocking", [False, True])
def test_hermes_rust_matches_python_with_transit(seed, blocking):
    scenario = random_corridor(seed, "network", blocking)
    cfg = dict(flow_capacity_factor=0.05, storage_capacity_factor=0.05, stuck_time=60.0, **KW)
    assert_same_transit(run(HermesSim(HermesSimParams(backend="python", **cfg)), scenario),
                        run(HermesSim(HermesSimParams(backend="rust", **cfg)), scenario))


def test_continuous_qsim_is_close_to_hermes():
    scenario = random_grid(1)
    for flow, storage in CONGESTION:
        cfg = dict(flow_capacity_factor=flow, storage_capacity_factor=storage, stuck_time=30.0,
                   **KW)
        h, _ = run(HermesSim(HermesSimParams(backend="python", **cfg)), scenario)
        q, _ = run(QSim(QSimParams(**cfg)), scenario)
        th, tq = (np.nansum(t.leg_arrival - t.leg_departure) for t in (h, q))
        assert abs(th - tq) / th < 0.05


@needs_psim
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("flow,storage", CONGESTION + [(0.05, 0.02)])
@pytest.mark.parametrize("stuck_time", [math.inf, 30.0])
def test_psim_rust_matches_python_on_any_threads(seed, flow, storage, stuck_time):
    scenario = random_grid(seed)
    cfg = dict(flow_capacity_factor=flow, storage_capacity_factor=storage,
               stuck_time=stuck_time, **KW)
    py = run(PSim(PSimParams(backend="python", **cfg)), scenario)
    for threads in (1, 4):
        assert_same(py, run(PSim(PSimParams(backend="rust", threads=threads, **cfg)), scenario))
    w = random_weights(len(scenario.population), seed)
    assert_same(run_weighted(PSim(PSimParams(backend="python", **cfg)), scenario, w),
                run_weighted(PSim(PSimParams(backend="rust", threads=3, **cfg)), scenario, w))


@needs_dsim
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("flow,storage", CONGESTION + [(0.05, 0.02)])
@pytest.mark.parametrize("buffer_in_storage", [True, False])
def test_dsim_does_not_depend_on_threads(seed, flow, storage, buffer_in_storage):
    scenario = random_grid(seed)
    cfg = dict(flow_capacity_factor=flow, storage_capacity_factor=storage, stuck_time=30.0,
               partitioner="morton", buffer_in_storage=buffer_in_storage, **KW)
    one, _ = run(DSim(DSimParams(threads=1, **cfg)), scenario)
    for threads in (2, 5):
        tr, _ = run(DSim(DSimParams(threads=threads, **cfg)), scenario)
        for name in ("act_start", "act_end", "leg_arrival", "link_enter", "stuck"):
            np.testing.assert_array_equal(getattr(one, name), getattr(tr, name), err_msg=name)


# ------------------------------------------------------------- configs


def test_matsim_config_sets_kinematic_waves():
    from mobslim.config.matsim import mobsim_params

    cfg = MatsimConfig.load(FIXTURES / "matsim_reference" / "equil-100" / "config.xml")
    assert "traffic_dynamics" not in mobsim_params(cfg)[0]
    cfg.set("qsim", "trafficDynamics", "kinematicWaves")
    kwargs, unsupported = mobsim_params(cfg)
    assert kwargs["traffic_dynamics"] == "kinematic_waves" and unsupported == []
    cfg.set("qsim", "inflowCapacitySetting", "MAX_CAP_FOR_ONE_LANE")
    assert "qsim.inflowCapacitySetting=MAX_CAP_FOR_ONE_LANE" in mobsim_params(cfg)[1]
    cfg = MatsimConfig.load(FIXTURES / "matsim_reference" / "equil-100" / "config.xml")
    cfg.set("qsim", "trafficDynamics", "withHoles")
    assert "qsim.trafficDynamics=withHoles" in mobsim_params(cfg)[1]


def test_yaml_config_sets_kinematic_waves(tmp_path):
    from tests.test_mobslim_config import MobslimConfig, _config

    for mobsim in ("qsim", "hermes", "psim"):
        cfg = MobslimConfig.load(_config(tmp_path, f"""
            mobsim: {{type: {mobsim}, traffic_dynamics: kinematic_waves, link_dynamics: passing}}
            """))
        p = cfg.mobsim().params
        assert (p.traffic_dynamics, p.link_dynamics) == ("kinematic_waves", "passing")
    p = MobslimConfig.load(_config(tmp_path, "mobsim: {type: hermes}")).mobsim().params
    assert (p.traffic_dynamics, p.link_dynamics) == ("queue", "fifo")
    with pytest.raises(ValueError, match="queue traffic dynamics only"):
        MobslimConfig.load(_config(tmp_path, """
            mobsim: {type: agentsim, traffic_dynamics: kinematic_waves}
            """)).mobsim()
