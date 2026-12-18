"""Each leg's vehicle (PCE and maximum speed), passing links (MATSim's
PassingQ) and walks to and from the network (MATSim's
``accessEgressModeToLink``), in every mobsim; and the compiled kernels
against the Python ones with all three."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest

from mobslim import (
    NetworkBuilder,
    Plan,
    Population,
    Scenario,
    grid_network,
    route_scenario,
)
from mobslim.events import (
    ActivityEnd,
    ActivityStart,
    EventLog,
    EventsManager,
    LinkEnter,
    PersonArrival,
    PersonDeparture,
    Teleportation,
)
from mobslim.mobsim import (
    DSim,
    DSimParams,
    HermesSim,
    HermesSimParams,
    dsim,
    psim,
)
from mobslim.mobsim.hermes import rust_available
from tests import conftest
from tests.conftest import routed, simulate

_DSIM = "DSim follows matsim-rust's queue dynamics: "


@pytest.fixture(params=sorted(conftest.MOBSIMS))
def kind(request, monkeypatch):
    monkeypatch.setattr(conftest, "DEFAULT_MOBSIM", request.param)
    return request.param


def chain(modes=("car",), lengths=(100.0, 100.0, 100.0), freespeed=10.0, capacity=3600.0):
    """Nodes 0..n in a line along x, one-directional links allowing ``modes``."""
    b = NetworkBuilder()
    x = np.concatenate([[0.0], np.cumsum(lengths)])
    for i, xi in enumerate(x):
        b.add_node(i, float(xi), 0.0)
    for i, length in enumerate(lengths):
        b.add_link(f"{i}-{i + 1}", i, i + 1, length, freespeed, capacity, modes=modes)
    return b.build()


def trips(*specs):
    """Persons ``(mode, origin, destination, departure)``, one trip each."""
    return Population.from_plans({
        i: Plan.builder().act("h", o, end_time=t).leg(mode).act("w", d).build()
        for i, (mode, o, d, t) in enumerate(specs)})


def of(events, cls, person=None):
    return [e for e in events if isinstance(e, cls) and (person is None or e.person == person)]


def arrival(events, person):
    return of(events, PersonArrival, person)[-1].time


# ------------------------------------------------------------ speed caps


def test_a_modes_maximum_speed_caps_its_vehicles(kind):
    """min(link free speed, the vehicle's maximum speed), as MATSim's QSim;
    a cap above the links' speed changes nothing."""
    net = chain()
    pop = trips(("car", 0, 3, 0.0))
    free = arrival(simulate(routed(Scenario(net, pop))), 0)
    slow = arrival(simulate(routed(Scenario(net, pop, mode_max_speeds={"car": 5.0}))), 0)
    fast = arrival(simulate(routed(Scenario(net, pop, mode_max_speeds={"car": 50.0}))), 0)
    assert slow - free == 30.0 and fast == free


def test_a_persons_own_vehicle_speed(kind):
    """Scenario.person_vehicle_speeds: one person's vehicle is slower (the
    mobsim caps it; routing keeps the mode's speed)."""
    net = chain()
    pop = trips(("car", 0, 3, 0.0), ("car", 0, 3, 1000.0))
    scenario = routed(Scenario(net, pop, person_vehicle_speeds={"car": np.array([np.nan, 5.0])}))
    events = simulate(scenario)
    assert arrival(events, 1) - 1000.0 == arrival(events, 0) + 30.0


def test_one_plan_drives_vehicles_of_different_pce(kind):
    """The vehicle is the leg's: a car leg, then a truck leg of 3 PCE, whose
    flow headway holds a car behind it three times as long."""
    net = chain(("car", "truck"), capacity=360.0)  # one PCE per 10 s

    def gap(second_mode):
        plans = {
            0: Plan.builder().act("h", 0, end_time=0.0).leg("car").act("s", 1, duration=0.0)
            .leg(second_mode).act("w", 3).build(),
            1: Plan.builder().act("h", 1, end_time=20.0).leg("car").act("w", 3).build(),
        }
        scenario = routed(Scenario(net, Population.from_plans(plans), mode_pce={"truck": 3.0},
                                   simulated_modes={"car", "truck"}))
        events = simulate(scenario)
        return arrival(events, 1) - arrival(events, 0)

    assert gap("truck") - gap("car") == pytest.approx(20.0, abs=1.0)


# --------------------------------------------------------------- passing


def overtaking(link_dynamics):
    """A truck capped at 10 m/s enters a 1 km link at 0 s, a car (20 m/s)
    at 1 s: (truck's, car's arrival)."""
    net = chain(("car", "truck"), lengths=(1000.0,), freespeed=20.0)
    scenario = routed(Scenario(net, trips(("truck", 0, 1, 0.0), ("car", 0, 1, 1.0)),
                               mode_max_speeds={"truck": 10.0}, simulated_modes={"car", "truck"}))
    events = simulate(scenario, link_dynamics=link_dynamics)
    return arrival(events, 0), arrival(events, 1)


def test_fifo_links_hold_a_fast_vehicle_behind_a_slow_one(kind):
    truck, car = overtaking("fifo")
    assert car >= truck


def test_passing_links_let_a_fast_vehicle_overtake(kind):
    """MATSim's PassingQ: vehicles leave by earliest exit time. AgentSim,
    which schedules queue heads only, refuses it."""
    if kind.startswith("agentsim"):
        with pytest.raises(ValueError, match="passing"):
            conftest.make_mobsim(link_dynamics="passing")
        return
    truck, car = overtaking("passing")
    assert car < truck and car - 1.0 <= 51.0 and truck >= 100.0


def test_link_dynamics_must_be_known(kind):
    with pytest.raises(ValueError, match="link_dynamics"):
        conftest.make_mobsim(link_dynamics="seepage")


# ----------------------------------------------------------------- walks

WALK_SPEED = 3 / 3.6  # mobslim's default walk, beeline factor 1.3


def walkers(access_egress_mode="walk"):
    """A car trip from (0, 50), 50 m off node 0, to (300, -100), 100 m off
    node 3: walks of 65 m (78 s) and 130 m (156 s)."""
    plans = {0: Plan.builder().act("h", 0, end_time=100.0, xy=(0.0, 50.0)).leg("car")
             .act("w", 3, xy=(300.0, -100.0)).build()}
    return routed(Scenario(chain(), Population.from_plans(plans),
                           access_egress_mode=access_egress_mode))


def test_walks_to_and_from_the_network(kind):
    """The vehicle departs when the access walk ends; the person reaches
    the activity when the egress walk ends. Events as MATSim's: walk, stage
    activity '<mode> interaction', the vehicle's leg, stage activity, walk."""
    plain = simulate(walkers(None))
    events = simulate(walkers())
    assert arrival(events, 0) - arrival(plain, 0) == 78.0 + 156.0
    assert of(events, ActivityStart)[-1].time - of(plain, ActivityStart)[-1].time == 234.0
    enter = of(events, LinkEnter)[0].time
    assert enter - of(plain, LinkEnter)[0].time == 78.0
    sequence = [(type(e).__name__, getattr(e, "mode", None) or getattr(e, "act_type", None))
                for e in events if not isinstance(e, LinkEnter) and type(e).__name__ != "LinkLeave"]
    assert sequence == [
        ("ActivityEnd", "h"), ("PersonDeparture", "walk"), ("Teleportation", "walk"),
        ("PersonArrival", "walk"), ("ActivityStart", "car interaction"),
        ("ActivityEnd", "car interaction"), ("PersonDeparture", "car"),
        ("PersonArrival", "car"), ("ActivityStart", "car interaction"),
        ("ActivityEnd", "car interaction"), ("PersonDeparture", "walk"),
        ("Teleportation", "walk"), ("PersonArrival", "walk"), ("ActivityStart", "w")]
    tele = of(events, Teleportation)
    assert [t.distance for t in tele] == pytest.approx([65.0, 130.0])
    assert of(events, PersonDeparture)[0].time == 100.0 == of(events, ActivityEnd)[0].time


def test_walks_in_the_trajectories(kind):
    """Door to door: the leg departs at the activity's end and arrives at the
    next one's start; its distance is the vehicle's; the experienced plan's
    leg carries the walks' (time, distance)."""
    scenario = walkers()
    tr = conftest.make_mobsim().run(scenario, EventsManager())
    plain = conftest.make_mobsim().run(walkers(None), EventsManager())
    assert tr.leg_departure[0] == 100.0
    assert tr.leg_arrival[0] - plain.leg_arrival[0] == 234.0
    assert tr.leg_distance[0] == plain.leg_distance[0]
    (plan,) = tr.experienced_plans()
    (leg,) = plan.legs
    assert leg.walk == pytest.approx((234.0, 195.0))


def test_teleported_network_modes_walk_too(kind):
    """A network mode the mobsim does not simulate (teleported along its
    route) walks to and from the network as well, as in MATSim."""
    net = chain(("car", "bike"))
    plans = {0: Plan.builder().act("h", 0, end_time=100.0, xy=(0.0, 50.0)).leg("bike")
             .act("w", 3, xy=(300.0, -100.0)).build()}
    base = dict(simulated_modes={"car"})
    plain = simulate(routed(Scenario(net, Population.from_plans(plans), **base)))
    events = simulate(routed(Scenario(net, Population.from_plans(plans), **base,
                                      access_egress_mode="walk")))
    assert arrival(events, 0) - arrival(plain, 0) == 234.0
    assert [t.mode for t in of(events, Teleportation)] == ["walk", "bike", "walk"]


def test_walks_are_scored_as_the_walk_mode():
    """The walks add the walk mode's constant and its travel time and
    distance terms (marginal utility of the walk less the main mode's), as
    MATSim scores the trip's walk legs; vectorised as per plan."""
    from mobslim import CharyparNagelScorer
    from mobslim.scoring import ActivityParams, ModeParams, ScoringParams

    def scorer(daily):
        walk = ModeParams(constant=-0.5, marginal_utility_of_traveling=-3.0,
                          marginal_utility_of_distance=-0.001, daily_constant=daily)
        return CharyparNagelScorer(ScoringParams(
            activities={"h": ActivityParams(12 * 3600.0), "w": ActivityParams(8 * 3600.0)},
            modes={"car": ModeParams(marginal_utility_of_traveling=-1.0), "walk": walk}))

    tr = conftest.make_mobsim("qsim").run(walkers(), EventsManager())
    plain = conftest.make_mobsim("qsim").run(walkers(None), EventsManager())
    (leg,) = tr.experienced_plans()[0].legs
    (plain_leg,) = plain.experienced_plans()[0].legs
    # 234 s longer, scored as the car's (-1/h), then the walks' terms
    walk = -0.5 + (-3.0 + 1.0) * 234 / 3600 - 0.001 * 195
    s = scorer(-0.25)
    assert s.leg_utility(leg) == pytest.approx(s.leg_utility(plain_leg) - 234 / 3600 + walk)
    (vectorised,) = s.score_trajectories(tr)
    assert vectorised == pytest.approx(s.score(tr.experienced_plans()[0]), abs=1e-9)
    # the walk mode's daily constant, once
    (no_daily,) = scorer(0.0).score_trajectories(tr)
    assert vectorised - no_daily == pytest.approx(-0.25)
    (plain_daily,) = s.score_trajectories(plain)
    assert plain_daily == pytest.approx(scorer(0.0).score_trajectories(plain)[0])


# -------------------------------------------------- compiled == Python


def mixed_grid(seed, walks=True, persons=300):
    """Cars, trucks (2.5 PCE, 7 m/s), bikes (0.25 PCE, 4 m/s, some persons'
    3 m/s) and walkers on a grid, activities off their nodes."""
    modes = ("car", "truck", "bike")
    net = grid_network(5, spacing=200.0, capacity=360.0, modes=modes)
    rng = Random(seed)
    n = net.n_nodes
    plans = {}
    for i in range(persons):
        home = rng.randrange(n)
        work = rng.randrange(n - 1)
        work += work >= home
        hx, hy = net.node_xy[home] + [rng.uniform(-60, 60), rng.uniform(-60, 60)]
        wx, wy = net.node_xy[work] + [rng.uniform(-60, 60), rng.uniform(-60, 60)]
        mode = rng.choice(["car", "car", "truck", "bike", "walk"])
        back = rng.choice(["car", "truck", "bike"])
        plans[i] = (Plan.builder().act("home", home, end_time=rng.uniform(0, 1800), xy=(hx, hy))
                    .leg(mode).act("work", work, duration=rng.uniform(60, 900), xy=(wx, wy))
                    .leg(back).act("home", home, xy=(hx, hy)).build())
    own = np.where(np.arange(persons) % 7 == 0, 3.0, np.nan)
    return route_scenario(Scenario(
        net, Population.from_plans(plans), simulated_modes=set(modes),
        mode_pce={"truck": 2.5, "bike": 0.25}, mode_max_speeds={"truck": 7.0, "bike": 4.0},
        person_vehicle_speeds={"bike": own}, access_egress_mode="walk" if walks else None))


CONGESTION = [dict(), dict(flow_capacity_factor=0.2, storage_capacity_factor=0.05, stuck_time=30.0),
              dict(flow_capacity_factor=0.1, storage_capacity_factor=0.03, end_time=2400.0)]


@pytest.mark.skipif(not rust_available(), reason="mobslim_hermes extension not built")
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("link_dynamics", ["fifo", "passing"])
@pytest.mark.parametrize("walks", [False, True])
@pytest.mark.parametrize("case", range(len(CONGESTION)))
def test_hermes_rust_matches_python(seed, link_dynamics, walks, case):
    from tests.test_hermes import assert_same, run

    scenario = mixed_grid(seed, walks)
    cfg = dict(link_dynamics=link_dynamics, **CONGESTION[case])
    py = run(HermesSim(HermesSimParams(backend="python", **cfg)), scenario)
    rs = run(HermesSim(HermesSimParams(backend="rust", **cfg)), scenario)
    assert_same(py, rs, f"{seed} {link_dynamics} {walks} {cfg}")


@pytest.mark.skipif(not psim.rust_available(), reason="mobslim_psim extension not built")
@pytest.mark.parametrize("link_dynamics", ["fifo", "passing"])
@pytest.mark.parametrize("walks", [False, True])
@pytest.mark.parametrize("case", range(len(CONGESTION)))
def test_psim_rust_matches_python_on_any_threads(link_dynamics, walks, case):
    from tests.test_psim import assert_same, run

    scenario = mixed_grid(3, walks)
    cfg = dict(link_dynamics=link_dynamics, **CONGESTION[case])
    ref = run(scenario, backend="python", **cfg)
    for threads in (1, 3):
        out = run(scenario, backend="rust", threads=threads, **cfg)
        assert_same(ref, out)
        np.testing.assert_array_equal(ref[0].leg_distance, out[0].leg_distance)


@pytest.mark.skipif(not dsim.rust_available(), reason="mobslim_dsim extension not built")
@pytest.mark.parametrize("link_dynamics", ["fifo", "passing"])
@pytest.mark.parametrize("walks", [False, True])
def test_dsim_does_not_depend_on_the_threads(link_dynamics, walks):
    if link_dynamics == "passing" and not dsim.variants_available():
        pytest.skip("mobslim_dsim_variants (DSim's passing links) not built")
    scenario = mixed_grid(4, walks)
    cfg = dict(link_dynamics=link_dynamics, partitioner="morton", flow_capacity_factor=0.1,
               storage_capacity_factor=0.03, end_time=2400.0)
    out = []
    for threads in (1, 3):
        log = EventLog()
        tr = DSim(DSimParams(threads=threads, **cfg)).run(scenario, EventsManager([log]))
        out.append((tr, log.events))
    (a, ea), (b, eb) = out
    for f in ("act_start", "act_end", "leg_departure", "leg_arrival", "leg_distance", "link_enter",
              "stuck"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    assert ea == eb


def test_passing_matches_fifo_without_speed_differences():
    """Vehicles of one speed on a link leave in entry order either way."""
    from tests.test_hermes import assert_same, run

    scenario = mixed_grid(5, walks=True)
    same = replace(scenario, mode_max_speeds={}, person_vehicle_speeds={})
    for backend in ("python",) + (("rust",) if rust_available() else ()):
        fifo = run(HermesSim(HermesSimParams(backend=backend)), same)
        passing = run(HermesSim(HermesSimParams(backend=backend, link_dynamics="passing")), same)
        assert_same(fifo, passing, backend)


@pytest.mark.parametrize("kind", [k for k in ("hermes", "psim", "dsim") if k in conftest.MOBSIMS])
@pytest.mark.parametrize("link_dynamics", ["fifo", "passing"])
@pytest.mark.parametrize("case", range(len(CONGESTION)))
def test_in_sim_sums_equal_the_trajectories(kind, link_dynamics, case):
    """The compiled mobsims' link traversal sums, with walks and vehicles
    of several speeds: a route's last link is left at the vehicle's arrival,
    before the walk from the network. (Not cut off by an end time: a person
    walking from the network then has no arrival in the trajectories; see
    Trajectories.vehicle_arrival.)"""
    from tests.test_traversal_sums import BINS, assert_same, summed

    scenario = mixed_grid(6)
    cfg = dict(link_dynamics=link_dynamics, **CONGESTION[case])
    cfg.pop("end_time", None)
    if kind == "dsim":
        cfg["partitioner"] = "morton"
    tr = conftest.make_mobsim(kind, **cfg).run(scenario, EventsManager(), traversal_bins=BINS)
    got = tr.traversal_aggregate(scenario.network, *BINS)
    assert_same(got, summed(tr, scenario.network, *BINS))
    assert got.count.sum() > 0


def test_free_speed_routed_modes_ignore_congestion():
    """Open Berlin routes bike at its own free-flow times (BicycleTravelTime),
    never the congested ones: a ``free_speed_routed`` mode does too, at
    ``length / min(free speed, its maximum speed)``."""
    from mobslim import grid_network
    from mobslim.modes import Modes
    from mobslim.replanning.context import ReplanningContext
    from mobslim.routing import TravelTimeTable

    net = grid_network(3, spacing=100.0, freespeed=10.0, modes=("car", "bike"))
    congested = TravelTimeTable(np.full((net.n_links, 1), 1000.0))
    o, d = net.node_index((0, 0)), net.node_index((0, 3))

    def route_time(free_speed_routed, mode):
        modes = Modes(net, max_speeds={"bike": 4.0}, free_speed_routed=free_speed_routed)
        return ReplanningContext(modes, congested).router(mode).route(o, d, 0.0).travel_time

    assert route_time(frozenset({"bike"}), "bike") == pytest.approx(3 * 100 / 4.0)
    assert route_time(frozenset(), "bike") == pytest.approx(3 * 1000.0)  # congested, capped below
    assert route_time(frozenset({"bike"}), "car") == pytest.approx(3 * 1000.0)



@pytest.mark.parametrize("mobsim", sorted(conftest.MOBSIMS))
def test_network_routed_modes_limit_routing(mobsim):
    """MATSim's ``routing.networkModes``: a mode links allow but that is not
    listed is teleported (with its teleport params), never routed or
    simulated on the network."""
    from mobslim.events import LinkEnter, PersonArrival, Teleportation
    from mobslim.routing.teleport import TeleportedModeParams

    net = grid_network(3, spacing=100.0, freespeed=10.0, modes=("car", "bike"))
    o, d = net.node_index((0, 0)), net.node_index((0, 3))
    plans = {i: Plan.builder().act("home", o, end_time=0.0).leg(m).act("work", d).build()
             for i, m in enumerate(["car", "bike"])}
    bike = {"bike": TeleportedModeParams(5.0, 1.0)}
    base = Scenario(net, Population.from_plans(plans), teleported_modes=bike)
    limited = replace(base, network_routed_modes=frozenset({"car"}))
    assert base.modes.kind("bike") == "network"
    assert limited.modes.kind("bike") == "teleported"
    assert limited.modes.routed_network_modes == {"car"}
    assert not limited.modes.is_routed_mode("bike") and limited.modes.is_known("bike")
    events = simulate(routed(limited), mobsim)
    tele = [e for e in events if isinstance(e, Teleportation)]
    assert [(e.person, e.mode, e.distance) for e in tele] == [(1, "bike", pytest.approx(300.0))]
    arrival = {e.person: e.time for e in events if isinstance(e, PersonArrival)}
    assert arrival[1] == pytest.approx(300.0 / 5.0)  # beeline / teleport speed
    assert sum(isinstance(e, LinkEnter) for e in events) <= 3  # only the car's
    # a link mode neither routed nor teleported is unknown
    bad = replace(base, teleported_modes={}, network_routed_modes=frozenset({"car"}))
    with pytest.raises(ValueError):
        bad.validate_modes()


def test_a_mode_that_may_not_use_the_activitys_link_leaves_from_its_own_network(kind):
    """As MATSim's decideOnLink: the activities are on car-only links (y=0),
    so the bike leg goes from and to the nearest bike links (y=100), walking
    there: it routes and simulates on the bike network alone."""
    b = NetworkBuilder()
    for i in range(4):
        b.add_node(i, 100.0 * i, 0.0)
        b.add_node(10 + i, 100.0 * i, 100.0)
    for i in range(3):
        b.add_link(f"{i}-{i + 1}", i, i + 1, 100.0, 10.0, 3600.0, modes=("car",))
        b.add_link(f"{10 + i}-{11 + i}", 10 + i, 11 + i, 100.0, 10.0, 3600.0, modes=("bike",))
    net = b.build()
    link, node = net.link_ids.index, net.node_ids.index
    plans = {0: Plan.builder().act("h", node(1), end_time=100.0, xy=(100.0, 20.0), link=link("0-1"))
             .leg("bike").act("w", node(3), xy=(300.0, 20.0), link=link("2-3")).build()}
    scenario = routed(Scenario(net, Population.from_plans(plans), simulated_modes={"car", "bike"},
                               access_egress_mode="walk"))
    (plan,) = [p.selected_plan for p in scenario.population]
    (leg,) = plan.legs
    assert [net.link_ids.id(k) for k in leg.route.links] == ["11-12", "12-13"]
    events = simulate(scenario)
    walks = of(events, Teleportation)
    assert [t.mode for t in walks] == ["walk", "walk"]
    assert [t.distance for t in walks] == pytest.approx([80.0 * 1.3, 80.0 * 1.3])
    assert [net.link_ids.id(e.link) for e in of(events, LinkEnter)] == ["11-12", "12-13"]
