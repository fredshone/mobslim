"""SubtourModeChoice: MATSim's ChooseRandomLegModeForSubtour, with
``betweenAllAndFewerConstraints`` (the default) and
``fromSpecifiedModesToSpecifiedModes``.

The activity chains and the "car never teleports" check are those of MATSim's
``ChooseRandomLegModeForSubtourTest``; the choice sets are worked by hand from
MATSim's ``determineChoiceSet``.
"""

from random import Random

import numpy as np
import pytest

from mobslim import PlanBatch, Population, Scenario, grid_network
from mobslim.config.matsim import MatsimConfig, strategy_manager
from mobslim.population import Plan
from mobslim.replanning import (
    PlanStrategy,
    RandomSelector,
    ReplanningContext,
    Reroute,
    SubtourModeChoice,
)
from mobslim.replanning.modules import (
    BETWEEN_ALL,
    FROM_SPECIFIED,
    subtour_choice_set,
    subtour_tree,
    subtours,
)
from mobslim.routing import TravelTimeTable
from tests.test_vectorised_replanning import ScalarDraws

# MATSim's ChooseRandomLegModeForSubtourTest.activityChainStrings
CHAINS = ["1 2 1", "1 2 20 1", "1 2 1 2 1", "1 2 1 3 1", "1 2 2 1", "1 2 2 2 2 2 2 2 1",
          "1 2 3 2 1", "1 2 3 4 3 2 1", "1 2 14 2 14 2 1", "1 2 14 14 2 14 2 1",
          "1 2 3 4 3 2 5 4 5 1", "1 2 3 2 3 2 1 2 1", "1 1 1 1 1 2 1", "1 2 1 1",
          "1 2 2 3 2 2 2 1 4 1", "1 2 3 4 3 1"]
MODES = ["car", "pt", "walk"]


def locs(chain):
    return chain.split()


# ------------------------------------------------------------------ subtours

@pytest.mark.parametrize("chain, expected", [
    ("1 2 1", [(0, 2)]),
    ("1 2 3 2 1", [(1, 3), (0, 4)]),  # nested
    ("1 2 1 3 1", [(0, 2), (2, 4)]),  # two at home
    ("1 2 2 1", [(1, 2), (0, 3)]),  # a one-trip subtour (2 -> 2)
    ("1 2 14 14 2 14 2 1", [(2, 3), (1, 4), (4, 6), (0, 7)]),  # repeated locations
    ("1 2 3 4 3 1", [(2, 4), (0, 5)]),  # 2 -> 3 is in no subtour of its own
    ("1 2 3", []),  # open plan: no closed subtour
    ("1 2 3 1 4", [(0, 3)]),  # the last trip closes nothing
])
def test_subtours(chain, expected):
    assert subtours(locs(chain)) == expected


# --------------------------------------------------------------- choice sets

def choices(chain, modes, permissible=MODES, behavior=FROM_SPECIFIED):
    return sorted(subtour_choice_set(locs(chain), modes.split(), MODES, ["car"], permissible,
                                     behavior=behavior))


def between(chain, modes, permissible=MODES):
    return choices(chain, modes, permissible, BETWEEN_ALL)


# fromSpecifiedModesToSpecifiedModes (MATSim's default)


def test_choice_set_simple():
    assert choices("1 2 1", "car car") == [(0, 2, "pt"), (0, 2, "walk")]
    assert choices("1 2 1", "pt pt") == [(0, 2, "car"), (0, 2, "walk")]
    # no car: pt -> walk only
    assert choices("1 2 1", "pt pt", ["pt", "walk"]) == [(0, 2, "walk")]


def test_choice_set_nested():
    # car to 2, a pt loop 2 -> 3 -> 2, car home: the car is at 2, so the
    # inner loop may take it; the outer one may switch as a whole
    assert choices("1 2 3 2 1", "car pt pt car") == [
        (0, 4, "pt"), (0, 4, "walk"), (1, 3, "car"), (1, 3, "walk")]
    # pt to 2: the car is at home, so the inner loop can't use it
    assert choices("1 2 3 2 1", "pt walk walk pt") == [
        (0, 4, "car"), (0, 4, "walk"), (1, 3, "pt")]


def test_choice_set_vehicle_moved_inside():
    # the inner loop drives 2 -> 3 and walks back: it moves the car, so it may
    # not switch; nor may the outer one (its car leaves 1 and ends at 3)
    assert choices("1 2 3 2 1", "pt car walk pt") == []


def test_choice_set_unknown_mode_is_skipped():
    assert subtour_choice_set(locs("1 2 1"), ["bike", "bike"], MODES, ["car"], MODES) == []
    # only the subtours using unknown modes (the whole day uses one too)
    assert sorted(subtour_choice_set(locs("1 2 1 3 1"), ["bike", "bike", "pt", "pt"], MODES,
                                     ["car"], MODES)) == [(2, 4, "car"), (2, 4, "walk")]


def test_choice_set_single_trip_subtour():
    # MATSim's testSingleTripSubtourHandling: a one-trip loop may take any mode
    assert choices("1 1", "car") == [(0, 1, "pt"), (0, 1, "walk")]
    assert sorted(subtour_choice_set(locs("1 1"), ["pt"], MODES, ["car"], MODES)) == [
        (0, 1, "car"), (0, 1, "walk")]
    # with single-trip subtour modes without car
    assert sorted(subtour_choice_set(locs("1 1"), ["pt"], MODES, ["car"], MODES,
                                     single_trip_modes=["pt", "walk"])) == [(0, 1, "walk")]


# betweenAllAndFewerConstraints (the default), worked from MATSim's code

def test_subtour_tree_parents_and_open_root():
    tree = subtour_tree(locs("1 2 3 2 1"))
    inner, outer = tree
    assert (inner.first, inner.end, outer.first, outer.end) == (1, 3, 0, 4)
    assert inner.parent is outer and outer.parent is None and outer.closed
    # two tours at home: both top-level, no subtour covers the day
    assert [s.parent for s in subtour_tree(locs("1 2 1 3 1"))] == [None, None]
    # an open plan: the open root (all trips) last, parent of the closed ones
    tree = subtour_tree(locs("1 2 1 3"))
    assert [(s.first, s.end, s.closed) for s in tree] == [(0, 2, True), (0, 3, False)]
    assert tree[0].parent is tree[1]


def test_between_nested():
    # the outer tour may take any mode none of its trips all use (car too)
    assert between("1 2 3 2 1", "car pt pt car") == [
        (0, 4, "car"), (0, 4, "pt"), (0, 4, "walk"), (1, 3, "car"), (1, 3, "walk")]
    assert between("1 2 3 2 1", "pt walk walk pt") == [
        (0, 4, "car"), (0, 4, "pt"), (0, 4, "walk"), (1, 3, "pt")]


def test_between_top_level_may_move_a_vehicle():
    # the inner loop moves the car (2 -> 3, walks back): it can't switch, but
    # the top-level tour can
    assert between("1 2 3 2 1", "pt car walk pt") == [
        (0, 4, "car"), (0, 4, "pt"), (0, 4, "walk")]


def test_between_whole_day():
    # two tours at home: each, and the whole day at once
    assert between("1 2 1 3 1", "car car car car") == [
        (0, 2, "pt"), (0, 2, "walk"), (0, 4, "pt"), (0, 4, "walk"), (2, 4, "pt"), (2, 4, "walk")]
    # a day that is one tour gets no extra candidate
    assert between("1 2 1", "car car") == [(0, 2, "pt"), (0, 2, "walk")]


def test_between_open_plans():
    # MATSim's default skips open plans; this switches them (and their car)
    assert choices("1 2 3", "pt pt") == []
    assert between("1 2 3", "pt pt") == [(0, 2, "car"), (0, 2, "walk")]
    assert between("1 2 3", "car car") == [(0, 2, "pt"), (0, 2, "walk")]
    assert between("1 2 1 3", "car car car") == [
        (0, 2, "pt"), (0, 2, "walk"), (0, 3, "pt"), (0, 3, "walk")]
    # the closed tour inside an open plan has a parent (the open root): it
    # may not move the car; the open root may
    assert between("1 2 1 3", "car walk car") == [(0, 3, "car"), (0, 3, "pt"), (0, 3, "walk")]


def test_between_raises_on_a_mixed_subtour():
    smc = SubtourModeChoice(MODES, ["car"])
    loc = locs("1 2 1 3 1")
    modes = ["car", "pt", "pt", "pt"]  # the first tour mixes car and pt
    raised = whole = 0
    for k in range(40):
        u_pick = (k + 0.5) / 40
        try:
            new = smc.new_modes(loc, modes, False, 1.0, u_pick, 0.0)
        except ValueError as e:
            assert "mixes chain-based and other modes" in str(e)
            raised += 1
            continue
        whole += new is not None
    assert raised and whole
    # the other behaviour never raises
    old = SubtourModeChoice(MODES, ["car"], behavior=FROM_SPECIFIED)
    for k in range(40):
        old.new_modes(loc, modes, False, 1.0, (k + 0.5) / 40, 0.0)


def test_behavior_is_checked():
    with pytest.raises(ValueError, match="behavior"):
        SubtourModeChoice(MODES, ["car"], behavior="fromAllModesToSpecifiedModes")


# ------------------------------------------------------ car never teleports

def car_consistent(chain, modes):
    """MATSim's testCarDoesntTeleport check: each car trip leaves from where
    the car is, and the car ends at home."""
    loc = locs(chain)
    car = loc[0]
    for t, m in enumerate(modes):
        if m == "car":
            if car != loc[t]:
                return False
            car = loc[t + 1]
    return car == loc[0]


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("start", ["car", "pt"])
@pytest.mark.parametrize("proba", [0.0, 0.5])
def test_car_never_teleports(chain, start, proba):
    smc = SubtourModeChoice(MODES, ["car"], proba_single_trip=proba)
    rng = Random(chain + start)
    loc = locs(chain)
    modes = [start] * (len(loc) - 1)
    changed = 0
    for _ in range(300):  # a long random walk through the mode chains
        new = smc.new_modes(loc, modes, False, rng.random(), rng.random(), rng.random())
        if new is not None:
            changed += new != modes
            modes = new
        assert car_consistent(chain, modes), (chain, modes)
    assert changed > 0


@pytest.mark.parametrize("chain", CHAINS)
def test_never_car_without_availability(chain):
    smc = SubtourModeChoice(MODES, ["car"], consider_car_availability=True)
    rng = Random(chain)
    loc = locs(chain)
    modes = ["pt"] * (len(loc) - 1)
    for _ in range(200):
        new = smc.new_modes(loc, modes, True, rng.random(), rng.random(), rng.random())
        modes = new or modes
        assert "car" not in modes


def test_changes_one_subtour_from_car():
    # MATSim's testSubTourMutationToPt: car everywhere -> exactly one root
    # subtour (with whatever is nested in it) switched to pt
    smc = SubtourModeChoice(["car", "pt"], ["car"], behavior=FROM_SPECIFIED)
    loc = locs("1 2 1 3 1")
    seen = set()
    for s in range(50):
        r = Random(s)
        new = smc.new_modes(loc, ["car"] * 4, False, r.random(), r.random(), r.random())
        seen.add(tuple(new))
    assert seen == {("pt", "pt", "car", "car"), ("car", "car", "pt", "pt")}
    # betweenAllAndFewerConstraints: or the whole day
    smc = SubtourModeChoice(["car", "pt"], ["car"])
    seen = set()
    for s in range(60):
        r = Random(s)
        seen.add(tuple(smc.new_modes(loc, ["car"] * 4, False, r.random(), r.random(), r.random())))
    assert seen == {("pt", "pt", "car", "car"), ("car", "car", "pt", "pt"), ("pt",) * 4}


# ------------------------------------------------------- plans and batches

def plan_of(chain, modes, net_nodes):
    b = Plan.builder()
    loc = locs(chain)
    for t, m in enumerate(modes):
        b = b.act("a", net_nodes[loc[t]], end_time=6 * 3600 + 3600 * t).leg(m)
    return b.act("a", net_nodes[loc[-1]]).build()


@pytest.fixture(scope="module")
def grid():
    return grid_network(5, spacing=500.0)


def plans_and_ctx(grid, attributes=None, one_mode=False):
    names = sorted({x for c in CHAINS for x in locs(c)}, key=int)
    nodes = {name: i for i, name in enumerate(names)}
    plans = {}
    for k, chain in enumerate(CHAINS * 3):
        n = len(locs(chain)) - 1
        modes = [["car", "pt", "walk"][(k + (0 if one_mode else t)) % 3] if k >= len(CHAINS)
                 else "car" for t in range(n)]
        plans[k] = plan_of(chain, modes, nodes)
    pop = Population.from_plans(plans)
    if attributes:
        pop = pop.with_attributes({pid: attributes(i) for i, pid in enumerate(pop.ids)})
    ctx = ReplanningContext.from_scenario(Scenario(grid, pop), TravelTimeTable.free_speed(grid), 1)
    return pop, ctx


@pytest.mark.parametrize("behavior", [BETWEEN_ALL, FROM_SPECIFIED])
def test_batch_matches_per_plan(grid, behavior):
    # mixed subtours only for fromSpecified (betweenAll raises on them, as MATSim)
    pop, ctx = plans_and_ctx(grid, lambda i: {"carAvail": "never" if i % 4 == 0 else "always"},
                             one_mode=behavior == BETWEEN_ALL)
    plans = pop.selected_plans()
    for smc in (SubtourModeChoice(MODES, ["car"], behavior=behavior),
                SubtourModeChoice(MODES, ["car"], consider_car_availability=True,
                                  proba_single_trip=0.3, behavior=behavior)):
        u = np.random.default_rng(5).random((len(plans), 3))

        class Draws:
            def random(self, shape):
                assert shape == u.shape
                return u

        out = smc.mutate_batch(PlanBatch.from_plans(plans), np.arange(len(plans)), ctx, Draws())
        from mobslim.planstore import PlanStore

        got = PlanStore.from_batch(out).to_plans()
        expected = [smc.mutate(p, ctx.for_person(k), ScalarDraws(u[k].tolist()))
                    for k, p in enumerate(plans)]
        assert [[leg.mode for leg in p.legs] for p in got] == \
               [[leg.mode for leg in p.legs] for p in expected]
        # changed legs lose their routes; the others keep them
        assert sum(p != q for p, q in zip(got, plans)) > len(plans) // 2


def test_batch_respects_car_availability(grid):
    pop, ctx = plans_and_ctx(grid, lambda i: {"carAvail": "never"})
    smc = SubtourModeChoice(MODES, ["car"], consider_car_availability=True)
    plans = [p.with_elements([type(e)("pt") if i % 2 else e for i, e in enumerate(p.elements)])
             for p in pop.selected_plans()]
    batch = PlanBatch.from_plans(plans)
    for seed in range(5):
        out = smc.mutate_batch(batch, np.arange(len(plans)), ctx, np.random.default_rng(seed))
        assert "car" not in {out.modes[c] for c in out.leg_mode.tolist()}


# ------------------------------------------------------------------- config

def test_matsim_config_builds_subtour_mode_choice(tmp_path):
    xml = """<?xml version="1.0" ?>
<config>
  <module name="controller"><param name="lastIteration" value="100"/></module>
  <module name="replanning">
    <param name="maxAgentPlanMemorySize" value="6"/>
    <parameterset type="strategysettings">
      <param name="strategyName" value="ChangeExpBeta"/><param name="weight" value="0.7"/>
    </parameterset>
    <parameterset type="strategysettings">
      <param name="strategyName" value="SubtourModeChoice"/>
      <param name="disableAfterIteration" value="90"/><param name="weight" value="0.1"/>
    </parameterset>
    <parameterset type="strategysettings">
      <param name="strategyName" value="ReRoute"/>
      <param name="disableAfterIteration" value="90"/><param name="weight" value="0.1"/>
    </parameterset>
  </module>
  <module name="subtourModeChoice">
    <param name="chainBasedModes" value="car"/>
    <param name="considerCarAvailability" value="true"/>
    <param name="modes" value="car,pt,walk"/>
    <param name="behavior" value="betweenAllAndFewerConstraints"/>
    <param name="coordDistance" value="100"/>
  </module>
</config>"""
    path = tmp_path / "config.xml"
    path.write_text(xml)
    manager, unsupported = strategy_manager(MatsimConfig.load(path))
    assert unsupported == []
    assert manager.max_plans == 6
    assert manager.disable_innovation_at == 91  # disableAfterIteration is inclusive
    smc = manager.strategies[1][1]
    assert isinstance(smc, PlanStrategy) and isinstance(smc.selector, RandomSelector)
    module, reroute = smc.modules
    assert isinstance(module, SubtourModeChoice) and isinstance(reroute, Reroute)
    assert module.modes == ("car", "pt", "walk")
    assert module.chain_based_modes == ("car",)
    assert module.consider_car_availability
    assert module.behavior == BETWEEN_ALL
    # silent: MATSim's default
    path.write_text(xml.replace('<param name="behavior" value="betweenAllAndFewerConstraints"/>',
                                ""))
    manager, _ = strategy_manager(MatsimConfig.load(path))
    assert manager.strategies[1][1].modules[0].behavior == FROM_SPECIFIED


def test_mobslim_config_strategy():
    from mobslim.config.mobslim import _strategy

    s = _strategy({"name": "subtour_mode_choice", "weight": 0.1, "modes": ["car", "pt"],
                   "chain_based_modes": ["car"], "consider_car_availability": True,
                   "proba_single_trip": 0.0, "behavior": FROM_SPECIFIED, "on_mixed": "skip",
                   "coord_distance": 0.0})
    assert isinstance(s.modules[0], SubtourModeChoice)
    assert (s.modules[0].behavior, s.modules[0].on_mixed) == (FROM_SPECIFIED, "skip")


def test_mobslim_config_defaults(tmp_path):
    from mobslim.config.mobslim import MobslimConfig
    from tests.test_mobslim_config import _config

    cfg = MobslimConfig.load(_config(tmp_path, """
replanning:
  strategy_sets:
    default:
      - {name: change_exp_beta, weight: 0.8}
      - {name: subtour_mode_choice, weight: 0.2, modes: [car, pt]}
"""))
    smc = cfg.strategies().strategies[1][1].modules[0]
    assert (smc.behavior, smc.on_mixed) == (BETWEEN_ALL, "raise")


# ------------------------------------------------------------ coordDistance

def test_locations_are_links_unless_a_coord_distance_is_given():
    """As MATSim (without facilities): coordDistance 0 compares links, above
    0 coordinates; whichever an activity has otherwise."""
    from mobslim.replanning.modules import _location

    assert _location(1.0, 2.0, 7, 3) == ("link", 7)
    assert _location(1.0, 2.0, 7, 3, coord_distance=100.0) == (1.0, 2.0)
    assert _location(1.0, 2.0, -1, 3) == (1.0, 2.0)
    assert _location(float("nan"), float("nan"), -1, 3, coord_distance=100.0) == ("node", 3)


def test_a_coord_distance_closes_subtours_at_nearby_places():
    """Home at (0, 0), work, then back to (60, 0): one subtour within 100 m
    (MATSim's getSubtours(plan, coordDistance)), an open plan without."""
    xy = [(0.0, 0.0), (5000.0, 0.0), (60.0, 0.0)]
    assert subtours(xy) == []
    assert subtours(xy, coord_distance=100.0) == [(0, 2)]
    assert subtours(xy, coord_distance=50.0) == []
    # the vehicle is home again within the distance: the car may be used
    choices = subtour_choice_set(xy, ["pt", "pt"], MODES, ["car"], MODES,
                                 behavior=FROM_SPECIFIED, coord_distance=100.0)
    assert (0, 2, "car") in choices


def test_matsim_coord_distance_is_read(tmp_path):
    from mobslim.config.matsim import subtour_mode_choice

    path = tmp_path / "config.xml"
    path.write_text("""<?xml version="1.0" ?>
<config><module name="subtourModeChoice">
<param name="modes" value="car,pt"/><param name="coordDistance" value="100"/>
</module></config>""")
    assert subtour_mode_choice(MatsimConfig.load(path))["coord_distance"] == 100.0
    path.write_text('<?xml version="1.0" ?><config></config>')
    assert subtour_mode_choice(MatsimConfig.load(path))["coord_distance"] == 0.0
