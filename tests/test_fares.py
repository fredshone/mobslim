"""Pt fares (mobslim.scoring.fares): per-trip prices, caps, the fare factor,
money events, stop attributes and the config."""

import dataclasses
import math

import numpy as np
import pytest

from mobslim import Plan, Population
from mobslim.events import EventLog, EventsManager, EventsXMLWriter, PersonMoney
from mobslim.scoring import (
    CharyparNagelScorer,
    DistanceClass,
    FareRule,
    Fares,
    ScoringParams,
    ZonePrice,
)
from mobslim.scoring.person import FromAttributes
from tests.conftest import make_mobsim, routed, transit_grid
from tests.test_transit import node, pt_scenario

KELHEIM = FareRule("distance", name="kelheim", min_fare=2.0, classes=(
    DistanceClass(50_000, 1.6, 0.00017), DistanceClass(math.inf, 30.0, 0.00025)))


def run(scenario, handlers=()):
    events = EventsManager(list(handlers))
    events.reset(0)
    tr = make_mobsim().run(scenario, events)
    events.finish()
    return tr


@pytest.fixture(scope="module")
def grid_run():
    scenario = transit_grid(persons=300)
    return scenario, run(scenario)


def fare_variants():
    return {
        "kelheim": Fares((KELHEIM,), cap_factor=1.5),
        "kelheim_low_minimum": Fares((dataclasses.replace(KELHEIM, min_fare=1.7),)),
        "in_vehicle": Fares((FareRule("distance", distance="in_vehicle", min_fare=1.0, classes=(
            DistanceClass(600, 0.5, 0.001), DistanceClass(1500, 1.0, 0.002))),), daily_cap=4.0),
        "zones": Fares((FareRule("zones", zone_attribute="zone", modes=("bus",), zone_prices=(
            ZonePrice(1, 2.0), ZonePrice(2, 3.0), ZonePrice(4, 5.0))),)),
        "chained": Fares((
            FareRule("flat", name="inner", price=1.0, zone_attribute="zone", zones=("00",)),
            FareRule("distance", name="short", classes=(DistanceClass(800, 1.5, 0.0),)),
            FareRule("flat", name="rest", price=4.0, modes=("bus",)),
        ), cap_factor=2.0, daily_cap=6.0),
    }


@pytest.mark.parametrize("name", list(fare_variants()))
def test_vectorised_fares_equal_the_per_plan_reference(grid_run, name):
    scenario, tr = grid_run
    fares = fare_variants()[name]
    scorer = CharyparNagelScorer(ScoringParams(marginal_utility_of_money=0.8), fares=fares)
    plain = CharyparNagelScorer(ScoringParams(marginal_utility_of_money=0.8))
    with_fares = scorer.score_trajectories(tr)
    paid = plain.score_trajectories(tr) - with_fares
    assert (paid > 0).sum() > 50  # many persons pay
    plans = tr.experienced_plans()
    reference = np.array([scorer.score(p) for p in plans])
    np.testing.assert_allclose(with_fares, reference, atol=1e-9)
    # every pt trip of the reference has a rule, or none: the same as vectorised
    fare, rule = fares.trajectory_fares(tr)
    b = tr.plans
    for plan_index in range(0, b.n_plans, 7):
        legs = range(int(b.leg_offsets[plan_index]), int(b.leg_offsets[plan_index + 1]))
        ref = [fares.leg_fare(tr.transit.schedule, leg.rides) for leg in plans[plan_index].legs
               if leg.rides is not None and leg.arrival_time is not None]
        vec = [(fare[g], rule[g]) for g in legs if b.leg_mode[g] == b.modes.index("pt")
               and not np.isnan(tr.leg_arrival[g])]
        assert len(ref) == len(vec)
        for (f0, r0), (f1, r1) in zip(ref, vec):
            assert r0 == r1 and f0 == pytest.approx(f1)


def test_kelheim_fare_by_hand():
    """S0 -> S3 is 3 km beeline: max(2.0, 1.6 + 0.00017 * 3000) = 2.11."""
    def population(net):
        return Population.from_plans({0: Plan.builder().act("h", node(net, 0), end_time=25000.0)
                                      .leg("pt").act("w", node(net, 3)).build()})
    tr = run(routed(pt_scenario(population)))
    fare, rule = Fares((KELHEIM,)).trajectory_fares(tr)
    assert rule.tolist() == [0] and fare[0] == pytest.approx(2.11)
    params = ScoringParams(marginal_utility_of_money=2.0)
    diff = (CharyparNagelScorer(params).score_trajectories(tr)
            - CharyparNagelScorer(params, fares=Fares((KELHEIM,))).score_trajectories(tr))
    assert diff[0] == pytest.approx(2 * 2.11)


def test_cap_and_fare_factor(grid_run):
    scenario, tr = grid_run
    flat = FareRule("flat", price=3.0)
    paid_flat = CharyparNagelScorer(fares=Fares((flat,)))
    capped = CharyparNagelScorer(fares=Fares((flat,), cap_factor=1.5))
    plain = CharyparNagelScorer().score_trajectories(tr)
    p_flat = plain - paid_flat.score_trajectories(tr)
    p_cap = plain - capped.score_trajectories(tr)
    assert set(np.round(p_flat, 9)) <= {0.0, 3.0, 6.0}
    assert (p_flat == 6.0).any()
    np.testing.assert_allclose(p_cap, np.minimum(p_flat, 4.5))
    # half price for persons with even ids
    attrs = scenario.population.attributes.with_column(
        "concession", np.arange(scenario.population.attributes.n_persons) % 2 == 0)
    half = CharyparNagelScorer(fares=Fares((flat,)), person_rules=[
        FromAttributes("fare_factor", lambda a, cur: np.where(a.column("concession"), 0.5, 1.0))])
    p_half = plain - half.score_trajectories(tr, attributes=attrs)
    np.testing.assert_allclose(p_half, np.where(attrs.column("concession"), 0.5, 1.0) * p_flat)


def test_money_events(grid_run, tmp_path):
    scenario, tr = grid_run
    fares = Fares((FareRule("flat", price=3.0, transaction_partner="op"),), cap_factor=1.5)
    scorer = CharyparNagelScorer(fares=fares)
    events = scorer.money_events(tr, day_end=30 * 3600.0)
    charges = [e for e in events if e.purpose == "pt fare"]
    refunds = [e for e in events if e.purpose == "pt fare refund"]
    assert charges and refunds
    assert all(e.amount == -3.0 and e.transaction_partner == "op" for e in charges)
    assert all(e.amount == 1.5 and e.time == 30 * 3600.0 and e.transaction_partner == "pt"
               for e in refunds)
    net = -np.bincount([e.person for e in events], weights=[e.amount for e in events],
                       minlength=tr.plans.n_plans)
    np.testing.assert_allclose(net, CharyparNagelScorer().score_trajectories(tr)
                               - scorer.score_trajectories(tr))
    # a charge is at the trip's arrival
    leg_plan = tr.plans.plan_of_leg()
    arrivals = {(int(leg_plan[g]), float(tr.leg_arrival[g])) for g in range(tr.plans.n_legs)}
    assert all((e.person, e.time) in arrivals for e in charges)
    # MATSim's XML
    path = tmp_path / "events.xml"
    writer = EventsXMLWriter(path, scenario.network, scenario.population, scenario.transit.schedule)
    for e in events[:1]:
        writer.handle(e)
    writer.finish()
    text = path.read_text()
    pid = scenario.population.ids.id(events[0].person)
    assert (f'type="personMoney" person="{pid}" amount="-3.0" purpose="pt fare" '
            f'transactionPartner="op" reference="{pid}"') in text


def test_controller_emits_money_events_only_when_wanted():
    from mobslim import Controller, ControllerListener, ControllerParams

    scenario = transit_grid(persons=60)
    fares = Fares((FareRule("flat", price=2.0),))
    logs = []

    class Listen(ControllerListener):
        def __init__(self, wanted):
            self.wanted = wanted

        def on_before_mobsim(self, state):
            log = EventLog()
            log.handles = (PersonMoney,) if self.wanted else (LinkEnterOnly,)
            logs.append(log)
            state.events.add_handler(log)

    from mobslim.events import LinkEnter as LinkEnterOnly
    for wanted in (True, False):
        Controller(scenario, scorer=CharyparNagelScorer(fares=fares), mobsim=make_mobsim(),
                   listeners=[Listen(wanted)], params=ControllerParams(iterations=1)).run()
    money, other = logs
    assert money.events and all(isinstance(e, PersonMoney) for e in money.events)
    assert not any(isinstance(e, PersonMoney) for e in other.events)


def test_stop_attributes_from_matsim_xml(tmp_path):
    from mobslim import NetworkBuilder
    from mobslim.formats.matsim_transit import read_transit_schedule_xml

    b = NetworkBuilder()
    b.add_node("a", 0.0, 0.0)
    b.add_node("b", 100.0, 0.0)
    b.add_link("ab", "a", "b", 100.0, 10.0, 600.0)
    path = tmp_path / "schedule.xml"
    path.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<transitSchedule><transitStops>
<stopFacility id="s1" x="0" y="0" linkRefId="ab"><attributes>
  <attribute name="fareZone" class="java.lang.String">A</attribute></attributes></stopFacility>
<stopFacility id="s2" x="100" y="0" linkRefId="ab"/>
</transitStops></transitSchedule>""")
    s = read_transit_schedule_xml(path, b.build())
    assert s.stop_attributes == {"fareZone": ("A", None)}


def test_rule_validation():
    with pytest.raises(ValueError, match="zone_attribute"):
        FareRule("zones", zone_prices=(ZonePrice(1, 2.0),))
    with pytest.raises(ValueError, match="distance class"):
        FareRule("distance")
    with pytest.raises(ValueError, match="type"):
        FareRule("time")


# ------------------------------------------------------------------ config

FARES_YAML = """
scoring:
  fare_factor: {default: 1.0, rules: [{when: age > 60, set: 0.5}]}
  fares:
    cap_factor: 1.5
    rules:
      inner: {type: flat, price: 1.0, zone_attribute: zone, zones: ["00"]}
      kelheim:
        type: distance
        min_fare: 2.0
        classes:
          - {max_distance: 50000, intercept: 1.6, slope: 0.00017}
          - {max_distance: .inf, intercept: 30, slope: 0.00025}
"""


def test_config_fares(tmp_path):
    from mobslim.config.mobslim import MobslimConfig
    from tests.test_mobslim_config import _config

    cfg = MobslimConfig.load(_config(tmp_path, FARES_YAML))
    fares = cfg.fares()
    assert [r.name for r in fares.rules] == ["inner", "kelheim"]  # in order
    assert fares.cap_factor == 1.5 and fares.daily_cap is None
    assert fares.rules[1].classes[1] == DistanceClass(math.inf, 30.0, 0.00025)
    assert fares.rules[0].zones == ("00",)
    scorer = cfg.scorer()
    assert scorer.fares == fares
    assert [p for p, _ in cfg.scoring_rules()] == ["fare_factor"]
    # the output config loads to the same fares
    out = tmp_path / "output_config.yaml"
    out.write_text(cfg.to_yaml())
    assert MobslimConfig.load(out).fares() == fares
    # no fares configured: none
    (tmp_path / "plain").mkdir()
    assert MobslimConfig.load(_config(tmp_path / "plain")).fares() is None


def test_config_fare_problems(tmp_path):
    from mobslim.config.mobslim import ConfigError, MobslimConfig
    from tests.test_mobslim_config import _config

    path = _config(tmp_path, """
    scoring:
      fares:
        rules:
          a: {type: zones, zone_prices: [{zones: 1, price: 2}]}
          b: {type: distance, classes: [{max_distance: 100, slope: 0.1}]}
          c: {type: distance}
          d: {type: flat, prise: 2}
    """)
    with pytest.raises(ConfigError) as e:
        MobslimConfig.load(path)
    text = "\n".join(e.value.problems)
    for expected in ["scoring.fares.rules.a: fare 'a': zones need a zone_attribute",
                     "scoring.fares.rules.b.classes[0]: a row is a mapping with exactly "
                     "max_distance, intercept, slope",
                     "scoring.fares.rules.c: fare 'c': a distance fare needs at least one",
                     "scoring.fares.rules.d.prise: unknown parameter; did you mean 'price'?"]:
        assert expected in text


def test_config_fares_precheck(tmp_path):
    from mobslim.config.mobslim import MobslimConfig
    from tests.test_mobslim_config import _config

    cfg = MobslimConfig.load(_config(tmp_path, FARES_YAML))
    scenario = transit_grid(persons=10)
    assert cfg._precheck_fares(scenario) == []
    (tmp_path / "bad").mkdir()
    bad = MobslimConfig.load(_config(tmp_path / "bad", """
    scoring:
      fares:
        rules:
          a: {type: flat, price: 1, modes: [tram], zone_attribute: fareZone}
          b: {type: flat, price: 1, zone_attribute: zone, zones: [Z9]}
    """))
    problems = "\n".join(bad._precheck_fares(scenario))
    assert "rules.a.modes: no transit route has mode(s) 'tram'" in problems
    assert "rules.a.zone_attribute: no transit stop has attribute 'fareZone'" in problems
    assert "rules.b.zones: no stop is in zone(s) 'Z9'" in problems
