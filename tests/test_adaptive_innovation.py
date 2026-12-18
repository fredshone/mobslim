"""Adaptive innovation: measuring gain and drift, the mobsim weights of the
best plans' load, and the adaptive share (see
:mod:`mobslim.replanning.adaptive`)."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from mobslim import Population
from mobslim.listeners import IterationState
from mobslim.population import Plan
from mobslim.replanning.adaptive import (
    AdaptiveShare,
    AdaptiveShareParams,
    _variance_of_mean,
)
from mobslim.replanning.innovation import (
    InnovationStatsListener,
    measure,
    winsorized_mean,
)
from mobslim.scoring import apply_scores

grids = pytest.importorskip("experiments.adaptive_innovation.grids")

NAMES, INNOVATIVE = ("ChangeExpBetaSelector", "Reroute"), (False, True)


class FakeRunner:
    def __init__(self, choice, names=NAMES, innovative=INNOVATIVE, source=None):
        self.last_choice = np.asarray(choice, dtype=np.int16)
        self.last_strategy_names = names
        self.last_innovative = innovative
        self.last_source_score = np.full(len(choice), np.nan) if source is None else np.asarray(source, float)


def population_with(scores, selected):
    plans = {i: Plan.builder().act("h", 0).build() for i in range(len(scores))}
    pop = Population.from_plans(plans)
    k = max(len(s) for s in scores)
    table = np.full((len(scores), k), np.nan)
    for i, s in enumerate(scores):
        table[i, :len(s)] = s
    ids = np.zeros((len(scores), k), dtype=np.int32)
    n = np.array([len(s) for s in scores])
    ids[np.arange(k)[None, :] >= n[:, None]] = -1
    return pop.with_tables(pop.plans, ids, table, np.asarray(selected), n)


# --------------------------------------------------------------- measuring

def test_measure_gain_and_drift():
    # 0: innovator (new plan in slot 2 unscored), best before 5
    # 1: re-runner of a plan scored 3
    # 2: innovator with no scored plan (no gain)
    pop = population_with([[5.0, 4.0, np.nan], [3.0, 1.0], [np.nan]], [2, 0, 0])
    runner = FakeRunner([1, 0, 1], source=[4.0, np.nan, np.nan])
    s = measure(pop, [6.5, 2.5, 1.0], runner)
    assert s.innovated.tolist() == [True, False, True]
    assert s.rerun.tolist() == [False, True, False]
    assert s.best_before[0] == 5.0 and math.isnan(s.best_before[2])
    np.testing.assert_allclose(s.gain, [1.5, np.nan, np.nan])
    np.testing.assert_allclose(s.drift, [np.nan, -0.5, np.nan])
    # a worse new plan gains 0, not less
    assert measure(pop, [4.0, 3.0, 1.0], runner).gain[0] == 0.0


def test_measure_returns_the_same_sample_for_the_same_iteration():
    pop = population_with([[5.0, np.nan], [3.0]], [1, 0])
    runner, raw = FakeRunner([1, 0]), [6.0, 3.0]
    s = measure(pop, raw, runner)
    assert measure(pop, raw, runner) is s  # the policy and the stats listener share it
    assert measure(pop, [6.0, 3.0], runner) is not s  # other scores: measured again


def test_winsorized_mean_is_robust_and_not_zero():
    g = np.r_[np.zeros(90), np.full(9, 0.1), 100.0]
    assert 0 < winsorized_mean(g) < 0.02  # one lucky score barely counts
    assert np.median(g) == 0.0


def test_innovator_weights():
    from types import SimpleNamespace

    from mobslim.replanning.innovation import innovator_weights

    nan = np.nan
    # persons 0, 1: re-run a scored plan; 2: innovated; 3: innovated too
    pop = population_with([[1.0, 2.0], [3.0], [1.0, nan], [nan, 2.0]], [0, 0, 1, 0])
    w = innovator_weights(SimpleNamespace(population=pop))
    np.testing.assert_allclose(w, [2.0, 2.0, 0.0, 0.0])
    # nobody innovates, or nobody has been scored yet (first iteration)
    assert innovator_weights(SimpleNamespace(population=population_with([[1.0], [2.0]], [0, 0]))) is None
    assert innovator_weights(SimpleNamespace(population=population_with([[nan], [nan]], [0, 0]))) is None


def test_best_plan_weights():
    from mobslim import Scenario
    from mobslim.replanning.innovation import best_plan_weights
    from tests.conftest import chain_network, routed

    net = chain_network([100, 200])
    car = Plan.builder().act("h", 0, end_time=0).leg("car").act("w", 2).build()
    walk = Plan.builder().act("h", 0, end_time=0).leg("walk").act("w", 2).build()
    store = routed(Scenario(net, Population.from_plans({"c": car, "k": walk}))).population.plans

    def scenario(scores, selected):
        pop = Population.from_tables(range(4), store, [[0, 1]] * 4, scores, selected)
        return Scenario(net, pop)

    nan = np.nan
    assert best_plan_weights(scenario(np.full((4, 2), nan), [0, 0, 0, 0])) is None
    # person 0 drives, 1-3 walk; the best (scored) plans of 0 and 2 drive:
    # 2 x 300 m against 1 x 300 m executed
    s = scenario([[2.0, 1.0], [nan, 1.0], [2.0, 1.0], [1.0, 2.0]], [0, 1, 1, 1])
    np.testing.assert_allclose(best_plan_weights(s), [2.0, 1.0, 1.0, 1.0])
    # 0 and 1 drive, 0-2's best plans drive
    s = scenario([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0], [1.0, 2.0]], [0, 0, 1, 1])
    np.testing.assert_allclose(best_plan_weights(s), [1.5, 1.5, 1.0, 1.0])


def _best_plan_weights_reference(scenario, rule="distance"):
    """``best_plan_weights`` written plainly, from plan batches."""
    pop = scenario.population
    n = len(pop)
    scores = pop.scores
    if np.isnan(scores).all():
        return None
    best = np.where(np.isnan(scores), -np.inf, scores).argmax(axis=1)
    has_best = ~np.isnan(scores).all(axis=1)
    best_ids = np.where(has_best, pop.plan_ids[np.arange(n), best], pop.selected_plan_ids())
    road, pt = set(scenario.modes.network_modes), set(scenario.modes.transit_modes)
    length = np.asarray(scenario.network.length, dtype=float)

    def total(b, modes, is_road):
        legs = b.mode_legs(modes)
        if rule == "unit":
            return float((np.bincount(b.plan_of_leg()[legs], minlength=b.n_plans) > 0).sum())
        if rule == "duration":
            return float(np.nansum(b.leg_route_time[legs]))
        if is_road:
            on_road = np.repeat(legs, np.diff(b.route_offsets))
            return float(length[b.route_links[on_road]].sum())
        return float(np.nansum(b.leg_route_distance[legs]))

    ex, bb = pop.selected_batch(), pop.plans.take(best_ids)
    f = {}
    for name, modes, is_road in (("road", road, True), ("pt", pt, False)):
        e = total(ex, modes, is_road)
        f[name] = total(bb, modes, is_road) / e if e else 1.0
    drives = np.bincount(ex.plan_of_leg()[ex.mode_legs(road)], minlength=n) > 0
    rides = (np.bincount(ex.plan_of_leg()[ex.mode_legs(pt)], minlength=n) > 0) & ~drives
    return np.where(drives, f["road"], np.where(rides, f["pt"], 1.0))


def test_best_plan_weights_cached_equals_plain_every_iteration():
    """Over a run with rerouting, time and mode innovation (cars and buses),
    the cached weights equal the plain computation every iteration."""
    from mobslim import Controller, ControllerParams
    from mobslim.mobsim import HermesSim, HermesSimParams
    from mobslim.replanning import (
        ChangeExpBetaSelector,
        PlanStrategy,
        RandomSelector,
        Reroute,
        StrategyManager,
        SubtourModeChoice,
        TimeAllocationMutator,
    )
    from mobslim.replanning.innovation import PlanTotals, best_plan_weights
    from tests.conftest import transit_grid

    scenario = transit_grid(1, "schedule", persons=120)
    totals = PlanTotals()
    checked = []

    def weights(s):
        for rule in ("unit", "duration", "distance"):
            w = best_plan_weights(s, totals, rule)
            ref = _best_plan_weights_reference(s, rule)
            assert (w is None) == (ref is None)
            if w is not None:
                np.testing.assert_allclose(w, ref, rtol=1e-12)
                checked.append((rule, w))
        return w

    strategies = StrategyManager([
        (0.6, PlanStrategy(ChangeExpBetaSelector())),
        (0.15, PlanStrategy(RandomSelector(), [Reroute()])),
        (0.15, PlanStrategy(RandomSelector(), [SubtourModeChoice(["car", "pt"], ["car"]), Reroute()])),
        (0.1, PlanStrategy(RandomSelector(), [TimeAllocationMutator(), Reroute()])),
    ], max_plans=3)
    Controller(scenario, mobsim=HermesSim(HermesSimParams(backend="python"), weights=weights),
               strategies=strategies, params=ControllerParams(iterations=8)).run()
    assert len(checked) == 21 and all(any((w != 1).any() for r, w in checked if r == rule)
                                      for rule in ("unit", "duration", "distance"))


def test_plan_totals_start_over_for_another_store():
    from mobslim import Scenario
    from mobslim.replanning.innovation import PlanTotals
    from tests.conftest import chain_network, routed

    net = chain_network([100, 200])
    car = Plan.builder().act("h", 0, end_time=0).leg("car").act("w", 2).build()
    walk = Plan.builder().act("h", 0, end_time=0).leg("walk").act("w", 2).build()
    a = routed(Scenario(net, Population.from_plans({"c": car, "k": walk})))
    b = routed(Scenario(net, Population.from_plans({"k": walk, "c": car})))
    t = PlanTotals()
    np.testing.assert_allclose(t.update(a).road_km, [300.0, 0.0])
    np.testing.assert_allclose(t.update(b).road_km, [0.0, 300.0])
    assert t.update(b).has_road.tolist() == [False, True]


# ------------------------------------------------------- the adaptive share

def policy(**kw):
    kw.setdefault("per_kind", False)  # one share unless a test asks for kinds
    kw.setdefault("share_max", 1.0)  # uncapped unless a test asks for the cap
    return AdaptiveShare(grids.strategies(), AdaptiveShareParams(**kw))


def scored(p, it, pop, runner, raw, lr=1.0):
    """One iteration's scores into ``p``, as the controller gives them:
    ``on_scored`` with the raw scores, then ``on_scoring`` once they are
    written into plan memory."""
    p.controller = SimpleNamespace(runner=runner)
    p.on_scored(SimpleNamespace(iteration=it, scenario=SimpleNamespace(population=pop)), raw)
    written = apply_scores(pop, raw, lr)
    p.on_scoring(SimpleNamespace(scenario=SimpleNamespace(population=written)))
    return written


def state(it):
    st = IterationState(it, False, None)
    st.metrics = {"score_executed": 10.0}
    return st


def test_params_are_checked():
    for kw in ({"share_rule": "nonsense"}, {"stop_test": "nonsense"}, {"start": 1.0}, {"start": 0.0},
               {"share_max": 0.0}, {"select_end": "nonsense"}, {"select_share": 1.0},
               {"settle_window": 2.0}, {"select_window": 0.0},
               {"share_rule": "excess", "share_min": 0.0}):
        with pytest.raises(ValueError):
            policy(**kw)


def test_gain_tracks_every_new_plan_weighted_by_age():
    p = policy()
    sel = FakeRunner([0, 0, 0, 0])
    # iteration 1: person 0's new plan scores 6 against a best of 5 (waits for
    # its next run), person 1's 2 against 3 (0 at once); 2 new plans of 4
    pop = population_with([[5.0, np.nan], [3.0, np.nan], [3.0], [3.0]], [1, 1, 0, 0])
    scored(p, 1, pop, FakeRunner([1, 1, 0, 0]), [6.0, 2.0, 3.0, 3.0])
    assert p.gain == pytest.approx(0.0)
    # iteration 2: person 0 runs it again, 5.6: gain 0.6; person 1's plan is
    # dropped from memory and keeps its 0. Person 1 runs another plan than
    # last iteration (1 of 4): everything ages by 3/4, alike
    pop = population_with([[5.0, 6.0], [3.0], [3.0], [3.0]], [1, 0, 0, 0])
    scored(p, 2, pop, sel, [5.6, 3.0, 3.0, 3.0])
    assert p.churn == pytest.approx(0.25)
    assert p.gain == pytest.approx((0.6 + 0.0) / 2)
    # iteration 3: run again, 4.8: the mean of its later scores is 5.2, gain
    # 0.2, replacing 0.6; person 2 makes a plan that loses (0, weight 1): the
    # older two age by 3/4 again
    w = 0.75 * 0.75
    pop = population_with([[5.0, 5.6], [3.0], [3.0, np.nan], [3.0]], [1, 0, 1, 0])
    scored(p, 3, pop, FakeRunner([0, 0, 1, 0]), [4.8, 3.0, 2.0, 3.0])
    assert p.gain == pytest.approx(w * 0.2 / (w + w + 1))
    # iteration 4: person 0 runs their old best (its value doesn't change);
    # person 2 tries their losing plan again: 3.5, gain 0.5
    pop = population_with([[5.0, 4.8], [3.0], [3.0, 2.0], [3.0]], [0, 0, 1, 0])
    scored(p, 4, pop, sel, [5.0, 3.0, 3.5, 3.0])
    assert p.gain == pytest.approx((w * 0.2 + 1 * 0.5) / (w + w + 1))
    # iteration 5: person 0's plan scores 3.0: mean 4.467, below the best it
    # beat: 0, not -0.533
    pop = population_with([[5.0, 4.8], [3.0], [3.0, 3.5], [3.0]], [1, 0, 0, 0])
    scored(p, 5, pop, sel, [3.0, 3.0, 3.0, 3.0])
    assert p.gain == pytest.approx(1 * 0.5 / (w + w + 1))


def test_plans_are_known_by_the_score_written_whatever_the_learning_rate():
    """With a learning rate below 1 the stored score is an average: the
    plans run are still recognised (no plan change, the tracked plan run
    again), as the policy reads the score the controller wrote."""
    p = policy()
    pop = population_with([[5.0, np.nan], [3.0]], [1, 0])
    pop = scored(p, 1, pop, FakeRunner([1, 0]), [6.0, 3.0], lr=0.5)  # new plan: its raw score
    pop = scored(p, 2, pop, FakeRunner([0, 0]), [5.4, 3.2], lr=0.5)  # stored (6 + 5.4) / 2
    assert p.churn == 0.0 and p.gain == pytest.approx(0.4)
    scored(p, 3, pop, FakeRunner([0, 0]), [5.2, 3.0], lr=0.5)
    assert p.churn == 0.0 and p.gain == pytest.approx((5.4 + 5.2) / 2 - 5.0)


def test_gain_forgets_a_plan_that_beat_the_best_if_it_is_never_run_again():
    p = policy()
    pop = population_with([[5.0, np.nan], [3.0, np.nan], [1.0], [1.0]], [1, 1, 0, 0])
    scored(p, 1, pop, FakeRunner([1, 1, 0, 0]), [6.0, 2.0, 1.0, 1.0])
    # both go back to their old plans (2 of 4 change: everything ages by 1/2)
    pop = population_with([[5.0], [3.0], [1.0], [1.0]], [0, 0, 0, 0])
    scored(p, 2, pop, FakeRunner([0] * 4), [5.0, 3.0, 1.0, 1.0])
    # the winner never ran again: not counted; the loser's 0 is
    assert p.kind_totals[0].sum() == pytest.approx(0.5) and p.gain == pytest.approx(0.0)
    assert not p.aged.used.any()


def test_gain_credits_the_strategy_that_made_the_plan():
    p = policy(per_kind=True)
    names = ("ChangeExpBetaSelector", "Reroute", "TimeAllocationMutator+Reroute")
    innovative = (False, True, True)
    pop = population_with([[5.0, np.nan], [3.0, np.nan]], [1, 1])
    scored(p, 1, pop, FakeRunner([2, 1], names, innovative), [6.0, 2.0])
    # the runner names only the strategies it used this iteration
    pop = population_with([[5.0, 6.0], [3.0, 2.0]], [1, 0])
    scored(p, 2, pop, FakeRunner([0, 0], names[:1], innovative[:1]), [5.5, 3.0])
    # kinds: reroute, mode, time: the time mutation gets the 0.5, reroute the 0
    assert p.kind_gain[0] == 0.0 and np.isnan(p.kind_gain[1])
    assert p.kind_gain[2] == pytest.approx(0.5)
    # person 1 went back to their old plan (1 of 2 changed): both aged by 1/2
    assert p.kind_totals[0].tolist() == [0.5, 0.0, 0.5]


def test_placebos_rerun_best_plans_at_the_churn_rate_once_each():
    p = policy()
    # iteration 1: persons 0-99 make plans that lose; persons 100-199 re-run
    # their best (3 -> 3.5): at the churn rate (1/2), placebos that won
    pop = population_with([[3.0, np.nan]] * 100 + [[3.0, 1.0]] * 100, [1] * 100 + [0] * 100)
    scored(p, 1, pop, FakeRunner([1] * 100 + [0] * 100), [2.0] * 100 + [3.5] * 100)
    placebos = p.placebo.used.sum()
    assert 25 < placebos < 75 and p.noise is None
    # iteration 2: they run it again, 3.2: 0.2 above the score before; the
    # others run their losing plans again (no one changes plan: no ageing,
    # no new placebos)
    pop = population_with([[3.0, 2.0]] * 100 + [[3.5, 1.0]] * 100, [1] * 100 + [0] * 100)
    scored(p, 2, pop, FakeRunner([0] * 200), [2.0] * 100 + [3.2] * 100)
    assert p.churn == 0.0
    assert p.noise == pytest.approx(0.2) and p.gain == pytest.approx(0.0)
    assert p.placebo.totals()[0].sum() == pytest.approx(placebos)


def test_gain_and_placebos_come_only_from_the_persons_the_policy_steers():
    """With ``use_sets``, agents of other strategy sets (freight replanning by
    its own strategies) are neither placebos nor new plans: their re-runs
    swing far more than persons' (Open Lausitz 1% stopped innovating at
    iteration 9 on a noise that was mostly theirs)."""
    p = policy()
    codes = np.array([0] * 100 + [1] * 50 + [0] * 50)  # 100-149: freight
    p.use_sets(SimpleNamespace(names=("person", "freight"), codes=codes), "person")
    # iteration 1: persons 0-99 make plans that lose; freight 100-149 and
    # persons 150-199 re-run their best (3 -> 3.5)
    pop = population_with([[3.0, np.nan]] * 100 + [[3.0, 1.0]] * 100, [1] * 100 + [0] * 100)
    scored(p, 1, pop, FakeRunner([1] * 100 + [0] * 100), [2.0] * 100 + [3.5] * 100)
    assert p.placebo.used.any() and not p.placebo.used[100:150].any()
    # iteration 2: persons' best plans 3.2 (0.2 above 3), freight's 50
    pop = population_with([[3.0, 2.0]] * 100 + [[3.5, 1.0]] * 100, [1] * 100 + [0] * 100)
    scored(p, 2, pop, FakeRunner([0] * 200), [2.0] * 100 + [50.0] * 50 + [3.2] * 50)
    assert p.noise == pytest.approx(0.2) and p.gain == pytest.approx(0.0)


def test_freight_innovations_are_not_the_policys_gain():
    p = policy()
    codes = np.array([1] * 50 + [0] * 50)  # 0-49: freight
    p.use_sets(SimpleNamespace(names=("person", "freight"), codes=codes), "person")
    # freight's new plans score 6 against a best of 3, persons' 2 against 3
    pop = population_with([[3.0, np.nan]] * 100, [1] * 100)
    scored(p, 1, pop, FakeRunner([1] * 100), [6.0] * 50 + [2.0] * 50)
    assert p.aged.used[50:].any() and not p.aged.used[:50].any()
    assert p.gain == pytest.approx(0.0)


def test_placebos_are_drawn_from_the_run_seed():
    def placebos(seed):
        p = policy()
        p.seed = seed
        pop = population_with([[3.0, np.nan]] * 100 + [[3.0, 1.0]] * 100, [1] * 100 + [0] * 100)
        scored(p, 1, pop, FakeRunner([1] * 100 + [0] * 100), [2.0] * 100 + [3.5] * 100)
        return p.placebo.used.any(axis=1)

    assert (placebos(1) == placebos(1)).all()
    assert (placebos(1) != placebos(2)).any()


def test_churn_is_the_plan_change_rate():
    p = policy()
    sel = FakeRunner([0, 0, 0, 0])
    pop = population_with([[3.0, 2.0]] * 4, [0] * 4)
    scored(p, 1, pop, sel, [3.0] * 4)
    # no one innovates; persons 1 and 3 switch to their other plan
    pop = population_with([[3.0, 2.0]] * 4, [0, 1, 0, 1])
    scored(p, 2, pop, sel, [3.0, 2.0, 3.0, 2.0])
    assert p.churn == pytest.approx(0.5)


def test_share_holds_at_its_start_until_gain_and_noise_are_measured():
    """In the first iteration every new plan that won waits for its next
    run: gain 0, noise 0. The share holds (it used to drop to 0)."""
    p = policy()
    p.gain, p.noise = 0.0, 0.0
    p.on_iteration_end(state(1))
    assert p.share == 0.5 and p.phase == "innovate"
    p.gain, p.noise = 0.004, 0.002
    p.on_iteration_end(state(2))
    assert p.share == pytest.approx(0.004 / (0.004 + 0.002))


def test_excess_share_is_the_part_of_the_gain_that_is_not_noise():
    p = policy(share_rule="excess", share_min=0.05)
    p.gain, p.noise = 0.004, 0.001
    p.on_iteration_end(state(1))
    assert p.share == pytest.approx(0.75)
    p.gain = 0.0009  # below the noise: the floor, while innovating
    p.on_iteration_end(state(2))
    assert p.share == pytest.approx(0.05)
    # z test: the margin is the noise plus z standard errors
    q = policy(share_rule="excess", share_min=0.05, stop_test="z", z=2.0)
    q.gain, q.noise, q.se = 0.004, 0.001, 0.0005
    q.on_iteration_end(state(1))
    assert q.margin() == pytest.approx(0.002) and q.share == pytest.approx(0.5)


def test_fixed_share_holds():
    p = policy(share_rule="fixed", start=0.3)
    p.gain, p.noise = 0.004, 0.001
    p.on_iteration_end(state(1))
    assert p.share == 0.3


@pytest.mark.parametrize("rule", ["ratio", "excess"])
def test_kind_shares_match_the_one_share_when_the_kinds_gain_alike(rule):
    kw = {"share_rule": rule, "share_min": 0.05 if rule == "excess" else 0.0}
    one, kinds = policy(**kw), policy(per_kind=True, **kw)
    k = len(kinds.innov)
    kinds.kind_totals[:] = np.array([100.0, 100.0 * 0.3, 100.0 * 0.3 ** 2, 100.0])[:, None]
    for p in (one, kinds):
        p.gain, p.noise = 0.3, 0.1
        p.update_share()
    expect = 0.75 if rule == "ratio" else 2 / 3
    assert one.share == pytest.approx(expect) and kinds.share == pytest.approx(expect)
    assert kinds.kind_share == pytest.approx(np.full(k, expect / k))


def test_excess_kind_shares_floor_splits_by_weight():
    p = policy(per_kind=True, share_rule="excess", share_min=0.06)
    p.kind_totals[:] = np.array([100.0, 100.0 * 0.05, 100.0 * 0.05 ** 2, 100.0])[:, None]
    p.gain, p.noise = 0.05, 0.1  # every kind below the noise
    p.update_share()
    assert p.share == pytest.approx(0.06) and p.kind_share == pytest.approx(np.full(3, 0.02))


def test_shrunk_kind_gains_pool_kinds_the_data_cant_tell_apart():
    p = policy(per_kind=True)
    k = len(p.innov)

    def kinds(n, mean, sd):
        n, mean, sd = (np.broadcast_to(np.asarray(x, dtype=float), (k,)) for x in (n, mean, sd))
        p.kind_totals[:3] = [n, n * mean, n * (mean ** 2 + sd ** 2)]

    kinds(100.0, np.linspace(-0.01, 0.01, k), 1.0)  # within their noise: all pooled
    np.testing.assert_allclose(p.gain_shrunk(), 0.0, atol=1e-12)
    kinds(1e6, np.r_[0.3, np.full(k - 1, -0.1)], 0.01)  # far apart on lots of evidence
    np.testing.assert_allclose(p.gain_shrunk(), np.r_[0.3, np.full(k - 1, -0.1)], atol=1e-6)
    kinds(1e4, np.r_[0.02, np.full(k - 1, -0.002)], 1.0)  # in between: part of the way
    g = p.gain_shrunk()
    pooled = (0.02 - 0.002 * (k - 1)) / k
    assert (g[1:] > -0.002).all() and (g[1:] < pooled).all() and g[0] < 0.02
    p.kind_totals[:, 1] = 0.0  # a kind with no evidence left takes the pooled mean
    assert p.gain_shrunk()[1] == pytest.approx(p.kind_totals[1].sum() / p.kind_totals[0].sum())


def test_innovation_stops_after_one_plan_change_per_person_once_the_noise_stops_falling():
    p = policy()
    # the gain equal to the noise throughout, a churn rate of 0.5 (a window
    # of 2 iterations); the noise falls until 4, then holds
    for it, z in enumerate([9, 8, 7, 6, 5, 5, 5, 5, 5]):
        p.gain, p.noise, p.churn = z, z, 0.5 if it > 0 else 0.0
        p.on_iteration_end(state(it))
        if p.phase != "innovate":
            break
    # stable from 6 (5 >= the 5 at 4): counts 0.5 at 6 and 7
    assert p.select_start == 8 and p.share == 0.0 and p.noise_floor == 5


def test_the_stop_window_is_one_plan_change_per_person():
    p = policy()
    p.gain, p.noise = 1.0, 1.0  # at the noise, which holds
    ends = None
    for it in range(40):
        p.churn = 0.25 if it > 0 else 0.0  # a window of 4 iterations
        p.on_iteration_end(state(it))
        if p.phase != "innovate":
            ends = it
            break
    # stable from iteration 4 (clock 1.0 against 0 at iteration 0), then
    # 4 iterations of 0.25: one plan change per person
    assert ends == 7


def test_z_stop_waits_for_the_gain_to_be_significantly_above_the_noise():
    for test, stops in (("mean", False), ("z", True)):
        p = policy(stop_test=test)
        for it in range(10):
            p.gain, p.noise, p.se, p.churn = 0.0011, 0.001, 0.0002, 0.5  # above, not significantly
            p.on_iteration_end(state(it))
        assert (p.select_start is not None) == stops


def test_variance_of_a_weighted_mean():
    g, w = np.array([0.0, 1.0, 2.0, 1.0]), np.array([1.0, 0.5, 0.25, 1.0])
    totals = (w.sum(), (w * g).sum(), (w * g ** 2).sum(), (w ** 2).sum())
    mean = (w * g).sum() / w.sum()
    var = (w * (g - mean) ** 2).sum() / w.sum()
    assert _variance_of_mean(totals) == pytest.approx(var * (w ** 2).sum() / w.sum() ** 2)
    assert _variance_of_mean((0.0, 0.0, 0.0, 0.0)) == 0.0


def test_select_only_ends_once_the_noise_is_back_to_its_value_at_the_stop():
    p = policy(select_end="floor")
    p.phase, p.select_start, p.noise_floor = "select", 3, 1.0
    for it, z in enumerate([2, 4, 3, 2, 1.5, 1.1, 0.99, 0.9], start=3):
        p.noise = z
        st = state(it)
        p.on_iteration_end(st)
        if p.stopped_at is not None:
            break
    assert p.stopped_at == 9 and st.stop and p.stop_reason == "floor"


def test_innovation_stops_before_the_cap():
    p = policy(max_iterations=200)
    p.gain, p.noise = 1.0, 0.1  # always worth innovating
    for it in range(200):
        st = state(it)
        p.on_iteration_end(st)
        if p.stopped_at is not None:
            break
    # forced off with 10% of the cap left; nobody changes plan (churn 0), so
    # no settle window fills, and the cap ends the run
    assert p.select_start == 180 and p.stopped_at == 199 and p.stop_reason == "cap"
    q = policy(max_iterations=200, select_end="floor", select_share=0.5)
    q.gain, q.noise = 1.0, 0.1
    for it in range(200):
        q.on_iteration_end(state(it))
        if q.stopped_at is not None:
            break
    # the first runs' rule: the noise unchanged, at its floor at once
    assert q.select_start == 100 and q.stopped_at == 100 and q.stop_reason == "floor"


def test_the_cap_defaults_to_the_controllers_iterations():
    p = policy()
    assert p.max_iterations is None
    p.on_startup(SimpleNamespace(params=SimpleNamespace(seed=3, iterations=300)))
    assert p.max_iterations == 300 and p.select_reserve() == 30
    q = policy(max_iterations=1000)
    q.on_startup(SimpleNamespace(params=SimpleNamespace(seed=3, iterations=300)))
    assert q.max_iterations == 1000  # set explicitly: kept


def select_only(p, persons=1000):
    """``p`` just after innovation stopped (at iteration 10), for persons."""
    p.phase, p.select_start, p.noise_floor = "select", 10, 1.0
    p.prev_key = np.zeros(persons)
    return p


def select_state(it, score):
    st = IterationState(it, False, None)
    st.metrics = {"score_executed": score}
    return st


def run_select(p, scores, noises, churn):
    """Select-only iterations from 10: ``(the iteration the run ended, why)``."""
    for k, (y, z) in enumerate(zip(scores, noises)):
        p.churn, p.noise = churn, z
        p.on_iteration_end(select_state(10 + k, y))
        if p.stopped_at is not None:
            return p.stopped_at, p.stop_reason
    return None, None


RISING = [70.0 + 0.1 * k + 0.01 * (-1) ** k for k in range(200)]  # a clear upward trend
FALLING = [2.0 - 0.005 * k + 0.001 * (-1) ** k for k in range(200)]
FLAT_SCORE = [73.0 + 0.01 * (-1) ** k for k in range(200)]
FLAT_NOISE = [1.5 + 0.001 * (-1) ** k for k in range(200)]


def test_select_only_ends_after_one_plan_change_per_person():
    # the score still rising and the noise still falling: only the churn cap
    # ends it, once the churn rate sums to 1 (4 iterations at 0.25)
    p = select_only(policy())
    assert run_select(p, RISING, FALLING, churn=0.25) == (13, "churn")
    assert p.select_clock == pytest.approx(1.0)


def test_select_only_ends_once_the_score_and_the_noise_have_settled():
    # churn 0.05: the settle window, half a plan change per person, is 10
    # iterations, starting at the innovation stop; both flat end it there
    p = select_only(policy())
    assert run_select(p, FLAT_SCORE, FLAT_NOISE, churn=0.05) == (19, "settled")


@pytest.mark.parametrize("scores, noises", [(FLAT_SCORE, FALLING), (RISING, FLAT_NOISE)])
def test_select_only_goes_on_while_the_score_or_the_noise_still_moves(scores, noises):
    # one settled alone isn't enough: the churn cap ends it (20 iterations at 0.05)
    p = select_only(policy())
    assert run_select(p, scores, noises, churn=0.05) == (29, "churn")


def test_select_only_ends_at_the_iteration_cap():
    p = select_only(policy(max_iterations=15))
    assert run_select(p, RISING, FALLING, churn=0.05) == (14, "cap")


def run_grid(kind, pol, iterations, seed=1, persons=800):
    stats = InnovationStatsListener_inmemory(pol)
    c = grids.controller(kind, seed=seed, iterations=iterations, strategies_=pol,
                         listeners=[stats, pol], persons=persons)
    c.run()
    return stats.rows


class InnovationStatsListener_inmemory(InnovationStatsListener):
    def __init__(self, pol):
        import tempfile

        super().__init__(tempfile.mkdtemp(), policy=pol, flush_every=0, log_all_until=0,
                         log_every=10**9)

    def on_shutdown(self, controller):
        pass


@pytest.mark.parametrize("kw", [{}, {"per_kind": True, "share_rule": "excess", "share_min": 0.05,
                                     "stop_test": "z", "hold_while_noise_falls": True}])
def test_adaptive_share_runs_are_reproducible_and_stop(kw):
    params = AdaptiveShareParams(max_iterations=200, share_max=0.5, **kw)
    a = run_grid("multimodal", AdaptiveShare(grids.strategies(), params), 200)
    b = run_grid("multimodal", AdaptiveShare(grids.strategies(), params), 200)
    cols = ("share", "score_exec_mean", "mode_share_car", "policy_gain", "policy_null")
    assert [[r[c] for c in cols] for r in a] == [[r[c] for c in cols] for r in b]
    # nearly deterministic scores: the noise is near 0, the share at its cap,
    # and innovation goes on until the cap forces it off
    assert max(r["share"] for r in a) <= 0.5 + 1e-12
    assert a[2]["share"] > 0  # innovating from the start (no empty second iteration)
    assert len(a) <= 200 and a[-1]["share"] == 0.0 and a[-1]["phase"] in ("select", "done")


def test_the_summary_says_which_test_ended_the_run(tmp_path):
    pol = AdaptiveShare(grids.strategies(), AdaptiveShareParams(max_iterations=40, share_max=0.5))
    stats = InnovationStatsListener(tmp_path, policy=pol, flush_every=0)
    grids.controller("multimodal", seed=1, iterations=40, strategies_=pol,
                     listeners=[stats, pol], persons=200).run()
    stop = json.loads((tmp_path / "final_summary.json").read_text())["stop"]
    assert stop["stop_reason"] == pol.stop_reason and stop["stop_reason"] is not None
    assert stop["stopped_at"] == pol.stopped_at and stop["select_start"] == pol.select_start


def test_share_holds_while_the_noise_falls():
    p = policy(share_rule="excess", share_min=0.05, hold_while_noise_falls=True)
    for it, z in enumerate([9, 8, 7, 6, 5, 5, 5]):  # the noise falls until 4
        p.gain, p.noise, p.churn = 4 * z, z, 0.5 if it > 0 else 0.0
        p.on_iteration_end(state(it))
        if it < 6:
            assert p.share == 0.5  # held at the start while the noise falls
    assert p.share == pytest.approx(0.75)  # stable from 6: (G - N) / G
    q = policy(share_rule="excess", share_min=0.05)
    q.gain, q.noise = 1.0, 2.0
    q.on_iteration_end(state(0))
    assert q.share == 0.05  # without the hold: to the floor at once


def test_z_select_end_allows_for_the_noises_standard_error():
    for test, ends in (("mean", False), ("z", True)):
        p = policy(stop_test=test, select_end="floor")
        p.phase, p.select_start, p.noise_floor = "select", 3, 1.0
        p.noise, p.se_noise = 1.1, 0.1  # within 1.645 standard errors of the floor
        p.on_iteration_end(state(3))
        assert (p.stopped_at is not None) == ends


def test_run_ids_name_their_stop_test():
    from experiments.adaptive_innovation.adaptive_runs import adaptive_params

    d = AdaptiveShareParams()
    assert d.stop_test == "mean" and d.per_kind and d.share_max == 0.5  # the defaults
    assert adaptive_params("kind-ratio-churnclock-cap50-settled", 1500) == AdaptiveShareParams(max_iterations=1500)
    # ids without settled: the first runs' select-only end, 100 iterations kept for it
    first = adaptive_params("kind-ratio-churnclock-cap50", 1500)
    assert first.select_end == "floor" and round(first.select_share * 1500) == 100
    assert adaptive_params("share-ratio-churnclock-ztest", 1500).stop_test == "z"
    # ids without ztest run the mean test
    old = adaptive_params("kind-ratio-churnclock", 1500)
    assert old.stop_test == "mean" and old.share_max == 1.0
    with pytest.raises(ValueError):
        adaptive_params("share-ratio-shareclock", 1500)  # removed


def test_the_share_is_capped_at_one_half_by_default():
    for per_kind in (False, True):
        p = AdaptiveShare(grids.strategies(), AdaptiveShareParams(per_kind=per_kind))
        p.gain, p.noise, p.churn = 4.0, 1.0, 0.5  # ratio 0.8
        p.on_iteration_end(state(2))
        assert p.share == pytest.approx(0.5)
        if per_kind:
            assert p.kind_share.sum() == pytest.approx(0.5)


def test_rerun_memory_keeps_plans_for_the_wait_to_run_again():
    from experiments.adaptive_innovation.adaptive_runs import adaptive_params

    with pytest.raises(ValueError):
        policy(memory="nonsense")
    for churn, by_churn, by_rerun in ((0.2, 0.2, 0.2), (0.5, 0.5, 0.5), (0.9, 0.9, 0.1)):
        p, q = policy(), policy(memory="rerun")
        p.churn = q.churn = churn
        assert p.age_rate() == pytest.approx(by_churn) and q.age_rate() == pytest.approx(by_rerun)
    assert adaptive_params("kind-ratio-churnclock-rerunmemory-cap90", 1500).memory == "rerun"


def test_innovate_only_limits_the_strategies():
    """``innovate_only``: those persons innovate at the share, with the named
    strategies only (Open Berlin's freight: ReRoute); ``select_only`` wins."""
    from mobslim.replanning import (
        ChangeExpBetaSelector,
        PlanStrategy,
        RandomSelector,
        Reroute,
        StrategyManager,
        SubtourModeChoice,
        TimeAllocationMutator,
    )
    from mobslim.replanning.adaptive import InnovationShare

    reroute = PlanStrategy(RandomSelector(), [Reroute()], name="ReRoute")
    base = StrategyManager([
        (0.6, PlanStrategy(ChangeExpBetaSelector())),
        (0.15, reroute),
        (0.15, PlanStrategy(RandomSelector(), [SubtourModeChoice(["car", "pt"], ["car"]), Reroute()])),
        (0.1, PlanStrategy(RandomSelector(), [TimeAllocationMutator(), Reroute()])),
    ], max_plans=3)
    policy = InnovationShare(base)
    policy.share = 0.5
    n = 4000
    freight = np.arange(n) % 2 == 0
    policy.innovate_only = (freight, {"ReRoute"})
    codes = policy.choose_many(1, np.random.default_rng(1), n)
    innovating = codes != 0
    assert set(codes[freight & innovating].tolist()) == {1}
    assert set(codes[~freight & innovating].tolist()) == {1, 2, 3}
    for group in (freight, ~freight):  # both innovate at the share
        assert abs(innovating[group].mean() - 0.5) < 0.05
    policy.select_only = np.arange(n) < 100
    codes = policy.choose_many(1, np.random.default_rng(2), n)
    assert (codes[:100] == 0).all()
    policy.innovate_only = (freight, {"nothing"})
    with pytest.raises(ValueError, match="innovate_only"):
        policy.choose_many(1, np.random.default_rng(3), n)
