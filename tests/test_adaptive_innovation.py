"""Adaptive innovation: gain/drift measurement, the adaptive share and the
per-agent bandit (see experiments/adaptive_innovation/PLAN.md)."""

import math

import numpy as np
import pytest

from mobslim import ControllerParams, Population
from mobslim.listeners import IterationState
from mobslim.population import Plan
from mobslim.replanning.adaptive import (
    AdaptiveShare,
    AdaptiveShareParams,
    AgentBandit,
    AgentBanditParams,
    StabilityRule,
    can_change_mode,
)
from mobslim.replanning.innovation import (
    InnovationStatsListener,
    measure,
    winsorized_mean,
)

grids = pytest.importorskip("experiments.adaptive_innovation.grids")


class FakeRunner:
    def __init__(self, choice, names, innovative, source):
        self.last_choice = np.asarray(choice, dtype=np.int16)
        self.last_strategy_names = names
        self.last_innovative = innovative
        self.last_source_score = np.asarray(source, dtype=float)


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
    runner = FakeRunner([1, 0, 1], ("ChangeExpBetaSelector", "Reroute"), (False, True),
                        [4.0, np.nan, np.nan])
    s = measure(pop, [6.5, 2.5, 1.0], runner)
    assert s.innovated.tolist() == [True, False, True]
    assert s.rerun.tolist() == [False, True, False]
    assert s.best_before[0] == 5.0 and math.isnan(s.best_before[2])
    np.testing.assert_allclose(s.gain, [1.5, np.nan, np.nan])
    np.testing.assert_allclose(s.drift, [np.nan, -0.5, np.nan])
    # a worse new plan gains 0, not less
    assert measure(pop, [4.0, 3.0, 1.0], runner).gain[0] == 0.0


def test_winsorized_mean_is_robust_and_not_zero():
    g = np.r_[np.zeros(90), np.full(9, 0.1), 100.0]
    assert 0 < winsorized_mean(g) < 0.02  # one lucky score barely counts
    assert np.median(g) == 0.0


# --------------------------------------------------------------- the share

def state(it, score=10.0, shares=(0.5, 0.3, 0.2)):
    m = {"score_executed": score, "car_legs": shares[0] * 1000, "pt_legs": shares[1] * 1000,
         "walk_legs": shares[2] * 1000}
    st = IterationState(it, False, None)
    st.metrics = m
    return st


def policy(**kw):
    return AdaptiveShare(grids.strategies(), AdaptiveShareParams(**kw))


def test_share_goes_down_when_drift_rises():
    p = policy(target=1.0, epsilon=0.0)
    p.ema_gain, p.ema_drift = 0.1, 0.1
    p.on_iteration_end(state(1))
    level = p.share
    assert level == pytest.approx(0.3)  # at the target: holds
    p.ema_drift = 0.4  # noise rises, gain doesn't
    for it in range(2, 6):
        p.on_iteration_end(state(it))
    assert p.share < level
    p.ema_drift = 0.01  # gain well above noise: up, but capped
    for it in range(6, 60):
        p.on_iteration_end(state(it))
    assert p.share == pytest.approx(p.params.share_max)


def test_cooling_reaches_zero_and_stops():
    p = policy(target=1.0, epsilon=0.05, patience=5, ramp=10)
    p.ema_gain, p.ema_drift = 0.01, 0.1  # below epsilon from the start
    shares, it = [], 0
    while p.stopped_at is None and it < 500:
        st = state(it)
        p.on_iteration_end(st)
        shares.append(p.share)
        it += 1
    assert p.stopped_at is not None and st.stop
    assert p.cool_start == 5 and p.select_start == 14  # the ramp hits 0 on its 10th step
    cooling = shares[4:14]
    assert all(a >= b for a, b in zip(cooling, cooling[1:]))  # monotone ramp
    assert shares[-1] == 0.0
    # select-only for the stability window and >= 5% of the run
    n_select = p.stopped_at - p.select_start + 1
    assert n_select >= max(p.params.stability.window, math.ceil(0.05 * (p.stopped_at + 1)))


def test_select_phase_waits_for_stability():
    p = policy(target=1.0, epsilon=1.0, patience=1, ramp=2)
    p.ema_gain, p.ema_drift = 0.0, 0.1
    for it in range(60):  # scores keep moving: never stable
        p.on_iteration_end(state(it, score=10.0 + it))
    assert p.phase == "select" and p.stopped_at is None


def test_cooling_is_forced_before_the_cap():
    p = policy(target=1.0, epsilon=0.0, max_iterations=200)
    p.ema_gain, p.ema_drift = 1.0, 0.1  # always worth innovating
    it = 0
    while p.stopped_at is None:
        st = state(it)
        p.on_iteration_end(st)
        it += 1
    assert p.stopped_at <= 199 and p.select_start is not None


def test_stability_rule():
    rule = StabilityRule(window=3, score_tol=0.01, share_tol=0.01)
    sh = [{"car": 0.5}] * 3
    assert rule.holds([10.0, 10.05, 10.02], sh)
    assert not rule.holds([10.0, 10.2, 10.02], sh)
    assert not rule.holds([10.0, 10.0, 10.0], [{"car": 0.5}, {"car": 0.52}, {"car": 0.5}])
    assert not rule.holds([10.0, 10.0], sh[:2])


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


def test_adaptive_share_runs_are_reproducible_and_stop():
    params = AdaptiveShareParams(target=0.8, epsilon=0.03, max_iterations=200)
    a = run_grid("multimodal", AdaptiveShare(grids.strategies(), params), 200)
    b = run_grid("multimodal", AdaptiveShare(grids.strategies(), params), 200)
    cols = ("share", "score_exec_mean", "mode_share_car")
    assert [[r[c] for c in cols] for r in a] == [[r[c] for c in cols] for r in b]
    assert len(a) < 200 - 60  # stopped by itself, well before the forced cooling
    assert a[-1]["share"] == 0.0 and a[-1]["phase"] in ("select", "done")


# ------------------------------------------------------------------ bandit

def test_bandit_learns_mode_change_on_mode_only_grid():
    params = AdaptiveShareParams(target=0.8, epsilon=0.0, max_iterations=200)
    pol = AgentBandit(grids.strategies(), params)
    rows = run_grid("modeonly", pol, 50)
    n = {k: sum(r.get(f"{k}_n", 0) or 0 for r in rows[1:21]) for k in ("reroute", "mode", "time")}
    # mode change is the most used innovation early on, well above its
    # uniform 1/3, and rerouting (which can't help) is barely used
    assert n["mode"] > n["time"] > n["reroute"]
    assert n["mode"] / sum(n.values()) > 0.45
    assert n["reroute"] / sum(n.values()) < 0.1
    means = pol.describe()["pop_mean_gain"]
    assert means["Reroute"] < 0.01


def test_bandit_exploration_floor_and_mode_mask():
    pop_n = 2000
    pol = AgentBandit(grids.strategies(), AdaptiveShareParams(target=1.0),
                      AgentBanditParams(explore=0.1),
                      can_change_mode=np.arange(pop_n) % 2 == 0)
    pol._ensure(pop_n)
    # strong evidence that mode change pays: without exploration, everyone
    # allowed would bid it
    pol.pop_count[:] = 100.0
    pol.pop_sum[:] = [0.0, 100.0, 0.0]
    rng = np.random.default_rng(0)
    codes = pol.choose_many(1, rng, pop_n)
    innov = np.isin(codes, pol.innov)
    budget = int(round(pol.share * pop_n))
    assert innov.sum() == budget
    mode_code = pol.innov[pol.mode_strategy[0]]
    # never offered to persons who can't change mode
    assert not (codes[1::2] == mode_code).any()
    # some budget went to strategies no bid would choose (the floor)
    others = innov & (codes != mode_code)
    assert others.sum() >= 0.5 * pol.bandit.explore * budget


def test_can_change_mode():
    plans = {
        0: Plan.builder().act("h", 0, end_time=1.0).leg("car").act("w", 1, end_time=2.0)
        .leg("car").act("h", 0).build(),  # closed: can
        1: Plan.builder().act("h", 0, end_time=1.0).leg("car").act("w", 1).build(),  # open
        2: Plan.builder().act("h", 0, end_time=1.0).leg("bike").act("w", 1, end_time=2.0)
        .leg("bike").act("h", 0).build(),  # unknown mode
    }
    assert can_change_mode(Population.from_plans(plans), ("car", "pt")).tolist() == [True, False, False]


def test_bandit_without_pooling_bids_for_everyone():
    pol = AgentBandit(grids.strategies(), AdaptiveShareParams(target=1.0),
                      AgentBanditParams(k=0.0, explore=0.0))
    pol._ensure(1000)
    pol.pop_count[:] = 10.0
    pol.pop_sum[:] = [1.0, 2.0, 3.0]
    codes = pol.choose_many(1, np.random.default_rng(0), 1000)
    assert np.isin(codes, pol.innov).sum() == int(round(pol.share * 1000))
