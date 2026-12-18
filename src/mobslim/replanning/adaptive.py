"""Adaptive innovation: replanning that sets its own innovation share and
decides when the run is finished.

:class:`AdaptiveShare` is both the controller's strategy chooser
(``choose_many``, for :class:`~mobslim.replanning.VectorRunner`) and a
:class:`~mobslim.listeners.ControllerListener` (it learns from each
iteration's raw scores): pass it as the controller's ``strategies`` *and*
as a listener. Every iteration it measures

* the **gain** ``G``: how much new plans improve on the best plan their
  owner had. Every new plan is tracked while it is in memory. Its first
  score only decides whether it beat the best (it was chosen on it, so it
  is biased): one that didn't is worth 0 at once, one that did waits for
  its next run. From then on its gain is the mean of its later scores less
  the best it beat, at least 0 (the person can always go back to that best),
  revised on every run (a loser tried again too); a plan dropped from
  memory keeps its last value;
* the **noise** ``N``: the same for **placebos**, re-runs of a best plan
  taken as new plans (its score this iteration the first score, the stored
  score before it the one to beat). Their true gain is 0, and they are
  tracked, floored and aged exactly as new plans, so ``N`` is what the
  gain measure gives for plans that are no better;
* the **churn rate**: the share of persons running another plan than last
  iteration (a new one, or a switch between remembered ones).

Both means weigh each tracked plan by its age: 1 when made, times
``1 - churn`` every iteration, so each pools about the last plan change per
person, at any rate. Placebos are drawn at the churn rate too.
``memory="rerun"``: times ``1 - min(churn, 1 - churn)``, so a plan is
remembered for at least the ``1 / (1 - churn)`` iterations a new plan waits
to be run again (the same at a churn rate up to 1/2; above it, longer than
``1 / churn``), for shares above 1/2.

**The share** (``share_rule``) innovating next iteration, once both ``G``
and ``N`` are above 0 (until then it holds at ``start``):

* ``"ratio"``: ``G / (G + N)``;
* ``"excess"``: ``(G - M) / G``, the part of the gain that is not noise,
  at least ``share_min`` while innovating (below it, too few new plans to
  keep measuring). ``M`` is the stop's margin (below), so the share
  reaches ``share_min`` just as the stop rule starts counting;
* ``"fixed"``: ``start`` throughout (a control; ``share_max`` doesn't apply).

The share is at most ``share_max``. Where scores are nearly deterministic
the noise is close to 0 and either rule gives nearly everyone innovating;
then plans age away within an iteration (at a churn rate of ``s`` a plan's
memory is about ``1 / s`` iterations, and a new plan waits about
``1 / (1 - s)`` to be run again) and no one re-runs a plan to be a
placebo, so nothing can be measured. ``share_max = 1/2``, the default,
is the largest share at which a new plan is, on average, run again before
it ages away.

With ``per_kind`` (the default), each innovative strategy ``j`` has its
own share from its own gain ``g_j``, pulled towards ``G`` as far as the
kinds can't be told apart (empirical Bayes, :meth:`AdaptiveShare.gain_shrunk`), weighted
by its strategy weight ``w_j`` (the weights summing to 1): ``"ratio"``:
``w_j g_j / (N + sum_k w_k g_k)``; ``"excess"``: ``w_j (g_j - M)+ /
sum_k w_k g_k``. Kinds that gain alike innovate exactly as one share would.

**Innovation stops** once the gain is no more than the margin ``M``, with
the noise no longer falling (no lower than one window ago), for one
window. ``M`` is ``N`` (``stop_test="mean"``, the default), or ``N``
plus ``z`` standard errors of ``G - N`` (from the tracked plans' weights;
``stop_test="z"``), so innovation goes on only while the gain is
significantly above the noise. The z test stops as soon as the gain can't
be told from the noise: where the gains vary widely early on (a few large
mode switches) and a re-run's score barely changes (the noise close to 0),
that is within a few iterations. A window is one plan change per person:
each iteration adds the churn rate. So one clock, the churn rate, ages the
tracked plans, draws the placebos and times the stop.

``hold_while_noise_falls``: the share holds too while the noise is
falling (early on, the network settling from the initial plans lifts every
re-run's score, so gain and noise can't be compared; the stop rule's own
condition, applied to the share).

**Select-only** follows, with each person's selection strategies, and the
run ends (``state.stop``) at the first of (``select_end="settled"``, the
default):

* **the churn cap**: ``select_window`` plan changes per person (the churn
  rate summed since innovation stopped; 1 by default, the innovation
  stop's own window);
* **settled**: over the last ``settle_window`` plan changes per person
  (0.5 by default), both the executed score has peaked (its mean over the
  window's second half is no higher than over its first, give or take its
  standard error, the iteration-to-iteration spread of the score) and the
  noise is stable (its mean over the second half no lower than over the
  first, likewise). Either alone ends too early: the noise alone stopped
  Open Berlin 1% 31-43 iterations after innovation stopped, 0.2-0.3 below
  the score select-only goes on to reach;
* **the iteration cap**: ``max_iterations`` (by default the controller's
  ``iterations``), of which the last ``select_share`` (10%) are kept for
  select-only: innovation stops by then at the latest.

The settle window starts where innovation stopped (the score and the
noise both jump there). Which condition ended the run is
``stop_reason``: ``"churn"``, ``"settled"`` or ``"cap"``.

``select_end="floor"`` (the first runs' rule): select-only ends instead
once the noise is back to its value when innovation stopped
(``stop_test="z"``: no longer significantly above it, by ``z`` of its
standard errors), or at the cap (``stop_reason="floor"`` or ``"cap"``).
Under congestion the noise rises when innovation stops and may never come
back.

Plans are known by their stored score (plan ids change when the store is
compacted), read after the controller has written it; two plans of one
person with exactly the same stored score count as one.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from mobslim.listeners import ControllerListener, IterationState
from mobslim.replanning.innovation import measure
from mobslim.replanning.strategy import StrategyManager

SHARE_RULES = ("ratio", "excess", "fixed")
STOP_TESTS = ("mean", "z")
SELECT_ENDS = ("settled", "floor")
CLOCK_EPS = 1e-9  # a churn clock that sums to a window by steps (0.05 x 10) reaches it
MEMORIES = ("churn", "rerun")


class InnovationShare(ControllerListener):
    """A strategy chooser for :class:`~mobslim.replanning.VectorRunner`: a
    share of persons, drawn at random, innovate (each with an innovative
    strategy of ``base``, by its relative weight, or by ``kind_share``);
    the others select (by the selection strategies' weights). ``base``'s
    weights between the two groups and its ``disable_innovation_at`` are
    ignored. Subclasses set the share (:meth:`share_at`). ``select_only``:
    a mask of persons who never innovate (say, freight that keeps its
    plans), set before the run. ``innovate_only``: ``(mask, names)``, persons
    who innovate only with the innovative strategies named (say, freight
    that only reroutes, as Open Berlin's), set before the run.

    With :meth:`use_sets` (a ``PersonStrategyManager``, say MATSim's
    subpopulations), the policy steers only the persons of one set; the
    others are replanned by their own set's manager (its weights, annealing
    and innovation stop), and are left out of what the policy measures."""

    def __init__(self, base: StrategyManager):
        strategies = list(base.strategies)
        self.innov = [k for k, (_, s) in enumerate(strategies) if s.is_innovative]
        self.select = [k for k, (_, s) in enumerate(strategies) if not s.is_innovative]
        if not self.innov or not self.select:
            raise ValueError("an innovation share needs innovative and selection strategies")
        self.innov_weights = np.array([strategies[k][0] for k in self.innov], dtype=float)
        self.select_weights = np.array([strategies[k][0] for k in self.select], dtype=float)
        self.names = [s.name for _, s in strategies]
        self.base = base
        self.max_plans = base.max_plans
        self.removal_selector = base.removal_selector
        self.disable_innovation_at = None
        self.share = 0.0
        self.kind_share: Optional[np.ndarray] = None  # per innovative strategy, summing to share
        self.phase = "innovate"
        self.select_only: Optional[np.ndarray] = None
        self.innovate_only: Optional[tuple] = None  # (mask, strategy names)
        self.sets = None  # a PersonStrategyManager (use_sets)
        self.policy_set: Optional[str] = None

    def share_at(self, iteration: int) -> float:
        """The share innovating at ``iteration``."""
        return self.share

    def use_sets(self, sets, name: str) -> "InnovationShare":
        """Steer only the persons of ``sets``' set ``name`` (see the class docs)."""
        if name not in sets.names:
            raise ValueError(f"no strategy set {name!r} (sets: {', '.join(sets.names)})")
        self.sets, self.policy_set = sets, name
        return self

    def governed(self, n: int) -> Optional[np.ndarray]:
        """Which of ``n`` persons the policy steers (``use_sets``), or ``None``: all."""
        sets = getattr(self, "sets", None)
        if sets is None:
            return None
        mine = sets.codes == sets.names.index(self.policy_set)
        return mine if len(mine) == n else None

    def choose_groups(self, iteration: int, rng, n: int, population=None):
        """``([(manager, strategy, rows)], persons steered or None)`` for the
        :class:`~mobslim.replanning.VectorRunner`."""
        choice = np.asarray(self.choose_many(iteration, rng, n, population), dtype=np.int64)
        sets = getattr(self, "sets", None)
        mine = self.governed(n)
        groups = []
        for k, (_, s) in enumerate(self.base.strategies):
            rows = np.flatnonzero(choice == k) if mine is None else np.flatnonzero((choice == k) & mine)
            if len(rows):
                groups.append((self.base, s, rows))
        if mine is not None and not mine.all():
            from mobslim.replanning.vectorised import _choose

            others = np.flatnonzero(~mine)
            u = rng.random(len(others))
            for m, s, rows in _choose(sets.managers, sets.codes[others], np.arange(len(others)), u,
                                      lambda m: m._table(iteration)[0]):
                groups.append((m, s, others[rows]))
        return groups, mine

    def choose_many(self, iteration: int, rng, n: int, population=None) -> np.ndarray:
        """Each person's strategy (an index into ``base.strategies``)."""
        u = rng.random(n)
        v = rng.random(n)
        innovate = u < self.share_at(iteration)
        if self.select_only is not None:
            innovate &= ~self.select_only
        codes = np.empty(n, dtype=np.int64)
        codes[~innovate] = _pick(self.select, self.select_weights, v[~innovate])
        codes[innovate] = _pick(self.innov, self.pick_weights(), v[innovate])
        if self.innovate_only is not None:
            mask, names = self.innovate_only
            limited = innovate & mask
            if limited.any():
                allowed = [i for i, k in enumerate(self.innov) if self.names[k] in names]
                if not allowed:
                    raise ValueError(f"innovate_only: no innovative strategy named {names}")
                w = self.pick_weights()[allowed]
                if w.sum() <= 0:  # a kind share of 0: as the base weights
                    w = self.innov_weights[allowed]
                codes[limited] = _pick([self.innov[i] for i in allowed], w, v[limited])
        return codes

    def pick_weights(self) -> np.ndarray:
        """Relative weights of the innovative strategies for innovators."""
        ks = self.kind_share
        return ks if ks is not None and ks.sum() > 0 else self.innov_weights


@dataclass(frozen=True)
class AdaptiveShareParams:
    start: float = 0.5  # the share until gain and noise are measured (and "fixed"'s)
    per_kind: bool = True  # a share per innovative strategy, from its own gain (False: one share)
    share_rule: str = "ratio"  # "ratio": G / (G + N); "excess": (G - M) / G; "fixed"
    share_min: float = 0.0  # "excess": the share while innovating is at least this
    share_max: float = 0.5  # the share is at most this (see the module docs)
    stop_test: str = "mean"  # the margin: N ("mean") or N + z se ("z")
    hold_while_noise_falls: bool = False  # the share holds while the noise falls
    memory: str = "churn"  # tracked plans age at the churn rate, or ("rerun") at most 1 - churn
    z: float = 1.645  # "z": one-sided 5%
    max_iterations: Optional[int] = None  # hard cap on the run (None: the controller's iterations)
    select_share: float = 0.1  # the cap's last share kept for select-only
    select_end: str = "settled"  # how select-only ends: "settled" or "floor" (see the module docs)
    select_window: float = 1.0  # the churn cap: plan changes per person after innovation stops
    settle_window: float = 0.5  # the score and noise window, in plan changes per person


class AdaptiveShare(InnovationShare):
    """See the module docs. ``base``: a ``StrategyManager`` whose selection
    and innovative strategies (with their relative weights) are used."""

    def __init__(self, base: StrategyManager, params: AdaptiveShareParams = AdaptiveShareParams()):
        super().__init__(base)
        p = self.params = params
        for name, value, allowed in (("share_rule", p.share_rule, SHARE_RULES),
                                     ("stop_test", p.stop_test, STOP_TESTS),
                                     ("memory", p.memory, MEMORIES),
                                     ("select_end", p.select_end, SELECT_ENDS)):
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; one of {allowed}")
        if not 0 < p.start < 1:  # at 0 no new plans, at 1 no re-runs (no placebos)
            raise ValueError("start must be between 0 and 1")
        if not 0 <= p.share_min < p.share_max <= 1:
            raise ValueError("need 0 <= share_min < share_max <= 1")
        if not 0 <= p.select_share < 1:
            raise ValueError("select_share must be in [0, 1)")
        if p.select_window <= 0 or not 0 < p.settle_window <= p.select_window:
            raise ValueError("need 0 < settle_window <= select_window")
        if p.share_rule == "excess" and p.share_min <= 0:
            # at 0 nothing new is made: the gain stops being measured
            raise ValueError("the excess rule needs share_min > 0")
        self.weights = self.innov_weights / self.innov_weights.sum()
        self.share = p.start
        if p.per_kind:
            self.kind_share = p.start * self.weights
        self.aged = AgedPlans(len(self.innov))  # the new plans, per kind
        self.placebo = AgedPlans(1)
        self.gain: Optional[float] = None  # G
        self.noise: Optional[float] = None  # N
        self.se = 0.0  # standard error of G - N
        self.se_noise = 0.0  # standard error of N
        self.kind_gain = np.full(len(self.innov), np.nan)  # each kind's own G
        self.kind_totals = np.zeros((4, len(self.innov)))  # per kind: weight, sum, sum of squares, sum of w^2
        self.churn = 0.0
        self.clock = 0.0  # the churn rate summed while innovating
        self.max_iterations = p.max_iterations  # None: set from the controller at startup
        self.select_clock = 0.0  # the churn rate summed since innovation stopped
        self.settling: list = []  # select-only: (select_clock, score, noise) at each iteration
        self.stop_reason: Optional[str] = None
        self.history: list[tuple[float, Optional[float]]] = []  # (clock, N) at each iteration's end
        self.waited = 0.0  # the clock since the stop condition began to hold
        self.noise_floor: Optional[float] = None  # N when innovation stopped
        self.select_start: Optional[int] = None
        self.stopped_at: Optional[int] = None
        self.controller = None
        self.seed = 0
        self.prev_key: Optional[np.ndarray] = None  # each person's stored score after last iteration

    # ------------------------------------------------------------ learning
    def on_startup(self, controller) -> None:
        self.controller = controller
        params = getattr(controller, "params", None)
        self.seed = int(getattr(params, "seed", 0))
        if self.max_iterations is None:
            self.max_iterations = getattr(params, "iterations", None)

    def on_scored(self, state: IterationState, scores) -> None:
        if state.iteration == 0 or self.controller is None:
            return
        population = state.scenario.population
        s = measure(population, scores, self.controller.runner)
        old = population.selected_scores()
        changed = s.innovated.copy()
        if self.prev_key is not None and len(self.prev_key) == len(old):
            changed |= old != self.prev_key  # NaN (a new plan) counts as a change
        self.churn = float(changed.mean()) if len(changed) else 0.0
        self._track(s, population, old, state.iteration)

    def on_scoring(self, state: IterationState) -> None:
        """The stored scores are written: they identify the plans run."""
        stored = state.scenario.population.selected_scores()
        for table in (self.aged, self.placebo):
            table.commit(stored)
        self.prev_key = stored

    def _track(self, s, population, old: np.ndarray, iteration: int) -> None:
        """Ages the tracked plans, adds this iteration's runs, new plans and
        placebos, and sets ``gain``, ``noise``, ``se`` and the per-kind
        totals from them."""
        n = len(old)
        scores = population.scores
        a = self.churn
        k_max = max(scores.shape[1], self.max_plans or 1) + 1
        for table in (self.aged, self.placebo):
            table.start(n, k_max, scores, self.age_rate())
            table.run_again(old, s.rerun, s.new_score)
        # gain and noise come from the same persons: those the policy steers
        # (with use_sets; agents of other sets, e.g. freight replanning by
        # their own strategies, re-run with swings far larger than persons',
        # and pooling them made the noise mostly theirs: Open Lausitz 1%
        # stopped innovating at iteration 9 on it)
        mine = self.governed(n)
        rows, kind = self._new_plans(s)
        if mine is not None:
            rows = rows[mine[rows]]
        self.aged.add(rows, s.new_score[rows], s.best_before[rows], kind[rows])
        # placebos: at the churn rate, persons who re-ran their best plan (not
        # already a placebo): this score its first, the stored one the one to beat
        with np.errstate(all="ignore"):
            best = np.max(np.where(np.isnan(scores), -np.inf, scores), axis=1) if scores.shape[1] else old
        draw = np.random.default_rng([self.seed, iteration, 7]).random(n) < a
        if mine is not None:
            draw &= mine
        rows = np.flatnonzero(s.rerun & (old >= best) & ~self.placebo.holds(old) & draw)
        self.placebo.add(rows, s.new_score[rows], old[rows], np.zeros(len(rows), dtype=np.int16))
        t = self.kind_totals = self.aged.totals()
        with np.errstate(all="ignore"):
            self.kind_gain = np.where(t[0] > 0, t[1] / t[0], np.nan)
        pooled = t.sum(axis=1)
        placebo = self.placebo.totals().sum(axis=1)
        if pooled[0] > 0:
            self.gain = float(pooled[1] / pooled[0])
        if placebo[0] > 0:
            self.noise = float(placebo[1] / placebo[0])
        self.se_noise = math.sqrt(_variance_of_mean(placebo))
        self.se = math.sqrt(_variance_of_mean(pooled) + self.se_noise ** 2)

    def _new_plans(self, s):
        """``(rows, kind)``: the persons with a new plan made by an
        innovative strategy and a best to beat, and every person's kind
        (index into ``innov``; -1: none)."""
        index = {name: k for k, name in enumerate(self.names)}
        to_kind = {k: j for j, k in enumerate(self.innov)}
        code_kind = np.array([to_kind.get(index.get(name, -1), -1) for name in s.names] + [-1],
                             dtype=np.int16)
        kind = code_kind[np.where(s.choice >= 0, s.choice, len(s.names))]
        return np.flatnonzero(s.innovated & ~np.isnan(s.best_before) & (kind >= 0)), kind

    def age_rate(self) -> float:
        """How much a tracked plan's weight falls this iteration: the churn
        rate, or with ``memory="rerun"`` at most ``1 - churn``."""
        a = self.churn
        return min(a, 1.0 - a) if self.params.memory == "rerun" else a

    # ------------------------------------------------------------ deciding
    def margin(self) -> float:
        """What the gain has to beat: the noise, plus ``z`` standard errors
        of ``G - N`` with ``stop_test="z"``."""
        return self.noise + (self.params.z * self.se if self.params.stop_test == "z" else 0.0)

    def measured(self) -> bool:
        return self.gain is not None and self.noise is not None and self.gain > 0 and self.noise > 0

    def on_iteration_end(self, state: IterationState) -> None:
        p = self.params
        it, nxt = state.iteration, state.iteration + 1
        if self.phase == "innovate":
            tick = self.churn  # iteration 0: 0 (no replanning)
            self.clock += tick
            self.history.append((self.clock, self.noise))
            if self.measured():
                stable = self._noise_stable()
                done = self.gain <= self.margin() and stable
                self.waited = self.waited + tick if done else 0.0
                if stable or not p.hold_while_noise_falls:
                    self.update_share()
            cap = self.max_iterations
            if self.waited >= 1.0 or (cap is not None and nxt >= cap - self.select_reserve()):
                self.phase, self.select_start, self.share = "select", nxt, 0.0
                if self.kind_share is not None:
                    self.kind_share = np.zeros_like(self.kind_share)
                self.noise_floor = self.noise
        elif self.phase == "select":
            reason = self._select_end(state)
            if reason is not None:
                self.stop(state, it, reason)
        if self.stopped_at is None and self.max_iterations is not None and nxt >= self.max_iterations:
            self.stop(state, it, "cap")

    def select_reserve(self) -> int:
        """Iterations kept for select-only at the end of the cap."""
        return int(round(self.params.select_share * self.max_iterations))

    def _select_end(self, state: IterationState) -> Optional[str]:
        """Select-only: why the run ends after this iteration, or None."""
        p = self.params
        if p.select_end == "floor":
            return "floor" if self._settled() else None
        self.select_clock += self.churn
        if self.select_clock >= p.select_window - CLOCK_EPS:
            return "churn"
        metrics = getattr(state, "metrics", None) or {}
        score = metrics.get("score_executed")
        if score is None or self.noise is None:
            return None
        self.settling.append((self.select_clock, float(score), float(self.noise)))
        if self.select_clock < p.settle_window - CLOCK_EPS:  # the window starts at the innovation stop
            return None
        start = self.select_clock - p.settle_window - CLOCK_EPS
        window = np.array([row[1:] for row in self.settling if row[0] > start])
        if len(window) < 4:
            return None
        if _not_rising(window[:, 0]) and _not_rising(-window[:, 1]):
            return "settled"
        return None

    def _settled(self) -> bool:
        """Select-only: the noise is back to its value when innovation
        stopped (``stop_test="z"``: no longer significantly above it)."""
        if self.noise is None or self.noise_floor is None:
            return False
        z = self.params.z * self.se_noise if self.params.stop_test == "z" else 0.0
        return self.noise - z <= self.noise_floor

    def _noise_stable(self) -> bool:
        """The noise is no lower than one window (one plan change per
        person) ago."""
        clock, now = self.history[-1]
        for c, then in reversed(self.history[:-1]):
            if c <= clock - 1.0:
                return then is not None and now is not None and now >= then
        return False

    def update_share(self) -> None:
        """The share for the next iteration (gain and noise measured)."""
        p = self.params
        if p.share_rule == "fixed":
            return
        g_all, noise, m = self.gain, self.noise, self.margin()
        if self.kind_share is None:
            if p.share_rule == "ratio":
                share = g_all / (g_all + noise)
            else:
                share = max(p.share_min, (g_all - m) / g_all)
            self.share = min(share, p.share_max)
            return
        g = self.gain_shrunk()
        g = np.where(np.isnan(g), g_all, g)  # no gain of its own yet: the pooled
        wg = self.weights * g
        if p.share_rule == "ratio":
            ks = wg / (noise + wg.sum())
        else:
            ks = self.weights * np.maximum(g - m, 0.0) / max(wg.sum(), 1e-300)
            total = ks.sum()
            if total < p.share_min:
                ks = ks * (p.share_min / total) if total > 0 else p.share_min * self.weights
        if ks.sum() > p.share_max:
            ks = ks * (p.share_max / ks.sum())
        self.kind_share = ks
        self.share = float(ks.sum())

    def gain_shrunk(self) -> np.ndarray:
        """Per kind, its mean gain pulled towards the pooled mean (empirical
        Bayes, method of moments): kind ``j``'s weight on its own mean is
        ``tau2 / (tau2 + se_j^2)``, where ``se_j^2`` is the variance of its
        mean (its gains' variance over their weighted count) and ``tau2``
        how much the kinds' true means differ: the spread of their means
        less what their standard errors alone would give, at least 0. Kinds
        the data can't tell apart share the pooled mean; a kind not tried
        lately (its weight ageing) drifts back to it. NaN before any gain
        is resolved."""
        n, total, sq = self.kind_totals[:3]
        n_all = n.sum()
        if n_all <= 0:
            return np.full(len(self.innov), np.nan)
        pooled = total.sum() / n_all
        some = n >= 1
        nk = np.maximum(n, 1.0)
        mean = np.where(some, total / nk, pooled)
        var = np.maximum(sq / nk - mean ** 2, 0.0)
        se2 = np.where(some, var / nk, np.inf)
        k = int(some.sum())
        if k < 2:
            return np.full(len(self.innov), pooled)
        m = mean[some]
        tau2 = max(float(((m - m.mean()) ** 2).sum() / (k - 1) - se2[some].mean()), 0.0)
        own = np.where(some, tau2 / (tau2 + se2) if tau2 > 0 else 0.0, 0.0)
        return own * mean + (1 - own) * pooled

    def stop(self, state: IterationState, it: int, reason: str) -> None:
        self.stopped_at = it
        self.stop_reason = reason
        self.phase = "done"
        state.stop = True

    def describe(self) -> dict:
        d = {"policy": type(self).__name__, **asdict(self.params), "strategies": self.names,
             "share": self.share, "phase": self.phase, "gain": self.gain, "noise": self.noise,
             "se": self.se, "churn": self.churn, "select_start": self.select_start,
             "stopped_at": self.stopped_at, "stop_reason": self.stop_reason,
             "max_iterations_used": self.max_iterations, "select_clock": self.select_clock}
        if self.kind_share is not None:
            innov = [self.names[k] for k in self.innov]
            d["kind_share"] = dict(zip(innov, self.kind_share.tolist()))
            d["kind_gain"] = dict(zip(innov, self.kind_gain.tolist()))
        return d


def _not_rising(y: np.ndarray) -> bool:
    """Whether ``y``'s mean over its second half is no higher than over its
    first, give or take the standard error of their difference. The spread
    is from successive differences, so a steady trend doesn't count as
    noise."""
    h = len(y) // 2
    first, second = y[: len(y) - h], y[len(y) - h:]
    sd = float(np.std(np.diff(y), ddof=1)) / math.sqrt(2.0)
    se = sd * math.sqrt(1.0 / len(first) + 1.0 / len(second))
    return float(second.mean() - first.mean()) <= se


def _variance_of_mean(totals) -> float:
    """The sampling variance of a weighted mean from its ``(sum w, sum w g,
    sum w g^2, sum w^2)``: ``var(g) sum w^2 / (sum w)^2``."""
    w, s, q, w2 = totals
    if w <= 0:
        return 0.0
    mean = s / w
    return max(q / w - mean ** 2, 0.0) * w2 / w ** 2


class AgedPlans:
    """Tracked plans (see the module docs): per person, a slot per plan in
    memory, known by its stored score (``key``, set by :meth:`commit` once
    the controller has written it), with the score it had to beat, the
    count and sum of its later scores, its kind and age weight; and per
    kind the totals of plans no longer in memory (their last values)."""

    def __init__(self, kinds: int):
        self.kinds = kinds
        self._reset(0, 0)
        self.forgotten = np.zeros((4, kinds))  # weight, sum, sum of squares, sum of w^2
        self.pending = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    def _reset(self, n: int, k: int) -> None:
        self.used = np.zeros((n, k), dtype=bool)
        self.key, self.ref, self.cnt, self.sum, self.w = (np.zeros((n, k)) for _ in range(5))
        self.kind = np.zeros((n, k), dtype=np.int16)
        self.open = np.zeros((n, k), dtype=bool)  # beat the best, not run again yet

    def start(self, n: int, k_max: int, scores: np.ndarray, a: float) -> None:
        """A new iteration: room for ``k_max`` plans per person, every
        weight times ``1 - a``, plans no longer in ``scores`` forgotten (a
        resolved one's last value to the totals)."""
        if self.used.shape[0] != n:
            self._reset(n, 0)
        if self.used.shape[1] < k_max:
            pad = ((0, 0), (0, k_max - self.used.shape[1]))
            for name in ("used", "key", "ref", "cnt", "sum", "w", "kind", "open"):
                setattr(self, name, np.pad(getattr(self, name), pad))
        self.w *= 1 - a
        self.forgotten[:3] *= 1 - a
        self.forgotten[3] *= (1 - a) ** 2
        alive = np.zeros(self.used.shape, dtype=bool)
        for j in range(scores.shape[1]):
            alive |= self.key == scores[:, j:j + 1]
        alive &= self.used
        self.forgotten += self._totals(self.used & ~alive & ~self.open)
        self.used &= alive
        self.open &= alive
        self.pending = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    def holds(self, old: np.ndarray) -> np.ndarray:
        """Per person: is the plan they ran (stored score ``old``) tracked?"""
        return (self.used & (self.key == old[:, None])).any(axis=1)

    def run_again(self, old, rerun, raw) -> None:
        """Persons who re-ran a tracked plan (``old``: its stored score):
        one more later score (``raw``)."""
        hit = self.used & (self.key == old[:, None]) & rerun[:, None]
        rows = np.flatnonzero(hit.any(axis=1))
        ks = hit[rows].argmax(axis=1)
        self.cnt[rows, ks] += 1
        self.sum[rows, ks] += raw[rows]
        self.open[rows, ks] = False
        self._pend(rows, ks)

    def add(self, rows, first, ref, kind) -> None:
        """New tracked plans for ``rows``: their first score, the score to
        beat and kind; weight 1."""
        free = ~self.used[rows]
        ok = free.any(axis=1)  # always, with a slot more than plans in memory
        rows, first, ref, kind = rows[ok], first[ok], ref[ok], kind[ok]
        ks = free[ok].argmax(axis=1)
        self.used[rows, ks] = True
        self.key[rows, ks] = np.nan  # until commit
        self.ref[rows, ks] = ref
        self.cnt[rows, ks] = self.sum[rows, ks] = 0.0
        self.kind[rows, ks] = kind
        self.w[rows, ks] = 1.0
        self.open[rows, ks] = first > ref
        self._pend(rows, ks)

    def _pend(self, rows, ks) -> None:
        self.pending = (np.concatenate([self.pending[0], rows]), np.concatenate([self.pending[1], ks]))

    def commit(self, stored: np.ndarray) -> None:
        """The plans run this iteration are known by their new stored score."""
        rows, ks = self.pending
        if len(stored) == self.key.shape[0]:
            self.key[rows, ks] = stored[rows]
        self.pending = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    def values(self) -> np.ndarray:
        """Per tracked plan, its gain: the mean of its later scores less the
        score it had to beat, at least 0 (0 with none: it lost on its first)."""
        with np.errstate(all="ignore"):
            return np.where(self.cnt > 0, np.maximum(self.sum / self.cnt - self.ref, 0.0), 0.0)

    def _totals(self, mask) -> np.ndarray:
        g, w, kind = self.values()[mask], self.w[mask], self.kind[mask]
        return np.stack([np.bincount(kind, x, self.kinds) for x in (w, w * g, w * g ** 2, w ** 2)])

    def totals(self) -> np.ndarray:
        """``(4, kinds)``: per kind, the sum of weights, of weighted gains,
        of weighted squared gains and of squared weights, over every plan
        not awaiting its next run (and those forgotten)."""
        return self.forgotten + self._totals(self.used & ~self.open)


def _pick(indices, weights, v) -> np.ndarray:
    cum = np.cumsum(weights)
    k = np.searchsorted(cum, v * cum[-1], side="right")
    return np.asarray(indices, dtype=np.int64)[np.minimum(k, len(indices) - 1)]
