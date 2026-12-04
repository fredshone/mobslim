"""Adaptive innovation: replanning that sets its own innovation share and
decides when the run is finished.

Two policies, both a :class:`~mobslim.listeners.ControllerListener` (they
learn from each iteration's raw scores) and a strategy chooser for
:class:`~mobslim.replanning.VectorRunner` (``choose_many``: each person's
strategy for the next replanning). Pass one as the controller's
``strategies`` *and* as a listener.

:class:`AdaptiveShare`
    The share of persons who innovate is set each iteration by comparing
    the **gain** of this iteration's innovations (how much new plans beat
    their owners' best plans) with the **drift** of re-run plans (how much
    unchanged plans' scores moved: the noise innovation has to beat)::

        ratio_t = EMA(mean gain) / EMA(mean |drift|)
        share_{t+1} = clip(share_t * exp(eta * (log ratio_t - log target)),
                           share_min, share_max)

    Innovators pick an innovative strategy by the base manager's relative
    weights; everyone else selects (ChangeExpBeta). Once EMA(gain) has been
    below ``epsilon`` for ``patience`` iterations (or, with
    ``cool_when_pinned``, the share has been at ``share_min`` that long), the
    share ramps linearly
    to 0 over ``ramp`` iterations, then the run continues select-only until
    the scores and mode shares are stable (see :class:`StabilityRule`), for
    at least ``min_select_fraction`` of the iterations so far and
    ``min_select_iterations``, and stops.

:class:`AgentBandit`
    The same budget (share x persons), spent per person: each person keeps a
    discounted scorecard of the gains each innovative strategy brought them,
    shrunk towards the population's average while they have little data
    (``k`` pseudo-observations). Each iteration every person draws a
    plausible gain per strategy (Thompson sampling), divides it by the
    strategy's disruption weight, and bids their best draw; the top bidders
    innovate with their best strategy, ``explore`` of the budget goes to
    random persons with random strategies.

See ``experiments/adaptive_innovation/PLAN.md`` for the design and
:mod:`mobslim.replanning.innovation` for how gain and drift are measured.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

from mobslim.listeners import ControllerListener, IterationState
from mobslim.replanning.innovation import measure, mode_shares


@dataclass(frozen=True)
class StabilityRule:
    """Over the last ``window`` iterations the mean executed score varies
    (max - min) by less than ``score_tol`` of its mean, and every mode share
    by less than ``share_tol``."""

    window: int = 20
    score_tol: float = 0.001
    share_tol: float = 0.005

    def holds(self, scores: Sequence[float], shares: Sequence[dict]) -> bool:
        if len(scores) < self.window:
            return False
        s = np.asarray(scores[-self.window:], dtype=float)
        if not np.isfinite(s).all():
            return False
        if s.max() - s.min() >= self.score_tol * max(abs(s.mean()), 1e-9):
            return False
        recent = shares[-self.window:]
        for mode in recent[-1]:
            v = np.array([r.get(mode, np.nan) for r in recent], dtype=float)
            if np.isnan(v).any() or v.max() - v.min() >= self.share_tol:
                return False
        return True


@dataclass(frozen=True)
class AdaptiveShareParams:
    start: float = 0.3
    share_max: float = 0.4
    share_min: float = 0.02
    eta: float = 0.2
    ema: float = 0.2  # weight of the newest value
    target: float = 1.0  # gain / drift ratio at which the share holds
    epsilon: float = 0.0  # gain (utils) below which innovation is done
    patience: int = 20  # iterations below epsilon before cooling
    cool_when_pinned: bool = False  # also cool after patience iterations at share_min
    ramp: int = 20  # iterations from the share to 0
    min_select_fraction: float = 0.05  # select-only iterations, of all so far
    min_select_iterations: int = 0  # and at least this many
    max_iterations: int = 1000  # hard cap (cooling is forced in time to finish)
    drift_floor: float = 1e-6  # a deterministic simulation has no drift
    stability: StabilityRule = field(default_factory=StabilityRule)
    modes: tuple = ("car", "pt", "walk")


class AdaptiveShare(ControllerListener):
    """See the module docs. ``base``: a ``StrategyManager`` whose selection
    strategies and innovative strategies (with their relative weights) are
    used; its own weights between the two groups and its
    ``disable_innovation_at`` are ignored."""

    def __init__(self, base, params: AdaptiveShareParams = AdaptiveShareParams()):
        self.base = base
        self.params = params
        self.max_plans = base.max_plans
        self.removal_selector = base.removal_selector
        self.disable_innovation_at = None
        strategies = list(base.strategies)
        self.innov = [k for k, (_, s) in enumerate(strategies) if s.is_innovative]
        self.select = [k for k, (_, s) in enumerate(strategies) if not s.is_innovative]
        if not self.innov or not self.select:
            raise ValueError("AdaptiveShare needs innovative and selection strategies.")
        self.innov_weights = np.array([strategies[k][0] for k in self.innov], dtype=float)
        self.select_weights = np.array([strategies[k][0] for k in self.select], dtype=float)
        self.names = [s.name for _, s in strategies]
        self.share = params.start
        self.phase = "innovate"
        self.ema_gain: Optional[float] = None
        self.ema_drift: Optional[float] = None
        self.ratio: Optional[float] = None
        self.below = 0
        self.pinned = 0
        self.cool_start: Optional[int] = None
        self.cool_from = 0.0
        self.select_start: Optional[int] = None
        self.stopped_at: Optional[int] = None
        self.scores: list[float] = []
        self.shares: list[dict] = []
        self.controller = None
        self.sample = None

    # ------------------------------------------------------------ choosing
    def choose_many(self, iteration: int, rng, n: int, population=None) -> np.ndarray:
        """Each person's strategy (index into ``base.strategies``)."""
        u = rng.random(n)
        v = rng.random(n)
        innovate = self.innovators(iteration, rng, n, u, population)
        codes = np.empty(n, dtype=np.int64)
        sel = ~innovate
        codes[sel] = _pick(self.select, self.select_weights, v[sel])
        rows = np.flatnonzero(innovate)
        codes[rows] = self.innovation_strategies(rows, v[rows], rng)
        return codes

    def innovators(self, iteration, rng, n, u, population) -> np.ndarray:
        return u < self.share

    def innovation_strategies(self, rows, v, rng) -> np.ndarray:
        return _pick(self.innov, self.innov_weights, v)

    # ------------------------------------------------------------ learning
    def on_startup(self, controller) -> None:
        self.controller = controller

    def on_scored(self, state: IterationState, scores) -> None:
        if state.iteration == 0 or self.controller is None:
            self.sample = None
            return
        s = self.sample = measure(state.scenario.population, scores, self.controller.runner)
        a = self.params.ema
        gain = s.gain
        g = gain[~np.isnan(gain)]
        if len(g):
            # the plain mean: the median is 0 once most innovations fail
            # (and so is a mean clipped at a high quantile); single lucky
            # scores move a mean over thousands of innovators very little
            gm = float(g.mean())
            self.ema_gain = gm if self.ema_gain is None else (1 - a) * self.ema_gain + a * gm
        d = s.drift[s.rerun]
        if len(d):
            dm = float(np.abs(d).mean())
            self.ema_drift = dm if self.ema_drift is None else (1 - a) * self.ema_drift + a * dm
        self.learn(s)

    def learn(self, sample) -> None:
        """Per-person learning (none here)."""

    def on_iteration_end(self, state: IterationState) -> None:
        p = self.params
        it = state.iteration
        self.scores.append(state.metrics.get("score_executed", np.nan))
        self.shares.append(mode_shares(state.metrics, p.modes))
        nxt = it + 1
        reserve = p.ramp + max(p.stability.window, p.min_select_iterations,
                               math.ceil(p.min_select_fraction * p.max_iterations))
        if self.phase == "innovate":
            if self.ema_gain is not None and self.ema_drift is not None:
                self.ratio = self.ema_gain / max(self.ema_drift, p.drift_floor)
                step = p.eta * (math.log(max(self.ratio, 1e-9)) - math.log(p.target))
                self.share = float(np.clip(self.share * math.exp(step), p.share_min, p.share_max))
                self.below = self.below + 1 if self.ema_gain < p.epsilon else 0
                self.pinned = self.pinned + 1 if self.share <= p.share_min + 1e-12 else 0
            pinned = p.cool_when_pinned and self.pinned >= p.patience
            if self.below >= p.patience or pinned or nxt >= p.max_iterations - reserve:
                self.phase, self.cool_start, self.cool_from = "cool", nxt, self.share
        if self.phase == "cool":
            k = nxt - self.cool_start + 1
            self.share = max(0.0, self.cool_from * (1 - k / p.ramp))
            if self.share <= 0:
                self.phase, self.select_start, self.share = "select", nxt, 0.0
        elif self.phase == "select":
            n_select = it - self.select_start + 1
            need = max(p.stability.window, p.min_select_iterations,
                       math.ceil(p.min_select_fraction * (it + 1)))
            if n_select >= need and p.stability.holds(self.scores, self.shares):
                self.stop(state, it)
        if self.stopped_at is None and nxt >= p.max_iterations:
            self.stop(state, it)

    def stop(self, state: IterationState, it: int) -> None:
        self.stopped_at = it
        self.phase = "done"
        state.stop = True

    def describe(self) -> dict:
        d = {"policy": type(self).__name__, **_plain(asdict(self.params)),
             "strategies": self.names, "share": self.share, "phase": self.phase,
             "ema_gain": self.ema_gain, "ema_drift": self.ema_drift,
             "cool_start": self.cool_start, "select_start": self.select_start,
             "stopped_at": self.stopped_at}
        return d


@dataclass(frozen=True)
class AgentBanditParams:
    discount: float = 0.95
    k: float = 3.0  # pseudo-observations of the population average
    explore: float = 0.1  # share of the budget spent at random
    disruption: Optional[dict] = None  # strategy name -> weight (default: mode change 3)


class AgentBandit(AdaptiveShare):
    """See the module docs. ``can_change_mode``: bool per person, whether
    mode change can do anything for them (default: everyone)."""

    def __init__(self, base, params: AdaptiveShareParams = AdaptiveShareParams(),
                 bandit: AgentBanditParams = AgentBanditParams(), can_change_mode=None):
        super().__init__(base, params)
        self.bandit = bandit
        names = [self.names[k] for k in self.innov]
        weights = bandit.disruption or {}
        self.disruption = np.array([weights.get(n, 3.0 if _is_mode(n) else 1.0) for n in names])
        self.mode_strategy = [j for j, n in enumerate(names) if _is_mode(n)]
        self.can_change_mode = None if can_change_mode is None else np.asarray(can_change_mode, bool)
        self.count: Optional[np.ndarray] = None  # (n, S) discounted counts
        self.total: Optional[np.ndarray] = None  # (n, S) discounted sums of gains
        self.pop_count = np.zeros(len(self.innov))
        self.pop_sum = np.zeros(len(self.innov))
        self.pop_sq = np.zeros(len(self.innov))
        self.last_bid_strategy: Optional[np.ndarray] = None

    def on_startup(self, controller) -> None:
        super().on_startup(controller)
        if self.can_change_mode is None and self.mode_strategy:
            strategy = self.base.strategies[self.innov[self.mode_strategy[0]]][1]
            module = next((m for m in getattr(strategy, "modules", ()) if hasattr(m, "modes")), None)
            if module is not None:
                self.can_change_mode = can_change_mode(
                    controller.scenario.population, module.modes,
                    getattr(module, "chain_based_modes", ("car",)))

    def _ensure(self, n: int) -> None:
        if self.count is None or len(self.count) != n:
            self.count = np.zeros((n, len(self.innov)))
            self.total = np.zeros((n, len(self.innov)))
            if self.can_change_mode is None or len(self.can_change_mode) != n:
                self.can_change_mode = np.ones(n, dtype=bool)

    def expected_gain(self) -> np.ndarray:
        """``(n, S)``: own record shrunk towards the population mean."""
        k = self.bandit.k
        pop_mean = self.pop_sum / np.maximum(self.pop_count, 1e-12)
        n = self.count + k
        own = (self.total + k * pop_mean[None, :]) / np.maximum(n, 1e-12)
        # no data of their own and no pooling (k = 0): the population mean
        return np.where(n > 1e-9, own, pop_mean[None, :])

    def _allowed(self) -> np.ndarray:
        allowed = np.ones(self.count.shape, dtype=bool)
        for j in self.mode_strategy:
            allowed[:, j] = self.can_change_mode
        return allowed

    def innovators(self, iteration, rng, n, u, population) -> np.ndarray:
        self._ensure(n)
        budget = int(round(self.share * n))
        out = np.zeros(n, dtype=bool)
        self.last_bid_strategy = np.full(n, -1, dtype=np.int64)
        if budget <= 0:
            return out
        k = self.bandit.k
        mean = self.expected_gain()
        pop_mean = self.pop_sum / np.maximum(self.pop_count, 1e-12)
        pop_var = np.maximum(self.pop_sq / np.maximum(self.pop_count, 1e-12) - pop_mean ** 2, 0.0)
        sd = np.sqrt(pop_var)[None, :] / np.sqrt(np.maximum(self.count + k, 1.0))
        draw = mean + sd * rng.standard_normal(mean.shape)
        bids = draw / self.disruption[None, :]
        allowed = self._allowed()
        bids = np.where(allowed, bids, -np.inf)
        best = np.argmax(bids, axis=1)
        bid = bids[np.arange(n), best]
        n_random = int(round(self.bandit.explore * budget))
        # exploration floor: random persons, random allowed strategies
        random_rows = rng.choice(n, size=min(n_random, n), replace=False) if n_random else np.zeros(0, int)
        if len(random_rows):
            w = np.where(allowed[random_rows], self.innov_weights[None, :], 0.0)
            c = np.cumsum(w, axis=1)
            x = rng.random(len(random_rows)) * c[:, -1]
            self.last_bid_strategy[random_rows] = np.minimum((c <= x[:, None]).sum(axis=1),
                                                             len(self.innov) - 1)
            out[random_rows] = True
        rest = budget - len(random_rows)
        if rest > 0:
            candidates = np.flatnonzero(~out & np.isfinite(bid))
            if len(candidates) > rest:
                top = candidates[np.argpartition(-bid[candidates], rest - 1)[:rest]]
            else:
                top = candidates
            out[top] = True
            self.last_bid_strategy[top] = best[top]
        return out

    def innovation_strategies(self, rows, v, rng) -> np.ndarray:
        return np.array(self.innov, dtype=np.int64)[self.last_bid_strategy[rows]]

    def learn(self, sample) -> None:
        n = len(sample.choice)
        self._ensure(n)
        d = self.bandit.discount
        self.count *= d
        self.total *= d
        self.pop_count *= d
        self.pop_sum *= d
        self.pop_sq *= d
        gain = sample.gain
        name_to_j = {self.names[k]: j for j, k in enumerate(self.innov)}
        for code, name in enumerate(sample.names):
            j = name_to_j.get(name)
            if j is None:
                continue
            rows = np.flatnonzero((sample.choice == code) & ~np.isnan(gain))
            g = gain[rows]
            self.count[rows, j] += 1
            self.total[rows, j] += g
            self.pop_count[j] += len(rows)
            self.pop_sum[j] += g.sum()
            self.pop_sq[j] += (g ** 2).sum()

    def strategy_shares(self) -> dict:
        """Share of the last iteration's bids per innovative strategy."""
        b = self.last_bid_strategy
        if b is None or not (b >= 0).any():
            return {}
        chosen = b[b >= 0]
        return {self.names[k]: float((chosen == j).mean()) for j, k in enumerate(self.innov)}

    def describe(self) -> dict:
        d = super().describe()
        d.update(_plain(asdict(self.bandit)))
        d["pop_mean_gain"] = dict(zip([self.names[k] for k in self.innov],
                                      (self.pop_sum / np.maximum(self.pop_count, 1e-12)).tolist()))
        return d


def can_change_mode(population, modes: Sequence[str], chain_based: Sequence[str] = ("car",)) -> np.ndarray:
    """Per person: does their selected plan have a closed subtour whose trips
    all use one of ``modes`` (so subtour mode choice can change something)?
    Activity locations don't change between plans, so this holds for all."""
    from mobslim.replanning.modules import _location, subtours

    known = set(modes)
    out = np.zeros(len(population), dtype=bool)
    for i, plan in enumerate(population.selected_plans()):
        acts, legs = plan.activities, plan.legs
        if not legs:
            continue
        locs = [_location(a.x, a.y, a.link, a.node) for a in acts]
        trip_modes = [leg.mode for leg in legs]
        out[i] = any(all(trip_modes[t] in known for t in range(f, e)) for f, e in subtours(locs))
    return out


def _pick(indices, weights, v) -> np.ndarray:
    cum = np.cumsum(weights)
    k = np.searchsorted(cum, v * cum[-1], side="right")
    return np.asarray(indices, dtype=np.int64)[np.minimum(k, len(indices) - 1)]


def _is_mode(name: str) -> bool:
    n = name.lower()
    return "subtourmodechoice" in n or "changetripmode" in n


def _plain(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        out[k] = _plain(v) if isinstance(v, dict) else (list(v) if isinstance(v, tuple) else v)
    return out
