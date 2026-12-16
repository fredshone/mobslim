"""Measuring innovation: how much new plans gain, how much old plans drift.

After the mobsim has scored this iteration's executed plans, and before the
scores are written into plan memory, each person is one of:

* an **innovator**: they executed a new plan (unscored until now). Its
  **gain** is ``max(0, new - best_before)``, how much it beat the best plan
  they had (``NaN`` if they had no scored plan);
* a **re-runner**: they executed a plan they had already scored. Its
  **drift** is ``new - old``, how much that plan's score moved since it
  was last scored (other agents' changes, and simulation noise).

:func:`measure` computes both from the population (before the new scores),
the raw scores and what the :class:`~mobslim.replanning.VectorRunner` chose.
:class:`InnovationStatsListener` records them per iteration (with timings,
scores, mode shares and link volumes) and writes the files described in
``experiments/adaptive_innovation/PLAN.md`` (section 7).
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from mobslim.listeners import ControllerListener, IterationState


@dataclass
class InnovationSample:
    """One iteration's innovation and drift, per person."""

    choice: np.ndarray  # int16: strategy code (into names), -1: no replanning
    names: tuple  # strategy names
    innovative: tuple  # per strategy: does it create plans?
    innovated: np.ndarray  # bool: executed a new plan
    best_before: np.ndarray  # float: best score among their other plans (NaN: none)
    source_score: np.ndarray  # float: score of the plan the new one was copied from
    new_score: np.ndarray  # float: this iteration's raw score
    rerun: np.ndarray  # bool: executed an already-scored plan
    drift: np.ndarray  # float: new - old for re-runners (NaN otherwise)
    gain_override: Optional[np.ndarray] = None  # another measure of gain (see ``gain``)

    @property
    def gain(self) -> np.ndarray:
        """``max(0, new - best_before)`` for innovators with a scored plan, else
        NaN (or ``gain_override``, if set)."""
        if self.gain_override is not None:
            return self.gain_override
        g = np.maximum(0.0, self.new_score - self.best_before)
        return np.where(self.innovated & ~np.isnan(self.best_before), g, np.nan)

    def strategy_rows(self, k: int) -> np.ndarray:
        """Innovators of strategy ``k`` with a scored plan to compare with."""
        return np.flatnonzero((self.choice == k) & self.innovated & ~np.isnan(self.best_before))


_LAST: list = []  # (population, raw scores, runner choice, sample) of the last call


def measure(population, raw_scores, runner=None) -> InnovationSample:
    """Gain and drift (see the module docs). ``population``: after
    replanning, before this iteration's scores; ``runner``: the
    :class:`~mobslim.replanning.VectorRunner` that replanned (``None``, or
    one that didn't record its choices: everyone counts as not replanned).
    Called again with the same objects (a policy and a stats listener in
    one iteration), it returns the same sample."""
    choice = getattr(runner, "last_choice", None)
    if _LAST and _LAST[0][0] is population and _LAST[0][1] is raw_scores and _LAST[0][2] is choice:
        return _LAST[0][3]
    sample = _measure(population, raw_scores, runner)
    _LAST[:] = [(population, raw_scores, choice, sample)]
    return sample


def _measure(population, raw_scores, runner) -> InnovationSample:
    n = len(population)
    raw = np.asarray(raw_scores, dtype=float)
    scores = population.scores
    rows = np.arange(n)
    sel = population.selected.astype(np.int64)
    old = scores[rows, sel] if n else np.zeros(0)
    others = scores.copy()
    if n:
        others[rows, sel] = np.nan
    with np.errstate(all="ignore"):
        has_other = ~np.isnan(others).all(axis=1) if others.shape[1] else np.zeros(n, bool)
        best_before = np.full(n, np.nan)
        if has_other.any():
            best_before[has_other] = np.nanmax(others[has_other], axis=1)
    choice = getattr(runner, "last_choice", None)
    if choice is None or len(choice) != n:
        choice = np.full(n, -1, dtype=np.int16)
        names, innovative = (), ()
        source = np.full(n, np.nan)
    else:
        names, innovative = runner.last_strategy_names, runner.last_innovative
        source = runner.last_source_score
    innov_code = np.array([bool(x) for x in innovative] + [False], dtype=bool)
    innovated = np.isnan(old) & innov_code[np.where(choice >= 0, choice, len(innovative))]
    rerun = ~np.isnan(old)
    drift = np.where(rerun, raw - old, np.nan)
    return InnovationSample(choice, tuple(names), tuple(innovative), innovated, best_before,
                            source, raw, rerun, drift)


def innovator_weights(scenario) -> Optional[np.ndarray]:
    """Per-person mobsim weights that keep innovators' plans off the load
    (for :class:`~mobslim.mobsim.hermes.HermesSim`'s ``weights``).

    Innovators (their selected plan is unscored, and they have a scored one)
    weigh 0: they travel as probes. The others weigh ``n / (n - innovators)``,
    so the load is the re-run plans scaled up to the population: if
    innovators are drawn at random, an unbiased sample of the plans people
    keep, on every link and in every vehicle at every time. ``None`` when
    nobody innovates (or nobody has a scored plan yet: the first iteration)."""
    population = scenario.population
    n = len(population)
    scores = population.scores
    if not n or not scores.shape[1]:
        return None
    selected = scores[np.arange(n), population.selected.astype(np.int64)]
    innovated = np.isnan(selected) & ~np.isnan(scores).all(axis=1)
    k = int(innovated.sum())
    if k == 0 or k == n:
        return None
    return np.where(innovated, 0.0, n / (n - k))


class PlanTotals:
    """Per-plan totals of a plan store, for :func:`best_plan_weights`: per
    mode group (network modes, ``road``; transit modes, ``pt``) whether the
    plan uses it, its km on it and its routed travel time on it (s, the
    router's expected time when the leg was routed). Plans never change once
    in the store (rows are append-only within a lineage, see
    :mod:`mobslim.planstore`), so the totals are kept and only new rows are
    added each iteration; a store of another lineage (compacted, or another
    scenario), network or set of modes starts over."""

    FIELDS = ("road_unit", "road_km", "road_time", "pt_unit", "pt_km", "pt_time")

    def __init__(self):
        self.key = None
        for f in self.FIELDS:
            setattr(self, f, np.zeros(0))

    @property
    def has_road(self) -> np.ndarray:
        return self.road_unit > 0

    def quantity(self, group: str, rule: str) -> np.ndarray:
        """Per plan: ``rule`` ("unit", "distance" or "duration") on ``group``."""
        return getattr(self, f"{group}_{_RULE_FIELD[rule]}")

    def update(self, scenario) -> "PlanTotals":
        store = scenario.population.plans
        modes = scenario.modes
        road, pt = frozenset(modes.network_modes), frozenset(modes.transit_modes)
        key = (store.token, id(scenario.network), road, pt)
        if key != self.key:
            self.key = key
            for f in self.FIELDS:
                setattr(self, f, np.zeros(0))
        a, b = len(self.road_km), store.n_plans
        if b > a:
            new = _plan_totals(store, scenario.network, road, pt, a, b)
            for f in self.FIELDS:
                setattr(self, f, np.concatenate([getattr(self, f), new[f]]))
        return self


_RULE_FIELD = {"unit": "unit", "distance": "km", "duration": "time"}


def _plan_totals(store, network, road, pt, a: int, b: int) -> dict:
    """Rows ``a:b`` of ``store``: :attr:`PlanTotals.FIELDS`."""
    leg_off = store.leg_offsets[a:b + 1]
    l0, l1 = int(leg_off[0]), int(leg_off[-1])
    codes = np.asarray(store.leg_mode[l0:l1])
    is_road = np.isin(codes, [i for i, m in enumerate(store.modes) if m in road])
    is_pt = np.isin(codes, [i for i, m in enumerate(store.modes) if m in pt])
    ro = np.asarray(store.route_offsets[l0:l1 + 1], dtype=np.int64)
    links = np.asarray(store.route_links[ro[0]:ro[-1]], dtype=np.int64)
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(network.length, dtype=float)[links])])
    road_km = np.where(is_road, cum[ro[1:] - ro[0]] - cum[ro[:-1] - ro[0]], 0.0)
    time = np.nan_to_num(np.asarray(store.leg_route_time[l0:l1], dtype=float))
    dist = np.nan_to_num(np.asarray(store.leg_route_distance[l0:l1], dtype=float))
    plan_of_leg = np.repeat(np.arange(b - a), np.diff(leg_off))
    n = b - a

    def per_plan(values):
        return np.bincount(plan_of_leg, weights=values, minlength=n)

    return {"road_unit": (per_plan(is_road.astype(float)) > 0).astype(float),
            "road_km": per_plan(road_km),
            "road_time": per_plan(np.where(is_road, time, 0.0)),
            "pt_unit": (per_plan(is_pt.astype(float)) > 0).astype(float),
            "pt_km": per_plan(np.where(is_pt, dist, 0.0)),
            "pt_time": per_plan(np.where(is_pt, time, 0.0))}


_TOTALS = PlanTotals()  # the last store seen (one run at a time is the usual case)
LOAD_RULES = tuple(_RULE_FIELD)


def best_plan_weights(scenario, totals: Optional[PlanTotals] = None,
                      rule: str = "unit") -> Optional[np.ndarray]:
    """Per-person mobsim weights that load the network as if everyone ran
    their best-scoring plan (a mobsim's ``weights``; see
    :mod:`mobslim.mobsim.base`).

    One rule for every mode group (network modes, transit modes): the
    group's factor is the total of ``rule`` over everyone's best plans over
    its total over the plans to simulate, where ``rule`` is "unit" (1 per
    plan using the group: its users), "distance" (km on it) or "duration"
    (routed travel time on it). Persons whose plan to simulate uses a
    network mode weigh the network factor; those who use transit (and no
    network mode) the transit factor; the others 1. So roads and vehicles
    carry the volume the best plans would, spread as the simulated plans
    spread it: the same as scaling road and transit vehicle capacities down
    by those factors. ``None`` before anyone has a scored plan. For another
    rule, pass ``functools.partial(best_plan_weights, rule=...)``. "unit" is
    the default: on Sioux Falls (10% innovation, 1,000 iterations) it ends
    closest to a 3,000-iteration run, "duration" next, "distance" last.

    Each plan's totals are computed once (``totals``, default a module-level
    :class:`PlanTotals`), so an iteration costs a gather over the persons."""
    if rule not in _RULE_FIELD:
        raise ValueError(f"unknown rule {rule!r}; one of {LOAD_RULES}")
    population = scenario.population
    n = len(population)
    scores = population.scores
    if not n or not scores.shape[1] or np.isnan(scores).all():
        return None
    t = (totals or _TOTALS).update(scenario)
    rows = np.arange(n)
    best = np.where(np.isnan(scores), -np.inf, scores).argmax(axis=1)
    has_best = ~np.isnan(scores).all(axis=1)
    executed = population.selected_plan_ids()
    best_ids = np.where(has_best, population.plan_ids[rows, best], executed)

    def factor(group):
        q = t.quantity(group, rule)
        ex = q[executed].sum()
        return q[best_ids].sum() / ex if ex else 1.0

    drives = t.road_unit[executed] > 0
    rides = (t.pt_unit[executed] > 0) & ~drives
    return np.where(drives, factor("road"), np.where(rides, factor("pt"), 1.0))


def winsorized_mean(values, upper: float = 0.95) -> float:
    """Mean with values above the ``upper`` quantile clipped to it (robust to
    a few lucky scores; unlike the median, not 0 when most gains are 0)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return float("nan")
    return float(np.minimum(v, np.quantile(v, upper)).mean())


def link_volumes(trajectories, n_links: int, modes=("car",)) -> np.ndarray:
    """Vehicles entering each link in the day, from the legs of ``modes``
    (the links each leg got through; a whole route for legs that arrived if
    the mobsim didn't say)."""
    b = trajectories.plans
    lens = np.diff(b.route_offsets)
    if trajectories.leg_entered is not None:
        entered = np.asarray(trajectories.leg_entered, dtype=np.int64)
    else:
        entered = np.where(~np.isnan(trajectories.leg_arrival), lens, 0)
    take = np.where(b.mode_legs(set(modes)), np.minimum(entered, lens), 0).astype(np.int64)
    total = int(take.sum())
    if not total:
        return np.zeros(n_links)
    leg = np.repeat(np.arange(b.n_legs), take)
    pos = np.arange(total) - np.repeat(np.cumsum(take) - take, take)
    links = b.route_links[b.route_offsets[:-1][leg] + pos]
    return np.bincount(links, minlength=n_links).astype(float)


def mode_shares(metrics: dict, modes: Sequence[str]) -> dict:
    """Share of legs (= trips) by mode, from an iteration's metrics row."""
    counts = {m: metrics.get(f"{m}_legs", 0) for m in modes}
    total = sum(counts.values())
    return {m: (c / total if total else float("nan")) for m, c in counts.items()}


def trip_stats(metrics: dict, modes: Sequence[str]) -> dict:
    """Mean trip (= leg) duration (s) and distance (m), per mode and over
    all ``modes`` (weighted by trips), from an iteration's metrics row."""
    out, n_all, t_all, d_all = {}, 0, 0.0, 0.0
    for mode in modes:
        n = metrics.get(f"{mode}_legs", 0)
        t, d = metrics.get(f"{mode}_travel_time", np.nan), metrics.get(f"{mode}_distance", np.nan)
        out[f"trip_time_{mode}"], out[f"trip_dist_{mode}"] = t, d
        if n and np.isfinite(t) and np.isfinite(d):
            n_all, t_all, d_all = n_all + n, t_all + n * t, d_all + n * d
    out["trip_time_mean"] = t_all / n_all if n_all else np.nan
    out["trip_dist_mean"] = d_all / n_all if n_all else np.nan
    return out


# A policy's stop, copied into ``final_summary.json`` (whichever it has).
STOP_FIELDS = ("phase", "select_start", "stopped_at", "stop_reason")


class InnovationStatsListener(ControllerListener):
    """Records gain, drift, scores, mode shares and timings every iteration.

    Writes into ``output_dir``:

    * ``metrics.parquet``: one row per iteration (rewritten every
      ``flush_every`` iterations, and at the end);
    * ``innovations.parquet``: one row per innovation (``iteration, person,
      strategy, best_before, source_score, new_score, improved,
      became_best``), for every iteration below ``log_all_until`` and every
      ``log_every``-th after it (disk space);
    * ``final_state.parquet``: per link, the car volume of the last iteration
      and its mean over the last ``final_window`` iterations;
    * ``final_summary.json``: the last iteration's and the last
      ``final_window`` iterations' mean executed score and mode shares (and
      the window's mean trip duration and distance), and under ``stop`` the
      policy's :data:`STOP_FIELDS`, e.g. which test ended the run.

    Each metrics row also has the mean trip duration and distance, per mode
    and over all modes (:func:`trip_stats`).

    ``share`` and ``phase`` columns come from ``policy`` (anything with
    ``share`` and ``phase`` attributes, e.g. an adaptive learner), else
    from the strategy weights.
    """

    def __init__(self, output_dir, modes: Sequence[str] = ("car", "pt", "walk"),
                 policy=None, log_all_until: int = 50, log_every: int = 25,
                 final_window: int = 10, flush_every: int = 50):
        self.output_dir = Path(output_dir)
        self.modes = tuple(modes)
        self.policy = policy
        self.log_all_until = log_all_until
        self.log_every = log_every
        self.final_window = final_window
        self.flush_every = flush_every
        self.rows: list[dict] = []
        self.sample: Optional[InnovationSample] = None
        self._writer = None
        self._volumes: deque = deque(maxlen=final_window)
        self._shares: deque = deque(maxlen=final_window)
        self._scores: deque = deque(maxlen=final_window)
        self._trips: deque = deque(maxlen=final_window)
        self._prev_tt = None
        self._t: dict = {}
        self.controller = None
        self.started = time.perf_counter()

    # -- timing ------------------------------------------------------------
    def on_startup(self, controller) -> None:
        self.controller = controller
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()

    def on_iteration_start(self, state: IterationState) -> None:
        self._t = {"start": time.perf_counter()}
        self.sample = None

    def on_after_replanning(self, state: IterationState) -> None:
        self._t["replanned"] = time.perf_counter()

    def on_before_mobsim(self, state: IterationState) -> None:
        self._t["sim_start"] = time.perf_counter()

    def on_after_mobsim(self, state: IterationState) -> None:
        self._t["sim_end"] = time.perf_counter()

    # -- measuring -----------------------------------------------------------
    def on_scored(self, state: IterationState, scores) -> None:
        runner = self.controller.runner if (self.controller is not None and state.iteration > 0) else None
        self.sample = measure(state.scenario.population, scores, runner)

    def on_iteration_end(self, state: IterationState) -> None:
        t = self._t
        m = state.metrics
        s = self.sample
        row = {"iteration": state.iteration}
        share, phase = self._share_phase(state, s)
        row["share"], row["phase"] = share, phase
        # an adaptive policy's gain, noise (the placebos' gain), the standard
        # error of their difference and the churn rate
        for key, attr in (("policy_gain", "gain"), ("policy_null", "noise"), ("policy_se", "se"),
                          ("policy_churn", "churn")):
            v = getattr(self.policy, attr, None)
            row[key] = float(v) if v is not None else np.nan
        # per kind (a policy with a share per kind): its gain, the gain its
        # share is set from (shrunk towards the pooled gain), and its share
        kind_share = getattr(self.policy, "kind_share", None)
        if kind_share is not None and getattr(getattr(self.policy, "params", None), "per_kind", False):
            shrunk = self.policy.gain_shrunk()
            for j, k in enumerate(self.policy.innov):
                key = _short(self.policy.names[k])
                row[f"policy_gain_{key}"] = float(self.policy.kind_gain[j])
                row[f"policy_share_{key}"] = float(kind_share[j])
                row[f"policy_shrunk_{key}"] = float(shrunk[j])
        if s is not None:
            gain = s.gain
            for k, name in enumerate(s.names):
                if not s.innovative[k]:
                    continue
                key = _short(name)
                rows = s.strategy_rows(k)
                g = gain[rows]
                row[f"{key}_n"] = int(((s.choice == k) & s.innovated).sum())
                imp = s.new_score[rows] > s.source_score[rows]
                row[f"{key}_improved_share"] = float(imp.mean()) if len(rows) else np.nan
                row[f"{key}_best_share"] = float((g > 0).mean()) if len(rows) else np.nan
                row[f"{key}_gain_median"] = float(np.median(g)) if len(rows) else np.nan
                row[f"{key}_gain_mean"] = float(g.mean()) if len(rows) else np.nan
            all_g = gain[~np.isnan(gain)]
            row["innovators"] = int(s.innovated.sum())
            row["gain_median"] = float(np.median(all_g)) if len(all_g) else np.nan
            row["gain_mean"] = float(all_g.mean()) if len(all_g) else np.nan
            row["gain_wmean"] = winsorized_mean(all_g)
            d = s.drift[s.rerun]
            row["reruns"] = int(len(d))
            row["drift_abs_mean"] = float(np.abs(d).mean()) if len(d) else np.nan
            row["drift_mean"] = float(d.mean()) if len(d) else np.nan
            row["drift_sd"] = float(d.std()) if len(d) > 1 else np.nan
            self._log_innovations(state.iteration, s)
        tt = state.travel_time.times if state.travel_time is not None else None
        if tt is not None and self._prev_tt is not None and self._prev_tt.shape == tt.shape:
            prev = self._prev_tt
            ok = np.isfinite(tt) & np.isfinite(prev)
            row["link_tt_rel_change"] = float(np.abs(tt[ok] - prev[ok]).sum() / max(prev[ok].sum(), 1e-9))
        else:
            row["link_tt_rel_change"] = np.nan
        self._prev_tt = None if tt is None else np.array(tt, copy=True)
        row["score_exec_mean"] = m.get("score_executed", np.nan)
        row["score_best_mean"] = m.get("score_best", np.nan)
        row["unfinished"] = m.get("unfinished", 0)
        row["unfinished_selected_share"] = m.get("unfinished_selected_share", np.nan)
        row["unfinished_innovating_share"] = m.get("unfinished_innovating_share", np.nan)
        shares = mode_shares(m, self.modes)
        for mode, v in shares.items():
            row[f"mode_share_{mode}"] = v
        row.update(trip_stats(m, self.modes))
        row["sim_s"] = t.get("sim_end", np.nan) - t.get("sim_start", np.nan)
        row["replan_s"] = t.get("replanned", t["start"]) - t["start"]
        row["iteration_s"] = time.perf_counter() - t["start"]
        row["elapsed_s"] = time.perf_counter() - self.started
        self.rows.append(row)
        if state.trajectories is not None:
            self._volumes.append(link_volumes(state.trajectories, state.scenario.network.n_links))
        self._shares.append(shares)
        self._scores.append(row["score_exec_mean"])
        self._trips.append({k: row[k] for k in ("trip_time_mean", "trip_dist_mean")})
        if self.flush_every and len(self.rows) % self.flush_every == 0:
            self.write_metrics()

    def _share_phase(self, state, s):
        p = self.policy
        if p is not None:
            return float(getattr(p, "share", np.nan)), str(getattr(p, "phase", ""))
        if s is None or not len(s.choice) or (s.choice < 0).all():
            return np.nan, "start"
        innov = np.array(s.innovative + (False,), dtype=bool)[s.choice]
        share = float(innov.mean())
        return share, "innovate" if share > 0 else "select"

    def _log_innovations(self, iteration: int, s: InnovationSample) -> None:
        if not (iteration < self.log_all_until or iteration % self.log_every == 0):
            return
        rows = np.flatnonzero(s.innovated)
        if not len(rows):
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        new, best = s.new_score[rows], s.best_before[rows]
        table = pa.table({
            "iteration": pa.array(np.full(len(rows), iteration, dtype=np.int32)),
            "person": pa.array(rows.astype(np.int32)),
            "strategy": pa.array([_short(s.names[c]) for c in s.choice[rows].tolist()]).dictionary_encode(),
            "best_before": pa.array(best.astype(np.float32)),
            "source_score": pa.array(s.source_score[rows].astype(np.float32)),
            "new_score": pa.array(new.astype(np.float32)),
            "improved": pa.array(new > s.source_score[rows]),
            "became_best": pa.array(~np.isnan(best) & (new > best)),
        })
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.output_dir / "innovations.parquet", table.schema,
                                            compression="zstd")
        self._writer.write_table(table.cast(self._writer.schema))

    # -- output ------------------------------------------------------------
    def write_metrics(self) -> None:
        import pandas as pd

        pd.DataFrame(self.rows).to_parquet(self.output_dir / "metrics.parquet", index=False)

    def on_shutdown(self, controller) -> None:
        import pandas as pd

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self.write_metrics()
        net = controller.scenario.network
        if self._volumes:
            vols = np.vstack(list(self._volumes))
            ids = getattr(net, "link_ids", None)
            frame = {"link": np.arange(net.n_links), "volume_last": vols[-1],
                     "volume_mean": vols.mean(axis=0)}
            if ids is not None and len(ids) == net.n_links:
                frame["link_id"] = [str(i) for i in ids]
            pd.DataFrame(frame).to_parquet(self.output_dir / "final_state.parquet", index=False)
        last = self.rows[-1] if self.rows else {}
        summary = {
            "iterations": len(self.rows),
            "last_iteration": last.get("iteration"),
            "score_exec_last": last.get("score_exec_mean"),
            "score_exec_mean_window": float(np.mean(self._scores)) if self._scores else None,
            "mode_share_last": dict(self._shares[-1]) if self._shares else {},
            "mode_share_mean_window": {m: float(np.mean([s[m] for s in self._shares]))
                                       for m in self.modes} if self._shares else {},
            "trip_mean_window": {k: float(np.nanmean([t[k] for t in self._trips]))
                                 for k in ("trip_time_mean", "trip_dist_mean")} if self._trips else {},
            "window": len(self._scores),
            "wall_s": time.perf_counter() - self.started,
        }
        stop = {k: getattr(self.policy, k) for k in STOP_FIELDS if hasattr(self.policy, k)}
        if stop:
            summary["stop"] = stop
        (self.output_dir / "final_summary.json").write_text(json.dumps(summary, indent=1))


def _short(name: str) -> str:
    """A strategy's column name: ``reroute``, ``time``, ``mode`` or a slug."""
    n = name.lower()
    if "subtourmodechoice" in n or "changetripmode" in n:
        return "mode"
    if "timeallocationmutator" in n:
        return "time"
    if n == "reroute":
        return "reroute"
    return "".join(c if c.isalnum() else "_" for c in n)
