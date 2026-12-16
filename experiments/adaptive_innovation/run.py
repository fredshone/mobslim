"""Adaptive innovation experiments: one run, or a resumable batch of runs.

    uv run python -m experiments.adaptive_innovation.run one <run_id>
    uv run python -m experiments.adaptive_innovation.run batch <group>... [--parallel N]
    uv run python -m experiments.adaptive_innovation.run list <group>...

A run id names its method, length and seed: ``baseline_s1``,
``fixed10_L1000_s2``, ``anneal0_L1000_s1``, ``share-ratio-churnclock_L1500_s3`` (see
:func:`parse_run_id`). From v9 every run loads the network as the best
plans would (:func:`~mobslim.replanning.innovation.best_plan_weights`)
while it innovates, and unweighted for its last ``SELECT_TAIL``
(select-only) iterations; ``_nw`` in a run id (``fixed10_L1000_nw_s1``)
runs it unweighted throughout. Earlier runs (``results_v8``, set
``ADAPTIVE_RESULTS`` to read them) had no weights by default; there a ``c``
before the method meant the v9 default, a ``b`` weights to the end and a
``w`` innovators weighted out
(:func:`~mobslim.replanning.innovation.innovator_weights`). Each run writes ``results/<run_id>/`` (see PLAN.md
section 7) and ``DONE`` last; ``batch`` skips runs that have ``DONE`` and
runs the rest as separate OS processes (Windows: spawn, so no process pool),
``--parallel`` at a time. Groups: see ``GROUPS`` (and ``grid-*``, the
small grid scenarios).
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.adaptive_innovation.adaptive_runs import is_adaptive
from mobslim.listeners import ControllerListener

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("ADAPTIVE_RESULTS") or HERE / "results")
ROOT = HERE.parent.parent

SEEDS = (1, 2, 3)
FAST_LENGTHS = (100, 200, 300, 600, 1000)
# the fair sweep: innovation off for the last SELECT_TAIL iterations, as in
# MATSim default (whose last 99 are select-only); see PROGRESS.md
FAST100_LENGTHS = (200, 300, 600, 1000, 2000)
SELECT_TAIL = 100
REFERENCE_ITERATIONS = 3000
# the baseline: MATSim's strategies, innovation annealed linearly from their
# share (3 x 0.01 against 0.7: 4.1%) to 0 over BASELINE_ANNEAL iterations,
# then SELECT_TAIL select-only
BASELINE_ANNEAL = 3000
BASELINE_LENGTHS = (8000, 4000, 2000, 1000)  # v12: annealing lengths, the longest first
# the baseline as MATSim would run it (no best plans' load): what every run is measured against
BASELINE_NW_LENGTHS = (8000, 4000, 2000, 1000, 500)
NAIVE_LENGTH = 1000
FIXED_SHARES = (5, 10, 15)  # v9 naive methods: fixed innovation, percent
ANNEAL0_START = 0.30  # v9: annealed linearly from 30% to 0
FAST_WEIGHTS = (0.7, 0.1, 0.1, 0.1)  # select, reroute, mode, time: 30% innovation
R15_WEIGHTS = (0.85, 0.05, 0.05, 0.05)  # 15% innovation
R15_LENGTHS = (200, 300, 600, 1000, 2000)
ANNEAL_LENGTHS = (500, 1000, 1500)  # 30% -> 4% geometric, then SELECT_TAIL select-only
MODES = ("car", "pt", "walk")  # Sioux Falls's and the grid's
# scenarios other than Sioux Falls, named by a run id's last part
# (``fixed5_L1000_nw_s1_griduncongested``): the multimodal grid (3,000
# persons, free speed: ``griduncongested``), the same with 5% of its road
# capacity (``gridcongested``) and Open Berlin v6.4's 1% and 10% samples from their initial plans
SCENARIOS = ("griduncongested", "gridcongested", "berlin1pct", "berlin10pct",
             "kelheim1pct", "kelheim25pct")
GRID_PERSONS = 3000
# the grid's road capacity (flow and storage factors), per variant. The grid
# runs at free speed (car trips 10 m/s; still so with twice the persons);
# "gridcongested", to stress the stop tests, is like a 5% sample of 60,000
# persons: car trips 5.6x their free-flow time at first (1,960 s against
# 222 s) and about 5.6x after 130 iterations (1,240 s)
GRID_CAPACITY = {"griduncongested": 1.0, "gridcongested": 0.05}
# adaptive methods: ids by their parts (see adaptive_runs); capped at ADAPTIVE_MAX.
# Runs of removed options (shareclock, beststop, bestalways) are on disk only.
ADAPTIVE_MAX = 1500
SCOPES = ("share", "kind")
ADAPTIVE_GROUPS = {
    # Adaptive share and per kind with the z test (the default 11-12 Dec)
    "ztest": [f"{c}-ratio-churnclock-ztest-cap50" for c in SCOPES],
    # ... with the mean test (the gain no more than the noise; back to the
    # floor): the policy's defaults (one clock, the share at most 1/2)
    "adopted": [f"{c}-ratio-churnclock-cap50" for c in SCOPES],
    # the share up to 90%, with tracked plans remembered for at least the
    # wait to be run again, and without (12 Dec)
    "highcap": ["kind-ratio-churnclock-rerunmemory-cap90", "kind-ratio-churnclock-cap90"],
    # controls: the share fixed at 50% (the cap) and 60%, the same stops
    "control": ["share-fixed50-churnclock-ztest", "share-fixed60-churnclock-ztest"],
    # the share (G - M) / G, at least 10%, holding while the noise falls
    "excess_ztest": [f"{c}-excess10-churnclock-hold-ztest-cap50" for c in SCOPES],
    # uncapped, before the merge of 11 Dec (on disk in results_a25ba37)
    "excess": [f"{c}-excess{p}-churnclock" for c in SCOPES for p in (5, 10)],
    "hold": ["share-excess10-churnclock-hold", "share-excess5-churnclock-hold",
             "kind-excess10-churnclock-hold"],
}

GROUPS = {
    # v9 (PROGRESS.md): the best plans' load is the default
    "baseline": [f"baseline_s{s}" for s in SEEDS],
    "naive": [f"{m}_L{NAIVE_LENGTH}_s{s}" for m in [f"fixed{p}" for p in FIXED_SHARES] + ["anneal0"]
              for s in SEEDS],
    "naive_nw": [f"{m}_L{NAIVE_LENGTH}_nw_s{s}"
                 for m in [f"fixed{p}" for p in FIXED_SHARES] + ["anneal0"] for s in SEEDS],
    # v11: the load's rule (unit, distance, duration; the same for every mode)
    "load": [f"fixed10_L{NAIVE_LENGTH}_l{r}_s{s}" for r in ("unit", "distance", "duration")
             for s in SEEDS],
    # v12: the baseline annealed 4% -> 0 over 1k-8k iterations (+100 select-only);
    # baseline_s<n> is the 3,000 one (L3100)
    "baselines": [f"baseline_L{n + SELECT_TAIL}_s{s}" for n in BASELINE_LENGTHS for s in SEEDS],
    # the baseline as MATSim would run it (no best plans' load), longest first
    "baselines_nw": [f"baseline_L{n + SELECT_TAIL}_nw_s{s}" for n in BASELINE_NW_LENGTHS
                     for s in SEEDS],
    # v8 and before (no weights by default; results_v8)
    "reference": [f"reference_s{s}" for s in SEEDS],
    "refshort": [f"refshort_L{n}_s{s}" for n in (2000, 1500, 1000, 500) for s in SEEDS],
    "r15": [f"r15_L{n}_s{s}" for n in R15_LENGTHS[::-1] for s in SEEDS],
    "fast100": [f"fast100_L{n}_s{s}" for n in FAST100_LENGTHS[::-1] for s in SEEDS],
    "anneal": [f"anneal_L{n}_s{s}" for n in ANNEAL_LENGTHS[::-1] for s in SEEDS],
}
GROUPS.update({g: [f"{m}_L{ADAPTIVE_MAX}_s{s}" for m in methods for s in SEEDS]
               for g, methods in ADAPTIVE_GROUPS.items()})
KNOWN_METHODS = {"baseline", "reference", "refshort", "fast", "fast100", "r15", "anneal"}
GROUPS["fixed"] = [r for g in ("reference", "refshort", "r15", "fast100", "anneal") for r in GROUPS[g]]
# the grid: Sioux Falls's design (everyone loading the network: the
# baseline and naive methods as MATSim would run them); <group>_griduncongested
GRID_GROUPS = ("baselines_nw", "naive_nw", "adopted", "ztest", "control", "highcap")
GROUPS.update({f"{g}_{grid}": [f"{r}_{grid}" for r in GROUPS[g]]
               for g in GRID_GROUPS for grid in GRID_CAPACITY})
# Open Berlin 1%: the baseline (31% annealed linearly to 0, as Sioux Falls's)
# over 250 to 1,000 iterations, 10% fixed and 30% -> 0 over Open Berlin's
# 500 iterations, adaptive per kind with each stop test and one share
BERLIN_ADAPTIVE = ("kind-ratio-churnclock-ztest-cap50", "kind-ratio-churnclock-cap50",
                   "share-ratio-churnclock-cap50")
GROUPS["berlin1pct"] = (
    [f"baseline_L{n + SELECT_TAIL}_nw_s{s}_berlin1pct" for n in (1000, 500, 250) for s in SEEDS]
    + [f"{m}_L{ADAPTIVE_MAX}_s{s}_berlin1pct" for m in BERLIN_ADAPTIVE for s in SEEDS]
    + [f"{m}_L500_nw_s{s}_berlin1pct" for m in ("fixed10", "anneal0") for s in SEEDS])
GROUPS["highcap_berlin1pct"] = [f"{m}_L{ADAPTIVE_MAX}_s1_berlin1pct" for m in ADAPTIVE_GROUPS["highcap"]]
# Open Kelheim 25% (its calibrated sample, from its input plans): Open
# Berlin 1%'s design with every naive method and 3 seeds: the baseline (its
# config's 26% innovation annealed linearly to 0) over 250 to 1,000
# iterations, 5/10/15% fixed and 30% -> 0 over 500, adaptive as on Berlin
GROUPS["kelheim25pct"] = (
    [f"baseline_L{n + SELECT_TAIL}_nw_s{s}_kelheim25pct" for n in (1000, 500, 250) for s in SEEDS]
    # 2,000 iterations: two seeds (the third stopped: the curve is interpolated below it)
    + [f"baseline_L{2000 + SELECT_TAIL}_nw_s{s}_kelheim25pct" for s in (1, 3)]
    + [f"{m}_L{ADAPTIVE_MAX}_s{s}_kelheim25pct" for m in BERLIN_ADAPTIVE for s in SEEDS]
    + [f"{m}_L500_nw_s{s}_kelheim25pct" for m in [f"fixed{p}" for p in FIXED_SHARES] + ["anneal0"]
       for s in SEEDS])
# select-only ending at the first of the churn cap, the score or the noise
# settled, and the iteration cap (14 Dec): Adaptive per kind and share
SETTLED_ADAPTIVE = ("kind-ratio-churnclock-cap50-settled", "share-ratio-churnclock-cap50-settled")
for _scenario in ("kelheim25pct", "berlin1pct", "gridcongested", "griduncongested"):
    GROUPS[f"settled_{_scenario}"] = [f"{m}_L{ADAPTIVE_MAX}_s{s}_{_scenario}" for m in SETTLED_ADAPTIVE
                                      for s in SEEDS]
# Open Berlin 10%: the baseline over 500 iterations and adaptive per kind, one seed
GROUPS["berlin10pct"] = [f"baseline_L{500 + SELECT_TAIL}_nw_s1_berlin10pct",
                         f"kind-ratio-churnclock-ztest-cap50_L{ADAPTIVE_MAX}_s1_berlin10pct",
                         f"kind-ratio-churnclock-cap50_L{ADAPTIVE_MAX}_s1_berlin10pct"]


def parse_run_id(run_id: str) -> dict:
    """``method[_L<length>][_g<grid>][_nw][_l<rule>]_s<seed>[_<scenario>]`` -> its parts
    (``_<scenario>``: one of :data:`SCENARIOS`, default Sioux Falls;
    ``_g<grid>``: the old grid demos of :mod:`grids`; ``_l<rule>``: the
    load's rule, see ``best_plan_weights``; default its default, "unit" from
    v11; v9 runs, in results_v9, used road km and transit legs)."""
    parts = run_id.split("_")
    out = {"run_id": run_id, "method": parts[0], "length": None, "seed": None, "scenario": "siouxfalls",
           "weights": True, "load": None}
    for p in parts[1:]:
        if p in SCENARIOS:
            out["scenario"] = p
        elif p == "nw":
            out["weights"] = False
        elif p.startswith("l") and p[1:] in ("unit", "distance", "duration"):
            out["load"] = p[1:]
        elif p.startswith("L"):
            out["length"] = int(p[1:])
        elif p.startswith("s") and p[1:].isdigit():
            out["seed"] = int(p[1:])
        elif p.startswith("g"):
            out["scenario"] = p[1:]
    if out["seed"] is None:
        raise ValueError(f"run id {run_id!r} has no seed (_s<n>)")
    return out


# -------------------------------------------------------------------- building

def siouxfalls_config():
    from mobslim.config.matsim import MatsimConfig

    d = os.environ.get("MOBSLIM_SIOUXFALLS")
    if not d:
        raise SystemExit("Set MOBSLIM_SIOUXFALLS to the siouxfalls-2014 directory.")
    return MatsimConfig.load(Path(d) / "config_default.xml")


def published_strategies(cfg):
    """The config's strategies, as MATSim builds them, except that
    SubtourModeChoice skips subtours mixing a chain-based mode with another
    (``on_mixed="skip"``) where MATSim's betweenAllAndFewerConstraints would
    raise: a few initial plans have them (28 persons in Berlin 1%, 11 in
    Kelheim 25%, with our coordinate locations)."""
    from mobslim.config.matsim import strategy_manager
    from mobslim.replanning import SubtourModeChoice

    manager, unsupported = strategy_manager(cfg)
    if unsupported:
        raise RuntimeError(f"unsupported replanning params: {unsupported}")
    for _, strategy in manager.strategies:
        for module in getattr(strategy, "modules", ()):
            if isinstance(module, SubtourModeChoice):
                module.on_mixed = "skip"
    return manager


# Open Berlin's replanning for persons, which its Java code adds
# (OpenBerlinScenario, v6.4): 31% innovation
BERLIN_STRATEGIES = (("ChangeExpBeta", 1.0), ("ReRoute", 0.15), ("TimeAllocationMutator", 0.15),
                     ("SubtourModeChoice", 0.15))
# its replanningAnnealer: the innovation rate on a sigmoid from 45% to 1%
# (halving at half the run, shape 0.01 per iteration over its 500), and none
# in the last 10% of iterations
BERLIN_ANNEAL = {"start": 0.45, "end": 0.01, "half": 0.5, "shape": 0.01, "length": 500, "off": 0.9}


def kelheim_config(sample: str):
    """Open Kelheim v3.1.1, ``sample`` ("1pct", "25pct"; calibrated at 25%):
    the config ``showcase/open_kelheim.py`` prepares, with its strategies
    for persons (85% ChangeExpBeta, 10% each of ReRoute, SubtourModeChoice
    and TimeAllocationMutator: 26% innovation), or ``MOBSLIM_KELHEIM_<SAMPLE>``
    (a config file); with kinematic waves, as its Java run (the preparation
    drops them for the performance showcase)."""
    from mobslim.config.matsim import MatsimConfig

    path = Path(os.environ.get(f"MOBSLIM_KELHEIM_{sample.upper()}") or (
        ROOT / "showcase" / "output" / "perf" / f"open-kelheim-{sample}" / "config.xml"))
    if not path.exists():
        raise SystemExit(f"No Open Kelheim {sample} config at {path}: run "
                         f"`python showcase/open_kelheim.py {sample}`.")
    return MatsimConfig.load(path).set("qsim", "trafficDynamics", "kinematicWaves")


def kelheim_fares():
    """Open Kelheim's pt fares (its Java run, v3.1.1: ``DistanceBasedPtFareHandler``
    and ``PtFareUpperBoundHandler`` of MATSim 2025.0-PR3328): per trip,
    ``max(2, 1.6 + 0.00017 d)`` up to 50 km, ``max(2, 30 + 0.00025 d)``
    beyond, ``d`` the straight line from the first to the last pt stop; a
    day's fares at most 1.5 times the dearest."""
    from mobslim.scoring import DistanceClass, FareRule, Fares

    rule = FareRule("distance", name="kelheim", distance="stops_beeline", min_fare=2.0,
                    classes=(DistanceClass(50_000, 1.6, 0.00017), DistanceClass(math.inf, 30.0, 0.00025)),
                    transaction_partner="distance based pt fare")
    return Fares((rule,), cap_factor=1.5)


def income_scorer(cfg, fares=None):
    """The config's scoring with an income-dependent marginal utility of money
    (``IncomeDependentUtilityOfMoneyPersonScoringParameters``, which Open
    Kelheim's and Open Berlin's Java runs bind) and ``fares``."""
    from mobslim.config.matsim import scoring_params_by_subpopulation
    from mobslim.scoring import CharyparNagelScorer, IncomeDependentMoney

    params, by_subpop, unsupported = scoring_params_by_subpopulation(cfg)
    if unsupported:
        raise RuntimeError(f"unsupported scoring params: {unsupported}")
    return CharyparNagelScorer(params, subpopulations=by_subpop, person_rules=[IncomeDependentMoney()],
                               fares=fares)


def kelheim_scorer(cfg):
    """Open Kelheim's scoring: :func:`income_scorer` with its pt fares
    (:func:`kelheim_fares`)."""
    return income_scorer(cfg, kelheim_fares())


# Open Berlin's run (v6.4, OpenBerlinScenario.TravelTimeBinding) routes bike
# at BicycleTravelTime: length / min(the bike's 2.98 m/s, free speed) on
# Berlin's network (no gradient, surface or infrastructure attributes), never
# at congested times
BERLIN_FREE_SPEED_ROUTED = frozenset({"bike"})
# its TravelTimeBinding: ride routes at car's learned times, freight at
# truck's (the config's travelTimeCalculator learns car and truck separately)
BERLIN_TRAVEL_TIME_BINDINGS = {"ride": "car", "freight": "truck"}


def freight_rule(scenario: str):
    """How freight and commercial traffic (every subpopulation but
    ``person``) replan: ``"reroute"`` (Open Berlin's OpenBerlinScenario:
    ChangeExpBeta and ReRoute, so they innovate only by rerouting),
    ``"select"`` (Open Kelheim: they keep their initial plans), or ``None``
    (no such persons)."""
    return ("reroute" if scenario.startswith("berlin")
            else "select" if scenario.startswith("kelheim") else None)


def has_select_only(scenario: str) -> bool:
    """Scenarios with persons whose replanning a share policy must limit
    (see :func:`freight_rule`)."""
    return freight_rule(scenario) is not None


def berlin_config(sample: str):
    """Open Berlin v6.4, ``sample`` ("1pct", "10pct"), from its initial
    plans: the config ``showcase/open_berlin.py`` prepares (``prepare(out,
    "<sample>-initial", ...)``), or ``MOBSLIM_BERLIN_<SAMPLE>`` (a config
    file), with Open Berlin's strategies for persons (``BERLIN_STRATEGIES``)
    added, as ``config-replanning.xml`` beside it; with kinematic waves, as
    its Java run (the preparation drops them for the performance showcase)."""
    from mobslim.config.matsim import MatsimConfig

    path = Path(os.environ.get(f"MOBSLIM_BERLIN_{sample.upper()}") or (
        ROOT / "showcase" / "output" / "perf" / f"open-berlin-{sample}-initial" / "config.xml"))
    if not path.exists():
        raise SystemExit(f"No Open Berlin {sample} config at {path}: run showcase/open_berlin.py's "
                         f"prepare for '{sample}-initial'.")
    text = path.read_text(encoding="utf-8")
    marker = '<module name="replanning">'
    if marker not in text or "strategysettings" in text:
        raise ValueError(f"{path}: expected a replanning module without strategies")
    sets = "".join(f'\n<parameterset type="strategysettings">'
                   f'<param name="strategyName" value="{name}"/><param name="weight" value="{w}"/>'
                   f'</parameterset>' for name, w in BERLIN_STRATEGIES)
    out = path.with_name("config-replanning.xml")
    text = text.replace(marker, marker + sets, 1)
    if not out.exists() or out.read_text(encoding="utf-8") != text:  # runs start together: write once
        part = out.with_name(f"{out.name}.{os.getpid()}.part")
        part.write_text(text, encoding="utf-8")
        part.replace(out)
    return MatsimConfig.load(out).set("qsim", "trafficDynamics", "kinematicWaves")


class Setup:
    """A scenario's part of a run: MATSim's strategies with their weights
    (``base``), the modes reported, and the controller."""

    def __init__(self, scenario: str):
        from mobslim import Controller

        self.name = scenario
        # the mobsim's params: the scenario's config's qsim ones (capacity
        # factors, stuck time, end time), as Sioux Falls's and Open Berlin's
        # MATSim runs use them; HermesSim's defaults on the grid (no config)
        self.mobsim = {}
        if scenario in GRID_CAPACITY:
            from experiments.adaptive_innovation import grids
            from mobslim.scoring import CharyparNagelScorer

            # the grid has no MATSim config: Sioux Falls's weights (4.1% innovation)
            self.base = grids.strategies((0.7, 0.01, 0.01, 0.01))
            self.modes = grids.MODES
            self.description = f"multimodal grid, {GRID_PERSONS:,} persons"
            if (f := GRID_CAPACITY[scenario]) != 1:
                self.mobsim = {"flow_capacity_factor": f, "storage_capacity_factor": f}
                self.description += f", road capacity {f:g}"

            def make(**kw):
                return Controller(grids.scenario("multimodal", seed=1, persons=GRID_PERSONS),
                                  scorer=CharyparNagelScorer(grids.scoring("multimodal")), **kw)
        else:
            if scenario == "siouxfalls":
                cfg = siouxfalls_config()
            elif scenario.startswith("kelheim"):
                cfg = kelheim_config(scenario[7:])
            else:
                cfg = berlin_config(scenario[6:])
            self.base = published_strategies(cfg)
            self.modes = MODES if scenario == "siouxfalls" else ("car", "pt", "walk", "bike", "ride")
            self.description = scenario
            from mobslim.config.matsim import mobsim_params

            qsim = mobsim_params(cfg)[0]
            self.mobsim = {k: qsim[k] for k in ("flow_capacity_factor", "storage_capacity_factor",
                                                "stuck_time", "end_time", "link_dynamics",
                                                "traffic_dynamics") if k in qsim}

            scorer = ({"scorer": kelheim_scorer(cfg)} if scenario.startswith("kelheim")
                      else {"scorer": income_scorer(cfg)} if scenario.startswith("berlin") else {})

            def make(**kw):
                controller = Controller.from_matsim_config(cfg, **scorer, **kw)
                if scenario.startswith("berlin"):
                    from dataclasses import replace

                    sc = controller.scenario
                    sources = dict(sc.travel_time_sources or {})
                    sources.update({m: s for m, s in BERLIN_TRAVEL_TIME_BINDINGS.items()
                                    if s in sources})
                    controller.scenario = replace(sc, free_speed_routed_modes=BERLIN_FREE_SPEED_ROUTED,
                                                  travel_time_sources=sources)
                return controller
        self.make = make

    def freight(self, controller):
        """Freight and commercial traffic (every subpopulation but
        ``person``) in Open Berlin and Open Kelheim, as a mask; elsewhere
        ``None``. How they replan: :func:`freight_rule`."""
        if not has_select_only(self.name):
            return None
        import numpy as np

        sub = controller.scenario.population.attributes.column("subpopulation")
        return np.array([v != "person" for v in sub.tolist()])


def strategies_with_weights(base, weights, disable_innovation_at=None):
    """``base``'s strategies (select first, then reroute, mode, time) with new
    weights. Strategies are matched by name, so the order of ``weights`` is
    select, reroute, mode, time."""
    from mobslim.replanning import StrategyManager

    by_kind = {}
    for _, s in base.strategies:
        n = s.name.lower()
        kind = ("mode" if "subtour" in n else "time" if "timeallocation" in n
                else "reroute" if n == "reroute" else "select")
        by_kind[kind] = s
    order = ("select", "reroute", "mode", "time")
    return StrategyManager([(w, by_kind[k]) for w, k in zip(weights, order)],
                           max_plans=base.max_plans, removal_selector=base.removal_selector,
                           disable_innovation_at=disable_innovation_at)


def build(spec: dict, out: Path):
    """``(controller, policy, config dict)`` for one run."""
    from mobslim import ControllerParams, HermesSim, HermesSimParams
    from mobslim.replanning.innovation import (
        InnovationStatsListener,
        best_plan_weights,
        innovator_weights,
    )

    method, seed = spec["method"], spec["seed"]
    # mobsim weights: the best plans' load while innovating ("c", the v9
    # default), none ("_nw"), or (v8 prefixes) innovators weighted out ("w")
    # or the best plans' load to the end ("b")
    weighted = "c" if spec["weights"] else None
    if method[0] in "wbc" and method[1:] in KNOWN_METHODS:
        weighted, method = method[0], method[1:]
    if spec["scenario"] not in ("siouxfalls",) + SCENARIOS:  # the old grid demos
        from experiments.adaptive_innovation import grids

        return grids.build(spec, out)
    setup = Setup(spec["scenario"])
    base = setup.base
    policy = None
    config = {"scenario": setup.description, "modes": list(setup.modes),
              "mobsim": "HermesSim (the config's qsim params; defaults for the rest)",
              "mobsim_params": setup.mobsim}
    if method.startswith("fixed") and has_select_only(spec["scenario"]):
        # as below, as a share policy, which can leave freight select-only
        from experiments.adaptive_innovation.adaptive_runs import AnnealedShare

        iterations = spec["length"] or NAIVE_LENGTH
        share = int(method[5:]) / 100
        policy = manager = AnnealedShare(strategies_with_weights(base, FAST_WEIGHTS, None),
                                         start=share, end=share,
                                         innovate_until=iterations - SELECT_TAIL, linear=True)
        config["policy"] = policy.describe()
    elif method.startswith("fixed"):
        iterations = spec["length"] or NAIVE_LENGTH
        share = int(method[5:]) / 100
        weights = (1 - share, share / 3, share / 3, share / 3)
        manager = strategies_with_weights(base, weights, iterations - SELECT_TAIL)
        config["weights"] = list(weights)
    elif method == "anneal0":
        from experiments.adaptive_innovation.adaptive_runs import AnnealedShare

        iterations = spec["length"] or NAIVE_LENGTH
        policy = manager = AnnealedShare(strategies_with_weights(base, FAST_WEIGHTS, None),
                                         start=ANNEAL0_START, end=0.0,
                                         innovate_until=iterations - SELECT_TAIL, linear=True)
        config["policy"] = policy.describe()
    elif method == "baseline":
        from experiments.adaptive_innovation.adaptive_runs import AnnealedShare

        iterations = spec["length"] or BASELINE_ANNEAL + SELECT_TAIL
        innov = sum(w for w, s in base.strategies if s.is_innovative)
        start = innov / sum(w for w, _ in base.strategies)
        policy = manager = AnnealedShare(strategies_with_weights(base, [w for w, _ in base.strategies]),
                                         start=start, end=0.0,
                                         innovate_until=iterations - SELECT_TAIL, linear=True)
        config["policy"] = policy.describe()
    elif method in ("reference", "refshort"):
        iterations = spec["length"] or REFERENCE_ITERATIONS
        manager = base if iterations == REFERENCE_ITERATIONS else strategies_with_weights(
            base, [w for w, _ in base.strategies], iterations - SELECT_TAIL)
        config["weights"] = [w for w, _ in manager.strategies]
    elif method in ("fast", "fast100"):
        iterations = spec["length"]
        disable = iterations - (SELECT_TAIL if method == "fast100" else math.ceil(0.05 * iterations))
        manager = strategies_with_weights(base, FAST_WEIGHTS, disable)
        config["weights"] = list(FAST_WEIGHTS)
    elif method == "r15":
        iterations = spec["length"]
        manager = strategies_with_weights(base, R15_WEIGHTS, iterations - SELECT_TAIL)
        config["weights"] = list(R15_WEIGHTS)
    elif method == "anneal":
        from experiments.adaptive_innovation.adaptive_runs import AnnealedShare

        iterations = spec["length"]
        policy = manager = AnnealedShare(strategies_with_weights(base, FAST_WEIGHTS, None),
                                         start=0.30, end=0.04, innovate_until=iterations - SELECT_TAIL)
        config["policy"] = policy.describe()
    elif is_adaptive(method):
        from experiments.adaptive_innovation.adaptive_runs import (
            adaptive_policy,
        )

        iterations = spec["length"] or ADAPTIVE_MAX
        policy = manager = adaptive_policy(method, strategies_with_weights(base, FAST_WEIGHTS, None),
                                           max_iterations=iterations)
        config["policy"] = policy.describe()
    else:
        raise ValueError(f"unknown method {method!r}")
    config.update({"method": spec["method"], "mobsim_weights": weighted,
                   "iterations_max": iterations, "seed": seed,
                   "disable_innovation_at": getattr(manager, "disable_innovation_at", None),
                   "max_plans": base.max_plans})
    stats = InnovationStatsListener(out, setup.modes, policy=policy)
    listeners = [stats] + ([policy] if policy is not None else [])
    weights = {"w": innovator_weights, "b": best_plan_weights, "c": best_plan_weights}.get(weighted)
    if weights is best_plan_weights and spec.get("load"):
        weights = functools.partial(best_plan_weights, rule=spec["load"])
        config["load_rule"] = spec["load"]
    if weighted == "c":
        weights = UntilIteration(weights, iterations - SELECT_TAIL, policy)
        listeners.append(weights)
    controller = setup.make(mobsim=HermesSim(HermesSimParams(**setup.mobsim), weights=weights), strategies=manager,
                            params=ControllerParams(iterations=iterations, seed=seed),
                            listeners=listeners)
    mask = setup.freight(controller)
    if mask is not None:
        if not hasattr(manager, "select_only"):
            raise ValueError(f"{method}: freight that only selects or reroutes needs a share policy")
        if freight_rule(spec["scenario"]) == "select":
            manager.select_only = mask
            config["select_only_persons"] = int(mask.sum())
        else:
            names = {s.name for _, s in base.strategies if s.name.lower() == "reroute"}
            manager.innovate_only = (mask, names)
            config["reroute_only_persons"] = int(mask.sum())
    return controller, policy, config


class UntilIteration(ControllerListener):
    """Mobsim weights (a ``scenario -> weights`` callable) up to iteration
    ``end`` (excluded), or until ``policy`` (an adaptive policy) stops
    innovating, then none; a listener, to know the iteration. (Before v11
    the policy was not followed: runs that stopped themselves kept the load
    in their select-only end.)"""

    def __init__(self, weights, end: int, policy=None):
        self.weights, self.end, self.policy, self.on = weights, end, policy, True

    def __call__(self, scenario):
        return self.weights(scenario) if self.on else None

    def on_iteration_start(self, state) -> None:
        phase = getattr(self.policy, "phase", "innovate")
        self.on = state.iteration < self.end and phase not in ("select", "done")


def git_commit() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def run_one(run_id: str) -> None:
    out = RESULTS / run_id
    if (out / "DONE").exists():
        print(f"{run_id}: done already")
        return
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, filename=out / "log.txt", filemode="w",
                        format="%(asctime)s %(levelname)s %(message)s")
    spec = parse_run_id(run_id)
    controller, policy, config = build(spec, out)
    config.update({"run_id": run_id, "git_commit": git_commit(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str))
    t = time.perf_counter()
    result = controller.run()
    config.update({"iterations_run": len(result.metrics), "wall_s": time.perf_counter() - t,
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    if policy is not None:
        config["stopped_at"] = getattr(policy, "stopped_at", None)
        config["policy_final"] = policy.describe()
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str))
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------------------------------------------------------------- batch

def expand(groups, seeds=None) -> list[str]:
    """The run ids of groups (or run ids), only ``seeds``' if given."""
    ids = []
    for g in groups:
        ids += GROUPS.get(g, [g])  # a group name, or a run id
    if seeds:
        ids = [r for r in ids if parse_run_id(r)["seed"] in seeds]
    return list(dict.fromkeys(ids))


def run_batch(run_ids, parallel: int) -> None:
    todo = [r for r in run_ids if not (RESULTS / r / "DONE").exists()]
    print(f"{len(run_ids) - len(todo)} done, {len(todo)} to run, {parallel} at a time", flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    running: list[tuple[str, subprocess.Popen]] = []
    failed = []
    while todo or running:
        while todo and len(running) < parallel:
            r = todo.pop(0)
            (RESULTS / r).mkdir(parents=True, exist_ok=True)
            err = open(RESULTS / r / "stderr.txt", "w")
            p = subprocess.Popen([sys.executable, "-m", "experiments.adaptive_innovation.run", "one", r],
                                 cwd=ROOT, env=env, stdout=err, stderr=subprocess.STDOUT)
            running.append((r, p))
            print(f"{time.strftime('%H:%M:%S')} start {r}", flush=True)
        time.sleep(2)
        for r, p in list(running):
            if p.poll() is not None:
                running.remove((r, p))
                ok = p.returncode == 0 and (RESULTS / r / "DONE").exists()
                print(f"{time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED'} {r}"
                      f" (exit {p.returncode})", flush=True)
                if not ok:
                    failed.append(r)
    print(f"batch finished; failed: {failed or 'none'}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one")
    one.add_argument("run_id")
    batch = sub.add_parser("batch")
    batch.add_argument("groups", nargs="+")
    batch.add_argument("--parallel", type=int, default=8)
    ls = sub.add_parser("list")
    ls.add_argument("groups", nargs="+")
    for p in (batch, ls):
        p.add_argument("--seeds", type=int, nargs="+", help="only these seeds' runs")
    args = ap.parse_args(argv)
    if args.cmd == "one":
        run_one(args.run_id)
    elif args.cmd == "batch":
        run_batch(expand(args.groups, args.seeds), args.parallel)
    else:
        for r in expand(args.groups, args.seeds):
            print(r, "DONE" if (RESULTS / r / "DONE").exists() else "")


if __name__ == "__main__":
    main()
