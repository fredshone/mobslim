"""MATSim ``config.xml``: load, edit and write one, and translate it for mobslim.

``MatsimConfig`` loads a config (input paths resolve against its directory,
as in MATSim), lets callers change params, and writes it back with absolute
input paths. The translators each turn one part of it into the objects of
mobslim's Python API and return the params mobslim cannot honour:

* ``read_scenario``: ``network``, ``plans``, ``transit``, ``routing``
  (teleported modes) -> ``Scenario``
* ``mobsim``: ``controller.mobsim`` + ``qsim`` / ``hermes`` -> a mobsim
* ``scoring_params_by_subpopulation``: ``scoring`` -> ``ScoringParams``
  (default and per subpopulation)
* ``strategy_manager``: ``replanning`` (+ ``timeAllocationMutator``,
  ``changeMode``) -> ``StrategyManager``
* ``controller_params``: ``controller``, ``global``, ``travelTimeCalculator``
  -> ``ControllerParams``

``controller_kwargs`` combines them into keyword arguments for
``Controller``; ``Controller.from_matsim_config`` is the entry point.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from mobslim.timeutils import parse_time


class UnsupportedConfigError(ValueError):
    """A MATSim config uses params mobslim cannot honour (``unsupported``)."""

    def __init__(self, unsupported: list[str]):
        self.unsupported = list(unsupported)
        super().__init__("MATSim config params mobslim cannot honour:\n  " + "\n  ".join(unsupported))


DOCTYPE = '<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">'


class MatsimConfig:
    def __init__(self, root: ET.Element, base_dir: Path):
        self.root = root
        self.base_dir = base_dir  # where relative input paths are resolved

    @classmethod
    def load(cls, path) -> "MatsimConfig":
        path = Path(path).resolve()
        return cls(ET.parse(path).getroot(), path.parent)

    def copy(self) -> "MatsimConfig":
        return MatsimConfig(copy.deepcopy(self.root), self.base_dir)

    def _module(self, name: str, create: bool = False) -> Optional[ET.Element]:
        for m in self.root.findall("module"):
            if m.get("name") == name:
                return m
        if create:
            return ET.SubElement(self.root, "module", name=name)
        return None

    def get(self, module: str, param: str, default: Optional[str] = None) -> Optional[str]:
        m = self._module(module)
        if m is not None:
            for p in m.findall("param"):
                if p.get("name") == param:
                    return p.get("value")
        return default

    def set(self, module: str, param: str, value) -> "MatsimConfig":
        m = self._module(module, create=True)
        for p in m.findall("param"):
            if p.get("name") == param:
                p.set("value", str(value))
                return self
        ET.SubElement(m, "param", name=param, value=str(value))
        return self

    def drop(self, module: str, param: str) -> "MatsimConfig":
        """Remove ``param`` from ``module`` (MATSim then uses its default)."""
        m = self._module(module)
        if m is not None:
            for p in m.findall("param"):
                if p.get("name") == param:
                    m.remove(p)
        return self

    def drop_module(self, module: str) -> "MatsimConfig":
        """Remove ``module`` altogether."""
        m = self._module(module)
        if m is not None:
            self.root.remove(m)
        return self

    def input_path(self, module: str, param: str) -> Optional[Path]:
        value = self.get(module, param)
        return self._resolve(value) if value else None

    def _resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    def write(self, path) -> Path:
        """Write with every input file path made absolute."""
        out = self.copy()
        for m in out.root.findall("module"):
            for p in m.iter("param"):
                name, value = p.get("name", ""), p.get("value", "")
                if name.lower().endswith("file") and value and "://" not in value:
                    p.set("value", str(self._resolve(value)))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ET.indent(out.root)
        body = ET.tostring(out.root, encoding="unicode")
        path.write_text(f'<?xml version="1.0" ?>\n{DOCTYPE}\n{body}\n')
        return path


# qsim params whose MATSim default mobslim matches; any other value is unsupported.
_QSIM_DEFAULTS = {
    "removeStuckVehicles": "false",
    "trafficDynamics": None,  # translated: queue, kinematicWaves (traffic_dynamics)
    "inflowCapacitySetting": "INFLOW_FROM_FDIAG",  # kinematic waves' inflow capacity
    "linkDynamics": None,  # translated: FIFO, PassingQ (link_dynamics)
    "timeStepSize": "00:00:01",
    "flowCapacityFactor": None,  # translated
    "storageCapacityFactor": None,  # translated
    "stuckTime": None,  # translated
    "endTime": None,  # translated
    "startTime": None,  # translated (mobslim starts at the first activity end)
    "snapshotperiod": None,  # output only
    "mainMode": None,  # translated (read_scenario: Scenario.simulated_modes)
    "vehiclesSource": None,  # translated (mode_pce)
    # what MATSim does for a person without a vehicle for a mode (fail if
    # false, else use the person's id); mobslim has no vehicle ids, and
    # PrepareForSim gives everyone one per mode anyway
    "usePersonIdForMissingVehicleId": None,
}


def mobsim_params(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    """``qsim`` module -> (mobslim mobsim kwargs, unsupported params).

    Also lists ``controller.mobsim`` if it is not ``qsim``: these kwargs are
    what mobslim's mobsims take to match MATSim's QSim.
    """
    kwargs, unsupported = _qsim_params(cfg)
    if cfg.get("controller", "mobsim", "qsim") != "qsim":
        unsupported.append(f"controller.mobsim={cfg.get('controller', 'mobsim')} (reference side)")
    return kwargs, unsupported


def _qsim_params(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    kwargs: dict = {}
    unsupported: list[str] = []
    if (v := cfg.get("qsim", "flowCapacityFactor")) is not None:
        kwargs["flow_capacity_factor"] = float(v)
    if (v := cfg.get("qsim", "storageCapacityFactor")) is not None:
        kwargs["storage_capacity_factor"] = float(v)
    # MATSim forces a vehicle on when ``now - last_moved > stuckTime``, checked
    # once per time step: the first step that passes is stuckTime + 1 step
    # (QNodeImpl). mobslim is continuous, so it gets that effective time.
    step = float(parse_time(cfg.get("qsim", "timeStepSize", "00:00:01")))
    kwargs["stuck_time"] = float(cfg.get("qsim", "stuckTime", "10")) + step
    end = cfg.get("qsim", "endTime")
    if end and parse_time(end) > 0:  # 00:00:00 = run until everyone is done
        kwargs["end_time"] = float(parse_time(end))
    start = cfg.get("qsim", "startTime")
    if start and parse_time(start) > 0:
        unsupported.append(f"qsim.startTime={start}")
    dynamics = cfg.get("qsim", "linkDynamics", "FIFO")
    if dynamics == "PassingQ":
        kwargs["link_dynamics"] = "passing"
    elif dynamics != "FIFO":
        unsupported.append(f"qsim.linkDynamics={dynamics}")
    traffic = cfg.get("qsim", "trafficDynamics", "queue")
    if traffic == "kinematicWaves":
        kwargs["traffic_dynamics"] = "kinematic_waves"
    elif traffic != "queue":  # withHoles
        unsupported.append(f"qsim.trafficDynamics={traffic}")
    qsim = cfg._module("qsim")
    for p in qsim.findall("param") if qsim is not None else ():
        name, value = p.get("name"), p.get("value")
        if name not in _QSIM_DEFAULTS:
            unsupported.append(f"qsim.{name}={value}")
        elif _QSIM_DEFAULTS[name] is not None and value != _QSIM_DEFAULTS[name]:
            unsupported.append(f"qsim.{name}={value}")
    return kwargs, unsupported


# hermes params mobslim's HermesSim translates; any other is unsupported.
_HERMES_TRANSLATED = {"flowCapacityFactor", "storageCapacityFactor", "stuckTime", "endTime"}


def _hermes_params(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    """``hermes`` module -> (HermesSim kwargs, unsupported), with the same
    stuck-time rule as the qsim (MATSim's defaults: capacities 1, stuck 10 s)."""
    kwargs: dict = {}
    unsupported: list[str] = []
    if (v := cfg.get("hermes", "flowCapacityFactor")) is not None:
        kwargs["flow_capacity_factor"] = float(v)
    if (v := cfg.get("hermes", "storageCapacityFactor")) is not None:
        kwargs["storage_capacity_factor"] = float(v)
    kwargs["stuck_time"] = float(cfg.get("hermes", "stuckTime", "10")) + 1.0
    end = cfg.get("hermes", "endTime")
    if end and parse_time(end) > 0:
        kwargs["end_time"] = float(parse_time(end))
    hermes = cfg._module("hermes")
    for p in hermes.findall("param") if hermes is not None else ():
        if p.get("name") not in _HERMES_TRANSLATED:
            unsupported.append(f"hermes.{p.get('name')}={p.get('value')}")
    return kwargs, unsupported


def mobsim(cfg: MatsimConfig):
    """``controller.mobsim`` (+ its module) -> (mobslim mobsim, unsupported).

    ``qsim`` gives a ``QSim``, ``hermes`` a ``HermesSim`` (Rust kernel if
    built); anything else falls back to the ``QSim`` and is listed.
    """
    from mobslim.mobsim import HermesSim, HermesSimParams, QSim, QSimParams

    name = cfg.get("controller", "mobsim", "qsim")
    if name == "hermes":
        kwargs, unsupported = _hermes_params(cfg)
        return HermesSim(HermesSimParams(**kwargs)), unsupported
    kwargs, unsupported = _qsim_params(cfg)
    if name != "qsim":
        unsupported.append(f"controller.mobsim={name} (using qsim)")
    return QSim(QSimParams(**kwargs)), unsupported


# ---------------------------------------------------------------- scoring

_MATSIM_DEFAULT_MODES = ("car", "pt", "walk", "bike", "ride", "other")
# scoring params that don't affect a score (loop-level or output-only)
_SCORING_IGNORED = {"learningRate", "brainExpBeta", "pathSizeLogitBeta", "writeExperiencedPlans",
                    "explainScores", "writeScoreExplanations", "memorizingExperiencedPlans",
                    "fractionOfIterationsToStartScoreMSA", "usesDeprecatedSyntax"}
_SCORING_TOP = {"lateArrival", "earlyDeparture", "performing", "waiting", "waitingPt",
                "utilityOfLineSwitch", "marginalUtilityOfMoney", "subpopulation"}
_MODE_KEYS = {"mode", "constant", "marginalUtilityOfTraveling_util_hr", "marginalUtilityOfDistance_util_m",
              "monetaryDistanceRate", "dailyMonetaryConstant", "dailyUtilityConstant"}
_ACT_KEYS = {"activityType", "priority", "typicalDuration", "minimalDuration", "openingTime",
             "closingTime", "latestStartTime", "earliestEndTime", "typicalDurationScoreComputation",
             "scoringThisActivityAtAll"}


def _params(el) -> dict:
    return {p.get("name"): p.get("value") for p in el.findall("param")}


def _opt_time(v) -> Optional[float]:
    return float(parse_time(v)) if v not in (None, "", "undefined") else None


def _subpopulation(ps) -> Optional[str]:
    v = _params(ps).get("subpopulation")
    return None if v in (None, "", "null") else v


def scoring_params_by_subpopulation(cfg: MatsimConfig):
    """``scoring`` module -> (default ``ScoringParams``, ``{subpopulation:
    ScoringParams}``, unsupported params).

    Each ``scoringParameters`` set with a ``subpopulation`` scores the
    persons whose ``subpopulation`` attribute names it (see
    ``CharyparNagelScorer(subpopulations=...)``); the set without one scores
    everyone else. If every set names a subpopulation, the first is also
    the default. MATSim's defaults are filled in where the config is silent:
    its six default modes (traveling -6 util/h), ``waitingPt`` = pt's
    traveling, ``relative`` zero-utility durations, and ``abortedPlanScore``
    (the stuck penalty) derived from the betas as MATSim does.
    """
    unsupported: list[str] = []
    module = cfg._module("scoring")
    if module is None:
        module = cfg._module("planCalcScore")
    top = _params(module) if module is not None else {}
    sets = [ps for ps in (module.findall("parameterset") if module is not None else ())
            if ps.get("type") == "scoringParameters"]
    if not sets:
        return _scoring_set(top, module, unsupported), {}, unsupported
    default = next((ps for ps in sets if _subpopulation(ps) is None), sets[0])
    by_subpop = {}
    for ps in sets:
        name = _subpopulation(ps)
        if name is not None:
            by_subpop[name] = _scoring_set(top, ps, unsupported, f"scoring[{name}]")
    params = (_scoring_set(top, default, unsupported)
              if _subpopulation(default) is None else by_subpop[_subpopulation(default)])
    return params, by_subpop, list(dict.fromkeys(unsupported))


def scoring_params(cfg: MatsimConfig):
    """``scoring`` module -> (default ``ScoringParams``, unsupported params).

    Only the default set; see :func:`scoring_params_by_subpopulation` for
    the per-subpopulation sets (listed as unsupported here).
    """
    params, by_subpop, unsupported = scoring_params_by_subpopulation(cfg)
    unsupported += [f"scoring: scoringParameters for subpopulation {name}" for name in by_subpop]
    return params, unsupported


def _scoring_set(top: dict, sp, unsupported: list, label: str = "scoring"):
    """One ``scoringParameters`` set (falling back to the module's own params)."""
    from mobslim.scoring import ActivityParams, ModeParams, ScoringParams

    values = {**top, **(_params(sp) if sp is not None else {})}
    for k in values:
        if k not in _SCORING_TOP | _SCORING_IGNORED:
            unsupported.append(f"{label}.{k}={values[k]}")
    if values.get("usingOldScoringBelowZeroUtilityDuration") == "true":
        unsupported.append(f"{label}.usingOldScoringBelowZeroUtilityDuration=true")

    modes = {m: {} for m in _MATSIM_DEFAULT_MODES}
    acts = {}
    for ps in (sp.findall("parameterset") if sp is not None else ()):
        p = _params(ps)
        if ps.get("type") == "modeParams":
            modes[p["mode"]] = p
            unsupported += [f"{label}.modeParams[{p['mode']}].{k}" for k in p if k not in _MODE_KEYS]
        elif ps.get("type") == "activityParams":
            acts[p["activityType"]] = p
            unsupported += [f"{label}.activityParams[{p['activityType']}].{k}"
                            for k in p if k not in _ACT_KEYS]

    def f(d, k, default):
        v = d.get(k)
        return float(v) if v not in (None, "") else default

    mode_params = {
        m: ModeParams(
            constant=f(p, "constant", 0.0),
            marginal_utility_of_traveling=f(p, "marginalUtilityOfTraveling_util_hr", -6.0),
            marginal_utility_of_distance=f(p, "marginalUtilityOfDistance_util_m", 0.0),
            monetary_distance_rate=f(p, "monetaryDistanceRate", 0.0),
            daily_constant=f(p, "dailyUtilityConstant", 0.0),
            daily_monetary_constant=f(p, "dailyMonetaryConstant", 0.0),
        ) for m, p in modes.items()}
    act_params = {}
    for t, p in acts.items():
        if t.endswith(" interaction"):
            continue  # stage activities: mobslim has none (a pt trip is one leg)
        if p.get("scoringThisActivityAtAll") == "false":
            unsupported.append(f"{label}.activityParams[{t}].scoringThisActivityAtAll=false")
        typical = _opt_time(p.get("typicalDuration"))
        if typical is None:
            unsupported.append(f"{label}.activityParams[{t}]: no typicalDuration")
            continue
        act_params[t] = ActivityParams(
            typical_duration=typical,
            priority=f(p, "priority", 1.0),
            zero_utility=p.get("typicalDurationScoreComputation") or "relative",
            opening_time=_opt_time(p.get("openingTime")),
            closing_time=_opt_time(p.get("closingTime")),
            latest_start_time=_opt_time(p.get("latestStartTime")),
            earliest_end_time=_opt_time(p.get("earliestEndTime")),
            minimal_duration=_opt_time(p.get("minimalDuration")),
        )

    performing = f(values, "performing", 6.0)
    late = f(values, "lateArrival", -18.0)
    early = f(values, "earlyDeparture", 0.0)
    waiting = f(values, "waiting", 0.0)
    worst_travel = min([0.0] + [m.marginal_utility_of_traveling for m in mode_params.values()])
    aborted = min(min(late, early), min(worst_travel - performing, waiting - performing)) * 24.0
    return ScoringParams(
        performing=performing,
        activities=act_params,
        modes=mode_params,
        default_activity=None,  # MATSim fails on unknown activity types too
        stuck_penalty=aborted,
        marginal_utility_of_waiting_pt=f(values, "waitingPt",
                                         mode_params["pt"].marginal_utility_of_traveling),
        utility_of_line_switch=f(values, "utilityOfLineSwitch", -1.0),
        late_arrival=late,
        early_departure=early,
        waiting=waiting,
        marginal_utility_of_money=f(values, "marginalUtilityOfMoney", 1.0),
    )


def set_scoring_param(cfg: MatsimConfig, set_type: str, key: str, value) -> MatsimConfig:
    """Set ``key`` in every ``set_type`` parameterset of the scoring module
    (e.g. ``activityParams``/``typicalDurationScoreComputation``)."""
    module = cfg._module("scoring")
    for ps in module.iter("parameterset"):
        if ps.get("type") == set_type:
            for p in ps.findall("param"):
                if p.get("name") == key:
                    p.set("value", str(value))
                    break
            else:
                ET.SubElement(ps, "param", name=key, value=str(value))
    return cfg


# -------------------------------------------------------------- replanning


def strategy_manager(cfg: MatsimConfig, subpopulations=None, extra=()):
    """``replanning`` module -> (mobslim ``StrategyManager``, unsupported).

    Strategy settings with a ``subpopulation`` (MATSim's subpopulations) need
    ``subpopulations``, each person's ``subpopulation`` attribute (None or ""
    for none): the result is then a ``PersonStrategyManager`` with one set per
    subpopulation, persons without one using the settings without one, as in
    MATSim. Without ``subpopulations`` such settings are left out (and
    reported unsupported). ``extra``: more strategy settings, as dicts of the
    config's param names (``strategyName``, ``weight``, ``subpopulation``,
    ...), for those a run adds in code (Open Berlin's ``OpenBerlinScenario``).

    The ``replanningAnnealer`` module (parameter ``globalInnovationRate``)
    anneals the innovation share of its subpopulation's set
    (:class:`~mobslim.replanning.annealing.Annealing`).

    As MATSim builds them: selectors choose among a person's plans;
    innovative strategies copy a random plan (``RandomSelector``) and
    change it, rerouting afterwards.
    """
    from mobslim.replanning import (
        BestScoreSelector,
        ChangeExpBetaSelector,
        ChangeTripMode,
        ExpBetaSelector,
        KeepSelectedSelector,
        PlanStrategy,
        RandomSelector,
        Reroute,
        StrategyManager,
        SubtourModeChoice,
        TimeAllocationMutator,
    )

    unsupported: list[str] = []
    module = cfg._module("replanning")
    if module is None:
        module = cfg._module("strategy")
    top = _params(module) if module is not None else {}
    beta = float(cfg.get("scoring", "brainExpBeta", "1.0"))
    tam = cfg.get("timeAllocationMutator", "mutationRange", "1800.0")
    tam_range = float(parse_time(tam)) if ":" in tam else float(tam)  # seconds
    around_initial = cfg.get("timeAllocationMutator", "mutateAroundInitialEndTimeOnly",
                             "false").strip().lower() == "true"
    latest = cfg.get("timeAllocationMutator", "latestActivityEndTime", "24:00:00")
    latest_end = float(parse_time(latest)) if ":" in latest else float(latest)

    def mutator():
        return TimeAllocationMutator(tam_range, around_initial_end_time=around_initial,
                                     latest_end_time=latest_end)
    modes = (cfg.get("changeMode", "modes") or "car,pt").split(",")
    ignore_car = cfg.get("changeMode", "ignoreCarAvailability", "true") != "false"
    smc = subtour_mode_choice(cfg)

    def innovate(*modules):
        return PlanStrategy(RandomSelector(), [*modules, Reroute()])

    builders = {
        "BestScore": lambda: PlanStrategy(BestScoreSelector()),
        "KeepLastSelected": lambda: PlanStrategy(KeepSelectedSelector()),
        "ChangeExpBeta": lambda: PlanStrategy(ChangeExpBetaSelector(beta)),
        "SelectExpBeta": lambda: PlanStrategy(ExpBetaSelector(beta)),
        "SelectRandom": lambda: PlanStrategy(RandomSelector()),
        "ReRoute": lambda: PlanStrategy(RandomSelector(), [Reroute()]),
        "TimeAllocationMutator": lambda: innovate(mutator()),
        "TimeAllocationMutator_ReRoute": lambda: innovate(mutator()),
        "ChangeTripMode": lambda: innovate(ChangeTripMode(modes, ignore_car)),
        "ChangeLegMode": lambda: innovate(ChangeTripMode(modes, ignore_car)),
        "SubtourModeChoice": lambda: innovate(SubtourModeChoice(**smc)),
    }
    chosen: dict = {}  # subpopulation (None: none) -> [(weight, strategy)]
    disable_after = set()
    settings = [_params(ps) for ps in (module.findall("parameterset") if module is not None else ())
                if ps.get("type") == "strategysettings"]
    for p in [*settings, *({k: str(v) for k, v in e.items()} for e in extra)]:
        name, weight = p.get("strategyName"), float(p.get("weight", "0"))
        sub = p.get("subpopulation") or None
        if sub is not None and subpopulations is None:
            unsupported.append(f"replanning: strategy {name} for subpopulation {sub}")
            continue
        if name not in builders:
            unsupported.append(f"replanning: strategy {name}")
            continue
        strategy = builders[name]()
        after = p.get("disableAfterIteration")
        if after not in (None, "", "-1"):
            if strategy.is_innovative:
                disable_after.add(int(after))
            else:
                unsupported.append(f"replanning: {name}.disableAfterIteration")
        chosen.setdefault(sub, []).append((weight, strategy))
    if cfg.get("timeAllocationMutator", "mutationAffectsDuration", "true") != "true":
        unsupported.append("timeAllocationMutator.mutationAffectsDuration=false")
    step = cfg.get("timeAllocationMutator", "mutationRangeStep")
    if step not in (None, "") and float(step) != 1.0:  # mobslim shifts by any amount
        unsupported.append(f"timeAllocationMutator.mutationRangeStep={step}")
    for k in ("planSelectorForRemoval",):
        if top.get(k) not in (None, "WorstPlanSelector"):
            unsupported.append(f"replanning.{k}={top[k]}")

    first = int(cfg.get("controller", "firstIteration", "0"))
    last = int(cfg.get("controller", "lastIteration", "10"))
    frac = top.get("fractionOfIterationsToDisableInnovation")
    disable_at = None
    if frac not in (None, "", "Infinity"):
        # MATSim innovates up to this iteration, inclusive (its
        # globalInnovationDisableAfter), and switches innovation off from the next
        disable_at = first + int(float(frac) * (last - first)) + 1
    # every innovative strategy off after the same iteration: innovation off
    # from the next one (MATSim's disableAfterIteration is inclusive)
    if len(disable_after) == 1:
        at = disable_after.pop() + 1
        disable_at = at if disable_at is None else min(disable_at, at)
    elif disable_after:
        unsupported.append("replanning: innovative strategies disabled after different iterations "
                           f"({sorted(disable_after)}); using the earliest")
        at = min(disable_after) + 1
        disable_at = at if disable_at is None else min(disable_at, at)
    memory = int(top.get("maxAgentPlanMemorySize", "5"))
    if memory == 0:
        unsupported.append("replanning.maxAgentPlanMemorySize=0 (unlimited); using 1000")
        memory = 1000
    annealing = annealing_by_subpopulation(cfg, disable_at, first, unsupported)

    def manager(sub):
        strategies = chosen.get(sub)
        if not strategies:
            raise ValueError(f"replanning: no strategies for subpopulation {sub!r} "
                             "(MATSim needs strategies for every subpopulation in the plans)")
        a, given = annealing.get(sub, (None, True))
        if a is not None and not given:  # MATSim starts at the configured share
            total = sum(w for w, _ in strategies)
            a = replace(a, start=sum(w for w, s in strategies if s.is_innovative) / total)
        return StrategyManager(strategies, max_plans=memory, disable_innovation_at=disable_at,
                               annealing=a)

    for sub in annealing:
        if sub not in chosen:
            unsupported.append(f"replanningAnnealer: subpopulation {sub!r} has no strategies")
    if subpopulations is None or set(chosen) <= {None}:
        if None not in chosen:
            raise ValueError("replanning: no strategies without a subpopulation")
        return manager(None), unsupported
    import numpy as np

    from mobslim.replanning import PersonStrategyManager

    subs = [None if v in (None, "") else str(v) for v in np.asarray(subpopulations, dtype=object).tolist()]
    names = list(dict.fromkeys(subs))
    index = {n: i for i, n in enumerate(names)}
    codes = np.array([index[v] for v in subs], dtype=np.int32)
    return (PersonStrategyManager([manager(n) for n in names], codes,
                                  [n if n is not None else "" for n in names]), unsupported)


ANNEAL_TYPES = {"linear": "linear", "sigmoid": "sigmoid", "exponential": "exponential",
                "geometric": "geometric", "msa": "msa"}


def annealing_by_subpopulation(cfg: MatsimConfig, disable_at, first: int, unsupported: list) -> dict:
    """``replanningAnnealer`` -> ``{subpopulation (None: none): (Annealing,
    start given)}``; without a ``startValue`` MATSim starts at the strategy
    set's own innovation share (see :func:`strategy_manager`)."""
    from mobslim.replanning.annealing import Annealing

    module = cfg._module("replanningAnnealer")
    if module is None or _params(module).get("activateAnnealingModule", "false").lower() != "true":
        return {}
    # MATSim's innovation stop: the last innovating iteration (no stop: Integer.MAX_VALUE)
    stop = (disable_at - 1 - first) if disable_at is not None else 2**31 - 1
    out = {}
    for ps in module.findall("parameterset"):
        if ps.get("type") != "AnnealingVariable":
            continue
        p = _params(ps)
        kind = p.get("annealType", "disabled")
        if kind == "disabled":
            continue
        param = p.get("annealParameter", "globalInnovationRate")
        if param != "globalInnovationRate":
            unsupported.append(f"replanningAnnealer: annealParameter {param}")
            continue
        if kind not in ANNEAL_TYPES:
            unsupported.append(f"replanningAnnealer: annealType {kind}")
            continue
        start = p.get("startValue")
        a = Annealing(ANNEAL_TYPES[kind], start=0.0, end=float(p.get("endValue", "0.0001")),
                      half_life=float(p.get("halfLife", "100.0")),
                      shape=float(p.get("shapeFactor", "0.9")), innovation_stop=max(stop, 1))
        sub = p.get("subpopulation") or None
        given = start not in (None, "", "null")
        out[sub] = (replace(a, start=float(start)) if given else a, given)
    return out


def subtour_mode_choice(cfg: MatsimConfig) -> dict:
    """``subtourModeChoice`` module -> ``SubtourModeChoice`` keyword
    arguments (MATSim's defaults where the config is silent, including
    ``behavior=fromSpecifiedModesToSpecifiedModes`` and ``coordDistance=0``:
    activities are at their links; above 0, at their coordinates, the same
    place within that distance)."""
    def strlist(v):
        return [m.strip() for m in v.split(",") if m.strip()]

    return dict(
        modes=strlist(cfg.get("subtourModeChoice", "modes") or "car,pt,bike,walk"),
        chain_based_modes=strlist(cfg.get("subtourModeChoice", "chainBasedModes") or "car,bike"),
        consider_car_availability=cfg.get("subtourModeChoice", "considerCarAvailability",
                                          "false") == "true",
        proba_single_trip=float(cfg.get("subtourModeChoice", "probaForRandomSingleTripMode",
                                        "0") or 0),
        behavior=cfg.get("subtourModeChoice", "behavior") or "fromSpecifiedModesToSpecifiedModes",
        coord_distance=float(cfg.get("subtourModeChoice", "coordDistance", "0") or 0),
    )


# ---------------------------------------------------------------- scenario

_ROUTING_MODE_KEYS = {"mode", "teleportedModeSpeed", "beelineDistanceFactor"}


def teleported_modes(cfg: MatsimConfig):
    """``routing`` teleportedModeParameters -> ({mode: TeleportedModeParams},
    unsupported). Starts from mobslim's defaults (MATSim's walk and bike)
    unless ``clearDefaultTeleportedModeParams`` is true."""
    from mobslim.routing.teleport import (
        DEFAULT_TELEPORTED_MODES,
        TeleportedModeParams,
    )

    unsupported: list[str] = []
    module = cfg._module("routing")
    if module is None:
        module = cfg._module("planscalcroute")
    clear = cfg.get("routing", "clearDefaultTeleportedModeParams", "false") == "true"
    modes = {} if clear else dict(DEFAULT_TELEPORTED_MODES)
    for ps in (module.findall("parameterset") if module is not None else ()):
        if ps.get("type") != "teleportedModeParameters":
            continue
        p = _params(ps)
        mode = p.get("mode")
        if p.get("teleportedModeSpeed") in (None, "", "null"):
            unsupported.append(f"routing.teleportedModeParameters[{mode}]: no teleportedModeSpeed")
            continue
        modes[mode] = TeleportedModeParams(float(p["teleportedModeSpeed"]),
                                           float(p.get("beelineDistanceFactor") or 1.3))
        unsupported += [f"routing.teleportedModeParameters[{mode}].{k}={v}" for k, v in p.items()
                        if k not in _ROUTING_MODE_KEYS and v not in (None, "", "null")]
    return modes, unsupported


def mode_pce(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    """``(mode -> PCE, unsupported)`` of the simulated modes' vehicles. With
    ``qsim.vehiclesSource=modeVehicleTypesFromVehiclesData`` a mode drives
    the vehicle type of its name in ``vehicles.vehiclesFile``, of that type's
    passenger car equivalents (MATSim's default source, ``defaultVehicle``:
    1 for every mode). Person-specific vehicles (``fromVehiclesData``) are
    unsupported."""
    source = cfg.get("qsim", "vehiclesSource", "defaultVehicle")
    path = cfg.get("vehicles", "vehiclesFile")
    if source == "defaultVehicle":
        return {}, []
    if source != "modeVehicleTypesFromVehiclesData" or path in (None, "", "null"):
        return {}, [f"qsim.vehiclesSource={source}" + ("" if path else " without vehicles.vehiclesFile")]
    from mobslim.formats.matsim_transit import read_vehicle_types_xml

    types = read_vehicle_types_xml(cfg.input_path("vehicles", "vehiclesFile"))
    return {m: types[m].get("pce", 1.0) for m in simulated_modes(cfg) if m in types}, []


def mode_max_speeds(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    """``(mode -> maximum speed [m/s], unsupported)``: the ``maximumVelocity``
    of each mode's vehicle type (``qsim.vehiclesSource=modeVehicleTypesFromVehiclesData``,
    as :func:`mode_pce`). Legs are routed no faster (MATSim's router and QSim
    take ``min(link free speed, maximum velocity)``), and the mobsims drive
    them no faster; a network mode that is not simulated (Open Berlin's
    bike) is teleported at the routed time. Nothing is unsupported."""
    path = cfg.get("vehicles", "vehiclesFile")
    if (cfg.get("qsim", "vehiclesSource", "defaultVehicle") != "modeVehicleTypesFromVehiclesData"
            or path in (None, "", "null")):
        return {}, []
    from mobslim.formats.matsim_transit import read_vehicle_types_xml

    types = read_vehicle_types_xml(cfg.input_path("vehicles", "vehiclesFile"))
    speeds = {m: float(t["max_speed"]) for m, t in types.items() if t.get("max_speed") is not None}
    return speeds, []


def person_vehicles(cfg: MatsimConfig, population) -> tuple[dict, dict, list[str]]:
    """``(mode -> PCE per person index, mode -> maximum speed [m/s] per
    person index, unsupported)`` (NaN: the mode's): the vehicle types persons
    name for themselves in a ``vehicleTypes`` attribute (``{"truck":
    "light8t"}``), which MATSim's ``modeVehicleTypesFromVehiclesData`` gives
    them instead of the mode's type. The mobsims drive them at their PCE and
    no faster than their maximum velocity (``Scenario.person_pce``,
    ``Scenario.person_vehicle_speeds``); routing takes the mode's speed."""
    import json

    if (cfg.get("qsim", "vehiclesSource", "defaultVehicle") != "modeVehicleTypesFromVehiclesData"
            or "vehicleTypes" not in population.attributes):
        return {}, {}, []
    from mobslim.formats.matsim_transit import read_vehicle_types_xml

    types = read_vehicle_types_xml(cfg.input_path("vehicles", "vehiclesFile"))
    simulated = simulated_modes(cfg)
    out: dict[str, np.ndarray] = {}
    speeds: dict[str, np.ndarray] = {}
    unknown = set()
    for i, value in enumerate(population.attributes.column("vehicleTypes").tolist()):
        if value is None:
            continue
        for mode, type_id in (json.loads(value) if isinstance(value, str) else dict(value)).items():
            if mode not in simulated:
                continue
            if type_id not in types:
                unknown.add(type_id)
                continue
            out.setdefault(mode, np.full(len(population), np.nan))[i] = types[type_id].get("pce", 1.0)
            if (v := types[type_id].get("max_speed")) is not None:
                speeds.setdefault(mode, np.full(len(population), np.nan))[i] = float(v)
    unsupported = [f"vehicleTypes: unknown vehicle type {t}" for t in sorted(unknown)]
    return out, speeds, unsupported


# routing.accessEgressType values: walks to and from the network or not
_ACCESS_EGRESS = {"none": False, "accessEgressModeToLink": True}


def access_egress_mode(cfg: MatsimConfig, modes: dict) -> tuple[Optional[str], list[str]]:
    """``routing.accessEgressType`` -> (``Scenario.access_egress_mode``,
    unsupported): ``accessEgressModeToLink`` (or the older
    ``insertingAccessEgressWalk=true``) walks from each activity to its leg's
    link and back, as the ``non_network_walk`` teleported mode if the config
    has one, else ``walk`` (MATSim's router's choice); ``none`` (MATSim's
    default) does not."""
    kind = cfg.get("routing", "accessEgressType") or cfg.get("planscalcroute", "accessEgressType")
    if kind is None:
        old = (cfg.get("routing", "insertingAccessEgressWalk")
               or cfg.get("planscalcroute", "insertingAccessEgressWalk"))
        kind = "accessEgressModeToLink" if old == "true" else "none"
    if kind not in _ACCESS_EGRESS:
        return None, [f"routing.accessEgressType={kind}"]
    if not _ACCESS_EGRESS[kind]:
        return None, []
    for mode in ("non_network_walk", "walk"):
        if mode in modes:
            return mode, []
    return None, [f"routing.accessEgressType={kind}: no walk teleported mode"]


def transit_walk(cfg: MatsimConfig):
    """How pt passengers walk (to the first stop, between stops, from the
    last): the routing module's ``walk`` teleport parameters, as MATSim's
    router and QSim use them (mobslim's default walk if the config has none)."""
    from mobslim.transit import TransitParams

    modes, _ = teleported_modes(cfg)
    return modes.get("walk", TransitParams().walk)


def simulated_modes(cfg: MatsimConfig) -> frozenset:
    """``qsim.mainMode``: the network modes MATSim's QSim simulates on the
    network (default ``car``); other network modes are teleported along their
    routes (see :class:`~mobslim.modes.Modes`)."""
    return frozenset(m.strip() for m in (cfg.get("qsim", "mainMode") or "car").split(",")
                     if m.strip())


def _modes_param(cfg: MatsimConfig, module: str, param: str, default: str) -> frozenset:
    return frozenset(m.strip() for m in (cfg.get(module, param) or default).split(",")
                     if m.strip())


def network_modes(cfg: MatsimConfig) -> frozenset:
    """``routing.networkModes`` (default ``car``)."""
    return _modes_param(cfg, "routing", "networkModes", "car")


def travel_time_sources(cfg: MatsimConfig):
    """``travelTimeCalculator`` -> (``Scenario.travel_time_sources``,
    unsupported). ``separateModes`` (the default): each of
    ``routing.networkModes`` learns from its own vehicles (MATSim 2025's
    ``TravelTimeCalculatorModule`` binds one calculator per network mode,
    filtered to that mode, whatever ``analyzedModes`` says; older MATSim
    looped over ``analyzedModes``), so a network mode without vehicles of
    its own (``ride``, routed on the network but teleported) routes at free
    flow; runs that bind it to another mode's times add that, e.g.
    ``{"ride": "car"}``. ``None`` (one
    table from all vehicles, mobslim's faster default) where that is the
    same: ``separateModes=false``, or a single analyzed mode that is the
    only network mode and the only simulated one."""
    unsupported = []
    if cfg.get("travelTimeCalculator", "filterModes") == "true":
        unsupported.append("travelTimeCalculator.filterModes=true")
    if cfg.get("travelTimeCalculator", "separateModes", "true") == "false":
        return None, unsupported
    routed = network_modes(cfg)
    sources = {m: m for m in sorted(routed & simulated_modes(cfg))}
    if set(sources) == routed and len(sources) == 1 and simulated_modes(cfg) <= routed:
        return None, unsupported
    return sources, unsupported


def read_facilities(cfg: MatsimConfig, network):
    """The config's facilities (``facilitiesSource=fromFile``), or ``None``:
    where plans' activities that name only a facility are. A file that is
    not there is no facilities (MATSim's output configs name one; only
    activities without a location need it)."""
    if (cfg.get("facilities", "facilitiesSource") != "fromFile"
            or cfg.get("facilities", "inputFacilitiesFile") in (None, "", "null")
            or not cfg.input_path("facilities", "inputFacilitiesFile").exists()):
        return None
    from mobslim.formats.matsim_facilities import read_facilities_xml

    return read_facilities_xml(cfg.input_path("facilities", "inputFacilitiesFile"), network)


def read_scenario(cfg: MatsimConfig):
    """``network``, ``plans``, ``transit`` and ``routing`` -> (``Scenario``,
    unsupported).

    Routes in the plans file are kept for single-leg network trips and for
    the network leg between a trip's access and egress walks, as MATSim keeps
    them; other legs are routed by the controller before the first
    iteration. Activities that name only a facility are placed at it
    (``facilities.facilitiesSource=fromFile``). Only ``routing.networkModes``
    (default car) are routed on the network; other modes are teleported,
    even if links allow them. Only ``qsim.mainMode``'s network modes are
    simulated on the network, the others teleported along their routes. Transit vehicles run on the network, as in MATSim's QSim.
    """
    from mobslim.formats.matsim_network import read_network_xml
    from mobslim.formats.matsim_plans import read_population_xml
    from mobslim.scenario import Scenario

    unsupported: list[str] = []
    network_path = cfg.input_path("network", "inputNetworkFile")
    plans_path = cfg.input_path("plans", "inputPlansFile")
    if network_path is None or plans_path is None:
        raise ValueError("MATSim config needs network.inputNetworkFile and plans.inputPlansFile.")
    for module, param in (("network", "timeVariantNetwork"), ("network", "changeEventsInputFile"),
                          ("households", "inputFile")):
        v = cfg.get(module, param)
        if v not in (None, "", "null", "false"):
            unsupported.append(f"{module}.{param}={v}")
    network = read_network_xml(network_path)
    attributes_path = (cfg.input_path("plans", "inputPersonAttributesFile")
                       if cfg.get("plans", "inputPersonAttributesFile") not in (None, "", "null")
                       else None)
    population = read_population_xml(plans_path, network, keep_routes=True,
                                     attributes_file=attributes_path,
                                     facilities=read_facilities(cfg, network))
    modes, unsupported_tp = teleported_modes(cfg)
    unsupported += unsupported_tp
    transit = None
    if cfg.get("transit", "useTransit") == "true":
        from mobslim.transit import TransitParams, read_transit

        passenger_modes = tuple((cfg.get("transit", "transitModes") or "pt").split(","))
        transit = read_transit(cfg.input_path("transit", "transitScheduleFile"),
                               cfg.input_path("transit", "vehiclesFile"), network,
                               TransitParams(passenger_modes=passenger_modes, vehicles="network",
                                             schedule_modes=deterministic_modes(cfg),
                                             walk=transit_walk(cfg)))
    pce, unsupported_pce = mode_pce(cfg)
    unsupported += unsupported_pce
    person_pce, person_speeds, unsupported_own = person_vehicles(cfg, population)
    unsupported += unsupported_own
    max_speeds, unsupported_speeds = mode_max_speeds(cfg)
    unsupported += unsupported_speeds
    max_speeds = {m: v for m, v in max_speeds.items() if m in network.modes}
    walk_mode, unsupported_walks = access_egress_mode(cfg, modes)
    unsupported += unsupported_walks
    sources, unsupported_tt = travel_time_sources(cfg)
    unsupported += unsupported_tt
    # MATSim routes only routing.networkModes (default car) on the network
    return Scenario(network, population, teleported_modes=modes, transit=transit,
                    network_routed_modes=network_modes(cfg), travel_time_sources=sources,
                    simulated_modes=simulated_modes(cfg), mode_pce=pce,
                    person_pce=person_pce, person_vehicle_speeds=person_speeds,
                    mode_max_speeds=max_speeds, access_egress_mode=walk_mode), unsupported


def deterministic_modes(cfg: "MatsimConfig") -> tuple:
    """The transit modes MATSim runs to the timetable ("deterministic" pt:
    SBB's ``SBBPt.deterministicServiceModes``, if its simulation is on)."""
    modes = cfg.get("SBBPt", "deterministicServiceModes") or ""
    return tuple(m.strip() for m in modes.split(",") if m.strip())


# -------------------------------------------------------------- controller


def controller_params(cfg: MatsimConfig):
    """``controller``, ``global``, ``scoring.learningRate`` and
    ``fractionOfIterationsToStartScoreMSA``, and ``travelTimeCalculator`` ->
    (``ControllerParams``, unsupported). Score averaging starts where
    MATSim's ``NewScoreAssignerImpl`` starts it: iteration
    ``int((last - first) * fraction + first)``, here counted from 0.

    ``outputDirectory`` is relative to the working directory, as in MATSim.
    """
    from mobslim.controller import ControllerParams

    unsupported: list[str] = []
    first = int(cfg.get("controller", "firstIteration", "0"))
    last = int(cfg.get("controller", "lastIteration", "10"))
    if first != 0:
        unsupported.append(f"controller.firstIteration={first} (iterations are numbered from 0)")
    kwargs = dict(
        iterations=last - first + 1,
        seed=int(cfg.get("global", "randomSeed", "4711")),
        learning_rate=float(cfg.get("scoring", "learningRate")
                            or cfg.get("planCalcScore", "learningRate") or "1.0"),
        output_dir=cfg.get("controller", "outputDirectory"),
        write_events_interval=int(cfg.get("controller", "writeEventsInterval", "10")),
    )
    fraction = (cfg.get("scoring", "fractionOfIterationsToStartScoreMSA")
                or cfg.get("planCalcScore", "fractionOfIterationsToStartScoreMSA"))
    if fraction not in (None, "", "null"):
        kwargs["score_msa_start"] = int((last - first) * float(fraction) + first) - first
    if (v := cfg.get("travelTimeCalculator", "traveltimeBinSize")) is not None:
        kwargs["travel_time_bin_size"] = float(parse_time(v)) if ":" in v else float(v)
    # MATSim's bins are uniform
    kwargs["travel_time_off_peak_bin_size"] = kwargs.get("travel_time_bin_size", 900.0)
    # activities to links as MATSim's XY2Links: nearest node, then its nearest car link
    from mobslim.activity_links import ActivityLinkParams
    kwargs["activity_links"] = ActivityLinkParams(rule="nearest_node")
    return ControllerParams(**kwargs), unsupported


def network_router_factory(cfg: MatsimConfig, params, modes, bound_factor=None):
    """MATSim's least-cost network routing: :func:`~mobslim.routing.default_router`
    minimising a :class:`~mobslim.routing.disutility.TravelDisutility` of
    time and distance, from the scoring parameters without a subpopulation
    (``params``, as MATSim takes them) for ``modes`` (the network's), with
    ``routing.routingRandomness`` (MATSim's default: 3) and the global seed.
    ``bound_factor=1`` bounds A* as MATSim does, giving its not-least-cost
    routes (off by default; see :mod:`mobslim.routing.disutility`)."""
    from functools import partial

    from mobslim.routing.compiled import default_router
    from mobslim.routing.disutility import TravelDisutility

    randomness = float(cfg.get("routing", "routingRandomness", "3.0"))
    seed = int(cfg.get("global", "randomSeed", "4711"))
    disutility = TravelDisutility.from_scoring(params, sorted(modes), randomness, seed, bound_factor)
    return partial(default_router, disutility=disutility)


def with_initial_end_times(scenario, plans_path, strategies):
    """``scenario`` with the plans file's ``initialEndTime`` activity
    attributes as its initial end times, if ``strategies`` mutate around
    them and the file has any (see ``read_initial_end_times``)."""
    from dataclasses import replace

    from mobslim.formats.matsim_plans import read_initial_end_times
    from mobslim.replanning.strategy import mutates_around_initial_end_times

    if (plans_path is None or not str(plans_path).endswith((".xml", ".xml.gz"))
            or not mutates_around_initial_end_times(strategies)):
        return scenario
    initial = read_initial_end_times(plans_path, scenario.population)
    return scenario if initial is None else replace(scenario, initial_end_times=initial)


def controller_kwargs(cfg: MatsimConfig) -> tuple[dict, list[str]]:
    """The whole config -> (keyword arguments for ``Controller``, unsupported).

    Keys: ``scenario``, ``mobsim``, ``scorer``, ``strategies``, ``params``.
    """
    from mobslim.scoring import CharyparNagelScorer

    scenario, u_scenario = read_scenario(cfg)
    sim, u_mobsim = mobsim(cfg)
    params, by_subpop, u_scoring = scoring_params_by_subpopulation(cfg)
    attrs = scenario.population.attributes
    subpops = attrs.column("subpopulation") if "subpopulation" in attrs else None
    manager, u_replanning = strategy_manager(cfg, subpopulations=subpops)
    scenario = with_initial_end_times(scenario, cfg.input_path("plans", "inputPlansFile"), manager)
    loop, u_controller = controller_params(cfg)
    scorer = CharyparNagelScorer(params, subpopulations=by_subpop)
    kwargs = dict(scenario=scenario, mobsim=sim, scorer=scorer,
                  strategies=manager, params=loop,
                  router_factory=network_router_factory(cfg, params, scenario.modes.routed_network_modes))
    return kwargs, u_scenario + u_mobsim + u_scoring + u_replanning + u_controller
