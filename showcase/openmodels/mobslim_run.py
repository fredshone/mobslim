"""MobSlim's side: each model's whole loop with HermesSim on one strand.

Inputs (``showcase/output/openmodels/<model>/input/``) come from the
preparations, with what each model's Java runner adds in code
(``showcase/open_berlin.py``, ``open_kelheim.py`` with ``java=True``;
``open_lausitz.py``): its strategies per subpopulation, its replanning
annealer, kinematic waves, its scoring. The run adds what the config can't
say, as the Java runners do: the income-dependent marginal utility of money
(all three), the pt fares (Kelheim, Lausitz) and the travel time bindings
(Berlin: ride at car's times, freight at truck's, bike at its free-flow
times; Lausitz: ride at car's).

Variants:

* ``matsim``: MATSim's schedule: the config's strategies, annealer and
  innovation stop, and its number of iterations (Kelheim 1,001, the others
  501), so that both sides do the same thing;
* ``adaptive``: MobSlim's adaptive innovation
  (:class:`~mobslim.replanning.adaptive.AdaptiveShare`, its default
  parameters) for persons, with the same innovative strategies;
  freight and commercial traffic keep their own sets; the run ends when the
  policy has settled (at most the config's iterations).

The mobsim is HermesSim with the config's qsim parameters (capacity
factors, stuck time, end time, link and traffic dynamics), no weaving, one
strand. Car and freight route with A* bounded as MATSim's is
(``bound_factor=1``), so the routes are MATSim's rather than least-cost. Each run is a fresh process under ``/usr/bin/time`` (peak memory);
the replanning is MobSlim's vectorised runner. Written to
``showcase/output/openmodels/<model>/mobslim-<variant>/``: ``iterations.csv``
(per iteration: wall clock, scores, mode shares, innovation share),
``persons.parquet`` (the last iteration: each agent's executed score,
subpopulation), MATSim events every ``writeEventsInterval`` iterations and
the last, and ``run.json``.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from showcase.openmodels import MODELS, OUT, ROOT

PERF = ROOT / "showcase" / "output" / "perf"
VARIANTS = ("matsim", "adaptive")


def inputs(name: str) -> Path:
    """The model's MobSlim config, prepared once."""
    d = OUT / name / "input"
    cfg = d / "config.xml"
    if cfg.exists():
        return cfg
    if name == "open-berlin-1pct":
        from showcase import open_berlin
        return open_berlin.prepare(PERF, "1pct-initial", d, java=True)
    if name == "open-kelheim-25pct":
        from showcase import open_kelheim
        return open_kelheim.prepare(PERF, "25pct", d, java=True)
    if name == "open-lausitz-1pct":
        from showcase import open_lausitz
        return open_lausitz.prepare(PERF, "1pct", d)
    raise KeyError(name)


def scorer(name: str, cfg):
    from experiments.adaptive_innovation.run import income_scorer, kelheim_fares

    if name.startswith("open-kelheim"):
        return income_scorer(cfg, kelheim_fares())
    if name.startswith("open-lausitz"):
        from showcase import open_lausitz
        return income_scorer(cfg, open_lausitz.fares(PERF))
    return income_scorer(cfg)


def bind_travel_times(name: str, controller) -> None:
    """The Java runners' travel time bindings."""
    from dataclasses import replace

    sc = controller.scenario
    sources = dict(sc.travel_time_sources or {})
    if name.startswith("open-berlin"):
        from experiments.adaptive_innovation.run import (
            BERLIN_FREE_SPEED_ROUTED,
            BERLIN_TRAVEL_TIME_BINDINGS,
        )

        sources.update({m: s for m, s in BERLIN_TRAVEL_TIME_BINDINGS.items() if s in sources})
        controller.scenario = replace(sc, free_speed_routed_modes=BERLIN_FREE_SPEED_ROUTED,
                                      travel_time_sources=sources)
    elif name.startswith("open-lausitz"):
        sources["ride"] = "car"  # LausitzScenario: addTravelTimeBinding(ride).to(networkTravelTime())
        controller.scenario = replace(sc, travel_time_sources=sources)


from mobslim.listeners import ControllerListener  # noqa: E402


class Recorder(ControllerListener):
    """Per iteration: wall clock (from the iteration's start to its end,
    replanning, mobsim and scoring included; replanning and the mobsim also
    alone), scores (also the mean executed
    score per subpopulation, ``score_<subpopulation>``), mode shares, the
    persons' innovation share; the last iteration's executed scores."""

    def __init__(self, out: Path, strategies, policy=None):
        self.out, self.strategies, self.policy = out, strategies, policy
        self.rows: list[dict] = []
        self.t0 = None
        self.last_scores = None
        self.start = time.perf_counter()

    def on_iteration_start(self, state):
        self.t0 = self.t_replanned = time.perf_counter()

    def on_after_replanning(self, state):
        self.t_replanned = time.perf_counter()

    def on_before_mobsim(self, state):
        self.t_mobsim = time.perf_counter()

    def on_after_mobsim(self, state):
        self.mobsim_s = time.perf_counter() - self.t_mobsim

    def on_scored(self, state, scores):
        import numpy as np

        # kept every iteration: an adaptive run's last is known only at its end
        self.last_scores = scores
        # the mean executed score per subpopulation (as MATSim's scorestats_<subpopulation>)
        attrs = state.scenario.population.attributes
        self.sub_scores = {}
        if "subpopulation" in attrs:
            sub = attrs.column("subpopulation").astype(str)
            scores = np.asarray(scores, dtype=float)
            for name in np.unique(sub).tolist():
                self.sub_scores[f"score_{name}"] = float(np.nanmean(scores[sub == name]))

    def on_iteration_end(self, state):
        t = time.perf_counter()
        m = dict(state.metrics)
        legs = {k[:-5]: v for k, v in m.items() if k.endswith("_legs")}
        total = sum(legs.values()) or 1
        row = {"iteration": state.iteration, "wall_s": t - self.t0, "elapsed_s": t - self.start,
               # as MATSim's stopwatch: replanning, and the mobsim (with its events, if written)
               "replanning_s": self.t_replanned - self.t0, "mobsim_s": self.mobsim_s,
               **{k: v for k, v in m.items() if not isinstance(v, (list, dict))},
               **{f"share_{k}": v / total for k, v in legs.items()},
               **getattr(self, "sub_scores", {})}
        if self.policy is not None:
            row["innovation_share"] = float(self.policy.share)
        else:
            person = _person_manager(self.strategies)
            row["innovation_share"] = person.innovation_share(state.iteration) if state.iteration else 0.0
        self.rows.append(row)
        if state.iteration % 10 == 0 or state.is_last or state.stop:
            self._write()
        if state.is_last or state.stop:
            self._persons(state)

    def _write(self):
        import pandas as pd

        pd.DataFrame(self.rows).to_csv(self.out / "iterations.csv", index=False)

    def _persons(self, state):
        import numpy as np
        import pandas as pd

        pop = state.scenario.population
        attrs = pop.attributes
        sub = attrs.column("subpopulation") if "subpopulation" in attrs else np.full(len(pop), None)
        sel = pop.scores[np.arange(len(pop)), pop.selected.astype(np.int64)]
        pd.DataFrame({"person": [str(i) for i in pop.ids], "subpopulation": sub.astype(str),
                      "executed": np.asarray(self.last_scores, dtype=float) if self.last_scores is not None
                      else np.nan, "selected_score": sel}).to_parquet(self.out / "persons.parquet")


def _person_manager(strategies):
    names = getattr(strategies, "names", None)
    return strategies.managers[names.index("person")] if names else strategies


def child(name: str, variant: str, iterations: int | None) -> None:
    """One run, in this process."""
    import logging

    from mobslim import Controller, HermesSim, HermesSimParams
    from mobslim.config.matsim import (
        MatsimConfig,
        mobsim_params,
        network_router_factory,
        scoring_params_by_subpopulation,
    )

    logging.basicConfig(level=logging.WARNING)
    tag = "" if iterations is None else f"-it{iterations}"
    out = OUT / name / f"mobslim-{variant}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = MatsimConfig.load(inputs(name))
    if iterations is not None:
        cfg.set("controller", "lastIteration", iterations)
    cfg.set("controller", "outputDirectory", str(out))
    qsim = mobsim_params(cfg)[0]
    mobsim = HermesSim(HermesSimParams(**{k: qsim[k] for k in (
        "flow_capacity_factor", "storage_capacity_factor", "stuck_time", "end_time", "link_dynamics",
        "traffic_dynamics") if k in qsim}))
    t_load = time.perf_counter()
    # A* bounded as MATSim's is (distance factor 1, SpeedyALT's
    # getLinkMinimumTravelDisutility), so routes are MATSim's not-least-cost
    # ones: on Open Lausitz its iteration-0 car routes take 30% longer at free
    # speed than least-cost ones, and load the minor roads that jam
    scoring = scoring_params_by_subpopulation(cfg)[0]
    routers = network_router_factory(cfg, scoring, scoring.modes, bound_factor=1.0)
    controller = Controller.from_matsim_config(cfg, mobsim=mobsim, scorer=scorer(name, cfg),
                                               router_factory=routers, strict=True)
    bind_travel_times(name, controller)
    load_s = time.perf_counter() - t_load
    policy = None
    if variant == "adaptive":
        from mobslim.replanning.adaptive import (
            AdaptiveShare,
            AdaptiveShareParams,
        )
        from mobslim.replanning.innovation import InnovationStatsListener

        sets = controller.strategies
        policy = AdaptiveShare(_person_manager(sets),
                               AdaptiveShareParams(max_iterations=controller.params.iterations))
        if getattr(sets, "names", None):
            policy.use_sets(sets, "person")
        controller.strategies = policy
        controller.listeners += [policy, InnovationStatsListener(out, ("car", "pt", "walk", "bike", "ride"),
                                                                 policy=policy)]
    recorder = Recorder(out, controller.strategies, policy)
    controller.listeners.append(recorder)
    t = time.perf_counter()
    result = controller.run()
    loop_s = time.perf_counter() - t
    final = final_day(controller, result, out, recorder.last_scores)
    (out / "child.json").write_text(json.dumps({
        "load_s": load_s, "loop_s": loop_s, "iterations": len(recorder.rows), **final,
        "policy": policy.describe() if policy is not None and hasattr(policy, "describe") else None,
    }, indent=2, default=str))


def final_day(controller, result, out: Path, last_scores) -> dict:
    """The last iteration's day again, with its events, into
    ``final-day/events.xml.gz`` (after the timed loop). An adaptive run stops
    when its policy has settled, known only at the end of that iteration, so
    the controller wrote no events for it; the final selected plans are the
    ones that iteration executed, and HermesSim is deterministic, so this is
    the same day: checked by scoring it (``final_day_same``)."""
    import numpy as np

    from mobslim.events import EventsManager, EventsXMLWriter
    from mobslim.scoring import score_all

    sc = result.scenario
    d = out / "final-day"
    d.mkdir(exist_ok=True)
    events = EventsManager([EventsXMLWriter(d / "events.xml.gz", sc.network, sc.population, sc.transit)])
    t = time.perf_counter()
    trajectories = controller.mobsim.run(sc, events)
    controller._money_events(events, trajectories, sc)
    events.finish()
    seconds = time.perf_counter() - t
    scores = np.asarray(score_all(controller.scorer, trajectories, sc.population.attributes), dtype=float)
    same = last_scores is not None and bool(np.allclose(scores, np.asarray(last_scores, dtype=float),
                                                        atol=1e-9, equal_nan=True))
    return {"final_day_s": seconds, "final_day_score": float(np.nanmean(scores)), "final_day_same": same}


def run(name: str, variant: str, iterations: int | None = None, force: bool = False) -> Path:
    """``name`` with ``variant`` in a fresh process; its output directory."""
    tag = "" if iterations is None else f"-it{iterations}"
    out = OUT / name / f"mobslim-{variant}{tag}"
    done = out / "run.json"
    if done.exists() and not force:
        print(f"{name}: MobSlim {variant} done ({out})")
        return out
    inputs(name)  # prepared outside the timed process
    out.mkdir(parents=True, exist_ok=True)
    log, rss = out.parent / f"mobslim-{variant}{tag}.log", out.parent / f"mobslim-{variant}{tag}.rss"
    cmd = [sys.executable, "-m", "showcase.openmodels.mobslim_run", "--child", name, variant]
    if iterations is not None:
        cmd += ["--iterations", str(iterations)]
    print(f"{name}: running MobSlim {variant} -> {out} (log {log})", flush=True)
    t0 = time.perf_counter()
    with open(log, "w") as f:
        proc = subprocess.run(["/usr/bin/time", "-f", "%M", "-o", str(rss), *cmd], cwd=ROOT,
                              stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{name}: MobSlim exited {proc.returncode}; see {log}")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    done.write_text(json.dumps({
        "model": name, "variant": variant, "commit": commit, "command": cmd, "process_wall_s": wall,
        "peak_rss_kb": int(rss.read_text().split()[-1]) if rss.exists() else None,
        **json.loads((out / "child.json").read_text()),
        "machine": {"cpus": os.cpu_count(), "platform": platform.platform()},
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    return out


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m showcase.openmodels.mobslim_run")
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--variant", action="append", choices=VARIANTS)
    ap.add_argument("--iterations", type=int, help="a short check (default: the model's own)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--child", nargs=2, metavar=("MODEL", "VARIANT"), help=argparse.SUPPRESS)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args(argv)
    if args.child:
        child(*args.child, args.iterations)
        return
    for name in args.models:
        if args.prepare_only:
            print(inputs(name))
            continue
        for variant in args.variant or VARIANTS:
            run(name, variant, args.iterations, args.force)


if __name__ == "__main__":
    main(sys.argv[1:])
