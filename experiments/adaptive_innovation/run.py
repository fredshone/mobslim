"""Adaptive innovation experiments: one run, or a resumable batch of runs.

    uv run python -m experiments.adaptive_innovation.run one <run_id>
    uv run python -m experiments.adaptive_innovation.run batch <group>... [--parallel N]
    uv run python -m experiments.adaptive_innovation.run list <group>...

A run id names its method, length and seed: ``reference_s1``,
``fast_L300_s2``, ``ashare_s1``, ``aagent_s1``, ``aagent-k0_s1`` (see
:func:`parse_run_id`). Each run writes ``results/<run_id>/`` (see PLAN.md
section 7) and ``DONE`` last; ``batch`` skips runs that have ``DONE`` and
runs the rest as separate OS processes (Windows: spawn, so no process pool),
``--parallel`` at a time. Groups: ``reference``, ``fast``, ``ashare``,
``aagent``, ``ablation`` and ``grid-*`` (the small grid scenarios).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROOT = HERE.parent.parent

SEEDS = (1, 2, 3)
FAST_LENGTHS = (100, 200, 300, 600, 1000)
# the fair sweep: innovation off for the last SELECT_TAIL iterations, as in
# MATSim default (whose last 99 are select-only); see PROGRESS.md
FAST100_LENGTHS = (200, 300, 600, 1000, 2000)
SELECT_TAIL = 100
REFERENCE_ITERATIONS = 3000
ADAPTIVE_MAX = 1000
FAST_WEIGHTS = (0.7, 0.1, 0.1, 0.1)  # select, reroute, mode, time
MODES = ("car", "pt", "walk")

GROUPS = {
    "reference": [f"reference_s{s}" for s in SEEDS],
    "fast": [f"fast_L{n}_s{s}" for n in FAST_LENGTHS for s in SEEDS],
    "fast100": [f"fast100_L{n}_s{s}" for n in FAST100_LENGTHS[::-1] for s in SEEDS],
    "ashare": [f"ashare_s{s}" for s in SEEDS],
    "aagent": [f"aagent_s{s}" for s in SEEDS],
    "ablation": [f"aagent-k0_s{s}" for s in SEEDS],
    "v2": [f"{m}_s{s}" for m in ("ashare2", "aagent2", "aagent2-w1") for s in SEEDS],
    "refshort": [f"refshort_L{n}_s{s}" for n in (2000, 1500, 1000, 500) for s in SEEDS],
}


def parse_run_id(run_id: str) -> dict:
    """``method[-variant][_L<length>][_g<grid>]_s<seed>`` -> its parts."""
    parts = run_id.split("_")
    out = {"run_id": run_id, "method": parts[0], "length": None, "seed": None, "scenario": "siouxfalls"}
    for p in parts[1:]:
        if p.startswith("L"):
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
    """The Sioux Falls config's strategies, as MATSim builds them."""
    from mobslim.config.matsim import strategy_manager

    manager, unsupported = strategy_manager(cfg)
    if unsupported:
        raise RuntimeError(f"unsupported replanning params: {unsupported}")
    return manager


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
    from mobslim import Controller, ControllerParams, HermesSim, HermesSimParams
    from mobslim.replanning.innovation import InnovationStatsListener

    method, seed = spec["method"], spec["seed"]
    if spec["scenario"] != "siouxfalls":
        from experiments.adaptive_innovation import grids

        return grids.build(spec, out)
    cfg = siouxfalls_config()
    base = published_strategies(cfg)
    policy = None
    config = {"scenario": "siouxfalls", "mobsim": "HermesSim (defaults: stuck 10 s, no end time)"}
    if method in ("reference", "refshort"):
        iterations = spec["length"] or REFERENCE_ITERATIONS
        manager = base if iterations == REFERENCE_ITERATIONS else strategies_with_weights(
            base, [w for w, _ in base.strategies], iterations - SELECT_TAIL)
        config["weights"] = [w for w, _ in manager.strategies]
    elif method in ("fast", "fast100"):
        iterations = spec["length"]
        disable = iterations - (SELECT_TAIL if method == "fast100" else math.ceil(0.05 * iterations))
        manager = strategies_with_weights(base, FAST_WEIGHTS, disable)
        config["weights"] = list(FAST_WEIGHTS)
    elif method.split("-")[0].rstrip("2") in ("ashare", "aagent"):
        from experiments.adaptive_innovation.adaptive_runs import adaptive_policy

        iterations = spec["length"] or ADAPTIVE_MAX
        manager_base = strategies_with_weights(base, FAST_WEIGHTS, None)
        policy, manager = adaptive_policy(method, manager_base, seed)
        config["policy"] = policy.describe()
    else:
        raise ValueError(f"unknown method {method!r}")
    config.update({"method": method, "iterations_max": iterations, "seed": seed,
                   "disable_innovation_at": getattr(manager, "disable_innovation_at", None),
                   "max_plans": base.max_plans})
    stats = InnovationStatsListener(out, MODES, policy=policy)
    listeners = [stats] + ([policy] if policy is not None else [])
    controller = Controller.from_matsim_config(
        cfg, mobsim=HermesSim(HermesSimParams()), strategies=manager,
        params=ControllerParams(iterations=iterations, seed=seed), listeners=listeners)
    return controller, policy, config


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

def expand(groups) -> list[str]:
    ids = []
    for g in groups:
        ids += GROUPS.get(g, [g])  # a group name, or a run id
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
    args = ap.parse_args(argv)
    if args.cmd == "one":
        run_one(args.run_id)
    elif args.cmd == "batch":
        run_batch(expand(args.groups), args.parallel)
    else:
        for r in expand(args.groups):
            print(r, "DONE" if (RESULTS / r / "DONE").exists() else "")


if __name__ == "__main__":
    main()
