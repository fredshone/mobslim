"""MATSim's side: each model's own Java runner, with its defaults.

A model's repository (``matsim-scenarios/<repo>`` on GitHub, at the release
tag) is cloned into ``$MATSIM_SCENARIOS`` (default
``~/projects/matsim-scenarios/<repo>-<tag>``) and built with ``mvn package``
(``ensure_jar``). :func:`run` then runs the runner's ``run`` command, from
the repository (the runners read their configs from ``input/``), with:

* the sample option (``--1pct``, ``--25pct``), which sets the capacity
  factors as the model does;
* the **initial** plans (``--config:plans.inputPlansFile``) instead of the
  calibrated ones the default configs load (Berlin's ``10pct.plans``);
* ``scoring.writeExperiencedPlans=true`` (written output only: the last
  iteration's executed scores, to compare with MobSlim's);
* ``--post-processing disabled``: the analyses after the run (SimWrapper
  dashboards), which are not part of the simulation;
* nothing else: iterations, threads, mobsim (QSim with kinematic waves),
  replanning (with the annealer) and scoring are the model's.

Inputs are read from VSP's SVN, as the runners do: their download is part
of the process's wall clock but not of the iterations (``stopwatch.csv``).
Each run is wrapped in ``/usr/bin/time`` for its peak memory. Runs go one
at a time, with nothing else heavy on the machine.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from showcase.openmodels import MODELS, OUT, Model

SCENARIOS = Path(os.environ.get("MATSIM_SCENARIOS", Path.home() / "projects" / "matsim-scenarios"))


def repo_dir(model: Model) -> Path:
    return SCENARIOS / f"{model.repo.removeprefix('matsim-')}-{model.tag}"


def ensure_jar(model: Model) -> Path:
    """The model's runnable jar, cloned and built if it isn't there."""
    d = repo_dir(model)
    if not d.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", model.tag,
                        f"https://github.com/matsim-scenarios/{model.repo}.git", str(d)], check=True)
    jars = _jars(d)
    if not jars:
        subprocess.run(["mvn", "-q", "-B", "package", "-DskipTests"], cwd=d, check=True)
        jars = _jars(d)
    if not jars:
        raise RuntimeError(f"no jar after building {d}")
    return jars[0]


def _jars(d: Path) -> list[Path]:
    found = sorted(d.glob("*.jar")) + sorted((d / "target").glob("*.jar"))
    return [j for j in found if not j.name.startswith("original-") and "-sources" not in j.name
            and "-tests" not in j.name]


def command(model: Model, out: Path, jar: Path, iterations: int | None = None) -> list[str]:
    cmd = ["java", f"-Xmx{model.xmx}", "-cp", str(jar), model.main_class, "run", f"--{model.sample}",
           "--output", str(out), "--post-processing", "disabled", *model.args,
           f"--config:plans.inputPlansFile={model.plans}",
           "--config:scoring.writeExperiencedPlans=true"]
    cmd += [f"--config:{k}={v}" for k, v in model.overrides.items()]
    if iterations is not None:  # a short check only; the showcase runs the model's default
        cmd += ["--iterations", str(iterations)]
    return cmd


def run(name: str, iterations: int | None = None, force: bool = False) -> Path:
    """Run ``name`` (a key of :data:`MODELS`); its output directory."""
    model = MODELS[name]
    tag = "" if iterations is None else f"-it{iterations}"
    out = OUT / name / f"matsim{tag}"
    done = out / "run.json"
    if done.exists() and not force:
        print(f"{name}: MATSim done ({out})")
        return out
    jar = ensure_jar(model)
    if out.exists():
        import shutil

        shutil.rmtree(out)  # the runners refuse an existing output directory
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = command(model, out, jar, iterations)
    log = out.parent / f"matsim{tag}.log"
    rss = out.parent / f"matsim{tag}.rss"
    print(f"{name}: running MATSim -> {out} (log {log})", flush=True)
    t0 = time.perf_counter()
    with open(log, "w") as f:
        proc = subprocess.run(["/usr/bin/time", "-f", "%M", "-o", str(rss), *cmd], cwd=repo_dir(model),
                              stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{name}: MATSim exited {proc.returncode}; see {log}")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir(model),
                            capture_output=True, text=True).stdout.strip()
    done.write_text(json.dumps({
        "model": name, "repo": model.repo, "tag": model.tag, "commit": commit, "jar": jar.name,
        "command": cmd, "process_wall_s": wall,
        "peak_rss_kb": int(rss.read_text().split()[-1]) if rss.exists() else None,
        "machine": {"cpus": os.cpu_count(), "platform": platform.platform()},
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    return out


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m showcase.openmodels.matsim")
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--iterations", type=int, help="a short check (default: the model's own)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args(argv)
    for name in args.models:
        if args.build_only:
            print(name, ensure_jar(MODELS[name]))
        else:
            run(name, args.iterations, args.force)


if __name__ == "__main__":
    main(sys.argv[1:])
