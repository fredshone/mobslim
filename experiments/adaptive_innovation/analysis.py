"""Judging runs against the reference, and freezing the adaptive settings.

    uv run python -m experiments.adaptive_innovation.analysis freeze
    uv run python -m experiments.adaptive_innovation.analysis report

``freeze`` (Phase 2, before any adaptive run): reads the reference and fast
runs, fixes the equivalence tolerances, checks the stability rule against
the reference's select-only end, picks the fast sweep's shortest equivalent
length, and from that run the adaptive share's target ratio and epsilon.
Writes ``results/frozen.json``. Refuses to overwrite it once adaptive runs
exist.

``report``: every finished run's verdict and iterations to result
(``results/report.json`` and a table on stdout).

Equivalence (PLAN.md section 5), on the final window (the last
``final_window`` iterations of a run, 10, averaged): mean executed score,
mode shares, and car link volumes compared with the reference seeds' mean
by GEH.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.adaptive_innovation.run import (
    FAST100_LENGTHS,
    FAST_LENGTHS,
    MODES,
    RESULTS,
    SEEDS,
    SELECT_TAIL,
)

EMA = 0.2  # AdaptiveShareParams.ema
FROZEN = RESULTS / "frozen.json"


@lru_cache(maxsize=None)
def metrics(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(RESULTS / run_id / "metrics.parquet")


@lru_cache(maxsize=None)
def summary(run_id: str) -> dict:
    return json.loads((RESULTS / run_id / "final_summary.json").read_text())


@lru_cache(maxsize=None)
def volumes(run_id: str) -> np.ndarray:
    return pd.read_parquet(RESULTS / run_id / "final_state.parquet")["volume_mean"].to_numpy()


def config(run_id: str) -> dict:
    return json.loads((RESULTS / run_id / "config.json").read_text())


def done(run_id: str) -> bool:
    return (RESULTS / run_id / "DONE").exists()


def geh(model: np.ndarray, count: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        g = np.sqrt(2 * (model - count) ** 2 / (model + count))
    return np.where((model + count) > 0, g, 0.0)


def final_values(run_id: str) -> dict:
    s = summary(run_id)
    return {"score": s["score_exec_mean_window"],
            **{f"share_{m}": s["mode_share_mean_window"][m] for m in MODES}}


def reference_ids() -> list[str]:
    return [f"reference_s{s}" for s in SEEDS if done(f"reference_s{s}")]


def tolerances(ref_ids) -> dict:
    vals = pd.DataFrame([final_values(r) for r in ref_ids])
    mean, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else vals.mean() * 0
    tol = {"score": max(3 * sd["score"], 0.005 * abs(mean["score"]))}
    for m in MODES:
        tol[f"share_{m}"] = max(3 * sd[f"share_{m}"], 0.01)
    vols = np.vstack([volumes(r) for r in ref_ids])
    return {"reference": ref_ids, "mean": mean.to_dict(), "sd": sd.to_dict(), "tol": tol,
            "geh_threshold": 5.0, "geh_share_min": 0.95,
            "reference_volumes": vols.mean(axis=0).tolist()}


def judge(run_id: str, frozen: dict) -> dict:
    v = final_values(run_id)
    mean, tol = frozen["mean"], frozen["tol"]
    checks = {k: bool(abs(v[k] - mean[k]) <= tol[k]) for k in tol}
    g = geh(volumes(run_id), np.asarray(frozen["reference_volumes"]))
    geh_share = float((g < frozen["geh_threshold"]).mean())
    checks["volumes"] = bool(geh_share >= frozen["geh_share_min"])
    return {"run": run_id, **v, "geh_share": geh_share,
            "diff": {k: v[k] - mean[k] for k in tol},
            "checks": checks, "equivalent": bool(all(checks.values()))}


def ema(x: np.ndarray, a: float = EMA) -> np.ndarray:
    out = np.empty(len(x))
    cur = np.nan
    for i, v in enumerate(x):
        if not np.isnan(v):
            cur = v if np.isnan(cur) else (1 - a) * cur + a * v
        out[i] = cur
    return out


# ------------------------------------------------------------------ freezing

def freeze(force: bool = False) -> dict:
    adaptive = [p.name for p in RESULTS.glob("a*_s*") if (p / "metrics.parquet").exists()]
    if FROZEN.exists() and adaptive and not force:
        raise SystemExit(f"{FROZEN} exists and adaptive runs exist ({adaptive[:3]}...): frozen.")
    refs = reference_ids()
    if not refs:
        raise SystemExit("no finished reference run")
    frozen = tolerances(refs)
    # how the reference seeds compare with each other (leave one out)
    loo = []
    for r in refs:
        others = [o for o in refs if o != r]
        if not others:
            continue
        ref_vol = np.vstack([volumes(o) for o in others]).mean(axis=0)
        loo.append(float((geh(volumes(r), ref_vol) < 5).mean()))
    frozen["reference_loo_geh_share"] = loo
    # the fast sweeps: as planned (innovation off for the last 5%) and fair
    # (off for the last SELECT_TAIL iterations, as MATSim default)
    for key, method, lengths in (("fast_sweep", "fast", FAST_LENGTHS),
                                 ("fast100_sweep", "fast100", FAST100_LENGTHS)):
        sweep = {}
        for n in lengths:
            ids = [f"{method}_L{n}_s{s}" for s in SEEDS]
            if all(done(i) for i in ids):
                verdicts = [judge(i, frozen) for i in ids]
                sweep[n] = {"equivalent_all": all(v["equivalent"] for v in verdicts),
                            "verdicts": verdicts}
        frozen[key] = {str(k): v for k, v in sweep.items()}
        frozen[f"{method}_best_length"] = next(
            (n for n in sorted(sweep) if sweep[n]["equivalent_all"]), None)
    frozen["fast_best_length"] = frozen["fast100_best_length"] or frozen["fast_best_length"]
    # target: gain/drift ratio at mid-run; epsilon: EMA gain at the last
    # innovating iteration. Basis: the shortest fast100 length equivalent for
    # every seed, else the reference itself (rule fixed before its results)
    best = frozen["fast100_best_length"]
    if best is not None:
        basis = [(f"fast100_L{best}_s{s}", best // 2, best - SELECT_TAIL - 1) for s in SEEDS]
        frozen["basis"] = f"fast100_L{best}"
    else:
        last = config(refs[0])["disable_innovation_at"] - 1
        basis = [(r, last // 2, last) for r in refs]
        frozen["basis"] = "reference"
    ratios, eps = [], []
    for r, mid, stop in basis:
        m = metrics(r)
        g, d = ema(m["gain_mean"].to_numpy()), ema(m["drift_abs_mean"].to_numpy())
        ratios.append(float(g[mid] / d[mid]))
        eps.append(float(g[stop]))
    frozen["target"] = float(np.mean(ratios))
    frozen["target_by_seed"] = ratios
    frozen["epsilon"] = float(np.mean(eps))
    frozen["epsilon_by_seed"] = eps
    # stability rule against the reference's select-only end
    frozen["stability_check_plan"] = stability_check(refs)
    frozen["stability"] = {"window": 20, "score_tol": 0.003, "share_tol": 0.01}
    frozen["stability_check"] = stability_check(refs, 20, 0.003, 0.01)
    FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    return frozen


def stability_check(refs, window=20, score_tol=0.001, share_tol=0.005) -> dict:
    """For each reference: does the rule hold over its last ``window``
    iterations, and how many select-only iterations did it take to first
    hold?"""
    out = {}
    for r in refs:
        m = metrics(r)
        sel = m[m["phase"] == "select"]
        holds_at = None
        for end in range(window, len(sel) + 1):
            w = sel.iloc[end - window:end]
            s = w["score_exec_mean"]
            ok = bool(s.max() - s.min() < score_tol * abs(s.mean()))
            ok &= all(w[f"mode_share_{x}"].max() - w[f"mode_share_{x}"].min() < share_tol for x in MODES)
            if ok:
                holds_at = end
                break
        last = sel.iloc[-window:]
        out[r] = {"select_iterations": int(len(sel)), "first_holds_after": holds_at,
                  "score_range_last": float(last["score_exec_mean"].max() - last["score_exec_mean"].min()),
                  "share_range_last": {x: float(last[f"mode_share_{x}"].max() - last[f"mode_share_{x}"].min())
                                       for x in MODES}}
    return out


# ------------------------------------------------------------------- report

def report() -> dict:
    frozen = json.loads(FROZEN.read_text())
    rows = []
    for p in sorted(RESULTS.iterdir()):
        if not p.is_dir() or not done(p.name) or "_g" in p.name:
            continue  # grid runs are demos, not judged against Sioux Falls
        v = judge(p.name, frozen)
        c = config(p.name)
        m = metrics(p.name)
        v.update({"iterations": int(len(m)), "stopped_at": c.get("stopped_at"),
                  "wall_s": c.get("wall_s"), "method": c.get("method")})
        rows.append(v)
    out = {"runs": rows}
    (RESULTS / "report.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    frame = pd.DataFrame([{k: r[k] for k in ("run", "iterations", "score", "share_car", "share_pt",
                                             "share_walk", "geh_share", "equivalent")} for r in rows])
    print(frame.round(4).to_string(index=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "report"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        f = freeze(args.force)
        show = {k: v for k, v in f.items() if k not in ("reference_volumes", "fast_sweep", "fast100_sweep")}
        print(json.dumps(show, indent=1))
        for n, s in list(f["fast_sweep"].items()) + list(f["fast100_sweep"].items()):
            print(n, s["equivalent_all"], [(v["run"], round(v["score"], 4), {k: round(x, 4) for k, x in v["diff"].items()},
                                            round(v["geh_share"], 3), v["equivalent"]) for v in s["verdicts"]])
    else:
        report()


if __name__ == "__main__":
    main()
