"""Judging runs against the reference, and freezing the adaptive settings.

    uv run python -m experiments.adaptive_innovation.analysis freeze
    uv run python -m experiments.adaptive_innovation.analysis report

``freeze`` (Phase 2, before any adaptive run): reads the reference and fast
runs, fixes the equivalence tolerances, checks the stability rule against
the reference's select-only end, picks the fast sweep's shortest equivalent
length, and from that run the adaptive share's target ratio and epsilon.
Writes ``results/frozen.json``. Refuses to overwrite it once adaptive runs
exist.

``report``: every finished run's distances from the baseline's limit
(see :func:`limits`) and the frozen pass/fail verdict against the old
reference, kept for the record; ``results/report.json`` and a table on
stdout.

Equivalence (PLAN.md section 5), on the final window (the last
``final_window`` iterations of a run, 10, averaged): mean executed score,
mode shares, and car link volumes compared with the reference seeds' mean
by GEH.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.adaptive_innovation.run import (
    BASELINE_LENGTHS,
    BASELINE_NW_LENGTHS,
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
    trips = s.get("trip_mean_window") or {}  # runs before v4 did not record trips
    m = metrics(run_id).tail(s.get("window", 10))  # car and pt trips: from the same window
    by_mode = {f"trip_time_{x}": float(m[f"trip_time_{x}"].mean()) if f"trip_time_{x}" in m else float("nan")
               for x in ("car", "pt")}
    return {"score": s["score_exec_mean_window"],
            **{f"share_{m}": s["mode_share_mean_window"][m] for m in MODES},
            "trip_time": trips.get("trip_time_mean", float("nan")),
            "trip_dist": trips.get("trip_dist_mean", float("nan")), **by_mode}


def reference_ids() -> list[str]:
    """MATSim's Sioux Falls config as is (4% innovation for 2,900 of 3,000
    iterations): the old baseline, and the basis of ``frozen.json``."""
    return [f"reference_s{s}" for s in SEEDS if done(f"reference_s{s}")]


def baseline_runs(load: bool = False) -> list[tuple[int, str]]:
    """``(annealing length, run id)`` of every finished baseline run: 4%
    innovation annealed linearly to 0 over 500 to 8,000 iterations, then 100
    select-only, as MATSim would run it (everyone loading the network,
    ``_nw``). ``load``: the runs with the best plans' load instead (1,000 to
    8,000; the 3,000 one, ``baseline_s<n>``, is left out: it was run with an
    earlier select-only end)."""
    out = []
    for n in sorted(BASELINE_LENGTHS if load else BASELINE_NW_LENGTHS):
        for s in SEEDS:
            r = f"baseline_L{n + SELECT_TAIL}{'' if load else '_nw'}_s{s}"
            if done(r):
                out.append((n, r))
    return out


C_GRID = np.linspace(0.1, 4.0, 391)  # the exponent's range
# no steady trend with the annealing length (without the load: up to 2,000,
# then down; with it: still shortening at 8,000), so no limit can be fitted:
# measured against the longest runs instead
NO_LIMIT = ("trip_time", "trip_time_car", "trip_time_pt")


def _fit(n, y):
    """Least squares ``y = y_inf + b * (n / 1000)^-c``: ``c`` on a grid,
    ``y_inf`` and ``b`` linear given it. ``(y_inf, b, c)``."""
    x = (n / 1000.0)[None, :] ** -C_GRID[:, None]  # (grid, points)
    xm, ym = x.mean(axis=1, keepdims=True), y.mean()
    b = ((x - xm) * (y - ym)).sum(axis=1) / np.maximum(((x - xm) ** 2).sum(axis=1), 1e-300)
    a = ym - b * xm[:, 0]
    sse = (((a[:, None] + b[:, None] * x) - y) ** 2).sum(axis=1)
    k = int(np.argmin(sse))
    return float(a[k]), float(b[k]), float(C_GRID[k])


def fit_asymptote(n, y, boot=500, seed=0):
    """``y = y_inf + b * n^-c`` fitted to every seed: ``(y_inf, b, c, se of
    y_inf)``, or ``None`` with fewer than 3 distinct lengths. ``se``: the
    spread of ``y_inf`` over ``boot`` refits to the seeds resampled within
    each length (``c`` refitted each time)."""
    n, y = np.asarray(n, dtype=float), np.asarray(y, dtype=float)
    lengths = np.unique(n)
    if len(lengths) < 3:
        return None
    y_inf, b, c = _fit(n, y)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(n == m) for m in lengths]
    draws = []
    for _ in range(boot):
        rows = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(_fit(n[rows], y[rows])[0])
    return y_inf, b, c, float(np.std(draws, ddof=1))


@lru_cache(maxsize=None)
def limits(load: bool = False) -> dict:
    """What every run is measured against: per final measure, the limit the
    baseline approaches as its annealing length grows (``y_inf`` of
    :func:`fit_asymptote` over every baseline length and seed;
    ``basis="limit"``, ``se`` its bootstrap standard error). For trip
    durations (``NO_LIMIT``), and where the curvature isn't identified (``c`` at the bottom of its range: still
    falling as fast as a log, no limit in sight) the longest baseline's
    mean instead (``basis="longest"``, ``se`` half its seeds' range).
    Also ``volumes``: the longest baseline's mean link volumes. ``load``:
    of the baseline with the best plans' load instead (see
    :func:`baseline_runs`)."""
    runs = baseline_runs(load)
    n = np.array([length for length, _ in runs], dtype=float)
    vals = pd.DataFrame([final_values(r) for _, r in runs])
    longest = n == n.max()
    out = {}
    for key in vals.columns:
        y = vals[key].to_numpy(dtype=float)
        fit = fit_asymptote(n, y) if np.isfinite(y).all() and key not in NO_LIMIT else None
        if fit is not None and fit[2] > C_GRID[0]:
            out[key] = {"value": fit[0], "se": fit[3], "basis": "limit", "b": fit[1], "c": fit[2]}
        else:
            top = y[longest]
            out[key] = {"value": float(np.mean(top)), "se": float(np.ptp(top)) / 2, "basis": "longest",
                        "length": int(n.max())}
    out["volumes"] = np.vstack([volumes(r) for (length, r) in runs if length == n.max()]).mean(axis=0)
    return out


def baseline_equivalent(score: float, load: bool = False) -> float:
    """The iterations the baseline needs, on its fitted curve
    (:func:`limits`), to end at ``score``: ``N = 1000 (gap / b)^(-1/c)``
    for a gap ``score - limit`` below the limit, plus the select-only tail;
    infinite at or above the limit. ``load``: on the curve of the baseline
    with the best plans' load."""
    lim = limits(load)["score"]
    gap = score - lim["value"]
    if gap >= 0:
        return float("inf")
    return 1000.0 * (gap / lim["b"]) ** (-1.0 / lim["c"]) + SELECT_TAIL


def tolerances(ref_ids) -> dict:
    vals = pd.DataFrame([final_values(r) for r in ref_ids])
    vals = vals.drop(columns=["trip_time", "trip_dist", "trip_time_car", "trip_time_pt"])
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


def distances(run_id: str, frozen: dict) -> dict:
    """How far a run's final state is from the baseline's limit (see
    :func:`limits`): score and mode-share differences (run - limit), mean
    trip duration and distance (relative: run / limit - 1), and link
    volumes by GEH against the longest baseline's."""
    lim = limits()
    mean = {k: v["value"] for k, v in lim.items() if k != "volumes"}
    ref_vol = lim["volumes"]
    v = final_values(run_id)
    vol = volumes(run_id)
    g = geh(vol, ref_vol)
    return {"d_score": v["score"] - mean["score"],
            **{f"d_share_{m}": v[f"share_{m}"] - mean[f"share_{m}"] for m in MODES},
            "geh_share": float((g < frozen["geh_threshold"]).mean()),
            "geh_mean": float(g.mean()),
            "d_trip_time": v["trip_time"] / mean["trip_time"] - 1,  # relative
            "d_trip_dist": v["trip_dist"] / mean["trip_dist"] - 1,
            "d_trip_time_car": v["trip_time_car"] / mean["trip_time_car"] - 1,
            "d_trip_time_pt": v["trip_time_pt"] / mean["trip_time_pt"] - 1,
            "vol_rmse_rel": float(np.sqrt(np.mean((vol - ref_vol) ** 2)) / max(ref_vol.mean(), 1e-9))}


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
        v.update(distances(p.name, frozen))
        c = config(p.name)
        m = metrics(p.name)
        v.update({"iterations": int(len(m)), "stopped_at": c.get("stopped_at"),
                  "wall_s": c.get("wall_s"), "method": c.get("method")})
        rows.append(v)
    out = {"runs": rows}
    (RESULTS / "report.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    frame = pd.DataFrame([{k: r[k] for k in ("run", "iterations", "score", "share_car", "share_pt",
                                             "share_walk", "trip_time", "trip_dist", "d_score",
                                             "d_trip_time")} for r in rows])
    print(frame.round(4).to_string(index=False))
    return out


def compare(methods, length: int = 1500) -> pd.DataFrame:
    """Per method (``<method>_L<length>_s<seed>`` over ``SEEDS``, the
    finished ones): iterations (min-max), the last innovating iteration,
    the score below the baseline's limit, the iterations the baseline needs
    for it (and the share saved), without and with the best plans' load,
    the car share's difference from its limit (points), mean trip and car
    trip duration against the limit (relative), and summed iteration time
    (minutes; runs share the machine, so indicative)."""
    lim = limits()
    rows = []
    for method in methods:
        runs = [f"{method}_L{length}_s{s}" for s in SEEDS if done(f"{method}_L{length}_s{s}")]
        if not runs:
            continue
        vals = []
        for r in runs:
            m, v = metrics(r), final_values(r)
            innovating = m[m["share"] > 0]
            vals.append({"iterations": len(m), "stop": int(innovating["iteration"].max()),
                         "score": v["score"], "car": v["share_car"], "trip": v["trip_time"],
                         "car_trip": v["trip_time_car"], "minutes": m["iteration_s"].sum() / 60})
        f = pd.DataFrame(vals)
        score = f["score"].mean()
        need, need_load = baseline_equivalent(score), baseline_equivalent(score, load=True)
        its = f["iterations"].mean()
        rows.append({"method": method, "seeds": len(runs), "iterations": round(its),
                     "range": f"{f['iterations'].min()}-{f['iterations'].max()}",
                     "stop": f"{f['stop'].min()}-{f['stop'].max()}",
                     "below": round(lim["score"]["value"] - score, 3),
                     "seeds_below": "/".join(f"{lim['score']['value'] - x:.3f}" for x in f["score"]),
                     "baseline_needs": round(need), "saved": f"{1 - its / need:.0%}",
                     "saved_vs_load": f"{1 - its / need_load:.0%}",
                     "car_pts": round(100 * (f["car"].mean() - lim["share_car"]["value"]), 1),
                     "trip": f"{f['trip'].mean() / lim['trip_time']['value'] - 1:+.0%}",
                     "car_trip": f"{f['car_trip'].mean() / lim['trip_time_car']['value'] - 1:+.0%}",
                     "minutes": round(f["minutes"].mean(), 1)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "report", "compare"])
    ap.add_argument("methods", nargs="*", help="compare: method ids (without _L and _s)")
    ap.add_argument("--length", type=int, default=1500)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "compare":
        compare(args.methods, args.length)
        return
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
