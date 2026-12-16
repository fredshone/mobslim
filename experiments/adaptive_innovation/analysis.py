"""Measuring runs against the baseline's limit, per scenario.

    uv run python -m experiments.adaptive_innovation.analysis report
    uv run python -m experiments.adaptive_innovation.analysis compare <methods...> [--scenario S]

``report``: every finished run's final state against its scenario's
baseline limit (see :func:`limits`); ``results/report.json`` and a table on
stdout. ``compare``: methods side by side (see :func:`compare`).

A run's final state is the mean of its last 10 iterations: the executed
score, mode shares, trip duration and distance, car link volumes. A
scenario's baseline is MATSim's strategies with innovation annealed
linearly from their share to 0 over ``N`` iterations, then 100 select-only
(``baseline_L<N + 100>_nw_s<seed>[_<scenario>]``); its limit, the value
its runs approach as ``N`` grows (fitted with three lengths or more).
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.adaptive_innovation.run import (
    MODES,
    RESULTS,
    SCENARIOS,
    SEEDS,
    SELECT_TAIL,
    parse_run_id,
)

GEH_THRESHOLD = 5.0


def suffix(scenario: str) -> str:
    """A run id's scenario part (Sioux Falls has none)."""
    return "" if scenario == "siouxfalls" else f"_{scenario}"


def scenario_of(run_id: str) -> str:
    return parse_run_id(run_id)["scenario"]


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
    """A run's final state: the mean of its last ``window`` (10)
    iterations, all after innovation stopped; a run whose select-only end
    was shorter, the mean of its select-only iterations (innovating ones,
    half on untried plans, would pull it down)."""
    s = summary(run_id)
    window = s.get("window", 10)
    m = metrics(run_id)
    modes = config(run_id).get("modes", MODES)
    select = m[m["share"] == 0] if "share" in m else m.iloc[:0]
    short = 0 < len(select) and (m["share"].tail(window) > 0).any()
    m = select.tail(window) if short else m.tail(window)  # car and pt trips: from the same window
    by_mode = {f"trip_time_{x}": float(m[f"trip_time_{x}"].mean()) if f"trip_time_{x}" in m else float("nan")
               for x in ("car", "pt")}
    if short:
        return {"score": float(m["score_exec_mean"].mean()),
                **{f"share_{x}": float(m[f"mode_share_{x}"].mean()) if f"mode_share_{x}" in m else 0.0
                   for x in modes},
                "trip_time": float(m["trip_time_mean"].mean()), "trip_dist": float(m["trip_dist_mean"].mean()),
                **by_mode}
    trips = s.get("trip_mean_window") or {}  # runs before v4 did not record trips
    return {"score": s["score_exec_mean_window"],
            **{f"share_{x}": s["mode_share_mean_window"].get(x, 0.0) for x in modes},
            "trip_time": trips.get("trip_time_mean", float("nan")),
            "trip_dist": trips.get("trip_dist_mean", float("nan")), **by_mode}


@lru_cache(maxsize=None)
def baseline_runs(load: bool = False, scenario: str = "siouxfalls") -> list[tuple[int, str]]:
    """``(annealing length, run id)`` of every finished baseline run of
    ``scenario``, shortest first: as MATSim would run it (everyone loading
    the network, ``_nw``), or with ``load`` the best plans' load instead
    (Sioux Falls; ``baseline_s<n>``, the 3,000 one, is left out: it was run
    with an earlier select-only end)."""
    out = []
    for p in RESULTS.glob("baseline_L*"):
        spec = parse_run_id(p.name)
        if (spec["scenario"] == scenario and spec["weights"] == load and spec["load"] is None
                and done(p.name)):
            out.append((spec["length"] - SELECT_TAIL, p.name))
    return sorted(out)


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
def limits(load: bool = False, scenario: str = "siouxfalls") -> dict:
    """What a scenario's runs are measured against: per final measure, the
    limit its baseline approaches as its annealing length grows (``y_inf``
    of :func:`fit_asymptote` over every baseline length and seed;
    ``basis="limit"``, ``se`` its bootstrap standard error). For trip
    durations (``NO_LIMIT``), with fewer than three lengths, and where the
    curvature isn't identified (``c`` at the bottom of its range: still
    falling as fast as a log, no limit in sight), the longest baseline's
    mean instead (``basis="longest"``, ``se`` half its seeds' range). Also
    ``volumes``: the longest baseline's mean link volumes. ``load``: of the
    baseline with the best plans' load instead (see :func:`baseline_runs`)."""
    runs = baseline_runs(load, scenario)
    if not runs:
        raise ValueError(f"no finished baseline run for {scenario}")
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


def baseline_equivalent(score: float, load: bool = False, scenario: str = "siouxfalls") -> float:
    """The iterations the baseline needs, on its fitted curve
    (:func:`limits`), to end at ``score``: ``N = 1000 (gap / b)^(-1/c)``
    for a gap ``score - limit`` below the limit, plus the select-only tail;
    infinite at or above the limit; NaN without a fitted curve. ``load``: on
    the curve of the baseline with the best plans' load."""
    try:
        lim = limits(load, scenario)["score"]
    except ValueError:
        return float("nan")
    if lim["basis"] != "limit":
        return float("nan")
    gap = score - lim["value"]
    if gap >= 0:
        return float("inf")
    return 1000.0 * (gap / lim["b"]) ** (-1.0 / lim["c"]) + SELECT_TAIL


def distances(run_id: str) -> dict:
    """How far a run's final state is from its scenario's baseline limit
    (see :func:`limits`): score and mode-share differences (run - limit),
    mean trip duration and distance (relative: run / limit - 1), and link
    volumes by GEH against the longest baseline's."""
    lim = limits(scenario=scenario_of(run_id))
    mean = {k: v["value"] for k, v in lim.items() if k != "volumes"}
    ref_vol = lim["volumes"]
    v = final_values(run_id)
    vol = volumes(run_id)
    g = geh(vol, ref_vol)
    shares = [k[6:] for k in v if k.startswith("share_")]
    return {"d_score": v["score"] - mean["score"],
            **{f"d_share_{m}": v[f"share_{m}"] - mean.get(f"share_{m}", np.nan) for m in shares},
            "geh_share": float((g < GEH_THRESHOLD).mean()),
            "geh_mean": float(g.mean()),
            "d_trip_time": v["trip_time"] / mean["trip_time"] - 1,  # relative
            "d_trip_dist": v["trip_dist"] / mean["trip_dist"] - 1,
            "d_trip_time_car": v["trip_time_car"] / mean["trip_time_car"] - 1,
            "d_trip_time_pt": v["trip_time_pt"] / mean["trip_time_pt"] - 1,
            "vol_rmse_rel": float(np.sqrt(np.mean((vol - ref_vol) ** 2)) / max(ref_vol.mean(), 1e-9))}


# ------------------------------------------------------------------- report

def report() -> dict:
    """Every finished run (the old grid demos aside) against its scenario's
    baseline limit; ``results/report.json``."""
    rows = []
    for p in sorted(RESULTS.iterdir()):
        if not p.is_dir() or not done(p.name):
            continue
        scenario = scenario_of(p.name)
        if scenario not in ("siouxfalls",) + SCENARIOS or not baseline_runs(False, scenario):
            continue
        v = {"run": p.name, "scenario": scenario, **final_values(p.name), **distances(p.name)}
        c = config(p.name)
        m = metrics(p.name)
        v.update({"iterations": int(len(m)), "stopped_at": c.get("stopped_at"),
                  "stop_reason": summary(p.name).get("stop", {}).get("stop_reason"),
                  "wall_s": c.get("wall_s"), "method": c.get("method")})
        rows.append(v)
    out = {"runs": rows}
    (RESULTS / "report.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    frame = pd.DataFrame([{k: r.get(k) for k in ("run", "iterations", "score", "share_car", "trip_time",
                                                 "trip_dist", "d_score", "d_trip_time", "stop_reason")} for r in rows])
    print(frame.round(4).to_string(index=False))
    return out


def compare(methods, length: int = 1500, scenario: str = "siouxfalls", nw: bool = False) -> pd.DataFrame:
    """Per method (``<method>_L<length>_s<seed>`` over ``SEEDS``, the
    finished ones): iterations (min-max), the last innovating iteration,
    the score below the baseline's limit, the iterations the baseline needs
    for it (and the share saved), without and with the best plans' load,
    the car share's difference from its limit (points), mean trip and car
    trip duration against the limit (relative), and summed iteration time
    (minutes; runs share the machine, so indicative)."""
    lim = limits(scenario=scenario)
    tail = suffix(scenario)
    mid = "_nw" if nw else ""
    rows = []
    for method in methods:
        runs = [f"{method}_L{length}{mid}_s{s}{tail}" for s in SEEDS
                if done(f"{method}_L{length}{mid}_s{s}{tail}")]
        if not runs:
            continue
        vals = []
        for r in runs:
            m, v = metrics(r), final_values(r)
            innovating = m[m["share"] > 0]
            vals.append({"iterations": len(m), "stop": int(innovating["iteration"].max()),
                         "score": v["score"], "car": v["share_car"], "trip": v["trip_time"],
                         "car_trip": v["trip_time_car"], "minutes": m["iteration_s"].sum() / 60,
                         "reason": summary(r).get("stop", {}).get("stop_reason") or "-"})
        f = pd.DataFrame(vals)
        score = f["score"].mean()
        need = baseline_equivalent(score, scenario=scenario)
        need_load = baseline_equivalent(score, load=True, scenario=scenario)
        its = f["iterations"].mean()
        rows.append({"method": method, "seeds": len(runs), "iterations": round(its),
                     "range": f"{f['iterations'].min()}-{f['iterations'].max()}",
                     "stop": f"{f['stop'].min()}-{f['stop'].max()}",
                     "below": round(lim["score"]["value"] - score, 3),
                     "seeds_below": "/".join(f"{lim['score']['value'] - x:.3f}" for x in f["score"]),
                     "baseline_needs": need if not np.isfinite(need) else round(need),
                     "saved": f"{1 - its / need:.0%}" if np.isfinite(need) else "-",
                     "saved_vs_load": f"{1 - its / need_load:.0%}" if np.isfinite(need_load) else "-",
                     "car_pts": round(100 * (f["car"].mean() - lim["share_car"]["value"]), 1),
                     "trip": f"{f['trip'].mean() / lim['trip_time']['value'] - 1:+.0%}",
                     "car_trip": f"{f['car_trip'].mean() / lim['trip_time_car']['value'] - 1:+.0%}",
                     "minutes": round(f["minutes"].mean(), 1),
                     "end": "/".join(f["reason"])})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "compare"])
    ap.add_argument("methods", nargs="*", help="compare: method ids (without _L, _s and the scenario)")
    ap.add_argument("--length", type=int, default=1500)
    ap.add_argument("--scenario", default="siouxfalls", choices=("siouxfalls",) + SCENARIOS)
    ap.add_argument("--nw", action="store_true", help="compare: runs without the best plans' load")
    args = ap.parse_args(argv)
    if args.cmd == "compare":
        compare(args.methods, args.length, args.scenario, args.nw)
    else:
        report()


if __name__ == "__main__":
    main()
