"""MATSim against MobSlim on the open models: ``showcase/results/openmodels.json``.

Reads what :mod:`showcase.openmodels.matsim` and
:mod:`showcase.openmodels.mobslim_run` wrote under
``showcase/output/openmodels/<model>/`` and keeps aggregate numbers only (so
the docs build without the runs):

* **per iteration**: the mean executed score (all agents, and per
  subpopulation), the mode shares (trips of all agents, MATSim's
  ``modestats``; MobSlim's legs, one per trip), the wall-clock time of the
  iteration and of its mobsim, and the persons' innovation share;
* **iteration 0**, the same initial plans on both sides: each agent's
  executed score, MATSim's (``ITERS/it.0`` experienced plans) against
  MobSlim's (a one-iteration run, ``mobslim-matsim-it0``), and who got stuck;
* **the last iteration** (MATSim's schedule on both sides, the ``matsim``
  variant): each agent's executed score, per subpopulation; and from the
  events, trips per mode (share, mean door-to-door time) and the daily
  number of vehicles on each road link;
* **the runs**: wall-clock time (the process, and the loop), peak memory,
  iterations.

Wall clock: an iteration more than :data:`SLOW` times its run's rolling
median (:data:`WINDOW` iterations) is flagged as slowed by other work on the
machine; ``loop_clean_s`` replaces each flagged iteration by that median.

Run ``python -m showcase.openmodels.compare [models]``; parsed events are
cached as parquet next to the runs.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from showcase.openmodels import MODELS, OUT, RESULTS

ROOT = Path(__file__).resolve().parents[2]
SLOW = 1.3  # an iteration this many times its run's rolling median was slowed by other work
WINDOW = 21  # iterations in that rolling median
VARIANTS = ("matsim", "adaptive")
ROAD_MODES = None  # every network mode the events show on road links (transit vehicles excluded)


# ------------------------------------------------------------ MATSim's files

def _one(d: Path, pattern: str) -> Path:
    found = sorted(d.glob(pattern))
    if not found:
        raise FileNotFoundError(f"no {pattern} in {d}")
    return min(found, key=lambda p: len(p.name))


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def _seconds(clock: pd.Series) -> np.ndarray:
    """``HH:MM:SS`` wall-clock stamps as seconds, unwrapped over midnights."""
    s = np.array([sum(int(x) * f for x, f in zip(str(v).split(":"), (3600, 60, 1))) if isinstance(v, str)
                  else np.nan for v in clock], dtype=float)
    out = s.copy()
    day = 0.0
    for i in range(1, len(s)):
        if s[i] + day < out[i - 1] - 1:  # past midnight
            day += 86400.0
        out[i] = s[i] + day
    return out


def matsim_series(d: Path) -> dict:
    """Per iteration, from MATSim's output directory ``d``."""
    sc = _csv(_one(d, "*.scorestats.csv"))
    out = {"iteration": sc["iteration"].tolist(), "score_executed": sc["avg_executed"].tolist()}
    for f in sorted(d.glob("*.scorestats_*.csv")):
        sub = f.name.rsplit("scorestats_", 1)[1][:-4]
        s = _csv(f)
        out[f"score_{sub}"] = s["avg_executed"].tolist()
    ms = _csv(_one(d, "*.modestats.csv"))
    out["shares"] = {m: ms[m].tolist() for m in ms.columns if m != "iteration"}
    sw = _csv(_one(d, "*.stopwatch.csv"))
    begin, end = _seconds(sw["BEGIN iteration"]), _seconds(sw["END iteration"])
    out["wall_s"] = (end - begin).tolist()
    if "BEGIN mobsim" in sw:
        out["mobsim_s"] = (_seconds(sw["END mobsim"]) - _seconds(sw["BEGIN mobsim"])).tolist()
    if "BEGIN replanning" in sw:
        out["replanning_s"] = (_seconds(sw["END replanning"]) - _seconds(sw["BEGIN replanning"])).tolist()
    rates = sorted(d.glob("*.annealingRates.txt"))
    if rates:
        a = pd.read_csv(rates[0], sep=";")
        col = "globalInnovationRate_person" if "globalInnovationRate_person" in a else next(
            (c for c in a.columns if c.startswith("globalInnovationRate")), None)
        if col is not None:
            out["innovation_share"] = a[col].astype(float).tolist()
    return out


def experienced_scores(path: Path) -> pd.DataFrame:
    """``person, score`` from an experienced plans file (one plan per person)."""
    rows, pid = [], None
    with gzip.open(path, "rt") as f:
        for line in f:
            m = re.search(r'<person id="([^"]+)"', line)
            if m:
                pid = m[1]
                continue
            m = re.search(r'<plan score="([^"]+)"', line)
            if m and pid is not None:
                rows.append((pid, float(m[1])))
                pid = None
    return pd.DataFrame(rows, columns=["person", "score"])


def last_iteration_dir(d: Path) -> Path:
    its = [(int(p.name.split(".")[1]), p) for p in (d / "ITERS").glob("it.*")]
    return max(its)[1]


# ------------------------------------------------------------ events

def _events_summary(path: Path, cache: Path) -> dict:
    """Trips (mode, door-to-door time) and daily vehicles per link from an
    events file, cached as parquet next to it."""
    trips_p, links_p = cache.with_suffix(".trips.parquet"), cache.with_suffix(".links.parquet")
    if not (trips_p.exists() and links_p.exists()):
        sys.path.insert(0, str(ROOT))
        from verification.events_io import read_events, transit_vehicles, trips

        ev = read_events(path)
        t = trips(ev)
        t["person"] = t["person"].astype(str)
        t[["person", "k", "mode", "departure", "arrival"]].to_parquet(trips_p)
        enter = ev[ev["type"] == "entered link"]
        enter = enter[~enter["vehicle"].isin(transit_vehicles(ev))]
        enter["link"].astype(str).value_counts().rename("vehicles").to_frame().to_parquet(links_p)
    return {"trips": pd.read_parquet(trips_p), "links": pd.read_parquet(links_p)["vehicles"]}


def _trip_table(t: pd.DataFrame, persons: set | None) -> dict:
    if persons is not None:
        t = t[t["person"].isin(persons)]
    done = t.dropna(subset=["departure", "arrival"])
    tt = (done["arrival"] - done["departure"]) / 60.0
    by = pd.DataFrame({"mode": done["mode"], "tt": tt})
    counts = t["mode"].value_counts()
    return {"trips": int(len(t)), "unfinished": int(len(t) - len(done)),
            "share": (counts / counts.sum()).round(5).to_dict(),
            "minutes": by.groupby("mode")["tt"].mean().round(2).to_dict()}


def _link_fit(a: pd.Series, b: pd.Series) -> dict:
    """Daily vehicles per road link, MATSim ``a`` against MobSlim ``b``."""
    j = pd.concat([a.rename("matsim"), b.rename("mobslim")], axis=1).fillna(0.0)
    x, y = j["matsim"].to_numpy(float), j["mobslim"].to_numpy(float)
    r = float(np.corrcoef(x, y)[0, 1]) if len(j) > 1 else float("nan")
    slope = float((x * y).sum() / (x * x).sum()) if (x * x).sum() else float("nan")
    busy = x >= 10
    rel = np.abs(y[busy] - x[busy]) / x[busy]
    # a sample of links for the scatter chart, every 1 in n by MATSim volume
    order = np.argsort(x)
    step = max(1, len(order) // 1500)
    pick = order[::step]
    return {"links": int(len(j)), "r": round(r, 4), "slope": round(slope, 4),
            "total_matsim": int(x.sum()), "total_mobslim": int(y.sum()),
            "busy_links": int(busy.sum()), "busy_within_20pct": round(float((rel <= 0.2).mean()), 4)
            if busy.any() else None,
            "sample": [[int(x[i]), int(y[i])] for i in pick]}


# ------------------------------------------------------------ helpers

def _clean(wall: list[float]) -> dict:
    w = np.asarray(wall, dtype=float)
    med = pd.Series(w).rolling(WINDOW, center=True, min_periods=1).median().to_numpy()
    slow = w > SLOW * med
    slow[0] = False  # iteration 0 routes everyone: slow by nature
    clean = np.where(slow, med, w)
    return {"loop_s": float(np.nansum(w)), "loop_clean_s": float(np.nansum(clean)),
            "slowed": int(slow.sum()), "median_s": float(np.nanmedian(w[1:])) if len(w) > 1 else float(w[0])}


def _quantiles(s: pd.Series) -> dict:
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
    return {"n": int(s.size), "mean": round(float(s.mean()), 3), "q": q}


def _per_subpopulation(df: pd.DataFrame, col: str) -> dict:
    return {str(k): _quantiles(g[col]) for k, g in df.groupby("subpopulation")}


def _stuck(path: Path) -> set:
    out = set()
    with gzip.open(path, "rt") as f:
        for line in f:
            if 'type="stuckAndAbort"' in line:
                out.add(re.search(r'person="([^"]+)"', line)[1])
    return out


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def machine() -> dict:
    """The machine, Java and MobSlim's commit (as the performance page)."""
    from showcase.perf import machine as perf_machine

    m = perf_machine()
    m.pop("repeats", None)
    m["xmx"] = {name: model.xmx for name, model in MODELS.items()}
    m["matsim"] = {name: f"{model.repo} {model.tag}" for name, model in MODELS.items()}
    return m


# ------------------------------------------------------------ one model

def compare(name: str) -> dict:
    base = OUT / name
    res: dict = {"model": name, "title": MODELS[name].title}
    ms_dir = base / "matsim"
    persons_sub = None
    # MobSlim's runs
    mo: dict = {}
    for v in VARIANTS:
        d = base / f"mobslim-{v}"
        if not (d / "iterations.csv").exists():
            continue
        it = pd.read_csv(d / "iterations.csv")
        run = _json(d / "run.json") or {}
        series = {"iteration": it["iteration"].tolist(), "score_executed": it["score_executed"].tolist(),
                  "wall_s": it["wall_s"].tolist(),
                  "shares": {c[6:]: it[c].tolist() for c in it.columns if c.startswith("share_")}}
        for c in it.columns:
            if c.startswith("score_") and c not in ("score_best", "score_worst", "score_average",
                                                       "score_experienced", "score_executed"):
                series[c] = it[c].tolist()
        for c in ("mobsim_s", "replanning_s", "innovation_share"):
            if c in it:
                series[c] = it[c].tolist()
        entry = {"series": series, "iterations": int(len(it)), **_clean(series["wall_s"]),
                 "process_wall_s": run.get("process_wall_s"), "peak_rss_gb": (run.get("peak_rss_kb") or 0) / 2**20,
                 "load_s": run.get("load_s")}
        if (d / "persons.parquet").exists():
            p = pd.read_parquet(d / "persons.parquet")
            entry["final_scores"] = _per_subpopulation(p, "executed")
            entry["final_score_mean"] = round(float(p["executed"].mean()), 3)
            persons_sub = dict(zip(p["person"], p["subpopulation"]))
        mo[v] = entry
    res["mobslim"] = mo
    # MATSim's run
    if (ms_dir / "run.json").exists():
        run = _json(ms_dir / "run.json")
        series = matsim_series(ms_dir)
        entry = {"series": series, "iterations": len(series["iteration"]), **_clean(series["wall_s"]),
                 "process_wall_s": run.get("process_wall_s"), "peak_rss_gb": (run.get("peak_rss_kb") or 0) / 2**20}
        exp = sorted(ms_dir.glob("*output_experienced_plans.xml.gz"))
        if exp and persons_sub is not None:
            s = experienced_scores(exp[0])
            s["subpopulation"] = s["person"].map(persons_sub)
            entry["final_scores"] = _per_subpopulation(s.dropna(subset=["subpopulation"]), "score")
            entry["final_score_mean"] = round(float(s["score"].mean()), 3)
        res["matsim"] = entry
    # iteration 0: the same plans
    it0 = base / "mobslim-matsim-it0" / "persons.parquet"
    ms_it0 = ms_dir if (ms_dir / "ITERS" / "it.0").exists() else base / "matsim-it2"
    if it0.exists() and (ms_it0 / "ITERS" / "it.0").exists():
        d0 = ms_it0 / "ITERS" / "it.0"
        a = experienced_scores(_one(d0, "*experienced_plans.xml.gz")).rename(columns={"score": "matsim"})
        b = pd.read_parquet(it0)[["person", "subpopulation", "executed"]].rename(columns={"executed": "mobslim"})
        j = b.merge(a, on="person")
        stuck = _stuck(_one(d0, "*events.xml.gz"))
        j["diff"] = j["mobslim"] - j["matsim"]
        close = (j["diff"].abs() <= 1.0)
        res["iteration0"] = {
            "agents": int(len(j)), "mean_matsim": round(float(j["matsim"].mean()), 3),
            "mean_mobslim": round(float(j["mobslim"].mean()), 3),
            "within_1": round(float(close.mean()), 4), "median_abs_diff": round(float(j["diff"].abs().median()), 4),
            "corr": round(float(np.corrcoef(j["matsim"], j["mobslim"])[0, 1]), 4),
            "stuck_matsim": len(stuck),
            "by_subpopulation": {str(k): {"n": int(len(g)), "matsim": round(float(g["matsim"].mean()), 3),
                                          "mobslim": round(float(g["mobslim"].mean()), 3)}
                                 for k, g in j.groupby("subpopulation")},
        }
    # the last iteration's day, MATSim's schedule on both sides
    mo_dir = base / "mobslim-matsim"
    if (ms_dir / "run.json").exists() and (mo_dir / "ITERS").exists():
        a_dir, b_dir = last_iteration_dir(ms_dir), last_iteration_dir(mo_dir)
        a = _events_summary(_one(a_dir, "*events.xml.gz"), ms_dir / f"day-{a_dir.name}")
        b = _events_summary(_one(b_dir, "*events.xml.gz"), mo_dir / f"day-{b_dir.name}")
        persons = None if persons_sub is None else {p for p, s in persons_sub.items() if s == "person"}
        res["day"] = {"iteration": {"matsim": a_dir.name, "mobslim": b_dir.name},
                      "matsim": _trip_table(a["trips"], persons), "mobslim": _trip_table(b["trips"], persons),
                      "links": _link_fit(a["links"], b["links"])}
    return res


def main(argv=None) -> None:
    names = (sys.argv[1:] if argv is None else list(argv)) or list(MODELS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS.parent / "openmodels.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["machine"] = machine()
    for name in names:
        print(f"{name}: comparing", flush=True)
        out[name] = compare(name)
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
