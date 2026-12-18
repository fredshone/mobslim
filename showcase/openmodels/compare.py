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
* **the last iteration**: each agent's executed score, per subpopulation;
  and from the events, trips per mode (share, mean door-to-door time) and
  the daily number of vehicles on each road link, MATSim's last day against
  MobSlim's on MATSim's schedule (the ``matsim`` variant) if it ran, else
  the adaptive run's final day;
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
    """From an events file, cached as parquet next to it: trips (mode,
    door-to-door time), daily vehicles per road link (transit left out), the
    traffic per link, hour and vehicle mode (:func:`_traffic`) and the
    activities (type, start, end)."""
    files = {k: cache.with_suffix(f".{k}.parquet") for k in ("trips", "links", "traffic", "acts")}
    if not all(f.exists() for f in files.values()):
        sys.path.insert(0, str(ROOT))
        from verification.events_io import (
            activities,
            read_events,
            transit_vehicles,
            trips,
        )

        ev = read_events(path)
        t = trips(ev)
        t["person"] = t["person"].astype(str)
        t[["person", "k", "mode", "departure", "arrival"]].to_parquet(files["trips"])
        enter = ev[ev["type"] == "entered link"]
        enter = enter[~enter["vehicle"].isin(transit_vehicles(ev))]
        enter["link"].astype(str).value_counts().rename("vehicles").to_frame().to_parquet(files["links"])
        _traffic(ev, transit_vehicles(ev)).to_parquet(files["traffic"])
        a = activities(ev)
        a = a[~a["type"].astype(str).str.endswith(" interaction")]
        a.assign(person=a["person"].astype(str)).to_parquet(files["acts"])
    out = {k: pd.read_parquet(f) for k, f in files.items()}
    out["links"] = out["links"]["vehicles"]
    return out


def _traffic(ev: pd.DataFrame, transit: set) -> pd.DataFrame:
    """Per road link, hour of entry (0, 1, ...) and vehicle mode: vehicles
    entering, those that left it (``closed``) and their seconds on it.
    A vehicle's mode is its driver's current leg mode: the person who last
    entered it (MATSim's ``PersonEntersVehicle``; MobSlim's vehicles are its
    persons); transit vehicles are ``pt``."""
    sub = ev[ev["type"].isin(("departure", "PersonEntersVehicle", "entered link", "left link",
                              "vehicle leaves traffic"))]
    person_mode: dict = {}
    driver: dict = {}
    open_: dict = {}  # vehicle -> (link, enter, mode)
    acc: dict = {}
    for t, typ, p, veh, link, mode in zip(sub["time"].to_numpy(), sub["type"].to_numpy(),
                                          sub["person"].to_numpy(), sub["vehicle"].to_numpy(),
                                          sub["link"].to_numpy(), sub["legMode"].to_numpy()):
        if typ == "departure":
            person_mode[p] = mode
        elif typ == "PersonEntersVehicle":
            if veh not in transit:
                driver[veh] = p
        elif typ == "entered link":
            m = "pt" if veh in transit else person_mode.get(driver.get(veh, veh), "unknown")
            open_[veh] = (link, t, m)
            key = (link, int(t // 3600), m)
            a = acc.get(key)
            if a is None:
                a = acc[key] = [0, 0, 0.0]
            a[0] += 1
        else:
            o = open_.get(veh)
            if o is not None and o[0] == link:
                a = acc[(o[0], int(o[1] // 3600), o[2])]
                a[1] += 1
                a[2] += t - o[1]
                del open_[veh]
    rows = [(k[0], k[1], k[2], v[0], v[1], v[2]) for k, v in acc.items()]
    return pd.DataFrame(rows, columns=["link", "hour", "mode", "vehicles", "closed", "seconds"]).astype(
        {"link": str, "mode": str})


# ------------------------------------------------------------ the model's inputs

def _input_file(name: str, param: str) -> Path:
    text = (OUT / name / "input" / "config.xml").read_text()
    return Path(re.search(rf'name="{param}" value="([^"]+)"', text)[1])


def link_lengths(name: str) -> pd.Series:
    """Length [m] per link id, from the model's network (cached)."""
    cache = OUT / name / "link_lengths.parquet"
    if not cache.exists():
        ids, lengths = [], []
        with gzip.open(_input_file(name, "inputNetworkFile"), "rt") as f:
            for line in f:
                if "<link " in line:
                    ids.append(re.search(r' id="([^"]+)"', line)[1])
                    lengths.append(float(re.search(r' length="([^"]+)"', line)[1]))
        pd.DataFrame({"link": ids, "length": lengths}).to_parquet(cache)
    t = pd.read_parquet(cache)
    return pd.Series(t["length"].to_numpy(), index=t["link"].to_numpy())


def trip_beelines(name: str) -> pd.DataFrame:
    """``person, k, km``: each trip's straight-line distance between its two
    activities in the initial plans (cached). Strategies change modes, times
    and routes, never places, so trip ``k`` of a person joins the same two
    places on both sides, whatever its mode."""
    import xml.etree.ElementTree as ET

    cache = OUT / name / "trip_beelines.parquet"
    if not cache.exists():
        rows = []
        with gzip.open(_input_file(name, "inputPlansFile"), "rb") as f:
            pid, xy, in_plan = None, [], False
            for event, el in ET.iterparse(f, events=("start", "end")):
                if event == "start":
                    if el.tag == "person":
                        pid, xy = el.get("id"), []
                    elif el.tag == "plan":
                        in_plan = el.get("selected", "yes") == "yes" and not xy
                    continue
                if el.tag == "activity" and in_plan and not el.get("type", "").endswith(" interaction"):
                    x, y = el.get("x"), el.get("y")
                    xy.append((float(x), float(y)) if x is not None and y is not None else None)
                elif el.tag == "plan":
                    in_plan = False
                elif el.tag == "person":
                    for k in range(len(xy) - 1):
                        a, b = xy[k], xy[k + 1]
                        if a is not None and b is not None:
                            rows.append((pid, k, float(np.hypot(a[0] - b[0], a[1] - b[1])) / 1000.0))
                    el.clear()
        pd.DataFrame(rows, columns=["person", "k", "km"]).to_parquet(cache)
    return pd.read_parquet(cache)


def observed_counts(ms_dir: Path) -> pd.DataFrame | None:
    """``link, station, hour (1-24), observed``: the count stations' hourly
    volumes, from MATSim's last ``countscompare.txt`` (only its observed
    column: the models' ``countsScaleFactor`` of 0.01 makes its simulated
    one 10,000 times too small at 1%). ``None`` without counts."""
    files = sorted(ms_dir.glob("ITERS/it.*/*countscompare.txt"),
                   key=lambda f: int(f.parent.name.split(".")[1]))
    if not files:
        return None
    c = pd.read_csv(files[-1], sep="\t")
    if c.empty:
        return None
    return pd.DataFrame({"link": c["Link Id"].astype(str), "station": c["Count Station Id"].astype(str),
                         "hour": c["Hour"].astype(int), "observed": c["Count volumes"].astype(float)})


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


# ------------------------------------------------------------ day metrics

DISTANCE_BANDS = (0, 1, 2, 5, 10, 20, 50, np.inf)  # km, straight line
HOURS = 30  # the day's hours shown (the models run to 30:00 or 36:00)


def _network_totals(traffic: pd.DataFrame, lengths: pd.Series) -> dict:
    """Per vehicle mode: vehicle-km (every link entered, its whole length),
    vehicle-hours (time on links left) and the mean speed on them [km/h]."""
    t = traffic.assign(length=traffic["link"].map(lengths).fillna(0.0).to_numpy())
    t["vkm"] = t["vehicles"] * t["length"] / 1000.0
    closed_km = t["closed"] * t["length"] / 1000.0
    t["closed_km"] = closed_km
    g = t.groupby("mode")[["vkm", "seconds", "closed_km"]].sum()
    return {str(m): {"vkm": round(float(r["vkm"]), 1), "vh": round(float(r["seconds"]) / 3600.0, 1),
                     "kmh": round(float(r["closed_km"] / (r["seconds"] / 3600.0)), 2) if r["seconds"] else None}
            for m, r in g.iterrows()}


def _hourly(traffic: pd.DataFrame, trips: pd.DataFrame, lengths: pd.Series, persons) -> dict:
    """Per hour of the day: the persons' trip departures, and the cars'
    mean speed on the links they entered that hour [km/h]."""
    t = trips if persons is None else trips[trips["person"].isin(persons)]
    dep = np.bincount(np.clip((t["departure"].dropna() // 3600).astype(int), 0, HOURS - 1), minlength=HOURS)
    car = traffic[traffic["mode"] == "car"]
    km = car["closed"] * car["link"].map(lengths).fillna(0.0).to_numpy() / 1000.0
    by = pd.DataFrame({"hour": np.clip(car["hour"], 0, HOURS - 1), "km": km, "s": car["seconds"]}).groupby("hour").sum()
    speed = [round(float(by.loc[h, "km"] / (by.loc[h, "s"] / 3600.0)), 2) if h in by.index and by.loc[h, "s"] > 0
             else None for h in range(HOURS)]
    return {"departures": dep.tolist(), "car_kmh": speed}


def _distributions(trips: pd.DataFrame, beelines: pd.DataFrame, persons) -> dict:
    """The persons' trips per mode: door-to-door minutes and straight-line km
    (quantiles), and the mode shares per distance band."""
    t = trips if persons is None else trips[trips["person"].isin(persons)]
    t = t.merge(beelines, on=["person", "k"], how="left")
    t["minutes"] = (t["arrival"] - t["departure"]) / 60.0
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    out = {"minutes": {}, "km": {}}
    for m, g in t.groupby("mode"):
        mins, km = g["minutes"].dropna(), g["km"].dropna()
        out["minutes"][str(m)] = [round(float(x), 2) for x in mins.quantile(qs)] if len(mins) else None
        out["km"][str(m)] = [round(float(x), 3) for x in km.quantile(qs)] if len(km) else None
    band = pd.cut(t["km"], DISTANCE_BANDS, right=False)
    share = pd.crosstab(band, t["mode"], normalize="index").round(4)
    out["bands"] = {"edges": [float(x) for x in DISTANCE_BANDS[:-1]] + ["inf"],
                    "trips": [int(x) for x in band.value_counts(sort=False).to_numpy()],
                    "share": {str(m): share[m].tolist() for m in share.columns}}
    return out


def _activity_durations(acts: pd.DataFrame, persons, top: int = 8) -> dict:
    """Minutes per activity type (a type's numeric suffix, as ``work_28800``,
    dropped), for activities with a start and an end, the most common types."""
    a = acts if persons is None else acts[acts["person"].isin(persons)]
    a = a.dropna(subset=["start", "end"])
    kind = a["type"].astype(str).str.replace(r"_\d+$", "", regex=True)
    d = pd.DataFrame({"type": kind, "minutes": (a["end"] - a["start"]) / 60.0})
    common = d["type"].value_counts().index[:top]
    return {str(k): {"n": int(len(g)), "mean": round(float(g["minutes"].mean()), 1),
                     "q": [round(float(x), 1) for x in g["minutes"].quantile([0.25, 0.5, 0.75])]}
            for k, g in d[d["type"].isin(common)].groupby("type")}


def _counts_fit(counts: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, sample: float) -> dict:
    """Both runs against the count stations: every vehicle entering the
    counted link in the hour (MATSim's ``filterModes=false``), scaled by one
    over the sample. Hourly: correlation, slope, the share of hours with a
    GEH under 5; daily per station: the same and a sample for the chart."""
    def volumes(traffic):
        v = traffic.groupby(["link", "hour"])["vehicles"].sum() / sample
        return counts.apply(lambda r: float(v.get((r["link"], r["hour"] - 1), 0.0)), axis=1).to_numpy()

    out = {"stations": int(counts["station"].nunique()), "hours": int(len(counts))}
    obs = counts["observed"].to_numpy(float)
    for side, traffic in (("matsim", a), ("mobslim", b)):
        sim = volumes(traffic)
        geh = np.sqrt(2 * (sim - obs) ** 2 / np.maximum(sim + obs, 1e-9))
        day = pd.DataFrame({"station": counts["station"], "obs": obs, "sim": sim}).groupby("station").sum()
        out[side] = {"hourly_r": round(float(np.corrcoef(obs, sim)[0, 1]), 4),
                     "hourly_slope": round(float((obs * sim).sum() / (obs * obs).sum()), 4),
                     "geh_under_5": round(float((geh < 5).mean()), 4),
                     "daily_r": round(float(np.corrcoef(day["obs"], day["sim"])[0, 1]), 4),
                     "daily_slope": round(float((day["obs"] * day["sim"]).sum() / (day["obs"] ** 2).sum()), 4),
                     "daily": [[round(float(o), 1), round(float(x), 1)] for o, x in zip(day["obs"], day["sim"])]}
    return out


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
        if not (d / "run.json").exists():  # not run, or stopped before the end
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
    # the last iteration's day: MATSim's against MobSlim's on MATSim's
    # schedule if it ran, else the adaptive run's (its final day, replayed
    # with events: see mobslim_run.final_day)
    variant = next((v for v in VARIANTS if v in mo and (base / f"mobslim-{v}" / "final-day").exists()), None)
    if (ms_dir / "run.json").exists() and variant is not None:
        mo_dir = base / f"mobslim-{variant}"
        a_dir = last_iteration_dir(ms_dir)
        a = _events_summary(_one(a_dir, "*events.xml.gz"), ms_dir / f"day-{a_dir.name.replace('.', '')}")
        b = _events_summary(mo_dir / "final-day" / "events.xml.gz", mo_dir / "final-day" / "day")
        persons = None if persons_sub is None else {p for p, s in persons_sub.items() if s == "person"}
        res["day"] = {"variant": variant,
                      "iteration": {"matsim": a_dir.name, "mobslim": f"it.{mo[variant]['iterations'] - 1}"},
                      "matsim": _trip_table(a["trips"], persons), "mobslim": _trip_table(b["trips"], persons),
                      "links": _link_fit(a["links"], b["links"])}
        lengths = link_lengths(name)
        beelines = trip_beelines(name)
        sides = {"matsim": a, "mobslim": b}
        res["day"].update(
            traffic={k: _network_totals(v["traffic"], lengths) for k, v in sides.items()},
            hourly={k: _hourly(v["traffic"], v["trips"], lengths, persons) for k, v in sides.items()},
            distributions={k: _distributions(v["trips"], beelines, persons) for k, v in sides.items()},
            activities={k: _activity_durations(v["acts"], persons) for k, v in sides.items()},
        )
        counts = observed_counts(ms_dir)
        if counts is not None:
            res["day"]["counts"] = _counts_fit(counts, a["traffic"], b["traffic"],
                                               MODELS[name].sample_size)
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
