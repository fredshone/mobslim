"""Tables and charts for the open models page, from ``showcase/results/openmodels.json``.

Writes ``docs/_generated/openmodels_{machine,headline,correctness,counts,<model>}.md``
and ``docs/_static/showcase/openmodels_{<model>,<model>_day,links,counts}_{light,dark}.svg``:
per model, the mean executed score against iterations and against
wall-clock time (MATSim, MobSlim on MATSim's schedule, MobSlim with adaptive
innovation) and the trip mode shares over the iterations; for all models,
the last day's vehicles per road link, MATSim against MobSlim, and both
against the count stations; per model, the last day's departures and car
speeds per hour and mode shares per distance band, with tables of
vehicle-km, trip times and distances, and activity durations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from showcase.openmodels import MODELS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "showcase" / "results" / "openmodels.json"
GEN = ROOT / "docs" / "_generated"
STATIC = ROOT / "docs" / "_static" / "showcase"
SMOOTH = 5  # iterations in the rolling mean of the score curves

# categorical slots of the reference palette: MobSlim's runs 1 and 3, MATSim 2
THEMES = {
    "light": dict(matsim="#eb6834", mobslim="#2a78d6", adaptive="#1baf7a", text="#0b0b0b",
                  muted="#52514e", grid="#e4e3df"),
    "dark": dict(matsim="#d95926", mobslim="#3987e5", adaptive="#199e70", text="#f0efec",
                 muted="#c3c2b7", grid="#3a3a38"),
}
RUNS = (("matsim", "Java MATSim"), ("mobslim", "MobSlim, MATSim's schedule"),
        ("adaptive", "MobSlim, adaptive innovation"))
MODES = ("car", "pt", "bike", "walk", "ride")  # the persons' modes, in the share panel


def _h(s) -> str:
    if s is None:
        return "–"
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def _x(a, b) -> str:
    if not a or not b:
        return "–"
    x = a / b
    return f"**{x:.1f}×**" if x >= 1.05 else (f"{1 / x:.1f}× slower" if x < 0.95 else "same")


def _runs(m: dict) -> dict:
    """slug -> run entry, for the runs present."""
    out = {}
    if "matsim" in m:
        out["matsim"] = m["matsim"]
    for slug, v in (("mobslim", "matsim"), ("adaptive", "adaptive")):
        if v in m.get("mobslim", {}):
            out[slug] = m["mobslim"][v]
    return out


def machine_md(m: dict) -> str:
    return (f"*Measured {m['date']} on {m['cpu']} ({m['cpus']} logical CPUs, {m['memory_gb']} GB), "
            f"{m['os'].split('-with')[0]}; Python {m['python']}; {m['java']}; each model's own MATSim "
            f"release with `-Xmx{next(iter(m['xmx'].values()))}`; MobSlim commit `{m['commit']}`"
            f"{' (with uncommitted changes)' if m['dirty'] else ''}. One run each, one at a time.*\n")


def headline_md(results: dict) -> str:
    rows = ["| Model | Agents | Run | Iterations | Wall clock | Speed-up | Peak memory | Final score |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        m = results.get(name)
        if not m:
            continue
        runs = _runs(m)
        ref = runs.get("matsim", {}).get("process_wall_s")
        agents = m.get("iteration0", {}).get("agents")
        for slug, label in RUNS:
            r = runs.get(slug)
            if r is None:
                continue
            wall = r.get("process_wall_s")
            rows.append(f"| {m['title'] if slug == 'matsim' else ''} | "
                        f"{f'{agents:,}' if agents and slug == 'matsim' else ''} | {label} | {r['iterations']} | "
                        f"{_h(wall)} | {'' if slug == 'matsim' else _x(ref, wall)} | "
                        f"{r['peak_rss_gb']:.1f} GB | {r.get('final_score_mean', float('nan')):.1f} |")
    return "\n".join(rows) + "\n"


def correctness_md(results: dict) -> str:
    rows = ["| Model | Iteration 0: score (MATSim / MobSlim) | within 1 util | correlation | "
            "Last day: car share (MATSim / MobSlim) | car trip, min | road volumes r |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        m = results.get(name)
        if not m:
            continue
        i0 = m.get("iteration0", {})
        day = m.get("day", {})
        a, b = day.get("matsim", {}), day.get("mobslim", {})
        car = (f"{100 * a['share'].get('car', 0):.1f}% / {100 * b['share'].get('car', 0):.1f}%"
               if a and b else "–")
        mins = (f"{a['minutes'].get('car', float('nan')):.1f} / {b['minutes'].get('car', float('nan')):.1f}"
                if a and b else "–")
        links = day.get("links", {})
        rows.append(f"| {m['title']} | {i0.get('mean_matsim', float('nan')):.1f} / "
                    f"{i0.get('mean_mobslim', float('nan')):.1f} | "
                    f"{100 * i0.get('within_1', float('nan')):.0f}% | {i0.get('corr', float('nan')):.2f} | "
                    f"{car} | {mins} | {links.get('r', float('nan')):.2f} |")
    return "\n".join(rows) + "\n"


def model_md(m: dict) -> str:
    """Per model: time per iteration, mode shares on the last day, final scores per subpopulation."""
    runs = _runs(m)
    out = ["| Run | Iterations | Loop | Median iteration | Mobsim (median) | Slowed iterations |",
           "|---|---:|---:|---:|---:|---:|"]
    for slug, label in RUNS:
        r = runs.get(slug)
        if r is None:
            continue
        mob = r["series"].get("mobsim_s")
        mob_med = f"{np.nanmedian(mob[1:]):.1f} s" if mob and len(mob) > 1 else "–"
        out.append(f"| {label} | {r['iterations']} | {_h(r['loop_clean_s'])} | {r['median_s']:.1f} s | "
                   f"{mob_med} | {r['slowed']} |")
    day = m.get("day")
    if day:
        a, b = day["matsim"], day["mobslim"]
        modes = [k for k in MODES if k in a["share"] or k in b["share"]]
        run = dict(RUNS).get("adaptive" if day.get("variant") == "adaptive" else "mobslim")
        out += ["", f"Persons' trips on the last day (MATSim's {day['iteration']['matsim']}; "
                f"{run}, {day['iteration']['mobslim']}):", "",
                "| Mode | Share, MATSim | Share, MobSlim | Minutes, MATSim | Minutes, MobSlim |",
                "|---|---:|---:|---:|---:|"]
        for k in modes:
            out.append(f"| {k} | {100 * a['share'].get(k, 0):.1f}% | {100 * b['share'].get(k, 0):.1f}% | "
                       f"{a['minutes'].get(k, float('nan')):.1f} | {b['minutes'].get(k, float('nan')):.1f} |")
    if day and "traffic" in day:
        out += _day_tables(day)
    finals = {slug: r.get("final_scores") for slug, r in runs.items() if r.get("final_scores")}
    if finals:
        subs = sorted({s for f in finals.values() for s in f}, key=lambda s: (s != "person", s))
        out += ["", "Mean executed score on the last day, per subpopulation:", "",
                "| Subpopulation | Agents | " + " | ".join(lab for slug, lab in RUNS if slug in finals) + " |",
                "|---|---:|" + "---:|" * len(finals)]
        for s in subs:
            n = next((f[s]["n"] for f in finals.values() if s in f), 0)
            vals = [f"{finals[slug][s]['mean']:.1f}" if s in finals[slug] else "–"
                    for slug, _ in RUNS if slug in finals]
            out.append(f"| {s} | {n:,} | " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def _f(x, fmt="{:,.0f}") -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def _day_tables(day: dict) -> list[str]:
    """The last day's network totals, trip distributions, distance bands and activity durations."""
    a, b = day["traffic"]["matsim"], day["traffic"]["mobslim"]
    out = ["", "Road traffic on the last day, per vehicle mode (as simulated, not scaled to the population; "
           "vehicle-km count every link entered, its whole length):", "",
           "| Vehicle mode | Vehicle-km, MATSim | Vehicle-km, MobSlim | Vehicle-hours, MATSim | "
           "Vehicle-hours, MobSlim | km/h, MATSim | km/h, MobSlim |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(set(a) | set(b), key=lambda k: -max(a.get(k, {}).get("vkm", 0), b.get(k, {}).get("vkm", 0))):
        x, y = a.get(k, {}), b.get(k, {})
        out.append(f"| {k} | {_f(x.get('vkm'))} | {_f(y.get('vkm'))} | {_f(x.get('vh'))} | {_f(y.get('vh'))} | "
                   f"{_f(x.get('kmh'), '{:.1f}')} | {_f(y.get('kmh'), '{:.1f}')} |")
    da, db = day["distributions"]["matsim"], day["distributions"]["mobslim"]
    out += ["", "Persons' door-to-door trip times [min] and straight-line distances [km], median "
            "(10th–90th percentile):", "",
            "| Mode | Minutes, MATSim | Minutes, MobSlim | km, MATSim | km, MobSlim |", "|---|---:|---:|---:|---:|"]

    def q(v, fmt):
        return "–" if not v else f"{fmt.format(v[2])} ({fmt.format(v[0])}–{fmt.format(v[4])})"

    for k in MODES:
        if k in da["minutes"] or k in db["minutes"]:
            out.append(f"| {k} | {q(da['minutes'].get(k), '{:.0f}')} | {q(db['minutes'].get(k), '{:.0f}')} | "
                       f"{q(da['km'].get(k), '{:.1f}')} | {q(db['km'].get(k), '{:.1f}')} |")
    edges = da["bands"]["edges"]
    labels = [f"{edges[i]:g}–{edges[i + 1]:g}" if edges[i + 1] != "inf" else f"{edges[i]:g}+"
              for i in range(len(edges) - 1)]
    out += ["", "Persons' mode shares per straight-line distance band [km], MATSim / MobSlim:", "",
            "| Mode | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for k in MODES:
        sa, sb = da["bands"]["share"].get(k), db["bands"]["share"].get(k)
        if sa is None and sb is None:
            continue
        cells = [f"{100 * (sa[i] if sa else 0):.0f} / {100 * (sb[i] if sb else 0):.0f}" for i in range(len(labels))]
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    aa, ab = day["activities"]["matsim"], day["activities"]["mobslim"]
    out += ["", "Persons' activity durations [min], median (interquartile range), activities with a start "
            "and an end:", "", "| Activity | Activities, MATSim | MATSim | MobSlim |", "|---|---:|---:|---:|"]
    for k in sorted(aa, key=lambda k: -aa[k]["n"]):
        x, y = aa[k], ab.get(k)
        fy = f"{y['q'][1]:.0f} ({y['q'][0]:.0f}–{y['q'][2]:.0f})" if y else "–"
        out.append(f"| {k} | {x['n']:,} | {x['q'][1]:.0f} ({x['q'][0]:.0f}–{x['q'][2]:.0f}) | {fy} |")
    return out


def counts_md(results: dict) -> str:
    rows = ["| Model | Count stations | Daily volumes r (MATSim / MobSlim) | Daily slope | "
            "Hourly r | Hours with GEH < 5 |", "|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        c = results.get(name, {}).get("day", {}).get("counts")
        if not c:
            continue
        a, b = c["matsim"], c["mobslim"]
        rows.append(f"| {results[name]['title']} | {c['stations']} | {a['daily_r']:.2f} / {b['daily_r']:.2f} | "
                    f"{a['daily_slope']:.2f} / {b['daily_slope']:.2f} | {a['hourly_r']:.2f} / {b['hourly_r']:.2f} | "
                    f"{100 * a['geh_under_5']:.0f}% / {100 * b['geh_under_5']:.0f}% |")
    return "\n".join(rows) + "\n"


def _smooth(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if len(y) < SMOOTH:
        return y
    k = np.ones(SMOOTH) / SMOOTH
    pad = np.r_[np.full(SMOOTH // 2, y[0]), y, np.full(SMOOTH // 2, y[-1])]
    return np.convolve(pad, k, mode="valid")[: len(y)]


def _style(ax, th):
    ax.tick_params(colors=th["muted"], labelsize=8)
    ax.grid(color=th["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("none")


def model_chart(m: dict, mode: str, path: Path) -> None:
    """Score against iterations, score against wall-clock time, car share against iterations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    runs = _runs(m)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    # the persons' score where every run has it (as MATSim's scorestats_person), else all agents'
    key = ("score_person" if all("score_person" in r["series"] for r in runs.values())
           else "score_executed")
    for slug, label in RUNS:
        r = runs.get(slug)
        if r is None:
            continue
        s = r["series"]
        color = th["matsim" if slug == "matsim" else "mobslim" if slug == "mobslim" else "adaptive"]
        it = np.asarray(s["iteration"], dtype=float)
        score = _smooth(s[key])
        axes[0].plot(it, score, color=color, linewidth=1.4, label=label)
        hours = np.cumsum(np.asarray(s["wall_s"], dtype=float)) / 3600.0
        axes[1].plot(hours, score, color=color, linewidth=1.4)
        car = s["shares"].get("car")
        if car is not None:
            axes[2].plot(it, 100 * np.asarray(car, dtype=float), color=color, linewidth=1.4)
    axes[0].set_xlabel("iteration", color=th["muted"], fontsize=8)
    axes[1].set_xlabel("wall-clock time [h] (the loop, without start-up)", color=th["muted"], fontsize=8)
    axes[2].set_xlabel("iteration", color=th["muted"], fontsize=8)
    axes[0].set_title("Persons' mean executed score" if key == "score_person" else "Mean executed score",
                      color=th["text"], fontsize=9, loc="left")
    axes[1].set_title("… against wall-clock time", color=th["text"], fontsize=9, loc="left")
    axes[2].set_title("Car share of all trips [%]", color=th["text"], fontsize=9, loc="left")
    for ax in axes:
        _style(ax, th)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               labelcolor=th["text"], fontsize=9)
    fig.text(0.01, 0.995, m["title"], color=th["text"], fontsize=11, va="top", fontweight="bold")
    fig.patch.set_alpha(0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def day_chart(m: dict, mode: str, path: Path) -> None:
    """The last day: the persons' departures per hour, the cars' speed per
    hour, and the car and pt shares per distance band; MATSim solid, MobSlim dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    day = m["day"]
    color = th["adaptive" if day.get("variant") == "adaptive" else "mobslim"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    for side, c, ls, label in (("matsim", th["matsim"], "-", "Java MATSim"),
                               ("mobslim", color, (0, (4, 2)), "MobSlim")):
        h = day["hourly"][side]
        hours = np.arange(len(h["departures"])) + 0.5
        axes[0].plot(hours, h["departures"], color=c, linestyle=ls, linewidth=1.4, label=label)
        speed = np.array([np.nan if v is None else v for v in h["car_kmh"]], dtype=float)
        axes[1].plot(hours, speed, color=c, linestyle=ls, linewidth=1.4)
        bands = day["distributions"][side]["bands"]
        x = np.arange(len(bands["trips"]))
        for k, marker in (("car", "o"), ("pt", "s")):
            sh = bands["share"].get(k)
            if sh:
                axes[2].plot(x, 100 * np.asarray(sh), color=c, linestyle=ls, marker=marker, markersize=3,
                             linewidth=1.2)
    edges = day["distributions"]["matsim"]["bands"]["edges"]
    axes[2].set_xticks(np.arange(len(edges) - 1),
                       [f"{edges[i]:g}–{edges[i + 1]:g}" if edges[i + 1] != "inf" else f"{edges[i]:g}+"
                        for i in range(len(edges) - 1)], fontsize=7)
    axes[0].set_title("Persons' trip departures per hour", color=th["text"], fontsize=9, loc="left")
    axes[1].set_title("Cars' mean speed per hour [km/h]", color=th["text"], fontsize=9, loc="left")
    axes[2].set_title("Car (●) and pt (■) share per distance band [%]", color=th["text"], fontsize=9, loc="left")
    axes[0].set_xlabel("hour of the day", color=th["muted"], fontsize=8)
    axes[1].set_xlabel("hour of the day", color=th["muted"], fontsize=8)
    axes[2].set_xlabel("straight-line distance [km]", color=th["muted"], fontsize=8)
    for ax in axes:
        _style(ax, th)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               labelcolor=th["text"], fontsize=9)
    fig.text(0.01, 0.995, f"{m['title']}: the last day", color=th["text"], fontsize=11, va="top",
             fontweight="bold")
    fig.patch.set_alpha(0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def counts_chart(results: dict, mode: str, path: Path) -> None:
    """Daily vehicles per count station: observed (x) against MATSim and MobSlim (y)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    models = [n for n in MODELS if results.get(n, {}).get("day", {}).get("counts")]
    if not models:
        return
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
    for ax, name in zip(axes.flat, models):
        c = results[name]["day"]["counts"]
        color = th["adaptive" if results[name]["day"].get("variant") == "adaptive" else "mobslim"]
        top = 1.0
        for side, col, mk, label in (("matsim", th["matsim"], "o", "Java MATSim"),
                                     ("mobslim", color, "^", "MobSlim")):
            xy = np.asarray(c[side]["daily"], dtype=float)
            top = max(top, float(xy.max()))
            ax.scatter(xy[:, 0], xy[:, 1], s=10, marker=mk, color=col, alpha=0.6, linewidths=0,
                       label=f"{label}: r = {c[side]['daily_r']:.2f}")
        top *= 1.05
        ax.plot([0, top], [0, top], color=th["muted"], linewidth=0.8, linestyle=(0, (4, 2)))
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"{results[name]['title']}: {c['stations']} count stations", color=th["text"],
                     fontsize=9, loc="left")
        ax.set_xlabel("vehicles a day, counted", color=th["muted"], fontsize=8)
        ax.set_ylabel("vehicles a day, simulated (scaled to 100%)", color=th["muted"], fontsize=8)
        ax.legend(frameon=False, labelcolor=th["text"], fontsize=8, loc="upper left")
        _style(ax, th)
    fig.patch.set_alpha(0)
    fig.tight_layout()
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def links_chart(results: dict, mode: str, path: Path) -> None:
    """Vehicles per road link on the last day, MATSim (x) against MobSlim (y), per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    models = [n for n in MODELS if results.get(n, {}).get("day")]
    if not models:
        return
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(models), figsize=(3.8 * len(models), 3.6), squeeze=False)
    for ax, name in zip(axes.flat, models):
        links = results[name]["day"]["links"]
        xy = np.asarray(links["sample"], dtype=float) + 1.0  # log axes: links no one used at 1
        top = max(10.0, float(xy.max())) * 1.3
        ax.scatter(xy[:, 0], xy[:, 1], s=3, color=th["mobslim"], alpha=0.35, linewidths=0)
        ax.plot([1, top], [1, top], color=th["muted"], linewidth=0.8, linestyle=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, top)
        ax.set_ylim(1, top)
        ax.set_title(f"{results[name]['title']}\nr = {links['r']:.2f}, slope {links['slope']:.2f}",
                     color=th["text"], fontsize=9, loc="left")
        ax.set_xlabel("vehicles + 1, MATSim", color=th["muted"], fontsize=8)
        ax.set_ylabel("vehicles + 1, MobSlim", color=th["muted"], fontsize=8)
        _style(ax, th)
    fig.patch.set_alpha(0)
    fig.tight_layout()
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    if not RESULTS.exists():
        print(f"no results at {RESULTS}; run `python -m showcase.openmodels.compare` first")
        return
    results = json.loads(RESULTS.read_text())
    GEN.mkdir(parents=True, exist_ok=True)
    STATIC.mkdir(parents=True, exist_ok=True)
    if "machine" in results:
        (GEN / "openmodels_machine.md").write_text(machine_md(results["machine"]))
    (GEN / "openmodels_headline.md").write_text(headline_md(results))
    (GEN / "openmodels_correctness.md").write_text(correctness_md(results))
    for name in MODELS:
        m = results.get(name)
        if not m:
            continue
        (GEN / f"openmodels_{name}.md").write_text(model_md(m))
        for mode in THEMES:
            model_chart(m, mode, STATIC / f"openmodels_{name}_{mode}.svg")
            if "hourly" in m.get("day", {}):
                day_chart(m, mode, STATIC / f"openmodels_{name}_day_{mode}.svg")
    (GEN / "openmodels_counts.md").write_text(counts_md(results))
    for mode in THEMES:
        links_chart(results, mode, STATIC / f"openmodels_links_{mode}.svg")
        counts_chart(results, mode, STATIC / f"openmodels_counts_{mode}.svg")
    print(f"wrote {GEN}/openmodels_*.md and {STATIC}/openmodels_*.svg")


if __name__ == "__main__":
    main()
