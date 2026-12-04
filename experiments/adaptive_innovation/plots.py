"""Figures and tables for docs/optimisation/adaptive.md, from results/.

    uv run python -m experiments.adaptive_innovation.plots

Writes ``docs/_static/showcase/adaptive_<figure>_{light,dark}.svg`` and
``docs/_generated/adaptive_*.md``. Colours: the docs' categorical palette in
fixed order (one per method, the same in every chart), the reference in
muted ink.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.adaptive_innovation.analysis import (
    FROZEN,
    ema,
    final_values,
    geh,
    metrics,
    volumes,
)
from experiments.adaptive_innovation.run import MODES, RESULTS, SEEDS
from showcase.weaving.report import GEN, SERIES, STATIC, THEMES

METHODS = [  # (key, label, run ids by seed, palette slot or None = reference ink)
    ("reference", "MATSim default", "reference_s{s}", None),
    ("fast", "MATSim fast", None, 0),
    ("ashare", "Adaptive share", "ashare_s{s}", 1),
    ("aagent", "Adaptive per-agent", "aagent_s{s}", 2),
]
STRATEGIES = [("reroute", "reroute"), ("time", "time mutation"), ("mode", "mode change")]


def done(r):
    return (RESULTS / r / "DONE").exists()


def ids(pattern):
    return [pattern.format(s=s) for s in SEEDS if done(pattern.format(s=s))]


def color(slot, mode):
    th = THEMES[mode]
    return th["muted"] if slot is None else SERIES[mode][slot]


def _style(ax, mode, grid_axis="y"):
    th = THEMES[mode]
    ax.grid(axis=grid_axis, color=th["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["muted"], length=0)
    ax.set_facecolor("none")


def _fig(w=7.0, h=3.4, **kw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    return plt.subplots(figsize=(w, h), **kw)


def _save(fig, name, mode):
    STATIC.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(STATIC / f"adaptive_{name}_{mode}.svg", format="svg", transparent=True)
    preview = os.environ.get("ADAPTIVE_PREVIEW")  # a directory: also write PNGs to look at
    if preview and mode == "light":
        fig.savefig(Path(preview) / f"adaptive_{name}.png", format="png", dpi=110, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _legend(ax, mode, **kw):
    th = THEMES[mode]
    return ax.legend(frameon=False, labelcolor=th["text"], fontsize=8, **kw)


# --------------------------------------------------------------- figure 1

def iterations_to_result(report: dict, frozen: dict) -> dict:
    """Per method: per seed (iterations, equivalent)."""
    by_run = {r["run"]: r for r in report["runs"]}
    out = {}
    for key in ("fast_sweep", "fast100_sweep"):
        out[key] = {int(n): [(v["run"], v["equivalent"]) for v in s["verdicts"]]
                    for n, s in frozen.get(key, {}).items()}
    for key, _, pattern, _ in METHODS:
        if pattern is None:
            continue
        out[key] = [(by_run[r]["iterations"], by_run[r]["equivalent"]) for r in ids(pattern)
                    if r in by_run]
    return out


def fig_iterations(report, frozen, mode):
    th = THEMES[mode]
    res = iterations_to_result(report, frozen)
    fig, ax = _fig(7.0, 3.0)
    rows = [("MATSim default", res.get("reference", []), None),
            ("MATSim fast", "fast100_sweep", 0), ("MATSim fast, 5% tail", "fast_sweep", 0),
            ("Adaptive share", res.get("ashare", []), 1),
            ("Adaptive per-agent", res.get("aagent", []), 2)]
    for y, (label, points, slot) in enumerate(rows[::-1]):
        c = color(slot, mode)
        if isinstance(points, str):
            best = frozen.get(points.replace("_sweep", "") + "_best_length")
            for n, verdicts in sorted(res[points].items()):
                ok = all(e for _, e in verdicts)
                ax.scatter([n], [y], s=46, marker="o", facecolor=c if ok else "none",
                           edgecolor=c, linewidth=1.5, zorder=3)
            if best:
                ax.annotate(f"shortest equivalent: {best}", (best, y), xytext=(0, 9),
                            textcoords="offset points", ha="center", color=th["text"], fontsize=7.5)
            continue
        for n, ok in points:
            ax.scatter([n], [y], s=46, marker="o", facecolor=c if ok else "none", edgecolor=c,
                       linewidth=1.5, zorder=3)
        if points:
            ns = [n for n, _ in points]
            if label == "MATSim default":
                ns = [n for n, _ in points]
            ax.annotate(f"{np.mean(ns):.0f}", (max(ns), y), xytext=(8, -3),
                        textcoords="offset points", color=th["text"], fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], color=th["text"])
    ax.set_xscale("log")
    ax.set_xlim(60, 4500)
    ax.set_xticks([100, 200, 300, 600, 1000, 3000])
    ax.set_xticklabels(["100", "200", "300", "600", "1,000", "3,000"])
    ax.set_xlabel("iterations (log scale); filled: equivalent to MATSim default, open: not",
                  color=th["muted"])
    _style(ax, mode, "x")
    _save(fig, "iterations", mode)


# --------------------------------------------------------------- figure 2

def fast_length(frozen) -> int:
    """The fast100 length shown: the shortest equivalent one, else the one
    closest to the reference's score."""
    if frozen.get("fast100_best_length"):
        return frozen["fast100_best_length"]
    sweep = frozen.get("fast100_sweep", {})
    return int(min(sweep, key=lambda n: np.mean([abs(v["diff"]["score"]) for v in sweep[n]["verdicts"]])))


def fig_scores(frozen, mode):
    th = THEMES[mode]
    fig, ax = _fig()
    mean, tol = frozen["mean"]["score"], frozen["tol"]["score"]
    ax.axhspan(mean - tol, mean + tol, color=th["muted"], alpha=0.15, lw=0)
    ax.text(1.2, mean + tol, " MATSim default, final ± tolerance", va="bottom", color=th["muted"],
            fontsize=7.5)
    best = fast_length(frozen)
    series = [("MATSim default", "reference_s{s}", None, "--"),
              (f"MATSim fast ({best})", f"fast100_L{best}_s{{s}}", 0, "-"),
              ("Adaptive share", "ashare_s{s}", 1, "-"),
              ("Adaptive per-agent", "aagent_s{s}", 2, "-")]
    for label, pattern, slot, ls in series:
        runs = ids(pattern)
        for k, r in enumerate(runs):
            m = metrics(r)
            ax.plot(m["iteration"] + 1, m["score_exec_mean"], color=color(slot, mode), lw=1.6 if k == 0 else 1.0,
                    ls=ls, alpha=1.0 if k == 0 else 0.45, label=label if k == 0 else None)
    ax.set_xscale("log")
    lo = mean - 8 * tol
    ax.set_ylim(lo, mean + 3 * tol)
    ax.set_xlabel("iteration (log scale)", color=th["muted"])
    ax.set_ylabel("mean executed score", color=th["muted"])
    _style(ax, mode)
    _legend(ax, mode, loc="lower right")
    _save(fig, "scores", mode)


# --------------------------------------------------------------- figure 3

def fig_share(mode):
    th = THEMES[mode]
    fig, axes = _fig(7.0, 3.6, nrows=2, sharex=True)
    for ax, (label, pattern, slot) in zip(axes, [("Adaptive share", "ashare_s{s}", 1),
                                                 ("Adaptive per-agent", "aagent_s{s}", 2)]):
        runs = ids(pattern)
        for k, r in enumerate(runs):
            m = metrics(r)
            ax.plot(m["iteration"], m["share"], color=color(slot, mode), lw=1.6 if k == 0 else 1.0,
                    alpha=1.0 if k == 0 else 0.45, label=label if k == 0 else None)
            if k == 0:
                for phase, alpha in (("cool", 0.12), ("select", 0.24)):
                    it = m.loc[m["phase"].isin([phase] + (["done"] if phase == "select" else [])), "iteration"]
                    if len(it):
                        ax.axvspan(it.min(), it.max() + 1, color=th["muted"], alpha=alpha, lw=0)
                        ax.text((it.min() + it.max()) / 2, 0.41, phase, ha="center", va="top",
                                color=th["muted"], fontsize=7)
        ax.axhline(0.04, color=th["muted"], lw=1, ls="--")
        ax.set_ylim(0, 0.42)
        ax.set_ylabel("innovation share", color=th["muted"])
        _style(ax, mode)
        _legend(ax, mode, loc="upper right")
    axes[0].text(1, 0.045, "MATSim default (4%)", color=th["muted"], fontsize=7, va="bottom")
    axes[1].set_xlabel("iteration (seed 1 shaded: cooling, select-only)", color=th["muted"])
    _save(fig, "share", mode)


# --------------------------------------------------------------- figure 4

def fig_gain_drift(frozen, mode):
    th = THEMES[mode]
    best = fast_length(frozen)
    runs = [("MATSim default (4%)", "reference_s1", 3000), (f"MATSim fast (30%, {best})", f"fast100_L{best}_s1", best)]
    fig, axes = _fig(7.0, 3.2, ncols=2, sharey=True)
    for ax, (title, r, xmax) in zip(axes, runs):
        if not done(r):
            continue
        m = metrics(r)
        m = m[(m["iteration"] >= 1) & (m["iteration"] <= xmax)]
        for (key, label), slot in zip(STRATEGIES, (3, 4, 5)):
            col = f"{key}_gain_mean"
            if col in m:
                raw = m[col].to_numpy()
                ax.plot(m["iteration"], np.where(np.isnan(raw), np.nan, ema(raw, 0.1)),
                        color=SERIES[mode][slot], lw=1.6,
                        label=f"gain: {label}")
        ax.plot(m["iteration"], ema(m["drift_abs_mean"].to_numpy(), 0.1), color=th["text"], lw=1.6,
                ls="--", label="drift (re-run plans)")
        ax.set_yscale("log")
        ax.set_title(title, color=th["text"], fontsize=9, loc="left")
        ax.set_xlabel("iteration", color=th["muted"])
        _style(ax, mode)
    axes[0].set_ylabel("utils per agent (EMA)", color=th["muted"])
    _legend(axes[1], mode, loc="upper right")
    _save(fig, "gain_drift", mode)


# --------------------------------------------------------------- figure 5

def fig_final(report, frozen, mode):
    th = THEMES[mode]
    by_run = {r["run"]: r for r in report["runs"]}
    best = fast_length(frozen)
    groups = [("MATSim default", "reference_s{s}", None), (f"MATSim fast ({best})", f"fast100_L{best}_s{{s}}", 0),
              ("Adaptive share", "ashare_s{s}", 1), ("Adaptive per-agent", "aagent_s{s}", 2)]
    fig, axes = _fig(7.0, 3.0, ncols=len(MODES) + 1)
    for j, m in enumerate(MODES):
        ax = axes[j]
        ref, tol = frozen["mean"][f"share_{m}"], frozen["tol"][f"share_{m}"]
        ax.axhspan(ref - tol, ref + tol, color=th["muted"], alpha=0.15, lw=0)
        for x, (label, pattern, slot) in enumerate(groups):
            vals = [final_values(r)[f"share_{m}"] for r in ids(pattern)]
            ax.scatter([x] * len(vals), vals, color=color(slot, mode), s=24, zorder=3)
        ax.set_title(f"{m} share", color=th["text"], fontsize=8.5, loc="left")
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(groups) - 0.4)
        _style(ax, mode)
    ax = axes[-1]
    for x, (label, pattern, slot) in enumerate(groups):
        vals = [by_run[r]["geh_share"] for r in ids(pattern) if r in by_run]
        ax.scatter([x] * len(vals), vals, color=color(slot, mode), s=24, zorder=3, label=label)
    ax.axhline(frozen["geh_share_min"], color=th["muted"], lw=1, ls="--")
    ax.set_title("links GEH < 5", color=th["text"], fontsize=8.5, loc="left")
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    _style(ax, mode)
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               labelcolor=th["text"], fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _save(fig, "final", mode)


# --------------------------------------------------------------- figure 6

def fig_modeonly(mode):
    th = THEMES[mode]
    r = "aagent_gmodeonly_s1"
    if not done(r):
        return
    m = metrics(r)
    fig, ax = _fig(7.0, 3.0)
    total = sum(m[f"{k}_n"].fillna(0) for k, _ in STRATEGIES)
    for (key, label), slot in zip(STRATEGIES, (3, 4, 5)):
        share = (m[f"{key}_n"].fillna(0) / total.replace(0, np.nan))
        ax.plot(m["iteration"], pd.Series(share).rolling(3, min_periods=1).mean(),
                color=SERIES[mode][slot], lw=1.8, label=label)
    ax.axhline(1 / 3, color=th["muted"], lw=1, ls="--")
    ax.text(m["iteration"].max(), 1 / 3, " uniform", color=th["muted"], fontsize=7, va="center")
    ax.set_ylim(0, 1)
    ax.set_xlabel("iteration", color=th["muted"])
    ax.set_ylabel("share of innovations", color=th["muted"])
    _style(ax, mode)
    _legend(ax, mode, loc="upper right")
    _save(fig, "modeonly", mode)


# ------------------------------------------------------------------ tables

def tables(report, frozen) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    res = iterations_to_result(report, frozen)
    by_run = {r["run"]: r for r in report["runs"]}
    lines = ["| Method | Iterations to result (per seed) | Equivalent | Wall-clock (per seed) |",
             "|---|---|---|---|"]

    def wall(pattern):
        return ", ".join(f"{by_run[r]['wall_s'] / 60:.0f} min" for r in ids(pattern)
                         if r in by_run and by_run[r].get("wall_s"))

    ref = res.get("reference", [])
    lines.append(f"| MATSim default | {', '.join(f'{n:,}' for n, _ in ref)} | reference | {wall('reference_s{s}')} |")
    best = frozen.get("fast100_best_length")
    if best:
        lines.append(f"| MATSim fast | {best:,} (shortest length equivalent for every seed) | "
                     f"{sum(e for _, e in res['fast100_sweep'][best])}/3 | {wall(f'fast100_L{best}_s{{s}}')} |")
    else:
        n_eq = sum(e for v in res["fast100_sweep"].values() for _, e in v)
        n_all = sum(len(v) for v in res["fast100_sweep"].values())
        lengths = ", ".join(f"{n:,}" for n in sorted(res["fast100_sweep"]))
        lines.append(f"| MATSim fast | none of {lengths} equivalent for every seed | "
                     f"{n_eq}/{n_all} runs | - |")
    for key, label in (("ashare", "Adaptive share"), ("aagent", "Adaptive per-agent")):
        pts = res.get(key, [])
        if pts:
            lines.append(f"| {label} | {', '.join(f'{n:,}' for n, _ in pts)} | "
                         f"{sum(e for _, e in pts)}/{len(pts)} | {wall(key + '_s{s}')} |")
    (GEN / "adaptive_headline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["| Run | Iterations | Score | Car | PT | Walk | Links GEH < 5 | Equivalent |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["runs"]:
        if r["run"].startswith(("reference", "fast100", "ashare", "aagent")) and "_g" not in r["run"]:
            lines.append(f"| `{r['run']}` | {r['iterations']:,} | {r['score']:.3f} | {r['share_car']:.3f} | "
                         f"{r['share_pt']:.3f} | {r['share_walk']:.3f} | {r['geh_share']:.1%} | "
                         f"{'yes' if r['equivalent'] else 'no'} |")
    (GEN / "adaptive_runs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    t = frozen["tol"]
    mn = frozen["mean"]
    lines = ["| Measure | MATSim default (mean of 3 seeds) | Tolerance |", "|---|---|---|",
             f"| Mean executed score | {mn['score']:.3f} | ± {t['score']:.3f} |"]
    for m in MODES:
        lines.append(f"| {m} share | {mn[f'share_{m}']:.3f} | ± {t[f'share_{m}']:.3f} |")
    lines.append(f"| Link volumes | mean of the 3 seeds | ≥ {frozen['geh_share_min']:.0%} of links with GEH < 5 |")
    (GEN / "adaptive_tolerances.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    frozen = json.loads(FROZEN.read_text())
    report = json.loads((RESULTS / "report.json").read_text())
    tables(report, frozen)
    for mode in ("light", "dark"):
        fig_iterations(report, frozen, mode)
        fig_scores(frozen, mode)
        fig_gain_drift(frozen, mode)
        fig_final(report, frozen, mode)
        if ids("ashare_s{s}") or ids("aagent_s{s}"):
            fig_share(mode)
        fig_modeonly(mode)
    print(f"wrote {STATIC}/adaptive_*.svg and {GEN}/adaptive_*.md")


if __name__ == "__main__":
    main()
