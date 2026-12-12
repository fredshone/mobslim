"""Figures for docs/optimisation/adaptive.md, from results/ (v14).

    uv run python -m experiments.adaptive_innovation.plots

Writes ``docs/_static/showcase/adaptive_<figure>_{light,dark}.svg``. The
adaptive methods load the network as their best plans would while they
innovate; the baseline and the naive methods are run as MATSim would
(``_nw``: everyone loads it; the loading figures compare the two). Every
run is measured against the baseline's limit:
MATSim's Sioux Falls strategies, innovation annealed linearly from 4% to 0
over 500 to 8,000 iterations, then 100 select-only, and the value each
measure approaches as that length grows (``analysis.limits``; trip
durations, which show no limit yet: the 8,000-iteration runs). The
reference is drawn the same way everywhere: a dashed ink line, shaded +-1
standard error (or the longest runs' range). The figures follow the page:

* ``baseline_lengths``, ``baseline_convergence``: the baseline's lengths
  and its limit;
* ``naive_scores``, ``naive_final``: the naive methods (fixed 5%, 10%,
  15%, annealed 30% -> 0%, 1,000 iterations);
* ``efficiency``, ``results_iterations``, ``results_final``: the best naive
  method, Adaptive share and Adaptive per kind against the baseline;
* ``share``, ``gain_noise``, ``stopping``: how Adaptive share sets its
  share and when it stops;
* ``kind_detail``: Adaptive per kind, by kind;
* ``loading_iterations``, ``loading_final``, ``load_rules``: the naive
  methods with and without the best plans' load.

With ``ADAPTIVE_PREVIEW`` set to a directory, PNG previews are written there too.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.adaptive_innovation.analysis import (
    C_GRID,
    NO_LIMIT,
    baseline_equivalent,
    baseline_runs,
    final_values,
    fit_asymptote,
    limits,
    metrics,
    scenario_of,
    suffix,
)
from experiments.adaptive_innovation.run import (
    RESULTS,
    SEEDS,
    SELECT_TAIL,
    parse_run_id,
)
from showcase.weaving.report import SERIES, STATIC, THEMES

LENGTH = 1000
BASELINE_1K = "baseline_L1100_nw_s{s}"  # the baseline annealed over 1,000 (+100 select-only)
PERSONS = 84110  # Sioux Falls
# the naive methods, 1,000 iterations: (run prefix, label, palette slot)
NAIVE = [
    ("fixed5", "5% innovation", 6),
    ("fixed10", "10% innovation", 5),
    ("fixed15", "15% innovation", 3),
    ("anneal0", "Annealed 30% → 0%", 7),
]
# the adaptive methods (aged gain, against the placebos; stop by themselves):
# (label, run pattern, palette slot)
# the innovation stop: gain not significantly above the placebos' and the placebos' not
# falling, for one plan change per agent (see adaptive_runs)
SHARE_RUN = "share-ratio-churnclock-ztest-cap50_L1500_s{s}"
KIND_RUN = "kind-ratio-churnclock-ztest-cap50_L1500_s{s}"
ADAPTIVE = [("Adaptive share", SHARE_RUN, 0), ("Adaptive per kind", KIND_RUN, 1)]
# Open Berlin: both stop tests (the z test stops at once there; see the docs)
MEAN_RUNS = [("Adaptive share, mean test", "share-ratio-churnclock-cap50_L1500_s{s}", 0),
             ("Adaptive per kind, mean test", "kind-ratio-churnclock-cap50_L1500_s{s}", 1)]
# scenarios whose baseline lengths don't reach its limit: no limit is drawn
UNCONVERGED = ("berlin1pct", "berlin10pct")
KINDS = [("reroute", "reroute"), ("time", "time"), ("mode", "mode")]
# final distances: (report key, column title, scale)
FINAL = [
    ("d_score", "score", 1.0),
    ("d_share_car", "car share (pp)", 100.0),
    ("d_trip_time", "trip duration (%)", 100.0),
    ("d_trip_dist", "trip distance (%)", 100.0),
]
CAR_TRIPS = ("d_trip_time_car", "car trip duration (%)", 100.0)
SMOOTH = 9  # centred rolling mean over iterations
FINAL_KEY = {"score_exec_mean": "score", "mode_share_car": "share_car", "trip_time_mean": "trip_time",
             "trip_dist_mean": "trip_dist", "trip_time_car": "trip_time_car"}
LIMIT_NOTE = "dashed: the baseline's limit (trip times: its 8,000-iteration runs)"


def done(r):
    return (RESULTS / r / "DONE").exists()


def ids(pattern):
    return [pattern.format(s=s) for s in SEEDS if done(pattern.format(s=s))]


# the naive methods run as MATSim would: everyone loading the network, no
# best plans' load (the loading section compares the two)
NAIVE_LOAD = False


def naive_pattern(prefix, weights=NAIVE_LOAD):
    return f"{prefix}_L{LENGTH}{'' if weights else '_nw'}_s{{s}}"


def color(slot, mode):
    th = THEMES[mode]
    return th["text"] if slot == "ink" else SERIES[mode][slot]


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
    fig.savefig(STATIC / f"adaptive_{name}_{mode}.svg", format="svg", transparent=True)
    preview = os.environ.get("ADAPTIVE_PREVIEW")  # a directory: also write PNGs to look at
    if preview and mode == "light":
        fig.savefig(Path(preview) / f"adaptive_{name}.png", format="png", dpi=110, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _fig_legend(fig, handles, labels, mode, ncol=3, y=0.0):
    th = THEMES[mode]
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, labelcolor=th["text"],
               fontsize=8, bbox_to_anchor=(0.5, y))


def _smooth(y):
    return pd.Series(np.asarray(y, dtype=float)).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()


def _seed_mean(pattern, col, common=False):
    """``(iterations from 1, mean over seeds)`` of a metrics column, or
    ``None``; with ``common``, only the iterations every seed ran."""
    runs = [metrics(r).set_index("iteration")[col] for r in ids(pattern)]
    if not runs:
        return None
    y = pd.concat(runs, axis=1)
    y = (y.dropna(how="any") if common else y).mean(axis=1)
    return y.index.to_numpy() + 1, y.to_numpy()


@lru_cache(maxsize=None)
def _finals(pattern) -> pd.DataFrame:
    return pd.DataFrame([final_values(r) for r in ids(pattern)])


def _ylim(ax, values, lo_q=0.005, hi_q=0.995):
    v = np.concatenate([np.atleast_1d(np.asarray(x, dtype=float)) for x in values])
    v = v[np.isfinite(v)]
    if len(v):
        lo, hi = np.quantile(v, lo_q), np.quantile(v, hi_q)
        pad = 0.08 * (hi - lo or abs(hi) or 1.0)
        ax.set_ylim(lo - pad, hi + pad)


def _limit(key, scale=1.0):
    """The reference for a final measure (``analysis.limits``): ``(value,
    half-width of its band)``, scaled."""
    lim = limits()[key]
    return lim["value"] * scale, lim["se"] * abs(scale)


def _limit_h(ax, mode, key, scale):
    """The baseline's limit (dashed), shaded +-1 s.e., across the panel;
    returns the line (for the legend) and the band."""
    th = THEMES[mode]
    v, se = _limit(key, scale)
    ax.axhspan(v - se, v + se, color=th["muted"], alpha=0.15, lw=0, zorder=0)
    line = ax.axhline(v, color=th["text"], lw=1.0, ls=(0, (4, 2)), zorder=1)
    return line, [v - se, v + se]


def _show(ax, band):
    """Widen the y range to keep ``band`` (the limit's) in view."""
    lo, hi = ax.get_ylim()
    pad = 0.04 * (hi - lo)
    ax.set_ylim(min(lo, band[0] - pad), max(hi, band[1] + pad))


def _end_marker(ax, pattern, key, scale, xmax, c):
    """A run's final value (mean of seeds), as a dot at ``xmax``."""
    f = _finals(pattern)
    if len(f):
        y = f[key].mean() * scale
        ax.scatter([xmax], [y], color=c, s=22, lw=0, zorder=5, clip_on=False)
        return y
    return None


def _best_naive(report=None, tail: str = "") -> tuple:
    """The naive method (as MATSim would run it) with the best mean final
    score (``tail``: a scenario's run id suffix)."""
    return max(NAIVE, key=lambda m: _finals(naive_pattern(m[0]) + tail)["score"].mean()
               if ids(naive_pattern(m[0]) + tail) else -np.inf)


# ------------------------------------------------------- over the iterations

def _lines_over_iterations(mode, name, lines, cols, xmax, note, ncol=2, shade=True, logx=False):
    """One panel per measure (``cols``: (metrics column, title, scale)), one
    line per run set (``lines``: (label, pattern, colour)), mean of seeds,
    smoothed, with a dot at its final value; the limit as everywhere."""
    th = THEMES[mode]
    fig, axes = _fig(7.6, 3.4, ncols=len(cols), squeeze=False)
    axes = axes[0]
    handles = {}
    for ax, (col, title, scale) in zip(axes, cols):
        _style(ax, mode)
        h, band = _limit_h(ax, mode, FINAL_KEY[col], scale)
        handles.setdefault("the baseline's limit", h)
        late = []
        for label, pattern, c in lines:
            xy = _seed_mean(pattern, col, common=True)
            if xy is None:
                continue
            y = _smooth(xy[1] * scale)
            (h,) = ax.plot(xy[0], y, color=c, lw=1.2)
            handles.setdefault(label, h)
            late.append(y[xy[0] >= (10 if logx else 30)])
            end = np.mean([len(metrics(r)) for r in ids(pattern)])
            _end_marker(ax, pattern, FINAL_KEY[col], scale, end, c)
        _ylim(ax, late)
        _show(ax, band)
        if shade:
            ax.axvspan(xmax - SELECT_TAIL, xmax, color=th["muted"], alpha=0.08, lw=0)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([10, 100, 1000])
            ax.minorticks_off()
            ax.set_xlim(10, xmax * 1.15)
        else:
            ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("iteration" + (" (log scale)" if logx else ""), color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.27, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=ncol, y=0.07)
    fig.text(0.5, 0.01, note, color=th["muted"], fontsize=7.5, ha="center")
    _save(fig, name, mode)


def fig_naive_scores(mode):
    """Mean executed score over iterations (mean of seeds): the naive
    methods over 1,000, against the baseline's limit."""
    th = THEMES[mode]
    fig, ax = _fig(7.0, 3.3)
    _style(ax, mode)
    h, band = _limit_h(ax, mode, "score", 1.0)
    handles = {"the baseline's limit": h}
    late = [band]
    xmax = LENGTH
    lines = [(label, naive_pattern(p), color(slot, mode), LENGTH) for p, label, slot in NAIVE]
    for label, pattern, c, end in lines:
        xy = _seed_mean(pattern, "score_exec_mean")
        if xy is None:
            continue
        y = _smooth(xy[1])
        (h,) = ax.plot(xy[0], y, color=c, lw=1.2)
        handles.setdefault(label, h)
        late.append(y[xy[0] >= 50])
        _end_marker(ax, pattern, "score", 1.0, end, c)
    ax.axvspan(LENGTH - SELECT_TAIL, LENGTH, color=th["muted"], alpha=0.08, lw=0)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("iteration (shaded: the last 100, select-only)", color=th["muted"], fontsize=8)
    _ylim(ax, late, 0.002, 1.0)
    ax.set_ylabel("mean executed score", color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=3)
    _save(fig, "naive_scores", mode)


def fig_loading_iterations(mode):
    """15% innovation with and without the best plans' load."""
    th = THEMES[mode]
    lines = [("15% innovation, everyone loading the network", naive_pattern("fixed15", False), th["muted"]),
             ("15% innovation, the best plans' load", naive_pattern("fixed15", True), color(3, mode))]
    cols = [("score_exec_mean", "mean executed score", 1.0), ("mode_share_car", "car share", 1.0),
            ("trip_time_car", "car trip (min)", 1 / 60)]
    _lines_over_iterations(mode, "loading_iterations", lines, cols, LENGTH,
                           f"Mean of 3 seeds; dots: final values; {LIMIT_NOTE}; "
                           "light shading: select-only, no load")


def fig_results_iterations(report, mode):
    """The best naive method and the adaptive methods over their iterations
    (mean of seeds, while every seed runs; dots: final values, where each
    run ends)."""
    p, label, slot = _best_naive(report)
    lines = [(f"best naive: {label}", naive_pattern(p), color(slot, mode))]
    lines += [(lab, pattern, color(c, mode)) for lab, pattern, c in ADAPTIVE]
    cols = [("score_exec_mean", "mean executed score", 1.0), ("mode_share_car", "car share", 1.0),
            ("trip_time_mean", "trip (min)", 1 / 60), ("trip_dist_mean", "trip (km)", 1 / 1000)]
    _lines_over_iterations(mode, "results_iterations", lines, cols, LENGTH + SELECT_TAIL,
                           f"Mean of 3 seeds; dots: final values, where the runs end; {LIMIT_NOTE}",
                           ncol=3, shade=False, logx=True)


# ------------------------------------------------------------ final values

def _forest(report, mode, name, rows, cols, note):
    """Final distances from the baseline's limit: one column per measure,
    one row per setup. ``rows``: (label, pattern, colour, bold, before):
    seeds as small dots, their mean as a large one; with ``before`` (another
    pattern) an arrow from its mean (hollow) to this one. The limit: 0,
    dashed, shaded +-1 s.e."""
    th = THEMES[mode]
    by_run = {r["run"]: r for r in report["runs"]}
    height = 0.3 * len(rows) + 1.45
    fig, axes = _fig(7.6, height, ncols=len(cols), sharey=True)
    y = np.arange(len(rows))[::-1]

    def vals(pattern, key, scale):
        return [by_run[r][key] * scale for r in ids(pattern) if r in by_run]

    for ax, (key, title, scale) in zip(axes, cols):
        _style(ax, mode, grid_axis="x")
        ref, se = _limit(key[2:])  # d_<measure>: relative for trips (see analysis.distances)
        half = se / ref * scale if key.startswith("d_trip") else se * scale
        ax.axvspan(-half, half, color=th["muted"], alpha=0.15, lw=0, zorder=0)
        ax.axvline(0, color=th["text"], lw=1.0, ls=(0, (4, 2)), zorder=1)
        for yi, (_, pattern, c, _, before) in zip(y, rows):
            v = vals(pattern, key, scale)
            if not v:
                continue
            if before is not None:
                a = vals(before, key, scale)
                if a:
                    ax.annotate("", xy=(np.mean(v), yi), xytext=(np.mean(a), yi),
                                arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.0, "alpha": 0.7,
                                            "shrinkA": 4, "shrinkB": 4})
                    ax.scatter([np.mean(a)], [yi], facecolors="none", edgecolors=c, s=30, lw=1.1, zorder=3)
            ax.scatter(v, [yi] * len(v), color=c, s=10, alpha=0.4, lw=0, zorder=3)
            ax.scatter([np.mean(v)], [yi], color=c, s=36, lw=0, zorder=4)
        ax.set_title(title, color=th["text"], fontsize=8, loc="left", wrap=True)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], color=th["text"], fontsize=8)
    for lab, row in zip(axes[0].get_yticklabels(), rows):
        if row[3]:
            lab.set_fontweight("bold")
    axes[0].set_ylim(-0.7, len(rows) - 0.3)
    fig.tight_layout(rect=(0, 0.6 / height, 1, 1))
    fig.text(0.01, 0.06 / height, "Difference from the baseline's limit (0, dashed; shaded: ±1 s.e.; trip durations: from the "
             "8,000-iteration runs, shaded: their range).\n" + note,
             color=th["muted"], fontsize=7.5, linespacing=1.4)
    _save(fig, name, mode)


def fig_naive_final(report, mode):
    best = _best_naive(report)
    rows = [(label, naive_pattern(p), color(slot, mode), (p, label, slot) == best, None)
            for p, label, slot in NAIVE]
    _forest(report, mode, "naive_final", rows, FINAL,
            "Large dots: mean of 3 seeds; bold: the best naive method.")


def fig_loading_final(report, mode):
    rows = [(label, naive_pattern(p, True), color(slot, mode), False, naive_pattern(p, False))
            for p, label, slot in NAIVE]
    _forest(report, mode, "loading_final", rows, [FINAL[0], FINAL[1], FINAL[2], CAR_TRIPS],
            "Hollow: everyone loading the network; filled: the best plans' load.")


def fig_results_final(report, mode):
    p, label, slot = _best_naive(report)
    rows = [(f"best naive: {label}", naive_pattern(p), color(slot, mode), False, None)]
    rows += [(lab, pattern, color(c, mode), lab == "Adaptive share", None) for lab, pattern, c in ADAPTIVE]
    _forest(report, mode, "results_final", rows, FINAL,
            "Large dots: mean of 3 seeds; the adaptive methods stop by themselves.")


# ------------------------------------------------------ how the share is set

def _innovating(run):
    """A run's metrics while it is still innovating (before cool/select)."""
    m = metrics(run)
    stop = m.index[m["phase"] != "innovate"]
    return m.iloc[: stop[0]] if len(stop) else m


def _select_start(run):
    """``(first select-only iteration, the placebos' gain when innovation
    stopped)`` of an aged run."""
    m = metrics(run)
    sel = m.index[m["phase"] != "innovate"]
    k = int(sel[0])
    return int(m.loc[k, "iteration"]), float(m.loc[k - 1, "policy_null"])


SHARE_XMAX = 200


def fig_share(report, mode):
    """The share innovating over iterations: Adaptive share's seeds against
    the best naive method and the baseline annealed over 1,000."""
    th = THEMES[mode]
    fig, ax = _fig(7.0, 3.0)
    _style(ax, mode)
    p, label, slot = _best_naive(report)
    for lab, pattern, c in [("baseline, 4% → 0% over 1,000", BASELINE_1K, th["muted"]),
                            (f"best naive: {label}", naive_pattern(p), color(slot, mode))]:
        xy = _seed_mean(pattern, "share")
        if xy is not None:
            ax.plot(xy[0] - 1, xy[1], color=c, lw=1.2, label=lab)
    for n, r in enumerate(ids(SHARE_RUN)):
        m = metrics(r)
        ax.plot(m["iteration"], m["share"], color=color(0, mode), lw=1.0, alpha=0.9,
                label="Adaptive share (each seed)" if n == 0 else None)
        ax.scatter([m["iteration"].iloc[-1]], [0], color=color(0, mode), s=14, lw=0, zorder=5, clip_on=False)
    ax.set_xlim(0, SHARE_XMAX)
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("share of agents innovating", color=th["muted"], fontsize=8)
    ax.set_xlabel(f"iteration (dots: where each Adaptive share seed ends; the others run to "
                  f"{LENGTH:,} and {LENGTH + SELECT_TAIL:,})", color=th["muted"], fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _fig_legend(fig, handles, labels, mode, ncol=3)
    _save(fig, "share", mode)


def _churn(m):
    """The churn rate (logged as ``policy_clock`` before it was renamed)."""
    return m["policy_churn"] if "policy_churn" in m else m["policy_clock"]


def fig_gain_noise(mode):
    """What Adaptive share sees, each seed: (a) the aged gain against the
    placebos' gain (log scale); (b) the share, gain / (gain + placebos'),
    and the churn rate (the share of agents running a different plan than last
    iteration). Dotted: each seed's innovation stop."""
    th = THEMES[mode]
    fig, axes = _fig(7.6, 3.2, ncols=2, sharex=True)
    handles = {}
    for r in ids(SHARE_RUN):
        m = metrics(r)
        x = m["iteration"]
        stop, _ = _select_start(r)
        for lab, y, c, ax, ls in [("gain", m["policy_gain"], color(0, mode), axes[0], "-"),
                                  ("placebos' gain (noise)", m["policy_null"], th["muted"], axes[0], "-"),
                                  ("share innovating", m["share"], color(2, mode), axes[1], "-"),
                                  ("churn: share changing plan", _churn(m), color(3, mode), axes[1],
                                   (0, (3, 1.5)))]:
            (h,) = ax.plot(x, y, color=c, lw=0.9, ls=ls, alpha=0.9)
            handles.setdefault(lab, h)
        for ax in axes:
            ax.axvline(stop, color=th["muted"], lw=0.8, ls=(0, (1, 2)))
    axes[0].set_yscale("log")
    axes[0].set_ylabel("utils per innovation", color=th["muted"], fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    xmax = max(len(metrics(r)) for r in ids(SHARE_RUN))
    for ax, title in zip(axes, ("(a) gain and noise", "(b) share and churn")):
        _style(ax, mode)
        ax.set_xlim(0, xmax)
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("iteration (3 seeds; dotted: innovation stops)", color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=4)
    _save(fig, "gain_noise", mode)


def fig_stopping(mode):
    """Adaptive share either side of the innovation stop, each seed: (a) the
    placebos' gain as a multiple of its value when innovation stopped (the
    floor; log scale), (b) the mean executed score. Dots: where each run
    ends (no longer significantly above the floor)."""
    th = THEMES[mode]
    fig, axes = _fig(7.6, 3.1, ncols=2, sharex=True)
    before = 60
    xmax = 10
    lows = []
    for r in ids(SHARE_RUN):
        m = metrics(r)
        stop, floor = _select_start(r)
        x = m["iteration"].to_numpy() - stop
        keep = (x >= -before) & (m["iteration"].to_numpy() >= 2)  # measured from iteration 2
        z = m["policy_null"].to_numpy() / floor
        y = m["score_exec_mean"].to_numpy()
        axes[0].plot(x[keep], z[keep], color=color(0, mode), lw=1.0)
        axes[0].scatter([x[-1]], [z[-1]], color=color(0, mode), s=16, lw=0, zorder=5)
        axes[1].plot(x[keep], y[keep], color=color(0, mode), lw=1.0)
        axes[1].scatter([x[-1]], [y[-1]], color=color(0, mode), s=16, lw=0, zorder=5)
        xmax = max(xmax, x[-1])
        lows.append(np.nanmin(y[keep]))
    axes[0].set_yscale("log")
    axes[0].axhline(1, color=th["text"], lw=0.9, ls=(0, (4, 2)))
    _limit_h(axes[1], mode, "score", 1.0)
    for ax, title in zip(axes, ("(a) placebos' gain ÷ its value at the stop", "(b) mean executed score")):
        _style(ax, mode)
        ax.axvline(0, color=th["muted"], lw=0.8)
        ax.set_xlim(-before, xmax + 5)
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("iterations since innovation stopped (3 seeds)", color=th["muted"], fontsize=8)
    axes[1].set_ylim(min(lows) - 0.01, limits()["score"]["value"] + 0.02)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.01, "Dots: each run's end, the placebos' gain no longer significantly above its value at the stop "
             "(dashed, left); right: the baseline's limit", color=th["muted"], fontsize=7.5, ha="center")
    _save(fig, "stopping", mode)


def fig_kind_detail(mode):
    """Adaptive per kind, by kind (reroute, time, mode), mean of seeds while
    every seed innovates: (a) its gain (own mean dotted, shrunk towards the
    pooled gain solid), with the pooled gain and the placebos' gain; (b) its
    share of agents innovating; (c) the share of its new plans that beat the
    person's best."""
    th = THEMES[mode]
    runs = ids(KIND_RUN)
    if not runs:
        return
    fig, axes = _fig(7.6, 3.3, ncols=3, sharex=True)
    kcol = {"reroute": color(0, mode), "time": color(3, mode), "mode": color(6, mode)}
    frames = [_innovating(r).set_index("iteration") for r in runs]
    end = min(len(f) for f in frames)

    def mean(col):
        y = pd.concat([f[col] for f in frames if col in f], axis=1).iloc[:end].mean(axis=1)
        return y.index.to_numpy(), y.to_numpy()

    handles = {}
    for col, lab, c in [("policy_gain", "pooled gain", th["text"]),
                        ("policy_null", "placebos' gain", th["muted"])]:
        x, y = mean(col)
        (h,) = axes[0].plot(x, y, color=c, lw=1.0)
        handles[lab] = h
    for k, lab in KINDS:
        if f"policy_share_{k}" not in frames[0]:
            continue
        x, y = mean(f"policy_gain_{k}")
        axes[0].plot(x, y, color=kcol[k], lw=0.9, ls=(0, (1, 1.5)))
        if f"policy_shrunk_{k}" in frames[0]:
            x, y = mean(f"policy_shrunk_{k}")
            axes[0].plot(x, y, color=kcol[k], lw=1.1)
        x, y = mean(f"policy_share_{k}")
        (h,) = axes[1].plot(x, y, color=kcol[k], lw=1.1)
        handles[lab] = h
        x, y = mean(f"{k}_improved_share")
        axes[2].plot(x, _smooth(y), color=kcol[k], lw=1.1)
    (h,) = axes[0].plot([], [], color=th["muted"], lw=0.9, ls=(0, (1, 1.5)))
    handles["dotted: a kind's own gain, solid: shrunk"] = h
    axes[0].set_yscale("log")
    for ax, title in zip(axes, ("(a) gain per innovation", "(b) share innovating", "(c) share beating the best")):
        _style(ax, mode)
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("iteration", color=th["muted"], fontsize=8)
        ax.set_xlim(0, end)
    for ax in axes[1:]:
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=3, y=0.05)
    fig.text(0.5, 0.005, "Adaptive per kind, mean of 3 seeds, until the first seed stops innovating",
             color=th["muted"], fontsize=7.5, ha="center")
    _save(fig, "kind_detail", mode)


# ------------------------------------------------------------ the load

def fig_load_rules(report, mode):
    """10% innovation, 1,000 iterations: everyone loading the network, and
    the best plans' load by each rule."""
    rows = [("everyone loading", naive_pattern("fixed10", False), THEMES[mode]["muted"], False, None),
            ("distance", "fixed10_L1000_ldistance_s{s}", color(6, mode), False, None),
            ("duration", "fixed10_L1000_lduration_s{s}", color(3, mode), False, None),
            ("unit (the default)", "fixed10_L1000_lunit_s{s}", color(0, mode), True, None)]
    _forest(report, mode, "load_rules", rows, [FINAL[0], FINAL[1], FINAL[2], CAR_TRIPS],
            "10% innovation, 1,000 iterations; large dots: mean of 3 seeds.")


# ------------------------------------------------- the baseline's length

# annealing lengths (4% -> 0 over N iterations, then 100 select-only): run patterns
BASELINE_LENGTHS = [(n, f"baseline_L{n + SELECT_TAIL}_nw_s{{s}}") for n in (500, 1000, 2000, 4000, 8000)]
BASELINE_SLOTS = {500: 4, 1000: 3, 2000: 6, 4000: 2, 8000: 0}
# measure: (final_values key, metrics column, title, scale)
CONVERGE = [("score", "score_exec_mean", "mean executed score", 1.0),
            ("share_car", "mode_share_car", "car share (%)", 100.0),
            ("trip_time", "trip_time_mean", "trip duration (min)", 1 / 60),
            ("trip_time_car", "trip_time_car", "car trip duration (min)", 1 / 60)]


def baseline_finals(scenario: str = "siouxfalls") -> pd.DataFrame:
    """Final values of every baseline length's seeds, with ``length``."""
    return pd.DataFrame([{"length": n, "run": r, **final_values(r)}
                         for n, r in baseline_runs(scenario=scenario)])


def fig_baseline_lengths(mode):
    """Each baseline length over its iterations (mean of seeds): score, car
    share, car trip duration, with each run's final value as a dot."""
    th = THEMES[mode]
    cols = [CONVERGE[0], CONVERGE[1], CONVERGE[3]]
    fig, axes = _fig(7.6, 3.2, ncols=len(cols), sharex=True)
    handles = {}
    xmax = max(n for n, _ in BASELINE_LENGTHS) + SELECT_TAIL
    for ax, (key, col, title, scale) in zip(axes, cols):
        _style(ax, mode)
        late = []
        for n, pattern in BASELINE_LENGTHS:
            xy = _seed_mean(pattern, col)
            if xy is None:
                continue
            c = color(BASELINE_SLOTS[n], mode)
            y = _smooth(xy[1]) * scale
            (h,) = ax.plot(xy[0], y, color=c, lw=1.1)
            handles.setdefault(f"{n:,} iterations", h)
            late.append(y[xy[0] >= 300])
            f = _finals(pattern)
            ax.scatter([xy[0][-1]], [f[key].mean() * scale], color=c, s=18, lw=0, zorder=5)
        _ylim(ax, late)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("iteration (mean of 3 seeds)", color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=5)
    _save(fig, "baseline_lengths", mode)


def fig_baseline_convergence(mode):
    """Final values against the annealing length (log axis): seeds (small),
    means (large), the fit ``y_inf + b N^-c`` and its asymptote (dashed,
    shaded +-1 se)."""
    th = THEMES[mode]
    d = baseline_finals()
    if d.empty:
        return
    fig, axes = _fig(7.6, 2.9, ncols=len(CONVERGE))
    grid = np.geomspace(400, 16000, 200)
    for ax, (key, _, title, scale) in zip(axes, CONVERGE):
        _style(ax, mode)
        y = d[key] * scale
        ax.scatter(d["length"], y, color=th["muted"], s=9, lw=0, alpha=0.7, zorder=3)
        means = y.groupby(d["length"]).mean()
        ax.scatter(means.index, means.values, color=th["text"], s=24, lw=0, zorder=4)
        fit = None if key in NO_LIMIT else fit_asymptote(d["length"], y)
        if fit is not None and C_GRID[0] < fit[2] < C_GRID[-1]:
            y_inf, b, c, se = fit
            ax.plot(grid, y_inf + b * (grid / 1000) ** -c, color=color(0, mode), lw=1.0, zorder=2)
            ax.axhspan(y_inf - se, y_inf + se, color=color(0, mode), alpha=0.12, lw=0, zorder=0)
            ax.axhline(y_inf, color=color(0, mode), lw=0.9, ls=(0, (4, 2)), zorder=1)
            ax.text(0.97, 0.04 if b < 0 else 0.92, f"→ {y_inf:.4g} ± {se:.1g}\n(N^-{c:.1f})",
                    transform=ax.transAxes, ha="right", va="bottom" if b < 0 else "top", fontsize=7.5,
                    color=color(0, mode))
        else:  # the curvature isn't identified: the change per doubling instead
            slope = float(np.polyfit(np.log2(d["length"]), y, 1)[0])
            ax.text(0.97, 0.92, f"no limit fitted:\n{slope:+.2g} per doubling", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=color(0, mode))
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000, 4000, 8000])
        ax.set_xticklabels(["0.5k", "1k", "2k", "4k", "8k"])
        ax.minorticks_off()
        ax.set_xlim(400, 16000)
        ax.set_title(title, color=th["text"], fontsize=8.5, loc="left")
        ax.set_xlabel("annealing length N", color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.text(0.01, 0.01, "Dots: seeds (small) and their mean (large). Line: least-squares fit y∞ + b·N^-c; "
             "dashed: y∞ (shaded: ±1 s.e., bootstrap over seeds).\nNo limit fitted (no steady trend, "
             "or none in sight): the slope per doubling of N instead.", color=th["muted"],
             fontsize=7.5, linespacing=1.4)
    _save(fig, "baseline_convergence", mode)


# runs placed on the baseline's curve: (label, pattern, palette slot, marker)
def efficiency_runs(scenario: str = "siouxfalls"):
    tail = suffix(scenario)
    p, label, slot = _best_naive(tail=tail)
    return [(f"{label} (best naive)", naive_pattern(p) + tail, slot, "s"),
            ("Adaptive share", SHARE_RUN + tail, 0, "o"),
            ("Adaptive per kind", KIND_RUN + tail, 1, "D")]


def _iterations(run):
    return len(metrics(run))


def saving(pattern) -> dict:
    """A run set on the baseline's curve (mean of seeds): iterations, final
    score below the limit, the iterations the baseline needs for that score,
    and the share saved."""
    runs = ids(pattern)
    it = float(np.mean([_iterations(r) for r in runs]))
    score = float(_finals(pattern)["score"].mean())
    need = baseline_equivalent(score)
    return {"iterations": it, "below": limits()["score"]["value"] - score, "baseline_needs": need,
            "saving": 1 - it / need}


def fig_efficiency(mode, scenario: str = "siouxfalls"):
    """Final score against the iterations a run took (log axis): the
    baseline's lengths (annealed 4% -> 0, +100 select-only) with their fit
    ``y_inf + b N^-c`` (N the annealing length), and the other methods as
    points (mean of seeds; bars: the seeds' range of scores)."""
    th = THEMES[mode]
    d = baseline_finals(scenario)
    runs_of = efficiency_runs(scenario)
    need = partial(baseline_equivalent, scenario=scenario)
    if d.empty:
        return
    fig, ax = _fig(7.0, 3.6)
    _style(ax, mode, grid_axis="both")
    total = d["length"] + SELECT_TAIL
    means = d["score"].groupby(total).mean()
    ax.scatter(total, d["score"], color=th["muted"], s=9, lw=0, alpha=0.7, zorder=3)
    (hb,) = ax.plot(means.index, means.values, "o", color=th["text"], ms=5, zorder=4)
    handles = {"baseline, 4% → 0% over 0.5k-8k": hb}
    fit = fit_asymptote(d["length"], d["score"])
    if fit is not None:
        y_inf, b, c, se = fit
        grid = np.geomspace(500, 16000, 200)
        ax.plot(grid + SELECT_TAIL, y_inf + b * (grid / 1000) ** -c, color=th["text"], lw=0.9, zorder=2)
        below = np.geomspace(60, 500, 50)  # extrapolated below the shortest run: dotted
        ax.plot(below + SELECT_TAIL, y_inf + b * (below / 1000) ** -c, color=th["text"], lw=0.9,
                ls=(0, (1, 2)), zorder=2)
        ax.axhspan(y_inf - se, y_inf + se, color=th["muted"], alpha=0.15, lw=0, zorder=0)
        (ha,) = [ax.axhline(y_inf, color=th["text"], lw=0.9, ls=(0, (4, 2)), zorder=1)]
        handles[f"its limit ({y_inf:.2f})"] = ha
    for label, pattern, slot, marker in runs_of:
        runs = ids(pattern)
        if not runs:
            continue
        x = np.mean([_iterations(r) for r in runs])
        f = _finals(pattern)["score"]
        c = color(slot, mode)
        ax.errorbar([x], [f.mean()], yerr=[[f.mean() - f.min()], [f.max() - f.mean()]], fmt=marker,
                    color=c, ms=7 if marker == "*" else 5, lw=0.9, capsize=0, zorder=5)
        handles[label] = ax.lines[-1]
        # across to the baseline's curve: the iterations it needs for this score
        ax.plot([x, need(f.mean())], [f.mean()] * 2, color=c, lw=0.8, ls=(0, (2, 2)), zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([100, 150, 300, 500, 1000, 2000, 4000, 8000])
    ax.set_xticklabels(["100", "150", "300", "500", "1k", "2k", "4k", "8k"])
    ax.minorticks_off()
    ax.set_xlim(60, 12000)
    lo = min(d["score"].min(), *(_finals(pattern)["score"].min() for _, pattern, _, _ in runs_of
                                 if ids(pattern)))
    top = limits(scenario=scenario)["score"]["value"]
    ax.set_ylim(lo - 0.15 * (top - lo), top + 0.08 * (top - lo))
    ax.set_ylabel("final mean executed score", color=th["muted"], fontsize=8)
    ax.set_xlabel("iterations the run took (log scale; mean of 3 seeds; dotted: the curve extrapolated;\n"
                  "dashed: across to the iterations the baseline needs for the same score)",
                  color=th["muted"], fontsize=8)
    fig.tight_layout(rect=(0, 0.24, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=3)
    _save(fig, "efficiency" + suffix(scenario), mode)


def naive_sets(scenario: str = "siouxfalls"):
    """``(label, run pattern, palette slot)`` of each naive method run on
    ``scenario`` as MATSim would (``_nw``: no best plans' load), per length."""
    tail = suffix(scenario)
    out = []
    for prefix, label, slot in NAIVE:
        lengths = sorted({parse_run_id(p.name)["length"] for p in RESULTS.glob(f"{prefix}_L*_nw_s*{tail}")
                          if done(p.name) and scenario_of(p.name) == scenario})
        out += [(label, f"{prefix}_L{n}_nw_s{{s}}{tail}", slot) for n in lengths]
    return out


SCENARIO_TITLES = {"siouxfalls": "Sioux Falls", "grid": "multimodal grid",
                   "berlin1pct": "Open Berlin 1%", "berlin10pct": "Open Berlin 10%"}


def fig_scores(mode, scenario: str = "siouxfalls"):
    """A scenario's results over the iterations (log axis): the mean executed
    score of the baseline at each length and the naive methods (both as
    MATSim would run them: no best plans' load; mean of seeds, smoothed),
    and each seed of Adaptive share and Adaptive per kind; dots: where each
    ends (its final value); dashed: the baseline's limit."""
    th = THEMES[mode]
    tail = suffix(scenario)
    lim = None if scenario in UNCONVERGED else limits(scenario=scenario)["score"]
    fig, ax = _fig(7.6, 3.8)
    _style(ax, mode, grid_axis="both")
    handles, finals, lows = {}, [], []

    def line(x, y, **kw):
        y = _smooth(y)
        lows.append(np.nanmin(y[x >= 10]) if (x >= 10).any() else np.nan)
        return ax.plot(x, y, **kw)[0]

    def end(x, y, c):
        ax.scatter([x[-1]], [y], color=c, s=14, lw=0, zorder=6)
        finals.append(y)

    runs = baseline_runs(scenario=scenario)
    lengths = sorted({n for n, _ in runs})
    for i, n in enumerate(lengths):
        pattern = f"baseline_L{n + SELECT_TAIL}_nw_s{{s}}{tail}"
        x, y = _seed_mean(pattern, "score_exec_mean")
        alpha = 0.35 + 0.55 * i / max(len(lengths) - 1, 1)
        h = line(x, y, color=th["text"], lw=0.9, alpha=alpha, zorder=2)
        end(x, float(_finals(pattern)["score"].mean()), th["text"])
    span = f"{lengths[0]:,}-{lengths[-1]:,}" if len(lengths) > 1 else f"{lengths[0]:,}"
    handles[f"baseline, {span} (darker: longer)"] = h
    for label, pattern, slot in naive_sets(scenario):
        x, y = _seed_mean(pattern, "score_exec_mean")
        h = line(x, y, color=color(slot, mode), lw=0.9, zorder=3)
        end(x, float(_finals(pattern)["score"].mean()), color(slot, mode))
        handles[label] = h
    adaptive = [(label + (", z test" if lim is None else ""), pattern, slot, "-") for label, pattern, slot in ADAPTIVE]
    if lim is None:
        adaptive += [(label, pattern, slot, (0, (3, 1.5))) for label, pattern, slot in MEAN_RUNS]
    for label, pattern, slot, ls in adaptive:
        for r in ids(pattern + tail):
            m = metrics(r)
            x = m["iteration"].to_numpy() + 1
            h = line(x, m["score_exec_mean"].to_numpy(), color=color(slot, mode), lw=1.4, ls=ls, zorder=4)
            end(x, float(final_values(r)["score"]), color(slot, mode))
            handles[label + ("" if lim is None else " (seeds)")] = h
    if lim is not None:
        ax.axhspan(lim["value"] - lim["se"], lim["value"] + lim["se"], color=th["muted"], alpha=0.15, lw=0,
                   zorder=0)
        handles[f"its limit ({lim['value']:.2f})"] = ax.axhline(
            lim["value"], color=th["text"], lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1k", "10k"])
    ax.minorticks_off()
    ax.set_xlim(1, 12000)
    lo = min(min(finals), np.nanmin(lows))  # everything from iteration 10
    top = max(finals) if lim is None else lim["value"]
    ax.set_ylim(lo - 0.05 * (top - lo), top + 0.08 * (top - lo))
    ax.set_ylabel("mean executed score", color=th["muted"], fontsize=8)
    seeds = "one seed" if lim is None else "mean of seeds"
    ax.set_xlabel("iteration (log scale; smoothed); dots: each run's final score; "
                  f"baseline and naive: no best plans' load, {seeds}", color=th["muted"], fontsize=8)
    ax.set_title(SCENARIO_TITLES.get(scenario, scenario), color=th["text"], fontsize=9, loc="left")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    _fig_legend(fig, list(handles.values()), list(handles.keys()), mode, ncol=3)
    _save(fig, "scores" + tail, mode)


def main():
    report = json.loads((RESULTS / "report.json").read_text())
    for mode in ("light", "dark"):
        for scenario in ("siouxfalls", "grid", "berlin1pct", "berlin10pct"):
            if baseline_runs(scenario=scenario):
                fig_scores(mode, scenario)
        fig_baseline_lengths(mode)
        fig_baseline_convergence(mode)
        fig_naive_scores(mode)
        fig_naive_final(report, mode)
        fig_efficiency(mode)
        fig_efficiency(mode, "grid")
        fig_results_iterations(report, mode)
        fig_results_final(report, mode)
        fig_share(report, mode)
        fig_gain_noise(mode)
        fig_stopping(mode)
        fig_kind_detail(mode)
        fig_loading_iterations(mode)
        fig_loading_final(report, mode)
        fig_load_rules(report, mode)
    print(f"wrote {STATIC}/adaptive_*.svg")
    for label, pattern, _, _ in efficiency_runs():
        if ids(pattern):
            v = saving(pattern)
            print(f"{label}: {v['iterations']:.0f} iterations, {v['below']:.3f} below the limit, "
                  f"the baseline needs {v['baseline_needs']:,.0f}: {v['saving']:.0%} saved")


if __name__ == "__main__":
    main()
