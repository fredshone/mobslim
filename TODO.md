# TODO: adaptive innovation (branch `adaptive-innovation`)

State at 13 Dec 2026. Detailed history: `experiments/adaptive_innovation/PROGRESS.md`
(latest sections at the end). The docs page is `docs/optimisation/adaptive.md`.

## Where things stand

- **Defaults** (`AdaptiveShareParams`): ratio share `G/(G+N)`, per kind
  (empirical-Bayes shrinkage), `share_max=0.5`, `stop_test="mean"` (switched
  back from the z test on 12 Dec), `memory="churn"`.
- **Sioux Falls** (3 seeds, valid): Adaptive per kind 118 iterations, 0.201
  below the limit, 94% of iterations saved against the baseline without the
  best plans' load; one share 140, 0.223, 91%.
- **Grid** (3 seeds, valid): per kind 163, 1.30 below, 94%; one share 401,
  1.09, 91%. Best naive (30% annealed to 0) 1.00 below.
- **Open Berlin 1%: no valid results.** All earlier runs dropped the config's
  flow and storage capacity factors (0.01): the experiment's own
  `HermesSim(HermesSimParams())` replaced the config's mobsim. Fixed in
  `1d29ec1` (`Setup.capacity` in `experiments/adaptive_innovation/run.py`;
  each run's `config.json` records `mobsim_capacity`). The invalid runs are in
  `results_nocapacity/` (git-ignored). The docs say "being rerun".
  - Smoke test of iteration 0 at 0.01: HermesSim car trips 2.6 h (77 stuck);
    the config's QSim 1.8 h (2,414 stuck at its 36 h end). The free-speed
    initial plans congest heavily in both.
  - The near-zero noise, "adaptive never stops" and the z test's early stop
    on Berlin were all measured without congestion: re-judge them.
- **Berlin 10%**: skipped for now (user's decision).

## Next

1. **Reruns with each config's mobsim params** (13 Dec, the user's decision:
   the same rule for Sioux Falls and Berlin). `Setup.mobsim` now passes
   the config's qsim capacity factors, stuck time and end time to HermesSim
   (Sioux Falls: capacity 1, stuck 3,601 s, end 30 h; Open Berlin 1%: 0.01,
   31 s, 36 h; the grid keeps HermesSim's defaults). Every Sioux Falls
   number above came from the defaults (stuck 10 s, no end time): the old
   runs are in `results_defaultmobsim/` (git-ignored). Running, detached,
   logs in `results/batch_*.out`:
   ```
   uv run --no-sync python -m experiments.adaptive_innovation.run batch berlin1pct highcap_berlin1pct --seeds 1 --parallel 3
   uv run --no-sync python -m experiments.adaptive_innovation.run batch baselines_nw baselines naive naive_nw load adopted ztest control excess_ztest highcap --parallel 6
   ```
   `batch` skips finished runs, so rerun the same lines after a crash.
   - Sioux Falls with its config gridlocks at first: iteration 0 of
     `baseline_L600_nw` left 75,497 agents stuck at the 30 h end (score
     -140 against +18); cleared by iteration 100, final 19.84 (19.90 with
     the defaults), 218 s against 405 s.
   - Transit: Open Berlin's run class scales only road flow and storage
     (and counts) with the sample, never transit vehicles, so full-capacity
     buses and rail match it.
   - Then: `analysis report`, `plots`, and update every Sioux Falls number
     in the docs and this file.
   - The original grid is now `griduncongested` (run ids, groups, result
     directories and figures renamed, 13 Dec).
   - **Congested grid** (`gridcongested`, the user's request, 13 Dec): the
     grid with 5% road capacity, to stress the stop tests. The grid runs at
     free speed (car trips 10 m/s; twice the persons changes nothing), so
     the user chose capacity 0.05 (like a 5% sample of 60,000) over more
     persons: car trips 5.6x free flow (1,240 s against 222 s after 130
     iterations). Probed: capacity 0.2 +7%, 0.1 +44%, 0.025 24x with
     scores collapsing. A 10% demand grid was dropped (free flow anyway).
     Running, logs in `results/batch_gridcongested.out`:
     ```
     uv run --no-sync python -m experiments.adaptive_innovation.run batch baselines_nw_gridcongested naive_nw_gridcongested adopted_gridcongested ztest_gridcongested control_gridcongested highcap_gridcongested --parallel 4
     ```
   - **Finished 13 Dec, 18:07** (all 151 runs, no failures). Findings, not
     yet in the docs; waiting on the user:
     - Sioux Falls with its config's stuck 3,600 s gridlocks repeatedly:
       83 of 90 runs have iterations after 50 with over 1,000 agents stuck
       at the 30 h end (2.6% of iterations, scores down to -57), 50 of 90
       in their last 10 iterations, so final scores fall in levels (19.8,
       11.6, 4.6, ...) and every comparison is a gridlock lottery. With
       the defaults (`results_defaultmobsim/`): none. Decision needed.
     - Congested grid: every adaptive variant stops innovating at
       iterations 14-26 (gain 0.12-0.2 under noise 0.23 at shares of
       37-50%), ends 13.4-13.8 below the limit, worse than the 500-iteration
       baseline (12.7); fixed 10-15% reach 9.3-9.7.
     - Select-only rarely ends under congestion: it waits for the noise to
       fall back to its value when innovation stopped, but the noise jumps
       when innovation stops (1.4 on the congested grid) and decays slowly:
       runs sit 700-1,500 iterations with flat scores. Berlin: 4 of 5
       adaptive runs stopped innovating at 123-172, then ran to the 1,500
       cap; only per kind with the mean test ended (180, 7.05 below the
       limit, the baseline needs 607: 70% saved).
     - Berlin's noise with congestion: 0.015-0.025 while innovating (gain
       0.025-0.055), small but not zero. The z test stopped innovating at
       123, not at once.
2. **Analyse Berlin** once the rerun is done, then report to the user before
   changing defaults or docs:
   - Is the noise still near 0 with congestion? Does the mean test stop by
     itself? Does the z test still stop at once?
   - Compare executed scores and best-plans scores (`score_best_mean`)
     against the baseline. The user pointed out that the adaptive executed
     lines drop under the baseline: during innovation that is the trying
     cost of 50% innovation, while the best plans led throughout (in the
     invalid runs). Check again.
   - Then restore the Berlin section in the docs:
     `plots.fig_scores(mode, "berlin1pct")` (the plot draws the z test as a
     dashed variant and no limit line for Berlin), a table and bullets, the
     summary-table row, and the `index.md` blurb.
3. **Decide the 90% ceiling** (`highcap` group: per kind, mean test,
   `cap90`, with and without `rerunmemory`). Sioux Falls and the grid are
   done (3 seeds each):

   | Scenario | Run | Iterations | Below the limit | Saved |
   |---|---|---|---|---|
   | Sioux Falls | cap 50% | 118 | 0.201 | 94% |
   | Sioux Falls | cap 90% | 118 | 0.194 | 94% |
   | Sioux Falls | cap 90% + rerun memory | 108 | 0.203 | 94% |
   | Grid | cap 50% | 163 | 1.300 | 94% |
   | Grid | cap 90% | 558 (seeds 140, 1,113, 422) | 1.221 | 82% |
   | Grid | cap 90% + rerun memory | 239 | 1.138 | 94% |

   The cap alone is unstable on the grid; with `memory="rerun"` it is
   consistent and closer to the limit. Still needed: the Berlin pair, then
   a decision with the user on whether `rerunmemory` plus `cap90` becomes
   the default. The results aren't in the docs yet.
4. **Brake for nearly deterministic scenarios** (only if Berlin still shows
   near-zero noise with congestion). Replays on the invalid runs:
   - "best plans' rise per window ≤ noise" is stricter than today's rule;
   - "|change in gain| ≤ noise" stops at iteration 12 on Sioux Falls and
     13–35 on the grid, far too early.

   Proposed instead: also stop when the best plans' rise per window is
   below a fraction (0.03%, 0.1% or 0.3%) of their total rise. First
   replay it offline on all three scenarios; then run a Berlin check with
   innovation forced off where the rule says.
5. **Revisit the stop-test default** with valid Berlin data. The switch to
   the mean test rested on Berlin (invalid) and on the grid (valid: one
   share with the z test stopped at 75 iterations, 1.95 below).
6. Optional:
   - add each run's best-plans score to the Berlin plot as a faint line;
   - Berlin 10% (about 10× the 1% cost; one run at a time).

## Notes

- Environment:
  - Use `uv run --no-sync`, or `uv sync --group docs --group rust`; a plain
    `uv sync` removes the Rust kernels.
  - `pymetis` has no Windows wheel (the dsim tests fail regardless).
  - Lint with `uvx ruff check`.
- Docs build: `uv run --no-sync sphinx-build -q -W docs docs/_build/html`.
  Anchor links aren't checked (`myst.xref_missing` is suppressed), so check
  `](#...)` links by hand.
- Figures: run `analysis report` before `plots`. Setting `ADAPTIVE_PREVIEW=<dir>`
  also writes PNGs. Regenerating rewrites every svg (ids change): restore
  the unchanged ones before committing.
- Claude Code's memory-pressure reaper can kill long background jobs. Set
  `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` at launch.
- Name runs and variants by what they are (no letter prefixes or version
  numbers).
