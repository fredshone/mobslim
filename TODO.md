# TODO: adaptive innovation (branch `adaptive-innovation`)

State at 12 Dec 2026, evening. Detailed history: `experiments/adaptive_innovation/PROGRESS.md`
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

1. **Rerun Berlin 1%** with the capacity fix (one seed, as decided). It was
   started and then stopped at the user's request; no partial runs are left.
   ```
   uv run --no-sync python -m experiments.adaptive_innovation.run batch berlin1pct highcap_berlin1pct --seeds 1 --parallel 4
   ```
   That's 10 runs: baselines L350/L600/L1100 `_nw`, per kind with the z test,
   per kind and one share with the mean test, fixed 10% and 30%→0 over 500
   (`_nw`), and the two `highcap` runs. Each run takes about 4–4.5 GB of
   memory. Without congestion they took 0.5–3 h each; with congestion
   timings are unknown.
   - Open question: HermesSim keeps its defaults (stuck 10 s, no end time),
     as for Sioux Falls. Open Berlin's config has stuck 30 s and end 36 h.
     Decide whether Berlin should use those.
   - Transit vehicles keep full capacity (bus 150, rail 200) with 1% of the
     riders, so there is no crowding. PT runs on pt-only links, so the road
     factors don't affect it. Check what MATSim's Open Berlin does.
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
