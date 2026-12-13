# TODO: adaptive innovation (branch `adaptive-innovation`)

State at 13 Dec 2026. Findings so far are on the docs page,
`docs/optimisation/adaptive.md` (see the note under "Results", "Congested
grid", "Open Berlin", "Sioux Falls with its config's stuck time" and
"Limitations"). Older history: `experiments/adaptive_innovation/PROGRESS.md`.

## Where the results are

- `experiments/adaptive_innovation/results/` (git-ignored):
  - Sioux Falls with the config's mobsim settings (stuck 3,601 s, end 30 h):
    90 runs, gridlocked at random. Not comparable.
  - `_griduncongested` (the original grid), `_gridcongested` (5% road
    capacity), `_berlin1pct` (one seed, with the config's capacity 0.01,
    stuck 31 s, end 36 h): valid.
- `results_defaultmobsim/`: the Sioux Falls runs with HermesSim's defaults
  (stuck 10 s, no end time), the ones the docs' Sioux Falls numbers come
  from. To use them again, move them back into `results/`.
- `run.py` passes each config's qsim settings to HermesSim (`Setup.mobsim`,
  commit `476f553`); the grids have no config.

## Next

1. **Does QSim gridlock Sioux Falls too, or is it HermesSim?** The user
   wants Sioux Falls run with MATSim's standard config (stuck 3,600 s, end
   30 h) if possible. The inputs were checked and match MATSim's (84,110
   agents = full population, capacity factors 1, capperiod 1 h, lanes,
   cell 7.5 m, storage floor, buses 1 PCE, no counts). Java isn't installed,
   so MATSim itself can't be run here.
   - Replay a Sioux Falls run (e.g. `kind-ratio-churnclock-cap50_L1500_s1`,
     gridlocked near its end: 36,881 stuck at iteration 89) to a
     gridlocked iteration, save the selected plans, and simulate them with
     HermesSim and with mobslim's `QSim` (`src/mobslim/mobsim/qsim.py`,
     modelled on MATSim's QSim) with the same params. Check the replay is
     deterministic first.
   - Also try a long run (a baseline) with `QSim` as the mobsim and count
     gridlocked iterations (over 1,000 stuck after iteration 50).
   - `docs/simulation/design-detail.md` notes that HermesSim's junction
     order differs from the QSim's under spillback and jams clear more
     slowly; with a 3,600 s stuck time that order decides whether a jam
     clears.
2. **If HermesSim is the cause** (or QSim gridlocks too and the user
   agrees): revert Sioux Falls to stuck time 10 s and no end time (the
   runs in `results_defaultmobsim/`), and decide with the user whether
   Berlin keeps its config's 30 s and 36 h or uses the defaults too (the
   user wants the same rule for both). If QSim is fine, consider running
   Sioux Falls with QSim instead. Then update the docs' note and numbers.
3. **Better stop conditions.** Both seen on the congested grid and Berlin:
   - Innovation stops too early when many agents innovate at once: on the
     congested grid at iterations 14-26 (gain 0.12-0.2 under noise 0.23 at
     shares of 37-50%), ending 13.6 below the limit, while fixed 10-15%
     reaches 9.3-9.7. Ideas: a lower cap under congestion, judging the
     gain at a smaller share before stopping, or requiring the gain to
     stay under the noise at a low share.
   - Select-only ends only when the noise is back to its value when
     innovation stopped (`AdaptiveShare._settled` in
     `src/mobslim/replanning/adaptive.py`), but stopping innovation makes
     the noise jump (1.4 on the congested grid) and decay slowly: 700-1,500
     wasted iterations; 4 of 5 Berlin adaptive runs ran to the 1,500 cap.
     Ideas: end on the executed or best-plans score flattening, or a fixed
     select-only length (MATSim-like), or compare the noise with its own
     peak after the switch.
   - Replay proposals offline on the saved metrics of all four scenarios
     (uncongested and congested grid, Berlin, Sioux Falls) before running.
   - Still open from before: the 90% ceiling (`highcap`) decision, the
     stop-test default (mean or z), and the user's point that adaptive
     executed scores dip under the baseline while innovating (compare
     `score_best_mean`).
4. **Plots**: `plots.py` doesn't draw the congested grid's efficiency
   figure, and the Sioux Falls figures are from the default-mobsim runs.
   Regenerate once Sioux Falls is settled (run `analysis report` first).

## Notes

- Environment:
  - Use `uv run --no-sync`, or `uv sync --group docs --group rust`; a plain
    `uv sync` removes the Rust kernels.
  - `pymetis` has no Windows wheel (the dsim tests fail regardless).
  - Lint with `uvx ruff check`.
- Long batches: start them with PowerShell `Start-Process` (detached,
  output to `results/batch_*.out`) so Claude Code's memory-pressure reaper
  can't kill them; `batch` skips finished runs. Each Berlin 1% run needs
  about 3.2 GB, a Sioux Falls run about 0.6 GB.
- Docs build: `uv run --no-sync sphinx-build -q -W docs docs/_build/html`.
  Anchor links aren't checked: check `](#...)` links against the built
  HTML's ids (an apostrophe becomes `-`, e.g. `config-s`).
- Figures: run `analysis report` before `plots`. Setting `ADAPTIVE_PREVIEW=<dir>`
  also writes PNGs. Regenerating rewrites every svg (ids change): restore
  the unchanged ones before committing.
- Name runs and variants by what they are (no letter prefixes or version
  numbers).
