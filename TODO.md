# TODO: adaptive innovation (branch `adaptive-innovation`)

Findings so far are on the docs page, `docs/optimisation/adaptive.md` (see
the note under "Results", "Open Kelheim", "Congested grid", "Open Berlin"
and "Limitations"). Older history: `experiments/adaptive_innovation/PROGRESS.md`.

**Sioux Falls is out of the docs (14 Dec, the user's decision)**: Open
Kelheim 25% replaces it as the realistic benchmark, and the figures that
explain the method are drawn on Kelheim (`plots.DOC`). Sioux Falls may come
back later as a stress test for heavily gridlocked scenarios; its baselines
and naive methods need not be kept up to date. The Sioux Falls sections of
the page are in git history (before this change). If it comes back: with
its config's stuck time (3,601 s) it gridlocks on the whole-second clock
(HermesSim and QSim alike, about 20 gridlocked iterations in 3 seeds of
1,100), not in QSim's continuous time (none); `results_mobsimcheck/`,
`mobsim_check.py`. MATSim's own QSim gridlocks it too (matsim-libs PR 5122).

## Mobsims

1. **Experiments now run Kelheim and Berlin with kinematic waves** (as
   their Java runs: `kelheim_config`/`berlin_config` set them; the showcase
   preparations still drop them so the performance showcase compares like
   with like), under the same run ids as the earlier queue-dynamics runs.
   Before any rerun or `batch`, decide: new ids (e.g. a `-kw` suffix) or
   move the old results aside, so that `batch` doesn't mix the two.
2. **PSim/DSim kinematic-wave cost** (`benchmarks/parallel_kw_bench.py`,
   80x80 grid, 8 threads, whole run, noisy): PSim +29% free flow / +7%
   congested; DSim +9% / +16%. They keep a `VecDeque` of holes per link
   (lazy release with `next_rel`); HermesSim's ring arena and in-line link
   state (+21-32%, queue unchanged) could be ported if PSim matters for
   kinematic-wave runs. Measure kernel-only first (the numbers include the
   Python side).
   - PSim's queue runs are +0-7% against `0c6b1fe` (noise level). If that
     ever matters, split it into two binaries as DSim (`mobslim_dsim` holds
     only FIFO links with queue traffic, `mobslim_dsim_variants` the rest:
     several kernels in one binary cost DSim 10-24%).
3. **Check kinematic waves against MATSim** once there is a MATSim run of
   our own: Berlin 1% gridlocks more at iteration 0 with them (unfinished
   2,478 -> 3,725, mean score 68.2 -> 55.1;
   `experiments/kinematic_waves/iteration0.py`); is the Java run the same?
   At 1% the inflow capacity (scaled by the flow factor, as MATSim's) lets
   one car per 234 s into a lane, below a 1,800 veh/h link's flow
   (matsim-libs #5239); confirm against the Java version Open Berlin v6.4
   uses (2025.0-PR3653), which may predate that change. Known differences
   from MATSim: holes take the hole time, without MATSim's one or two steps
   of lag; HermesSim/PSim have no buffer, so a hole starts when the car
   leaves (DSim: where the storage is freed, MATSim's place with
   `buffer_in_storage=False`); departures need storage (MATSim: neither).
   `withHoles` and the deprecated inflow settings are unsupported.
4. **`tests/test_transit_scenarios.py::test_siouxfalls_runs`** fails with
   60 agents stuck in network-mode transit (the same on `0c6b1fe`).
5. **Clippy** warnings in the three kernels predate this
   (`is_multiple_of`, manual checked division, a needless range loop).

## Adaptive innovation

1. **Innovation stops too early under congestion**: on the congested grid
   at iterations 14-26 (gain 0.12-0.2 under noise 0.23 at shares of
   37-50%), ending 13.6 below the limit, while fixed 10-15% reaches
   9.3-9.7. Ideas: a lower cap under congestion, judging the gain at a
   smaller share before stopping, or requiring the gain to stay under the
   noise at a low share.
2. **A gridlock can end an adaptive run (bug, found 14 Dec on Sioux Falls).**
   A jam makes placebo reruns score far below their best and the churn
   jump, so the noise (and in innovate the gain) collapses and the policy
   stops on it. Select-only is safe (it needs both tests); the controller
   warns when over 1% of the selected plans are unfinished
   (`ProgressLogger(unfinished_warning=0.01)`). Still open:
   - The innovation phase isn't guarded (e.g.
     `kind-ratio-churnclock-rerunmemory-cap90_L1500_s2` jammed at 15-16).
     A threshold on unfinished plans must allow for each scenario's normal
     level: Kelheim's is 300-415 (about 1% of 42,455 persons; over 1% at
     iterations 4-10), but only 73 once innovation stops (most unfinished
     plans are innovations), Berlin's up to 363, the grids' 0-75; Sioux
     Falls' jams are mostly over 5% (4,200). `unfinished_selected_share`
     may separate jams from failing innovations better: check it on new
     runs.
   - Verify by rerunning the 30 Sioux Falls `kind-*`/`share-*` runs (stuck
     3,601 s, with `-settled`): none should end gridlocked.
3. **Still open from before**: the 90% ceiling (`highcap`) decision, the
   stop-test default (mean or z), and the user's point that adaptive
   executed scores dip under the baseline while innovating (compare
   `score_best_mean`).
4. **Plots**: `plots.py` doesn't draw the congested grid's efficiency
   figure. Measuring the best plans' load on Kelheim (the docs' loading
   section cites the earlier Sioux Falls runs) would need naive and
   baseline runs with the load (`_L500` without `_nw`).
5. **Reruns.** The Kelheim and Berlin experiment runs predate walks,
   vehicle speeds, fares (Kelheim), the Open Berlin alignment and kinematic
   waves: rerun to compare (see Mobsims 1 for the run ids). The Open Kelheim
   and Open Berlin preparations, and the showcase numbers, predate walks
   and speed caps too.

## Where the results are

- `experiments/adaptive_innovation/results/` (git-ignored):
  - `_kelheim25pct`: all 38 runs of the groups `kelheim25pct` and
    `settled_kelheim25pct` are done, plus `baseline_L2100_nw_s1,s3`.
  - `_griduncongested`, `_gridcongested` (5% road capacity), `_berlin1pct`
    (one seed): valid.
  - Sioux Falls (stuck 3,601 s): 90 runs, gridlocked at random. Not
    comparable.
- `results_defaultmobsim/`: the Sioux Falls runs with HermesSim's defaults
  (stuck 10 s), the earlier docs' Sioux Falls numbers.
- `results_mobsimcheck/`: the Sioux Falls mobsim check (see the top).
- `results_settledeither/`: the three `-settled` runs that ended on the
  score or the noise alone (the rule until 15 Dec): both Berlin runs (on
  the noise, 33 and 43 iterations after the stop) and
  `share-...-settled_s1_griduncongested` (noise).
- Runs from 15 Dec on have `unfinished`, `unfinished_selected_share` and
  `unfinished_innovating_share` in `metrics.parquet`; older ones `stuck`.
- Finished runs' `final_summary.json` have a `stop` entry (`phase`,
  `select_start`, `stopped_at`, `stop_reason`); for runs before 14 Dec
  evening it was copied from their `config.json` (`policy_final`).

## Open Kelheim

Open Kelheim v3.1.1 (TU Berlin VSP; inputs v3.0), its calibrated 25% sample
(44,392 agents: 42,455 persons, 1,937 freight), from its input plans.

- `showcase/open_kelheim.py` downloads and prepares it
  (`python showcase/open_kelheim.py 25pct`; also `1pct`, `10pct`), adding
  what `RunKelheimScenario` does in Java (SnzActivities' activity params
  with opening times, capacity factors = sample, freight on car links).
  `run.py` adds the income-dependent marginal utility of money
  (`kelheim_scorer`), its distance-based pt fares (`kelheim_fares()`,
  checked against MATSim 2025.0-PR3328's `DistanceBasedPtFareHandler`) and
  keeps freight select-only (as Berlin; its Java runner not checked). Its
  module docstring lists every change and gap.
- Cost: about 8.3 s an iteration and 5 GB per run (450,457 links): at most
  4 at a time.
- Checked against MATSim (iteration 0 against the scores MATSim stored, with
  walks and fares): persons -0.25 on average (median +0.57), correlation
  0.944 (0.998 without the stuck-like persons); pt users' median 0.02.
  - **222 persons score as stuck** (MATSim 142; 191 before walks) and 1.2%
    of plans don't finish by 36:00. Look at why.
  - Not modelled: `coordDistance=100` (SubtourModeChoice).
  - MATSim's published plan scores are MSA-averaged (and its
    `output_experienced_plans` carry them bit for bit), so no raw
    last-iteration scores are published; a one-execution reference needs
    MATSim runs of our own (no Java on this machine).
- **Loader gaps** (`src/mobslim/config/matsim.py`):
  - Links of length 0 are rejected (MATSim allows them).
  - The `ptFare` module isn't read (Kelheim sets its fares in Java anyway).
- To check: whether Open Berlin's preparation (`showcase/open_berlin.py`)
  also needs opening times, if Open Berlin's Java run uses SnzActivities.

## Open Berlin

Closer to `OpenBerlinScenario` v6.4 since 15 Dec (opening times, PassingQ,
income-dependent money utility, bike at free-flow times, walks, vehicle
speeds, SubtourModeChoice `behavior`, network modes, travel times per mode,
freight rerouting, MSA scores). Still different:
`insertingWaitingVehiclesBeforeDrivingVehicles`; the annealer. Not yet done:
an iteration-0 check against MATSim's stored scores (needs the calibrated
output plans).

## Notes

- Environment:
  - Use `uv run --no-sync`, or `uv sync --group docs --group rust`; a plain
    `uv sync` removes the Rust kernels.
  - `pymetis` has no Windows wheel: the DSim tests that use METIS
    partitions fail (92; with morton partitions they all pass).
  - Lint with `uvx ruff check`.
- Long batches: start them with PowerShell `Start-Process` (detached,
  output to `results/batch_*.out`) so Claude Code's memory-pressure reaper
  can't kill them; `batch` skips finished runs. Never let two batches share
  a run id. Memory: Kelheim 25% about 5 GB a run, Berlin 1% 3.2 GB, Sioux
  Falls 0.6 GB.
- Docs build: `uv run --no-sync sphinx-build -q -W docs docs/_build/html`.
  Anchor links aren't checked: check `](#...)` links against the built
  HTML's ids (an apostrophe becomes `-`, e.g. `config-s`).
- Figures: run `analysis report` before `plots`. Setting `ADAPTIVE_PREVIEW=<dir>`
  also writes PNGs. Regenerating rewrites every svg (ids change): restore
  the unchanged ones before committing.
- Name runs and variants by what they are (no letter prefixes or version
  numbers).
