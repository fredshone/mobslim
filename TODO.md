# TODO: adaptive innovation (branch `adaptive-innovation`)

## Outstanding (16 Dec)

1. **Committed (16 Dec)**, in two commits after `0c6b1fe`: the simulator
   (vehicles and walks, fares, score averaging, Open Berlin alignment,
   kinematic waves, compile-time dynamics, the DSim split), then the
   adaptive-innovation experiments and docs. Full-suite failures are still
   only environmental (no `pymetis`; `fork` on Windows; Next 8).
2. **Experiments now run Kelheim and Berlin with kinematic waves** (as
   their Java runs), under the same run ids as earlier queue-dynamics runs.
   Before any rerun or `batch`, decide: new ids (e.g. a `-kw` suffix) or
   move the old results aside, so that `batch` doesn't mix the two.
3. **PSim/DSim kinematic-wave cost** (`benchmarks/parallel_kw_bench.py`,
   80x80 grid, 8 threads, whole run, noisy): PSim +29% free flow / +7%
   congested; DSim +9% / +16%. They keep a `VecDeque` of holes per link
   (lazy release with `next_rel`); HermesSim's ring arena and in-line link
   state (+21-32%, queue unchanged) could be ported if PSim matters for
   kinematic-wave runs. Measure kernel-only first (the numbers include the
   Python side).
3a. **Compile-time dynamics for PSim and DSim: done 16 Dec** (with
   HermesSim, all three now use `rust/shared/dynamics.rs`: link and traffic
   dynamics as type parameters, one kernel per combination). Measured
   against the kernels of `0c6b1fe` (queue only, FIFO links: the only runs
   both have), both builds in one process alternating, same inputs and
   identical results; script and builds in the session scratchpad
   (`ab_bench.py`, `kern/`), not kept:
   - HermesSim: no change. PSim: +0-7% (noise level; not pursued).
   - DSim: +10-24%. The cause is the binary holding several kernels (even
     two, FIFO and passing, cost 8-19%; LLVM inlines and lays out shared
     code differently), not the queue code: compiled alone it is +2-4%.
     Out-of-line handlers (`#[inline(never)]`), a queue type per link
     dynamics, inline getters and skipping the class lookup did not help.
   - **Fix: DSim is two binaries.** `mobslim_dsim` holds only the default
     kernel (FIFO, queue); `mobslim_dsim_variants`
     (`rust/mobslim-dsim-variants`, the same source with the cargo feature
     `variants`) the other three. `DSim` picks one by its params; each build
     refuses the other's runs. Default runs now +3-4% against `0c6b1fe`
     (the rest may be the per-leg PCE and class lookups of vehicles/walks).
   - Still open: if PSim's kinematic-wave runs matter, port HermesSim's hole
     ring arena (item 3); PSim could be split the same way if its few
     percent ever matter.
4. **Check kinematic waves against MATSim** once there is a MATSim run of
   our own: Berlin 1% gridlocks more at iteration 0 with them (unfinished
   2,478 -> 3,725); is the Java run the same? The inflow capacity at 1% is
   below a single-lane link's flow capacity (MATSim's formula scales it by
   the flow factor: matsim-libs #5239); confirm against the Java version
   Open Berlin v6.4 uses (2025.0-PR3653), which may predate that change.
5. **Clippy** warnings in the three kernels predate this
   (`is_multiple_of`, manual checked division, a needless range loop).

State at 14 Dec 2026 (evening; the machine was shut down). Findings so far
are on the docs page, `docs/optimisation/adaptive.md` (see the note under
"Results", "Open Kelheim", "Congested grid", "Open Berlin" and
"Limitations"). Older history: `experiments/adaptive_innovation/PROGRESS.md`.

**Committed 16 Dec** (see Outstanding 1): the Kelheim scenario and runs,
the docs moved from Sioux Falls to Kelheim, the new select-only end (score
and noise both settled), the stop in `final_summary.json`, and the `stuck`
metric renamed `unfinished` with a warning.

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

## Next

1. **Done 15 Dec: the reruns and the docs.** The three runs reran with
   the new rule (Berlin ended on the churn cap 99 and 108 iterations after
   the stop: per kind 6.23 below the limit, 65% saved; the uncongested
   grid's too). The docs page now presents the `-settled` runs as Adaptive
   share and per kind, with every Kelheim number filled in, the new
   select-only end described, and the floor-rule runs as "select-only to
   the noise's value at the stop (the first rule)". Figures regenerated
   (`plots.py` draws `-settled`; the stopping figure draws the floor-rule
   twin on past the settled end); built with `-W`, anchors checked.
2. **Commit**: done 16 Dec (see Outstanding 1).
3. **The select-only end** (`select_end="settled"`, the default; run
   ids with `-settled`): the first of the churn cap (one plan change per
   person since innovation stopped), **settled** (over the last half plan
   change per person, the executed score has peaked *and* the noise is
   stable: second half's mean against the first's give or take its
   standard error) and the iteration cap (the controller's iterations by
   default, 10% kept for select-only). `stop_reason`: `churn`, `settled`,
   `cap`. Ids without `-settled` keep the old floor rule.
   - Until 15 Dec either test alone ended it. Replayed on the saved
     metrics: only on Berlin did one fire first (the noise, 31-43
     iterations after the stop, 0.20-0.31 below the run's end); requiring
     both, Berlin ends on the churn cap (94-108, 0.07-0.13 below).
     Everywhere else (Kelheim, both grids) the churn cap comes first:
     Kelheim's six ended 120-125 select-only iterations after the stop
     (218-279 in all instead of 1,500), 0.018-0.031 below the same seed
     run to the cap; the congested grid 163-191, the uncongested 95-143.
   - So in practice the end is the churn cap; `settled` would matter only
     if churn were very slow.
   - `analysis report` shows `stop_reason` per run, `compare` an `end`
     column.
4. **Innovation stops too early under congestion**: on the congested grid
   at iterations 14-26 (gain 0.12-0.2 under noise 0.23 at shares of
   37-50%), ending 13.6 below the limit, while fixed 10-15% reaches
   9.3-9.7. Ideas: a lower cap under congestion, judging the gain at a
   smaller share before stopping, or requiring the gain to stay under the
   noise at a low share.
5. **A gridlock can end an adaptive run (bug, found 14 Dec on Sioux Falls).**
   A jam makes placebo reruns score far below their best and the churn
   jump, so the noise (and in innovate the gain) collapses and the policy
   stops on it. The select-only jam check (`jam_share`) was removed 15 Dec:
   it never fired, and with both tests required a jam can't end select-only
   alone. Instead the controller logs a **warning** every iteration where
   over 1% of the selected plans (run again, not innovations) are
   **unfinished** at the end of the simulation (MATSim's stuckAndAbort; the
   metric was `stuck`), with the innovating plans' share alongside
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
6. **Still open from before**: the 90% ceiling (`highcap`) decision, the
   stop-test default (mean or z), and the user's point that adaptive
   executed scores dip under the baseline while innovating (compare
   `score_best_mean`).
7. **Plots**: `plots.py` doesn't draw the congested grid's efficiency
   figure. Measuring the best plans' load on Kelheim (the docs' loading
   section cites the earlier Sioux Falls runs) would need naive and
   baseline runs with the load (`_L500` without `_nw`).

8. **Mobsim features (15 Dec): vehicles, passing, walks. Done, not
   committed.** Every mobsim now has:
   - each leg's vehicle (PCE and maximum speed, the mode's or the person's
     own);
   - `link_dynamics="passing"` (MATSim's PassingQ; AgentSim refuses it);
   - walks to and from the network (`Scenario.access_egress_mode`).

   The MATSim loader reads `qsim.linkDynamics`, `routing.accessEgressType`
   and the vehicle types' speeds. Tests: `tests/test_vehicles_and_walks.py`.
   HermesSim's default kernel is within 2% of before; passing is about 35%
   slower than FIFO. Follow-ups:
   - ~~Rerun Kelheim's iteration-0 check against MATSim~~ (done 15 Dec,
     see 9).
   - The Open Kelheim and Open Berlin preparations, and the showcase
     numbers, predate walks and speed caps: rerun them to see what changes.
   - `tests/test_transit_scenarios.py::test_siouxfalls_runs` fails with 60
     agents stuck in network-mode transit. It fails the same way on
     `0c6b1fe`, so this change didn't cause it.
   - The DSim tests need `pymetis` (85 of them fail without it); with
     morton partitions they all pass.

9. **Pt fares (15 Dec). Done, not committed.** `scoring.fares` in a
   MobSlim config (`mobslim.scoring.fares`): flat, distance (MATSim's
   distance-based fares) and zone rules, chained; caps per day
   (`cap_factor`, `daily_cap`); a per-person `fare_factor`. Zones are a
   transit stop attribute (now read from MATSim schedules). Scoring only;
   `PersonMoney` events only when a handler wants them. Tests:
   `tests/test_fares.py`. Follow-ups:
   - Open Kelheim: done. `run.py` `kelheim_fares()` (checked against the
     source of MATSim 2025.0-PR3328's `DistanceBasedPtFareHandler`, which
     Kelheim v3.1.1 uses). Iteration 0 against MATSim's stored scores:
     persons -0.25 on average (median +0.57; was +2.24 before walks and
     fares), corr 0.944 (0.998 without the stuck-like persons); pt users'
     median 0.02 (+5.4 without fares), with a tail paying more here.
   - Open Kelheim: 222 persons score as stuck (MATSim 142; 191 before
     walks) and 1.2% of plans don't finish by 36:00. Look at why.
   - The Kelheim experiment runs predate fares and walks: rerun to compare.
   - MATSim configs: the `ptFare` module isn't read (Kelheim sets its fares
     in Java anyway).

10. **Open Berlin closer to its Java run (15 Dec). Done, not committed.**
    Read `OpenBerlinScenario` v6.4 (and the MATSim 2025.0-PR3653 sources it
    uses). Now:
    - activity opening and closing times (`Activities`) in the prepared
      config (`showcase/open_berlin.py`; the 1% and 10% initial configs
      were regenerated);
    - `linkDynamics=PassingQ` kept, and the experiments' mobsims get it
      (`Setup.mobsim` now passes `link_dynamics`);
    - the income-dependent marginal utility of money (`income_scorer`);
    - bike routed at its own free-flow times, never congested ones
      (`Scenario.free_speed_routed_modes`, as `BicycleTravelTime`);
    - walks and vehicle speeds, which the loader now reads.

    Already the same: ride's scoring from car's, the strategies, and no pt
    fares; kinematic waves (since 15 Dec, see 11). Still different:
    - `insertingWaitingVehiclesBeforeDrivingVehicles`;
    - MSA scores (MATSim averages each plan's scores from 90% of the
      iterations: it changes which plans ChangeExpBeta keeps at the end,
      not just the reports); the annealer.

    Since (15 Dec, not committed):
    - SubtourModeChoice `behavior` (default `betweenAllAndFewerConstraints`,
      as both configs; MATSim configs are read as written): whole-day
      candidates for 38% of Berlin's persons, open plans, top-level
      subtours may move vehicles. Subtours that mix a chain-based and
      another mode raise, as MATSim (`on_mixed="skip"` leaves them out;
      the experiments use it: 28 persons in Berlin 1%, 11 in Kelheim 25%,
      by our coordinate locations; `coordDistance` is not read);
    - `routing.networkModes` read (`Scenario.network_routed_modes`; YAML
      `routing.network_modes`): other link modes are teleported;
    - travel times per mode (`Scenario.travel_time_sources`, from
      `travelTimeCalculator.separateModes`/`analyzedModes`; YAML
      `travel_time.sources`): Berlin learns car and truck separately, ride
      routes at car's and freight at truck's (its Java bindings, in
      `run.py`). About 0.5 s an iteration on Berlin 1% (5.6 s against 5.0);
    - Berlin's freight and commercial traffic reroute (`freight_rule`;
      share policies' `innovate_only`), as `OpenBerlinScenario`; Kelheim's
      stay select-only (its Java runner not checked).

    Not yet done:
    - an iteration-0 check against MATSim's stored scores (needs the
      calibrated output plans);
    - rerunning the Berlin experiments, which predate all of this.

11. **Kinematic waves (15 Dec). Done, not committed.**
    `traffic_dynamics="kinematic_waves"` (MATSim's `qsim.trafficDynamics:
    kinematicWaves`, read from MATSim configs; YAML `mobsim.traffic_dynamics`,
    and `mobsim.link_dynamics`, which the YAML schema lacked) in QSim (both
    clocks), HermesSim, PSim and DSim; AgentSim refuses it. Holes travel back
    at 15 km/h; MATSim's inflow capacity (`INFLOW_FROM_FDIAG`, refilled up to
    one second's worth, nodes before links: `_common.Inflow`, checked against
    MATSim's `QueueWithBuffer` on main); storage raised to `cap * (T_f +
    T_h)`. Departures need storage only. Docs: simulation/design-detail.md,
    "Kinematic waves". Tests: `tests/test_kinematic_waves.py` (105).
    - HermesSim compiles it as a separate kernel (`Sim<PASSING, CLASSES, X>`,
      `X = ()` or `KwHot`): queue kernels unchanged (within ±3%,
      `benchmarks/kernel_bench.py`). Kinematic waves +21-32% on the 80x80 grid,
      +18% on Kelheim 25%, +24% on Berlin 1% (iteration 0). Link state 128
      bytes; holes in a ring arena, released lazily (`occ - rel`, both only
      grow, so laziness cannot change a comparison; the Python reference
      releases eagerly and matches bit for bit, weights included).
    - PSim and DSim keep a `VecDeque` of holes per link, released lazily
      (`next_rel`); cost: Outstanding 3.
    - The experiments now run Kelheim and Berlin with kinematic waves, as
      their Java runs (`kelheim_config`/`berlin_config` set them; the
      showcase preparations still drop them so the performance showcase
      compares like with like). **Runs before this are queue dynamics**,
      under the same run ids.
    - Iteration 0 (`experiments/kinematic_waves/iteration0.py`, routed
      input plans, HermesSim): Kelheim 25% barely changes (car legs +0.4 s,
      score -0.001, 511 unfinished either way); Berlin 1% initial plans
      gridlock more (unfinished 2,478 -> 3,725, mean score 68.2 -> 55.1): at
      1% the inflow capacity (scaled by the flow factor, as MATSim's) lets
      one car per 234 s into a lane, below a 1,800 veh/h link's flow.
    - Differs from MATSim: holes take the hole time, without MATSim's one or
      two steps of lag; HermesSim/PSim have no buffer, so a hole starts when
      the car leaves (DSim: where the storage is freed, MATSim's place with
      `buffer_in_storage=False`); departures need storage (MATSim: neither).
      `withHoles` and the deprecated inflow settings are unsupported.
    - To check with a MATSim run of our own: the effect on Berlin and
      Kelheim against their Java outputs.

## Open Kelheim

Open Kelheim v3.1.1 (TU Berlin VSP; inputs v3.0), its calibrated 25% sample
(44,392 agents: 42,455 persons, 1,937 freight), from its input plans.

- `showcase/open_kelheim.py` downloads and prepares it
  (`python showcase/open_kelheim.py 25pct`; also `1pct`, `10pct`), adding
  what `RunKelheimScenario` does in Java (SnzActivities' activity params
  with opening times, capacity factors = sample, freight on car links).
  `run.py` adds the income-dependent marginal utility of money
  (`kelheim_scorer`) and keeps freight select-only (as Berlin). Its module
  docstring lists every change and gap.
- Cost: about 8.3 s an iteration and 5 GB per run (450,457 links): at most
  4 at a time.
- Checked against MATSim (iteration 0 against the scores MATSim stored):
  persons +2.24 on average (correlation 0.957), freight -32. Almost all of
  the persons' gap: mobslim has **no access/egress walks for network
  modes** (`routing.accessEgressType=accessEgressModeToLink`; Open Berlin
  has the same gap). Car is relatively cheaper than in MATSim; method
  comparisons are still like for like. Not modelled: distance-based pt
  fares (now possible, see Next 9), SubtourModeChoice's `betweenAllAndFewerConstraints` and
  `coordDistance=100`, MSA scores.
- **Which MATSim scores (15 Dec).** Plan scores (`output_plans`,
  `scorestats`, the input plans' scores) are averaged over iterations when
  the config sets `fractionOfIterationsToStartScoreMSA` (both scenarios:
  0.9); one execution compares with MATSim's experienced plans. But the
  published `output_experienced_plans` of Open Kelheim (25%) and Open Berlin
  (1%) carry their `output_plans` scores bit for bit (Berlin's run had
  `writeExperiencedPlans=false`), so no raw last-iteration scores are
  published. Kelheim against its output run's own plans (executed with their
  routes): the same as against the input plans (persons -0.24, median
  +0.57, correlation 0.944, finished 0.998; freight finished +0.46, 302
  not finishing). Still to do: a one-execution reference needs MATSim runs
  of our own (no Java on this machine). mobslim now averages as MATSim
  (`ControllerParams.score_msa_start`, read from the configs) and reports
  `score_experienced` (each iteration's executions) beside `score_executed`
  (plan scores); verification compares experienced plans (the cases write
  them; the frozen fixtures, one iteration with learning rate 1, are the
  same either way; refreeze to include them).
- **Loader gaps to fix** (`src/mobslim/config/matsim.py`; worked around in
  the preparation step):
  - `routing.networkModes` isn't read: any mode a link allows is routed on
    the network.
  - ~~`routing.accessEgressType` isn't read or flagged.~~ Read (15 Dec).
  - Links of length 0 are rejected (MATSim allows them).
- To check: whether Open Berlin's preparation (`showcase/open_berlin.py`)
  also needs opening times, if Open Berlin's Java run uses SnzActivities.

## Notes

- Environment:
  - Use `uv run --no-sync`, or `uv sync --group docs --group rust`; a plain
    `uv sync` removes the Rust kernels.
  - `pymetis` has no Windows wheel (the dsim tests fail regardless).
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
