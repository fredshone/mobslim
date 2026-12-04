# Adaptive innovation: progress

Branch `adaptive-innovation`. Newest entries first within each section.

## Phase 0: Windows setup (done, Fri 4 Dec)

- Rust updated 1.78 -> 1.100.1 (1.78 can't build `mobslim-io`:
  `byte_slice_trim_ascii`). `uv sync --group rust --extra parquet` builds
  all five kernels.
- `MOBSLIM_SIOUXFALLS` = `C:\Users\fred\Projects\matsim-libs\examples\scenarios\siouxfalls-2014`
  (user environment variable).
- Machine: 24 physical / 32 logical cores, 32 GB RAM. Sleep and hibernate off
  on AC.
- **s/iteration on Sioux Falls: ~0.38 s** (HermesSim, published strategies,
  ~4% innovation: 0.27 s simulation, 0.04 s replanning, rest scoring and
  travel times). A 3,000-iteration reference run is ~20 min, so the run
  budget is no constraint: Phase 2 keeps the full plan (3 reference seeds at
  3,000 iterations, 3 seeds of every sweep length).
- Test suite on Windows: 1,459 passed, 86 failed before any change:
  - 52 DSim tests: `pymetis` has no Windows wheel and doesn't build. DSim
    isn't used here. Not fixed.
  - 3 Weave tests: `fork` start method (Unix only). Not used here. Not fixed.
  - `test_traversal_sums::test_uneven_bins_sum_like_their_slots` failed in
    the full run, passes alone (order-dependent). Not investigated.
  - `test_transit_scenarios::test_siouxfalls_runs` (skipped on CI, which has
    no Sioux Falls): with network-routed buses 60 pt riders are stuck on the
    initial plans (buses late in car traffic). Expected; it clears in
    iteration ~12 of a run. Test left as is.

### Decisions

- **Mobsim: HermesSim** (Rust), not the published QSim (Python QSim is far
  slower). Same for every method, so comparisons are fair.
- **HermesSim stuck time 10 s (its default), no end time**, not the config's
  `stuckTime=3600`, `endTime=30:00:00`: with 3,600 s HermesSim gridlocks on
  the initial (all-car) plans (75k of 84k agents still travelling at 30 h).
  With 10 s: 26 stuck at iteration 0, 0 from iteration 12.
- Transit vehicles run on the network (MATSim QSim's behaviour; what
  `from_matsim_config` does).

## Phase 1: SubtourModeChoice (done, Fri 4 Dec)

- `replanning/modules.py`: `subtours`, `subtour_choice_set`,
  `SubtourModeChoice` (`mutate`, `mutate_batch`), ported from MATSim's
  `ChooseRandomLegModeForSubtour` / `TripStructureUtils.getSubtoursFromTrips`
  (matsim-libs checkout of 2026-01-20): behaviour
  `fromSpecifiedModesToSpecifiedModes`, chain-based modes, vehicle location,
  mass conservation, car availability, `probaForRandomSingleTripMode`,
  single-trip subtour modes.
- Location of an activity: coordinates, else link, else node (MATSim:
  facility, else link). Sioux Falls activities at one facility share
  coordinates, so this matches.
- Config: MATSim `subtourModeChoice` module and strategy `SubtourModeChoice`;
  mobslim strategy `subtour_mode_choice`. MATSim's per-strategy
  `disableAfterIteration` is now translated when every innovative strategy
  shares it (Sioux Falls: 2900 -> innovation off from iteration 2901).
- Gaps: `betweenAllAndFewerConstraints` behaviour and `coordDistance` are not
  implemented (Sioux Falls uses neither).
- Tests: `tests/test_subtour_mode_choice.py` (subtours incl. nested and
  repeated locations; hand-worked choice sets; MATSim's activity chains with
  the "car never teleports" check over long random walks; never car without
  availability; batch == per plan; config).

## Phase 2: instrumentation and baselines (code done Fri 4 Dec 22:05)

- `Controller`: `on_scored(state, raw_scores)` listener hook between
  `score_all` and `apply_scores`; a listener may set `state.stop` to end the
  run (`iterations` is then a maximum).
- `VectorRunner`: records `last_choice` (strategy per person),
  `last_strategy_names`, `last_innovative`, `last_source_score` (score of the
  plan an innovation copied); accepts a manager with `choose_many(iteration,
  rng, n, population)` that picks each person's strategy (default path
  unchanged: same random numbers).
- `replanning/innovation.py`: `measure` (gain, drift), `link_volumes`,
  `InnovationStatsListener` (PLAN §7 files).
- `experiments/adaptive_innovation/run.py` (resumable launcher, one OS
  process per run), `grids.py` (multimodal and mode-only grids),
  `analysis.py` (freeze, report), `plots.py`.
- Baselines launched 22:08: reference x3 (3,000 it.), fast sweep x3 seeds x
  {100, 200, 300, 600, 1,000}; 12 in parallel, ~1 s/iteration each.

### Decisions (Phase 2)

- **Gain statistic: plain mean, not the median.** In the first baseline data
  the median gain is 0 from iteration ~3 on (most innovations don't beat the
  best plan), and a mean clipped at the 95th percentile is 0 too once fewer
  than 5% improve (iteration ~100 at 30%). The plain mean declines smoothly
  (fast_L200_s1: 0.11 at it. 5, 0.021 at 25, 0.0095 at 50, 0.003 at 100,
  0.0007 at 175); the largest single gains are ~1 util, so one lucky score
  among thousands of innovators moves it by a few percent. EMA smoothing and
  `share_max` remain the guard against lucky scores.
- **Disk: 4.1 GB free on C:.** `innovations.parquet` logs every innovation
  for iterations < 50, then every 25th iteration (~20 bytes/row). Metrics
  are per iteration regardless.
- **Final state = mean of the last 10 iterations** (score, mode shares,
  link volumes), for every method, to damp single-iteration noise.
- **Link volumes**: car vehicles entering each link (from the links each leg
  got through), not pt vehicles.
- **Mode shares**: share of legs (one leg per trip in mobslim).
- **Target and epsilon** (frozen by `analysis.py freeze` from the fast run
  with the shortest equivalent length, mean over its 3 seeds): target =
  EMA(gain)/EMA(|drift|) at mid-run; epsilon = EMA(gain) at the last
  innovating iteration (where that run stops innovating and still ends
  equivalent).
- Grid scenarios (tests and demo only, not judged against MATSim): target
  0.8, epsilon 0.01, max 300 iterations, chosen by hand.

## Phase 3/4: adaptive share and per-agent (code done Fri 4 Dec 22:15)

- `replanning/adaptive.py`: `AdaptiveShare` (learner, cooling, stop),
  `AgentBandit` (scorecards, pooling k=3, Thompson bids, disruption weight 3
  for mode change, 10% exploration floor, mode mask from
  `can_change_mode`), `StabilityRule`.
- Mode-only grid redesigned: congestion made time mutation the best
  innovation, so the grid now has slow, uncongested roads (3 m/s) and fast
  timetabled buses, and typical durations matching the initial day. Mode
  change then leads early (bids at it. 8: 730 mode, 428 time, 42 reroute);
  later time mutation takes over as those who gain from the bus have
  switched.
- Tests: `tests/test_adaptive_innovation.py` (gain/drift; share down when
  drift rises; cooling reaches 0 and stops; stability wait; forced cooling
  before the cap; reproducible seeded grid run that stops itself; bandit
  prefers mode change on the mode-only grid; exploration floor; no mode
  change without alternatives).

## Baseline results and replan (Fri 4 Dec 22:40, before any adaptive SF run)

Reference (3 seeds, 3,000 it., ~29 min each with 12 runs in parallel), final
window: score 20.044 (sd 0.004), car 0.626, pt 0.242, walk 0.131 (sd < 0.001).
Tolerances: score ± 0.100 (0.5% floor), each mode share ± 0.01 (1 pp floor),
link volumes: the reference seeds agree with each other on 100% of links
(GEH < 5).

**No fast length (5% select tail) is equivalent.** Mode shares approach
the reference with length but slowly (car: -0.14, -0.12, -0.10, -0.06,
-0.03 at 100..1,000 iterations; GEH share 6%..88%).

**Finding: the select-only tail moves mode shares a lot.** While innovating,
the reference's car share is flat at ~0.535 from it. 400 to 2,899; in its
99 select-only iterations it climbs to 0.627 (still rising). fast_L1000:
0.47 while innovating, 0.60 after its 50 select-only iterations. So the
result depends on the tail's length, and the plan's "innovation off for
the last 5%" (5-50 iterations for runs of 100-1,000) is not comparable with
MATSim default's 99.

**Decisions (gate: replanned without human input):**

1. Every method ends with (at least) **100 select-only iterations**, as
   MATSim default. New sweep `fast100_L{200,300,600,1000,2000}` x 3 seeds
   (innovation off for the last 100); it is "MATSim fast" in the headline.
   The planned 5% sweep is kept and reported as found. Adaptive methods:
   `min_select_iterations = 100`.
2. **Stability rule recalibrated** (the plan says to check it against the
   reference's select-only phase, then freeze): the planned 0.1% score /
   0.5 pp shares never holds in 2 of 3 reference seeds within their 99
   select-only iterations. Frozen: window 20, score range < 0.3%, every
   mode share range < 1 pp (holds after 67, 69, 69 select-only iterations).
3. **Target and epsilon basis**: the shortest fast100 length equivalent for
   every seed; if none, the reference itself (target = EMA gain/drift ratio
   at its mid-run, iteration 1,450; epsilon = EMA gain at its last
   innovating iteration, 2,900). Fixed now, before fast100 results.

## Adaptive results v1 (Fri 4 Dec 23:26), frozen settings

Frozen (results/frozen.json, copied to frozen.json here): basis = reference
(no fast100 length equivalent for every seed: mode shares match to < 0.003,
but scores miss by -0.09..-0.40, worse for longer runs); target 0.2428,
epsilon 0.00039.

| run | iterations | score | car | pt | walk | GEH<5 | equivalent |
|---|---|---|---|---|---|---|---|
| ashare s1/s2/s3 | 999 (cap) | 20.005/19.985/20.003 | 0.627 | 0.236-0.238 | 0.135-0.136 | 81/84/78% | no (volumes) |
| aagent s1/s2/s3 | 999 (cap) | 19.946/19.957/19.966 | 0.660/0.644/0.655 | 0.22-0.23 | 0.12-0.13 | 78/92/78% | no (car share, volumes) |

- **Adaptive share** goes 0.3 -> 0.4 (cap) for ~70 iterations, then down to
  share_min (0.02) by it. ~140 as gain/drift falls below target, and stays
  there: EMA gain at 2% is ~0.0005-0.002, above epsilon, so it never cools
  by itself; forced cooling at it. 880. Its innovating score reaches the
  reference's pre-tail level (20.07) at it. 880 (reference: 2,900). Passes
  score and mode shares (no fast run does); fails link volumes.
- **Adaptive per-agent**: mode change's disruption weight 3 starves it
  (~4-8% of innovations); car share stays ~0.73 while innovating, ends
  0.64-0.66. At it. ~190 the share jumps back to 0.4 for ~50 iterations (a
  burst of mode-change gains raises the ratio). Fails car share and volumes.
- Link volumes seem to need many reroutes per agent: reference ~39 (4% x
  1/3 x 2,900), ashare ~18, fast100_L1000 ~90 (93-96% GEH).
- Ablation k=0 crashed (bug: persons with no record bid NaN, fixed in
  8d30eeb); rerun.

## v2 follow-up (decided Fri 23:35, after v1 results: post hoc, labelled so)

No frozen threshold changes. New methods/baselines, reported alongside v1:

- `ashare2`, `aagent2`: also cool once the share has been at share_min for
  `patience` (20) iterations (the controller already says innovation is
  not worth its noise there). Uses only frozen parameters.
- `aagent2-w1`: aagent2 with disruption weight 1 for mode change (ablation).
- `refshort_L{500,1000,1500,2000}`: MATSim default's weights at shorter
  lengths, innovation off for the last 100 iterations: how short can the
  default settings be?
