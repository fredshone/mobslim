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

## v2, ablation and refshort results (Sat 5 Dec 00:00)

| run | iterations | score diff | car diff | GEH<5 | equivalent |
|---|---|---|---|---|---|
| refshort_L500 x3 | 500 | -0.07..-0.08 | +0.003..0.004 | 79-81% | no (volumes) |
| refshort_L1000 x3 | 1,000 | -0.01..-0.04 | < 0.001 | 85-87% | no (volumes) |
| **refshort_L1500 x3** | **1,500** | -0.005..+0.01 | < 0.001 | 96-98% | **yes, 3/3** |
| refshort_L2000 x3 | 2,000 | -0.02..-0.04 | < 0.001 | 100% | yes, 3/3 |
| ashare2 x3 | 272-276 (stopped itself) | -0.16..-0.18 | +0.007 | 88% | no (score, volumes) |
| aagent2 x3 | 235/399/427 (stopped itself) | -0.30/-0.07/-0.11 | +0.11/+0.03/+0.04 | 22/74/68% | no |
| aagent2-w1 x3 | 277-285 | -0.10..-0.21 | +0.013..+0.027 | 77-89% | no |
| aagent-k0 x3 | 999 (cap) | -0.00..-0.06 | +0.02..+0.03 | 72-83% | no (car, pt, volumes) |

- **Headline: MATSim default's settings are equivalent at 1,500 iterations,
  half the published length.** Link volumes are the binding criterion for
  every method.
- Per-strategy usefulness/cost (reference_s1, from innovations.parquet):
  failed mode changes cost ~1.7 utils (time 0.3-0.5, reroute 0.03); after
  it. 200 only 5% of mode changes improve, after 1,000 0.3%. Reroute still
  improves 24% after 1,000 (tiny gains). In the docs page.
- Known quirk: on the first innovating iteration the bandit has no data, all
  bids tie and argmax picks the first strategy (reroute) for everyone. One
  iteration; not fixed.

Docs page: docs/optimisation/adaptive.md (+ index). Figures and tables:
`python -m experiments.adaptive_innovation.plots`.

## v3 (decided Sat 5 Dec, after v1/v2 results: post hoc, labelled so)

Reporting: **distances from the baseline replace pass/fail.** The baseline
(MATSim's Sioux Falls config, 4% innovation for 3,000 iterations, run id
`reference`) is treated as the correct result. Per run: score and mode-share
differences, % links with GEH < 5 and mean link GEH (baseline seeds are
compared leave-one-out, to show seed noise). The frozen tolerances stay in
`frozen.json` and `report.json` for the record but are not used in the docs.

New runs:

- `r15_L{200,300,600,1000,2000}`: 15% innovation (select 0.85; reroute,
  mode, time 0.05 each), innovation off for the last 100.
- `anneal_L{500,1000,1500}`: share decays geometrically from 30% (it. 1)
  to 4% (last innovating it.), then 100 select-only (`AnnealedShare`).
- `ashare-nb`, `aagent-nb`: no share floor or cap (0 to 100%) and no
  cooling ramp (straight to select-only, as every MATSim setup does). The
  cooling ramp had no recorded rationale and only ever ran from the 2%
  floor; v1/v2 keep it. Expected (from v1's pinned ratio, ~0.11 against
  the 0.243 target): the share decays ~15% per iteration once gains fall,
  reaches ~0 within ~60 iterations, can't recover (no innovators, no gain
  data), and neither stop trigger fires: runs to the cap.

Link volumes are compared at the end only (no per-iteration recording).

v3 outcome: 4 of 6 unbounded runs did stop by themselves (the epsilon
trigger fired while there were still innovators); 2 locked in at zero
innovators and ran to the cap as expected.

## v4 (decided Sun 6 Dec, after v3: post hoc, labelled so)

Analysis of v1/v2 (see the docs page): the final score depends on how long
a run innovates at a low rate before select-only, not on how much it
innovates in total; v1 (which ran to its cap at the 2% floor) beat v2 (which
stopped 20 iterations after reaching the floor) by 0.07-0.12. Neither
version's stop rule ever judged the stop (v1: forced before the cap; v2:
the pinned trigger). Outcomes are strongly autocorrelated (35-75
iterations), so a statistical stop rule needs hundreds of iterations at a
low rate, and stationarity alone accepts 30% innovation, which ends 0.36
below the baseline. Stopping criteria will be studied on full-length runs.

All earlier runs were moved to `results_v3/` (not deleted). New runs, all
into `results/`:

- **Every fixed setup rerun** (reference, refshort, r15, fast100, anneal;
  not `fast`, the 5%-tail sweep): same seeds and settings, now also
  recording trip duration and distance.
- **Four adaptive variants**, all unbounded (share 0-100%), no stop
  triggers (epsilon 0, no pinned trigger): innovation is forced off for
  the last 100 of 1,000 iterations, with no cooling ramp. Same target
  (0.2428), EMA and eta as before; no disruption weights (every kind
  judged on gain alone); bandit k = 3, explore 10%, discount 0.95.
  - `ushare`: one share; random agents; kinds by equal weights.
  - `uagent`: one share; agents learned per agent from gains pooled over
    kinds (`AgentBanditParams(pooled=True)`); kinds by equal weights.
  - `utype`: one share per kind, each updated from its own gain against
    the common drift (`AdaptiveShareParams(per_kind=True)`); total capped
    at 100%; random agents.
  - `uagenttype`: the per-kind shares of `utype`; each kind's budget goes
    to the agents with the best draws for that kind, one kind per agent.
- **Trip duration and distance**: per iteration, per mode and over all
  modes (weighted by trips; trips = legs here), in `metrics.parquet`; the
  last 10 iterations' means in `final_summary.json`; distances to the
  baseline as relative differences.

Expected: as in v3, unbounded shares can reach zero innovators and lock
(no gain to measure); per kind, a kind can lock at zero on its own.

## v4 results (Sun 6 Dec, 23:40)

66 runs, `--parallel 9` (14 at a time ran out of commit memory: about
1.2 GB per run), about 2.5 h. No failures. The fixed reruns reproduce v3
exactly (reference_s1 score 20.048975 both times), so `frozen.json` holds.

- **All 12 adaptive runs lock at zero innovators**, at iteration 128-211:
  100% share by iteration 10, 2-5% by 100, then zero. The forced end at
  900 never matters; each run is a burst of innovation and about 750
  select-only iterations. Only one recovery seen above zero (utype_s1: 3%
  back to 65% around 160, mostly time mutation).
- **Per kind**: reroute and mode change cut to ~0 by iteration ~50; time
  mutation peaks at about half of agents. Per agent: 6-7 reroutes, 7-9
  mode changes, 21-30 time mutations (ushare/uagent: 13 of each).
- **Distances** (1,000 it.): score -0.15 to -0.17 (ushare), -0.16 to
  -0.19 (uagent), -0.12 to -0.21 (utype), -0.13 to -0.15 (uagenttype);
  car +0.8 to +1.0 (ushare, uagent), +2.1 to +2.3 (per-kind); mean GEH
  2.7-3.0 and 3.7-4.0 (4% at 1,000: 2.2); trip duration +7 to +18%.
  Per-agent learning changes little against random.
- **Scores peak as innovation dies away** (it. 95-130): 20.02-20.03
  (ushare, uagent), 20.13-20.16 (per-kind, above the baseline's 20.04),
  then fall to 19.84-19.92 as the car share rises: the select-only
  transient, early. Relevant to the stopping-rule analysis.
- **Trip duration is the most discriminating measure**: distance within
  1.5% for every fixed setup, duration 39-45% long for 30% innovation,
  23-33% for 15%, 9-13% annealing, 2-6% short for 4% at 1,000-1,500.
  It tracks the congestion the select-only tail creates.

Next (with the user): a floor or minimum innovators per kind so gains
keep being measured; stopping rules studied on these runs; weigh each
kind's gain against its cost (rerouting cheap, needed for volumes).

Tail figure fix (Mon 7 Dec): `fig_tail` aligned every run at the forced
select-only start (iteration 900), which for the adaptive runs was ~750
iterations after their innovation had already ended. Now aligned at the
iteration after the last innovator (`plots.innovation_end`; identical to
the forced start for fixed setups), 50 before to 250 after. Adaptive
share/per-agent: car 0.51-0.56 at -50, 0.59-0.62 at the stop, 0.634-0.636
at +100; score peaks 10-40 it. before the stop. Per-kind: car already
0.64-0.65 at the stop (mode change cut ~iteration 50).

## v5 (decided Mon 7 Dec, after v4: post hoc, labelled so)

The v4 step rule is an integral controller on ln r (ln s_t = ln s_0 +
eta * sum(ln r - ln r*)): with r below target for long it winds the share
down geometrically, to an absorbing zero. v5 drops the target, the step
(eta) and the EMA, and sets the share directly from r = G / D:

- share = r / (1 + r) = G / (G + D) (the logistic of ln r); per kind, a
  multinomial logit with re-running as the option of utility 0:
  share_j = r_j / (1 + sum_k r_k), r_j = G_j / D; a kind with no gain
  measured yet takes the pooled r.
- No EMA (ema = 1: each iteration's raw means; a missing measurement holds
  the last one).
- Start at 100%. Nobody re-runs a plan then, so iteration 2 innovates
  nobody to measure drift (`measure_drift`); the rule applies from
  iteration 3.
- Per agent: the share's gain is measured on the bandit's random
  (explore, 10%) innovators only (`gain_from_explore`).
- As v4 otherwise: innovation off for the last 100 of 1,000 iterations,
  no stopping triggers, no disruption weights, 3 seeds. Run ids `lshare`,
  `lagent`, `ltype`, `lagenttype` (group `logit`). Fixed runs not rerun.

## v5 results (Mon 7 Dec, 13:47)

12 runs, `--parallel 6`, about 30 min, no failures.

- **Every run still ends at zero innovators, by a different route.** The
  share follows one iteration's mean gain, whose noise is pure sampling
  noise: sd(ln G) ~ 19/sqrt(n innovators) (gains are extremely heavy
  tailed). Late in a run the share swings x2-4 between iterations; a dip
  to a few dozen measured innovators with no gain gives G = 0 exactly,
  s = 0, held for good. lshare at 680-733; lagent 160-256 (gain on the
  10% explorers only); ltype 431-877; lagenttype 192-243. Per kind,
  reroute and mode change hit their own G = 0 by 44-170.
- lshare: 74-78 innovations per agent (step rule 39); score while
  innovating about 20.0-20.07 (baseline final 20.04); mean GEH 1.9-2.0
  (step rule 2.8-3.0; 4% at 1,000: 2.2). Final score -0.17 to -0.22.
- Per-kind: car share 0.65 within ~100 it. (mode change cut), time
  mutation alone; scores 20.16-20.18 while innovating, trips 17-20 min;
  the select-only tail drops them to 19.82-19.85 with car share flat and
  trips to ~32 min: the tail undoes departure-time spreading too.
- All variants: final score -0.17 to -0.24, car +0.8 to +2.4 pp, trips
  +17 to +25%.

Next (with the user): handle the gain's sampling noise explicitly (pool
gains to a precision, or a minimum number of measured innovators), not a
fixed EMA weight.

## v6 (decided Mon 7 Dec, after v5: post hoc, labelled so)

v5's share followed one iteration's noisy mean gain. v6 smooths by the
innovation rate (the user's proposal): EMA weight of the newest value
a_t = innovators_t / persons, so the window, 1 / a_t iterations, is the
time each person takes to innovate once and every estimate pools about one
innovation per person (sd ln G ~ 19 / sqrt(84,110) ~ 7%) at any rate.
An iteration with no innovators changes nothing, so a single zero gain can
no longer zero the share.

- Logit rule as v5: share = r / (1 + r); per kind r_j / (1 + sum r_k).
- Pooled: gain and drift smoothed with the total rate. Per kind: kind j's
  gain and its own copy of the drift smoothed with kind j's rate (each
  ratio compares gain and drift over the same window).
- Per agent: same weights; the share's gain still from the random
  (explore, 10%) innovators only, so ~0.1 N pooled (about 3x noisier).
- Start at 50%; v5's drift-measuring iteration (after a 100% start)
  removed; the logit rule now refuses start >= 1. So the v5 runs (l*) can't
  be rerun with this code; their results stay on disk for comparison.
- Run ids `sshare`, `sagent`, `stype`, `sagenttype` (group `smooth`);
  otherwise as v4/v5 (off for the last 100 of 1,000, no triggers).

## v6 results (Mon 7 Dec, 14:37)

12 runs, `--parallel 6`, about 35 min, no failures. **No lock-in: every
run innovated until the forced stop at 900.**

- Share: 50% -> 54-77% within 10 it. -> ~16% at 100, 6-9% at 200, ~5% at
  300, mostly 2-5% from 500 (all seeds of share/per-agent climb back to
  ~8-10% around 600-650 as drift dips). 78-93 innovations per agent.
- Final (1,000 it.): score -0.10 to -0.11 (sshare), -0.09 to -0.13
  (sagent), -0.07 to -0.11 (stype), -0.04 to -0.09 (sagenttype): about
  annealing's -0.10 to -0.12. Car +0.1 to +0.4 (share, per-agent), +1.3
  to +1.6 (per-kind). Trips +9 to +14% / +1 to +9%. Mean GEH 1.65-1.67
  (sshare), 1.3-1.9 (sagent), 2.5-2.6 (per-kind); 4% at 1,000: 2.2,
  annealing 1.0-1.1.
- At the last innovating iteration: scores 20.03-20.08 (share,
  per-agent), 20.15-20.17 (per-kind); the select-only tail costs 0.1-0.2.
- Per kind at the end: mode 0.2-0.4%, reroute ~2%, time 2.3-3%; per
  agent ~21 reroutes, 16-18 mode changes, 43-47 time mutations.

## Linear charts only in the docs (2026-12-07)

The docs page now shows linear scales only (the Linear / Log tabs and the
sphinx-design dependency are gone; the distances chart's iteration axis is
linear too). `plots --log` still writes log-scale versions of the
distances, share and kinds charts as `*_log.svg`, for looking at; the docs
don't use them.

## Observed mode proposals (Mon 7 Dec)

Idea (user): mode change proposes modes uniformly; propose them by the
shares agents actually choose instead, to keep the simulation steadier
while much of the population innovates.

Library: `ObservedModeShares` (`src/mobslim/replanning/observed.py`), a
listener. After each mobsim it counts the trips of agents who re-ran a
plan (iteration 0: the initial plans) by mode, per beeline-distance decile
(of those trips) and car availability (the mode modules' rule).
p(m | cell) = (count + 1) / (cell count + modes). `SubtourModeChoice` and
`ChangeTripMode` take it as `mode_weights=`: the current mode left out,
a subtour picked uniformly, then its mode by the mean of its trips' p(m).
`SubtourModeChoice(keep_current=True)` also makes the current mode a
candidate (drawn: the plan is unchanged), the literal "car with p = 0.8".

Smoke tests (140 iterations, 40 innovating, seed 1):
- At the start the weights carry no information in Sioux Falls: every
  car owner drives (66k trips, none by pt or walk) and every pt user has
  no car (`carAvail`). With the current mode left out, a car owner can only
  go to pt or walk, which the table ties; a pt user can only walk. The
  first iterations are the same as uniform (walk 6.1% at iteration 1 in
  both); the early instability is in *whether* agents change mode, not
  which mode.
- Later the table learns pt against walk by distance. At iteration 39:
  walk 20.1% (observed) vs 24.4% (uniform), car 47.6% vs 45.8%.
- `keep_current` freezes the initial split (car 78.2%, walk 0.0% to the
  end; score 19.63 vs 19.87 uniform at 140): each agent's own mode is the
  only one seen in their cell, so it is (almost) always drawn. Not run
  further (`fkeep` stays in run.py, outside the batch group).

Runs (group `observed`, 3 seeds, 1,000 iterations, last 100 select-only):
- `fobs_L1000`: 30% innovation, mode change by observed shares.
- `fmix_L1000`: 30%, mode change half uniform, half observed (5% each).
- `oshare`: v6 Adaptive share with the observed mode change.
- `otype`: v6 Adaptive per-kind with both mode changes as two kinds.
Compared with `fast100_L1000`, `sshare`, `stype`.

Results (all 12 runs done, no failures; means of 3 seeds; docs section
"Proposing modes by observed shares"):
- Walk right while innovating: 13.3% from iteration 100 to 900 at 30%
  (uniform 23.6%; baseline final 13.1%), Adaptive share 13.1% (uniform
  20.0%). The difference goes to pt (38.1% vs 29.1% at 30%); car the same
  (48.6% vs 47.4%; Adaptive share 52.9% vs 52.5%), far below the
  baseline's 62.7%.
- Not steadier: drift of re-runs, iterations 50-900, 0.026 vs 0.020 at
  30% (more pt riders), 0.0102 vs 0.0092 (share), 0.0112 vs 0.0115 (type).
- End no closer: fobs score -0.373 to -0.382 (uniform -0.344 to -0.373),
  car +0.5 to +0.6 pp (0), walk -1.3 pp (-0.2), mean GEH 1.88-1.99
  (1.59-1.66). fmix between. oshare: score as sshare, car +0.5 to +0.6
  (+0.2 to +0.3), walk -0.9 (0), GEH 1.78-1.84 (1.65-1.67).
- otype: the two mode kinds get near-equal shares (gains
  indistinguishable), so mode change as a whole about doubles: 26.8 mode
  changes per agent vs 17.6 in stype; score -0.134 to -0.148 (stype -0.070
  to -0.108), trips +11.6 to +13.4% (+4.6 to +8.6%). The per-kind logit is
  not invariant to splitting a kind (independence of irrelevant
  alternatives, the red bus / blue bus problem).
- Conclusion: what unsettles the early iterations is how many agents leave
  the car, not which mode they try; observed shares fix the walk/pt split
  while innovating and nothing the select-only end doesn't redo.
- Scrapped (user, Mon 7 Dec), distance conditioning included: no measured
  benefit beyond the walk share while innovating, which the select-only end
  resets. Library code, tests, run ids and docs section removed; the 12
  runs are archived in `results_observed/` (git-ignored, can't be rerun
  with the current code). Kept: one line in the docs' next steps on the
  per-kind logit depending on how innovations are split into kinds.

## Mobsim weights: innovators out, and the best plans' load (Mon 7 Dec)

User's idea: compensate in the mobsim for the bias of innovating plans
(adjust road and pt capacities each iteration). Built as per-person
weights in HermesSim (both kernels; `HermesSim(weights=scenario -> array)`):
weight w = w PCE of storage and flow, w places in a transit vehicle;
0 = a probe (queues and waits, takes no capacity). Tests: rust == python
with weights, ones change nothing, PCE / probe semantics, pt fills by
weight. Run-id prefixes: `w`, `b`, `c` (run.py); groups `weighted`,
`bestload`, `bestinnov`; compared with `fast100_L1000` and `sshare`
(docs section "Loading the network as the best plans would", table
`adaptive_weighted.md`; trip durations and distances, no GEH, at the
user's request).

- `w` (`innovator_weights`): innovators 0, others n/(n-k). No effect:
  diagnostic (seed 1, 30%) shows innovators' executed plans 45.5% car vs
  48% for re-runners, so the load bias is not theirs.
- Diagnostic (fast100_L300_s1): best-scoring plans 65% car from it. 50 on,
  executed 47%; car trips ~7 min while innovating; in the select-only
  tail car share 47 -> 63% and car trips 7 -> 31 min.
- `b` / `c` (`best_plan_weights`): drivers weigh best-plan car-km /
  executed car-km, pt riders best-plan pt legs / executed pt legs, others
  1; `c` switches weights off at iteration 900 (fair end), `b` keeps them.
  `b` and `c` identical up to 900 (check passed).
- Results, `c`, 3 seeds: 30% innovation ends at the baseline: score
  +0.015 to +0.022 (was -0.34 to -0.37), car -0.9 pp, trips -2.5 to -3.1%
  (was +40-43%), car trips 18.5-18.7 min (baseline 20.1; was 34-36).
  As close as 4% innovation at 1,000 it. Adaptive share past the
  baseline: score +0.09, trips -12.5 to -12.8%, car trips 15.3 min.
  While innovating little changes (car share same; car trips 7.2 -> 9.0 min
  at 30%, 8.7 both in Adaptive share); drift 0.038 vs 0.020 at 30% while
  innovating, but lower at the end (0.015-0.018 vs 0.034-0.037). `b`
  slightly worse than `c` at the end (score ~0.02 lower).
- Reading: the baseline carries the same bias (smaller), so it is no
  longer a fair target for setups without it. Next: the best plans' load
  on the baseline and other setups; weights in the other mobsims.
- Env note: `.venv`'s docs packages have corrupted RECORD files (null
  bytes); `uv sync` without `--inexact` fails uninstalling them. Use
  `uv sync --group rust --group docs --inexact`.

## v7: every setup with the best plans' load, a new baseline (decided Mon 7 Dec 22:30)

User's decision: rerun every setup with the best plans' load while
innovating (prefix `c`; group `best`: refshort, r15, fast100, anneal at
all lengths, and the four smoothed adaptive variants), but not the
baseline, which stays a conventional MATSim-style run (everyone loads the
network) with innovation **annealed linearly from 4% to 0** over 3,000
iterations, then 100 select-only (run id `baseline_s<n>`, group
`baseline`; `AnnealedShare(..., linear=True)`, start = the config's
innovation share, 3 x 0.01 / 0.73 = 4.1%). The 100-iteration tail matches
every other setup's. Every run is now measured against `baseline`
(`analysis.baseline_ids`); `reference` (the config as is) stays as a row.
GEH dropped from the docs (the user cares about trip durations and
distances); car and pt trip durations added. The docs are condensed: the
earlier rules (step, unsmoothed logit), innovators weighted out and the
`b` variant are a sentence each; their runs stay on disk.
Batch log: `results/batch_best.log`.

## v7 results (Tue 8 Dec, 00:35)

All 60 runs done, none failed (2 h, 8 at a time). Distances from the new
baseline (`docs/_generated/adaptive_distances.md`):

- New baseline: score 20.161 (SD 0.012), car 0.631, trips 22.9 min, car
  trips 15.1 min. It approaches slowly (car 0.55 at it. 1,000, 0.63 at
  3,000; score peaks ~20.17 near 2,500) and its select-only end barely
  moves. Drift rises as the rate falls (0.005 -> 0.018).
- MATSim's config as is (`reference`): 0.12 below, trips +17%, car trips
  +33%: the abrupt switch-off costs it.
- With the load every setup is much closer: score gap 0.00-0.15 (0.11-0.52
  without), trips within ~15% (up to +69% without). Closest: crefshort
  L1500-2000 (score within 0.013, trips within 3%); csshare/csagent at
  1,000 (-0.02 to -0.04, trips +2-4%); canneal L1000-1500 (-0.01 to -0.03).
  30% still -0.07 to -0.12 with trips +11-15% (L300+).
- With the load, runs end 1-2 pp low on car (pt +1-2 pp, distances up to
  -1.7%): car share is 0.617-0.619 after the 100-iteration tail and still
  rising. Per-kind variants +0.4-0.6 pp car.
- Adaptive with the load innovates more late on (8% vs 5% for share and
  per-agent, 90-96 innovations per agent vs 80-85).
- Docs condensed (605 -> 350 lines); GEH dropped; weighted chart and
  table removed.
- Next ideas: ease the weights and innovation out together (the car share
  shortfall); stopping rule.

## v8: docs restructured, run-time check (Tue 8 Dec)

User's requests: standalone baseline + naive methods section (4/15/30%,
annealed at 500/1,000/2,000 as run, everyone loading the network); best
plans' load in its own section (no unweighted dashed shadows elsewhere);
results against the baseline and the best naive method only, no tables;
a simpler select-only-end chart. plots.py rewritten (figures naive_scores,
naive_final, loading_iterations, loading_final, share,
results_iterations, results_final, tail); generated tables dropped.
Best naive = 4% innovation at 1,000 it. (score -0.143, trips +12%; 2,000
it.: -0.147, +20%; 500 it.: -0.194, +2%).

Timing (one run alone, iterations 50-199, scratchpad bench2.py): per
iteration 30% innovation 0.40 s (sim 0.20, replan 0.14, rest 0.06); with
the load 0.51 s (sim 0.30, of which best_plan_weights 0.09); Adaptive
share 0.38 s (replan 0.08 at ~14% share; policy on_scored 6 ms); with the
load 0.49 s (weights 0.10). So the adaptive policy is free; the load adds
~0.1 s per innovating iteration, nearly all best_plan_weights in Python
(could be cached per plan). Batch totals: csshare/csagent 12.5-14.5 min
of iteration time vs baseline 34 min (~40%).

## v9: the load everywhere, new naive methods, verified gain (Tue 8 Dec)

User's requests: per-person weights in every mobsim (DSim: a clear
error), a cheaper `best_plan_weights`, the best plans' load as the default
for every run including the baseline (weighted while innovating, not the
select-only tail), naive methods 5/10/15% and 30% -> 0% at 1,000 it. only,
baseline lines clear and consistent, detail sections for per-agent and
per-kind, improve them, and a principled way for the share to reach 0.

- Weights: QSim, AgentSim (PCE in storage/flow, places in vehicles; float
  transit load, the alighting queue's weights freed for boarders), PSim
  (Python + Rust kernels, identical on any threads); DSim raises
  NotImplementedError naming the mobsims that do. Shared spec tests in
  test_qsim/test_transit (every mobsim), rust == python in test_psim.
- best_plan_weights: per-plan totals (network km, transit legs, uses a
  network mode) cached in a PlanTotals keyed by the store's lineage token
  and extended with new rows only. 0.09-0.10 s -> 0.012 s per iteration
  (Sioux Falls, iterations 50-199); equals the plain computation every
  iteration of a run with reroute/time/mode innovation (test).
- Run ids: everything weighted by default (`_nw`: not); `fixed{5,10,15}_L1000`,
  `anneal0_L1000` (30% -> 0 linear, 900 it., then 100 select-only),
  `baseline` (4.1% -> 0 over 3,000 + 100, now weighted). v8 results moved
  to `results_v8/` (`ADAPTIVE_RESULTS` reads them).

Diagnostics on v8 (csshare/csagent/cstype, innovations logged every 25th
iteration after 50):
- Per-agent: a person's success barely repeats. Persons with 3+ logged
  innovations in both 100-499 and 500-899: those who never improved
  early improve 10% of the time later, those who improved >33% of the
  time 15%; rank correlation 0.07 (success), ~0.01 (mean gain). Little
  for a per-person scorecard to learn: matches per-agent ~ share.
- Per-kind (400-899): reroute beats the best 22% of the time (mean gain
  0.0007), time 9% (0.0014), mode 0.4% (0.0001; -1.7 when worse).
- Why the share never reaches 0: the gain is max(0, first score - best
  before), one noisy draw against the best of several; late on the mean
  gain (~0.0007) is well under the noise (mean |drift| ~0.009, s.d. larger,
  heavy-tailed), and lucky draws keep it positive. (A null model, gain
  under noise alone from the drift's normal fit, over-predicts it: most
  mutations are genuinely worse; not usable to subtract.)

Verified gain (AdaptiveShareParams.gain="verified", run ids v*): a new plan
that beat the best counts when it's next run, signed (second score - best
before); one that didn't counts 0 at once. Pure noise then gives <= 0
(a lucky first draw is followed by an ordinary second one, against a best
that is itself a maximum), so the share max(0,r)/(1+max(0,r)) goes to 0
when innovation stops paying, with no floor, threshold or schedule. EMA
weight: resolved innovations / persons. Per agent, the scorecards learn
from verified gains too (credited to the strategy that made the plan, and
to the explore mask it was made under). Policy EMAs now logged
(`policy_gain`, `policy_drift`).

First verified runs (vagent_s1-2, uncorrected): the verified gain reaches 0
at it. 355-411, the share follows, and the policy's own stability rule
stops the run at 479/530 (no forced switch-off). But the score peaks at
20.07 and falls to 20.03 as cars return (car share 0.50 -> 0.62, car trips
9.6 -> 19 min). Around it. 300-350 the drift's mean (-0.001 to -0.0026)
is as big as the verified gains (0.0001-0.0009): the "loss" is partly
roads filling, which lowers every score. Fix (11:13): the verified gain
is net of what unchanged plans moved over the same two steps (mean drift
of re-runners at the iteration the plan was made, and at its second run):
a difference-in-differences, still nothing to set. The 7 runs started
before it (vshare_s1-3, vagent_s1-3, vtype_s1) move to
results_v9_untrended/ and are rerun.

Bug (found on vtype: share 0 from it. 2, score 19.11): the runner's
strategy codes index *that iteration's* strategy names, so a pending
plan's code was read against the next iteration's list (often just the
selector): confirmations credited to no kind or the wrong one. Per-kind
shares never saw a positive gain; per-agent scorecards were mis-credited.
Fixed: pending strategies kept in the base strategies' fixed order, and
the verified sample carries those names (test: names differing between
iterations). Invalid runs deleted (all v* but the untrended vshare, which
pools and never reads the codes: results_v9_untrended/vshare_s1-3, final
score 20.143-20.150, share never 0 before 900). Disk filled at ~11:40
(results_v3 deleted with the user's OK); all unfinished runs requeued.

Weighted baseline: 20.201-20.226 (v8 unweighted 20.148-20.172), car 0.627-
0.629, trips 20.8-21.5 min. sshare (weighted): 20.136-20.137 (= v8 csshare).

v9 results (Tue 8 Dec, 21:19; all 51 runs, none failed). Final 10-iteration
window, mean of 3 seeds, d_score against the weighted baseline (20.213):
- naive (load): fixed5 -0.102, fixed10 -0.095, fixed15 -0.124, anneal0
  (30% -> 0) -0.090 (best naive); trips +10% / +13% / +18% / +15%.
- naive without the load: -0.213 / -0.290 / -0.451 / -0.353; trips +27% to
  +67%. The load also lifts the baseline itself by ~0.05 (v8, unweighted:
  20.148-20.172).
- first score's gain: sshare -0.076, sagent -0.083, stype -0.118,
  sagenttype -0.092.
- verified gain: vshare -0.062 (best but the baseline; trips +8%, car share
  -0.9 pp); vagent -0.170 (stops itself at 504-582), vtype -0.424
  (627-679), vagenttype -0.388 (330-654).
- Why the verified per-kind runs fail: a kind whose verified gain reaches 0
  gets share 0 and is never tried again, so its estimate can't recover
  (reroute dies at ~330 in vtype while cars are still returning); when all
  kinds are 0 the run stops, with stale routes. vagent: its pooled gain
  (from the 10% random innovators only) reaches 0 at ~400; it was ahead of
  vshare at the same iteration (19.99 vs 19.94 at 375), but stops early.

The select-only tail (all 1,000-iteration runs): score peaks then falls
~0.05; cars return (0.51 -> 0.62) and car trips overshoot the baseline
(vshare: 8 -> 14.7 min; anneal0 17 min; baseline 12.6). Not a gap in the
load's accounting: best_plan_weights already scales every driver by
(everyone's best-plan road km) / (executed road km), walkers whose best
plan drives included (I mis-described it as per driver). Diagnostic
(fixed10, load, 300 it., scratch): at it. 199 only 10% of persons run their
best plan; best minus executed score 0.50; best plans 64% car, executed
50%; factor 1.27. Under the load car trips take 8 min; in the tail, at the
best plans' car share, 11 min and rising. So matching total km evenly over
today's drivers understates congestion (the returning drivers are not
like today's), and the stored car plans carry stale, optimistic scores and
old routes, which select-only can't repair. Open.

v10: Thompson kind split (AdaptiveShareParams.kind_split="thompson", ids
ttype, tagenttype; verified gain). The pooled ratio sets the total share;
kinds split it by their probability of the highest mean gain (normal
posterior from discounted count, sum, sum of squares; discount = the
pooled EMA's 1 - a). A kind not tried lately loses evidence, its posterior
widens, it is tried again. Nothing to set.

v10 first attempt (21:49-21:55, deleted): the pooled share split by each
kind's probability of the highest mean gain. Failed: the posteriors are
narrow (thousands of resolutions), so it is winner-take-all and flips
between kinds (it. 21: 30,110 mode changes at once, walk 34%; it. 42:
31,438 time mutations), the score oscillates, and the pooled verified gain
goes negative early: ttype -0.38 to -0.43 (stops at 404-428), tagenttype
-0.38 to -0.41 (334-392). The kinds aren't substitutes (each fixes a
different thing), so the split must stay proportional. Second design
(kind_split="thompson" now): the logit split r_j / (1 + sum r_k) with r_j
from one posterior draw of the kind's mean gain per iteration (same
discounted posterior). Rerun 22:05.

Disk (22:00, user's request): deleted results_v8 (4.9 GB; its numbers are
above), results_v9_untrended and the first ttype/tagenttype runs.

v10 results (22:01): no better. ttype -0.38 to -0.40 (innovation stops at
292-335), tagenttype -0.35 to -0.40 (stops at 240-271). Reroute does come
back now and then (posterior widening works), but each return is a burst
(e.g. 3,489 reroutes at it. 308 after none) that shakes the network (mean
|drift| 0.009 -> 0.017) and the pooled verified gain goes negative
straight after; the share then stops. Conclusion for now: targeting (per
agent, per kind) does not beat Adaptive share with either gain, and with
the verified gain the self-stopping is premature. Open: stop only on the
pooled share (Adaptive share's never reaches 0 here); damp the re-entry of
a returning kind; or fix the select-only end first.

Timing (solo, fixed10 L250, it. 50-149): iteration 0.37 s with and without
the load (mobsim 0.23 s either way: cached weights cost ~12 ms). Batch wall
time (8 at a time): baseline 37 min, 1,000-iteration runs 13-14 min.

Docs rewritten for v9/v10 (docs/optimisation/adaptive.md).

v11 (Tue 8 Dec, ~22:40): the load's rule, one rule for every mode group
(network modes, transit modes): factor = sum over best plans / sum over
the plans to simulate of "unit" (1 per plan using the group), "distance"
(km on it; transit now by route distance, v9 counted transit legs) or
"duration" (routed travel time on it, the router's expected time when the
leg was routed). best_plan_weights(..., rule=), PlanTotals keeps all six
per-plan totals. Runs fixed10_L1000_l{unit,distance,duration}_s1-3,
against fixed10_L1000_s1-3 (v9 rule).

v11 load-rule results (22:47; fixed10_L1000, 3 seeds, vs the v9 baseline):
d_score unit -0.049 (-0.033..-0.065), duration -0.071, distance -0.092,
v9 rule (km, pt legs) -0.095; trips +6% / +10% / +13% / +13%; car trips
+9% / +16% / +24% / +25%. All alike while innovating (car share 0.50, car
trips ~8.3 min at it. 899); unit holds up best once innovation stops (peak
20.20, final 20.16). Plausible why: the drivers who return are short-trip
people, counted fully by unit but little by km. unit is now the default
(best_plan_weights(rule="unit")).

Also fixed: UntilIteration ignored the policy, so runs that stopped
themselves (vagent, vtype, vagenttype, ttype, tagenttype) kept the load in
their select-only end and final window. Now off once the policy goes
select-only. Old runs in results_pre_v11/.

New: kind_split="shrink" (ids etype, eagenttype): each kind's verified gain
pulled towards the pooled gain by empirical Bayes (method of moments: tau2
= spread of kind means less mean squared s.e.; weight tau2 / (tau2 +
se_j^2)), discounted counts as for Thompson. Soft guarantee (user OK): a
kind reaches 0 only if its own evidence firmly says it loses while others
gain, and drifts back as that evidence fades.

v11 queue (22:50, 54 runs, unit load): baseline, vshare_L3000 (does the
verified share reach 0 by itself?), etype/eagenttype, all verified and
Thompson variants, s* variants, naive. v9 weighted runs moved to
results_v9/.

v11 results (batch_v11b.log, 54 runs, none failed, 22:45-00:06; final
window vs the new baseline 20.221, car 0.627, trips 20.8 min, car 12.2 min;
baseline +0.06 over v9's unweighted 20.16):

| group | d_score | car pp | trips | car trips | stops innovating |
|---|---|---|---|---|---|
| fixed5 / fixed10 / fixed15 / anneal0 | -0.088 / -0.057 / -0.100 / -0.074 | -1.0 / -0.9 / -0.9 / -0.3 | +8 / +8 / +15 / +13% | +12 / +14 / +31 / +28% | 900 |
| the same _nw | -0.22 / -0.30 / -0.46 / -0.36 | ~0 | +29 / +46 / +70 / +57% | | 900 |
| sshare / vshare | -0.060 / -0.055 | -0.9 / -1.0 | +8 / +7% | +15 / +12% | 900 |
| vshare_L3000 | -0.056 | -0.1 | +10% | +22% | 1129 / 1169 / 1331 |
| sagent / stype / sagenttype | -0.069 / -0.073 / -0.104 | -1.0 / +1.0 / +1.0 | +10 / +11 / +15% | | 900 |
| vagent | -0.144 | -0.5 | +20% | +41% | 398-560 |
| vtype / ttype / etype | -0.356 / -0.345 / -0.359 | | +50 / +48 / +50% | ~+105% | 448-502 / 190-341 / 344-421 |
| vagenttype / tagenttype / eagenttype | -0.365 / -0.330 / -0.314 | | +51 / +46 / +43% | | 402-454 / 247-325 / 193-245 |

- Natural stop works for Adaptive share: verified ratio keeps falling
  after 900 and hits 0 at 1,129-1,331; final score no better than the
  forced stop at 900 (-0.056 vs -0.055) but the car share is right.
- Best naive is now 10% (not anneal0): Adaptive share ties it rather than
  beats it (seed spreads overlap: 10% -0.042..-0.074, vshare -0.049..-0.061).
- UntilIteration fix helped the self-stoppers only a little (vagent -0.17
  -> -0.14, vtype -0.42 -> -0.36, vagenttype -0.39 -> -0.37; also the unit
  load changed).
- Shrink keeps reroute alive (1-2% instead of 0) but does not fix per-kind:
  the pooled verified gain still reaches 0 early (etype 344-421,
  eagenttype 193-245, even earlier than plain verified).
- Diagnosis: at their stop, the per-kind runs' best plans score 0.5-0.6
  above what is executed (score_best_mean 20.42 vs score_exec 19.84-19.95;
  vshare_L3000 0.20 at its stop; baseline 0.13 at 2999). Stored best scores
  are stale and optimistic (learning rate 1: a plan keeps its last score
  until re-run), so new plans stop beating them before the network
  settles. In select-only: car share 0.50 -> 0.62, car trips 8 -> 25 min.
  The earlier the stop, the worse the end. Candidate fix (not done): let
  the select phase hand back to innovation when the best plans' fresh
  scores fall short of the stored ones (or the verified gain turns
  positive again).
- New figure adaptive_gain_compare (r and share, sshare vs vshare_L3000,
  stops marked). Docs rewritten for v11.

## v12 (Wed 9 Dec): the best plans' shortfall; the baseline's length

User: resume innovation if select-only shows the best plans are worse than
expected; generalise verified gain and drift; windows by the rate.

Finding while designing: re-run plans drift down a little even when nothing
changes (baseline in select-only: mean drift -0.0006..-0.0009 per iteration,
noise ~0.009): people keep the plans whose last score was lucky. So "best
plans below their stored score" is never 0 and can't be the test as is.
Also, before their stop the targeted runs already show it: mean drift over
the 20 iterations before select -0.006 (vtype, etype), -0.003 (vagent),
-0.002 (vshare_L3000) against -0.0006 for the baseline and for vshare
forced at 900. Plans were falling behind while the gain said stop.

Design (AdaptiveShareParams.shortfall, ids r*):
- trend_t = mean drift of plans re-run in consecutive iterations (same
  store row as last iteration; new plans' second runs excluded);
- reference = EMA of the trend over the gain's window (weight = resolved
  innovation rate, so frozen in select-only);
- recent = mean trend over the last `patience` (20) iterations, se from
  their spread; d = reference - recent; shortfall = d - se^2/d if d > se
  else 0 (positive-part James-Stein, as the shrunk split);
- r = max(0, gain/noise, shortfall/noise); per kind each kind gets at
  least its base share of the shortfall ratio;
- stop counter needs gain < 0 AND no shortfall;
- in select-only (window full of select-only iterations), shortfall > 0
  for patience iterations in a row -> resume at r/(1+r), kinds' evidence
  reset, if there is time before the cap.
Not done: correcting the old best's score for its age (cumulative trend
since it was scored). The trend includes the lucky-selection bias
(~-0.0006/iteration), so multiplying it by an age of 100 iterations would
add ~0.06 to every gain: wrong. The window for a population trend is in
iterations (its noise is the simulation's, shared by everyone, sd
0.001-0.008 per iteration), not one observation per person.

Offline replay on v11 metrics (drift_mean over all re-runs as the trend):
baseline s1-s3 never resume (select r = 0); vtype/etype pre-stop r up to
0.43/0.36 (would not have stopped), resume in select; vshare_L3000 resume
at ~1,206/1,244; vagent at 600.

Runs (batch_v12_resume.log): rshare/ragent/rtype/ragenttype _L3000, s1-3.

Baseline length (batch_v12_baselines.log, run from a code snapshot):
baseline_L{1100,2100,4100,8100}_s1-3 (annealed 4% -> 0 over 1k/2k/4k/8k,
then 100 select-only); baseline_s* is 3k. Figures baseline_lengths and
baseline_convergence (fit y_inf + b N^-c per measure, c on a grid, se by
bootstrap over seeds within lengths: on synthetic data it is still ~2x
optimistic: an extrapolation from 5 lengths).

v12a results (results_v12a/, trend = consecutive re-runs, reference = EMA
over the gain's window), vs v11 without the shortfall:
| group | d_score | car pp | trips | car trips | iterations | resumes |
|---|---|---|---|---|---|---|
| rshare_L3000 | -0.031 (-0.027 / -0.055 / -0.013) | -0.1 | +7% | +15% | 2,286 | 3 / 0 / 4 |
| vshare_L3000 (v11) | -0.056 | -0.1 | +10% | +22% | 1,310 | - |
| ragent_L3000 | -0.056 | +0.1 | +10% | +25% | 2,495 | 2 each |
| vagent (v11) | -0.144 | -0.5 | +20% | +41% | 565 | - |
| rtype_L3000 | -0.312 | +0.1 | +45% | +97% | 632 | 1.3 |
| ragenttype_L3000 | -0.218 | -0.1 | +31% | +63% | 587 | 2.3 |
Resume cycles end by themselves (rshare s1 settles at 2,465). Two faults:
(1) consecutive re-runs drift ~0 even in the bad per-kind ends (select
mean -0.001, sd 0.015 per iteration): the stale best plans show on their
first re-run, which the filter dropped; (2) the EMA reference over the
gain's window is shorter than the 20-iteration window when the share is
high (per kind ~14%), so it followed the decline (to -0.0035).
v12b: trend over all re-runs (new plans' second runs aside), reference =
median trend of the innovating iterations so far (before the window).
Replay on logged drift_mean: 5 of 6 baselines never resume (baseline_s1
would at 3,058, r 0.03); per kind pre-stop r 0.15-0.20 (never 0), select
r ~0.9; vshare_L3000 resume ~1,195-1,383; rshare s2 still wouldn't.

v12b results (results/, all re-runs, median reference):
rshare -0.104 (860 its, 0.7 resumes), ragent -0.121 (840), rtype -0.154
(800, 2 resumes), ragenttype -0.135 (880). Per kind rescued (v11 -0.36,
-0.31); Adaptive share hurt: the median reference over the first iterations
(trend +0.02 while scores climb) makes the shortfall fire in 76% of
innovating iterations, the share is pushed up early, it converges faster
(19.98 at 300 vs 19.90) and stops at 630-760.

Baseline lengths (all 12 done): score 20.083 / 20.191 / 20.221 (3k) /
20.252 / 20.273 for 1k/2k/3k/4k/8k; fit 20.305 - 0.223 (N/1000)^-0.95,
y_inf +-0.006 (bootstrap). Car share flat 62.6-63.0. Trips -0.5 min per
doubling, car trips -0.4, no levelling yet (c at grid edge: no asymptote).
Baseline-equivalent iterations (invert the fit, +100): saving for the same
score: vshare(900) 43%, fixed10 42%, sshare 40%, anneal0 35%, fixed5 29%,
fixed15 25%, vshare_L3000 25%, vagent 47%, etype 19%, rshare v12b 34%,
ragent v12b 29%, rtype 23%, ragenttype 21%; v12a rshare -9%, ragent -44%.
=> Every method is above the baseline's curve; stopping decides where on
it a run lands. "Stops too early" was the wrong frame against a single
3k reference. Docs rewritten: baseline-length section, efficiency figure,
shortfall section, intro.
Open: which shortfall version (if any) to keep (user); a stop rule that
trades the gain against the curve's slope; the shortfall's reference
skewed by the first iterations.

## v13: shortfall dropped, measured against the baseline's limit

Shortfall removed (user decision): `AdaptiveShareParams.shortfall`, the
trend/reference/resume code, its tests and the `r…` variants and `resume`
group are gone. The v12a/v12b run data stay on disk (results_v12a/,
results/r*_L3000_s*) but nothing reads them.

Reference changed (user decision): every run is now measured against the
baseline's limit, not the 3,000-iteration baseline. `analysis.limits()`
fits y_inf + b (N/1000)^-c over all baseline lengths and seeds per final
measure: score 20.305 +- 0.006, car share 62.75%, pt 23.8%, walk 13.4%,
trip distance 4,441 m (all identified). Trip durations (all and car) have
c at the grid's lower edge (no limit): measured against the 8,000-iteration
runs instead (`basis="longest"`). `report.json` d_* values and every figure
use these. The 3,000 run stays as one of the five lengths in the fit.
Headline numbers vs the limit: vshare -0.139, fixed10 -0.141, anneal0
-0.158, fixed5 -0.172, fixed15 -0.184, baseline over 1,000 -0.223 (so
every naive method beats the baseline on the same budget, after its
select-only end); vshare_L3000 -0.140; vagent -0.228; per kind verified
-0.40 to -0.45. The load cuts the 1,000-iteration methods' gap by 44-66%.
Docs: verified-gain section rewritten (why the first score's gain is
biased; judge on the score after the one that chose the plan; signed;
trend; worked example; smoothing).

### v13 results: tracked gain, verified gain without the trend

All capped at 3,000, 3 seeds (vs the limit; saving on the baseline's curve):

| run | iterations | score | car pp | trips | saving |
|---|---|---|---|---|---|
| vshare (verified, stopped at 900) | 1000 | -0.139 | -1.1 | +12% | 43% |
| vshare_L3000 (verified, own stop) | 1229-1431 | -0.140 | -0.2 | +15% | 25% |
| nshare_L3000 (verified, no trend) | 544-1249 | -0.174 | -0.3 | +19% | 29% |
| kshare_L3000 (tracked) | 301-315 | -0.229 | -0.7 | +20% | 72% |
| kagent_L3000 (tracked, per agent) | 289-301 | -0.241 | -0.7 | +22% | 71% |
| ktype_L3000 (tracked, per kind shrunk) | 346-350 | -0.414 | -1.4 | +52% | 44% |

No trend: the ratio's path is the same as with it (iteration 500: 0.056
vs 0.044, within seed noise), so no sign of the upward bias estimated
from the trend's selection floor; but one seed stopped at 443 (others
1,089, 1,148): the trend works as a same-iteration control (every score
moves with that iteration's congestion), cutting the gain's noise, more
than as a bias correction. Keep it in the verified gain.

Tracked: stops innovating at ~200 in every seed, by a runaway. The ratio
tracks the verified one to ~150, then falls through 0 by ~182 and keeps
falling (-0.54 at 200). Revisions come from the stock of every past
winner still in memory and are divided by this iteration's resolved
innovations: as the share falls the stock's revisions dominate. They are
negative on balance: kept plans lose score as the share falls and cars
return (re-run drift -0.002 to -0.005 per iteration from 175), and a
plan's estimate freezes after a low draw (the agent stops running it, or
it is removed: optional stopping). Feedback: lower share, fewer
innovations to divide by, lower ratio. Its 306 iterations reach what the
baseline does in ~1,100 (baseline_L1100: 20.083 vs 20.076), so the
saving is large, at a much lower score.

## v14: the aged gain (Thu 10 Dec)

Decided with the user: no trend correction (complex, hard to explain, not
principled); weight innovations by their age rather than smooth this
iteration's reports; track every new plan, not just those that beat the
best. The tracked gain's code is replaced (its runs, k*, on disk only).

`gain="aged"` (`AgedPlans` in `adaptive.py`): every new plan is tracked
while in memory. Its first score only decides whether it beat the best
(lost: 0 at once; won: waits for its next run). Then its gain is
max(0, mean of its later scores - the best it had to beat), revised on
every run, losers tried again too; a plan dropped from memory keeps its
last value. Each innovation enters with weight 1 and every weight shrinks
by (1 - a_t) per iteration (a_t = new plans / persons: the same window as
smooth_by_rate, about the last innovation per person). A revision replaces
the innovation's value, so the mean is over the same innovations
throughout (the tracked gain's stock-vs-flow runaway can't happen).

**Signed fails.** First version kept the sign: smoke run's gain -0.12 by
iteration 8, share 0, stopped at 126. Diagnosis (a shadow tracker on a
vshare run, same scores): at iteration 300, winners -0.45, losers tried
again -0.62 (ChangeExpBeta re-runs most losers ~10 times), dropped plans
-0.72, against the verified gain's +0.0008. Winners go negative by
optional stopping with heavy-tailed scores: a plan that draws one very bad
score (stuck, a missed connection) is rarely run again, so its mean stays
there, while plans that draw well keep running and settle near the truth.
Floored per plan (the person can always go back to the best, so a plan is
worth no less than 0): winners +0.002 at 300, and the floored total tracks
the verified gain all run (ratio 0.43 vs 0.52 at 25, 0.17 vs 0.21 at 100,
0.071 vs 0.070 at 300, 0.057 vs 0.052 at 875). Decided: always floored.

**Stop rule: placebos.** Floored, the gain can't cross 0, so `gain < 0`
can't stop it. Gaussian floor sigma/sqrt(2 pi k) from the mean |drift| is
no use: the noise is heavy-tailed (most re-runs move ~nothing, a few a
lot), and it puts the floor above the whole gain from ~150. Instead the
floor is measured: each iteration, at the innovation rate a_t, persons
who re-ran their best plan have that run taken as a new plan's first
score, and the score before it as the one to beat. True gain 0; tracked,
floored and aged exactly as new plans (same scores, same choices of what
to run, same drift). Stop (cool after `patience`) once gain <= placebos'
gain (`ema_null`, logged as `policy_null`). Nothing to set; `epsilon`
unused.

Smoke (ashare, seed 1, 400): placebos above the gain to ~10 (everyone's
scores rising fast), gain clearly above from 20 (0.0177 vs 0.0103), they
meet at ~250-300 (0.00083 vs 0.00081 at 299, share 7%).

Runs: `aged_nostop` (ashare/atype_L3000_s1-3: floored, launched before
the stop rule existed, so run to the 3,000 cap; the code then had no
placebos) and `aged` (ashare/atype_L1500_s1-3: with the placebo stop).

### v14 results: the aged gain, stopped at its placebos

3 seeds, capped at 1,500 (vs the limit; saving on the baseline's curve):

| run | iterations (cooling at) | score | car pp | trip time | baseline-equivalent | saving |
|---|---|---|---|---|---|---|
| vshare (verified, stopped at 900) | 1000 | -0.139 | -1.1 | +12% | 1,750 | 43% |
| vshare_L3000 (verified, own stop) | 1229-1431 | -0.140 | -0.2 | +15% | 1,738 | 24% |
| kshare_L3000 (tracked) | 301-315 | -0.229 | -0.7 | +20% | 1,075 | 72% |
| ashare_L1500 (aged, placebo stop) | 418-436 (318-336) | -0.230 | -1.2 | +23% | 1,069 | 60% |
| atype_L1500 (aged, per kind shrunk) | 262-290 (162-186) | -0.313 | +0.2 | +33% | 803 | 65% |

The stop is very repeatable (ashare scores -0.229/-0.230/-0.230; cooling
at 318-336), but early: it fires when the gain can no longer be told from
the floor, not when innovation stops helping (vshare goes on to -0.14).
ashare lands where kshare did, ~130 iterations later. Per kind stops
earlier still: each kind's gain is thinner, the pooled floor the same.

No stop (`aged_nostop`: floored, run to the 3,000 cap, 100 select-only):
ashare -0.104 (car -0.2 pp, trips +10%), atype -0.106 (car +1.1 pp,
+12%): the best adaptive scores so far, but the baseline gets there in
~2,300 iterations, so they cost 29-32% more than it. The share levels
off, not to 0: ashare 6% at 500, 4% at 1,000, 1-2% from 1,500; atype
4% at 500 rising to 9-11% at 1,500, 3-7% at 2,800. Between the placebo
stop (430: baseline-equivalent 1,070) and this (3,000: 2,300) the curve
of what an iteration buys falls below the baseline's: a budget stop
(gain per iteration vs the baseline's slope) would sit in between.

### The share's ratio against the placebos (aged gain, one share, placebo stop)

Ids by what they are: `aged-share-placebo-overplacebo` (r = gain /
placebo: share = gain / (gain + placebo)) and `aged-share-placebo-excess`
(r = (gain - placebo) / placebo: share = 1 - placebo / gain); 3 seeds,
capped at 1,500. Against ashare_L1500 (r = gain / drift):

| share's ratio | iterations (cooling at) | score | car pp | trip time | baseline-equivalent | saving |
|---|---|---|---|---|---|---|
| gain / drift (ashare_L1500) | 418-436 (318-336) | -0.230 | -1.2 | +23% | 1,069 | 60% |
| gain / placebo | 172-197 (72-97) | -0.216 | -1.7 | +17% | 1,136 | 84% |
| (gain - placebo) / placebo | 121 (21) | -1.097 | +9.4 | +113% | 287 | (trapped) |

gain / placebo: share 40-73% (rising to ~0.7 at 30 as the gain pulls
ahead of the floor), the gain meets the floor at ~50, stop at 72-97;
then the 100 select-only iterations (most of the run). Better score than
gain / drift in under half the iterations.

Excess: trapped, as feared: the placebos are above the gain from
iteration 2 (1.07 vs 1.15: everyone's scores rising), share 0, so no new
plans or placebos, nothing moves, the stop fires at 21. Every seed alike.

### The plan-change clock and the select-only end (aged gain, gain / placebo)

**Clock.** The aged weights decay by `1 - a_t` per iteration. `a_t` was
the innovation rate; once innovation stops it is 0 and nothing ages, so
the placebos can't settle. Now `a_t` is the plan-change rate: the share of
persons running a different plan than last iteration (a new plan, or a
switch between remembered ones), plan identity by stored score (plan ids
renumber when the store is compacted every 40 iterations, which first
gave a clock of 1.0 and wiped the weights). Innovating, it is the share
(36-68%); select-only, ChangeExpBeta's switching, about 1%.

**Select-only end.** The placebos' gain jumps 6-10x when innovation stops
(everyone back on their best plans, cars back on the roads), then falls
as plans settle. Two rules tested, seed 1:

* *Stopped falling* (`aged-share-placebo-stopfalling_L1500_s1`): end
  once the placebos' gain, having fallen over one age window (`1 / clock`,
  about 100 iterations select-only), no longer falls. Ended at 311 (220
  select-only); the score peaked at 144 (20.090) and drifted to 20.066.
  Too slow: the window is long, and the placebos keep falling slowly long
  after the score settles.
* *Back to the floor* (adopted): end once the placebos' gain is back to
  its value when innovation stopped. Seed 1 ends at 153, 9 after the
  score's peak. Consistent with the innovation stop: both "no more than
  the noise floor".

`aged-share-placebo_L1500` (3 seeds): innovation stops at 77-90, ends at
143-187; -0.208 below the limit (seeds -0.191 to -0.219), car -2.8 pp,
trips +14%, car trips +16%; the baseline needs 1,150 iterations: 86%
saved. The 100-iteration tail (`aged-share-placebo-innovationclock`):
185 iterations, -0.212, car -1.7 pp: the same score, the cars further
back, 24 iterations later.

### Per kind: weight each kind's ratio

`aged-kind-placebo-sumratio` (the logit split as before, `share_j = r_j /
(1 + sum r_k)`): three kinds that gain alike innovate as one with three
times the gain (3r / (1 + 3r)). The share ran to 90-99%, the clock with
it (memory about one iteration), and with hardly anyone re-running their
best plan the placebos starved (their gain ~0): the ratio exploded and
the share swung 6-99% iteration to iteration. Seed 1 ran 258 iterations,
-0.339; seeds 2-3 stopped unfinished.

Fix (aged only, older per-kind runs unchanged): `share_j = w_j r_j / (1 +
sum w_k r_k)`, `w` the strategy weights normalised to 1. Equal kinds give
exactly the pooled `r / (1 + r)`. `aged-kind-placebo_L1500` (3 seeds):
innovation stops at 79-108, ends at 119-151 (mean 140); -0.212 (seeds
-0.201 to -0.224), car -2.2 pp, trips +12%, car trips +13%; 88% saved.
Time mutation pays most (about twice reroute's and mode's gain from 30;
20-45% of agents against 7-20% and 5-15%); reroute wins most often
(still ~20% beating the best at the stop, time ~10%, mode <2%).
Shrinking barely moves the kinds' gains. Per kind is level with one
share.

Per-kind policy values are now logged (`policy_gain_<kind>`,
`policy_shrunk_<kind>`, `policy_share_<kind>`).

Seed 2's first try crashed in native code after 26 s (exit 0xC0000005,
nothing on stderr); the re-run was clean. Not reproduced.

Baseline: the 3,000-iteration run (`baseline_s<n>`, an earlier
select-only end) is no longer in the limit fit: four lengths, limit
20.30 ± 0.005, `b = -0.22`, `c = 1.0`. Trip durations are measured
against the 8,000-iteration runs by rule (`NO_LIMIT`): without the 3,000
run the fit found a nominal limit (c = 0.11, s.e. 2 minutes).

Renamed: the "clock" above is now the **churn rate** (`AdaptiveShare.churn`,
logged as `policy_churn`; runs before the rename log `policy_clock`).

### Naive methods as MATSim would run them

The no-load naive runs (`_nw`) re-run with the current code (the 8 Dec
runs moved to `results/superseded_2026-12-08_nw/`): identical scores. The
docs now treat these as the naive methods (MATSim's way); the loading
section compares them with the best plans' load. Best: 5% innovation,
-0.302 (10% -0.378, annealed -0.442, 15% -0.539); the baseline needs 830
iterations for 5%'s score. Each peaks within ~20 select-only iterations
(20.03-20.08) and then falls as cars return (5% by 0.08, 15% by 0.27).

### Innovation stop: one innovation per person, not 20 iterations

`patience_innovations=1.0`: the gain-below-placebos run is counted in
innovations per person (each iteration adds the share innovating), so
the wait is 1 / share iterations (~2-3 at the stop).

| run | iterations | innovation stops | score | car pp | trip time | car trips | saving |
|---|---|---|---|---|---|---|---|
| aged-share-placebo (20 iterations) | 143-187 (161) | 78-91 | -0.208 | -2.8 | +14% | +16% | 86% |
| aged-share-placebo-onepass | 11-13 | 5 | -0.899 | -6.6 | +59% | +47% | (fails) |
| aged-share-placebo-onepass-afterlead | 110-159 (135) | 51-64 | -0.207 | -3.1 | +8% | +0% | 88% |
| aged-kind-placebo (20 iterations) | 119-151 (140) | 79-108 | -0.212 | -2.2 | +12% | +13% | 88% |
| aged-kind-placebo-onepass | 11 | 5 | -0.945 | -4.9 | +66% | +72% | (fails) |
| aged-kind-placebo-onepass-afterlead | 108-126 (117) | 53-62 | -0.204 | -1.9 | +7% | +2% | 90% |

One pass alone stops at iteration 5: early on every score rises as the
network settles, so the placebos lead the gain (iteration 6: 0.25 vs
0.16), and at a 40-50% share one pass is two iterations. The 20-iteration
patience only outlasted this. Counting only once the gain has led the
placebos (`patience_after_lead`) stops innovation 25-30 iterations
earlier, with the same score, shorter trips, and the runs 25 iterations
shorter (select-only a little longer).

A 10-iteration guard instead (`-onepass-after10`, removed from the code;
on disk only): innovation stopped at 13 in every seed (-0.61/-0.62): the
placebos lead until ~18. Then `patience_noise_stable` (`-onepass-stablenoise`):
count only while the gain is no more than the placebos' *and* the
placebos' gain is no lower than 1 / share iterations ago (not falling):

| run | iterations | innovation stops | score | car pp | trip time | car trips | saving |
|---|---|---|---|---|---|---|---|
| aged-share-placebo-onepass-stablenoise | 110-159 (135) | 51-64 | -0.207 | -3.1 | +8% | +0% | 88% |
| aged-kind-placebo-onepass-stablenoise | 117-132 (124) | 53-69 | -0.203 | -1.6 | +9% | +7% | 89% |

One share: exactly the after-lead stops (the placebos stop falling about
when the gain first leads them). Per kind: 2 seeds stop 3-6 later, same
score.

## The baseline as MATSim would run it; per agent and kind (Thu 10 Dec)

**Stable noise adopted** as the innovation stop (Adaptive share and per
kind on the page are the `-onepass-stablenoise` runs).

**The baseline without the load** (`baselines_nw`: `baseline_L600_nw` to
`baseline_L8100_nw`, 4% annealed to 0 over 500-8,000, +100 select-only)
is now what everything is measured against (`analysis.baseline_runs()`;
`load=True` for the loaded set, `limits(load)`, `baseline_equivalent(score,
load)`):

| annealed over | score | below | car % | trip min | car trip min |
|---|---|---|---|---|---|
| 500 | 19.907 | 0.378 | 63.1 | 23.1 | 13.1 |
| 1,000 | 20.023 | 0.262 | 63.8 | 23.2 | 14.7 |
| 2,000 | 20.113 | 0.171 | 63.2 | 23.5 | 15.7 |
| 4,000 | 20.168 | 0.116 | 63.1 | 23.0 | 15.2 |
| 8,000 | 20.202 | 0.082 | 63.2 | 22.2 | 14.4 |

Limit 20.2844 ± 0.013, b = -0.257, c = 0.56 (loaded: 20.3013, c = 1.02;
the loaded baseline ends 0.011 below the no-load limit at 8,000). Car
share ~56% while innovating in both. Car trip durations have no trend
(up to 2k, then down): NO_LIMIT. Against it: 5% innovation (best naive)
0.285 below, the baseline needs 934 (7% more); Adaptive share 135
iterations, 0.190, needs 1,816 (93%); per kind 124, 0.186, 1,880 (93%).
Against the loaded baseline's curve: 1,158 and 1,177 (88%, 89%).

**Per agent and kind with the aged gain** (`AgentBandit`, `gain="aged"`;
`aged-agentkind-placebo-onepass-stablenoise`): each kind's budget to the
agents with the best Thompson draws of their own aged gain for it
(`AgedPlans(per_person=True)`: per person and kind, aged by churn;
shrunk to the kind's mean by empirical Bayes across persons, tau2 by
moments with the weighted means' true sampling variance, the person's
evidence its aged count; tau2 = 0: random order).
* First form, gain from the random tenth of innovators, placebos from
  everyone (`-allplacebos`, on disk; s3 native crash): the placebos
  starve (null ~1e-5 by iteration 30): with targeting, those left
  re-running their best are the settled agents. Share 60-80%, score stuck
  at 19.8; s2 ended 0.239 below in 183.
* With a panel (a fixed random tenth, innovating at random; the gain and
  the placebos from it only, targeting for the rest): 97-125 (109)
  iterations, stops 56-63, 0.193/0.198/0.230 below (0.207), 93% saved;
  car -0.9/-1.2/-3.2, trips -7 to -12%. Level with per kind, not better.
  Targeting finds nothing: from iteration 20 to the stop, targeted
  agents' new plans beat their best no more often than the panel's (time
  12.1% vs 12.6%, reroute 9.1 vs 9.5, mode 3.1 vs 3.9; per kind's random:
  13.0, 10.3, 4.1). Not in the results; a bullet in the page's
  limitations.

## Review fixes and refactor (Fri 11 Dec)

After a review of the method (principled, consistent, explainable; code;
compute). The working tree before this is in git stash `adaptive-innovation
snapshot before refactor (2026-12-11)` (fc41723): every earlier variant's
code, including `AgentBandit`.

### Step 1: bugs fixed

* **Iteration 2 innovated nobody, in every run.** At iteration 1 every new
  plan that won waits for its next run, so the gain was 0 and the placebos'
  gain 0; the drift floor (1e-6) made the ratio 0 and the share 0. The
  share now holds at its start until both are above 0.
* **The placebos' draws ignored the run seed** (`default_rng([iteration,
  7])`): every seed drew the same uniforms. Now `[seed, iteration, 7]`.
* **A re-run placebo could be taken as a new placebo again.** The "already
  a placebo" check compared the tracked key after it had been updated to
  this iteration's score, so it never matched: a best plan re-run every
  iteration got a new placebo entry with probability `churn` each
  iteration; only one entry per plan was updated, the others went stale
  and were forgotten (the open ones uncounted, the lost ones counted 0).
  So the noise was biased low by duplicates. Now checked against the key
  before the update.
* **Plan identity copied `apply_scores`' arithmetic** (`(1 - lr) old + lr
  new`). Keys are now read from the stored scores after the controller has
  written them (`on_scoring`), whatever the learning rate.
* **Before the placebos had a value the share used gain / |drift|** (other
  units, ~70x larger). Removed with the drift.
* **`measure` ran twice per iteration** (policy and stats listener): it
  now returns the same sample for the same objects.

### Step 2: maintainability

`adaptive.py` 1,157 -> ~420 lines; `AdaptiveShareParams` 27 fields -> 11,
its defaults the adopted method (`AdaptiveShare(base,
AdaptiveShareParams())` is Adaptive share; `per_kind=True` per kind).
Removed: the step rule (target, eta, ema, epsilon), the first-score and
verified gains (and trend), smoothing by rate and the drift, cooling ramp,
pinning, `StabilityRule` and minimum select-only, Thompson and plain-logit
kind splits, `AgentBandit` and `can_change_mode`. Kept and now options for
steps 3-5: `share_rule` (ratio, excess, fixed), `share_min`, `share_max`,
`clock` (share, churn), `stop_test` (mean, z), `return_to_best` (never,
at_stop, while_innovating). `AnnealedShare` (baselines, naive) shares a
small chooser base, `InnovationShare`. Experiment method ids are parsed
from their parts (`adaptive_runs.adaptive_params`): `share-ratio-shareclock`
is Adaptive share, `kind-ratio-shareclock` per kind. Tests rewritten for
the new API (31 in `test_adaptive_innovation.py`).

**A cap the grid showed.** On the small grid scenario (nearly
deterministic scores) the noise is ~6e-6, so G / (G + N) gives a share of
0.999: nobody re-runs a plan, the churn rate of 1 wipes every tracked
plan's weight, no placebos are drawn and nothing is resolved. With the
hold above that is a permanent trap (before, the share swung 1, 0, 1...).
`share_max` (default 1, unchanged on Sioux Falls) bounds it; 1/2 is the
largest share at which a new plan is, on average, run again (wait 1 / (1 -
s)) before it ages away (memory 1 / s). Tested as `-cap50`.

### The fixes' effect (`adopted`: `share-ratio-shareclock`, `kind-ratio-shareclock`)

3 seeds, capped at 1,500, against the baseline's limit (`analysis.py
compare`; the saving on the curve of the baseline as MATSim would run it,
and on the loaded baseline's):

| method | iterations | innovation stops | below | saved (loaded) | car pts | trips | car trips |
|---|---|---|---|---|---|---|---|
| Adaptive share, before (on the page) | 135 (110-159) | 50-63 | 0.190 | 93% (88%) | -3.4 | -3% | -23% |
| `share-ratio-shareclock` | 127 (121-131) | 37-54 | 0.207 | 92% (88%) | -3.3 | -5% | -27% |
| Adaptive per kind, before | 124 (117-132) | 52-68 | 0.186 | 93% (89%) | -2.0 | -3% | -18% |
| `kind-ratio-shareclock` | 112 (105-124) | 50-60 | 0.189 | 94% (90%) | -2.5 | -7% | -28% |

Level (seeds spread about +-0.015). The noise is 30-60% higher than
before (0.0015-0.0022 against 0.0011-0.0014 from iteration 15: the
duplicate placebos had biased it low), so the gain meets it a little
sooner; one seed stops at 37. The share is as before, 0.57-0.60.

`-cap50` (share at most 1/2): 142 iterations, 0.198 (share); 109, 0.197
(per kind). Level. The cap binds throughout (mean share 0.50).

### Step 3: one clock (`churnclock`)

| method | iterations | stops | below | saved (loaded) |
|---|---|---|---|---|
| `share-ratio-churnclock` | 122 (114-130) | 37-51 | 0.208 | 92% (89%) |
| `kind-ratio-churnclock` | 112 (105-124) | 50-60 | 0.189 | 94% (90%) |

Per kind identical to the share clock, iteration for iteration; one share
differs in one seed by 3 iterations. While innovating the churn rate is
the share plus about 1% (ChangeExpBeta's switching), so both windows fill
in the same iteration. The churn clock costs nothing and makes one clock
for everything (ageing, placebo draws, the stop's windows): adopted for
what follows.

### Step 4: share = (G - N) / G (`excess`), at least 5% or 10%

| method | iterations | stops | below | saved (loaded) | car pts | trips | car trips |
|---|---|---|---|---|---|---|---|
| `share-excess5-shareclock` | 579 | 423-516 | 0.181 | 71% (52%) | -1.6 | +6% | +4% |
| `share-excess5-churnclock` | 548 | 331-514 | 0.174 | 74% (56%) | -1.6 | +4% | +1% |
| `share-excess10-shareclock` | 460 | 334-418 | 0.179 | 77% (62%) | -2.2 | +6% | +2% |
| `share-excess10-churnclock` | 343 | 203-289 | 0.189 | 81% (71%) | -2.2 | +4% | -2% |
| `kind-excess5-shareclock` | 584 | 467-592 | 0.243 | 52% (38%) | -1.7 | +14% | +17% |
| `kind-excess5-churnclock` | 567 | 463-547 | 0.255 | 49% (38%) | -1.7 | +15% | +19% |
| `kind-excess10-shareclock` | 390 | 288-401 | 0.253 | 65% (57%) | -2.4 | +14% | +15% |
| `kind-excess10-churnclock` | 352 | 246-301 | 0.283 | 63% (58%) | -1.6 | +18% | +25% |

Consistent (the share falls smoothly to the floor as the gain meets the
noise, then 0: no jump from 50%), the cars further back, trips nearer the
limit, but 3-5 times the iterations. The cause is the start: the placebos
lead the gain while the network settles, so the share sits at its floor
for the first ~40 iterations (97% of iterations to 30); then about 30%,
falling. Per kind worse: each kind's thinner gain is below the noise
more often.

**Control: the share fixed at 60%** (`share-fixed60-churnclock`, the same
stop): innovation stops at 50-61, as the adaptive share's, and the score
is the same (0.191, seeds 0.180-0.204). The adaptive share is not what
earns the saving: the high rate, the load and the stop are. Two seeds
never ended select-only (ran to 1,500): the noise when innovation stopped
was low by chance (0.0007-0.0008) and never came back to it. The
select-only end compares with one value, so it is fragile.

Both point to the stop rule's own conditions: `hold` (the share holds
while the noise falls, the stop's "noise no longer falling" applied to
the share) and, with `ztest`, select-only ends once the noise is no
longer significantly (z se) above its floor.

### Step 4b and step 5 (on the ratio rule, churn clock)

| method | iterations | stops | below | saved (loaded) | car pts | trips | car trips |
|---|---|---|---|---|---|---|---|
| `share-ratio-churnclock` | 122 (114-130) | 37-51 | 0.208 | 92% (89%) | -3.7 | -6% | -30% |
| `share-ratio-churnclock-ztest` | 110 (105-115) | 37-50 | 0.222 | 92% (89%) | -4.2 | -6% | -34% |
| `share-fixed60-churnclock-ztest` | 150 (135-180) | 36-49 | 0.194 | 91% (87%) | -2.4 | -5% | -23% |
| `share-excess10-churnclock-hold` | 397 (324-521) | 242-396 | 0.189 | 78% (66%) | -1.9 | +5% | 0% |
| `share-excess5-churnclock-hold` | 600 (515-697) | 428-578 | 0.184 | 69% (50%) | -1.7 | +5% | +2% |
| `kind-ratio-churnclock` | 112 (105-124) | 50-60 | 0.189 | 94% (90%) | -2.5 | -7% | -28% |
| `kind-ratio-churnclock-ztest` | 97 (95-99) | 46-50 | 0.188 | 95% (92%) | -2.6 | -11% | -38% |
| `kind-excess10-churnclock-hold` | 221 (193-262) | 156-218 | 0.182 | 89% (82%) | -3.3 | -7% | -35% |
| `share-ratio-churnclock-bestalways` | 1136 | 21-1399 | 0.732 | - | -12.1 | +50% | +54% |
| `kind-ratio-churnclock-bestalways` | 1401 | 1399 | 0.554 | - | -2.6 | +36% | +60% |

* **The z test** (innovation goes on while the gain is significantly
  above the noise; select-only ends once the noise is no longer
  significantly above its floor) ends per kind 15 iterations sooner at the
  same score, the seeds within 4 iterations of each other; one share
  level. It also mends the fixed share's select-only end (150 iterations,
  where two of three seeds ran to the cap without it).
* **The hold** barely helps one share: the share falls to its floor by
  iteration 5, before the noise has been judged (at 50%, its window is 2
  iterations), and then, with a window of ~10 iterations at 10% over
  which the noise is still falling, holds it there to iteration ~60. Per
  kind it halves the excess rule's iterations (221, 0.182), still twice
  the ratio rule's.
* **Best plans while innovating** (everyone who doesn't innovate runs
  their best plan) fails: a best plan's stored score is the luckiest of
  the person's draws, so its re-run nearly always scores lower; the
  placebos and the gain both fall to 0 by iteration 40, the share runs to
  1 and traps there. Incompatible with the placebo measure, and the
  greedy hop between near-equal plans keeps churn high. Rejected.
* **Best plans at the stop** (first try): everyone back at once is a churn
  of 0.9 in one iteration, which wiped the aged memory (weights x 0.1): the
  placebos' gain fell to 0 and select-only ended at once, 0.64 below (car
  share 45.6% -> 63.5% in that iteration, the network flooded). The
  measure broke, not the idea: re-run with the forced return ageing
  nothing and drawing no placebos (the policy's doing, not the persons').

### Step 5b

| method | iterations | stops | below | saved (loaded) | car pts | trips | car trips |
|---|---|---|---|---|---|---|---|
| `share-excess10-churnclock-hold-ztest` | 307 (282-320) | 217-246 | 0.174 | 85% (75%) | -3.0 | -2% | -19% |
| `kind-excess10-churnclock-hold-ztest` | 175 (172-178) | 138-141 | 0.210 | 89% (84%) | -4.6 | -10% | -46% |
| `share-ratio-churnclock-beststop` (not ageing) | 48 (39-53) | 37-51 | 0.644 | - | -16.2 | +29% | -30% |
| `kind-ratio-churnclock-beststop` (not ageing) | 56 (52-62) | 50-60 | 0.483 | - | -10.0 | +14% | -32% |

**Back to best at the stop, again.** Not ageing mended the measure (the
noise 0.0010 at the return, not 0) but the end still fires at once, and
for a reason that holds for any sudden return: every placebo is re-run on
a network suddenly flooded with cars, mostly loses, and the floored noise
*falls*. A floored placebo sees improvement, not deterioration, so "back
to the floor" can't judge a sudden return. Judged on its own (seed 1, the
select-only end disabled to 160; the same run as the gradual return up to
the stop):

| after the stop | +1 | +10 | +30 | +60 | at 159 |
|---|---|---|---|---|---|
| one share, gradual: score / car / car trip min | 19.75 / 46% / 5.9 | 19.92 / 51% / 6.3 | 20.05 / 56% / 7.6 | 20.08 / 59% / 10.2 | 20.09 / 61% / 12.2 |
| one share, all at once | 19.92 / 64% / 22.5 | 19.95 / 63% / 20.9 | 20.04 / 63% / 17.4 | 20.07 / 63% / 15.8 | 20.09 / 63% / 14.4 |
| per kind, gradual | 19.87 / 52% / 6.0 | 19.99 / 55% / 6.4 | 20.09 / 59% / 7.8 | 20.09 / 61% / 11.1 | 20.09 / 63% / 13.1 |
| per kind, all at once | 19.83 / 65% / 26.9 | 19.89 / 64% / 24.4 | 19.96 / 64% / 21.2 | 20.04 / 64% / 17.9 | 20.07 / 64% / 16.1 |

All at once gets the car share right at once (63-64%, the limit's) and
ends with car trips nearer the 8,000-iteration runs' (14.4 min), but the
cars return on routes made for the emptier roads, which select-only can't
reroute: car trips of 22-27 min that take 100+ iterations to settle. The
score is no sooner settled (one share), or later (per kind). Not worth it.

### Decisions (11 Dec)

* **One clock: the churn rate.** The share clock is removed (`clock`
  param gone; `shareclock` runs on disk only).
* **`return_to_best` removed** (both forms fail; runs on disk only, the
  broken first try in `results/superseded_2026-12-11_beststop`).
* Kept as options: `share_rule` (ratio, excess, fixed), `share_min`,
  `share_max`, `stop_test` (mean, z), `hold_while_noise_falls`. Defaults:
  the documented method (ratio, mean), now with the churn clock and fixes.
* Run groups now name only methods the code can build: `adopted`,
  `excess`, `hold`, `control`, `ztest`. `analysis.py compare <methods>`
  tabulates them.

### Where this leaves the method

| method | iterations | below | saved (loaded) | car pts | car trips |
|---|---|---|---|---|---|
| Adaptive share (`share-ratio-churnclock`) | 122 | 0.208 | 92% (89%) | -3.7 | -30% |
| ... z test | 110 | 0.222 | 92% (89%) | -4.2 | -34% |
| Adaptive per kind (`kind-ratio-churnclock`) | 112 | 0.189 | 94% (90%) | -2.5 | -28% |
| ... z test | 97 | 0.188 | 95% (92%) | -2.6 | -38% |
| fixed 60%, z test (control) | 150 | 0.194 | 91% (87%) | -2.4 | -23% |
| excess 10%, hold, z test | 307 | 0.174 | 85% (75%) | -3.0 | -19% |

* The z test is the principled form of both stops (the gain significantly
  above the noise; the noise significantly back to its floor), mends the
  select-only end's fragility, and is best per kind. Candidate default.
* The share rule matters less than it looks: fixed at 60% with the same
  stops is level. The ratio rule's job is to pick a high, safe rate
  without tuning; the excess rule, consistent with the stop, picks a lower
  one and takes 2-4 times the iterations, for the car share and trips
  nearer the limit.
* The car share at the end (2.5-4 points short) is cars still returning
  when select-only ends; returning them all at once fixes it but costs
  congestion select-only can't clear.

### Adopted: the z test (11 Dec)

* `stop_test="z"` is now `AdaptiveShareParams`' default (z = 1.645, one
  sided 5%), for both the innovation stop and the select-only end. Ids
  without `ztest` still build the mean test (the parser names it), so
  every run on disk rebuilds as it ran.
* The docs page now shows `share-ratio-churnclock-ztest` (Adaptive share:
  110 iterations, 0.222 below, 92% saved) and
  `kind-ratio-churnclock-ztest` (Adaptive per kind: 97, 0.188, 95%), leads
  with per kind (ahead of one share now: its seeds 0.187-0.190, one
  share's 0.210-0.231), and records the mean test, the fixed 60% control,
  the excess rule and the two returns to best plans as alternatives.
  Figures regenerated (`plots.py` reads the z-test runs).
* Groups: `adopted` (z test), `meantest`, `excess`, `hold`, `control`,
  `excess_ztest`.
* `per_kind=True` is now the default too: `AdaptiveShareParams()` is
  Adaptive per kind with the z test (`kind-ratio-churnclock-ztest`);
  `per_kind=False` for one share. Run ids name their scope, so they are
  unaffected.

## Other scenarios (11 Dec, evening)

* Merged origin/perf/routing-fixes (Open Berlin loader, MATSim's distance
  weighting in the router). It changes Sioux Falls from iteration 0 (the
  initial car routes), so **all of Sioux Falls is being rerun** on the
  merged code (84 runs; the old results are in `results_a25ba37`).
* **`share_max = 1/2` is the default**: on the grid the uncapped share
  ran to 100% by iteration 12 and stuck (no re-runs, no placebos). Ids
  without `cap50` are uncapped; the adopted runs are `*-ztest-cap50`.
* run.py takes scenarios by a run id suffix: `_grid` (multimodal grid,
  3,000 persons, Sioux Falls's strategy weights), `_berlin1pct`,
  `_berlin10pct` (Open Berlin v6.4 from its initial plans; its person
  strategies, added in its Java, are written into
  `config-replanning.xml`; freight and commercial traffic, 6%, are
  select-only under every method: Open Berlin reroutes them).
* analysis.py: per scenario; final window only after innovation stopped
  (a 1-6 iteration select-only end was averaged with innovating
  iterations); the freeze machinery removed.

### The grid (3,000 persons, merged code)

Baseline (4.1% annealed to 0): 134.85 at 500 iterations to 135.86 at
8,000; fitted limit 136.82 (c = 0.27: a long extrapolation, treat with
care).

| method | iterations | below | saved |
|---|---|---|---|
| kind, z test (default) | 119 | 1.40 | 94% |
| kind, mean test | 163 | 1.30 | 94% |
| share, mean test | 401 | 1.09 | 91% |
| share, z test | 75 | 1.95 | 88% (= fixed 50%: pinned at the cap) |
| 30% -> 0, 1,000 | 1,000 | 1.00 | 85% |
| 15%, 1,000 | 1,000 | 1.02 | 83% |
| 5%, 1,000 | 1,000 | 1.34 | 56% |

* The noise is tiny (re-runs score nearly alike), so the share sits at
  the cap; the gain per innovation falls to the noise while many small
  improvements remain: adaptive stops sooner and lower than the best
  naive method, which here is a high rate (unlike Sioux Falls).
* The z test, with standard errors as large as the noise (3,000
  persons), stops one share while the gain is twice the noise, and ends
  select-only a single iteration after the noise has tripled. Per kind it
  behaves. Decision deferred: Berlin runs per kind with both tests.

### Open Berlin (running)

* 1% (52,263 agents): ~10 s an iteration innovating at 50% with the
  machine loaded (mobsim ~7 s, replanning ~5 s). Noise ~4e-5 against a
  gain of 0.3-0.8 early: the share at the cap for a while.
* Design (decided with Fred): baseline 31% annealed linearly to 0 over
  250/500/1,000 (+100 select-only); 10% fixed and 30% -> 0 over 500;
  adaptive per kind (z and mean test) and one share (mean); 3 seeds.
  10%: baseline over 500 and per kind (both tests), one seed.

### Sioux Falls rerun on the merged code (12 Dec, done: 84 runs, none failed)

| method | iterations | below | saved |
|---|---|---|---|
| kind, z test (default) | 109 | 0.202 | 94% |
| kind, mean test | 118 | 0.201 | 94% |
| share, z test | 118 | 0.240 | 91% |
| share, mean test | 140 | 0.223 | 91% |
| 10% fixed, 1,000 (with load) | 1,000 | 0.136 | 73% |
| 30% -> 0, 1,000 (with load) | 1,000 | 0.157 | 65% |
| 5% fixed, 1,000 (no load) | 1,000 | 0.295 | -4% |

Per kind the two tests tie on quality; z stops ~9 iterations sooner.
Open Berlin restarted with one seed per method (Fred, 12 Dec) after the
first attempt ran out of memory alongside Sioux Falls; memory is logged
per run (scratchpad memory.log.peaks) to size the 10% runs.

### Open Berlin 1%, one seed (12 Dec, done; 8 runs, 3 h, ~4-4.5 GB each)

**Not usable as results: bike is ~3x too fast.** Bike is a network mode
that QSim does not simulate (qsim.mainMode car,truck,freight), so it is
teleported along its route in the route's travel time, which mobslim
routes at the links' free speed: the bike vehicle type's
maximumVelocity (2.98 m/s) is not applied to the mode's own type (the
person-type warning does not cover it; modes.py: "Network modes are not
capped yet"). Bike trips run at ~35 km/h and bike share goes 16% -> 73%
under every method (baseline 1,000: car 9%, pt 2%). Needs a per-mode
speed cap in routing (MATSim: min(link freespeed, vehicle maxVelocity)).

Stop rule on Berlin, as run (with the bug):
* the placebo noise is ~1e-5 (re-runs barely change score: little
  congestion at 1%, and most legs end up teleported), so
* mean test (G <= N) never stops: both mean-test runs innovated to the
  1,400 cap (score 124.6 vs baseline_L1100 123.4);
* z test (G - N <= 1.645 se) stopped at iteration 25 (score 110.7): the
  gains are heavy-tailed (mode changes), se 0.06 against G 0.09.
Neither test has a usable floor when the noise is ~0; whether that
holds once bike is fixed (more car, more congestion) is to be seen.

Berlin 10% not started: same bug; and at ~4 GB per 1% run its runs
may need ~30 GB each (to measure on one run).

### Bike speed fixed (12 Dec, ef9d3a6); Berlin 1% rerun

Modes are now routed at min(link free speed, their vehicle type's
maximumVelocity), as MATSim does. Berlin bike: 10.7 km/h (Open Berlin's
survey: 10.3 plus access/egress); bike share holds at 16% over the first
iterations. The fast-bike runs are in `results_fastbike` (not results).
Berlin 1% (seed 1) rerun from 12 Dec afternoon; the stop rule is judged
on it (decided with Fred: rerun first, then decide).

Results (seed 1; final score, higher is better):

| run | iterations | score |
|---|---|---|
| baseline 250 + 100 | 350 | 113.39 |
| baseline 500 + 100 | 600 | 116.74 |
| baseline 1,000 + 100 | 1,100 | 118.55 |
| fixed 10% | 500 | 112.73 |
| anneal 30% -> 0 | 500 | 115.72 |
| kind, mean test | 1,401 | 118.98 |
| share, mean test | 1,500 | 119.72 |
| kind, z test | 94 | 108.26 |

* The noise is still ~1e-5 to 1e-4 with realistic bikes: a re-run's
  score changes by 0.0004 on average (Sioux Falls 0.04). Capacity
  factors 0.01 are read. So G/(G+N) ~ 1 and the share sits at the cap:
  adaptive = 50% innovation on Berlin.
* Mean test: neither run stops innovating; both hit the 1,400 cutoff
  (cap 1,500 less 100 select reserve). Kind's select-only then ended
  after 1 iteration (noise already at the floor), share's ran 100.
* z test: stopped innovating at iteration 13 (se 0.49 against G 0.62 at
  iteration 10: heavy-tailed early gains), worst score of all.
* The baseline is still rising at 1,100: no limit, no saving measurable.
  Memory: 3.4-4.4 GB per run.

### Mean test is the default again (12 Dec)

Decided with Fred: `stop_test="mean"` is `AdaptiveShareParams`' default.
The z test stops when it can't tell gain from noise, so large standard
errors stop it early (grid share: 75 its; Berlin: 13). The mean test
costs Sioux Falls 9 iterations (kind 118 vs 109, same score) and the
grid 44 (kind 163 vs 119, closer: 1.30 vs 1.40). Groups: `adopted` is
now the mean test (`*-ratio-churnclock-cap50`), `ztest` the z test; the
docs page and plots use the mean-test runs. Open: a brake for nearly
deterministic scenarios (noise ~0), where adaptive never stops.
Berlin 10% skipped for now (Fred).

### Open Berlin ran at full road capacity (12 Dec evening)

Every Berlin run so far is invalid: `build` passed its own
`HermesSim(HermesSimParams())`, which replaced the mobsim translated from
the config, so qsim.flowCapacityFactor / storageCapacityFactor = 0.01
never reached it (no warning: they count as translated). 1% of demand on
100% capacity: no congestion, hence the noise ~1e-5. The earlier note
"capacity factors 0.01 are read" checked the parser, not the mobsim.
Sioux Falls (factors 1.0) and the grid are unaffected.

Fix: `Setup.capacity`, the config's capacity factors, passed to
HermesSim (stuck and end time stay HermesSim's defaults, as for Sioux
Falls); recorded as `mobsim_capacity` in each run's config.json. Iteration
0 at 0.01: car trips 2.6 h (HermesSim, 77 stuck), QSim per the config
1.8 h (2,414 stuck at its 36 h end): the free-speed initial plans
congest badly in both. Old runs moved to `results_nocapacity`; the docs'
Berlin results are pulled until the rerun. The switch to the mean test
rested partly on Berlin (and on the grid, still valid): to revisit.
PT runs on pt-only links (unaffected by the road factors); transit
vehicles keep full capacity (bus 150, rail 200) at 1% of riders.
