# Adaptive innovation: implementation plan

Status: plan v3, 2026-12-04. To run unattended until **Monday 08:00**.

## 1. Goal

MATSim spends most of its run time on many iterations in which only a small,
fixed, random share of agents try something new ("innovate"). We want a
replanning scheme that reaches **the same result as a standard MATSim run in
fewer iterations**, and that **winds innovation down to zero by itself**, so
it also decides when the run is finished.

Deliverables by Monday:

1. Working implementation in mobslim (plain `Controller`; `Weave` comes later).
2. A docs showcase on Sioux Falls comparing it with standard MATSim settings.
3. A short write-up of what we learned about how useful and how disruptive
   each kind of innovation is over a run.

Cost is counted in **iterations**: each iteration is one simulated day, and
simulating dominates run time. Wall-clock time is reported alongside.

## 2. Terms (use these consistently in code, docs and plots)

| Term | Meaning |
|---|---|
| **Innovation** | An agent creates a new plan: *reroute*, *time mutation* (shift activity times, then reroute) or *mode change* (subtour mode choice, then reroute) |
| **Select** | An agent doesn't innovate and picks a plan from memory with MATSim's ChangeExpBeta rule. Never changed in this work |
| **Innovation share** | Share of agents innovating in an iteration |
| **Gain** (the signal) | For an innovating agent: how much the new plan beat the agent's best plan so far, `max(0, new − best_before)` |
| **Drift** (the noise) | For an agent re-running a plan it already had: how much that plan's score changed since it was last scored. Caused by other agents' changes and simulation randomness |
| **Equivalent result** | A final state that can't be told apart from a long standard MATSim run (§5) |
| **Iterations to result** | The headline metric (§5) |

## 3. Methods compared

Names to use in plots and docs:

| Name | What it does |
|---|---|
| **MATSim default** | The scenario's published settings (Sioux Falls: ~4% innovation share, 3,000 iterations, innovation off for the last ~3%). This is the **reference** |
| **MATSim fast** | Same strategies with weights 0.1 / 0.1 / 0.1 against 0.7 select (30% share), innovation off for the last 5%, at several run lengths. The best simple setting a modeller could choose |
| **Adaptive share** | Same strategy mix, but the innovation share is set each iteration by comparing gain with drift, and it cools to zero by itself |
| **Adaptive per-agent** | Each agent learns which innovations work for it (a "bandit": a running scorecard per strategy, shared with the population while the agent has little data of its own). The total budget still comes from Adaptive share |

Out of scope for Monday: `Weave`, Berlin, annealing schedules, learned
disruption weights, RL.

## 4. Scenarios

| Scenario | Use |
|---|---|
| **Multimodal grid** (new benchmark spec): the existing car-only `grid` plus 2–3 bus lines, walk, car availability for 70% of persons, and some home-work-shop-home chains | Unit and behaviour tests (seconds per run) |
| **Mode-only grid**: the multimodal grid with a congested car network and a fast bus, so mode change is the only innovation that helps | Bandit sanity test, plus a small docs demo |
| **Sioux Falls 2014** (bus PT; published config uses ReRoute, SubtourModeChoice over car/pt/walk with car availability, TimeAllocationMutator, plan memory 6) | All experiments and the showcase |

## 5. How results are judged

### Equivalent result

At the end of a run, compare with the reference (MATSim default, 3 seeds) on:

1. **Mean executed score**
2. **Mode shares** (car, pt, walk)
3. **Link volumes**: share of links with GEH < 5 against the reference's mean
   daily volumes

A run's result is **equivalent** if all three are within tolerance:

- score: within max(3 × reference seed SD, 0.5% of |reference mean|)
- each mode share: within max(3 × reference seed SD, 1 percentage point)
- link volumes: ≥ 95% of links with GEH < 5

The tolerances are fixed in Phase 2 from the reference runs, **before any
adaptive run exists**, and not changed afterwards. In the docs: *"equivalent
means within the variation you'd see between MATSim runs with different
seeds, with a minimum tolerance"*.

### Headline metric: iterations to result

- **MATSim fast:** the shortest run length (from 100, 200, 300, 600, 1,000)
  whose result is equivalent for all seeds.
- **Adaptive methods:** the iteration at which the method stops itself,
  provided the result is equivalent. If it isn't, the run counts as a
  failure, however fast it was.
- **MATSim default:** its published length, for context.

### Stability (used only as the adaptive stop rule and a sanity check)

Over the last 20 iterations, the mean executed score changes by less than
0.1% and every mode share by less than 0.5 percentage points. Checked
against the reference's final select-only phase in Phase 2, then frozen.

## 6. Algorithms

Timing within iteration t of the plain Controller: **replan → simulate →
score → (new) measure gain and drift from the raw scores, before they are
written into plan memory → update the learners.** The learners' output is
used at replanning in t + 1.

### Adaptive share

```
ratio_t = EMA(median gain over innovators) / EMA(mean |drift|)
share_{t+1} = clip(share_t · exp(η · (log ratio_t − log target)), share_min, share_max)
```

Defaults: start 0.3, share_max 0.4, share_min 0.02, η 0.2, EMA weight 0.2;
target fixed after looking at baseline data in Phase 2. The median makes
it robust to lucky high scores. The share is applied by scaling the three
innovation weights against the fixed select weight.

**Cooling and stop:** once EMA(gain) has been below ε (set in Phase 2) for
20 iterations, the share ramps linearly to 0 over 20 iterations. Then run
select-only until the stability rule holds (at least 5% of iterations so
far), then stop. Hard cap: 1,000 iterations.

### Adaptive per-agent

- **Scorecard** per agent and strategy: a discounted count and a discounted
  sum of gains (discount 0.95 per iteration), plus one population average per
  strategy.
- **Agent's expected gain** for a strategy = (own sum + k · population mean)
  / (own count + k), with k = 3. With little data it equals the population
  mean, and it moves to the agent's own record as evidence builds.
- **Choosing (Thompson sampling):** draw a plausible gain per strategy around
  that estimate, with spread shrinking as the agent's count grows, and divide
  by a fixed disruption weight (mode change 3, others 1). Each agent's best
  draw is its **bid**.
- **Who innovates:** the budget is share_t × agents (from Adaptive share);
  the top bidders innovate with their best strategy, everyone else selects.
- **Guard rails:** 10% of the budget is spent at random (exploration floor);
  mode change is never offered to agents with no alternative mode; the
  cooling and stop rule is shared with Adaptive share.
- Discounting makes a settled agent's uncertainty grow back slowly, so it
  still gets retried now and then. No separate staleness rule.

## 7. Outputs (every run, baselines included)

`experiments/adaptive_innovation/results/<run_id>/`:

- `config.json`: method, parameters, seed, git commit
- `metrics.parquet`, one row per iteration:
  - `share`, `phase` (innovate / cool / select)
  - per strategy: `n`, `improved_share`, `gain_median`, `gain_mean`
  - `drift_abs_mean`, `drift_sd`, `link_tt_rel_change`
  - `score_exec_mean`, `score_best_mean`, `mode_share_<mode>`
  - `sim_s`, `replan_s`
- `innovations.parquet`, one row per innovation: `iteration, person,
  strategy, best_before, new_score, improved, became_best`
- `final_state.parquet`: link daily volumes, mode shares, scores
- `DONE`: marker written last. The experiment runner skips runs that have
  it, so a crashed batch can be restarted safely.

## 8. Schedule and phases

Times are timeboxes. If a phase overruns, apply its fallback and move on.
**Long runs are launched as soon as their code exists and run in the
background while later phases are coded.**

| # | Phase | Timebox | Done when |
|---|---|---|---|
| 0 | Windows setup | Fri night, 3 h | Tests pass; Sioux Falls loads and runs 5 iterations; s/iteration measured |
| 1 | SubtourModeChoice | Sat morning, 7 h | Unit tests pass; Sioux Falls runs with the published strategies |
| 2 | Instrumentation, reference and MATSim fast runs | Sat afternoon, 5 h + background compute | Outputs of §7 written; reference and fast-sweep runs launched; tolerances, ε and target frozen |
| 3 | Adaptive share | Sat evening, 4 h | Tests pass; Sioux Falls runs launched |
| 4 | Adaptive per-agent | Sun morning, 7 h | Mode-only grid test passes; Sioux Falls runs launched |
| 5 | Analysis and showcase | Sun afternoon–evening, 8 h | Figures and docs page built |
| — | Buffer | Sun night | |

### Decision gates (no human input needed)

- **Sun 12:00:** if Adaptive per-agent isn't giving equivalent results on
  Sioux Falls, freeze it. The showcase leads with Adaptive share, and
  per-agent is reported honestly as work in progress with whatever results
  exist.
- **Sun 20:00:** no new experiments. Only analysis, docs and tidying.
- **If no adaptive method beats MATSim fast:** still publish the showcase.
  The findings (gain and drift by strategy, the fast-sweep curve) are a
  result in themselves. Say so plainly.

### Phase 0: Windows setup

- Install uv, Python ≥ 3.12, Rust (rustup, MSVC toolchain) and Visual Studio
  Build Tools (C++ workload). Then `uv sync --group rust --extra parquet`.
- Run `uv run pytest`. CI is Linux-only, so expect Windows failures. Fix
  only what this plan needs and list the rest in `PROGRESS.md`.
- Known Unix-only code: `weave/loom.py` (`os.sched_getaffinity`,
  `/dev/shm`) and `benchmarks/harness.py` (`resource`). Neither is needed
  here; guard them if they break imports or tests.
- Multiprocessing on Windows uses spawn: every script needs an
  `if __name__ == "__main__":` guard. Run seeds in parallel as **separate OS
  processes** from a small launcher, not a process pool.
- Use `pathlib` everywhere; no `/tmp`.
- Load Sioux Falls (`$MOBSLIM_SIOUXFALLS`) and time 5 iterations with the
  Rust kernels.
- **Fallback:** if the Rust build still fails after 1.5 h, use the Python
  kernels and recompute the run budget (below).

**Run budget.** With s seconds per iteration on c usable cores (one run per
core), Phase 2's runs cost about (3 × 3,000 + 3 × 2,200) × s / c seconds:
3 reference runs plus 3 seeds of the 100–1,000 length sweep. If that exceeds
15 hours: cut the reference to 2 seeds and drop the 1,000 sweep length. If
it still exceeds 15 hours: run the reference at 1,500 iterations and note
it in the docs.

### Phase 1: SubtourModeChoice

- `replanning/modules.py`: `SubtourModeChoice` with `mutate` and
  `mutate_batch`, following MATSim:
  - subtours found from activity locations
  - chain-based modes (car) must leave from and return to the subtour's
    anchor
  - car availability respected
  - behaviour `fromSpecifiedModesToSpecifiedModes`
  - `probaForRandomSingleTripMode`
- Read the `subtourModeChoice` config group in `config/matsim.py`; add to the
  mobslim schema.
- Tests: subtour detection (simple, nested, repeated locations); the feasible
  mode set per chain against hand-worked cases taken from MATSim's own unit
  tests; car never assigned without availability.
- **Fallback:** if full parity drags past the timebox, ship the subset Sioux
  Falls needs (car chain-based; car, pt, walk) and list the gaps.

### Phase 2: Instrumentation and baseline runs

- Controller hook `on_scored(state, raw_scores)` between `score_all` and
  `apply_scores`.
- Provenance for new plans (strategy, `best_before`) set where `VectorRunner`
  creates them.
- `InnovationStatsListener` writing §7's files; `experiments/adaptive_innovation/run.py`
  (resumable launcher) and `plots.py`.
- Multimodal grid and mode-only grid specs.
- Launch: reference ×3 seeds, MATSim fast sweep ×3 seeds.
- When the reference runs finish: freeze tolerances, stability thresholds, ε
  and the gain/drift target (target = the ratio seen in MATSim fast's best
  run at mid-run). Record them in `PROGRESS.md`.
- Check the reference against the published MATSim output (mode shares,
  mean score) if it can be downloaded. Note any gap; don't block on it.

### Phase 3: Adaptive share

- `replanning/adaptive.py`: `AdaptiveShare` (learner plus cooling and stop)
  and a Controller change so `iterations` can be a maximum that a policy may
  end early.
- Tests: share goes down when drift rises; cooling always reaches 0 and
  stops; seeded runs are reproducible.
- Launch Sioux Falls ×3 seeds.

### Phase 4: Adaptive per-agent

- `AgentBandit` (arrays `[n_agents, n_strategies]`) and an
  `AdaptiveStrategyManager`. `VectorRunner.run` gets an optional
  per-person strategy-code input in place of its uniform draw; the default
  path is unchanged.
- Tests: on the mode-only grid, mode change becomes the dominant strategy
  within 50 iterations; the exploration floor holds; agents without
  alternatives never get mode change.
- Launch Sioux Falls ×3 seeds. If there's time, one ablation: no pooling
  (k = 0).

### Phase 5: Analysis and showcase

`showcase/innovation/` + `docs/optimisation/adaptive.md`. Figures:

1. **Iterations to result** per method, with seed spread, and MATSim fast's
   length sweep as a curve. The headline.
2. Mean executed score vs iteration (log x), all methods, with the
   reference's final band.
3. Innovation share over time for the adaptive methods, with cooling and
   select-only phases shaded.
4. Gain and drift per strategy over time (from the baseline runs).
5. Final-state check: mode shares and link-volume GEH against the reference.
6. Mode-only grid: strategy shares learned by Adaptive per-agent.

Docs page structure: the problem (one paragraph) → the idea in plain terms
(gain vs drift; per-agent scorecards) → how results are judged → results →
findings on strategies → limitations and next steps (Weave, Berlin).

## 9. Working practice

- Work on branch `adaptive-innovation`; commit at the end of each phase with
  tests passing.
- Keep `experiments/adaptive_innovation/PROGRESS.md` updated after each
  phase: what's done, decisions taken at gates, frozen thresholds, runs in
  flight, known issues.
- Don't wait idle for runs: if a phase is blocked on compute, move to the
  next coding task or docs.
- Never change frozen thresholds after adaptive results exist.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Windows build problems eat the weekend | Python-kernel fallback; budget rules in Phase 0 |
| SubtourModeChoice parity takes too long | Ship the Sioux Falls subset |
| Lucky high scores inflate gain, pushing the share up | Median gain; share_max |
| Adaptive methods end biased (e.g. too few mode changes) | Equivalence test counts it as failure; exploration floor |
| Machine sleeps, restarts or loses power | Resumable runs (`DONE` markers); sleep and updates off (setup checklist) |
