# Adaptive innovation

MATSim replans with a small, fixed share of agents trying something new
each iteration (a route, activity times or a mode) while the rest pick one
of the plans they remember. The share has to be tuned, and the runs are
long: Sioux Falls is usually run for thousands of iterations.

**Adaptive innovation sets the share itself, and stops by itself.** Every
iteration it measures the *gain*, how much agents' new plans improve on
their best, and the *noise*, the same measure on *placebos*: re-runs of
best plans, treated as if they were new. Then:

* **The share innovating** is `gain / (gain + noise)`, at most a half, set
  per kind of innovation (reroute, activity times, mode) by default.
* **Innovation stops** once the gain is no longer above the noise;
  select-only then runs until the noise has settled.
* **The network is loaded as the agents' best plans would load it**, not
  as the plans being tried do.

The details are [below](#adaptive-innovation-how-it-works).

## Results

Each scenario compares three ways of running MATSim's strategies:

* **the baseline**: innovation annealed from 4% to 0 over 500 to 8,000
  iterations, as MATSim would run it. Its scores head for a limit, which
  every run is measured against;
* **naive methods**: a fixed rate (5%, 10% or 15%), or 30% annealed to 0,
  for 1,000 iterations;
* **Adaptive share** (one share for all innovation) and **Adaptive per
  kind** (the default), which stop by themselves.

The baseline and the naive methods load the network as MATSim does, with
every agent's plan; only the adaptive methods load it as the best plans
would. [How the comparison is made](#how-the-comparison-is-made).

| Scenario | Agents | Adaptive per kind | Best naive method (1,000 iterations) | The baseline needs, for Adaptive per kind's score |
|---|---|---|---|---|
| Sioux Falls (HermesSim's stuck time) | 84,110 | **118 iterations, 0.20 below the limit** | 5% innovation: 0.30 below | 1,850 iterations: **94% saved** |
| Uncongested grid | 3,000 | **163 iterations, 1.30 below the limit** | 30% annealed to 0: 1.00 below | 2,520 iterations: **94% saved** |
| Congested grid | 3,000 | 1,341 iterations (innovation stops at 15-19), 13.56 below the limit | 15% innovation: 9.31 below | about 410 iterations: none saved |
| Open Berlin 1% (one seed) | 52,263 | **180 iterations, 7.05 below the limit** | 30% annealed to 0 over 500: 7.87 below | 607 iterations: **70% saved** |

Mean of 3 seeds unless stated. Scores are mean executed scores, in
each scenario's own units.

```{note}
**These results are a snapshot of work in progress (13 Dec 2026).**

* The Sioux Falls runs used HermesSim's defaults (stuck time 10 s, no end
  time), not the config's 3,600 s and 30 h. Rerun with the config's
  values, Sioux Falls gridlocks repeatedly
  ([below](#sioux-falls-with-its-config-s-stuck-time)), so those runs
  can't be compared yet. The uncongested grid has no MATSim config and
  uses HermesSim's defaults; Open Berlin uses its config's values.
* The congested grid and Open Berlin show the stop rules failing under
  congestion ([below](#stopping-under-congestion)).
```

### Sioux Falls

```{image} ../_static/showcase/adaptive_scores_light.svg
:class: only-light
:alt: Sioux Falls: mean executed score over iterations on a log axis for the baseline annealed over 500 to 8,000 iterations, the four naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_scores_dark.svg
:class: only-dark
:alt: Sioux Falls: mean executed score over iterations on a log axis for the baseline annealed over 500 to 8,000 iterations, the four naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```

* **Adaptive per kind gets within 0.20 of the limit in 118 iterations**;
  the baseline needs 1,850. Adaptive share: 0.22 in 140 (91% saved).
* **No naive rate comes close.** The best, 5% innovation, ends 0.30 below
  the limit after 1,000 iterations: no better than the baseline over 1,000.
  Higher rates climb faster but end lower, losing 0.1-0.3 when innovation
  stops and the cars return to roads their plans weren't scored on.
* **Part of the saving is the load.** Against a baseline that also loads
  the network as the best plans would, Adaptive per kind saves 90%
  ([below](#loading-the-network-as-the-best-plans-would)).
* **The price is the car share**, 2.3-2.6 points short when the adaptive
  runs stop: cars are still returning. Their trips are 4-6% shorter than
  the 8,000-iteration runs'; the naive methods' are 21-58% longer.

| Run | Iterations | Score | Car share (points) | Trip duration | Car trip duration | Trip distance |
|---|---|---|---|---|---|---|
| 5% innovation (best naive) | 1,000 | -0.295 | -0.4 | +21% | +37% | -0.1% |
| **Adaptive share** | **140** | **-0.223** | -2.6 | -4% | -22% | +0.0% |
| **Adaptive per kind** | **118** | **-0.201** | -2.3 | -6% | -25% | -0.3% |

Score and car share: differences from the baseline's limit; trip
durations: relative to the 8,000-iteration runs; distance: relative to its
limit. Mean of 3 seeds.

### Uncongested grid

The multimodal grid (`griduncongested`): its cars drive at free speed
(10 m/s), and twice the persons still would.

```{image} ../_static/showcase/adaptive_scores_griduncongested_light.svg
:class: only-light
:alt: Multimodal grid: mean executed score over iterations on a log axis for the baseline annealed over 500 to 8,000 iterations, the four naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_scores_griduncongested_dark.svg
:class: only-dark
:alt: Multimodal grid: mean executed score over iterations on a log axis for the baseline annealed over 500 to 8,000 iterations, the four naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```

* **Adaptive per kind saves as much: 94%.** It ends 1.30 below the limit
  in 163 iterations; the baseline needs 2,520.
* **But here high fixed rates do better**: 30% annealed to 0 ends 1.00
  below, and every naive method beats the baseline over its own length. On
  a small, uncongested network plans hardly interfere, so more
  innovation keeps finding small gains; adaptive innovation stops when the
  gain per innovation reaches the noise, with gains left.
* **One share innovates longer here and ends closer**: 1.09 below the
  limit, but in 401 iterations (251-591; 91% saved). Its gain hovers just
  above the noise, so when it stops varies widely.
* **The baseline converges very slowly**: 8,000 iterations still end 0.96
  below a limit that is a long extrapolation.

### Congested grid

The same grid with 5% of its road capacity (`gridcongested`), like a 5%
sample of 60,000 persons, built to stress the stop rules. Car trips take
5.6 times their free-flow time at first, and the buses drive in the same
traffic. Its limit is a long extrapolation: the baseline still rises at
8,000 iterations (133.2, against a limit of 142.2).

| Run | Iterations | Innovation stops | Below the limit |
|---|---|---|---|
| Baseline, 500 iterations | 600 | 500 | 12.7 |
| Baseline, 8,000 iterations | 8,100 | 8,000 | 8.9 |
| 15% innovation (best naive) | 1,000 | 900 | 9.31 |
| 30% annealed to 0 | 1,000 | 900 | 9.32 |
| Adaptive per kind | 1,341 (1,094-1,500) | 15-19 | 13.56 |
| Adaptive share | 1,058 (667-1,500) | 14-17 | 13.70 |
| Adaptive per kind, z test | 1,143 (740-1,500) | 15-19 | 13.57 |
| Adaptive per kind, 90% ceiling with rerun memory | 1,361 (1,198-1,500) | 16-26 | 13.39 |

Mean of 3 seeds.

* **Every adaptive variant stops innovating at iterations 14-26**, and
  ends further below the limit than the 500-iteration baseline. With
  37-50% of agents innovating at once in heavy traffic, the gain (0.12-0.2)
  falls under the noise (0.23) within 15 iterations.
* **Select-only then barely ends** (see [below](#stopping-under-congestion)):
  the runs go on for 700-1,500 iterations with flat scores.
* Fixed rates of 10-15% do far better: 9.3-9.7 below the limit.

### Open Berlin

Open Berlin v6.4 at 1% (52,263 agents), from its initial plans, with the
config's mobsim settings (flow and storage capacity 0.01, stuck time 30 s,
end time 36 h). One seed. Its limit is fitted to three baselines (250,
500 and 1,000 iterations), so it is rough.

| Run | Iterations | Innovation stops | Below the limit | The baseline needs | Run time |
|---|---|---|---|---|---|
| Baseline, 250 iterations | 350 | 250 | 9.34 | | |
| Baseline, 500 iterations | 600 | 500 | 7.08 | | |
| Baseline, 1,000 iterations | 1,100 | 1,000 | 5.37 | | |
| 10% innovation, 500 iterations | 500 | 400 | 9.21 | 359 | 70 min |
| 30% annealed to 0, 500 iterations | 500 | 400 | 7.87 | 483 | 76 min |
| **Adaptive per kind** | **180** | **173** | **7.05** | **607 (70% saved)** | **35 min** |
| Adaptive share | 1,500 | 171 | 6.88 | 638 | 181 min |
| Adaptive per kind, z test | 1,500 | 123 | 7.14 | 589 | 183 min |
| Adaptive per kind, 90% ceiling | 1,500 | 138 | 6.31 | 768 | 77 min |
| Adaptive per kind, 90% ceiling with rerun memory | 1,500 | 142 | 6.27 | 779 | 118 min |

* **Adaptive per kind saves 70%**: 180 iterations for the score the
  baseline reaches in 607.
* **The other adaptive runs stop innovating at 123-171 iterations, as
  they should, but select-only never ends**: they run to the cap of 1,500
  ([below](#stopping-under-congestion)). Stopped promptly, they would
  have saved as much.
* **The noise is small but measurable**: 0.015-0.025 while innovating,
  against gains of 0.025-0.055. The z test no longer stops at once.
* The first Berlin runs (before 13 Dec) left the road network at full
  capacity: the config's capacity factors didn't reach the mobsim.

### Sioux Falls with its config's stuck time

MATSim's Sioux Falls config sets a stuck time of 3,600 s and an end time
of 30 h; the results above used HermesSim's defaults (10 s, no end time).
Rerun with the config's values (90 runs, 3 seeds), Sioux Falls gridlocks
again and again:

* The initial plans gridlock: 75,497 agents are still on the road at
  30 h in iteration 0 (score -140, against +18 with a 10 s stuck time).
  That clears by about iteration 100.
* Later, gridlocks come back at random: 83 of 90 runs have iterations
  after the 50th with over 1,000 agents stuck at the end (up to 40,000;
  scores down to -65), 2.6% of all such iterations, even in select-only.
  None of the runs with a 10 s stuck time has any.
* 50 of the 90 runs have a gridlocked iteration among their last 10,
  which the final score is measured over, so final scores fall in levels
  (about 19.8, 11.6, 4.6) by luck: the 1,000-iteration baseline ends at
  13.9 on one seed and 19.9 on the others.

The inputs match MATSim's (all 84,110 agents, capacity factors 1, the
network's 1 h capacity period and lanes, buses of one car unit, no
counts). Whether MATSim's QSim gridlocks too, or this comes from
HermesSim's junction rules, is not yet known: next, the same plans go
through mobslim's QSim.

## How the comparison is made

### The baseline and its limit

On Sioux Falls, **the baseline** is MATSim's Sioux Falls 2014 config (84,110 agents;
ReRoute, SubtourModeChoice over car, pt and walk, TimeAllocationMutator and
ChangeExpBeta; 6 plans per agent), run in MobSlim with HermesSim as MATSim
would (every agent loading the network), with innovation annealed linearly
from the config's 4% to 0 over *N* iterations, then 100 select-only
iterations. *N* is 500, 1,000, 2,000, 4,000 and 8,000, 3 seeds each:

```{image} ../_static/showcase/adaptive_baseline_lengths_light.svg
:class: only-light
:alt: Mean executed score, car share and car trip duration over iterations for the baseline annealed over 500, 1,000, 2,000, 4,000 and 8,000 iterations
```
```{image} ../_static/showcase/adaptive_baseline_lengths_dark.svg
:class: only-dark
:alt: Mean executed score, car share and car trip duration over iterations for the baseline annealed over 500, 1,000, 2,000, 4,000 and 8,000 iterations
```

| Annealed over | Score | Below the limit | Car share | Trip duration | Car trip duration |
|---|---|---|---|---|---|
| 500 | 19.902 | 0.391 | 63.1% | 23.3 min | 13.3 min |
| 1,000 | 20.009 | 0.284 | 63.8% | 23.7 min | 15.1 min |
| 2,000 | 20.115 | 0.178 | 63.2% | 23.5 min | 15.6 min |
| 4,000 | 20.169 | 0.124 | 63.1% | 22.9 min | 15.1 min |
| 8,000 | 20.199 | 0.094 | 63.1% | 22.3 min | 14.5 min |

```{image} ../_static/showcase/adaptive_baseline_convergence_light.svg
:class: only-light
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```
```{image} ../_static/showcase/adaptive_baseline_convergence_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```

* **The score approaches a limit, slowly**: it fits
  `20.29 - 0.27 (N/1000)^-0.54` closely, so each doubling of *N* closes
  about a third of the remaining gap, and 8,000 iterations still end 0.09
  below. The limit, **20.29 ± 0.01** (bootstrap over seeds), is an
  extrapolation from five lengths, not a proof of equilibrium.
* **While innovating, there are too few cars**: the car share is about
  54-56% for most of the run and reaches 63% only as innovation anneals
  away. Agents keep car plans but run fewer of them, so car plans are
  scored on emptier roads
  ([below](#loading-the-network-as-the-best-plans-would)). When the cars
  return, car trips lengthen sharply, and in select-only the score falls by
  0.01-0.03 from its peak.
* **The mode shares end settled** (car 63.1-63.8%, no trend); their limit
  is the longest runs' level, car 63.1%. Trip distance settles too,
  towards 4.41 km.
* **Trip durations have no trend to fit**: car trips end longer from 500
  to 2,000 iterations (13.3 to 15.6 min), then shorter (14.5 min at 8,000).
  They are measured against the 8,000-iteration runs.

Every run is measured against its scenario's limits: its final state (the
mean of its last 10 iterations, all after innovation stopped) less the
limit, for the score, the mode shares and trip distance. Trip durations,
which have no limit, are measured against the 8,000-iteration runs, the
closest there is.

**The baseline's curve.** The fit also says how many iterations the
baseline needs to reach any score: `N = 1000 (gap / 0.27)^(-1/0.54)`,
plus the 100 select-only iterations, for a score `gap` below the limit. So
a method can be judged by the iterations it saves for the score it gets.

### The naive methods

**The naive methods** are run as MATSim would: 5%, 10% and 15% innovation,
and 30% annealed linearly to 0, for 1,000 iterations, the last 100
select-only, with everyone loading the network (no best plans' load), 3
seeds. On Sioux Falls:

```{image} ../_static/showcase/adaptive_naive_scores_light.svg
:class: only-light
:alt: Mean executed score over iterations for 5%, 10% and 15% innovation and 30% annealed to 0 over 1,000 iterations, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_naive_scores_dark.svg
:class: only-dark
:alt: Mean executed score over iterations for 5%, 10% and 15% innovation and 30% annealed to 0 over 1,000 iterations, against the baseline's limit
```

```{image} ../_static/showcase/adaptive_naive_final_light.svg
:class: only-light
:alt: Final score, car share, trip duration and trip distance of each naive method against the baseline's limit
```
```{image} ../_static/showcase/adaptive_naive_final_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and trip distance of each naive method against the baseline's limit
```

* **Lower rates end higher**: 5% innovation ends 0.295 below the limit,
  10% 0.367, 30% annealed 0.417 and 15% 0.532. All fall short of the
  baseline annealed over 1,000 iterations (0.284 below), which reaches
  5%'s score in about 960 iterations. Which rate is best had to be found
  by running them all.
* **Select-only costs them most**: the fixed rates peak within 14-34
  select-only iterations (at 20.03-20.09) and then fall, the higher rates
  furthest: 5% by 0.09, 15% by 0.27. While innovating, fewer of the plans
  run are car plans than the agents keep, so car plans are scored on
  emptier roads; when innovation stops, the cars return
  ([below](#loading-the-network-as-the-best-plans-would)).
* **Trips end long**: 21% (5%) to 58% (15%) longer than the
  8,000-iteration runs', car trips 37-117%. The mode shares are right (car
  within 0.5 points) and distances within about 1%.

### The saving

Each run is placed on the baseline's curve: the iterations the baseline
needs for the run's final score, against the iterations the run took. On
Sioux Falls:

```{image} ../_static/showcase/adaptive_efficiency_light.svg
:class: only-light
:alt: Final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```
```{image} ../_static/showcase/adaptive_efficiency_dark.svg
:class: only-dark
:alt: Final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```

| Run | Iterations | Score below the limit | The baseline needs | Iterations saved |
|---|---|---|---|---|
| 5% innovation (best naive) | 1,000 | 0.295 | 960 | none: 4% more |
| **Adaptive share** | **140** (127-149) | **0.223** | **1,540** | **91%** |
| **Adaptive per kind** | **118** (103-127) | **0.201** | **1,850** | **94%** |
| Adaptive share, z test | 118 (114-123) | 0.240 | 1,360 | 91% |
| Adaptive per kind, z test | 109 (97-117) | 0.202 | 1,840 | 94% |

Mean of 3 seeds. Below 600 iterations (the shortest baseline) the curve
is extrapolated (dotted in the figure).

### The grid

The same comparison on MobSlim's multimodal grid (`grids.scenario`): 3,000
agents choosing car, pt or walk on a small, uncongested network,
with Sioux Falls's strategies and weights (4% innovation). The baseline is
annealed over 500 to 8,000 iterations; the naive methods run for 1,000
without the best plans' load; 3 seeds each.

* **The baseline converges more slowly than on Sioux Falls**: from 134.85 at 500
  iterations to 135.86 at 8,000. Its fit, `136.82 - 1.65 (N/1000)^-0.27`,
  closes only a sixth of the gap per doubling, so the limit, 136.82 ±
  0.04, is a long extrapolation, and every run ends 1 or more below it.
  The mode shares settle at once (car 69.8%).

```{image} ../_static/showcase/adaptive_efficiency_griduncongested_light.svg
:class: only-light
:alt: On the grid, final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```
```{image} ../_static/showcase/adaptive_efficiency_griduncongested_dark.svg
:class: only-dark
:alt: On the grid, final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```

| Run | Iterations | Score below the limit | The baseline needs | Iterations saved |
|---|---|---|---|---|
| 30% annealed to 0 (best naive) | 1,000 | 1.00 | 6,500 | 85% |
| 15% innovation | 1,000 | 1.02 | 6,000 | 83% |
| 10% innovation | 1,000 | 1.10 | 4,590 | 78% |
| 5% innovation | 1,000 | 1.34 | 2,250 | 56% |
| **Adaptive per kind** | **163** (128-194) | **1.30** | **2,520** | **94%** |
| **Adaptive share** | **401** (251-591) | **1.09** | **4,700** | **91%** |
| Adaptive per kind, z test | 119 (107-131) | 1.40 | 1,930 | 94% |
| Adaptive share, z test | 75 (39-102) | 1.95 | 640 | 88% |

Mean of 3 seeds.

## Adaptive innovation: how it works

How many agents should innovate? Adaptive share measures, every iteration:

* **gain**: what innovating is worth: how much new plans improve on the
  agents' best plans, per innovation ([below](#the-gain));
* **noise**: what the same measure gives when nothing has changed: the
  "gain" of re-runs of the agents' best plans, measured exactly as if they
  were new plans ([the placebos](#the-noise-placebos)).

The share of agents innovating is the gain's share of the two, at most a
half:

```
share = min(gain / (gain + noise), 1/2)
```

Gain equal to the noise: half innovate; a tenth of it: 9%. Runs start at
50%. **The cap** keeps half the agents re-running remembered plans, which
is where the placebos come from. Where re-runs barely change their scores
(a small, uncongested scenario), the noise is tiny, the uncapped share runs
to 100%, nobody re-runs their best plan, and gain and noise are no longer
measured (on the grid, by iteration 12). On Sioux Falls the uncapped
share was 50-65%, so the cap changes little there.

Once the gain has been no more than the noise, with the noise no longer
falling, for one plan change per agent, innovation stops; select-only
iterations follow until the noise is back where it was when innovation
stopped ([stopping](#stopping)).

```python
from mobslim.replanning.adaptive import AdaptiveShare, AdaptiveShareParams

policy = AdaptiveShare(strategies, AdaptiveShareParams(max_iterations=1500))  # per_kind=False: one share
Controller(scenario, strategies=policy, listeners=[policy],
           mobsim=HermesSim(weights=best_plan_weights),
           params=ControllerParams(iterations=1500)).run()
```

```{image} ../_static/showcase/adaptive_share_light.svg
:class: only-light
:alt: Share of agents innovating over the first 200 iterations: each seed of Adaptive share, the best naive method (5% innovation) and the baseline annealed over 1,000
```
```{image} ../_static/showcase/adaptive_share_dark.svg
:class: only-dark
:alt: Share of agents innovating over the first 200 iterations: each seed of Adaptive share, the best naive method (5% innovation) and the baseline annealed over 1,000
```

Adaptive share innovates hard: 35-43% of agents while the noise leads
(iterations 2-14), then the cap, 50%, until the gain falls to the noise.
Its last innovating iterations are 48-54; it then runs select-only until
iterations 126-148.

**Is the rule what saves?** Not on its own. Adaptive share spends most of
its run at the cap, and a share fixed at 50% ends level with it: with the
z test's stops, 0.234 below the limit in 125 iterations (91% saved),
against Adaptive share's 0.240 in 118. Fixed
at 60%, it ends closer (0.210) but later (198 iterations, 88% saved). The
stops find where to end; the rule's part is a high, safe rate without
anything to tune, and, per kind, where to spend it. A rule consistent with
the stop, the part of the gain that isn't noise (`(gain - margin) / gain`,
at least 10%), takes 2-3 times as many iterations (373 for one share, 193
per kind; 82-87% saved): early on the noise leads, so the share sits at
its floor, and stays low.

### The churn rate

Gain and noise are averages over recent innovations, and "recent" is
counted in plan changes, not iterations. **The churn rate** is the share of
agents running a different plan from the one they ran last iteration: new
plans and switches between remembered ones. Every iteration, each tracked
plan's weight is multiplied by `1 - churn`. While half the agents innovate,
a plan's weight halves every iteration. Once only ChangeExpBeta's
switching remains (about 1% of agents a iteration), it takes about 70
iterations. Each average so covers about one plan change per agent, at any
rate, with nothing to tune.

### The gain

Every new plan is tracked for as long as the agent remembers it:

* **Its first score decides whether it won.** If it is no higher than the
  agent's best plan's score, the plan lost, and its gain is 0. The agent
  returns to their best plan.
* **A winner is judged on its later scores.** The first score is the one
  the plan was chosen on, and so it is biased upwards, like anything picked
  for scoring well. Each later run is a fresh draw. The plan's gain is the
  mean of its later scores less the best plan's score it beat. It is
  revised every time the plan runs again, and counted only once it has run
  again.
* **A gain is at least 0.** A plan that turns out worse than the best it
  beat counts 0, not a loss. The agent returns to their best plan, so they
  have lost nothing.
* **Losers are revised too.** ChangeExpBeta sometimes picks a plan that
  lost on its first score. If its later scores beat the best it lost to,
  it gains after all.
* **Forgotten plans keep their last value**, and age like the rest.

The gain is the mean over every tracked plan, each weighted by its age (1
when new, times `1 - churn` every iteration).

For example, an agent's best plan scored 20.0. A new route scores 20.5 and
wins. Next iteration it scores 20.3: its gain is 0.3. The iteration after,
19.9: the mean of its later scores is 20.1, its gain 0.1. Had both later
scores been below 20.0, its gain would be 0. Had the new route first
scored 19.5, its gain is 0 at once.

**Why not a signed gain?** Without the floor at 0, the gain falls well
below 0 within 10 iterations and stays there. Two effects push it down,
neither of them about innovation:

* Losers that ChangeExpBeta re-runs average 0.6 below the best they lost
  to: they are mostly worse plans.
* Winners average 0.45 below. Scores are heavy-tailed, and one bad draw
  pulls a winner's mean down. The agent then stops running it, so the bad
  draw is never averaged out.

### The noise: placebos

Floored at 0, the gain never reaches 0: some plans always land above the
best they had to beat, by luck alone. So the gain is compared with
**placebos**: re-runs taken as new plans. Every iteration, at the churn
rate, agents who re-ran their best plan have that run tracked as if it
were a new plan: its score is the first score, and the best plan's score
before it is the score to beat. Placebos are tracked, floored and aged
exactly like new plans, by the same scores and the same choices of what to
run. Their true gain is 0, so their mean gain is the noise floor: what the
gain measure gives for plans that are no better.

A placebo is like a new plan judged against its own last score. The mean
|score change| of re-run plans, the obvious noise measure, is about 70
times bigger: it is not in the gain's terms (not floored, not averaged
over later runs).

```{image} ../_static/showcase/adaptive_gain_noise_light.svg
:class: only-light
:alt: Each seed of Adaptive share over its iterations: (a) the gain and the placebos' gain on a log scale, (b) the share innovating and the churn rate, with each seed's innovation stop marked
```
```{image} ../_static/showcase/adaptive_gain_noise_dark.svg
:class: only-dark
:alt: Each seed of Adaptive share over its iterations: (a) the gain and the placebos' gain on a log scale, (b) the share innovating and the churn rate, with each seed's innovation stop marked
```

* **The gain falls a hundredfold in 30 iterations** (0.38 to 0.004), and
  then stays at about 1-1.5 times the noise, so the share is at its cap.
* **For the first 12-13 iterations the noise leads**: the placebos' gain is
  above the gain, but falling as fast, as the network settles. The gain
  then leads, until it falls to the noise. The last innovating iterations
  are 48-54.
* **While innovating, the churn rate is the share**: nearly every plan change
  is an innovation.

### Stopping

**Innovation stops** once the gain has been no more than the placebos'
gain, with the placebos' gain no longer falling, for one plan change per
agent. From then on, nothing is learned that couldn't have come from
noise. The share drops straight to 0: select-only.

* **Why not a significance test?** The gain and the placebos' gain are
  weighted means over thousands of tracked plans, and their weights give
  each a standard error. A z test stops once the gain is no longer
  significantly above the noise: no more than the noise plus 1.645
  standard errors of their difference (one sided, 5%;
  `stop_test="z"`). On Sioux Falls it ends a little sooner for the same
  score (Adaptive per kind: 109 iterations, not 118, 0.202 below the
  limit). But it stops when it *can't tell* the gain from the noise, not
  when the gain is shown to be small, so wherever the standard errors are
  large it stops too early. On the grid, with one share, at 75 iterations,
  1.95 below the limit. Comparing the means is the default.
* **One plan change per agent**: each iteration both hold, the churn rate
  is added to a count (about 0.5 when half the agents innovated), and
  innovation stops when the count reaches 1. If either fails, the count
  starts again. The window is in the gain's own terms, as its ageing is:
  at a churn rate of 50%, 2 iterations; at 5%, 20. There is nothing to set.
  (While innovating, nearly every plan change is an innovation, so this is
  about one innovation per agent.)
* **The noise no longer falling**: the placebos' gain is no lower than
  one window ago (about the time each agent takes to innovate once).
  Early on, gain and noise fall together as the network settles, and the
  noise can lead. Without this condition (earlier code), innovation
  stopped at iteration 5, 0.88 below the limit.

**Select-only stops** once the placebos' gain is back to its value when
innovation stopped (with the z test: no longer significantly above it, by
1.645 of its standard errors).
Select-only, the placebos measure settling as well as noise. Agents settle
on their best plans, the network on them, and re-run best plans keep
scoring higher. As settling fades, the placebos' gain returns towards the
floor that innovation was stopped at.

```{image} ../_static/showcase/adaptive_stopping_light.svg
:class: only-light
:alt: Each seed of Adaptive share either side of its innovation stop: (a) the placebos' gain as a multiple of its value at the stop, on a log scale, (b) the mean executed score, with each run's end marked
```
```{image} ../_static/showcase/adaptive_stopping_dark.svg
:class: only-dark
:alt: Each seed of Adaptive share either side of its innovation stop: (a) the placebos' gain as a multiple of its value at the stop, on a log scale, (b) the mean executed score, with each run's end marked
```

* **When innovation stops, the placebos' gain jumps** to 6-8 times its
  value (per kind: 5-6 times): everyone returns to their best plans, and
  cars return to the roads.
* **It is back at the floor 78-94 iterations later** (per kind: 46-59),
  by when the score has levelled off. With the z test, select-only ends
  sooner, within a standard error of the floor (67-76 iterations later;
  per kind 40-49, at 1.12-1.19 times it). With earlier code, a share fixed
  at 60% never got back to the floor in two of three seeds, and ran to the
  cap; every run of the current code has.
* **Alternatives were worse** (runs of earlier code):
  * Waiting a fixed 20 iterations with the gain no bigger than the noise
    (earlier code) stopped innovation at iterations 78-91, against 51-64
    counting plan changes, and the runs ended at 161 for the same score.
  * A fixed 100 select-only iterations ends a little later than needed,
    for the same score.
  * Stopping select-only once the placebos' gain no longer falls waits
    for settling to end entirely. With 1% of agents switching plans a
    iteration, that is a window of about 100 iterations, and it ends 220
    iterations after the stop. Meanwhile the score drifts down by 0.02.
  * Everyone back to their best plan at once when innovation stops: the
    car share is right at once (63-64%), but the cars return on routes
    made for emptier roads, which select-only can't reroute, and car trips
    take 22-27 minutes, settling over 100 iterations or more. The score
    settles no sooner. (Nor can the placebos judge it: on the flooded
    network every placebo loses, and the floored noise falls below the
    floor at once.)
  * Best plans, not ChangeExpBeta, for everyone not innovating: a best
    plan's stored score is its luckiest draw, so its re-runs nearly always
    score lower. Gain and noise both fall to 0, and the share runs to
    100%.

## A share per kind of innovation

Adaptive per kind is Adaptive share with one share per kind of innovation
(reroute, activity times, mode). The gain is tracked and floored per kind,
each plan credited to the strategy that made it. The placebos are the same
as for the pooled gain.

* **Each kind's gain is shrunk towards the pooled gain**, as far as the
  spread between kinds is explained by noise (empirical Bayes): the weight
  on a kind's own mean gain is `between-kind variance / (between-kind
  variance + its own variance)`. Kinds the data can't tell apart share the
  pooled gain. A kind not tried lately keeps less evidence and drifts back
  to the pooled gain, so it restarts as long as the other kinds are
  innovating.
* **Each kind's share** is its ratio `r_j = gain_j / noise`, weighted by
  its strategy weight `w_j` (the weights summing to 1):
  `share_j = w_j r_j / (1 + Σ w_k r_k)`. When the kinds' gains are equal,
  that is exactly Adaptive share's `r / (1 + r)`, split by the weights.
* **Stopping is Adaptive share's**: the pooled gain against the placebos,
  for one plan change per agent, then the placebos back to the floor.

```{image} ../_static/showcase/adaptive_kind_detail_light.svg
:class: only-light
:alt: Adaptive per kind by kind (reroute, time, mode) until innovation stops: (a) each kind's gain, its own and shrunk, with the pooled gain and the placebos' gain, on a log scale; (b) each kind's share of agents innovating; (c) the share of each kind's new plans that beat the agent's best
```
```{image} ../_static/showcase/adaptive_kind_detail_dark.svg
:class: only-dark
:alt: Adaptive per kind by kind (reroute, time, mode) until innovation stops: (a) each kind's gain, its own and shrunk, with the pooled gain and the placebos' gain, on a log scale; (b) each kind's share of agents innovating; (c) the share of each kind's new plans that beat the agent's best
```

* **Activity times pay most.** From iteration 20, a new activity-time
  plan's gain is about 2.5-2.8 times a new route's or a new mode's. Time
  gets 19-31% of agents, reroute and mode 7-15% each.
* **New routes win most often**: 23-30% of them still beat the agent's
  best when innovation stops, new times 15-20%, new modes 3-4%.
* **Shrinking barely moves the kinds' gains** (by 1-2%): they differ by
  more than the noise, so each keeps its own. No kind's share reaches 0
  before the pooled gain stops innovation.
* **It ends ahead of Adaptive share**: it innovates longer (last
  innovating iterations 56-68), but settles sooner in select-only, and the
  runs end at iterations 102-126, 0.201 below the limit (one share: 0.223,
  in 140 iterations).
* **The weighting matters** (earlier code). Without it (`share_j = r_j / (1 + Σ r_k)`),
  three kinds that gain alike innovate as one with three times the gain.
  The share ran to 90-99%, the churn rate with it, so the gain's memory fell to
  about an iteration. And with almost nobody re-running their best plan,
  the placebos starved.

## Loading the network as the best plans would

While innovating, agents keep car plans but run fewer of them. With 10%
innovation, the agents' best plans are 64% car, but only 50% of the plans
they run are. An agent who tries a new plan keeps running it for a while
before ChangeExpBeta takes them back to their best. So car plans are scored
on roads built for 50% car. When innovation stops, everyone returns to
their car plans, roads fill, and trips lengthen.

So the mobsim is told to **load the network as the best plans would**.
Every mobsim but DSim takes a weight per person: a person of weight *w*
takes *w* cars' worth of road and *w* places in a bus or train.
`best_plan_weights` gives every driver the road weight, every pt rider who
doesn't drive the pt weight, and everyone else 1:

```
road weight = drivers among the best plans / drivers among the plans run
pt weight   = pt riders among the best plans / pt riders among the plans run
```

If the best plans have 62% drivers and the plans run 50%, each driver
weighs 1.24. The weights are switched off for select-only, so every run
ends unweighted.

```python
from mobslim import HermesSim
from mobslim.replanning.innovation import best_plan_weights

HermesSim(weights=best_plan_weights)  # called with the scenario every iteration
```

```{image} ../_static/showcase/adaptive_loading_iterations_light.svg
:class: only-light
:alt: Score, car share and car trip duration over iterations for 15% innovation with everyone loading the network and with the best plans' load
```
```{image} ../_static/showcase/adaptive_loading_iterations_dark.svg
:class: only-dark
:alt: Score, car share and car trip duration over iterations for 15% innovation with everyone loading the network and with the best plans' load
```

```{image} ../_static/showcase/adaptive_loading_final_light.svg
:class: only-light
:alt: Final score, car share, trip duration and car trip duration of each naive method, with everyone loading the network and with the best plans' load, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_loading_final_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and car trip duration of each naive method, with everyone loading the network and with the best plans' load, against the baseline's limit
```

* **Every naive method gains, the high rates most**: 15% innovation from
  0.53 to 0.17 below the limit, 10% from 0.37 to 0.14, 30% annealed from
  0.42 to 0.16, 5% from 0.30 to 0.16. Car trips go from 117% to 11% longer
  than the 8,000-iteration runs' with 15% innovation.
* **The car share ends about 1.4 points short** (30% annealed: 0.6; 0.4
  without the load). The load matches the best plans' number of drivers, not where and
  when they travel. When innovation stops, the drivers who return run car
  plans routed on roads loaded by today's drivers, and select-only can't
  reroute them. The score peaks within 15-70 select-only iterations,
  then falls slightly (0.03-0.06) as the cars settle.
* **The baseline gains too, and converges much faster.** With the load,
  it ends closer to the limit at every length, and over 4,000 iterations
  it is closer than it gets over 8,000 without:

  | Annealed over | Below the limit, without the load | With the load |
  |---|---|---|
  | 1,000 | 0.284 | 0.213 |
  | 2,000 | 0.178 | 0.103 |
  | 4,000 | 0.124 | 0.044 |
  | 8,000 | 0.094 | 0.025 |

  With the load, its own fit (from 1,000 to 8,000) has the same limit,
  20.29 ± 0.01, and each doubling more than halves the gap. Its trips end
  shorter (20.0 min at 8,000, car trips 11.3, against 22.3 and 14.5
  without).

**What to count.** The weights could balance drivers and riders (*unit*),
their routed kilometres (*distance*), or their routed travel time
(*duration*). Counting people is simplest and best. With 10% innovation,
unit ends 0.136 below the limit, duration 0.155 and distance 0.182.
Kilometres and minutes give more weight to the long trips of the best
plans, which drivers who are innovating often don't make yet. Unit is the
default (`best_plan_weights(scenario, rule="unit")`).

```{image} ../_static/showcase/adaptive_load_rules_light.svg
:class: only-light
:alt: Final score, car share, trip duration and car trip duration with 10% innovation for everyone loading the network and for the best plans' load counting distance, duration and drivers and riders (unit), against the baseline's limit
```
```{image} ../_static/showcase/adaptive_load_rules_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and car trip duration with 10% innovation for everyone loading the network and for the best plans' load counting distance, duration and drivers and riders (unit), against the baseline's limit
```

## Run time

Per iteration while innovating (one run alone on the machine, iterations
50-149, Sioux Falls; measured before the router's distance weighting
came in):

| | 10% innovation | + the best plans' load |
|---|---|---|
| Mobsim (with the weights) | 0.23 s | 0.23 s |
| Replanning | 0.08 s | 0.07 s |
| Scoring and the rest | 0.06 s | 0.06 s |
| **Iteration** | **0.37 s** | **0.37 s** |

* **Measuring the gain costs little**: tracking every remembered plan
  and the placebos takes a few ms per iteration. Replanning time follows
  the share innovating, whatever sets it.
* **The best plans' load costs little**: each plan's road km and pt trips
  are computed once, when the plan is made. The weights take 12 ms per
  iteration.
* **Net**: an adaptive run takes about 2 minutes, 8 at a time on a
  32-thread desktop. A 1,000-iteration naive run takes 11-22 minutes. The
  baseline takes about 12 minutes annealed over 1,000 and 95 over 8,000.

## Limitations and next steps

* **The limit is an extrapolation** from five lengths, not an equilibrium
  check, and the baseline approaches it slowly: 8,000 iterations still end
  0.09 below. With the best plans' load, the baseline ends 0.03 below it
  at 8,000, and its own fit's limit is the same. Trip durations have no
  limit: they are measured against the longest runs. On the grid the
  limit is a long extrapolation.
* **Adaptive per kind stops 0.20 below the limit** (one share: 0.22).
  That matches the baseline over about 1,850 iterations; 10% innovation
  over 1,000 with the best plans' load gets closer (0.14 below).
  Its stop says "no gain beyond the noise", not "as good as it gets". It
  doesn't yet weigh what more iterations would buy against what they cost:
  on the grid, where many small gains remain, it stops far from the limit.
* **Adaptive innovation needs measurable noise.** Where a re-run barely
  changes its score, the noise is close to 0: the share sits at its cap
  and innovation may never stop. A brake for nearly deterministic
  scenarios (say, stopping once the gain is a small part of what it was
  early on) is not yet designed.
* **The car share ends short**: cars are still returning when select-only
  ends. The load gets the number of drivers right but not where they
  travel, and select-only can't repair stale car plans. Rerouting stored
  plans before they are selected again may close the gap.
* **The stops fail under congestion.** <a id="stopping-under-congestion"></a>
  Two problems, seen on the congested grid and Open Berlin:
  * *Innovation stops too early when many agents innovate at once.* On the
    congested grid every adaptive variant stops at iterations 14-26: at a
    share of 37-50%, innovators' plans interfere and the measured gain
    drops under the noise, though a 10-15% rate goes on to gain far more.
  * *Select-only waits for a noise that doesn't come back.* It ends once
    the noise is back to its value when innovation stopped. But stopping
    innovation shifts the traffic, so the noise jumps (to 1.4 on the
    congested grid) and decays slowly, and the runs sit in select-only for
    700-1,500 iterations with flat scores. On Open Berlin 4 of 5 adaptive
    runs ran to the cap this way.
  Better stop rules are next.
* **Sioux Falls with its config's stuck time gridlocks**
  ([above](#sioux-falls-with-its-config-s-stuck-time)): QSim or HermesSim
  is still to be decided.
* **Three scenarios, one mobsim in the runs**:
  QSim, AgentSim, PSim and HermesSim all take weights (DSim raises an error
  if given them).
* **Choosing who innovates doesn't help yet.** Per agent and kind:
  each kind's share spent on the agents whose own innovations of that
  kind gained most (aged like the pooled gain, shrunk towards the kind's
  mean across agents, drawn by Thompson sampling), with the gain and the
  placebos measured on a random tenth of agents who innovate at random.
  With earlier code, it ended level with Adaptive per kind (0.207 below
  the limit in 109 iterations, 93% saved), but the agents it picks beat
  their best no more often than random agents (time 12.1% against
  12.6%, reroute 9.1% against 9.5%, mode 3.1% against 3.9%). Measured on
  everyone instead, the placebos starve: the agents left re-running their best plans are
  the settled ones, and the share stays at 60-80%.
* **Earlier forms of the gain** (judged on a new plan's first score; on its
  second score, signed, with a trend correction) and of targeting (per
  agent with the earlier gains; per kind by Thompson sampling) are
  recorded in `PROGRESS.md`. They needed 1,000 iterations or more, or
  stopped too early.

## Reproduce it

```
uv run python -m experiments.adaptive_innovation.run batch baselines_nw baselines naive naive_nw load adopted ztest control excess_ztest
uv run python -m experiments.adaptive_innovation.run batch baselines_nw_griduncongested naive_nw_griduncongested adopted_griduncongested ztest_griduncongested control_griduncongested
uv run python -m experiments.adaptive_innovation.run batch baselines_nw_gridcongested naive_nw_gridcongested adopted_gridcongested ztest_gridcongested control_gridcongested highcap_gridcongested
uv run python -m experiments.adaptive_innovation.run batch berlin1pct highcap_berlin1pct --seeds 1
uv run python -m experiments.adaptive_innovation.analysis report
uv run python -m experiments.adaptive_innovation.plots
```

`MOBSLIM_SIOUXFALLS` must point at MATSim's
`examples/scenarios/siouxfalls-2014`. The runs use each config's mobsim
settings (capacity factors, stuck time, end time); the Sioux Falls results
above came from HermesSim's defaults (stuck time 10 s, no end time),
before commit `476f553`. Sioux Falls's 84 runs take about 30
run-hours: about 12 hours on a 32-thread desktop, 8 at a time (each needs
about 1 GB of memory). The grid's take minutes each. Run ids:

* `baseline_L600_nw` to `baseline_L8100_nw`: the baseline annealed over
  500 to 8,000 iterations, as MATSim would run it. `baseline_L1100` to
  `baseline_L8100`: the same with the best plans' load.
* `fixed5_L1000`, `fixed10_L1000`, `fixed15_L1000` and `anneal0_L1000`:
  the naive methods. `_nw` is without the load. `_lunit`, `_ldistance` and
  `_lduration` are the load's rules, unit being the default.
* `share-ratio-churnclock-cap50_L1500` and
  `kind-ratio-churnclock-cap50_L1500`: Adaptive share and Adaptive per
  kind, the share at most a half, capped at 1,500 iterations (group
  `adopted`). They stop by themselves. `share-ratio-churnclock-ztest-cap50_L1500`
  and `kind-ratio-churnclock-ztest-cap50_L1500`: with the z test
  (`ztest`). `share-fixed50-churnclock-ztest_L1500` and
  `share-fixed60-churnclock-ztest_L1500`: the share fixed at 50% and 60%
  (`control`). `share-excess10-churnclock-hold-ztest-cap50_L1500` and
  `kind-excess10-churnclock-hold-ztest-cap50_L1500`: the share
  `(gain - margin) / gain` (`excess_ztest`). Ids without `cap50` are
  uncapped (earlier runs).
* `_griduncongested`: the same run on the grid (groups with `_griduncongested`);
  `_gridcongested` on the grid at 5% road capacity; `_berlin1pct`
  and `_berlin10pct` on Open Berlin (groups `berlin1pct`, `berlin10pct`;
  the scenario is prepared by `showcase/open_berlin.py`).
* Other variants, and runs of earlier code (`aged-*`, whose code is in git
  stash `adaptive-innovation snapshot before refactor (2026-12-11)`), are
  recorded in `PROGRESS.md`.
* `_s1` to `_s3`: the seeds.
