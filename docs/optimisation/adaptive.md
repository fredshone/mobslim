# Adaptive innovation

MATSim replans with a fixed share of agents trying something new each
iteration (a route, activity times or a mode) while the rest pick one of
the plans they remember. The share has to be tuned, it is usually annealed
away over a set number of iterations, and the runs are long.

**Adaptive innovation sets the share itself, and stops by itself.** Every
iteration it measures the *gain*, how much agents' new plans improve on
their best, and the *noise*, the same measure on *placebos*: re-runs of
best plans, treated as if they were new. Then:

* **The share innovating** is `gain / (gain + noise)`, at most a half, set
  per kind of innovation (reroute, activity times, mode) by default.
* **Innovation stops** once the gain is no longer above the noise;
  select-only then runs for one plan change per agent, or until the score
  and the noise have both settled.
* **The network is loaded as the agents' best plans would load it**, not
  as the plans being tried do.

The details are [below](#adaptive-innovation-how-it-works).

## Results

Each scenario compares three ways of running MATSim's strategies:

* **the baseline**: innovation annealed linearly from the config's share
  to 0 over several lengths, as MATSim would run it. Its scores head for a
  limit, which every run is measured against;
* **naive methods**: a fixed rate (5%, 10% or 15%), or 30% annealed to 0,
  for 1,000 iterations (500 on Open Kelheim and Open Berlin);
* **Adaptive share** (one share for all innovation) and **Adaptive per
  kind** (the default), which stop by themselves.

The baseline and the naive methods load the network as MATSim does, with
every agent's plan; only the adaptive methods load it as the best plans
would. [How the comparison is made](#how-the-comparison-is-made).

| Scenario | Agents | Adaptive per kind | Best naive method | The baseline needs, for Adaptive per kind's score |
|---|---|---|---|---|
| Open Kelheim 25% | 44,392 | **235 iterations, 1.29 below the limit** | 30% annealed to 0 over 500: 1.30 below | 601 iterations: **61% saved** |
| Uncongested grid | 3,000 | **252 iterations, 1.06 below the limit** | 30% annealed to 0: 1.00 below | 5,285 iterations: **95% saved** |
| Congested grid | 3,000 | 197 iterations (innovation stops at 15-19), 13.84 below the limit | 15% innovation: 9.31 below | 364 iterations: 46% saved, but far short of the naive methods |
| Open Berlin 1% (one seed) | 52,263 | **274 iterations, 6.23 below the limit** | 30% annealed to 0 over 500: 7.87 below | 790 iterations: **65% saved** |

Mean of 3 seeds unless stated. Scores are mean executed scores, in
each scenario's own units.

```{note}
**These results are a snapshot of work in progress (15 Dec 2026).**

* Select-only ends at one plan change per agent since innovation stopped,
  or once the score and the noise have both settled (since 15 Dec;
  [stopping](#stopping)). In every run here it ended on the first.
* Open Kelheim and Open Berlin use their configs' mobsim settings
  (capacity factors, stuck time 30 s, end time 36 h). The grids have no
  MATSim config and use HermesSim's defaults.
* The congested grid shows innovation stopping far too early under
  congestion ([below](#stopping-under-congestion)).
```

### Open Kelheim

Open Kelheim v3.1 at 25% (42,455 persons and 1,937 freight agents), from
its initial plans, with the config's strategies (26% innovation: ReRoute,
SubtourModeChoice over car, pt, bike, walk and ride, and
TimeAllocationMutator, plus ChangeExpBeta) and its mobsim settings.
HermesSim runs it in about 3 s an iteration. How the scenario is prepared,
and how closely it matches MATSim, is set out in `showcase/open_kelheim.py`.

```{image} ../_static/showcase/adaptive_scores_kelheim25pct_light.svg
:class: only-light
:alt: Open Kelheim 25%: mean executed score over iterations on a log axis for the baseline annealed over 250 to 1,000 iterations, the naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_scores_kelheim25pct_dark.svg
:class: only-dark
:alt: Open Kelheim 25%: mean executed score over iterations on a log axis for the baseline annealed over 250 to 1,000 iterations, the naive methods, and each seed of Adaptive share and Adaptive per kind, against the baseline's limit
```

| Run | Iterations | Innovation stops | Score | The baseline needs |
|---|---|---|---|---|
| Baseline, 250 iterations | 350 | 250 | 72.68 | |
| Baseline, 500 iterations | 600 | 500 | 72.91 | |
| Baseline, 1,000 iterations | 1,100 | 1,000 | 73.10 | |
| Baseline, 2,000 iterations (2 seeds) | 2,100 | 2,000 | 73.28 | |
| 5% innovation | 500 | 400 | 72.47 | 249 |
| 10% innovation | 500 | 400 | 72.70 | 370 |
| 15% innovation | 500 | 400 | 72.88 | 559 |
| 30% annealed to 0 (best naive) | 500 | 400 | 72.89 | 575 |
| **Adaptive per kind** | **235** (218-255) | 96-129 | **72.91** | **601 (61% saved)** |
| **Adaptive share** | **251** (219-279) | 96-153 | **72.90** | **578 (57% saved)** |
| Adaptive per kind, select-only to the cap | 1,500 | 96-129 | 72.94 | 650 |
| Adaptive per kind, z test | 541 (145-1,235) | 13-25 | 72.27 | 192 |

Mean of 3 seeds unless stated. The naive methods ran 500 iterations, the
last 100 select-only.

* **Adaptive per kind saves 61%**: 235 iterations for the score the
  baseline reaches in about 600. It ends level with the 500-iteration
  baseline and the best naive method, in under half their iterations.
* **Select-only ends after one plan change per agent** in every run,
  121-125 iterations after innovation stops; the score has long levelled
  off by then. The same runs, carried on to the cap of 1,500 under the
  first select-only rule (until the noise is back to its value at the
  stop, which it never is here), gain only 0.02-0.03 more.
* **The z test stops innovation far too early**, at iterations 13-25, with
  the gain still 2.4-5.3 times the noise: at 50% innovating, with about
  370 plans unfinished an iteration, the gain's standard error is large,
  and the test stops when it can't tell the gain from the noise
  ([stopping](#stopping)). Those runs end below even the 250-iteration
  baseline.
* **The baseline is still climbing**: 0.24 from 250 to 500 iterations,
  0.19 from 500 to 1,000, 0.17 from 1,000 to 2,000. Its limit, 74.20 ±
  0.47, is a long extrapolation, so "below the limit" means little here;
  runs are measured by the iterations the baseline needs for their score
  instead, interpolated between its lengths.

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

* **Adaptive per kind saves 95%.** It ends 1.06 below the limit
  in 252 iterations; the baseline needs 5,285.
* **Adaptive share ends closest of all**: 0.99 below the limit, level
  with the best naive method (30% annealed to 0, 1.00 below in 1,000
  iterations), in 477 iterations (312-638; 93% saved). Its gain hovers just
  above the noise, so when it stops varies widely.
* **Select-only is worth its length here**: it ends after one plan change
  per agent, 95-143 iterations after the stop. The first select-only rule
  ended the same runs once the noise was back to its value at the stop,
  1-96 iterations in, 0.10-0.24 further below the limit.
* **Every naive method beats the baseline over its own length.** On a
  small, uncongested network plans hardly interfere, so more innovation
  keeps finding small gains.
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
| Adaptive per kind | 197 (184-208) | 15-19 | 13.84 |
| Adaptive share | 198 (192-205) | 14-17 | 13.93 |
| *Select-only to the noise's value at the stop (the first rule):* | | | |
| Adaptive per kind | 1,341 (1,094-1,500) | 15-19 | 13.56 |
| Adaptive per kind, z test | 1,143 (740-1,500) | 15-19 | 13.57 |
| Adaptive per kind, 90% ceiling with rerun memory | 1,361 (1,198-1,500) | 16-26 | 13.39 |

Mean of 3 seeds.

* **Every adaptive variant stops innovating at iterations 14-26**, and
  ends further below the limit than the 500-iteration baseline. With
  37-50% of agents innovating at once in heavy traffic, the gain (0.12-0.2)
  falls under the noise (0.23) within 15 iterations
  ([below](#stopping-under-congestion)).
* **Select-only ends after one plan change per agent**, 163-191
  iterations after the stop. Under the first rule the same runs waited
  700-1,500 iterations for the noise, for 0.2-0.3 more.
* Fixed rates of 10-15% do far better: 9.3-9.7 below the limit.

### Open Berlin

Open Berlin v6.4 at 1% (52,263 agents), from its initial plans, with the
config's mobsim settings (flow and storage capacity 0.01, stuck time 30 s,
end time 36 h). One seed. Its limit is fitted to three baselines (250,
500 and 1,000 iterations), so it is rough.

These runs predate the changes that bring it closer to Open Berlin's Java
run (15 Dec): freight and commercial traffic now reroute (they kept their
initial plans), cars and trucks learn separate travel times (ride and
freight routing at car's and truck's), SubtourModeChoice uses
`betweenAllAndFewerConstraints`, and `routing.networkModes` is read. They
are to be rerun.

| Run | Iterations | Innovation stops | Below the limit | The baseline needs | Run time |
|---|---|---|---|---|---|
| Baseline, 250 iterations | 350 | 250 | 9.34 | | |
| Baseline, 500 iterations | 600 | 500 | 7.08 | | |
| Baseline, 1,000 iterations | 1,100 | 1,000 | 5.37 | | |
| 10% innovation, 500 iterations | 500 | 400 | 9.21 | 359 | 70 min |
| 30% annealed to 0, 500 iterations | 500 | 400 | 7.87 | 483 | 76 min |
| **Adaptive per kind** | **274** | **173** | **6.23** | **790 (65% saved)** | **26 min** |
| Adaptive share | 281 | 171 | 6.96 | 623 (55% saved) | 26 min |
| *Select-only to the noise's value at the stop (the first rule):* | | | | | |
| Adaptive per kind | 180 | 173 | 7.05 | 607 | 35 min |
| Adaptive share | 1,500 | 171 | 6.88 | 638 | 181 min |
| Adaptive per kind, z test | 1,500 | 123 | 7.14 | 589 | 183 min |
| Adaptive per kind, 90% ceiling | 1,500 | 138 | 6.31 | 768 | 77 min |
| Adaptive per kind, 90% ceiling with rerun memory | 1,500 | 142 | 6.27 | 779 | 118 min |

* **Adaptive per kind saves 65%**: 274 iterations for the score the
  baseline reaches in 790, 1.6 closer to the limit than the best naive
  method in about half its iterations.
* **Select-only ends after one plan change per agent**, 99-108 iterations
  after the stop, as replaying the rule on the earlier runs predicted.
  The first rule ended Adaptive per kind 7 iterations after the stop, 0.82
  lower, and kept the others going to the cap of 1,500.
* **The noise is small but measurable**: 0.015-0.025 while innovating,
  against gains of 0.025-0.055. The z test no longer stops at once.
* The first Berlin runs (before 13 Dec) left the road network at full
  capacity: the config's capacity factors didn't reach the mobsim.

## How the comparison is made

### The baseline and its limit

On Open Kelheim, **the baseline** is the config's strategies (26%
innovation; 5 plans per agent), run in MobSlim with HermesSim as MATSim
would (every agent loading the network), with innovation annealed linearly
from 26% to 0 over *N* iterations, then 100 select-only iterations. *N* is
250, 500 and 1,000, 3 seeds each, and 2,000, 2 seeds:

```{image} ../_static/showcase/adaptive_baseline_lengths_light.svg
:class: only-light
:alt: Mean executed score, car share and car trip duration over iterations for the baseline annealed over each length
```
```{image} ../_static/showcase/adaptive_baseline_lengths_dark.svg
:class: only-dark
:alt: Mean executed score, car share and car trip duration over iterations for the baseline annealed over each length
```

| Annealed over | Score | Below the limit | Car share | Trip duration | Car trip duration |
|---|---|---|---|---|---|
| 250 | 72.675 | 1.522 | 64.7% | 20.7 min | 15.4 min |
| 500 | 72.912 | 1.284 | 65.4% | 20.7 min | 15.3 min |
| 1,000 | 73.102 | 1.095 | 66.0% | 20.7 min | 15.3 min |
| 2,000 | 73.276 | 0.921 | 66.5% | 20.7 min | 15.3 min |

```{image} ../_static/showcase/adaptive_baseline_convergence_light.svg
:class: only-light
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```
```{image} ../_static/showcase/adaptive_baseline_convergence_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```

* **The score is still climbing**: it fits
  `74.20 - 1.09 (N/1000)^-0.24`, so each doubling of *N* closes only a
  seventh of the remaining gap. The limit, **74.20 ± 0.47** (bootstrap over
  seeds), is a long extrapolation: with the three shorter lengths alone it
  was 73.84 ± 0.71.
* **Cars keep gaining**: the car share rises by 0.5-0.7 points per
  doubling, from walking (3.3% to 1.1%); pt rises a little, bike falls a
  little, ride holds at 14.5%.
* **Trip durations have no trend to fit**: 20.7 min at every length, car
  trips 15.3-15.4. They are measured against the longest runs.

Every run is measured against its scenario's limits: its final state (the
mean of its last 10 iterations, all after innovation stopped) less the
limit, for the score, the mode shares and trip distance. Trip durations,
which have no limit, are measured against the longest baseline runs.

**The baseline's curve.** The fit also says how many iterations the
baseline needs to reach any score: `N = 1000 (gap / b)^(-1/c)`, plus the
100 select-only iterations, for a score `gap` below the limit. So a method
can be judged by the iterations it saves for the score it gets. Between
the shortest and longest baseline this is an interpolation, and doesn't
depend on the limit being right.

### The naive methods

**The naive methods** are run as MATSim would: 5%, 10% and 15% innovation,
and 30% annealed linearly to 0, for 500 iterations on Open Kelheim, the
last 100 select-only, with everyone loading the network (no best plans'
load), 3 seeds:

```{image} ../_static/showcase/adaptive_naive_scores_light.svg
:class: only-light
:alt: Mean executed score over iterations for the naive methods, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_naive_scores_dark.svg
:class: only-dark
:alt: Mean executed score over iterations for the naive methods, against the baseline's limit
```

```{image} ../_static/showcase/adaptive_naive_final_light.svg
:class: only-light
:alt: Final score, car share, trip duration and trip distance of each naive method against the baseline's limit
```
```{image} ../_static/showcase/adaptive_naive_final_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and trip distance of each naive method against the baseline's limit
```

The more innovation the better, up to 15%: 5% ends at 72.47, 10% at
72.70, 15% at 72.88, about level with the 500-iteration baseline (72.91).
30% annealed to 0 (72.89) is close to the baseline itself, which anneals
from 26%.

### The saving

Each run is placed on the baseline's curve: the iterations the baseline
needs for the run's final score, against the iterations the run took. On
Open Kelheim:

```{image} ../_static/showcase/adaptive_efficiency_kelheim25pct_light.svg
:class: only-light
:alt: Final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```
```{image} ../_static/showcase/adaptive_efficiency_kelheim25pct_dark.svg
:class: only-dark
:alt: Final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```

| Run | Iterations | Score below the limit | The baseline needs | Iterations saved |
|---|---|---|---|---|
| 30% annealed to 0 (best naive) | 500 | 1.30 | 575 | 13% |
| 15% innovation | 500 | 1.32 | 559 | 11% |
| 10% innovation | 500 | 1.49 | 370 | none |
| 5% innovation | 500 | 1.72 | 249 | none |
| **Adaptive per kind** | **235** (218-255) | **1.29** | **601** | **61%** |
| **Adaptive share** | **251** (219-279) | **1.30** | **578** | **57%** |
| Adaptive per kind, z test | 541 (145-1,235) | 1.93 | 192 | none |

Mean of 3 seeds. The baseline's needs are interpolated between its 250-
and 2,000-iteration runs, so they don't depend on the limit.

### The grid

The same comparison on MobSlim's multimodal grid (`grids.scenario`): 3,000
agents choosing car, pt or walk on a small, uncongested network,
with MATSim's usual strategies and weights (4% innovation). The baseline
is annealed over 500 to 8,000 iterations; the naive methods run for 1,000
without the best plans' load; 3 seeds each.

* **The baseline converges very slowly**: from 134.85 at 500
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
| **Adaptive per kind** | **252** (222-280) | **1.06** | **5,285** | **95%** |
| **Adaptive share** | **477** (312-638) | **0.99** | **6,709** | **93%** |
| Adaptive per kind, z test | 119 (107-131) | 1.40 | 1,930 | 94% |
| Adaptive share, z test | 75 (39-102) | 1.95 | 640 | 88% |

Mean of 3 seeds. The z test's runs ended select-only under the first rule
(the noise back to its value at the stop).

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
measured (on the grid, by iteration 12).

Once the gain has been no more than the noise, with the noise no longer
falling, for one plan change per agent, innovation stops; select-only
iterations follow for one more plan change per agent, or until the score
and the noise have both settled ([stopping](#stopping)).

```python
from mobslim.replanning.adaptive import AdaptiveShare, AdaptiveShareParams

policy = AdaptiveShare(strategies, AdaptiveShareParams(max_iterations=1500))  # per_kind=False: one share
Controller(scenario, strategies=policy, listeners=[policy],
           mobsim=HermesSim(weights=best_plan_weights),
           params=ControllerParams(iterations=1500)).run()
```

```{image} ../_static/showcase/adaptive_share_light.svg
:class: only-light
:alt: Share of agents innovating over the first 200 iterations: each seed of Adaptive share, the best naive method and the baseline annealed over 500
```
```{image} ../_static/showcase/adaptive_share_dark.svg
:class: only-dark
:alt: Share of agents innovating over the first 200 iterations: each seed of Adaptive share, the best naive method and the baseline annealed over 500
```

On Open Kelheim, Adaptive share innovates at its cap, 50%, all the way:
the gain leads the noise until iterations 79-99, and innovation stops at
96-153 (3 seeds).

**Is the rule what saves?** Not on its own. In earlier runs (recorded in
`PROGRESS.md`) a share fixed at 50%, with the same stops, ended level with
Adaptive share. The stops find where to end; the rule's part is a high,
safe rate without anything to tune, and, per kind, where to spend it. A
rule consistent with the stop, the part of the gain that isn't noise
(`(gain - margin) / gain`, at least 10%), took 2-3 times as many
iterations: early on the noise leads, so the share sits at its floor, and
stays low.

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
below 0 within 10 iterations and stays there (earlier runs). Two effects
push it down, neither of them about innovation:

* Losers that ChangeExpBeta re-runs are mostly worse plans, and score
  below the best they lost to.
* Winners score below their first score on average. Scores are
  heavy-tailed, and one bad draw pulls a winner's mean down. The agent
  then stops running it, so the bad draw is never averaged out.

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
|score change| of re-run plans, the obvious noise measure, is far bigger:
it is not in the gain's terms (not floored, not averaged over later runs).

```{image} ../_static/showcase/adaptive_gain_noise_light.svg
:class: only-light
:alt: Each seed of Adaptive share over its iterations: (a) the gain and the placebos' gain on a log scale, (b) the share innovating and the churn rate, with each seed's innovation stop marked
```
```{image} ../_static/showcase/adaptive_gain_noise_dark.svg
:class: only-dark
:alt: Each seed of Adaptive share over its iterations: (a) the gain and the placebos' gain on a log scale, (b) the share innovating and the churn rate, with each seed's innovation stop marked
```

* **The gain falls 27- to 70-fold while innovating** on Open Kelheim
  (0.035-0.057 at iteration 2 to 0.0008-0.0013 at the stop), and the noise
  with it; the gain leads until iterations 79-99.
* **While innovating, the churn rate is the share**: nearly every plan
  change is an innovation.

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
  `stop_test="z"`). But it stops when it *can't tell* the gain from the
  noise, not when the gain is shown to be small, so wherever the standard
  errors are large it stops too early: on Open Kelheim at iterations
  13-25, with the gain still 2.5-5 times the noise; on the grid, with one
  share, at 75 iterations, 1.95 below the limit. Comparing the means is
  the default.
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
  stopped within a few iterations.

**Select-only stops** at the first of:

* **One plan change per agent** since innovation stopped: the churn rate
  summed, as for the innovation stop. With only ChangeExpBeta switching
  (about 1% of agents an iteration), about 120 iterations.
* **The score and the noise both settled**: over the last half plan
  change per agent, the mean executed score of the window's second half
  is no higher than its first, and the placebos' gain no lower, each give
  or take its standard error (from the iteration-to-iteration spread, so a
  steady trend isn't taken for noise).
* **The iteration cap** (`max_iterations`; the last 10% are kept for
  select-only, so innovation stops by then at the latest).

The reason is recorded (`stop_reason`: `churn`, `settled` or `cap`).
Select-only, the placebos measure settling as well as noise: agents settle
on their best plans, the network on them, and re-run best plans keep
scoring higher.

* **Why both?** Either alone ends too early. Replayed on the saved runs,
  the noise test alone ended Open Berlin 31-43 iterations after the stop,
  0.2-0.3 below the score select-only went on to reach. A jam can't end
  select-only either: it lowers the score, but the noise with it, so the
  noise hasn't settled.
* **Why not wait for the noise to return to its value at the stop?** That
  was the first rule. Stopping innovation shifts the traffic, so the noise
  jumps and often never comes back: runs sat in select-only for up to
  1,500 iterations with flat scores.

```{image} ../_static/showcase/adaptive_stopping_light.svg
:class: only-light
:alt: Each seed of Adaptive share either side of its innovation stop: (a) the placebos' gain as a multiple of its value at the stop, on a log scale, (b) the mean executed score, with each run's end marked
```
```{image} ../_static/showcase/adaptive_stopping_dark.svg
:class: only-dark
:alt: Each seed of Adaptive share either side of its innovation stop: (a) the placebos' gain as a multiple of its value at the stop, on a log scale, (b) the mean executed score, with each run's end marked
```

* **When innovation stops, the placebos' gain jumps** to 2.3-2.8 times
  its value: everyone returns to their best plans, and cars return to the
  roads. The score jumps with it, from 66-67 to about 72.9.
* **Select-only ends 121-125 iterations later**, after one plan change
  per agent. The score has levelled off within about 50 iterations of the
  stop; the noise is still falling, so they haven't both settled.
* **The noise never comes back** to its value at the stop: 1.3-1.7 times
  it after 300 iterations, drifting to 1.8-3.2 times by the cap of 1,500,
  in the same runs carried on.
* **Alternatives tried in earlier runs** (recorded in `PROGRESS.md`) were
  worse: a fixed wait with the gain no bigger than the noise stopped
  innovation later for the same score; a fixed 100 select-only iterations
  ended later than needed; waiting for the placebos' gain to stop falling
  waited for settling to end entirely; sending everyone back to their best
  plan at once returned cars on routes made for emptier roads; and best
  plans, not ChangeExpBeta, for everyone not innovating drove gain and
  noise to 0 (a best plan's stored score is its luckiest draw).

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
  for one plan change per agent, then select-only as Adaptive share.

```{image} ../_static/showcase/adaptive_kind_detail_light.svg
:class: only-light
:alt: Adaptive per kind by kind (reroute, time, mode) until innovation stops: (a) each kind's gain, its own and shrunk, with the pooled gain and the placebos' gain, on a log scale; (b) each kind's share of agents innovating; (c) the share of each kind's new plans that beat the agent's best
```
```{image} ../_static/showcase/adaptive_kind_detail_dark.svg
:class: only-dark
:alt: Adaptive per kind by kind (reroute, time, mode) until innovation stops: (a) each kind's gain, its own and shrunk, with the pooled gain and the placebos' gain, on a log scale; (b) each kind's share of agents innovating; (c) the share of each kind's new plans that beat the agent's best
```

On Open Kelheim, while innovating, mode and activity times get about 20%
and 18% of agents on average and reroute 12-13% (at most 17%, falling to 0
near the stop). New routes beat the agent's best most often, but rarely:
3-4% of them, new times and modes 1-2%.

**The weighting matters** (earlier code). Without it
(`share_j = r_j / (1 + Σ r_k)`), three kinds that gain alike innovate as
one with three times the gain. The share ran to 90-99%, the churn rate
with it, so the gain's memory fell to about an iteration. And with almost
nobody re-running their best plan, the placebos starved.

## Loading the network as the best plans would

While innovating, agents keep car plans but run fewer of them: an agent
who tries a new plan keeps running it for a while before ChangeExpBeta
takes them back to their best. So car plans are scored on roads with
fewer cars than the best plans would put there. When innovation stops,
everyone returns to their car plans, roads fill, and trips lengthen.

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

In earlier runs (recorded in `PROGRESS.md`) the load brought every naive
method and the baseline closer to the limit, the high innovation rates
most, though the car share still ended short: the load matches the number
of drivers, not where and when they travel. It has not yet been measured
on Open Kelheim.

**What to count.** The weights could balance drivers and riders (*unit*),
their routed kilometres (*distance*), or their routed travel time
(*duration*). Counting people is simplest, and did best in earlier runs:
kilometres and minutes give more weight to the long trips of the best
plans, which drivers who are innovating often don't make yet. Unit is the
default (`best_plan_weights(scenario, rule="unit")`).

## Run time

Per iteration while innovating, on Open Kelheim 25% (iterations 50-149,
four runs at once on a 32-thread desktop):

| | Baseline (26% → 0 over 500) | Adaptive share (50%) |
|---|---|---|
| Mobsim (HermesSim) | 4.1 s | 4.0 s |
| Replanning | 2.4 s | 2.6 s |
| Scoring and the rest | 1.9 s | 1.9 s |
| **Iteration** | **8.3 s** | **8.5 s** |

* **Measuring the gain costs little**: tracking every remembered plan
  and the placebos takes a few ms per iteration. Replanning time follows
  the share innovating, whatever sets it; select-only iterations take
  about 4.3 s.
* **The best plans' load costs little**: each plan's road km and pt trips
  are computed once, when the plan is made.
* **Net**: an adaptive run (235-251 iterations) takes about 20 minutes,
  the 500-iteration naive runs about 45 minutes, the 1,000-iteration
  baseline about 2 hours; each needs about 5 GB of memory.

## Limitations and next steps

* **The limit is an extrapolation.** On Open Kelheim, from four lengths
  that still climb (adding 2,000 iterations moved it from 73.84 to
  74.20); on the grids, a long one. Trip durations have no limit: they are measured
  against the longest runs. Savings measured on the baseline's curve
  within its range don't depend on the limit.
* **Adaptive innovation needs measurable noise.** Where a re-run barely
  changes its score, the noise is close to 0: the share sits at its cap
  and innovation may never stop. A brake for nearly deterministic
  scenarios (say, stopping once the gain is a small part of what it was
  early on) is not yet designed.
* **The car share may end short**: cars are still returning when
  select-only ends. The load gets the number of drivers right but not
  where they travel, and select-only can't repair stale car plans.
  Rerouting stored plans before they are selected again may close the gap.
* **Innovation stops too early under congestion.** <a id="stopping-under-congestion"></a>
  On the congested grid every adaptive variant stops at iterations 14-26:
  at a share of 37-50%, innovators' plans interfere and the measured gain
  drops under the noise, though a 10-15% rate goes on to gain far more.
  On Open Kelheim the z test stops at 13-25 for the same reason. A better
  innovation stop is next.
* **A gridlock can stop innovation.** A gridlocked iteration (on a
  whole-second clock with a long stuck time) collapses the gain and the
  noise, and innovation can stop on it. Sioux Falls, with its config's
  3,600 s stuck time, gridlocks this way (as MATSim's QSim does); it is
  kept as a stress test for heavily gridlocked scenarios, not as a
  benchmark. Select-only can't end on a jam alone (it lowers the noise
  too). Every run warns when over 1% of the selected plans (those run
  again, not innovations) are **unfinished** when the simulation ends,
  and records both shares (`unfinished_selected_share`,
  `unfinished_innovating_share`).
* **One mobsim in the runs**: QSim, AgentSim, PSim and HermesSim all take
  weights (DSim raises an error if given them).
* **Choosing who innovates doesn't help yet.** Per agent and kind:
  each kind's share spent on the agents whose own innovations of that
  kind gained most (aged like the pooled gain, shrunk towards the kind's
  mean across agents, drawn by Thompson sampling), with the gain and the
  placebos measured on a random tenth of agents who innovate at random.
  In earlier runs it ended level with Adaptive per kind, but the agents it
  picks beat their best no more often than random agents. Measured on
  everyone instead, the placebos starve: the agents left re-running their
  best plans are the settled ones, and the share stays at 60-80%.
* **Earlier forms of the gain** (judged on a new plan's first score; on its
  second score, signed, with a trend correction) and of targeting (per
  agent with the earlier gains; per kind by Thompson sampling) are
  recorded in `PROGRESS.md`. They needed 1,000 iterations or more, or
  stopped too early.

## Reproduce it

```
uv run python showcase/open_kelheim.py 25pct
uv run python -m experiments.adaptive_innovation.run batch kelheim25pct settled_kelheim25pct
uv run python -m experiments.adaptive_innovation.run batch baselines_nw_griduncongested naive_nw_griduncongested adopted_griduncongested ztest_griduncongested control_griduncongested settled_griduncongested
uv run python -m experiments.adaptive_innovation.run batch baselines_nw_gridcongested naive_nw_gridcongested adopted_gridcongested ztest_gridcongested control_gridcongested highcap_gridcongested settled_gridcongested
uv run python -m experiments.adaptive_innovation.run batch berlin1pct highcap_berlin1pct settled_berlin1pct --seeds 1
uv run python -m experiments.adaptive_innovation.analysis report
uv run python -m experiments.adaptive_innovation.plots
```

`showcase/open_kelheim.py` downloads Open Kelheim's inputs and prepares
its config and network; `showcase/open_berlin.py` does the same for Open
Berlin. The runs use each config's mobsim settings (capacity factors,
stuck time, end time). Open Kelheim's 38 runs take about 50 run-hours,
four at a time on a 32-thread desktop (each needs about 5 GB); the grid's
take minutes each. Run ids:

* `baseline_L350_nw` to `baseline_L2100_nw`: the baseline annealed over
  250 to 2,000 iterations, as MATSim would run it (`_nw`: everyone
  loading the network).
* `fixed5_L500_nw`, `fixed10_L500_nw`, `fixed15_L500_nw` and
  `anneal0_L500_nw`: the naive methods (`_L1000` on the grids).
* `share-ratio-churnclock-cap50-settled_L1500` and
  `kind-ratio-churnclock-cap50-settled_L1500`: Adaptive share and Adaptive
  per kind, the share at most a half, capped at 1,500 iterations. They
  stop by themselves. Without `-settled`, select-only ends under the first
  rule (the noise back to its value at the stop); otherwise the runs are
  identical. `kind-ratio-churnclock-ztest-cap50_L1500`: with the z
  test. On the grids, `share-fixed50-churnclock-ztest_L1500` and
  `share-fixed60-churnclock-ztest_L1500` fix the share at 50% and 60%
  (`control`).
* `_kelheim25pct`, `_griduncongested`, `_gridcongested`, `_berlin1pct`:
  the scenario.
* Other variants, and runs of earlier code, are recorded in
  `PROGRESS.md`.
* `_s1` to `_s3`: the seeds.
