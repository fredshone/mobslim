# Adaptive innovation

MATSim replans with a small, fixed, random share of agents trying something
new each iteration (a route, activity times or a mode) while the rest pick
one of the plans they remember. It works, but it is slow: Sioux Falls is
usually run for thousands of iterations. This page asks how few iterations
can get close to where those runs are heading.

* **The baseline heads for a limit, slowly.** MATSim's strategies, run as
  MATSim would, with innovation annealed from 4% to 0 over 500 to 8,000
  iterations: on Sioux Falls the score approaches **20.29 ± 0.01**, each
  doubling of the length closing about a third of the remaining gap. Every
  run on this page is measured against its scenario's limit.
* **Adaptive per kind gets within 0.20 of the limit in about 109
  iterations**, and stops by itself. The baseline needs about 1,840
  iterations for that score: **94% fewer iterations**. MATSim's way, a
  fixed rate for 1,000 iterations, at best (5% innovation) gets within
  0.30; the baseline needs only 960 iterations for that.
* **It sets its own rate, and decides when to stop.** The share of agents
  innovating is the gain from innovating as a fraction of the gain plus the
  scoring noise, at most a half. Both are measured the same way: the gain
  on every new plan, the noise on *placebos* (re-runs of agents' best
  plans, treated as if they were new). Innovation stops once the gain is no
  longer significantly above the noise, and the noise no longer falling,
  for one plan change per agent. Select-only then runs until the noise is
  no longer significantly above where it was.
* **One share, or a share per kind of innovation.** Adaptive share sets one
  share for all innovation: 0.24 below the limit in about 118 iterations
  (91% saved). Adaptive per kind, the default, sets one per kind (reroute,
  activity times, mode), each kind's gain pulled towards the pooled gain.
  It gets closer, in fewer iterations: activity-time changes pay most and
  get the largest share.
* **The adaptive methods load the network as the agents' best plans
  would**; the baseline and the naive methods don't, as MATSim wouldn't.
  That is part of the saving: against the baseline with the best plans'
  load, Adaptive per kind saves 90%.
  [See below](#loading-the-network-as-the-best-plans-would).
* **The price is the car share**: 3.0-3.6 points short of the limit when
  the run stops. The naive methods get it right, but their trips are 21-58%
  longer than the 8,000-iteration runs' (the adaptive methods': 7% shorter).
* **On a small multimodal grid** (3,000 agents, little congestion)
  Adaptive per kind saves as much (94%), but there high fixed rates do well
  and end closer to the limit, and with one share the stop comes too early
  ([below](#another-scenario-a-multimodal-grid)). Open Berlin is under way.

## The baseline and its limit

**The baseline** is MATSim's Sioux Falls 2014 config (84,110 agents;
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

Every run below is measured against these limits: its final state (the
mean of its last 10 iterations, all after innovation stopped) less the
limit, for the score, the mode shares and trip distance. Trip durations,
which have no limit, are measured against the 8,000-iteration runs, the
closest there is.

**The baseline's curve.** The fit also says how many iterations the
baseline needs to reach any score: `N = 1000 (gap / 0.27)^(-1/0.54)`,
plus the 100 select-only iterations, for a score `gap` below the limit. So
a method can be judged by the iterations it saves for the score it gets.

## The naive methods

**The naive methods** are run as MATSim would: 5%, 10% and 15% innovation,
and 30% annealed linearly to 0, for 1,000 iterations, the last 100
select-only, with everyone loading the network (no best plans' load), 3
seeds.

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

## Results

The best naive method, 5% innovation for 1,000 iterations as MATSim would
run it, against
[Adaptive share](#adaptive-innovation-how-it-works) and
[Adaptive per kind](#a-share-per-kind-of-innovation), which stop by
themselves, placed on the baseline's curve:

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
| **Adaptive share** | **118** (114-123) | **0.240** | **1,360** | **91%** |
| **Adaptive per kind** | **109** (97-117) | **0.202** | **1,840** | **94%** |

Mean of 3 seeds. Below 600 iterations (the shortest baseline) the curve
is extrapolated (dotted in the figure).

```{image} ../_static/showcase/adaptive_results_final_light.svg
:class: only-light
:alt: Final score, car share, trip duration and trip distance of the best naive method, Adaptive share and Adaptive per kind, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_results_final_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and trip distance of the best naive method, Adaptive share and Adaptive per kind, against the baseline's limit
```

```{image} ../_static/showcase/adaptive_results_iterations_light.svg
:class: only-light
:alt: Score, car share, trip duration and trip distance over iterations for the best naive method, Adaptive share and Adaptive per kind, against the baseline's limit
```
```{image} ../_static/showcase/adaptive_results_iterations_dark.svg
:class: only-dark
:alt: Score, car share, trip duration and trip distance over iterations for the best naive method, Adaptive share and Adaptive per kind, against the baseline's limit
```

| Run | Iterations | Score | Car share (points) | Trip duration | Car trip duration | Trip distance |
|---|---|---|---|---|---|---|
| 5% innovation (best naive) | 1,000 | -0.295 | -0.4 | +21% | +37% | -0.1% |
| **Adaptive share** | **118** | **-0.240** | -3.6 | -7% | -33% | -0.3% |
| **Adaptive per kind** | **109** | **-0.202** | -3.0 | -7% | -31% | -0.6% |

Score and car share: differences from the baseline's limit; trip
durations: relative to the 8,000-iteration runs; distance: relative to its
limit. Mean of 3 seeds.

* **Adaptive per kind beats the best naive method in a tenth of the
  iterations**: 0.202 below the limit in 109 iterations, against 0.295 in
  1,000. The baseline needs 1,840 iterations to match it (94% saved), and
  only 960 to match 5% innovation, which takes 4% more.
* **Per kind is ahead of one share**: closer to the limit (0.202 against
  0.240) in fewer iterations (109 against 118), and its seeds agree closely
  (0.201-0.203, against 0.228-0.259). It spends more of its innovation on
  activity times, which pay most ([below](#a-share-per-kind-of-innovation)).
* **Part of the saving is the load.** The adaptive methods load the
  network as the best plans would; the baseline, as MATSim, doesn't. With
  the best plans' load, the baseline needs about 1,150 iterations for
  Adaptive per kind's score: 90% saved (Adaptive share: 88%)
  ([below](#loading-the-network-as-the-best-plans-would)).
* **Their trips are shorter than the 8,000-iteration runs'**: 7%, car
  trips 31-33%, against 21% and 37% longer for 5% innovation, which ends
  with cars back on roads its car plans weren't scored on.
* **The car share is short**: cars are still returning when the adaptive
  methods stop, 3.0 (per kind) and 3.6 points (one share) short. 5%
  innovation gets it about right (0.4 short).

## Another scenario: a multimodal grid

The same comparison on MobSlim's multimodal grid (`grids.scenario`): 3,000
agents choosing car, pt or walk on a small, lightly congested network,
with Sioux Falls's strategies and weights (4% innovation). The baseline is
annealed over 500 to 8,000 iterations; the naive methods run for 1,000
without the best plans' load; 3 seeds each.

```{image} ../_static/showcase/adaptive_efficiency_grid_light.svg
:class: only-light
:alt: On the grid, final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```
```{image} ../_static/showcase/adaptive_efficiency_grid_dark.svg
:class: only-dark
:alt: On the grid, final score against the iterations each run took, on a log axis: the baseline's lengths with the fitted curve and its limit, and the best naive method, Adaptive share and Adaptive per kind as points
```

| Run | Iterations | Score below the limit | The baseline needs | Iterations saved |
|---|---|---|---|---|
| 30% annealed to 0 (best naive) | 1,000 | 1.00 | 6,500 | 85% |
| 15% innovation | 1,000 | 1.02 | 6,000 | 83% |
| 10% innovation | 1,000 | 1.10 | 4,590 | 78% |
| 5% innovation | 1,000 | 1.34 | 2,250 | 56% |
| **Adaptive per kind** | **119** (107-131) | **1.40** | **1,930** | **94%** |
| Adaptive share | 75 (39-102) | 1.95 | 640 | 88% |
| Adaptive per kind, comparing the means | 163 (128-194) | 1.30 | 2,520 | 94% |
| Adaptive share, comparing the means | 401 (251-591) | 1.09 | 4,700 | 91% |

Mean of 3 seeds.

* **The baseline converges even more slowly**: from 134.85 at 500
  iterations to 135.86 at 8,000. Its fit, `136.82 - 1.65 (N/1000)^-0.27`,
  closes only a sixth of the gap per doubling, so the limit, 136.82 ±
  0.04, is a long extrapolation, and every run ends 1 or more below it.
  The mode shares settle at once (car 69.8%).
* **Here the high rates win**: every naive method beats the baseline over
  its own length, and 30% annealed to 0 ends closest. On a lightly
  congested network agents' plans hardly interfere: more innovation finds
  more of the many small improvements, at little cost.
* **Adaptive per kind saves as much as on Sioux Falls** (94%), but stops
  further from the limit than the best naive method (1.40 below, against
  1.00). It stops when the gain per innovation is no longer significantly
  above the noise, while many small improvements remain. Its trips are
  within 4% of the 8,000-iteration runs', its car share within 0.1 point.
* **With one share, the z test stops too early.** Re-runs score nearly
  alike here, so the share sits at its cap all along (the runs are
  identical to a share fixed at 50%). On 3,000 agents the standard error is
  2-3 times the noise itself, so the margin is wide: innovation stops
  while the gain is still several times the noise, select-only ends within
  2 iterations, and the run ends 1.95 below the limit, 3.3 points short of
  cars. Comparing the means ends 1.09 below, but takes 401 iterations. Per
  kind, the two tests are close (1.40 in 119 iterations; 1.30 in 163).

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
measured (on the grid below, by iteration 12). On Sioux Falls the
uncapped share was 50-65%, so the cap changes little there. Once the gain has been no longer significantly above the noise, with
the noise no longer falling, for one plan change per agent, innovation
stops; select-only iterations follow until the noise is no longer
significantly above where it was when innovation stopped
([stopping](#stopping)).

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
(iterations 2-14), then the cap, 50%, until it stops: the gain is then
1.1-1.3 times the noise, an uncapped share of 53-57%. Its last innovating
iterations are 37-48; it then runs select-only until iterations 113-122.

**Is the rule what saves?** Not on its own. Adaptive share spends most of
its run at the cap, and a share fixed at 50% with the same stops ends
level with it: 0.234 below the limit in 125 iterations (91% saved). Fixed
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
  then stays at about 1.1-1.5 times the noise, so the share is at its cap.
* **For the first 12-13 iterations the noise leads**: the placebos' gain is
  above the gain, but falling as fast, as the network settles. The gain
  then leads, until it is no longer significantly above the noise. The
  last innovating iterations are 37-48.
* **While innovating, the churn rate is the share**: nearly every plan change
  is an innovation.

### Stopping

**Innovation stops** once the gain has been no longer significantly above
the placebos' gain, with the placebos' gain no longer falling, for one
plan change per agent. From then on, nothing is learned that couldn't have
come from noise. The share drops straight to 0: select-only.

* **Significantly above**: the gain and the placebos' gain are weighted
  means over thousands of tracked plans, and their weights give each a
  standard error. The gain is significantly above the noise while it is
  more than the noise plus 1.645 standard errors of their difference (one
  sided, 5%). Comparing the means alone, innovation goes on while the gain
  is above the noise by chance. Per kind, it stops innovating at the same
  iterations (56-68), but select-only ends later (runs of 103-127
  iterations, not 97-117), for the same score (0.201 below the limit). One
  share stops later (48-54, not 37-48) and ends 0.223 below in 140
  iterations: a little closer, later. On a small population the standard
  errors are large, and the z test can stop too early
  ([the grid](#another-scenario-a-multimodal-grid)).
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

**Select-only stops** once the placebos' gain is no longer significantly
above its value when innovation stopped (1.645 of its standard errors).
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
* **It is within its standard error of the floor 67-76 iterations
  later** (per kind: 40-49), at 1.12-1.19 times it, by when the score has
  levelled off. Waiting for it to be back at the floor exactly makes the
  end fragile: with earlier code, a share fixed at 60% never got there in
  two of three seeds, and ran to the cap.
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
  plan's gain is about 2.5-2.7 times a new route's or a new mode's. Time
  gets 19-31% of agents, reroute and mode 7-15% each.
* **New routes win most often**: 23-30% of them still beat the agent's
  best when innovation stops, new times 15-20%, new modes 3-4%.
* **Shrinking barely moves the kinds' gains** (by 1-2%): they differ by
  more than the noise, so each keeps its own. No kind's share reaches 0
  before the pooled gain stops innovation.
* **It ends ahead of Adaptive share**: it innovates longer (last
  innovating iterations 56-68), but settles sooner in select-only, and the
  runs end at iterations 96-116, 0.202 below the limit (one share: 0.240,
  in 118 iterations).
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
* **Adaptive per kind stops 0.20 below the limit** (one share: 0.24).
  That matches the baseline over about 1,800 iterations; 10% innovation
  over 1,000 with the best plans' load gets closer (0.14 below).
  Its stop says "no gain beyond the noise", not "as good as it gets". It
  doesn't yet weigh what more iterations would buy against what they cost:
  on the grid, where many small gains remain, it stops far from the limit.
* **The stop test needs measurable noise.** The z test's margin grows with
  the standard errors: on 3,000 agents it stopped one share too early. And
  where re-runs hardly change their scores, the noise is no floor at all.
* **The car share ends short**: cars are still returning when select-only
  ends. The load gets the number of drivers right but not where they
  travel, and select-only can't repair stale car plans. Rerouting stored
  plans before they are selected again may close the gap.
* **Two scenarios, one mobsim in the runs** (Open Berlin under way):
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
uv run python -m experiments.adaptive_innovation.run batch baselines_nw baselines naive naive_nw load adopted meantest control excess_ztest
uv run python -m experiments.adaptive_innovation.run batch baselines_nw_grid naive_nw_grid adopted_grid meantest_grid control_grid
uv run python -m experiments.adaptive_innovation.analysis report
uv run python -m experiments.adaptive_innovation.plots
```

`MOBSLIM_SIOUXFALLS` must point at MATSim's
`examples/scenarios/siouxfalls-2014`. Sioux Falls's 84 runs take about 30
run-hours: about 12 hours on a 32-thread desktop, 8 at a time (each needs
about 1 GB of memory). The grid's take minutes each. Run ids:

* `baseline_L600_nw` to `baseline_L8100_nw`: the baseline annealed over
  500 to 8,000 iterations, as MATSim would run it. `baseline_L1100` to
  `baseline_L8100`: the same with the best plans' load.
* `fixed5_L1000`, `fixed10_L1000`, `fixed15_L1000` and `anneal0_L1000`:
  the naive methods. `_nw` is without the load. `_lunit`, `_ldistance` and
  `_lduration` are the load's rules, unit being the default.
* `share-ratio-churnclock-ztest-cap50_L1500` and
  `kind-ratio-churnclock-ztest-cap50_L1500`: Adaptive share and Adaptive
  per kind, the share at most a half, capped at 1,500 iterations (group
  `adopted`). They stop by themselves. `share-ratio-churnclock-cap50_L1500`
  and `kind-ratio-churnclock-cap50_L1500`: comparing the means, without the
  z test (`meantest`). `share-fixed50-churnclock-ztest_L1500` and
  `share-fixed60-churnclock-ztest_L1500`: the share fixed at 50% and 60%
  (`control`). `share-excess10-churnclock-hold-ztest-cap50_L1500` and
  `kind-excess10-churnclock-hold-ztest-cap50_L1500`: the share
  `(gain - margin) / gain` (`excess_ztest`). Ids without `cap50` are
  uncapped (earlier runs).
* `_grid`: the same run on the grid (groups with `_grid`); `_berlin1pct`
  and `_berlin10pct` on Open Berlin (groups `berlin1pct`, `berlin10pct`;
  the scenario is prepared by `showcase/open_berlin.py`).
* Other variants, and runs of earlier code (`aged-*`, whose code is in git
  stash `adaptive-innovation snapshot before refactor (2026-12-11)`), are
  recorded in `PROGRESS.md`.
* `_s1` to `_s3`: the seeds.
