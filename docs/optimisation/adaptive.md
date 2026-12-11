# Adaptive innovation

MATSim replans with a small, fixed, random share of agents trying something
new each iteration (a route, activity times or a mode) while the rest pick
one of the plans they remember. It works, but it is slow: Sioux Falls is
usually run for thousands of iterations. This page asks how few iterations
can get close to where those runs are heading.

* **The baseline heads for a limit, slowly.** MATSim's strategies, run as
  MATSim would, with innovation annealed from 4% to 0 over 500 to 8,000
  iterations: the score approaches **20.28 ± 0.01**, each doubling of the
  length closing about a third of the remaining gap. Every run on this page
  is measured against it.
* **Adaptive per kind gets within 0.19 of the limit in about 97
  iterations**, and stops by itself. The baseline needs about 1,840
  iterations for that score: **95% fewer iterations**. MATSim's way, a
  fixed rate for 1,000 iterations, at best (5% innovation) gets within
  0.29; the baseline needs only 930 iterations for that.
* **It sets its own rate, and decides when to stop.** The share of agents
  innovating is the gain from innovating as a fraction of the gain plus the
  scoring noise. Both are measured the same way: the gain on every new
  plan, the noise on *placebos* (re-runs of agents' best plans, treated as
  if they were new). Innovation stops once the gain is no longer
  significantly above the noise, and the noise no longer falling, for one
  plan change per agent. Select-only then runs until the noise is no longer
  significantly above where it was.
* **One share, or a share per kind of innovation.** Adaptive share sets one
  share for all innovation: 0.22 below the limit in about 110 iterations
  (92% saved). Adaptive per kind sets one per kind (reroute, activity
  times, mode), each kind's gain pulled towards the pooled gain. It gets
  closer, in fewer iterations: activity-time changes pay most and get the
  largest share.
* **The adaptive methods load the network as the agents' best plans
  would**; the baseline and the naive methods don't, as MATSim wouldn't.
  That is part of the saving: against the baseline with the best plans'
  load, Adaptive per kind saves 92%.
  [See below](#loading-the-network-as-the-best-plans-would).
* **The price is the car share**: 2.6-4.2 points short of the limit when
  the run stops. The naive methods get it right, but their trips are 21-59%
  longer than the 8,000-iteration runs' (Adaptive per kind's: 11% shorter).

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
| 500 | 19.907 | 0.378 | 63.1% | 23.1 min | 13.1 min |
| 1,000 | 20.023 | 0.262 | 63.8% | 23.2 min | 14.7 min |
| 2,000 | 20.113 | 0.171 | 63.2% | 23.5 min | 15.7 min |
| 4,000 | 20.168 | 0.116 | 63.1% | 23.0 min | 15.2 min |
| 8,000 | 20.202 | 0.082 | 63.2% | 22.2 min | 14.4 min |

```{image} ../_static/showcase/adaptive_baseline_convergence_light.svg
:class: only-light
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```
```{image} ../_static/showcase/adaptive_baseline_convergence_dark.svg
:class: only-dark
:alt: Final score, car share, trip duration and car trip duration against the annealing length on a log axis, with a fitted limit for the score
```

* **The score approaches a limit, slowly**: it fits
  `20.28 - 0.26 (N/1000)^-0.56` closely, so each doubling of *N* closes
  about a third of the remaining gap, and 8,000 iterations still end 0.08
  below. The limit, **20.28 ± 0.01** (bootstrap over seeds), is an
  extrapolation from five lengths, not a proof of equilibrium.
* **While innovating, there are too few cars**: the car share is about
  56% for most of the run and reaches 63% only as innovation anneals away.
  Agents keep car plans but run fewer of them, so car plans are scored on
  emptier roads ([below](#loading-the-network-as-the-best-plans-would)).
  When the cars return, car trips lengthen sharply, and in select-only the
  score falls by about 0.02 from its peak.
* **The mode shares end settled** (car 63.1-63.8%, no trend); their limit
  is the longest runs' level, car 63.2%. Trip distance settles too, at
  4.44 km.
* **Trip durations have no trend to fit**: car trips end longer from 500
  to 2,000 iterations (13.1 to 15.7 min), then shorter (14.4 min at 8,000).
  They are measured against the 8,000-iteration runs.

Every run below is measured against these limits: its final state (the
mean of its last 10 iterations) less the limit, for the score, the mode
shares and trip distance. Trip durations, which have no limit, are
measured against the 8,000-iteration runs, the closest there is.

**The baseline's curve.** The fit also says how many iterations the
baseline needs to reach any score: `N = 1000 (gap / 0.26)^(-1/0.56)`,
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

* **Lower rates end higher**: 5% innovation ends 0.285 below the limit,
  10% 0.361, 30% annealed 0.425 and 15% 0.522. All fall short of the
  baseline annealed over 1,000 iterations (0.262 below), which reaches
  5%'s score in about 930 iterations. Which rate is best had to be found
  by running them all.
* **Select-only costs them most**: the fixed rates peak within about 25
  select-only iterations (at 20.04-20.09) and then fall, the higher rates
  furthest: 5% by 0.09, 15% by 0.27. While innovating, fewer of the plans
  run are car plans than the agents keep, so car plans are scored on
  emptier roads; when innovation stops, the cars return
  ([below](#loading-the-network-as-the-best-plans-would)).
* **Trips end long**: 21% (5%) to 59% (15%) longer than the
  8,000-iteration runs', car trips 36-116%. The mode shares are right (car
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
| 5% innovation (best naive) | 1,000 | 0.285 | 930 | none: 7% more |
| **Adaptive share** | **110** (105-115) | **0.222** | **1,400** | **92%** |
| **Adaptive per kind** | **97** (95-99) | **0.188** | **1,840** | **95%** |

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
| 5% innovation (best naive) | 1,000 | -0.285 | -0.5 | +21% | +36% | -0.5% |
| **Adaptive share** | **110** | **-0.222** | -4.2 | -6% | -34% | -1.3% |
| **Adaptive per kind** | **97** | **-0.188** | -2.6 | -11% | -38% | -0.7% |

Score and car share: differences from the baseline's limit; trip
durations: relative to the 8,000-iteration runs; distance: relative to its
limit. Mean of 3 seeds.

* **Adaptive per kind beats the best naive method in a tenth of the
  iterations**: 0.188 below the limit in 97 iterations, against 0.285 in
  1,000. The baseline needs 1,840 iterations to match it (95% saved), and
  only 930 to match 5% innovation, which takes 7% more.
* **Per kind is ahead of one share**: closer to the limit (0.188 against
  0.222) in fewer iterations (97 against 110), and its seeds agree closely
  (0.187-0.190, against 0.210-0.231). It spends more of its innovation on
  activity times, which pay most ([below](#a-share-per-kind-of-innovation)).
* **Part of the saving is the load.** The adaptive methods load the
  network as the best plans would; the baseline, as MATSim, doesn't. With
  the best plans' load, the baseline needs about 1,200 iterations for
  Adaptive per kind's score: 92% saved (Adaptive share: 89%)
  ([below](#loading-the-network-as-the-best-plans-would)).
* **Their trips are shorter than the 8,000-iteration runs'**: 6-11%, car
  trips 34-38%, against 21% and 36% longer for 5% innovation, which ends
  with cars back on roads its car plans weren't scored on.
* **The car share is short**: cars are still returning when the adaptive
  methods stop, 2.6 (per kind) and 4.2 points (one share) short. 5%
  innovation gets it about right (0.5 short).

## Adaptive innovation: how it works

How many agents should innovate? Adaptive share measures, every iteration:

* **gain**: what innovating is worth: how much new plans improve on the
  agents' best plans, per innovation ([below](#the-gain));
* **noise**: what the same measure gives when nothing has changed: the
  "gain" of re-runs of the agents' best plans, measured exactly as if they
  were new plans ([the placebos](#the-noise-placebos)).

The share of agents innovating is the gain's share of the two:

```
share = gain / (gain + noise)
```

Gain equal to the noise: half innovate; a tenth of it: 9%. Runs start at
50%. Once the gain has been no longer significantly above the noise, with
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

Adaptive share innovates hard: about 40% of agents for the first 15
iterations, then 60-65%, falling to 55-60% before it stops, at
iterations 38-51. It then runs select-only until iterations 105-115.

**Is the rule what saves?** Not on its own. A share fixed at 60%, about
Adaptive share's mean, with the same stops, ends 0.194 below the limit in
150 iterations (91% saved): level with it. The stops find where to end;
the rule's part is a high, safe rate without anything to tune. A rule
consistent with the stop, the part of the gain that isn't noise
(`(gain - margin) / gain`, at least 10%), takes 2-3 times as many
iterations (307 for one share, 175 per kind; 85-89% saved): early on the
noise leads, so the share sits at its floor, and stays low.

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

* **The gain falls a thousandfold in 30 iterations**, and then stays at
  about 1-2 times the noise, so the share is 50-70%.
* **For the first 13 iterations the noise leads**: the placebos' gain is
  above the gain, but falling as fast, as the network settles. The gain
  then leads, until it is no longer significantly above the noise.
  Innovation stops at iterations 38-51.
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
  is above the noise by chance: it stops later (per kind at iterations
  51-61, not 47-51) and the runs end later (105-124 iterations, not
  95-99), for the same score (0.189 below the limit). One share ends 0.208
  below in 122 iterations, a little closer, later.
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
  noise can lead. Without this condition, innovation stopped at iteration
  5, 0.88 below the limit.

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

* **When innovation stops, the placebos' gain jumps** to 5-8 times its
  value: everyone returns to their best plans, and cars return to the
  roads.
* **It is within its standard error of the floor 54-73 iterations
  later** (at 1.13-1.16 times it), by when the score has levelled off.
  Waiting for it to be back at the floor exactly makes the end fragile: a
  share fixed at 60% never got there in two of three seeds, and ran to the
  cap.
* **Alternatives were worse**:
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
  plan's gain is about 2.4 times a new route's or a new mode's. Time gets
  20-48% of agents, reroute and mode 7-21% each.
* **New routes win most often**: 27-32% of them still beat the agent's
  best when innovation stops, new times about a fifth, new modes 4%.
* **Shrinking barely moves the kinds' gains**: they differ by more than
  the noise, so each keeps its own. No kind's share reaches 0 before the
  pooled gain stops innovation.
* **It ends ahead of Adaptive share**: innovation stops at iterations
  47-51, and the runs end at 95-99, 0.188 below the limit (one share:
  0.222, in 110 iterations).
* **The weighting matters.** Without it (`share_j = r_j / (1 + Σ r_k)`),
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
  0.52 to 0.16 below the limit, 10% from 0.36 to 0.12, 30% annealed from
  0.43 to 0.14, 5% from 0.29 to 0.15. Car trips go from 116% to 11% longer
  than the 8,000-iteration runs' with 15% innovation.
* **The car share ends about 1.4 points short** (0.5 without the
  load). The load matches the best plans' number of drivers, not where and
  when they travel. When innovation stops, the drivers who return run car
  plans routed on roads loaded by today's drivers, and select-only can't
  reroute them. The score peaks within about 60 select-only iterations,
  then falls slightly as the cars settle.
* **The baseline gains too, and converges much faster.** With the load,
  it ends closer to the limit at every length, and over 4,000 iterations
  it is closer than it gets over 8,000 without:

  | Annealed over | Below the limit, without the load | With the load |
  |---|---|---|
  | 1,000 | 0.262 | 0.202 |
  | 2,000 | 0.171 | 0.094 |
  | 4,000 | 0.116 | 0.033 |
  | 8,000 | 0.082 | 0.011 |

  With the load, its own fit (from 1,000 to 8,000) has a limit of 20.30
  ± 0.01, and each doubling halves the gap. Its trips end shorter
  (19.9 min at 8,000, car trips 11.1, against 22.2 and 14.4 without).

**What to count.** The weights could balance drivers and riders (*unit*),
their routed kilometres (*distance*), or their routed travel time
(*duration*). Counting people is simplest and best. With 10% innovation,
unit ends 0.120 below the limit, duration 0.143 and distance 0.164.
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
50-149, Sioux Falls):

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
  24-core desktop. A 1,000-iteration naive run takes 12-18 minutes, 8-12
  at a time. The baseline takes about 20 minutes annealed over 1,000 and
  80-110 over 8,000.

## Limitations and next steps

* **The limit is an extrapolation** from five lengths, not an equilibrium
  check, and the baseline approaches it slowly: 8,000 iterations still end
  0.08 below. With the best plans' load, the baseline ends 0.01 below it
  at 8,000, and its own fit's limit is 0.02 higher. Trip durations have no
  limit: they are measured against the longest runs.
* **Adaptive per kind stops 0.19 below the limit** (one share: 0.22).
  That matches the baseline over about 1,800 iterations; 10% innovation
  over 1,000 with the best plans' load gets closer (0.12 below).
  Its stop says "no gain beyond the noise", not "as good as it gets". It
  doesn't yet weigh what more iterations would buy against what they cost.
* **The car share ends short**: cars are still returning when select-only
  ends. The load gets the number of drivers right but not where they
  travel, and select-only can't repair stale car plans. Rerouting stored
  plans before they are selected again may close the gap.
* **One scenario, one mobsim in the runs**: QSim, AgentSim, PSim and
  HermesSim all take weights (DSim raises an error if given them).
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
uv run python -m experiments.adaptive_innovation.analysis report
uv run python -m experiments.adaptive_innovation.plots
```

`MOBSLIM_SIOUXFALLS` must point at MATSim's
`examples/scenarios/siouxfalls-2014`. The 84 runs take about 30 run-hours:
4-5 hours on a 24-core desktop, 8-12 at a time (each needs 1.2-2 GB of
memory). Run ids:

* `baseline_L600_nw` to `baseline_L8100_nw`: the baseline annealed over
  500 to 8,000 iterations, as MATSim would run it. `baseline_L1100` to
  `baseline_L8100`: the same with the best plans' load.
* `fixed5_L1000`, `fixed10_L1000`, `fixed15_L1000` and `anneal0_L1000`:
  the naive methods. `_nw` is without the load. `_lunit`, `_ldistance` and
  `_lduration` are the load's rules, unit being the default.
* `share-ratio-churnclock-ztest_L1500` and
  `kind-ratio-churnclock-ztest_L1500`: Adaptive share and Adaptive per
  kind, capped at 1,500 iterations (group `adopted`). They stop by
  themselves. `share-ratio-churnclock_L1500` and
  `kind-ratio-churnclock_L1500`: comparing the means, without the z test
  (`meantest`). `share-fixed60-churnclock-ztest_L1500`: the share fixed at
  60% (`control`). `share-excess10-churnclock-hold-ztest_L1500` and
  `kind-excess10-churnclock-hold-ztest_L1500`: the share
  `(gain - margin) / gain` (`excess_ztest`).
* Other variants, and runs of earlier code (`aged-*`, whose code is in git
  stash `adaptive-innovation snapshot before refactor (2026-12-11)`), are
  recorded in `PROGRESS.md`.
* `_s1` to `_s3`: the seeds.
