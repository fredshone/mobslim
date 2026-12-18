# Against MATSim: Open Berlin, Kelheim and Lausitz

Three of VSP's open MATSim models, each run twice from the same initial
plans: by **MATSim**, through the model's own Java runner, release and
configuration, untouched; and by **MobSlim**, through HermesSim on one strand
(no weaving), reading the same configuration and reproducing what the Java
code adds to it. Each side runs the whole co-evolutionary loop: replanning,
simulation and scoring, every iteration.

| Model | Agents | Iterations | MATSim |
|---|---:|---:|---|
| Open Berlin v6.4, 1% | 52,263 | 500 | `matsim-berlin` v6.4, MATSim 2025.0-PR3653 |
| Open Kelheim v3.1.1, 25% | 44,392 | 1,000 | `matsim-kelheim` v3.1.1, MATSim 2025.0-PR3328 |
| Open Lausitz v2024.2, 1% | 11,733 | 500 | `matsim-lausitz` v2024.2, MATSim 2025.0-PR3515 |

MobSlim runs each model twice: **on MATSim's schedule** (its strategies and
weights per subpopulation, its replanning annealer, innovation off after
the same iteration, the same number of iterations), and with **adaptive
innovation** ([Adaptive innovation](adaptive.md): the persons' innovation
share set from the run itself, and the run ending when the policy has
settled).

```{include} ../_generated/openmodels_machine.md
```

## Headline

```{include} ../_generated/openmodels_headline.md
```

*Wall clock* is the whole process, from start-up to the last output, as
`/usr/bin/time` measures it; *final score* is the mean executed score of
every agent in the last iteration (MATSim's from its experienced plans).
The runs took turns on the machine; an iteration slowed by other work is
flagged in the tables per model (see [Method](#method)).

## Correctness

Same plans, same day: at **iteration 0** both sides execute the initial
plans, routed by each, so their scores can be compared agent by agent. The
**last day** compares MATSim's last iteration with MobSlim's on MATSim's
schedule: the persons' trips per mode and their door-to-door times, and
the number of vehicles on every road link.

```{include} ../_generated/openmodels_correctness.md
```

```{image} ../_static/showcase/openmodels_links_light.svg
:class: only-light
:alt: Vehicles per road link on the last day, MATSim against MobSlim, per model
```
```{image} ../_static/showcase/openmodels_links_dark.svg
:class: only-dark
:alt: Vehicles per road link on the last day, MATSim against MobSlim, per model
```

Both against reality: Open Berlin and Open Lausitz ship hourly traffic
counts (Kelheim's run has none). Each side's vehicles entering a counted
link, every vehicle as MATSim's counts module counts them, scaled to the
full population:

```{include} ../_generated/openmodels_counts.md
```

```{image} ../_static/showcase/openmodels_counts_light.svg
:class: only-light
:alt: Daily vehicles per count station, observed against MATSim and MobSlim
```
```{image} ../_static/showcase/openmodels_counts_dark.svg
:class: only-dark
:alt: Daily vehicles per count station, observed against MATSim and MobSlim
```

What it took to get here, each found by comparing iteration 0 agent by
agent and fixed in MobSlim (none of it is tuned to these models):

* **Kinematic waves' inflow capacity is not scaled by the sample.**
  MATSim's `QueueWithBuffer` takes a link's inflow capacity from the
  fundamental diagram at full scale; MobSlim had scaled it by the flow
  capacity factor, which at 1% let one car into a lane every four minutes.
  On Open Berlin that left half as many agents stuck again as MATSim
  (7.1% of agents against 3.7%) and the mean score 19 points low.
* **Routes are MATSim's, not least-cost.** MATSim's A* bounds the remaining
  cost with a distance cost the person's random factor does not scale, so
  its routes are not least-cost: on Open Lausitz its iteration-0 car routes
  take 30% longer at free speed for the same length, and load minor roads
  that jam at 1%. MobSlim's runs here bound A* the same way
  (`bound_factor=1`); with exact routes Open Lausitz scored 7 points above
  MATSim.
* **A leg starts on its own mode's network.** A bike leg from an activity on
  a car-only road leaves from the nearest bike link, as MATSim's
  `accessEgressModeToLink` does, and walks there.
* **Subtours use `coordDistance`.** Open Berlin's subtour mode choice treats
  activities within 100 m as one place; without that, MobSlim found subtours
  MATSim does not, and stopped on a mixed one.
* **Strategies per subpopulation, and the replanning annealer.** Freight and
  commercial traffic replan with their own strategies and weights, and
  every subpopulation's innovation share follows the model's sigmoid
  annealer; innovation stops after the same iteration as MATSim's.

Not modelled: MATSim's `insertingWaitingVehiclesBeforeDrivingVehicles`,
which all three models set (MATSim's own Open Lausitz iteration 0 scores
35.3 without it against 35.5 with it), and MATSim's departures, which go
from a waiting list straight into a link's buffer while MobSlim's need
space on the link.

## Per model

### Open Berlin v6.4, 1%

```{image} ../_static/showcase/openmodels_open-berlin-1pct_light.svg
:class: only-light
:alt: Open Berlin: score against iterations and wall-clock time, and car share
```
```{image} ../_static/showcase/openmodels_open-berlin-1pct_dark.svg
:class: only-dark
:alt: Open Berlin: score against iterations and wall-clock time, and car share
```

```{image} ../_static/showcase/openmodels_open-berlin-1pct_day_light.svg
:class: only-light
:alt: Open Berlin, the last day: departures and car speed per hour, mode shares per distance band
```
```{image} ../_static/showcase/openmodels_open-berlin-1pct_day_dark.svg
:class: only-dark
:alt: Open Berlin, the last day: departures and car speed per hour, mode shares per distance band
```

```{include} ../_generated/openmodels_open-berlin-1pct.md
```

### Open Kelheim v3.1.1, 25%

```{image} ../_static/showcase/openmodels_open-kelheim-25pct_light.svg
:class: only-light
:alt: Open Kelheim: score against iterations and wall-clock time, and car share
```
```{image} ../_static/showcase/openmodels_open-kelheim-25pct_dark.svg
:class: only-dark
:alt: Open Kelheim: score against iterations and wall-clock time, and car share
```

```{image} ../_static/showcase/openmodels_open-kelheim-25pct_day_light.svg
:class: only-light
:alt: Open Kelheim, the last day: departures and car speed per hour, mode shares per distance band
```
```{image} ../_static/showcase/openmodels_open-kelheim-25pct_day_dark.svg
:class: only-dark
:alt: Open Kelheim, the last day: departures and car speed per hour, mode shares per distance band
```

```{include} ../_generated/openmodels_open-kelheim-25pct.md
```

### Open Lausitz v2024.2, 1%

```{image} ../_static/showcase/openmodels_open-lausitz-1pct_light.svg
:class: only-light
:alt: Open Lausitz: score against iterations and wall-clock time, and car share
```
```{image} ../_static/showcase/openmodels_open-lausitz-1pct_dark.svg
:class: only-dark
:alt: Open Lausitz: score against iterations and wall-clock time, and car share
```

```{image} ../_static/showcase/openmodels_open-lausitz-1pct_day_light.svg
:class: only-light
:alt: Open Lausitz, the last day: departures and car speed per hour, mode shares per distance band
```
```{image} ../_static/showcase/openmodels_open-lausitz-1pct_day_dark.svg
:class: only-dark
:alt: Open Lausitz, the last day: departures and car speed per hour, mode shares per distance band
```

```{include} ../_generated/openmodels_open-lausitz-1pct.md
```

## Method

* **MATSim**: each model's repository at its release tag, built with
  `mvn package`, run as its README says
  (`<RunScenario> run --1pct|--25pct`), with the initial plans, experienced
  plans written, and post-processing off. Open Lausitz's input URLs are
  pointed at their current SVN location, and its emissions analysis (which
  needs VSP's credentials) is off.
* **MobSlim**: the model's own config read by `Controller.from_matsim_config`
  (strict: any parameter MobSlim cannot honour stops the run), plus what
  the Java runner adds: SnzActivities' activity parameters, the income-dependent
  marginal utility of money, pt fares (Kelheim's distance-based fares; Open
  Lausitz's VVO zone and German distance fares, read from the zone
  shapefile), truck modes, freight on car links, bike on the road network,
  travel-time bindings per mode. `showcase/open_berlin.py`,
  `open_kelheim.py` and `open_lausitz.py` prepare the inputs; each module's
  docstring lists every change.
* **Timing**: the runs take turns, MATSim's first, then MobSlim's; each is a
  fresh process under `/usr/bin/time`. The tables' loop times replace any
  iteration more than 1.3 times its run's 21-iteration rolling median (work
  of ours on the machine) by that median, and count how many were.
* **Comparing**: `showcase/openmodels/compare.py` keeps aggregate numbers
  only (`showcase/results/openmodels.json`), so the page builds without the
  runs; trips and link volumes are read from both sides' events with the
  same code.

Reproduce with `uv run python -m showcase openmodels` (a day or two of runs,
one at a time; `-k lausitz` for one model), or redraw from the saved results
with `openmodels-report`.
