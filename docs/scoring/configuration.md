# Configuration

Scoring is set in one of three places: a MATSim config, a MobSlim config,
or Python. All three give a `CharyparNagelScorer` with the same
parameters, and `python -m mobslim.config reference` lists every one.

## MATSim style

A MATSim config's `scoring` module (`planCalcScore` in older configs) is
read as MATSim reads it. MATSim's defaults fill whatever the config leaves
out: its six default modes, `waitingPt`, `relative` zero-utility durations,
and the stuck penalty.

```xml
<module name="scoring">
  <parameterset type="scoringParameters">
    <param name="performing" value="+6" />
    <param name="lateArrival" value="-18" />
    <parameterset type="modeParams">
      <param name="mode" value="car" />
      <param name="marginalUtilityOfTraveling_util_hr" value="-6.0" />
    </parameterset>
    <parameterset type="activityParams">
      <param name="activityType" value="w" />
      <param name="typicalDuration" value="08:00:00" />
      <param name="minimalDuration" value="06:00:00" />
      <param name="openingTime" value="07:00:00" />
      <param name="latestStartTime" value="09:00:00" />
      <param name="closingTime" value="18:00:00" />
    </parameterset>
  </parameterset>
</module>
```

```python
from mobslim import Controller
controller = Controller.from_matsim_config("config.xml")
```

A `scoringParameters` set with a `subpopulation` scores the persons whose
`subpopulation` attribute names it, as in MATSim. Parameters MobSlim cannot
honour are logged, or raise an error with `strict=True`. MATSim's `ptFare`
module is not read: set [pt fares](#pt-fares) in a MobSlim config. Tolls
are not modelled.

## MobSlim style

The same parameters in a MobSlim config (YAML), with snake-case names and
MATSim's defaults. `mobslim from-matsim config.xml -o config.yaml`
translates a MATSim config into one.

```yaml
scoring:
  performing: 6.0
  modes:
    car: {marginal_utility_of_traveling: -6.0}
  activities:
    h: {typical_duration: "12:00:00", minimal_duration: "08:00:00"}
    w:
      typical_duration: "08:00:00"
      minimal_duration: "06:00:00"
      opening_time: "07:00:00"
      closing_time: "18:00:00"
      latest_start_time: "09:00:00"
```

Almost any scoring value can also be set **per person**. It takes a default
and rules on the person's attributes, and the last rule that matches wins.
Rules can do what subpopulations do in MATSim, and more:

```yaml
scoring:
  modes:
    walk:
      marginal_utility_of_traveling:
        default: -6
        rules:
          - {when: age > 50, set: -9}
          - {when: age > 70, set: -15}
  activities:
    w:
      typical_duration:
        default: "08:00:00"
        rules:
          - {when: employment == "part_time", set: "04:00:00"}
```

`mobslim check config.yaml` reports unknown activity types, modes and
attributes before a run. `python -m mobslim.config resolved config.yaml`
prints the config with every default filled in.

## Pt fares

MATSim's mode parameters already price money by distance and by day
(`monetary_distance_rate`, `daily_monetary_constant`, times
`marginal_utility_of_money`), and work as they do in MATSim. For fares per
pt trip, `scoring.fares` holds named rules, in order. Each pt trip (a pt
leg that rode at least once and arrived) pays the first rule that applies
to it:

```yaml
scoring:
  fare_factor: {default: 1.0, rules: [{when: age < 18, set: 0.5}]}
  fares:
    cap_factor: 1.5          # at most 1.5 x the day's dearest fare
    daily_cap: null          # and at most this much a day
    rules:
      city:                  # zone fares, zones from a stop attribute
        type: zones
        zone_attribute: fareZone
        modes: [bus, tram]
        zone_prices:
          - {zones: 1, price: 2.9}
          - {zones: 2, price: 3.8}
          - {zones: 3, price: 4.5}   # 3 zones and more
      kelheim:               # MATSim's DistanceBasedPtFareParams (Open Kelheim)
        type: distance
        distance: stops_beeline
        min_fare: 2.0
        classes:
          - {max_distance: 50000, intercept: 1.6, slope: 0.00017}
          - {max_distance: .inf, intercept: 30, slope: 0.00025}
```

* **`flat`** charges `price` a trip.
* **`distance`** charges `max(min_fare, intercept + slope · d)` (slope per
  metre) with the first class whose `max_distance` is at least `d`. `d` is
  the straight line from the trip's first boarding stop to its last
  alighting stop (`stops_beeline`, as MATSim), or the distance ridden
  (`in_vehicle`). Beyond the last class the rule does not apply.
* **`zones`** charges the price of the row with the most zones not above the
  number of distinct zones of the stops the trip boards and alights at.
  A stop's zone is its `zone_attribute` in the transit schedule (MATSim
  `stopFacility` attributes, or `TransitBuilder.stop(..., attributes=...)`).
* **Conditions:** `modes` keeps a rule to trips whose rides are all of those
  route modes; `zones` (with `zone_attribute`) to trips that board first and
  alight last in those zones; a `zones` rule to trips whose stops all have
  a zone. A trip no rule applies to is free.
* **Caps** apply to a person's day: they pay at most `cap_factor` times
  their dearest single fare (MATSim's `upperBoundFactor`) and at most
  `daily_cap`.
* **`fare_factor`** (per person, default 1) is the share a person pays, e.g.
  a concession. It multiplies what they pay after the caps.

Fares change scores only. The mobsims don't see them, and neither do the
routers: MATSim's pt router has no money term either. Their cost is a few
array operations when scoring. With an `EventsXMLWriter` (or any handler of
`PersonMoney`) the controller also emits MATSim's `personMoney` events: one
`pt fare` per trip at its arrival, one `pt fare refund` per capped person at
the mobsim's end time. They are computed after the mobsim, so they follow
its events in the event stream; without such a handler none are made.

## Python

`ScoringParams` holds the same values as plain dataclasses (the example on
the [Scoring](index.md) page builds one). For something else entirely, any
object with a `score(plan) -> float` method is a `Scorer`:

```python
from mobslim import Controller

class TimeAtHome:
    """Utility = hours at home."""
    def score(self, plan):
        return sum((a.end or 24 * 3600) - (a.start or 0) for a in plan.activities
                   if a.type == "h") / 3600

controller = Controller.from_mobslim_config("config.yaml", scorer=TimeAtHome())
```

On equil, the commuters then score about 22.4: their hours at home.

A scorer with a `score_trajectories(trajectories)` method scores every
person at once from the mobsim's arrays, as `CharyparNagelScorer` does.
Without one, the controller builds an experienced plan per person and calls
`score` on each.
