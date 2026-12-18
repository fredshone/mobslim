# Design detail

## At a glance

| Mobsim | Language | Closest MATSim equivalent | Clock | Busy junction: who goes first | Random |
|---|---|---|---|---|---|
| QSim | Python | QSim | exact | first come, first served | no |
| AgentSim | Python | none | exact | first to retry (about once a second) | no |
| HermesSim | Rust (Python reference) | Hermes | whole seconds | first come, first served | no |
| PSim | Rust (Python reference), threads | none | whole seconds | longest wait | no |
| DSim | Rust, threads | matsim-rust | whole seconds, MATSim's | lottery weighted by capacity | fixed seed |

With the same inputs (and seed), every mobsim gives the same results every
run, whatever the number of threads.

## Each mobsim

### QSim

* MATSim's queue model, event-driven, in exact (fractional-second) time.
* Junctions: first come, first served. No randomness.
* Arriving cars wait their turn to leave their last link, like through
  traffic.
* Differs from MATSim's QSim: exact times, no extra second per junction (by
  default), no junction lottery.

### AgentSim

* The QSim written from each agent's view: each person decides their next
  move.
* Blocked cars retry every `retry_interval` (1 s). `blocked="chain"` skips
  retries that cannot succeed, with the same results.
* Gives exactly the QSim's trips until queues spill back.
* Under spillback its junction order differs, and jams clear more slowly.

### HermesSim

* MATSim's Hermes idea: whole-second ticks, built for speed.
* Blocked cars wait in line, where Hermes retries every second.
* Each car has its own stuck timer (in Hermes, each link has one).
* Capacity is exact over time: a link passing one car per 1.8 s gives gaps
  of 2, 2, 2, 2, 1 s.
* With whole-second link times it gives exactly the QSim's trips.

### PSim

* HermesSim rebuilt for many threads, with the network split into regions
  (`partitioner`: morton or metis).
* Junctions: the longest wait goes first, decided once per second, so
  results never depend on thread order.
* In free flow it gives HermesSim's trips. Links shorter than a second take a
  full second.
* With no stuck time, this rule breaks up streams of cars, so jams clear more
  slowly.

### DSim

* matsim-rust's design: one worker per network region (`partitioner`:
  metis).
* Junctions: a lottery weighted by link capacity (`seed`).
* MATSim's clock by default: a second at each junction, times rounded down,
  activities starting a second after arrival.
* Arriving cars leave freely.
* `buffer_in_storage=False`: cars waiting at a junction free their link's
  space, as in matsim-rust. By default they still fill it.
* Differs from matsim-rust: other random numbers, results independent of
  the split, teleports take at least 1 s, no within-day rerouting.
* With `link_dynamics: passing`, a link waiting for its first car to be
  ready wakes early for a faster car that overtakes it.

## Shared rules

* People are at nodes, not on links. A trip starts by entering its first
  link (see [section 5 of the design notes](../design.md)).
* A car fills its link until it crosses the junction at the end.
* `stuck_time` pushes a blocked car on: QSim and AgentSim exactly, HermesSim
  and PSim at the next second, DSim after it has *exceeded* it (10 s waits
  11). The config default is 11 s, MATSim's 10 plus its one-second step.

## Vehicles, passing and walks

* **Each leg drives its own vehicle.** It takes the mode's passenger car
  equivalents and maximum speed (MATSim's vehicle types, read from a
  config's `vehicles` file), or the person's own (`vehicleTypes` person
  attribute). One plan can drive a car, then a truck. On a link a vehicle
  takes `min(link free speed, its maximum speed)`. Routing uses the mode's
  speed, not the person's.
* **`link_dynamics: passing`** is MATSim's PassingQ. A link lets out the
  vehicle with the earliest exit time first, so a car overtakes a slow
  truck. The default, `fifo`, keeps entry order. QSim, HermesSim, PSim and
  DSim have both; AgentSim only moves the car at the front of a link, so it
  refuses `passing`. A config's `qsim.linkDynamics: PassingQ` sets it.
  HermesSim compiles a separate kernel for each case, so FIFO runs without
  speed caps pay nothing. On a 150,000-person grid, passing costs about 35%
  more time, and capping a fifth of the vehicles about 10%.
* **Walks to and from the network** (`Scenario.access_egress_mode`;
  MATSim's `routing.accessEgressType: accessEgressModeToLink`): a leg on the
  network starts with a walk from the activity's coordinates to the nearest
  point of its link. It ends with a walk from the next activity's link to
  that activity. Where the leg's mode may not use the activity's link (a
  bike leg from an activity on a car-only road), it leaves from, or
  arrives on, the link of its own mode's network nearest the activity
  instead, as MATSim's `decideOnLink` on the mode's filtered network
  (nearest node, then its nearest link), and walks there. Both walks use the walk mode's beeline factor and speed,
  rounded down to whole seconds, as MATSim's router does. Network modes
  that are teleported along their routes walk too. The events are MATSim's:
  walk, `car interaction`, the car's leg, `car interaction`, walk.
  * In the trajectories, a leg's departure and arrival are door to door.
    Its distance is the vehicle's. Its experienced leg carries the walks'
    time and distance (`ExperiencedLeg.walk`), and scoring charges them at
    the walk mode's rates (see [scoring](../scoring/index.md)).
  * Differs from MATSim: an `interaction` activity takes no time, even with
    junction delays.
  * A person still walking from the network when `end_time` ends the run
    has no arrival, so the trajectories do not count their route's last
    link in link travel times. The compiled mobsims' in-run sums do.
* **No seepage.** MATSim's `SeepageQ` is not implemented; configs that use
  it are reported as unsupported.

## Kinematic waves

`traffic_dynamics: kinematic_waves` is MATSim's `qsim.trafficDynamics:
kinematicWaves` (which a MATSim config sets). The default, `queue`, frees a
leaving car's space at the back of its link at once. With kinematic waves:

* **Space comes back as a hole.** When a car leaves a link, the space it
  frees travels back to the link's upstream end at 15 km/h, and only then
  takes another car: on a 75 m link, 18 s later. In a jam, a queue's back
  end moves up as a wave, not all at once.
* **Inflow capacity.** A link takes cars from upstream at most at its
  capacity from the fundamental diagram: `lanes / effective_cell_size /
  (1 / 15 km/h + 1 / free speed)` cars a second, about 1,540 an hour per
  lane at 50 km/h (MATSim's `INFLOW_FROM_FDIAG`, its default; its deprecated
  settings are reported as unsupported). As in MATSim's `QueueWithBuffer`
  (2025.0 to the 2027 weekly builds), it is not scaled by the flow capacity
  factor, so in a sample it binds only where a link's scaled flow capacity
  would let more in. (Scaling it, as MobSlim did before, admitted one car
  per 234 s per lane at 1% and left 50% more Open Berlin agents stuck.) As in
  MATSim, the allowance refills continuously up to one second's worth, a
  car enters while it is positive, and the car's PCE is then taken off: at
  0.4 cars a second, cars enter at seconds 0, 2, 5, 7, 10.
* **Storage** is at least the link's flow over its free-speed and hole
  times, so that holes never restrict its flow (as MATSim's).
* **Departures** need storage only (holes back included), not inflow
  capacity. In MATSim they need neither: they go straight into a link's
  buffer. A car forced on after `stuck_time` takes both.

Where each mobsim makes and frees a hole:

| Mobsim | A hole starts | The space is used again |
|---|---|---|
| QSim (continuous time) | when the car leaves the link | exactly the hole time later |
| QSim (whole seconds), HermesSim | when the car leaves the link | the hole time later, rounded as link times are (`rounding`) |
| PSim | when the car leaves the link | the hole time later, at least a second |
| DSim | where the space is freed: crossing the node, or entering the buffer with `buffer_in_storage=False` (MATSim's place) | the hole time later, at least a tick |
| AgentSim | refuses `kinematic_waves` | |

MATSim releases a hole after the step in which its time has passed, and
moves nodes before links, so its holes take one or two seconds longer than
the hole time. MobSlim's take the hole time, without MATSim's step lags, as
its queue model frees space without them.

**Cost.** Each mobsim keeps a link's holes in arrival order, and HermesSim
compiles a separate kernel for kinematic waves, so queue runs pay nothing
(their kernel is unchanged, within 3% on a 26,000-link grid). With kinematic
waves, a link's state takes two cache lines instead of one. Its holes go
into a ring in one shared arena, and are released only when the link looks
full or the ring is (storage in use is kept as the PCE ever entered less
the PCE of released holes: both only grow, so a late release cannot change
a decision). On a 104,000-person, 26,000-link grid, HermesSim with kinematic
waves takes 21–32% longer than with the queue model.

## Choosing the clock

Every mobsim takes three timing parameters (also under `mobsim:` in a
config):

* `continuous_time`: exact times, or whole seconds.
* `junction_delays`: one second at each junction, and one before an activity
  starts, as MATSim's steps work out.
* `rounding`: with whole seconds, link and walk times round to the `nearest`
  second, or `down`. Activity ends always round up.

| | `continuous_time` | `junction_delays` | `rounding` |
|---|---|---|---|
| QSim, AgentSim | **true** or false | **false** or true | **nearest** or down |
| HermesSim, PSim | false only | **false** or true | **nearest** or down |
| DSim | false only | **true** or false | **down** or nearest |

Defaults are in bold. Settings a mobsim cannot do raise an error. On the
same settings, every mobsim keeps time identically. Here is one car on three
links of 10.5 s each, leaving at 100 s:

| `continuous_time`, `junction_delays`, `rounding` | enters link 2 | enters link 3 | arrives | activity starts |
|---|---|---|---|---|
| true, false (QSim, AgentSim) | 110.5 | 121 | 131.5 | 131.5 |
| false, false, nearest (HermesSim, PSim) | 111 | 122 | 133 | 133 |
| false, true, down (DSim, MATSim) | 111 | 122 | 132 | 133 |

* With whole-second link times, the first two give the same times.
* MATSim's clock adds up to a second per link, about 5% on the test grids.

## Public transport

* Every mobsim, with every clock setting.
* `vehicles_on: network`: vehicles drive in the traffic, wait at stops, and
  never leave early. `vehicles_on: schedule`: they keep exactly to the
  timetable.
* `schedule_modes: [rail]` keeps some modes on the timetable while the
  rest drive (MATSim's deterministic pt).
* With junction delays, a vehicle serves a stop at the end of its link, and
  crosses into the next link one second after leaving the stop.
* Parallel mobsims: a vehicle starts at the end of its first link without
  waiting for space there.

## Measured differences

* **Congestion, stuck time 10 s** (grids at 5% capacity, total travel time
  against the QSim): AgentSim, HermesSim and PSim are within 0.2%. DSim is
  3–7% faster, mostly because its arriving cars leave freely.
* **Congestion, no stuck time:** the junction rules decide everything.
  HermesSim stays within 1%, AgentSim is +6% (20×20 grid), PSim +15 to +33%, and DSim
  −24 to −42%.
* **Against MATSim on equil** (frozen MATSim 2025 runs,
  `tests/test_matsim_reference.py`): every mobsim matches the mean trip time
  within 0.05%. DSim is closest link by link (0.2–1.0 s mean error, against
  0.5–1.4 s for the others).
* **Against MATSim on pt-tutorial** (vehicles in the traffic): on MATSim's
  clock every mobsim's mean link-time error is under 0.02 s, and its
  stop-arrival error 0.76 s. On their own clocks it is 0.8 s and 2 s.
* **Against MATSim on Open Berlin's initial plans at 1%** (unrouted, so
  heavily congested; iteration 0): on MATSim's own routes, HermesSim has
  1,922 agents still travelling at 36:00 and car trips of 103.9 minutes,
  against 1,944 and 104.1 for MATSim's QSim. Three things had to agree:
  * **Each person's own vehicle.** Open Berlin's commercial traffic names
    its vehicle types (`vehicleTypes`: `light8t`, 2 PCE, and so on); mobslim
    reads them from MATSim configs. Charging every truck the mode's 3.5 PCE
    gave 2,106 and 110 minutes: at 1% one truck holds a link's flow for
    minutes. These runs did not yet cap the types' maximum speeds; the
    mobsims now do.
  * **MATSim's Hermes is not its QSim here.** It gives 1,548 and 93 minutes.
    Hermes charges a vehicle entering a link at most the link's storage, but
    gives back its full size when it leaves: at 1% a car is 100 storage units
    and a 100 m link stores 13, so short links gain room with every car and
    soon never spill back.
  * **Routes.** MATSim's A* bounds its time and distance cost with a
    distance factor of 1, while most persons' random factors are far below 1
    (sigma 3: median 0.011), so its bound overestimates and it returns
    routes up to 15% slower than the least-cost ones (in about 17,600 of
    51,000 car legs, both slower and longer). mobslim's exact routes use the
    fast, high-capacity roads more, which at 1% jam: 2,419 agents still
    travelling, against 1,922 on MATSim's routes. With MATSim's bound
    (`routing.bound_factor: 1`, off by default) mobslim's routes match
    MATSim's in free-speed hours, and 2,158 agents are still travelling.
