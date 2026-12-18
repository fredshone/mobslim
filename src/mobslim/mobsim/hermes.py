"""HermesSim: a whole-second queue simulation with a compiled kernel.

Modelled on MATSim's Hermes mobsim (``org.matsim.core.mobsim.hermes``):

* **Time is whole seconds**, and the agenda is a set of **per-second
  buckets** instead of a priority queue.
* The kernel runs on **flat arrays** (the :class:`~mobslim.planbatch.PlanBatch`
  encoding plus per-link parameters) and returns arrays, so it is written
  once in Python (this module: the readable spec and the fallback) and once
  in Rust (the ``mobslim_hermes`` extension, the fast path). Both backends
  must give identical results; ``tests/test_hermes.py`` checks that they do.
* **Events are recorded compactly** while the kernel runs and turned into
  event objects afterwards, only for the types some handler wants, like
  Hermes's ``EventArray``.

The queue model is the QSim's (and MATSim's), and so is the handling of
blocked vehicles; so are the vehicles (each leg's PCE and maximum speed,
:class:`~mobslim.mobsim._common.LegVehicles`), the link dynamics (FIFO or
passing, ``link_dynamics``) and the walks to and from the network
(``scenario.access_egress_mode``), and the traffic dynamics, queue or
kinematic waves (``traffic_dynamics``: see the QSim's notes; a hole takes
its link's hole time rounded like link times, and a link may take a vehicle
from upstream from the first second after its inflow zero time). Passing
and kinematic waves are separate kernels in the compiled code: FIFO queue
runs pay nothing for them. Unlike Hermes, blocked vehicles are **not polled**: a full
link keeps a FIFO of the upstream links and departures waiting for it and
wakes one per freed slot, so run time does not grow with congestion.

How time is discretised:

* **Free-speed time** per link is ``round(length / freespeed)`` seconds
  (half up). This is unbiased, but shifts each link by up to 0.5 s.
* **Flow capacity** is kept exact over time. Each link keeps its next free
  flow slot as a float, and a vehicle leaves at the first whole second at or
  after it, so several vehicles can leave in one second if the capacity is
  above 1 veh/s. When the head left at its first possible second, the next slot
  counts from the unrounded time, so fractional headways do not drift (a
  1.8 s headway gives exits at 10, 12, 14, 16, 18, 21, ...).
* **Activity ends**, ``end_time`` or ``start + duration``, are rounded up to
  the next whole second. **Teleport times** are rounded half up.
* **Stuck time** counts per vehicle, as in the QSim, and is forced at the
  first whole second at or after ``blocked_since + stuck_time``.
  ``stuck_time=inf`` is supported: an unresolvable gridlock ends the run
  with the blocked persons reported as stuck.

With integer free-speed times, headways and activity times, HermesSim makes
the same moves in the same order as the QSim, so the trajectories are
identical. Same-second entries are processed in push order, like the QSim's
``(time, sequence)`` heap.

**Transit** (``scenario.transit``) follows the QSim's rules
(:mod:`mobslim.mobsim._transit`) on the same clock: trips start and serve
stops no earlier than the timetable's times rounded up; walks, door and
per-passenger times round like road times (``rounding``). With junction
delays a transit vehicle serves its stops on reaching the end of a link and
crosses into the next link one second after it leaves. Transit vehicles are vehicles
``n_plans + d`` in the kernel and take their PCE of storage and flow. Stop
departures are "late" entries: they run after every other entry of their
second, so passengers arriving in that second still board.
"""

import heapq
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from mobslim.events import (
    ActivityEnd,
    ActivityStart,
    AgentWaitingForPt,
    EventsManager,
    EventsXMLWriter,
    LinkEnter,
    LinkLeave,
    PersonArrival,
    PersonDeparture,
    PersonEntersVehicle,
    PersonLeavesVehicle,
    PersonStuck,
    Teleportation,
    TransitDriverStarts,
    TransitVehicleLinkEnter,
    TransitVehicleLinkLeave,
    VehicleArrivesAtFacility,
    VehicleDepartsAtFacility,
)
from mobslim.mobsim._common import (
    EPS,
    AccessEgress,
    Inflow,
    access_egress,
    check_link_dynamics,
    check_timing,
    check_traffic_dynamics,
    inflow_ready,
    kinematic_wave_parameters,
    leg_vehicles,
    link_parameters,
    link_queue,
    round_steps,
    route_teleports,
    validate,
)
from mobslim.mobsim._transit_tables import transit_times
from mobslim.mobsim.base import checked_weights, person_weights
from mobslim.planbatch import PlanBatch
from mobslim.routing.teleport import teleport_many
from mobslim.routing.traveltime import (
    Bins,
    SparseAggregate,
    n_bins_of,
    slots_of,
)
from mobslim.scenario import Scenario
from mobslim.trajectories import Trajectories

try:  # the compiled kernel (rust/mobslim-hermes); optional
    import mobslim_hermes as _rust
except ImportError:  # pragma: no cover - depends on the build
    _rust = None

BACKENDS = ("auto", "rust", "python")

# recorded event kinds; the kernel's event mask has bit ``1 << kind`` set for
# each kind some handler wants
EV_ACT_START, EV_ACT_END, EV_DEPARTURE, EV_ARRIVAL = 0, 1, 2, 3
EV_LINK_ENTER, EV_LINK_LEAVE, EV_TELEPORT, EV_STUCK = 4, 5, 6, 7
# transit: "person" holds the trip for vehicle events; ref is a route stop,
# trip or link
EV_DRIVER_START, EV_VEH_ARRIVE, EV_VEH_DEPART, EV_WAITING = 8, 9, 10, 11
EV_ENTER_VEH, EV_LEAVE_VEH, EV_VEH_LINK_ENTER, EV_VEH_LINK_LEAVE = 12, 13, 14, 15
# walks to and from the network (ref: the leg): the access walk ends (its
# arrival, the stage activity, the vehicle's departure); the vehicle's leg
# ends (its arrival, the stage activity, the egress walk's departure)
EV_ACCESS, EV_EGRESS = 16, 17
N_EVENT_KINDS = 18
# kinds an access or egress walk turns into these events
_TRIP_EVENTS = (ActivityStart, ActivityEnd, PersonDeparture, PersonArrival, Teleportation)
EVENT_KIND = {
    ActivityStart: EV_ACT_START, ActivityEnd: EV_ACT_END,
    PersonDeparture: EV_DEPARTURE, PersonArrival: EV_ARRIVAL,
    LinkEnter: EV_LINK_ENTER, LinkLeave: EV_LINK_LEAVE,
    Teleportation: EV_TELEPORT, PersonStuck: EV_STUCK,
    TransitDriverStarts: EV_DRIVER_START, VehicleArrivesAtFacility: EV_VEH_ARRIVE,
    VehicleDepartsAtFacility: EV_VEH_DEPART, AgentWaitingForPt: EV_WAITING,
    PersonEntersVehicle: EV_ENTER_VEH, PersonLeavesVehicle: EV_LEAVE_VEH,
    TransitVehicleLinkEnter: EV_VEH_LINK_ENTER, TransitVehicleLinkLeave: EV_VEH_LINK_LEAVE,
}

# packed event code: kind << 58 | person << 29 | ref (activity, leg, link, ...)
_KIND_SHIFT, _PERSON_SHIFT = 58, 29
_MASK = (1 << 29) - 1
MAX_INDEX = 1 << 29  # persons, trips, activities, legs and links must be below this

# agenda entry kinds
_ACT_END, _TRY_LEAVE, _FORCE_LEAVE, _TRY_DEPART, _FORCE_DEPART, _TELEPORT_ARRIVE = range(6)
_TRIP_START, _STOP_ARRIVE, _STOP_DEPART, _DOOR_OPEN, _ALIGHT_DONE = range(6, 11)
_BOARD_DONE, _DOOR_CLOSE, _PAX_AT_STOP, _PAX_ARRIVE, _ACT_START = range(11, 16)
_ACCESS_DONE, _EGRESS_DONE, _KW_WAKE = 16, 17, 18

# doors of a trip in network mode
_OPENING, _OPEN, _CLOSING, _CLOSED = 1, 2, 3, 4


def rust_available() -> bool:
    """Whether the compiled kernel (``mobslim_hermes``) is installed."""
    return _rust is not None


@dataclass(frozen=True)
class HermesSimParams:
    flow_capacity_factor: float = 1.0
    storage_capacity_factor: float = 1.0
    stuck_time: float = 10.0
    effective_cell_size: float = 7.5  # meters per vehicle (PCU)
    end_time: Optional[float] = None  # None: run until every plan is done
    validate_routes: bool = True
    # "rust": the compiled kernel (ImportError if missing); "python": the
    # reference kernel in this module; "auto": rust if installed
    backend: str = "auto"
    # timing (see mobslim.mobsim._common.check_timing): whole seconds only
    continuous_time: bool = False
    junction_delays: bool = False
    rounding: str = "nearest"
    # "fifo" or "passing" (MATSim's PassingQ: the vehicle that may leave
    # first leaves first, so faster vehicles overtake)
    link_dynamics: str = "fifo"
    # "queue" or "kinematic_waves" (MATSim's: freed space reaches a link's
    # upstream end as a hole travelling back at 15 km/h, and an inflow
    # capacity limits entries; see the module notes)
    traffic_dynamics: str = "queue"

    def __post_init__(self):
        check_link_dynamics("HermesSim", self.link_dynamics)
        check_traffic_dynamics("HermesSim", self.traffic_dynamics)
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {self.backend!r}.")
        if not self.stuck_time > 0:
            raise ValueError("stuck_time must be positive (inf disables it).")
        check_timing("HermesSim", self.continuous_time, self.junction_delays, self.rounding,
                     continuous=False, whole=True)


class HermesSim:
    """Whole-second queue mobsim. Stateless between runs; safe to reuse.

    ``weights``: optional ``scenario -> per-person weights or None``, called
    each run. A person of weight ``w`` takes ``w`` PCE of the road (storage
    and flow) and ``w`` places in a transit vehicle; weight 0 travels as a
    probe (it queues, waits and is let through or refused like anyone, but
    takes no capacity). ``None`` (or a ``None`` result): everyone weighs 1.
    See :func:`~mobslim.replanning.innovation.innovator_weights`.
    """

    def __init__(self, params: HermesSimParams = HermesSimParams(), weights=None):
        self.params = params
        self.weights = weights
        if params.backend == "rust" and _rust is None:
            raise ImportError(
                "HermesSim backend='rust' needs the mobslim_hermes extension "
                "(rust/mobslim-hermes; `uv sync` builds it when cargo is installed)."
            )

    @property
    def backend(self) -> str:
        """The kernel that runs: ``"rust"`` or ``"python"``."""
        if self.params.backend == "auto":
            return "rust" if _rust is not None else "python"
        return self.params.backend

    sums_traversals = True  # takes ``traversal_bins`` (see run_mobsim)

    def run(self, scenario: Scenario, events: EventsManager,
            traversal_bins: Optional[tuple[float, float]] = None,
            link_times: bool = True) -> Trajectories:
        plans = scenario.population.selected_batch()
        return self.run_batch(scenario, plans, events, traversal_bins, link_times,
                              person_weights(self.weights, scenario))

    def run_batch(self, scenario: Scenario, plans: PlanBatch, events: EventsManager,
                  traversal_bins: Optional[tuple[float, float]] = None,
                  link_times: bool = True, weights=None) -> Trajectories:
        """Run already-encoded plans (``plans`` row ``i`` = person index ``i``).
        ``traversal_bins``, ``link_times``: see
        :func:`~mobslim.mobsim.base.run_mobsim` (the Python backend always
        records link times); ``weights``: per person (see the class notes),
        ``None``: all 1."""
        if plans.n_plans != len(scenario.population):
            raise ValueError("PlanBatch must have one plan per person.")
        cfg = self.params
        if cfg.validate_routes:
            validate(scenario, plans)
        inputs, legs = kernel_inputs(scenario, plans, cfg, _event_mask(events))
        w = checked_weights(weights, plans.n_plans)
        if w is not None:
            inputs["plan_weight"] = w
        if self.backend != "rust":
            out = run_kernel(**inputs)
            return kernel_results(scenario, plans, events, inputs, legs, out)
        bins = traversal_bins and kernel_bins(*traversal_bins)
        out = _rust.run(**inputs, **(bins or {}), link_times=bool(link_times))
        return kernel_results(scenario, plans, events, inputs, legs, out,
                              traversal_bins, link_times)


def kernel_bins(bin_size: Bins, horizon: float) -> dict:
    """The compiled kernels' traversal-sum arguments for bins of
    ``bin_size`` (seconds, up to ``horizon``, or a ``TimeBins``): uniform
    slots and each slot's bin."""
    slot, slot_bin = slots_of(bin_size, n_bins_of(bin_size, horizon))
    return dict(traversal_slot=float(slot),
                traversal_slot_bin=np.ascontiguousarray(slot_bin, dtype=np.int64))


def kernel_results(scenario: Scenario, plans: PlanBatch, events: EventsManager, inputs: dict,
                   legs: "KernelLegs", out: tuple,
                   traversal_bins: Optional[tuple] = None,
                   link_times: bool = True) -> Trajectories:
    """Trajectories from a kernel's results (see :func:`run_kernel`), and the
    recorded events handed to ``events``. Shared by the kernel mobsims.

    The compiled kernels return two more results: the traversal sums, when
    asked for them (``traversal_bins=(bin_size, horizon)``, passed to the
    kernel by :func:`kernel_bins`): ``(cells, total, count, sum_sq)``, else
    ``None``; and the links entered per leg. Run
    with ``link_times=False``, their link entries cover the trips' links
    only (the persons' entry times are not recorded)."""
    (act_start, act_end, dep, arr, enter, stuck, ev_time, ev_code, stuck_leg, stuck_link,
     last_time, ride_wait, ride_board, ride_alight, ride_trip, stop_arr, stop_dep) = out[:17]
    sums = out[17] if len(out) > 17 else None
    leg_entered = out[18] if len(out) > 18 else None
    aggregate = None
    if traversal_bins and sums is not None:
        cells, total, count, sum_sq = sums
        bin_size, horizon = traversal_bins
        aggregate = SparseAggregate(cells, total, count, sum_sq,
                                    (scenario.network.n_links, n_bins_of(bin_size, horizon)),
                                    bin_size)
    # the compiled kernels return link entries as float32 (whole seconds,
    # exact): half the writes of their most written output
    arr, enter = np.asarray(arr), np.asarray(enter, dtype=np.float64)
    n_plan_links = len(plans.route_links) if link_times else 0
    link_enter = enter[:n_plan_links] if link_times else None
    teleported = ~plans.network_legs(scenario.modes.network_modes)
    distance = np.where(teleported & ~np.isnan(arr), legs.tele_distance, 0.0)
    transit = {}
    if scenario.transit is not None:
        n_trip_links = int(inputs["trip_link_offsets"][-1])
        transit = dict(
            transit=scenario.transit, ride_wait_start=ride_wait, ride_board=ride_board,
            ride_alight=ride_alight, ride_trip=ride_trip, stop_arrival=stop_arr,
            stop_departure=stop_dep,
            transit_link_enter=(enter[n_plan_links:] if inputs["network_vehicles"]
                                else np.full(n_trip_links, np.nan)),
        )
    trajectories = Trajectories.build(
        plans, scenario.network, act_start=act_start, act_end=act_end,
        leg_departure=dep, leg_arrival=arr, link_enter=link_enter, leg_entered=leg_entered,
        stuck=np.asarray(stuck, dtype=bool), teleport_distance=distance,
        network_modes=scenario.modes.network_modes, aggregate=aggregate,
        access_egress=legs.access_egress, **transit,
    )
    if inputs["event_mask"]:
        _dispatch(events, scenario, plans, legs, ev_time, ev_code,
                  trajectories.stuck, stuck_leg, stuck_link, last_time)
    return trajectories


# ---------------------------------------------------------------- inputs


def _event_mask(events: EventsManager) -> int:
    """Bit ``1 << kind`` per event kind some handler wants."""
    mask = 0
    for event_type, kind in EVENT_KIND.items():
        if events.handlers_for(event_type):
            mask |= 1 << kind
    if any(events.handlers_for(t) for t in _TRIP_EVENTS):  # walks' events
        mask |= 1 << EV_ACCESS | 1 << EV_EGRESS
        if events.handlers_for(Teleportation):  # the egress walk's, at the arrival
            mask |= 1 << EV_ARRIVAL
    return mask


@dataclass(frozen=True)
class KernelLegs:
    """What the kernel mobsims know of the legs besides the kernel's inputs:
    each leg's teleport distance, and the walks to and from the network
    (``None``: none)."""

    tele_distance: np.ndarray
    access_egress: Optional[AccessEgress] = None


def kernel_inputs(scenario: Scenario, plans: PlanBatch, cfg: HermesSimParams,
                  event_mask: int) -> tuple[dict, KernelLegs]:
    """The kernel's keyword arguments, and what else the run needs of the
    legs (:class:`KernelLegs`).

    Each leg's vehicle (see :class:`~mobslim.mobsim._common.LegVehicles`):
    ``leg_pce``, and ``leg_class`` into ``class_free_steps`` (its free-flow
    time per link, one row of ``n_links`` per class; row 0 is
    ``free_steps``). The walks: ``leg_access_steps`` and
    ``leg_egress_steps`` (``-1``: none), empty without walks."""
    net = scenario.network
    dynamics = getattr(cfg, "traffic_dynamics", "queue")
    free_time, headway, storage = link_parameters(
        net, cfg.flow_capacity_factor, cfg.storage_capacity_factor, cfg.effective_cell_size,
        dynamics)
    rounding = getattr(cfg, "rounding", "nearest")
    free_steps = round_steps(free_time, rounding)
    kw = dynamics == "kinematic_waves"
    if kw:
        hole_time, inflow_headway = kinematic_wave_parameters(
            net, cfg.effective_cell_size)
        hole_steps = round_steps(hole_time, rounding)
    else:
        hole_steps, inflow_headway = np.zeros(0, np.int64), np.zeros(0)
    vehicles = leg_vehicles(scenario, plans)
    class_free = round_steps(vehicles.free_times(net), rounding)
    class_free[0] = free_steps
    ae = access_egress(scenario, plans)
    access, egress = ae.steps() if ae is not None else (np.zeros(0, np.int64),) * 2
    is_net = plans.network_legs(scenario.modes.network_modes)
    is_transit = (plans.mode_legs(scenario.modes.transit_modes) if scenario.transit is not None
                  else np.zeros(plans.n_legs, dtype=bool))
    tele_time = np.zeros(plans.n_legs)
    tele_distance = np.zeros(plans.n_legs)
    origin = plans.leg_origin_act()
    xy = plans.resolved_act_xy(net)
    for code, mode in enumerate(plans.modes):
        legs = np.flatnonzero(~is_net & ~is_transit & (plans.leg_mode == code))
        if not len(legs) or mode not in scenario.modes.teleported:
            continue
        a = origin[legs]
        tele_time[legs], tele_distance[legs] = teleport_many(
            xy[a], xy[a + 1], scenario.modes.teleported[mode])
        if mode in scenario.modes.person_max_speeds:  # per-person speeds
            speed = scenario.modes.teleport_speeds(mode, plans.plan_of_leg()[legs])
            tele_time[legs] = tele_distance[legs] / speed
    fixed = ~is_net & ~is_transit & ~np.isnan(plans.leg_travel_time)
    tele_time[fixed] = plans.leg_travel_time[fixed]
    # network modes that are not simulated: teleported along their routes
    on_route, route_time, route_distance = route_teleports(scenario, plans)
    tele_time[on_route] = route_time[on_route]
    tele_distance[on_route] = route_distance[on_route]
    n_trips = 0 if scenario.transit is None else scenario.transit.schedule.n_departures
    if max(plans.n_plans, plans.n_acts, plans.n_legs, net.n_links, n_trips) >= MAX_INDEX:
        raise ValueError(f"HermesSim supports fewer than {MAX_INDEX} persons, trips, "
                         "activities, legs and links.")
    inputs = dict(
        free_steps=free_steps,
        headway=np.asarray(headway, dtype=float),
        storage=np.asarray(storage, dtype=float),
        act_offsets=plans.act_offsets.astype(np.int64),
        act_end_time=plans.act_end_time.astype(float),
        act_duration=plans.act_duration.astype(float),
        leg_network=is_net.astype(np.uint8),
        leg_teleport_steps=round_steps(tele_time, rounding),
        route_offsets=plans.route_offsets.astype(np.int64),
        route_links=np.ascontiguousarray(plans.route_links, dtype=np.int32),  # no int64 copy
        stuck_time=float(cfg.stuck_time),
        end_time=math.inf if cfg.end_time is None else float(cfg.end_time),
        event_mask=int(event_mask),
        junction_delay=int(bool(getattr(cfg, "junction_delays", False))),
        leg_pce=vehicles.pce,
        leg_class=vehicles.speed_class,
        class_free_steps=np.ascontiguousarray(class_free.reshape(-1), dtype=np.int64),
        leg_access_steps=access,
        leg_egress_steps=egress,
        passing=int(getattr(cfg, "link_dynamics", "fifo") == "passing"),
        kw=int(kw),
        hole_steps=hole_steps.astype(np.int64),
        inflow_headway=np.asarray(inflow_headway, dtype=float),
    )
    inputs.update(_transit_inputs(scenario, plans, xy, is_transit, free_steps, rounding))
    return inputs, KernelLegs(tele_distance, ae)


def _transit_inputs(scenario: Scenario, plans: PlanBatch, xy: np.ndarray,
                    is_transit: np.ndarray, free_steps: np.ndarray,
                    rounding: str = "nearest") -> dict:
    """The kernel's transit arguments (empty without ``scenario.transit``),
    in whole seconds as every mobsim has them (see
    :func:`~mobslim.mobsim._transit_tables.transit_times`): timetable times
    round up, durations by ``rounding``."""
    i8, u1, f8 = np.int64, np.uint8, np.float64
    transit = scenario.transit
    n_legs = plans.n_legs
    if transit is None:
        z = np.zeros(0, i8)
        return dict(
            network_vehicles=0, leg_transit=np.zeros(n_legs, u1),
            ride_offsets=np.zeros(n_legs + 1, i8), ride_board=z, ride_alight=z,
            walk_before_steps=z, walk_after_steps=np.zeros(n_legs, i8),
            rs_stop=z, rs_link_pos=z, rs_await=np.zeros(0, u1), stop_blocking=np.zeros(0, u1),
            trip_k0=z, trip_k1=z, trip_start_step=z, trip_stop_offsets=np.zeros(1, i8),
            trip_stop_arr_step=z, trip_stop_dep_step=z, trip_link_offsets=np.zeros(1, i8),
            trip_links=z, trip_link_steps=z, trip_capacity=np.zeros(0, f8),
            trip_pce=np.zeros(0, f8), trip_access_steps=z, trip_egress_steps=z,
            trip_parallel=np.zeros(0, u1), door_open_steps=0, door_close_steps=0,
            trip_network=np.zeros(0, u1), rs_network=np.zeros(0, u1),
        )
    s = transit.schedule
    t = transit_times(transit, plans, xy, scenario.network, free_steps, True, rounding)
    return dict(
        network_vehicles=int(t["trip_network"].any()),  # any trip on the network
        leg_transit=is_transit.astype(u1),
        ride_offsets=plans.ride_offsets.astype(i8),
        ride_board=plans.ride_board_stop.astype(i8),
        ride_alight=plans.ride_alight_stop.astype(i8),
        walk_before_steps=t["walk_before"].astype(i8),
        walk_after_steps=t["walk_after"].astype(i8),
        rs_stop=s.rs_stop.astype(i8),
        rs_link_pos=s.rs_link_pos.astype(i8),
        rs_await=s.rs_await.astype(u1),
        stop_blocking=s.stop_blocking.astype(u1),
        trip_k0=t["trip_k0"], trip_k1=t["trip_k1"],
        trip_start_step=t["trip_start"].astype(i8),
        trip_stop_offsets=t["trip_stop_offsets"],
        trip_stop_arr_step=t["trip_stop_arr"].astype(i8),
        trip_stop_dep_step=t["trip_stop_dep"].astype(i8),
        trip_link_offsets=t["trip_link_offsets"],
        trip_links=t["trip_links"],
        trip_link_steps=t["trip_link_time"].astype(i8),
        trip_capacity=t["trip_capacity"],
        trip_pce=t["trip_pce"],
        trip_access_steps=t["trip_access"].astype(i8),
        trip_egress_steps=t["trip_egress"].astype(i8),
        trip_parallel=t["trip_parallel"],
        door_open_steps=int(t["door_open"]),
        door_close_steps=int(t["door_close"]),
        trip_network=t["trip_network"],  # per trip: on the network, else the timetable
        rs_network=t["rs_network"],
    )


# ---------------------------------------------------------------- events


def _dispatch(events: EventsManager, scenario: Scenario, plans: PlanBatch,
              legs: KernelLegs, ev_time, ev_code, stuck, stuck_leg, stuck_link,
              last_time) -> None:
    """Build the recorded events, in recorded order, and hand them out; then
    the stuck events (persons still unfinished when the run ended). A leg's
    walks to and from the network become MATSim's events (see
    :func:`_walk_events`)."""
    written = _write_xml(events, scenario, plans, legs, ev_time, ev_code, stuck, stuck_leg,
                         stuck_link, last_time)

    def handlers_for(event_type):
        fns = events.handlers_for(event_type)
        return [fn for fn in fns if getattr(fn, "__self__", None) not in written] if written else fns

    fns = {kind: handlers_for(t) for t, kind in EVENT_KIND.items()}
    if not any(fns.values()):  # the writers had them all
        return
    act_types = [plans.act_types[c] for c in plans.act_type.tolist()]
    nodes = plans.act_node.tolist()
    modes = [plans.modes[c] for c in plans.leg_mode.tolist()]
    dist = legs.tele_distance.tolist()
    walks = None
    ae = legs.access_egress
    if ae is not None:
        walks = (ae.walks.tolist(), ae.mode, ae.access_distance.tolist(),
                 ae.egress_distance.tolist(), tuple(handlers_for(t) for t in _TRIP_EVENTS))
    transit = None
    if scenario.transit is not None:
        s = scenario.transit.schedule
        transit = (s.rs_stop.tolist(), s.dep_time.tolist(), s.rs_arrival.tolist(),
                   s.rs_departure.tolist())
    # events share one int object per person and link and one float per
    # second, as inline events do, instead of a new object per event field
    n_trips = 0 if transit is None else len(transit[1])
    persons = list(range(max(plans.n_plans, n_trips)))
    links = list(range(scenario.network.n_links))
    times: dict = {}
    ev_time, ev_code = np.asarray(ev_time), np.asarray(ev_code)
    for start in range(0, len(ev_code), _DISPATCH_CHUNK):  # bounded temporary lists
        end = start + _DISPATCH_CHUNK
        code = ev_code[start:end]
        _dispatch_chunk(fns, act_types, nodes, modes, dist, persons, links, times, transit,
                        ev_time[start:end].tolist(), (code >> _KIND_SHIFT).tolist(),
                        ((code >> _PERSON_SHIFT) & _MASK).tolist(), (code & _MASK).tolist(),
                        walks)
    on_stuck = fns[EV_STUCK]
    if on_stuck:
        for p, leg, link in zip(np.flatnonzero(stuck).tolist(), np.asarray(stuck_leg).tolist(),
                                np.asarray(stuck_link).tolist()):
            e = PersonStuck(last_time, p, None if leg < 0 else modes[leg],
                            None if link < 0 else link)
            for fn in on_stuck:
                fn(e)


_DISPATCH_CHUNK = 1 << 16


def _write_xml(events: EventsManager, scenario: Scenario, plans: PlanBatch, legs: KernelLegs,
               ev_time, ev_code, stuck, stuck_leg, stuck_link, last_time) -> list:
    """Write the recorded events straight into each :class:`EventsXMLWriter`
    (exactly that class) with ``mobslim_io.format_events``: the same lines
    as :func:`_dispatch` and the writer, formatted and gzipped on several
    threads. Returns the writers it wrote (the rest get Python events);
    none without ``mobslim_io``, or if it falls back."""
    writers = [h for h in events.handlers if type(h) is EventsXMLWriter]
    if not writers or not _EVENTS_FAST:
        return []
    try:
        from mobslim_io import FallBack, format_events
    except ImportError:  # pragma: no cover - depends on the build
        return []
    net = scenario.network
    i8, f8 = np.int64, np.float64
    arrays = dict(
        ev_time=np.ascontiguousarray(ev_time, dtype=f8),
        ev_code=np.ascontiguousarray(ev_code, dtype=i8),
        links=[str(x) for x in net.link_ids], nodes=[str(x) for x in net.node_ids],
        act_node=plans.act_node.astype(i8), act_type=plans.act_type.astype(i8),
        act_types=[str(x) for x in plans.act_types],
        leg_mode=plans.leg_mode.astype(i8), modes=[str(x) for x in plans.modes],
        distance=np.ascontiguousarray(legs.tele_distance, dtype=f8),
        stuck_person=np.flatnonzero(stuck).astype(i8),
        stuck_leg=np.asarray(stuck_leg, dtype=i8), stuck_link=np.asarray(stuck_link, dtype=i8),
        last_time=float(last_time),
    )
    ae = legs.access_egress
    if ae is not None:
        arrays.update(walk_mode=str(ae.mode), walked=np.asarray(ae.walks, dtype=np.uint8),
                      access_distance=np.ascontiguousarray(ae.access_distance, dtype=f8),
                      egress_distance=np.ascontiguousarray(ae.egress_distance, dtype=f8))
    done = []
    for w in writers:
        kw = dict(arrays, persons=[str(x) for x in w._person_ids])
        transit = w._transit
        if scenario.transit is not None:
            if transit is None:
                continue  # transit events without the writer's transit: Python's
            s = transit.schedule
            vehicle_ids = [str(x) for x in s.vehicle_ids]
            vehicles = [vehicle_ids[v] for v in s.dep_vehicle.tolist()]
            if w._vehicle_per_trip:
                vehicles = [f"{v}#{trip}" for trip, v in enumerate(vehicles)]
            line, route, dep = (zip(*s.dep_ids) if len(s.dep_ids) else ((), (), ()))
            kw.update(vehicles=vehicles, lines=[str(x) for x in line],
                      routes=[str(x) for x in route], departures=[str(x) for x in dep],
                      stops=[str(x) for x in s.stop_ids],
                      rs_stop=s.rs_stop.astype(i8), dep_time=s.dep_time.astype(f8),
                      rs_arrival=s.rs_arrival.astype(f8), rs_departure=s.rs_departure.astype(f8))
        try:
            data = format_events(**kw, level=6 if w.compressed else 0, threads=_EVENTS_THREADS)
        except FallBack:
            continue
        w.write_raw(data)
        done.append(w)
    return done


# the compiled events writer (tests turn it off to compare with Python's)
_EVENTS_FAST = True
_EVENTS_THREADS = min(8, os.cpu_count() or 1)


def _dispatch_chunk(fns, act_types, nodes, modes, dist, persons, links, times, transit,
                    ev_time, ev_kind, ev_person, ev_ref, walks=None):
    walked = walks[0] if walks is not None else None
    for t, kind, p, a in zip(ev_time, ev_kind, ev_person, ev_ref):
        t = times.setdefault(t, t)
        p = persons[p]
        if kind == EV_LINK_ENTER:
            e = LinkEnter(t, p, links[a])
        elif kind == EV_LINK_LEAVE:
            e = LinkLeave(t, p, links[a])
        elif kind == EV_ACT_START:
            e = ActivityStart(t, p, act_types[a], nodes[a])
        elif kind == EV_ACT_END:
            e = ActivityEnd(t, p, act_types[a], nodes[a])
        elif kind == EV_DEPARTURE:
            e = PersonDeparture(t, p, walks[1] if walked and walked[a] else modes[a], nodes[a + p])
        elif kind == EV_ARRIVAL:
            if walked and walked[a]:  # the egress walk ends
                on_teleport = walks[4][4]
                if on_teleport:
                    tel = Teleportation(t, p, walks[1], walks[3][a])
                    for fn in on_teleport:
                        fn(tel)
                e = PersonArrival(t, p, walks[1], nodes[a + p + 1])
            else:
                e = PersonArrival(t, p, modes[a], nodes[a + p + 1])
        elif kind == EV_ACCESS or kind == EV_EGRESS:
            _walk_events(kind, t, p, a, modes, nodes, walks)
            continue
        elif kind == EV_TELEPORT:
            e = Teleportation(t, p, modes[a], dist[a])
        else:
            e = _transit_event(kind, t, p, a, persons, links, transit)
        for fn in fns[kind]:
            fn(e)


def _walk_events(kind, t, p, leg, modes, nodes, walks):
    """MATSim's events where a walk to the network ends (``EV_ACCESS``: the
    walk's teleport and arrival, the stage activity, the vehicle's
    departure) or one from it starts (``EV_EGRESS``: the vehicle's arrival,
    the stage activity, the walk's departure)."""
    _, walk_mode, access_distance, _, (on_start, on_end, on_dep, on_arr, on_tel) = walks
    mode = modes[leg]
    stage = f"{mode} interaction"
    if kind == EV_ACCESS:
        node = nodes[leg + p]
        if on_tel:
            e = Teleportation(t, p, walk_mode, access_distance[leg])
            for fn in on_tel:
                fn(e)
        arrival, then = walk_mode, mode
    else:
        node = nodes[leg + p + 1]
        arrival, then = mode, walk_mode
    for fns, e in ((on_arr, PersonArrival), (on_start, ActivityStart), (on_end, ActivityEnd),
                   (on_dep, PersonDeparture)):
        if fns:
            if e is PersonArrival:
                ev = e(t, p, arrival, node)
            elif e is PersonDeparture:
                ev = e(t, p, then, node)
            else:
                ev = e(t, p, stage, node)
            for fn in fns:
                fn(ev)


def _transit_event(kind, t, p, a, persons, links, transit):
    rs_stop, dep_time, rs_arr, rs_dep = transit
    if kind == EV_VEH_LINK_ENTER:
        return TransitVehicleLinkEnter(t, p, links[a])
    if kind == EV_VEH_LINK_LEAVE:
        return TransitVehicleLinkLeave(t, p, links[a])
    if kind == EV_ENTER_VEH:
        return PersonEntersVehicle(t, p, persons[a])
    if kind == EV_LEAVE_VEH:
        return PersonLeavesVehicle(t, p, persons[a])
    if kind == EV_WAITING:
        return AgentWaitingForPt(t, p, rs_stop[a])
    if kind == EV_VEH_ARRIVE:
        return VehicleArrivesAtFacility(t, p, rs_stop[a], t - (dep_time[p] + rs_arr[a]))
    if kind == EV_VEH_DEPART:
        return VehicleDepartsAtFacility(t, p, rs_stop[a], t - (dep_time[p] + rs_dep[a]))
    return TransitDriverStarts(t, p)


# ---------------------------------------------------------------- kernel


def ceil_step(t: float) -> int:
    """The first whole second at or after ``t`` (tolerating float noise)."""
    return math.ceil(t - EPS)


def run_kernel(*, free_steps, headway, storage, act_offsets, act_end_time, act_duration,
               leg_network, leg_teleport_steps, route_offsets, route_links,
               stuck_time, end_time, event_mask,
               network_vehicles, leg_transit, ride_offsets, ride_board, ride_alight,
               walk_before_steps, walk_after_steps, rs_stop, rs_link_pos, rs_await,
               stop_blocking, trip_k0, trip_k1, trip_start_step, trip_stop_offsets,
               trip_stop_arr_step, trip_stop_dep_step, trip_link_offsets, trip_links,
               trip_link_steps, trip_capacity, trip_pce, trip_access_steps,
               trip_egress_steps, trip_parallel, door_open_steps, door_close_steps,
               trip_network, rs_network,
               junction_delay=0, plan_weight=None, leg_pce=None, leg_class=None,
               class_free_steps=None, leg_access_steps=None, leg_egress_steps=None,
               passing=0, kw=0, hole_steps=None, inflow_headway=None):
    """The reference kernel. ``rust/mobslim-hermes/src/lib.rs`` is a line-for-line port.

    Returns ``(act_start, act_end, leg_departure, leg_arrival, link_enter,
    stuck, ev_time, ev_code, stuck_leg, stuck_link, last_time, ride_wait_start,
    ride_board, ride_alight, ride_trip, stop_arrival, stop_departure)``:

    * the trajectory arrays (``NaN`` = did not happen; a leg's departure and
      arrival include its walks to and from the network); ``link_enter`` covers
      the plans' route links followed, in network mode, by the trips' links;
    * the recorded events (kinds in ``event_mask``), one entry per event in
      the order they happened: ``ev_code = kind << 58 | person << 29 | ref``,
      where ``ref`` is the activity, leg, link, route stop or trip the event
      refers to (for vehicle events, ``person`` is the trip);
    * for each stuck person, in person order, the leg and link they were on
      (``-1`` = none), and the time the run ended (``last_time``), when they
      count as stuck;
    * the ride arrays and the per trip stop times.

    Transit follows the QSim's rules (:mod:`mobslim.mobsim._transit`) in
    whole seconds. Vehicles ``0 .. n_plans - 1`` are the persons and
    ``n_plans + d`` is trip ``d``. Stop departures run after every other
    entry of their second (the QSim's "late" entries), so passengers
    arriving in the same second still board.
    """
    def ints(a):
        return np.asarray(a).tolist()

    free_steps, headway, storage = ints(free_steps), ints(headway), ints(storage)
    act_offsets, act_end_time = ints(act_offsets), ints(act_end_time)
    act_duration, leg_network = ints(act_duration), ints(leg_network)
    leg_teleport_steps, route_offsets = ints(leg_teleport_steps), ints(route_offsets)
    route_links = ints(route_links)
    leg_transit, ride_offsets = ints(leg_transit), ints(ride_offsets)
    ride_board, ride_alight = ints(ride_board), ints(ride_alight)
    walk_before_steps, walk_after_steps = ints(walk_before_steps), ints(walk_after_steps)
    rs_stop, rs_link_pos, rs_await = ints(rs_stop), ints(rs_link_pos), ints(rs_await)
    stop_blocking, trip_k0, trip_k1 = ints(stop_blocking), ints(trip_k0), ints(trip_k1)
    trip_start_step, trip_stop_offsets = ints(trip_start_step), ints(trip_stop_offsets)
    trip_stop_arr_step, trip_stop_dep_step = ints(trip_stop_arr_step), ints(trip_stop_dep_step)
    trip_link_offsets, trip_links = ints(trip_link_offsets), ints(trip_links)
    trip_link_steps, trip_capacity = ints(trip_link_steps), ints(trip_capacity)
    trip_pce, trip_access_steps = ints(trip_pce), ints(trip_access_steps)
    trip_egress_steps, trip_parallel = ints(trip_egress_steps), ints(trip_parallel)
    finite_stuck = math.isfinite(stuck_time)
    net_veh = bool(network_vehicles)  # any trip on the network
    trip_network, rs_network = ints(trip_network), ints(rs_network)

    n_plans, n_links = len(act_offsets) - 1, len(free_steps)
    n_legs = len(leg_network)
    leg_pce = [1.0] * n_legs if leg_pce is None else ints(leg_pce)
    leg_class = [0] * n_legs if leg_class is None else ints(leg_class)
    class_free = [free_steps]
    if class_free_steps is not None:
        flat = ints(class_free_steps)
        class_free += [flat[c * n_links:(c + 1) * n_links] for c in range(1, len(flat) // n_links)]
    leg_access = [] if leg_access_steps is None else ints(leg_access_steps)
    leg_egress = [] if leg_egress_steps is None else ints(leg_egress_steps)
    has_walks = len(leg_access) > 0
    n_trips = len(trip_k0)
    n_plan_links = len(route_links)
    n_veh = n_plans + n_trips
    tr_rstart = [0] * n_trips  # trip d's first route position (network mode)
    if net_veh:
        tr_rstart = [n_plan_links + o for o in trip_link_offsets[:-1]]
        route_links = route_links + trip_links
    nan = math.nan
    t_act_start = [nan] * len(act_end_time)
    t_act_end = [nan] * len(act_end_time)
    t_dep = [nan] * len(leg_network)
    t_arr = [nan] * len(leg_network)
    t_enter = [nan] * len(route_links)
    t_stuck = [False] * n_plans

    # persons
    a_act = act_offsets[:-1]  # current (or last) activity
    a_last = [o - 1 for o in act_offsets[1:]]
    a_leg = [-1] * n_plans
    a_done = [False] * n_plans
    a_ride = [0] * n_plans  # current pt ride
    a_ride_end = [0] * n_plans
    # vehicles (persons, then trips)
    a_rpos = [0] * n_veh  # position of the current route link
    a_rend = [0] * n_veh
    a_link = [-1] * n_veh
    a_blocked: list = [None] * n_veh  # blocked from departing since
    a_waiting = [-1] * n_veh  # registered as a waiter on this link
    # each person's weight (default 1): their places in a transit vehicle,
    # and a multiple of their vehicle's PCE
    weight = [1.0] * n_plans if plan_weight is None else [float(x) for x in ints(plan_weight)]
    # per vehicle: the PCE on the road (a person's: the current leg's
    # vehicle's times their weight), then the trips'; and a person's
    # free-flow time per link (the current leg's vehicle's)
    v_pce = weight + trip_pce
    v_free = [free_steps] * n_plans
    # links
    link_dynamics = "passing" if passing else "fifo"
    l_queue = [link_queue(link_dynamics, 1) for _ in range(n_links)]  # (vehicle, earliest exit)
    l_occ = [0.0] * n_links  # PCE on the link (incl. trips pulled into a stop)
    l_nft = [0.0] * n_links  # next free flow slot (unrounded)
    l_waiters = [deque() for _ in range(n_links)]  # (is_link, link or vehicle)
    l_departing = [deque() for _ in range(n_links)]  # vehicles blocked departing, FIFO
    l_blocked: list = [None] * n_links  # head blocked downstream since
    l_waiting = [-1] * n_links  # head registered as a waiter on this link
    l_pending: list = [None] * n_links  # scheduled try-leave time
    # kinematic waves: per link, the holes on their way upstream (arrival,
    # PCE), oldest first; the inflow zero time (see _common.Inflow); and the
    # scheduled wake-up of its waiters
    kw = bool(kw)
    if kw:
        hole_steps, inflow_headway = ints(hole_steps), ints(inflow_headway)
    # storage in use is l_occ - l_rel, the PCE ever entered less the PCE of
    # the holes released: both only grow, so whenever the compiled kernel
    # releases its holes (lazily) the comparisons come out the same
    l_holes = [deque() for _ in range(n_links)] if kw else []
    l_rel = [0.0] * n_links if kw else []
    l_izero = [-math.inf] * n_links if kw else []
    l_kwake: list = [None] * n_links if kw else []
    # rides
    n_rides = len(ride_board)
    t_wait = [nan] * n_rides
    t_board = [nan] * n_rides
    t_alight = [nan] * n_rides
    r_trip = [-1] * n_rides
    waiting: list = [None] * len(rs_stop)  # per route stop: deque of persons
    at_stop: list = [None] * len(rs_stop)  # per route stop: trips there
    # trips
    tr_next = list(trip_k0)  # next route stop to serve
    tr_onboard: list = [[] for _ in range(n_trips)]
    tr_load = [0.0] * n_trips  # the onboard passengers' weights
    tr_visit = [-1] * n_trips  # route stop being served (network mode)
    tr_state = [0] * n_trips
    tr_token = [0] * n_trips
    tr_alight_q: list = [deque() for _ in range(n_trips)]
    tr_alight_busy = [False] * n_trips
    tr_board_busy = [False] * n_trips
    tr_boarding = [-1] * n_trips
    tr_pulled = [False] * n_trips
    t_stop_arr = [nan] * trip_stop_offsets[-1]
    t_stop_dep = [nan] * trip_stop_offsets[-1]

    rec = [bool(event_mask & (1 << k)) for k in range(N_EVENT_KINDS)]
    ev_time, ev_code = [], []

    def record(kind, p, ref):
        ev_time.append(now)
        ev_code.append(kind << _KIND_SHIFT | p << _PERSON_SHIFT | ref)

    # agenda: second -> entries in push order (and "late" entries, run after
    # the others of their second), and a heap of the seconds
    buckets: dict[int, list] = {}
    lates: dict[int, list] = {}
    seconds: list[int] = []
    now = 0

    def schedule(t, kind, obj):
        bucket = buckets.get(t)
        if bucket is None:
            bucket = buckets[t] = []
            if t not in lates:
                heapq.heappush(seconds, t)
        bucket.append((kind, obj))

    def schedule_late(t, kind, obj):
        bucket = lates.get(t)
        if bucket is None:
            bucket = lates[t] = []
            if t not in buckets:
                heapq.heappush(seconds, t)
        bucket.append((kind, obj))

    def planned_end(a, start):
        e = act_end_time[a]
        if e == e:
            return start if start > e else ceil_step(e)
        d = act_duration[a]
        if d == d:
            return max(start, ceil_step(start + d))
        return None

    # -- activities and legs ------------------------------------------------
    def end_activity(p):
        a = a_act[p]
        t_act_end[a] = now
        if rec[EV_ACT_END]:
            record(EV_ACT_END, p, a)
        leg = a - p
        a_leg[p] = leg
        t_dep[leg] = now
        if rec[EV_DEPARTURE]:
            record(EV_DEPARTURE, p, leg)
        if has_walks and leg_access[leg] >= 0:  # walks to the network first
            schedule(now + leg_access[leg], _ACCESS_DONE, p)
            return
        start_leg(p, leg)

    def access_done(p):
        leg = a_leg[p]
        if rec[EV_ACCESS]:
            record(EV_ACCESS, p, leg)
        start_leg(p, leg)

    def start_leg(p, leg):
        """The leg proper: drive, ride pt or teleport."""
        if leg_network[leg]:
            v_pce[p] = leg_pce[leg] * weight[p]
            v_free[p] = class_free[leg_class[leg]]
            r0, r1 = route_offsets[leg], route_offsets[leg + 1]
            if r0 == r1:
                leg_done(p)
                return
            a_rpos[p], a_rend[p] = r0, r1
            try_depart(p, False)
        elif leg_transit[leg]:
            pt_depart(p)
        else:
            schedule(now + leg_teleport_steps[leg], _TELEPORT_ARRIVE, p)

    def leg_done(p):
        """The vehicle's leg (or teleport) ends: arrive, or walk from the network first."""
        leg = a_leg[p]
        if has_walks and leg_egress[leg] >= 0:
            if rec[EV_EGRESS]:
                record(EV_EGRESS, p, leg)
            schedule(now + leg_egress[leg], _EGRESS_DONE, p)
            return
        arrive(p)

    def teleport_arrive(p):
        if rec[EV_TELEPORT]:
            record(EV_TELEPORT, p, a_leg[p])
        leg_done(p)

    def arrive(p):
        leg = a_leg[p]
        t_arr[leg] = now
        if rec[EV_ARRIVAL]:
            record(EV_ARRIVAL, p, leg)
        a_leg[p] = -1
        if junction_delay:  # the activity starts one second later
            schedule(now + 1, _ACT_START, p)
        else:
            start_activity(p)

    def start_activity(p):
        a = a_act[p] = a_act[p] + 1
        t_act_start[a] = now
        if rec[EV_ACT_START]:
            record(EV_ACT_START, p, a)
        if a == a_last[p]:
            a_done[p] = True
            return
        t = planned_end(a, now)
        if t is not None:
            schedule(t, _ACT_END, p)

    # -- departing onto the first link --------------------------------------
    def try_depart_event(v):
        if a_blocked[v] is not None:  # ignore stale wake-ups
            try_depart(v, False)

    def force_depart(v):
        since = a_blocked[v]
        if since is not None and now >= ceil_step(since + stuck_time):
            try_depart(v, True)

    def try_depart(v, force):
        link = route_links[a_rpos[v]]
        line = l_departing[link]
        if line and line[0] != v:  # others are waiting to depart here
            line.append(v)
            return
        if force or has_space(link):
            a_blocked[v] = None
            a_waiting[v] = -1
            if line:  # it was the front of the line: the next one tries now
                line.popleft()
            enter_link(v, link)
            if line:
                try_depart(line[0], False)
            return
        if not line:
            line.append(v)
        was_blocked = a_blocked[v] is not None
        if not was_blocked:
            a_blocked[v] = now
            if finite_stuck:
                schedule(ceil_step(now + stuck_time), _FORCE_DEPART, v)
        if a_waiting[v] != link:
            a_waiting[v] = link
            if was_blocked:
                l_waiters[link].appendleft((False, v))
            else:
                l_waiters[link].append((False, v))
            if kw:
                kw_arm(link)

    # -- links --------------------------------------------------------------
    def enter_link(v, link):
        t_enter[a_rpos[v]] = now
        if v < n_plans:
            if rec[EV_LINK_ENTER]:
                record(EV_LINK_ENTER, v, link)
            earliest = now + v_free[v][link]
            if junction_delay and a_rpos[v] + 1 < a_rend[v]:  # crosses a junction after it
                earliest += 1
        else:
            if rec[EV_VEH_LINK_ENTER]:
                record(EV_VEH_LINK_ENTER, v - n_plans, link)
            earliest = now + trip_link_steps[a_rpos[v] - n_plan_links] + jd(v)
        a_link[v] = link
        l_occ[link] += v_pce[v]
        queue = l_queue[link]
        entry = (v, earliest)
        queue.append(entry)
        if queue[0] is entry:  # the new head (passing: perhaps overtaking)
            schedule_link(link, head_time(link))

    def jd(v):
        """The junction delay after vehicle ``v``'s current link (none after its last)."""
        return junction_delay if a_rpos[v] + 1 < a_rend[v] else 0

    def head_time(link):
        """When the head may act: its earliest exit, and also the next flow
        slot unless it is a trip about to serve a stop."""
        v, earliest = l_queue[link][0]
        if v >= n_plans and has_stop_here(v - n_plans):
            # it may have queued past the time it reaches the stop
            return max(earliest - jd(v), now)
        return max(earliest, ceil_step(l_nft[link]))

    def schedule_link(link, t):
        """Ensure exactly one pending try-leave at or before ``t``."""
        pending = l_pending[link]
        if pending is not None and pending <= t:
            return
        l_pending[link] = t
        schedule(t, _TRY_LEAVE, link)

    def try_leave_event(link):
        if l_pending[link] != now:
            return  # superseded by an earlier wake-up
        l_pending[link] = None
        try_leave(link, False)

    def force_leave(link):
        since = l_blocked[link]
        if since is not None and now >= ceil_step(since + stuck_time):
            try_leave(link, True)

    def try_leave(link, force):
        queue = l_queue[link]
        if not queue:
            return
        v, earliest = queue[0]
        if v >= n_plans and at_link_end(v - n_plans, link, earliest):
            return
        ready = max(earliest, ceil_step(l_nft[link]))
        if now < ready:
            schedule_link(link, ready)
            return
        next_pos = a_rpos[v] + 1
        if next_pos == a_rend[v]:  # leaving the last link: arrive
            pop_head(link, ready)
            if v < n_plans:
                leg_done(v)
            return
        nxt = route_links[next_pos]
        if force or (kw_accepts(nxt) if kw else l_occ[nxt] < storage[nxt]):
            pop_head(link, ready)
            a_rpos[v] = next_pos
            enter_link(v, nxt)
            if kw:  # from upstream: takes inflow capacity
                l_izero[nxt] = Inflow.take(l_izero[nxt], now, v_pce[v], inflow_headway[nxt])
            return
        # blocked by downstream storage: wait for space (or stuck time)
        was_blocked = l_blocked[link] is not None
        if not was_blocked:
            l_blocked[link] = now
            if finite_stuck:
                schedule(ceil_step(now + stuck_time), _FORCE_LEAVE, link)
        if l_waiting[link] != nxt:
            l_waiting[link] = nxt
            if was_blocked:
                l_waiters[nxt].appendleft((True, link))
            else:
                l_waiters[nxt].append((True, link))
            if kw:
                kw_arm(nxt)

    def pop_head(link, ready):
        queue = l_queue[link]
        v, earliest = queue.popleft()
        if v < n_plans:
            if rec[EV_LINK_LEAVE]:
                record(EV_LINK_LEAVE, v, link)
        elif rec[EV_VEH_LINK_LEAVE]:
            record(EV_VEH_LINK_LEAVE, v - n_plans, link)
        a_link[v] = -1
        if kw:  # the space reaches the upstream end later, as a hole
            push_hole(link, v_pce[v])
        else:
            l_occ[link] -= v_pce[v]
        # left at its first possible second: count the next slot from the
        # unrounded time (no drift); held up: from now
        nft = l_nft[link]
        base = (earliest if earliest > nft else nft) if now == ready else now
        nft = l_nft[link] = base + headway[link] * v_pce[v]
        l_blocked[link] = None
        l_waiting[link] = -1
        if queue:
            schedule_link(link, head_time(link))
        if kw:
            if l_waiters[link]:
                kw_arm(link)
            return
        wake_one(link)

    def wake_one(link):
        """A slot was freed on ``link``: wake the first valid waiter."""
        waiters = l_waiters[link]
        while waiters:
            is_link, obj = waiters.popleft()
            if is_link:
                if l_waiting[obj] != link:
                    continue  # stale token
                l_waiting[obj] = -1
                schedule_link(obj, now)
            else:
                if a_waiting[obj] != link:
                    continue
                a_waiting[obj] = -1
                schedule(now, _TRY_DEPART, obj)
            return

    # -- kinematic waves ----------------------------------------------------
    def has_space(link):
        """Whether ``link`` has storage left (kinematic waves: counting the
        holes that reached its upstream end)."""
        if not kw:
            return l_occ[link] < storage[link]
        release_holes(link)
        return l_occ[link] - l_rel[link] < storage[link]

    def release_holes(link):
        holes = l_holes[link]
        while holes and holes[0][0] <= now:
            l_rel[link] += holes.popleft()[1]

    def push_hole(link, pce):
        """A vehicle of ``pce`` leaves ``link`` now: a hole starts back upstream."""
        if pce == 0.0:
            return  # a probe frees nothing
        release_holes(link)
        l_holes[link].append((now + hole_steps[link], pce))

    def kw_accepts(link):
        """Whether ``link`` takes a vehicle from upstream now: storage, and
        inflow capacity."""
        return has_space(link) and Inflow.accepts(l_izero[link], now)

    def kw_ready(link):
        """The second from which ``link`` may take a vehicle from upstream,
        or None until a vehicle leaves it (full, no holes on their way)."""
        t = now
        if not has_space(link):
            holes = l_holes[link]
            if not holes:
                return None
            t = holes[0][0]
        if not Inflow.accepts(l_izero[link], now):
            t = max(t, inflow_ready(l_izero[link]))
        return t

    def kw_arm(link):
        """Ensure a wake-up of ``link``'s waiters when it may next take a vehicle."""
        t = kw_ready(link)
        if t is None:
            return
        pending = l_kwake[link]
        if pending is not None and pending <= t:
            return
        l_kwake[link] = t
        schedule(t, _KW_WAKE, link)

    def kw_wake(link):
        """Wake the first valid waiter if ``link`` takes a vehicle now, and
        then (in this second, after it) look again for the next one."""
        if l_kwake[link] != now:
            return  # superseded by an earlier wake-up
        l_kwake[link] = None
        if kw_ready(link) == now:
            wake_one(link)
        if l_waiters[link]:
            kw_arm(link)

    # -- passengers ---------------------------------------------------------
    def pt_depart(p):
        leg = a_leg[p]
        r0, r1 = ride_offsets[leg], ride_offsets[leg + 1]
        if r0 == r1:  # walk only
            schedule(now + walk_after_steps[leg], _PAX_ARRIVE, p)
            return
        a_ride[p], a_ride_end[p] = r0, r1
        schedule(now + walk_before_steps[r0], _PAX_AT_STOP, p)

    def pax_at_stop(p):
        r = a_ride[p]
        k = ride_board[r]
        t_wait[r] = now
        if rec[EV_WAITING]:
            record(EV_WAITING, p, k)
        trips = at_stop[k]
        if not rs_network[k]:  # vehicles on the timetable
            if trips:
                for d in trips:
                    if tr_load[d] < trip_capacity[d]:
                        tr_load[d] += weight[p]
                        board(d, p)
                        return
            wait(k, p)
            return
        wait(k, p)
        if trips:
            for d in trips:
                if serve_new_boarder(d):
                    return

    def wait(k, p):
        q = waiting[k]
        if q is None:
            q = waiting[k] = deque()
        q.append(p)

    def board(d, p):
        r = a_ride[p]
        t_board[r] = now
        r_trip[r] = d
        tr_onboard[d].append(p)
        if rec[EV_ENTER_VEH]:
            record(EV_ENTER_VEH, p, d)

    def alight(d, p):
        r = a_ride[p]
        t_alight[r] = now
        tr_onboard[d].remove(p)
        tr_load[d] -= weight[p]
        if rec[EV_LEAVE_VEH]:
            record(EV_LEAVE_VEH, p, d)
        if r + 1 < a_ride_end[p]:
            a_ride[p] = r + 1
            schedule(now + walk_before_steps[r + 1], _PAX_AT_STOP, p)
        else:
            schedule(now + walk_after_steps[a_leg[p]], _PAX_ARRIVE, p)

    def alighters(d, k):
        return [p for p in tr_onboard[d] if ride_alight[a_ride[p]] == k]

    # -- trips: common ------------------------------------------------------
    def trip_start(d):
        if rec[EV_DRIVER_START]:
            record(EV_DRIVER_START, d, 0)
        if trip_network[d]:
            v = n_plans + d
            a_rpos[v] = tr_rstart[d]
            a_rend[v] = tr_rstart[d] + trip_link_offsets[d + 1] - trip_link_offsets[d]
            try_depart(v, False)
        else:
            schedule(max(now, trip_stop_arr_step[trip_stop_offsets[d]]), _STOP_ARRIVE, d)

    def record_arrival(d, k):
        t_stop_arr[trip_stop_offsets[d] + k - trip_k0[d]] = now
        if rec[EV_VEH_ARRIVE]:
            record(EV_VEH_ARRIVE, d, k)
        trips = at_stop[k]
        if trips is None:
            at_stop[k] = [d]
        else:
            trips.append(d)

    def stop_depart(item):
        d, token = item
        if token != tr_token[d]:
            return
        if trip_network[d] and tr_state[d] != _CLOSED:
            return
        k = tr_next[d]
        j = trip_stop_offsets[d] + k - trip_k0[d]
        t_stop_dep[j] = now
        if rec[EV_VEH_DEPART]:
            record(EV_VEH_DEPART, d, k)
        at_stop[k].remove(d)
        tr_next[d] = k + 1
        tr_visit[d] = -1
        tr_state[d] = 0
        if not trip_network[d]:
            if k + 1 < trip_k1[d]:
                schedule(max(now, trip_stop_arr_step[j + 1]), _STOP_ARRIVE, d)
            return
        if has_stop_here(d):  # several stops on one link
            reach_stop(d)
            return
        v = n_plans + d
        link = route_links[a_rpos[v]]
        # it leaves the link from now, crossing a junction one second later
        earliest = now + jd(v)
        if tr_pulled[d]:  # back from the stop into the lane, as its head
            tr_pulled[d] = False
            l_queue[link].appendleft((v, earliest))
            l_blocked[link] = None
            l_waiting[link] = -1
        else:
            l_queue[link][0] = (v, earliest)
        schedule_link(link, max(earliest, ceil_step(l_nft[link])))

    # -- trips: schedule mode -----------------------------------------------
    def sched_arrive(d):
        k = tr_next[d]
        record_arrival(d, k)
        for p in alighters(d, k):
            alight(d, p)
        q = waiting[k]
        while q and tr_load[d] < trip_capacity[d]:
            p = q.popleft()
            tr_load[d] += weight[p]
            board(d, p)
        tr_token[d] += 1
        t = trip_stop_dep_step[trip_stop_offsets[d] + k - trip_k0[d]]
        schedule_late(max(now, t), _STOP_DEPART, (d, tr_token[d]))

    # -- trips: network mode ------------------------------------------------
    def has_stop_here(d):
        k = tr_next[d]
        return k < trip_k1[d] and rs_link_pos[k] == a_rpos[n_plans + d] - tr_rstart[d]

    def at_link_end(d, link, earliest):
        """``try_leave`` hook for trip ``d`` at the head of ``link``: ``True``
        if it is (now) serving a stop instead of leaving."""
        if tr_visit[d] >= 0:
            return True
        if not has_stop_here(d):
            return False
        reach = earliest - jd(n_plans + d)  # it serves stops on reaching the link's end
        if now < reach:
            schedule_link(link, reach)
            return True
        if not stop_blocking[rs_stop[tr_next[d]]]:
            queue = l_queue[link]
            queue.popleft()  # into the stop: off the lane, still in storage
            tr_pulled[d] = True
            if queue:
                schedule_link(link, head_time(link))
        reach_stop(d)
        return True

    def reach_stop(d):
        k = tr_next[d]
        tr_visit[d] = k
        record_arrival(d, k)
        tr_alight_q[d] = deque(alighters(d, k))
        if tr_alight_q[d] or boarders(d):
            open_doors(d)
        else:
            ready(d)

    def boarders(d):
        q = waiting[tr_visit[d]]
        if not q:
            return False
        return tr_load[d] - sum(weight[p] for p in tr_alight_q[d]) < trip_capacity[d]

    def open_doors(d):
        tr_state[d] = _OPENING
        tr_token[d] += 1
        schedule(now + door_open_steps, _DOOR_OPEN, (d, tr_token[d]))

    def door_open(item):
        d, token = item
        if token != tr_token[d] or tr_state[d] != _OPENING:
            return
        tr_state[d] = _OPEN
        next_alight(d)
        if trip_parallel[d] or not tr_alight_busy[d]:
            next_board(d)
        maybe_close(d)

    def next_alight(d):
        busy = tr_alight_busy[d] = bool(tr_alight_q[d])
        if busy:
            schedule(now + trip_egress_steps[d], _ALIGHT_DONE, d)

    def alight_done(d):
        alight(d, tr_alight_q[d].popleft())
        next_alight(d)
        if not trip_parallel[d] and not tr_alight_busy[d] and not tr_board_busy[d]:
            next_board(d)
        maybe_close(d)

    def next_board(d):
        if boarders(d):
            p = waiting[tr_visit[d]].popleft()
            tr_load[d] += weight[p]
            tr_board_busy[d] = True
            tr_boarding[d] = p
            schedule(now + trip_access_steps[d], _BOARD_DONE, d)
        else:
            tr_board_busy[d] = False

    def board_done(d):
        p = tr_boarding[d]
        tr_boarding[d] = -1
        board(d, p)
        next_board(d)
        maybe_close(d)

    def maybe_close(d):
        if tr_state[d] == _OPEN and not tr_alight_busy[d] and not tr_board_busy[d]:
            tr_state[d] = _CLOSING
            schedule(now + door_close_steps, _DOOR_CLOSE, d)

    def door_close(d):
        if tr_state[d] == _CLOSING:
            ready(d)

    def ready(d):
        """Doors closed and nobody to serve: depart (or await the departure)."""
        if boarders(d):
            open_doors(d)
            return
        tr_state[d] = _CLOSED
        k = tr_visit[d]
        t = now
        if rs_await[k]:
            t = max(now, trip_stop_dep_step[trip_stop_offsets[d] + k - trip_k0[d]])
        tr_token[d] += 1
        schedule_late(t, _STOP_DEPART, (d, tr_token[d]))

    def serve_new_boarder(d):
        """A passenger joined the line at trip ``d``'s stop. ``True`` if it takes them."""
        if not boarders(d):
            return False
        state = tr_state[d]
        if state == _OPEN:
            if not tr_board_busy[d] and (trip_parallel[d] or not tr_alight_busy[d]):
                next_board(d)
            return True
        if state == _CLOSED:
            open_doors(d)
            return True
        return state == _OPENING or state == _CLOSING

    # -- main loop ----------------------------------------------------------
    for d in range(n_trips):  # trips first, as the QSim schedules them
        schedule(max(0, trip_start_step[d]), _TRIP_START, d)
    for p in range(n_plans):
        if a_act[p] == a_last[p]:
            a_done[p] = True
            continue
        t = planned_end(a_act[p], 0)
        if t is not None:
            schedule(t, _ACT_END, p)

    handlers = (end_activity, try_leave_event, force_leave, try_depart_event,
                force_depart, teleport_arrive, trip_start, sched_arrive, stop_depart,
                door_open, alight_done, board_done, door_close, pax_at_stop, arrive,
                start_activity, access_done, arrive, kw_wake)
    while seconds:
        if seconds[0] > end_time:
            break
        now = heapq.heappop(seconds)
        bucket = buckets.setdefault(now, [])
        late = lates.setdefault(now, [])
        i = j = 0
        while True:  # entries pushed for `now` while draining are appended
            while i < len(bucket):
                kind, obj = bucket[i]
                i += 1
                handlers[kind](obj)
            if j == len(late):
                break
            kind, obj = late[j]
            j += 1
            handlers[kind](obj)
        del buckets[now], lates[now]

    if math.isfinite(end_time):
        now = max(now, end_time)
    stuck_leg, stuck_link = [], []
    for p in range(n_plans):
        if not a_done[p]:
            t_stuck[p] = True
            stuck_leg.append(a_leg[p])
            stuck_link.append(a_link[p])

    f8, i8 = np.float64, np.int64
    return (np.array(t_act_start, f8), np.array(t_act_end, f8), np.array(t_dep, f8),
            np.array(t_arr, f8), np.array(t_enter, f8), np.array(t_stuck, bool),
            np.array(ev_time, f8), np.array(ev_code, i8), np.array(stuck_leg, i8),
            np.array(stuck_link, i8), float(now), np.array(t_wait, f8),
            np.array(t_board, f8), np.array(t_alight, f8), np.array(r_trip, i8),
            np.array(t_stop_arr, f8), np.array(t_stop_dep, f8))
