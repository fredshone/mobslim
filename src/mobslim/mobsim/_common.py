"""Helpers shared by the Python mobsims (``QSim``, ``AgentSim``).

Keeping the link parameters, route validation and event dispatch in one place
means the two simulations cannot drift apart on the queue model itself, only
on how they schedule it.
"""

import copy
import dataclasses
import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from mobslim.mobsim.base import SimulationError
from mobslim.network import Network
from mobslim.planbatch import PlanBatch
from mobslim.scenario import Scenario

EPS = 1e-9

# How whole-second mobsims round road (free-speed) and teleport times.
ROUNDINGS = ("nearest", "down")


def check_timing(sim: str, continuous_time: bool, junction_delays: bool, rounding: str, *,
                 continuous: bool, whole: bool) -> None:
    """Validate a mobsim's timing parameters (``ValueError`` if ``sim`` cannot
    run them).

    * ``continuous_time``: exact (fractional) times, or whole seconds;
    * ``junction_delays``: a vehicle crosses into its next link one second
      after it could leave its link, and an activity starts one second after
      the arrival (MATSim's QSim and matsim-rust step this way);
    * ``rounding``: how road and teleport times become whole seconds,
      ``"nearest"`` (half up) or ``"down"``; whole seconds only.
    """
    if rounding not in ROUNDINGS:
        raise ValueError(f"rounding must be one of {ROUNDINGS}, not {rounding!r}.")
    if continuous_time and not continuous:
        raise ValueError(f"{sim} runs in whole seconds only (continuous_time=False); "
                         "QSim and AgentSim run in continuous time.")
    if not continuous_time and not whole:
        raise ValueError(f"{sim} runs in continuous time only (continuous_time=True); "
                         "QSim, AgentSim, HermesSim, PSim and DSim run in whole seconds.")
    if continuous_time and rounding != "nearest":
        raise ValueError("rounding applies to whole seconds only (continuous_time=False).")
    if not isinstance(junction_delays, bool) or not isinstance(continuous_time, bool):
        raise ValueError("continuous_time and junction_delays must be True or False.")


def round_steps(x, rounding: str) -> np.ndarray:
    """Times in seconds as whole seconds: ``"nearest"`` rounds half up,
    ``"down"`` rounds down."""
    x = np.asarray(x, dtype=float)
    if rounding == "nearest":
        return np.floor(x + 0.5).astype(np.int64)
    return np.floor(x + EPS).astype(np.int64)


def ceil_step(t: float) -> int:
    """The first whole second at or after ``t`` (tolerating float noise)."""
    return math.ceil(t - EPS)


def link_parameters(
    net: Network,
    flow_capacity_factor: float,
    storage_capacity_factor: float,
    effective_cell_size: float,
    traffic_dynamics: str = "queue",
) -> tuple[list[float], list[float], list[float]]:
    """``(free_time, headway, storage)`` per link, as Python lists.

    * free-speed time: ``length / freespeed`` [s]
    * headway: ``1 / (capacity * flow_capacity_factor)`` [s/veh], capacity per
      link (not per lane) in veh/h, fractional (no rounding)
    * storage: ``length * lanes / effective_cell_size * storage_capacity_factor``
      [veh], at least enough not to restrict the link's own flow, and at least 1;
      with kinematic waves also at least ``capacity * (free-speed time + hole
      time)``, so the holes do not restrict it either (MATSim's
      ``calculateStorageCapacity``)
    """
    cap_per_s = net.capacity / 3600.0 * flow_capacity_factor
    free_time = net.free_speed_travel_times()
    storage = net.length * net.lanes / effective_cell_size * storage_capacity_factor
    storage = np.maximum(np.maximum(storage, free_time * cap_per_s), 1.0)
    if traffic_dynamics == "kinematic_waves":
        storage = np.maximum(storage, cap_per_s * (free_time + net.length / HOLE_SPEED))
    return free_time.tolist(), (1.0 / cap_per_s).tolist(), storage.tolist()


# How a link's freed space reaches its upstream end: "queue" (at once, MATSim's
# default) or "kinematic_waves" (MATSim's: a hole travels back at HOLE_SPEED,
# and an inflow capacity limits entries)
TRAFFIC_DYNAMICS = ("queue", "kinematic_waves")
HOLE_SPEED = 15.0 / 3.6  # m/s (MATSim's HOLE_SPEED_KM_H)


def check_traffic_dynamics(sim: str, traffic_dynamics: str, kinematic_waves: bool = True) -> None:
    """``ValueError`` if ``sim`` cannot run ``traffic_dynamics``."""
    if traffic_dynamics not in TRAFFIC_DYNAMICS:
        raise ValueError(f"traffic_dynamics must be one of {TRAFFIC_DYNAMICS}, "
                         f"not {traffic_dynamics!r}.")
    if traffic_dynamics == "kinematic_waves" and not kinematic_waves:
        raise ValueError(f"{sim} has queue traffic dynamics only (traffic_dynamics='queue'); "
                         "QSim, HermesSim, PSim and DSim also run 'kinematic_waves'.")


def kinematic_wave_parameters(net: Network,
                              effective_cell_size: float) -> tuple[np.ndarray, np.ndarray]:
    """``(hole_time, inflow_headway)`` per link, for kinematic waves.

    * hole time: ``length / HOLE_SPEED`` [s], how long the space a vehicle
      frees by leaving takes to reach the link's upstream end;
    * inflow headway: ``1 / inflow capacity`` [s/veh], the inflow capacity
      from the fundamental diagram, ``lanes / effective_cell_size /
      (1 / HOLE_SPEED + 1 / freespeed)`` [veh/s] (MATSim's
      ``INFLOW_FROM_FDIAG``, its default ``inflowCapacitySetting``). It is
      not scaled by the flow capacity factor: MATSim's ``QueueWithBuffer``
      does not scale it (2025.0 to 2027.0-2026w45), so in a sample it only
      binds on links whose flow capacity would allow more.
    """
    hole_time = net.length / HOLE_SPEED
    with np.errstate(divide="ignore"):
        inflow = net.lanes / effective_cell_size / (1.0 / HOLE_SPEED + 1.0 / net.freespeed)
        return hole_time, 1.0 / inflow


def inflow_ready(izero: float) -> int:
    """The first whole second a link with inflow zero time ``izero`` accepts
    a vehicle (see :class:`Inflow`): the first after ``izero``."""
    return math.floor(izero + EPS) + 1


class Inflow:
    """Kinematic waves' inflow capacity, MATSim's ``accumulatedInflowCap``,
    as one number per link: ``izero``, the time its accumulator is (or was)
    at zero on the way up. MATSim refills the accumulator at the inflow
    capacity ``r`` up to one second's worth (``r``), takes a vehicle while it
    is positive and then subtracts the vehicle's PCE (so it may go negative).
    With nodes moving before links, a check at second ``t`` sees the refill up
    to ``t - 1``; so the accumulator is ``r * (t - izero)``, positive (a
    vehicle may enter) when ``t > izero``, at most ``r`` when ``izero >= t -
    1``, and a vehicle of PCE ``p`` adds ``p / r`` to ``izero``.

    With 0.4 veh/s this takes vehicles at seconds 0, 2, 5, 7, 10, as MATSim.
    These are static helpers: the mobsims keep ``izero`` in their own arrays.
    """

    @staticmethod
    def accepts(izero: float, now: float) -> bool:
        """Whether a link with ``izero`` takes a vehicle at ``now`` (more
        than float noise after ``izero``, so an accumulator at zero refuses)."""
        return now > izero + EPS

    @staticmethod
    def take(izero: float, now: float, pce: float, inflow_headway: float) -> float:
        """``izero`` after a vehicle of ``pce`` enters at ``now``."""
        base = now - 1.0
        return (izero if izero > base else base) + pce * inflow_headway


def route_teleports(scenario: Scenario, plans: PlanBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legs of network modes the mobsim does not simulate (see
    :class:`~mobslim.modes.Modes`), teleported along their routes:
    ``(legs, travel_time, distance)`` per leg (time and distance ``0`` for
    other legs). The time is the leg's own travel time if it has one, else
    its route's, as in MATSim; the distance is the route's. Raises
    :class:`SimulationError` for such a leg with neither."""
    legs = plans.mode_legs({m for m in plans.modes if scenario.modes.is_teleported_network_mode(m)})
    time, distance = np.zeros(plans.n_legs), np.zeros(plans.n_legs)
    if legs.any():
        fixed, route_time = plans.leg_travel_time, plans.leg_route_time
        time[legs] = np.where(np.isnan(fixed[legs]), route_time[legs], fixed[legs])
        distance[legs] = np.where(plans.leg_routed[legs], plans.leg_route_distance[legs], 0.0)
        missing = np.flatnonzero(legs & np.isnan(time))
        if len(missing):
            leg = int(missing[0])
            person = scenario.population.ids.id(int(plans.plan_of_leg()[leg]))
            raise SimulationError(
                f"Person {person!r}: '{plans.modes[plans.leg_mode[leg]]}' leg is teleported along "
                "its route but has no route or travel time. Route plans before simulating "
                "(Controller.prepare does this).")
    return legs, time, distance


@dataclass(frozen=True, eq=False)
class LegVehicles:
    """The vehicle each leg drives on the network (MATSim's vehicle types).

    * ``pce``: its passenger car equivalents (storage and flow it takes),
      the mode's (``scenario.modes.pce``, default 1) or the person's own
      vehicle's (``scenario.person_pce``); 1 for legs off the network.
    * ``speed_class``: its maximum speed, as a class: ``class_speeds[c]``
      [m/s], the mode's (``scenario.modes.max_speeds``) or the person's own
      vehicle's (``scenario.person_vehicle_speeds``). Class 0 has none
      (``inf``): the links' free speeds. A vehicle takes at least
      ``length / min(free speed, maximum speed)`` on a link, as in MATSim.

    A person takes the vehicle of each leg's mode, so one plan may drive a
    car and ride a bike."""

    pce: np.ndarray  # float64 (n_legs,)
    speed_class: np.ndarray  # int64 (n_legs,)
    class_speeds: np.ndarray  # float64 (n_classes,), [0] = inf

    @property
    def n_classes(self) -> int:
        return len(self.class_speeds)

    def free_times(self, network: Network) -> np.ndarray:
        """``(n_classes, n_links)``: each class's free-flow time per link [s]."""
        base = network.free_speed_travel_times()
        out = np.empty((self.n_classes, network.n_links))
        out[0] = base
        length = np.asarray(network.length, dtype=float)
        for c in range(1, self.n_classes):
            out[c] = np.maximum(base, length / self.class_speeds[c])
        return out


def leg_vehicles(scenario: Scenario, plans: PlanBatch) -> LegVehicles:
    """Each leg's vehicle (see :class:`LegVehicles`)."""
    n = plans.n_legs
    modes = scenario.modes
    pce = np.ones(n)
    speed = np.full(n, np.inf)
    used = [m for m in plans.modes if m in modes.network_modes]
    if used:
        is_net = plans.network_legs(modes.network_modes)
        plan = None
        own = (scenario.person_pce, scenario.person_vehicle_speeds)
        for mode in used:
            legs = np.flatnonzero(is_net & (plans.leg_mode == plans.modes.index(mode)))
            if not len(legs):
                continue
            pce[legs] = modes.pce.get(mode, 1.0)
            speed[legs] = modes.max_speeds.get(mode, np.inf)
            for theirs, out in zip(own, (pce, speed)):
                col = theirs.get(mode)
                if col is None:
                    continue
                if plan is None:
                    plan = plans.plan_of_leg()
                v = np.asarray(col, dtype=float)[plan[legs]]
                known = ~np.isnan(v)
                out[legs[known]] = v[known]
    finite = np.unique(speed[np.isfinite(speed)])
    speed_class = np.where(np.isinf(speed), 0, np.searchsorted(finite, speed) + 1)
    return LegVehicles(pce, speed_class.astype(np.int64), np.concatenate([[np.inf], finite]))


@dataclass(frozen=True, eq=False)
class AccessEgress:
    """Walks to and from the network (MATSim's ``routing.accessEgressType =
    accessEgressModeToLink``), per leg.

    A leg routed on the network (a network mode's, simulated or teleported
    along its route) starts with a walk from its activity's coordinates to
    the nearest point of the link it leaves from, and ends with one from the
    nearest point of the link it arrives on to the next activity's
    coordinates (the activities' links, unless the leg's mode may not use
    them: :meth:`~mobslim.planbatch.PlanBatch.leg_ends`): the
    beeline times the walk mode's ``beeline_distance_factor``, at its speed,
    in whole seconds rounded down (MATSim's router truncates). An activity
    without a link (at a node) is walked to from its node. The vehicle
    departs when the access walk ends, and the person reaches the activity
    when the egress walk ends; the leg's departure and arrival
    (``Trajectories.leg_departure``, ``leg_arrival``) are door to door, as
    MATSim's trips.
    """

    mode: str  # the walks' mode (scored with its parameters)
    walks: np.ndarray  # bool (n_legs,): the leg has walks
    access_time: np.ndarray  # float64 (n_legs,), whole seconds, 0 without walks
    egress_time: np.ndarray
    access_distance: np.ndarray  # float64 (n_legs,) [m]
    egress_distance: np.ndarray

    @property
    def time(self) -> np.ndarray:
        return self.access_time + self.egress_time

    @property
    def distance(self) -> np.ndarray:
        return self.access_distance + self.egress_distance

    def steps(self) -> tuple[np.ndarray, np.ndarray]:
        """``(access, egress)`` in whole seconds per leg, ``-1`` for legs without walks."""
        access = np.where(self.walks, self.access_time, -1).astype(np.int64)
        egress = np.where(self.walks, self.egress_time, -1).astype(np.int64)
        return access, egress


def access_egress(scenario: Scenario, plans: PlanBatch) -> Optional[AccessEgress]:
    """The legs' walks to and from the network (see :class:`AccessEgress`),
    or ``None`` if the scenario has none (``scenario.access_egress_mode``)."""
    mode = scenario.access_egress_mode
    if mode is None:
        return None
    params = scenario.modes.teleported.get(mode)
    if params is None:
        raise ValueError(f"access_egress_mode {mode!r} is not a teleported mode.")
    net = scenario.network
    n = plans.n_legs
    walks = plans.network_legs(scenario.modes.routed_network_modes)
    times = [np.zeros(n), np.zeros(n)]
    dists = [np.zeros(n), np.zeros(n)]
    legs = np.flatnonzero(walks)
    if len(legs):
        xy = plans.resolved_act_xy(net)
        origin = plans.leg_origin_act()[legs]
        ol, on, dl, dn = plans.leg_ends(net, scenario.modes.routed_network_modes)
        for i, (act, link, node) in enumerate(((origin, ol, on), (origin + 1, dl, dn))):
            d = _distance_to_link(net, xy[act], link[legs], node[legs])
            d *= params.beeline_distance_factor
            dists[i][legs] = d
            times[i][legs] = np.floor(d / params.speed + EPS)
    return AccessEgress(mode, walks, times[0], times[1], dists[0], dists[1])


def _distance_to_link(net: Network, xy: np.ndarray, link: np.ndarray,
                      node: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest point of its link (MATSim's
    ``NetworkUtils.findNearestPointOnLink``: the segment between the link's
    nodes), or to its node where it has no link (``-1``)."""
    link = np.asarray(link, dtype=np.int64)
    has = link >= 0
    li = np.where(has, link, 0)
    a = net.node_xy[net.from_node[li]]
    b = np.where(has[:, None], net.node_xy[net.to_node[li]], net.node_xy[node])
    a = np.where(has[:, None], a, b)
    ab = b - a
    sq = (ab * ab).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(sq > 0, ((xy - a) * ab).sum(axis=1) / sq, 0.0)
    t = np.clip(t, 0.0, 1.0)
    d = xy - (a + t[:, None] * ab)
    return np.hypot(d[:, 0], d[:, 1])


# How vehicles leave a link: "fifo" (only the first in, MATSim's FIFO) or
# "passing" (the first that may leave, MATSim's PassingQ)
LINK_DYNAMICS = ("fifo", "passing")


def check_link_dynamics(sim: str, link_dynamics: str, passing: bool = True) -> None:
    """``ValueError`` if ``sim`` cannot run ``link_dynamics``."""
    if link_dynamics not in LINK_DYNAMICS:
        raise ValueError(f"link_dynamics must be one of {LINK_DYNAMICS}, not {link_dynamics!r}.")
    if link_dynamics == "passing" and not passing:
        raise ValueError(f"{sim} has FIFO links only (link_dynamics='fifo'); "
                         "QSim, HermesSim, PSim and DSim also run 'passing'.")


class PassingQueue:
    """A link's vehicles in the order they may leave (MATSim's ``PassingQ``):
    by earliest exit, ties in order of entry, so a faster vehicle overtakes
    a slower one that entered before it.

    Entries are tuples holding the earliest exit at index ``key``. It takes
    the deque operations the mobsims use on a FIFO link: ``append``,
    ``popleft``, ``[0]`` (the first, which may change after an ``append``),
    ``[0] = entry`` (the first, replaced in its place), and ``appendleft``,
    which puts an entry first whatever its exit time (a transit vehicle
    back from a stop)."""

    __slots__ = ("_heap", "_n", "_key")

    def __init__(self, key: int):
        self._heap: list = []
        self._n = 0
        self._key = key

    def append(self, entry) -> None:
        self._n += 1
        heapq.heappush(self._heap, (entry[self._key], self._n, entry))

    def appendleft(self, entry) -> None:
        self._n += 1
        heapq.heappush(self._heap, (-math.inf, -self._n, entry))

    def popleft(self):
        return heapq.heappop(self._heap)[2]

    def __getitem__(self, i: int):
        if i != 0:
            raise IndexError("a PassingQueue gives its first entry only")
        return self._heap[0][2]

    def __setitem__(self, i: int, entry) -> None:
        if i != 0:
            raise IndexError("a PassingQueue replaces its first entry only")
        k, n, _ = self._heap[0]
        self._heap[0] = (k, n, entry)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)


def link_queue(link_dynamics: str, key: int):
    """An empty link queue: a deque (``"fifo"``) or a :class:`PassingQueue`
    on entry index ``key``."""
    return PassingQueue(key) if link_dynamics == "passing" else deque()


def validate(scenario: Scenario, plans: PlanBatch, persons: Optional[np.ndarray] = None) -> None:
    """Raise :class:`SimulationError` for unknown modes or unexecutable routes.
    ``persons[i]``: the person of plan ``i`` (default: person ``i``)."""
    ids = scenario.population.ids
    if persons is not None:
        ids = _PersonOfPlan(ids, persons)
    is_net = plans.network_legs(scenario.modes.network_modes)
    for code, mode in enumerate(plans.modes):
        if not scenario.modes.is_known(mode):
            leg = int(np.flatnonzero(plans.leg_mode == code)[0])
            person = ids.id(int(plans.plan_of_leg()[leg]))
            raise SimulationError(f"Person {person!r}: unknown mode '{mode}'.")
    bad = plans.invalid_legs(scenario.network, scenario.modes.network_modes, scenario.transit)
    if len(bad):
        leg = int(bad[0])
        person = ids.id(int(plans.plan_of_leg()[leg]))
        mode = plans.modes[plans.leg_mode[leg]]
        if is_net[leg] and not plans.leg_routed[leg]:
            raise SimulationError(
                f"Person {person!r}: '{mode}' leg has no route. "
                "Route plans before simulating (Controller.prepare does this)."
            )
        links = tuple(plans.route_links[plans.route_offsets[leg]:plans.route_offsets[leg + 1]].tolist())
        raise SimulationError(f"Person {person!r}: invalid '{mode}' route {links}.")


class _PersonOfPlan:
    """``ids`` looked up by plan: ``id(i)`` is the id of plan ``i``'s person."""

    def __init__(self, ids, persons):
        self.ids, self.persons = ids, persons

    def id(self, plan: int):
        return self.ids.id(int(self.persons[plan]))


def validate_population(scenario: Scenario) -> None:
    """:func:`validate` every plan of every person, selected or not."""
    pop = scenario.population
    persons, slots = np.nonzero(pop.plan_ids >= 0)
    validate(scenario, pop.plans.take(pop.plan_ids[persons, slots]), persons)


def without_validation(mobsim) -> tuple[object, bool]:
    """``(copy of mobsim that skips route validation, whether it validated)``;
    ``mobsim`` itself when it has no ``params.validate_routes`` or it is off.
    For callers that validate plans themselves, each plan once."""
    params = getattr(mobsim, "params", None)
    if not getattr(params, "validate_routes", False) or not dataclasses.is_dataclass(params):
        return mobsim, False
    out = copy.copy(mobsim)
    out.params = dataclasses.replace(params, validate_routes=False)
    return out, True


def none_if_nan(values: np.ndarray) -> list:
    return [None if v != v else v for v in values.tolist()]


def planned_end(end_time, duration, start: float):
    """MATSim's ``tryEndTimeThenDuration`` (see ``Activity.planned_end``)."""
    if end_time is not None:
        return start if start > end_time else end_time
    if duration is not None:
        return start + duration
    return None


def fire(handlers: list, event) -> None:
    for fn in handlers:
        fn(event)
