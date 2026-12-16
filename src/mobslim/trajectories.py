"""Trajectories: what happened in a mobsim run, as arrays.

:class:`Trajectories` is the mobsim's primary output. It records times
aligned with the executed :class:`~mobslim.planbatch.PlanBatch`: one value
per activity, per leg and per route link. ``NaN`` means "did not happen"
(e.g. an activity never reached because the person got stuck).

===============  ========  ================================================
act_start        per act   activity start (``NaN`` for each plan's first)
act_end          per act   activity end (``NaN`` for the last, or if stuck)
leg_departure    per leg   departure time
leg_arrival      per leg   arrival time (``NaN`` if stuck on the way)
leg_distance     per leg   entered link lengths, or the teleport distance
leg_entered      per leg   links of its route entered (a prefix of the route)
link_enter       per link  time the route link was entered (optional: None
                           when the mobsim ran with link_times=False)
stuck            per plan  the person did not finish their plan
ride_wait_start  per ride  pt: reached the board stop (``NaN`` = never)
ride_board       per ride  pt: boarded
ride_alight      per ride  pt: alighted
ride_trip        per ride  pt: departure boarded (-1 = none)
===============  ========  ================================================

With transit, ``transit`` (:class:`TransitTrajectories`) holds the
vehicles' times at their stops (and, in network mode, their link entries).
Boardings, loads and denied boardings are derived from these arrays.

Everything the iteration needs is derived from this table with numpy: link
travel times (:meth:`Trajectories.travel_time_table`), scores
(:meth:`~mobslim.scoring.CharyparNagelScorer.score_trajectories`) and
metrics. :class:`~mobslim.experience.ExperiencedPlan` objects are built only
on request (:meth:`Trajectories.experienced_plans`).

The table holds the same information as the event stream at about 8 bytes
per link traversal. A link is left when the next one is entered, or at
arrival for a leg's last link, so leave times are not stored.

Mobsims that only produce events can build the same table with a
:class:`TrajectoryCollector`.

``link_enter`` is the largest table (one value per route link) and nothing
an iteration needs reads it: leg distances and experienced routes need only
``leg_entered``, and the compiled mobsims sum the link travel times while
simulating (:attr:`Trajectories.aggregate`). So the controllers record it in
their output iterations only (``ControllerParams.link_times_interval``); see
:func:`mobslim.mobsim.base.run_mobsim`.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Union

import numpy as np

from mobslim.events import (
    ActivityEnd,
    ActivityStart,
    AgentWaitingForPt,
    EventHandler,
    LinkEnter,
    PersonArrival,
    PersonDeparture,
    PersonEntersVehicle,
    PersonLeavesVehicle,
    PersonStuck,
    Teleportation,
    TransitVehicleLinkEnter,
    VehicleArrivesAtFacility,
    VehicleDepartsAtFacility,
)
from mobslim.experience import (
    ExperiencedActivity,
    ExperiencedLeg,
    ExperiencedPlan,
    ExperiencedRide,
    is_stage_activity,
)
from mobslim.network import Network
from mobslim.planbatch import PlanBatch
from mobslim.routing.traveltime import (
    DEFAULT_BIN_SIZE,
    DEFAULT_HORIZON,
    TRAVERSAL_CHUNK,
    Bins,
    SparseAggregate,
    TravelTimeTable,
    TraversalAggregate,
    n_bins_of,
)


@dataclass(frozen=True, eq=False)
class TransitTrajectories:
    """Transit vehicles' trajectories, one entry per (trip, route stop) and
    per (trip, route link). Trip ``d``'s stops are
    ``trip_stop_offsets[d]:trip_stop_offsets[d + 1]`` (its route's stops in
    order), its links ``trip_link_offsets[d]:...`` (``link_enter`` is
    ``NaN`` in schedule mode, where vehicles are off the network; the first
    link's entry is the departure time)."""

    transit: object  # mobslim.transit.Transit
    stop_arrival: np.ndarray
    stop_departure: np.ndarray
    link_enter: np.ndarray

    def __post_init__(self):
        s = self.transit.schedule
        r = s.dep_route
        n_stops = np.diff(s.route_stop_offsets)[r] if s.n_departures else np.zeros(0, np.int64)
        n_links = np.diff(s.route_link_offsets)[r] if s.n_departures else np.zeros(0, np.int64)
        object.__setattr__(self, "trip_stop_offsets", np.concatenate([[0], np.cumsum(n_stops)]).astype(np.int64))
        object.__setattr__(self, "trip_link_offsets", np.concatenate([[0], np.cumsum(n_links)]).astype(np.int64))
        for name in ("stop_arrival", "stop_departure", "link_enter"):
            a = np.asarray(getattr(self, name), dtype=float)
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    @property
    def schedule(self):
        return self.transit.schedule

    def trip_stop_route_stop(self) -> np.ndarray:
        """Global route stop of each (trip, route stop) entry."""
        s = self.schedule
        trip = np.repeat(np.arange(s.n_departures), np.diff(self.trip_stop_offsets))
        within = np.arange(len(trip)) - self.trip_stop_offsets[trip]
        return s.route_stop_offsets[s.dep_route[trip]] + within

    def trip_stop_index(self, trip: np.ndarray, route_stop: np.ndarray) -> np.ndarray:
        """Entry of ``(trip, route_stop)`` pairs in the per-trip-stop arrays."""
        s = self.schedule
        return self.trip_stop_offsets[trip] + (route_stop - s.route_stop_offsets[s.dep_route[trip]])

    def link_traversals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(links, enter, leave)`` of transit vehicles' completed link
        traversals, with dwell at stops on the link taken off the leave time.
        A trip's first link (not traversed) and last link (no leave time
        recorded) are left out."""
        s = self.schedule
        lo = self.trip_link_offsets
        n = len(self.link_enter)
        trip = np.repeat(np.arange(s.n_departures), np.diff(lo))
        within = np.arange(n) - lo[trip]
        links = s.route_links[s.route_link_offsets[s.dep_route[trip]] + within]
        leave = np.full(n, np.nan)
        leave[:-1] = self.link_enter[1:]
        last = lo[1:][np.diff(lo) > 0] - 1
        leave[last] = np.nan
        rs = self.trip_stop_route_stop()
        stop_trip = np.repeat(np.arange(s.n_departures), np.diff(self.trip_stop_offsets))
        dwell = np.nan_to_num(self.stop_departure - self.stop_arrival)
        dwell = np.bincount(lo[stop_trip] + s.rs_link_pos[rs], weights=dwell, minlength=n)
        ok = (within > 0) & ~np.isnan(self.link_enter) & ~np.isnan(leave)
        return links[ok], self.link_enter[ok], (leave - dwell)[ok]

    def departure_delay(self) -> np.ndarray:
        """Actual minus scheduled departure per (trip, route stop) (``NaN`` if not departed)."""
        s = self.schedule
        trip = np.repeat(np.arange(s.n_departures), np.diff(self.trip_stop_offsets))
        return self.stop_departure - (s.dep_time[trip] + s.rs_departure[self.trip_stop_route_stop()])


@dataclass(frozen=True, eq=False)
class Trajectories:
    plans: PlanBatch
    act_start: np.ndarray  # float64 (n_acts,)
    act_end: np.ndarray  # float64 (n_acts,)
    leg_departure: np.ndarray  # float64 (n_legs,)
    leg_arrival: np.ndarray  # float64 (n_legs,)
    leg_distance: np.ndarray  # float64 (n_legs,)
    link_enter: Optional[np.ndarray]  # float64 (n_route_links,), None: not recorded
    stuck: np.ndarray  # bool (n_plans,)
    ride_wait_start: Optional[np.ndarray] = None  # float64 (n_rides,)
    ride_board: Optional[np.ndarray] = None  # float64 (n_rides,)
    ride_alight: Optional[np.ndarray] = None  # float64 (n_rides,)
    ride_trip: Optional[np.ndarray] = None  # int32 (n_rides,), -1 = none
    transit: Optional[TransitTrajectories] = None
    transit_modes: frozenset = frozenset()
    # the persons' link traversal sums, if the mobsim built them while
    # simulating (see traversal_aggregate)
    aggregate: Optional[SparseAggregate] = field(default=None, repr=False)
    # links entered per leg (a prefix of its route); derived from
    # link_enter when not given
    leg_entered: Optional[np.ndarray] = field(default=None, repr=False)
    # walks to and from the network (a mobslim.mobsim._common.AccessEgress),
    # inside the legs' departure and arrival; None: none. ``leg_distance`` is
    # the vehicles' alone
    access_egress: Optional[Any] = field(default=None, repr=False)
    _experienced: Optional[list] = field(default=None, repr=False)

    def __post_init__(self):
        p = self.plans
        n_rides = p.n_rides
        for name in ("ride_wait_start", "ride_board", "ride_alight"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.full(n_rides, np.nan))
        if self.ride_trip is None:
            object.__setattr__(self, "ride_trip", np.full(n_rides, -1, dtype=np.int32))
        if self.leg_entered is None:
            if self.link_enter is None:
                raise ValueError("Trajectories need link_enter or leg_entered.")
            object.__setattr__(self, "leg_entered", entered_per_leg(p, self.link_enter))
        object.__setattr__(self, "leg_entered", np.asarray(self.leg_entered, dtype=np.int32))
        sizes = {"act_start": p.n_acts, "act_end": p.n_acts, "leg_departure": p.n_legs,
                 "leg_arrival": p.n_legs, "leg_distance": p.n_legs,
                 "link_enter": len(p.route_links), "stuck": p.n_plans,
                 "ride_wait_start": n_rides, "ride_board": n_rides, "ride_alight": n_rides,
                 "ride_trip": n_rides, "leg_entered": p.n_legs}
        for name, n in sizes.items():
            a = getattr(self, name)
            if a is None:  # link_enter, when not recorded
                continue
            if a.shape != (n,):
                raise ValueError(f"Trajectories.{name} must have shape ({n},), got {a.shape}.")
            a.flags.writeable = False

    @classmethod
    def build(cls, plans: PlanBatch, network: Network, *, act_start, act_end, leg_departure,
              leg_arrival, link_enter, stuck, teleport_distance,
              network_modes=None, transit=None, ride_wait_start=None, ride_board=None,
              ride_alight=None, ride_trip=None, stop_arrival=None, stop_departure=None,
              transit_link_enter=None, act_xy=None, aggregate=None,
              leg_entered=None, access_egress=None) -> "Trajectories":
        """Assemble from recorded values (lists or arrays).

        ``teleport_distance`` is per leg; it is used for teleported legs, and
        network legs get the summed length of the links they entered. With
        ``transit``, pt legs get the distance of the walks they finished and
        the rides they completed (``rs_distance`` of alight minus board).
        ``aggregate``: the persons' link traversal sums, built by the mobsim
        (a :class:`~mobslim.routing.traveltime.SparseAggregate`).
        ``link_enter`` may be ``None`` (link times not recorded) when
        ``leg_entered``, the links entered per leg, is given.
        ``access_egress``: the legs' walks to and from the network, if any
        (a :class:`~mobslim.mobsim._common.AccessEgress`).
        """
        if link_enter is not None:
            link_enter = np.asarray(link_enter, dtype=float)
            if leg_entered is None:
                leg_entered = entered_per_leg(plans, link_enter)
        elif leg_entered is None:
            raise ValueError("Trajectories.build needs link_enter or leg_entered.")
        leg_entered = np.asarray(leg_entered, dtype=np.int32)
        distance = np.asarray(teleport_distance, dtype=float).copy()
        is_net = plans.network_legs(network.modes if network_modes is None else network_modes)
        if len(plans.route_links):
            # lengths of the entered links, summed per leg (in link order)
            lengths = network.length[plans.route_links]
            lengths[~entered_links(plans, leg_entered)] = 0.0
            starts = plans.route_offsets[:-1]
            has = plans.route_offsets[1:] > starts
            by_leg = np.zeros(plans.n_legs)
            if has.any():
                by_leg[has] = np.add.reduceat(lengths, starts[has])
            distance[is_net] = by_leg[is_net]
        else:
            distance[is_net] = 0.0
        leg_arrival = np.asarray(leg_arrival, dtype=float)
        transit_tr, transit_modes, rides = None, frozenset(), {}
        if transit is not None:
            from mobslim.transit.walks import pt_walks

            transit_modes = frozenset(transit.params.passenger_modes)
            rides = dict(
                ride_wait_start=np.asarray(ride_wait_start, dtype=float),
                ride_board=np.asarray(ride_board, dtype=float),
                ride_alight=np.asarray(ride_alight, dtype=float),
                ride_trip=np.asarray(ride_trip, dtype=np.int32),
            )
            transit_tr = TransitTrajectories(transit, stop_arrival, stop_departure, transit_link_enter)
            if act_xy is None:
                act_xy = plans.resolved_act_xy(network)
            walks = pt_walks(plans, act_xy, transit)
            is_pt = plans.mode_legs(transit_modes)
            leg_of_ride = plans.leg_of_ride()
            per_ride = np.where(~np.isnan(rides["ride_wait_start"]), walks.before_distance, 0.0)
            per_ride += _ride_distance(transit, plans, rides["ride_alight"])
            pt = np.bincount(leg_of_ride, weights=per_ride, minlength=plans.n_legs).astype(float)
            pt += np.where(~np.isnan(leg_arrival), walks.after_distance, 0.0)
            distance[is_pt] = pt[is_pt]
        return cls(
            plans,
            np.asarray(act_start, dtype=float),
            np.asarray(act_end, dtype=float),
            np.asarray(leg_departure, dtype=float),
            leg_arrival,
            distance,
            link_enter,
            np.asarray(stuck, dtype=bool),
            transit=transit_tr,
            transit_modes=transit_modes,
            aggregate=aggregate,
            leg_entered=leg_entered,
            access_egress=access_egress,
            **rides,
        )

    # -- transit views -----------------------------------------------------
    def ride_distance(self) -> np.ndarray:
        """In-vehicle distance per ride (0 if not completed)."""
        if self.transit is None:
            return np.zeros(self.plans.n_rides)
        return _ride_distance(self.transit.transit, self.plans, self.ride_alight)

    def boardings(self) -> np.ndarray:
        """Boardings per (trip, route stop) entry of ``transit``."""
        return self._count_at(self.ride_board, self.plans.ride_board_stop)

    def alightings(self) -> np.ndarray:
        return self._count_at(self.ride_alight, self.plans.ride_alight_stop)

    def _count_at(self, times, route_stops) -> np.ndarray:
        tt = self.transit
        n = len(tt.stop_arrival)
        done = ~np.isnan(times) & (self.ride_trip >= 0)
        idx = tt.trip_stop_index(self.ride_trip[done].astype(np.int64),
                                 route_stops[done].astype(np.int64))
        return np.bincount(idx, minlength=n)

    def pt_load(self) -> np.ndarray:
        """Passengers on board leaving each (trip, route stop) entry."""
        tt = self.transit
        net = np.cumsum(self.boardings() - self.alightings())
        start = tt.trip_stop_offsets[:-1]
        counts = np.diff(tt.trip_stop_offsets)
        before = np.concatenate([[0], net])[start]
        return net - np.repeat(before, counts)

    def denied_boardings(self) -> np.ndarray:
        """Per ride: departures of its route from its board stop that left
        while the passenger waited (``wait_start <= departure < board``)."""
        out = np.zeros(self.plans.n_rides, dtype=np.int64)
        tt = self.transit
        if tt is None or not self.plans.n_rides:
            return out
        departed = ~np.isnan(tt.stop_departure)
        dep_rs = tt.trip_stop_route_stop()[departed].astype(np.int64)
        waited = np.flatnonzero(~np.isnan(self.ride_wait_start))
        board_rs = self.plans.ride_board_stop[waited].astype(np.int64)
        board = self.ride_board[waited]
        board = np.where(np.isnan(board), np.inf, board)
        before = _departures_before(dep_rs, tt.stop_departure[departed],
                                    np.r_[board_rs, board_rs],
                                    np.r_[board, self.ride_wait_start[waited]])
        out[waited] = before[:len(waited)] - before[len(waited):]
        return out

    # -- derived views -----------------------------------------------------
    def _link_times(self) -> np.ndarray:
        if self.link_enter is None:
            raise ValueError(
                "Link times were not recorded in this run (the mobsim was run with "
                "link_times=False; controllers record them in output iterations only, "
                "see ControllerParams.link_times_interval).")
        return self.link_enter

    def vehicle_arrival(self) -> np.ndarray:
        """Each leg's vehicle's arrival: :attr:`leg_arrival`, less the walk
        from the network where the leg has one (``NaN`` if not arrived).

        A person still walking from the network when the run ends
        (``end_time``) has no arrival, so their route's last link is not
        left here, though the compiled mobsims' in-sim sums
        (:attr:`aggregate`) count it."""
        ae = self.access_egress
        if ae is None:
            return self.leg_arrival
        return np.where(ae.walks, self.leg_arrival - ae.egress_time, self.leg_arrival)

    def link_leave(self) -> np.ndarray:
        """Leave time per route link: the next link's entry, or the vehicle's
        arrival for its last link. ``NaN`` if the link was not left."""
        enter = self._link_times()
        leave = np.full_like(enter, np.nan)
        if len(enter):
            leave[:-1] = enter[1:]
            ends = self.plans.route_offsets[1:]
            last = ends > self.plans.route_offsets[:-1]
            leave[ends[last] - 1] = self.vehicle_arrival()[last]
            leave[np.isnan(enter)] = np.nan
        return leave

    def travel_time_table(
        self, network: Network, bin_size: Bins = DEFAULT_BIN_SIZE, horizon: float = DEFAULT_HORIZON,
        modes: Optional[Iterable[str]] = None,
    ) -> TravelTimeTable:
        """Mean link travel times per entry-time bin (see :func:`travel_time_table`);
        ``modes``: from the legs of these modes only (see :meth:`traversal_aggregate`)."""
        return self.traversal_aggregate(network, bin_size, horizon, modes=modes).table(network)

    def traversal_aggregate(
        self, network: Network, bin_size: Bins = DEFAULT_BIN_SIZE, horizon: float = DEFAULT_HORIZON,
        sparse: bool = False, modes: Optional[Iterable[str]] = None,
    ) -> Union["TraversalAggregate", SparseAggregate]:
        """Link traversal sums per entry-time bin (see
        :class:`~mobslim.routing.traveltime.TraversalAggregate`; ``sparse``:
        as a :class:`~mobslim.routing.traveltime.SparseAggregate`).

        A link is left when the next one on the route is entered, or at
        the vehicle's arrival for a leg's last link. The mobsims that can sum traversals
        while simulating (asked with ``traversal_bins``) hand them over in
        :attr:`aggregate`, used when its bins are these; otherwise they are
        summed here from :attr:`link_enter`. Both give the same sums.

        ``modes``: only the traversals of legs of these modes (no transit
        vehicles), as MATSim's travel time calculator per mode
        (``separateModes``); summed from :attr:`link_enter`, which the run
        must have recorded.
        """
        n_bins = n_bins_of(bin_size, horizon)
        if modes is not None:
            agg = self._sum_traversals(network.n_links, n_bins, bin_size, frozenset(modes))
            return agg.to_sparse() if sparse else agg
        tt = self.transit
        transit = tt is not None and tt.transit.params.learn_from_transit
        pre = self.aggregate
        if pre is not None and pre.bin_size == bin_size and pre.shape == (network.n_links, n_bins):
            if sparse and not transit:
                return pre
            agg = pre.to_dense()
        else:
            agg = self._sum_traversals(network.n_links, n_bins, bin_size)
        if transit:
            agg.accumulate(*tt.link_traversals())
        return agg.to_sparse() if sparse else agg

    def _sum_traversals(self, n_links: int, n_bins: int, bin_size: Bins,
                        modes: Optional[frozenset] = None) -> "TraversalAggregate":
        agg = TraversalAggregate.empty(n_links, n_bins, bin_size)
        enter, links = self._link_times(), self.plans.route_links
        n = len(enter)
        keep = None
        if modes is not None:  # route links of legs of these modes
            b = self.plans
            leg_kept = b.mode_legs(modes)
            keep = np.repeat(leg_kept, np.diff(b.route_offsets))
        # each leg's last link is left at the leg's arrival (as link_leave, chunk by chunk)
        offsets = self.plans.route_offsets
        has = offsets[1:] > offsets[:-1]
        last, arrival = offsets[1:][has] - 1, self.vehicle_arrival()[has]
        for s in range(0, n, TRAVERSAL_CHUNK):
            e = min(s + TRAVERSAL_CHUNK, n)
            leave = np.empty(e - s)
            leave[:-1] = enter[s + 1:e]
            leave[-1] = enter[e] if e < n else np.nan
            i, j = np.searchsorted(last, [s, e])
            leave[last[i:j] - s] = arrival[i:j]
            if keep is not None:
                leave[~keep[s:e]] = np.nan  # ignored, as incomplete traversals
            agg.accumulate(links[s:e], enter[s:e], leave)
        return agg

    def experienced_plans(self) -> list[ExperiencedPlan]:
        """One :class:`ExperiencedPlan` per person (built once, then cached)."""
        if self._experienced is None:
            object.__setattr__(self, "_experienced", self._build_experienced())
        return self._experienced

    def _build_experienced(self) -> list[ExperiencedPlan]:
        b = self.plans
        types = [b.act_types[c] for c in b.act_type.tolist()]
        modes = [b.modes[c] for c in b.leg_mode.tolist()]
        nodes = b.act_node.tolist()
        start, end = self.act_start.tolist(), self.act_end.tolist()
        dep, arr, dist = (self.leg_departure.tolist(), self.leg_arrival.tolist(),
                          self.leg_distance.tolist())
        links, roff = b.route_links.tolist(), b.route_offsets.tolist()
        entered = self.leg_entered.tolist()
        act_off, stuck = b.act_offsets.tolist(), self.stuck.tolist()
        transit_legs = b.mode_legs(self.transit_modes).tolist()
        ro = b.ride_offsets.tolist()
        rb, ra = b.ride_board_stop.tolist(), b.ride_alight_stop.tolist()
        rw, rbt, rat = (_none_list(self.ride_wait_start), _none_list(self.ride_board),
                        _none_list(self.ride_alight))
        rtrip, rdist = self.ride_trip.tolist(), self.ride_distance().tolist()
        ae = self.access_egress
        walks = [False] * b.n_legs if ae is None else ae.walks.tolist()
        walk = None if ae is None else list(zip(ae.time.tolist(), ae.distance.tolist()))
        out = []
        for p in range(b.n_plans):
            a0, a1 = act_off[p], act_off[p + 1]
            elements = []
            for a in range(a0, a1):
                s = start[a]
                if a > a0 and s != s:
                    break  # never reached
                e = end[a]
                elements.append(ExperiencedActivity(types[a], nodes[a], None if s != s else s,
                                                    None if e != e else e))
                if a == a1 - 1:
                    break
                leg = a - p
                d = dep[leg]
                if d != d:
                    break  # never departed
                r0 = roff[leg]
                r = r0 + entered[leg]  # entered links are a prefix
                t = arr[leg]
                rides = None
                if transit_legs[leg]:
                    rides = tuple(
                        ExperiencedRide(rb[k], ra[k], rtrip[k], rw[k], rbt[k], rat[k], rdist[k])
                        for k in range(ro[leg], ro[leg + 1]) if rw[k] is not None)
                arrived = t == t
                elements.append(ExperiencedLeg(modes[leg], d, t if arrived else None, dist[leg],
                                               tuple(links[r0:r]), rides,
                                               walk[leg] if walks[leg] and arrived else None))
            out.append(ExperiencedPlan(tuple(elements), stuck[p]))
        return out


_VEHICLE_EVENTS = frozenset((VehicleArrivesAtFacility, VehicleDepartsAtFacility,
                             TransitVehicleLinkEnter))


class TrajectoryCollector(EventHandler):
    """Builds :class:`Trajectories` from events, for mobsims that only emit events.

    It assumes the events follow the executed plans: persons end and start
    their planned activities in order and enter the links of their planned
    routes in order. Without ``transit`` it records the riders' rides but
    ignores the vehicles' events. A trip MATSim splits into walks to and from
    the network and the vehicle's leg, between stage activities (``"car
    interaction"``), is one leg, from its first departure to its last
    arrival; ``access_egress`` gives the walks (see
    :class:`~mobslim.mobsim._common.AccessEgress`).
    """

    handles = (ActivityStart, ActivityEnd, PersonDeparture, PersonArrival,
               LinkEnter, Teleportation, PersonStuck, AgentWaitingForPt,
               PersonEntersVehicle, PersonLeavesVehicle, VehicleArrivesAtFacility,
               VehicleDepartsAtFacility, TransitVehicleLinkEnter)

    def __init__(self, network: Network, plans: PlanBatch, transit=None, access_egress=None,
                 network_modes=None):
        self.network = network
        # the modes driving the network (default: the link modes, less transit's)
        self.network_modes = network_modes
        self.plans = plans
        self.transit = transit
        self.access_egress = access_egress
        self._modes = [plans.modes[c] for c in plans.leg_mode.tolist()]
        self.reset(0)

    def reset(self, iteration: int) -> None:
        b, nan = self.plans, math.nan
        self._act = b.act_offsets[:-1].tolist()  # current activity per person
        self._leg = [0] * b.n_plans
        self._in_trip = [False] * b.n_plans  # departed, the next activity not started
        self._pos = [0] * b.n_plans  # next route link per person
        self._route_offsets = b.route_offsets.tolist()
        self._act_start = [nan] * b.n_acts
        self._act_end = [nan] * b.n_acts
        self._dep = [nan] * b.n_legs
        self._arr = [nan] * b.n_legs
        self._dist = [0.0] * b.n_legs
        self._enter = [nan] * len(b.route_links)
        self._stuck = [False] * b.n_plans
        self._ride = [0] * b.n_plans  # current ride per person
        self._ride_offsets = b.ride_offsets.tolist()
        self._rw = [nan] * b.n_rides
        self._rb = [nan] * b.n_rides
        self._ra = [nan] * b.n_rides
        self._rt = [-1] * b.n_rides
        self._result = None
        if self.transit is not None:
            empty = TransitTrajectories(self.transit, [], [], [])  # for the offsets
            self._tso = empty.trip_stop_offsets.tolist()
            self._tlo = empty.trip_link_offsets.tolist()
            s = self.transit.schedule
            self._trip_route = s.dep_route.tolist()
            self._rso = s.route_stop_offsets.tolist()
            self._stop_arr = [nan] * self._tso[-1]
            self._stop_dep = [nan] * self._tso[-1]
            self._veh_enter = [nan] * self._tlo[-1]
            self._trip_rs = [0] * s.n_departures  # next stop entry per trip
            self._trip_link = [0] * s.n_departures

    def _vehicle_event(self, t, e) -> None:
        d = e.trip
        if t is VehicleArrivesAtFacility:
            self._stop_arr[self._tso[d] + self._trip_rs[d]] = e.time
        elif t is VehicleDepartsAtFacility:
            self._stop_dep[self._tso[d] + self._trip_rs[d]] = e.time
            self._trip_rs[d] += 1
        else:  # TransitVehicleLinkEnter
            self._veh_enter[self._tlo[d] + self._trip_link[d]] = e.time
            self._trip_link[d] += 1

    def handle(self, e) -> None:
        t = type(e)
        if t in _VEHICLE_EVENTS:
            if self.transit is not None:  # without the schedule: riders only
                self._vehicle_event(t, e)
            return
        p = e.person
        if t is AgentWaitingForPt:
            self._rw[self._ride[p]] = e.time
        elif t is PersonEntersVehicle:
            self._rb[self._ride[p]] = e.time
            self._rt[self._ride[p]] = e.trip
        elif t is PersonLeavesVehicle:
            self._ra[self._ride[p]] = e.time
            self._ride[p] += 1
        elif t is LinkEnter:
            pos = self._pos[p]
            self._enter[pos] = e.time
            self._pos[p] = pos + 1
        elif t is ActivityEnd:
            if not is_stage_activity(e.act_type):
                self._act_end[self._act[p]] = e.time
        elif t is PersonDeparture:
            if self._in_trip[p]:  # the vehicle's leg, or the egress walk
                return
            self._in_trip[p] = True
            leg = self._act[p] - p
            self._leg[p] = leg
            self._dep[leg] = e.time
            self._pos[p] = self._route_offsets[leg]
            self._ride[p] = self._ride_offsets[leg]
        elif t is PersonArrival:
            self._arr[self._leg[p]] = e.time
        elif t is ActivityStart:
            if is_stage_activity(e.act_type):
                return
            self._in_trip[p] = False
            a = self._act[p] + 1
            self._act[p] = a
            self._act_start[a] = e.time
        elif t is Teleportation:
            if e.mode == self._modes[self._leg[p]]:  # not a walk to or from the network
                self._dist[self._leg[p]] = e.distance
        elif t is PersonStuck:
            self._stuck[p] = True

    def finish(self) -> None:
        self._result = Trajectories.build(
            self.plans, self.network, act_start=self._act_start, act_end=self._act_end,
            leg_departure=self._dep, leg_arrival=self._arr, link_enter=self._enter,
            stuck=self._stuck, teleport_distance=self._dist,
            access_egress=self.access_egress, **self._transit_kwargs(),
            **({} if self.network_modes is None or self.transit is not None
               else {"network_modes": self.network_modes}),
        )

    def _transit_kwargs(self) -> dict:
        if self.transit is None:
            return {}
        modes = self.transit.params.passenger_modes
        net = self.network.modes if self.network_modes is None else self.network_modes
        return dict(network_modes=net - frozenset(modes), transit=self.transit,
                    ride_wait_start=self._rw, ride_board=self._rb, ride_alight=self._ra,
                    ride_trip=self._rt, stop_arrival=self._stop_arr,
                    stop_departure=self._stop_dep, transit_link_enter=self._veh_enter)

    def trajectories(self) -> Trajectories:
        if self._result is None:
            raise RuntimeError("TrajectoryCollector.finish() has not been called.")
        return self._result


def _ride_distance(transit, plans: PlanBatch, ride_alight: np.ndarray) -> np.ndarray:
    d = transit.schedule.rs_distance
    full = d[plans.ride_alight_stop] - d[plans.ride_board_stop] if plans.n_rides else np.zeros(0)
    return np.where(np.isnan(ride_alight), 0.0, full)


def _departures_before(dep_rs, dep_time, rs, time) -> np.ndarray:
    """Per query ``i``: departures at route stop ``rs[i]`` strictly before
    ``time[i]``. One sort of departures and queries together by (route
    stop, time, queries first), then a running count of departures."""
    n_dep = len(dep_rs)
    is_dep = np.r_[np.ones(n_dep, dtype=np.int64), np.zeros(len(rs), dtype=np.int64)]
    order = np.lexsort((is_dep, np.r_[dep_time, time], np.r_[dep_rs, rs]))
    seen = np.cumsum(is_dep[order])  # departures up to and including each position
    at = np.empty(len(order), dtype=np.int64)
    at[order] = seen
    # departures at earlier route stops (dep_rs sorted once)
    earlier = np.searchsorted(np.sort(dep_rs), rs, side="left")
    return at[n_dep:] - earlier


def entered_per_leg(plans: PlanBatch, link_enter: np.ndarray) -> np.ndarray:
    """Links entered per leg (``link_enter`` not ``NaN``: a prefix of the
    leg's route)."""
    out = np.zeros(plans.n_legs, dtype=np.int32)
    starts = plans.route_offsets[:-1]
    has = plans.route_offsets[1:] > starts
    if has.any():
        entered = ~np.isnan(np.asarray(link_enter[:len(plans.route_links)], dtype=float))
        out[has] = np.add.reduceat(entered, starts[has], dtype=np.int64)
    return out


def entered_links(plans: PlanBatch, leg_entered: np.ndarray) -> np.ndarray:
    """Whether each route link was entered: the first ``leg_entered[leg]``
    links of each leg (one byte per link, from per-leg marks)."""
    n = len(plans.route_links)
    starts = plans.route_offsets[:-1]
    some = leg_entered > 0
    marks = np.zeros(n + 1, dtype=np.int8)
    marks[starts[some]] += 1
    np.subtract.at(marks, starts[some] + leg_entered[some], 1)
    return np.cumsum(marks[:n], dtype=np.int8) > 0


def _none_list(a: np.ndarray) -> list:
    return [None if v != v else v for v in a.tolist()]
