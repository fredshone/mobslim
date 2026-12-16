"""Public transport fares: a price per pt trip, scored as money.

A :class:`Fares` is a list of :class:`FareRule`; each pt trip (one pt leg
with at least one ride, that arrived) pays the **first** rule that applies
to it (MATSim's chained pt fares). A rule is

* ``flat``: one ``price`` per trip;
* ``distance``: ``max(min_fare, intercept + slope * d)`` with the
  intercept and slope of the first :class:`DistanceClass` whose
  ``max_distance`` is at least ``d`` (MATSim's ``DistanceBasedPtFareParams``).
  ``d`` is ``"stops_beeline"``, the straight line from the trip's first
  boarding stop to its last alighting stop (MATSim), or ``"in_vehicle"``,
  the distance ridden;
* ``zones``: the price of the most :class:`ZonePrice` ``zones`` not above
  the number of distinct zones of the stops the trip boards and alights at.
  Zones are a stop attribute (``zone_attribute``) of the transit schedule.

A rule applies only to trips whose rides are all of its route ``modes``
(empty: any), whose first and last stops are in its ``zones`` (empty: any;
needs ``zone_attribute``), and, for ``distance``, within its last class; a
``zones`` rule only to trips whose stops all have a zone. A trip no rule
applies to is free.

A person's fares of the day are capped: they pay at most ``cap_factor``
times their dearest single fare (MATSim's ``upperBoundFactor``) and at most
``daily_cap``. The scorer then multiplies what is paid by the person's
``fare_factor`` (a scoring value, 1 by default, e.g. 0.5 for a concession)
and their ``marginal_utility_of_money``.

Fares change scores only: they reach neither the mobsims nor the routers
(as in MATSim, whose pt router has no money term). With a handler for
:class:`~mobslim.events.PersonMoney` registered, the controller emits MATSim's
money events after the mobsim: one ``"pt fare"`` event per trip (at its
arrival) and one ``"pt fare refund"`` per capped person (at the end of the
day). They come after the mobsim's events, so the event stream is no longer
in time order there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

FARE_TYPES = ("flat", "distance", "zones")
FARE_DISTANCES = ("stops_beeline", "in_vehicle")
PT_FARE = "pt fare"  # MATSim's PtFareConfigGroup.PT_FARE
PT_REFUND = "pt fare refund"


@dataclass(frozen=True)
class DistanceClass:
    max_distance: float  # m (inf: unbounded)
    intercept: float = 0.0  # money
    slope: float = 0.0  # money / m


@dataclass(frozen=True)
class ZonePrice:
    zones: int  # from this number of zones
    price: float


@dataclass(frozen=True)
class FareRule:
    type: str
    name: str = ""
    price: float = 0.0  # flat
    classes: tuple[DistanceClass, ...] = ()  # distance
    distance: str = "stops_beeline"  # distance
    zone_prices: tuple[ZonePrice, ...] = ()  # zones
    zone_attribute: Optional[str] = None  # zones, and the ``zones`` condition
    min_fare: float = 0.0
    modes: tuple[str, ...] = ()  # route modes; empty: any
    zones: tuple[str, ...] = ()  # first and last stop in these zones; empty: anywhere
    transaction_partner: str = "pt-operator"

    def __post_init__(self):
        object.__setattr__(self, "classes", tuple(sorted(self.classes, key=lambda c: c.max_distance)))
        object.__setattr__(self, "zone_prices", tuple(sorted(self.zone_prices, key=lambda z: z.zones)))
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "zones", tuple(str(z) for z in self.zones))
        what = f"fare {self.name!r}" if self.name else "fare"
        if self.type not in FARE_TYPES:
            raise ValueError(f"{what}: type must be one of {FARE_TYPES}, got {self.type!r}.")
        if self.distance not in FARE_DISTANCES:
            raise ValueError(f"{what}: distance must be one of {FARE_DISTANCES}, got {self.distance!r}.")
        if self.type == "distance" and not self.classes:
            raise ValueError(f"{what}: a distance fare needs at least one distance class.")
        if self.type == "zones":
            if not self.zone_prices:
                raise ValueError(f"{what}: a zones fare needs zone prices.")
            if self.zone_prices[0].zones > 1:
                raise ValueError(f"{what}: zone prices must start at 1 zone.")
        if (self.type == "zones" or self.zones) and not self.zone_attribute:
            raise ValueError(f"{what}: zones need a zone_attribute (the stop attribute naming "
                             f"each stop's zone).")


@dataclass(frozen=True)
class Fares:
    rules: tuple[FareRule, ...] = ()
    cap_factor: Optional[float] = None  # pay at most this times the dearest fare of the day
    daily_cap: Optional[float] = None  # pay at most this a day

    def __post_init__(self):
        object.__setattr__(self, "rules", tuple(self.rules))

    def __bool__(self) -> bool:
        return bool(self.rules)

    def cap(self, total: np.ndarray, dearest: np.ndarray) -> np.ndarray:
        """What a person pays a day, from the sum and the dearest of their fares."""
        paid = np.asarray(total, dtype=float)
        if self.cap_factor is not None:
            paid = np.minimum(paid, self.cap_factor * np.asarray(dearest, dtype=float))
        if self.daily_cap is not None:
            paid = np.minimum(paid, self.daily_cap)
        return paid

    # -- vectorised -----------------------------------------------------------
    def trip_fares(self, schedule, ride_leg: np.ndarray, board: np.ndarray, alight: np.ndarray,
                   ride_distance: np.ndarray, n_legs: int) -> tuple[np.ndarray, np.ndarray]:
        """``(fare, rule)`` per leg, for the trips made of the rides given
        (``ride_leg``: each ride's leg, rides of a leg contiguous and in
        order; ``board`` and ``alight``: global route stops;
        ``ride_distance``: in-vehicle metres). Legs without rides, and trips
        no rule applies to, have fare 0 and rule -1."""
        fare = np.zeros(n_legs)
        rule_of = np.full(n_legs, -1, dtype=np.int32)
        if not len(ride_leg) or not self.rules:
            return fare, rule_of
        ride_leg = np.asarray(ride_leg, dtype=np.int64)
        starts = np.flatnonzero(np.r_[True, ride_leg[1:] != ride_leg[:-1]])
        ends = np.r_[starts[1:], len(ride_leg)] - 1
        legs = ride_leg[starts]
        board_stop = schedule.rs_stop[board]
        alight_stop = schedule.rs_stop[alight]
        first, last = board_stop[starts], alight_stop[ends]
        route_mode = schedule.route_mode[schedule.rs_route[board]]
        open_ = np.ones(len(legs), dtype=bool)
        beeline = in_vehicle = None
        for k, r in enumerate(self.rules):
            ok = open_.copy()
            if r.modes:
                codes = [schedule.modes.index(m) for m in r.modes if m in schedule.modes]
                bad = ~np.isin(route_mode, codes)
                ok &= np.add.reduceat(bad.astype(np.int64), starts) == 0
            zone = stop_zones(schedule, r.zone_attribute) if r.zone_attribute else None
            if r.zones:
                wanted = [zone_codes(schedule, r.zone_attribute).get(z, -2) for z in r.zones]
                ok &= np.isin(zone[first], wanted) & np.isin(zone[last], wanted)
            if r.type == "flat":
                price = np.full(len(legs), r.price)
            elif r.type == "distance":
                if r.distance == "stops_beeline":
                    if beeline is None:
                        xy = schedule.stop_xy
                        beeline = np.hypot(*(xy[last] - xy[first]).T)
                    d = beeline
                else:
                    if in_vehicle is None:
                        in_vehicle = np.add.reduceat(np.asarray(ride_distance, dtype=float), starts)
                    d = in_vehicle
                bounds = np.array([c.max_distance for c in r.classes])
                c = np.searchsorted(bounds, d, side="left")
                ok &= c < len(bounds)
                c = np.minimum(c, len(bounds) - 1)
                intercept = np.array([x.intercept for x in r.classes])[c]
                slope = np.array([x.slope for x in r.classes])[c]
                price = intercept + slope * d
            else:  # zones
                trip = np.concatenate([np.repeat(np.arange(len(legs)), ends - starts + 1)] * 2)
                z = np.concatenate([zone[board_stop], zone[alight_stop]])
                missing = np.bincount(trip, weights=z < 0, minlength=len(legs)) > 0
                ok &= ~missing
                n_zones = max(int(z.max(initial=-1)) + 1, 1)
                pairs = np.unique(trip * n_zones + np.maximum(z, 0))
                count = np.bincount(pairs // n_zones, minlength=len(legs))
                at = np.array([p.zones for p in r.zone_prices])
                idx = np.maximum(np.searchsorted(at, count, side="right") - 1, 0)
                price = np.array([p.price for p in r.zone_prices])[idx]
            hit = np.flatnonzero(ok)
            fare[legs[hit]] = np.maximum(r.min_fare, price[hit])
            rule_of[legs[hit]] = k
            open_[hit] = False
            if not open_.any():
                break
        return fare, rule_of

    def trajectory_fares(self, tr) -> tuple[np.ndarray, np.ndarray]:
        """``(fare, rule)`` per leg of ``tr`` (a
        :class:`~mobslim.trajectories.Trajectories`): pt legs that arrived
        with every ride completed."""
        b = tr.plans
        n_legs = b.n_legs
        if tr.transit is None or not b.n_rides or not self.rules:
            return np.zeros(n_legs), np.full(n_legs, -1, dtype=np.int32)
        lor = b.leg_of_ride()
        arrived = ~np.isnan(tr.leg_arrival)
        done = np.bincount(lor, weights=np.isnan(tr.ride_alight), minlength=n_legs) == 0
        keep = np.flatnonzero((arrived & done)[lor])
        return self.trip_fares(tr.transit.schedule, lor[keep], b.ride_board_stop[keep],
                               b.ride_alight_stop[keep], tr.ride_distance()[keep], n_legs)

    # -- one trip, in plain Python (the reference) -----------------------------
    def leg_fare(self, schedule, rides: Sequence) -> tuple[float, int]:
        """``(fare, rule)`` of one pt trip from its
        :class:`~mobslim.experience.ExperiencedRide` list; ``(0, -1)`` if it
        pays none (no rides, a ride not completed, or no rule applies)."""
        if not rides or any(r.alight_time is None for r in rides):
            return 0.0, -1
        stops = [(int(schedule.rs_stop[r.board_route_stop]), int(schedule.rs_stop[r.alight_route_stop]))
                 for r in rides]
        first, last = stops[0][0], stops[-1][1]
        modes = {schedule.modes[schedule.route_mode[schedule.rs_route[r.board_route_stop]]] for r in rides}
        for k, r in enumerate(self.rules):
            if r.modes and not modes <= set(r.modes):
                continue
            zone = None
            if r.zone_attribute:
                values = schedule.stop_attributes.get(r.zone_attribute, ())
                zone = [None if v is None else str(v) for v in values] or [None] * schedule.n_stops
            if r.zones and (zone[first] not in r.zones or zone[last] not in r.zones):
                continue
            if r.type == "flat":
                price = r.price
            elif r.type == "distance":
                if r.distance == "stops_beeline":
                    (x0, y0), (x1, y1) = schedule.stop_xy[first], schedule.stop_xy[last]
                    d = math.hypot(x1 - x0, y1 - y0)
                else:
                    d = sum(r_.distance for r_ in rides)
                cls = next((c for c in r.classes if c.max_distance >= d), None)
                if cls is None:
                    continue
                price = cls.intercept + cls.slope * d
            else:
                zs = {zone[s] for pair in stops for s in pair}
                if None in zs:
                    continue
                price = [p.price for p in r.zone_prices if p.zones <= len(zs)][-1]
            return max(r.min_fare, price), k
        return 0.0, -1


# ------------------------------------------------------------------ zones

def stop_zones(schedule, attribute: str) -> np.ndarray:
    """Each stop's zone code under stop attribute ``attribute`` (-1: none)."""
    key = ("fare_zones", attribute)

    def make():
        codes = zone_codes(schedule, attribute)
        values = schedule.stop_attributes.get(attribute)
        if values is None:
            return np.full(schedule.n_stops, -1, dtype=np.int64)
        return np.array([-1 if v is None else codes[str(v)] for v in values], dtype=np.int64)

    return schedule._cached(key, make)


def zone_codes(schedule, attribute: str) -> dict:
    """``{zone name: code}`` of stop attribute ``attribute``."""
    def make():
        values = schedule.stop_attributes.get(attribute, ())
        return {z: i for i, z in enumerate(dict.fromkeys(str(v) for v in values if v is not None))}

    return schedule._cached(("fare_zone_codes", attribute), make)


# ------------------------------------------------------------------ events

def money_events(fares: Fares, tr, factor: np.ndarray, day_end: float):
    """MATSim's money events of ``tr``'s fares (see the module docstring);
    ``factor``: each person's fare factor."""
    from mobslim.events import PersonMoney

    fare, rule = fares.trajectory_fares(tr)
    b = tr.plans
    legs = np.flatnonzero(rule >= 0)
    if not len(legs):
        return []
    plan = b.plan_of_leg()[legs]
    factor = np.broadcast_to(np.asarray(factor, dtype=float), (b.n_plans,))
    events = [PersonMoney(float(tr.leg_arrival[g]), int(p), -float(fare[g] * factor[p]), PT_FARE,
                          fares.rules[rule[g]].transaction_partner)
              for g, p in zip(legs, plan)]
    total = np.bincount(plan, weights=fare[legs], minlength=b.n_plans)
    dearest = np.zeros(b.n_plans)
    np.maximum.at(dearest, plan, fare[legs])
    refund = (total - fares.cap(total, dearest)) * factor
    for p in np.flatnonzero(refund > 1e-12):
        events.append(PersonMoney(float(day_end), int(p), float(refund[p]), PT_REFUND, "pt"))
    return events
