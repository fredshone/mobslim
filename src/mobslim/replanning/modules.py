"""Plan innovation modules: functions ``Plan -> Plan``.

A module must not mutate its input; plans are immutable and modules build new
ones. Modules compose: a strategy applies its modules in order (e.g.
``ChangeTripMode`` then ``Reroute``).

Two forms of the same module:

* ``mutate(plan, ctx, rng)``: one :class:`Plan`, a ``random.Random`` (the
  per-person path). This is all a custom module needs.
* ``mutate_batch(batch, persons, ctx, rng)``: many plans at once, as a
  :class:`~mobslim.planbatch.PlanBatch` (``persons``: the person index of
  each plan; ``rng`` a ``numpy.random.Generator``), returning a batch of the
  same plans changed (:class:`~mobslim.replanning.vectorised.VectorRunner`).
  A module without it is applied plan by plan with ``mutate``.
"""

import math
from dataclasses import dataclass, replace
from random import Random
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from mobslim.planbatch import _I32, PlanBatch
from mobslim.planstore import csr_gather
from mobslim.population import Activity, Leg, Plan, Route, TransitPassengerRoute
from mobslim.replanning.context import ReplanningContext
from mobslim.routing.base import route_many_to_links, route_many_to_links_arrays
from mobslim.routing.disutility import router_factors


@runtime_checkable
class PlanInnovationModule(Protocol):
    def mutate(self, plan: Plan, ctx: ReplanningContext, rng: Random) -> Plan: ...


class Reroute:
    """Route every network leg with the context's routers.

    Departure times are estimated by walking through the plan using activity
    end times/durations and expected leg travel times, so time-dependent
    travel times are respected. Teleported legs keep ``route=None``.

    With ``only_missing=True`` only legs without a route are routed (used to
    prepare initial plans).

    When ``ctx.batch_routing`` is set (the replanning runners set it), the
    legs are not routed here: their routes are cleared and the runner routes
    every new plan afterwards in one batch (:func:`route_plans`), which gives
    the same routes. Modules *after* ``Reroute`` in a strategy then see legs
    without routes, so put ``Reroute`` last.

    A network leg to an activity on a link (``Activity.link``) ends by
    driving through that link, as in MATSim
    (:func:`~mobslim.routing.base.route_many_to_links`).
    """

    def __init__(self, only_missing: bool = False):
        self.only_missing = only_missing

    def mutate(self, plan: Plan, ctx: ReplanningContext, rng: Random) -> Plan:
        if ctx.batch_routing:
            return _clear_routes(plan, ctx, keep_network=self.only_missing)
        if not self.only_missing:
            plan = _clear_routes(plan, ctx, keep_network=False)
        w = ctx.person_transit_weights()
        return route_plans([plan], ctx, None if w is None else [w], [ctx.person_index])[0]

    def mutate_batch(self, batch: PlanBatch, persons, ctx: ReplanningContext, rng) -> PlanBatch:
        if ctx.batch_routing:
            return clear_routes_batch(batch, ctx, keep_network=self.only_missing)
        if not self.only_missing:
            batch = clear_routes_batch(batch, ctx, keep_network=False)
        return route_batch(batch, ctx, persons)


def _clear_routes(plan: Plan, ctx: ReplanningContext, keep_network: bool) -> Plan:
    """Drop the routes :func:`route_plans` should (re)compute: every network
    leg's (unless ``keep_network``) and any route on a teleported leg."""
    modes = ctx.modes
    elements = list(plan.elements)
    changed = False
    for i in range(1, len(elements), 2):
        leg = elements[i]
        if leg.route is not None and not (keep_network and _has_route(leg, modes)):
            elements[i] = replace(leg, route=None)
            changed = True
    return plan.with_elements(elements) if changed else plan


def _has_route(leg: Leg, modes) -> bool:
    """Whether a routed-mode leg has a route of the right type."""
    route = leg.route
    if route is None:
        return False
    if modes.is_transit_mode(leg.mode):
        return route.__class__ is TransitPassengerRoute
    return route.__class__ is Route


def needs_routing(plan: Plan, ctx: ReplanningContext) -> bool:
    """Whether :func:`route_plans` would change ``plan``."""
    modes = ctx.modes
    for leg in plan.elements[1::2]:
        if modes.is_routed_mode(leg.mode):
            if not _has_route(leg, modes):
                return True
        elif leg.route is not None:
            return True
    return False


def routing_groups(ctx: ReplanningContext):
    """Persons whose plans route alike: same transit weights and same
    per-person mode speeds. ``(codes, weights, persons)``: each person's group
    code, and per group its :class:`~mobslim.transit.RaptorWeights` (or
    ``None``) and one person index (for speeds). ``None`` if everyone routes
    alike."""
    tw = ctx.transit_weights
    wcodes = tw.codes if tw is not None and tw.any else None
    scodes, _ = ctx.modes.speed_groups()
    if wcodes is None and scodes is None:
        return None
    n = len(wcodes) if wcodes is not None else len(scodes)
    w = np.asarray(wcodes, dtype=np.int64) if wcodes is not None else np.full(n, -1, dtype=np.int64)
    s = scodes if scodes is not None else np.zeros(n, dtype=np.int64)
    pairs, first, codes = np.unique(np.stack([w, s], axis=1), axis=0, return_index=True,
                                    return_inverse=True)
    weights = [None if wcodes is None else tw.of_code(int(a)) for a, _ in pairs.tolist()]
    persons = first.tolist() if scodes is not None else [None] * len(pairs)
    return codes.reshape(-1), weights, persons


def _mode_ends(network, mode: str, acts) -> tuple[np.ndarray, np.ndarray]:
    """``(links, nodes)`` where ``mode`` enters or leaves the network at the
    activities ``acts`` (:func:`~mobslim.activity_links.mode_links`)."""
    from mobslim.activity_links import mode_links

    links = [-1 if a.link is None else a.link for a in acts]
    return mode_links(network, mode, links, [a.node for a in acts], [a.xy(network) for a in acts])


def _on_mode_network(modes, mode: str, origins, destinations):
    """``(origins, destinations)`` (node indices) to route ``mode`` between.
    For a network mode the mobsim teleports along its route (see
    :class:`~mobslim.modes.Modes`), an origin no ``mode`` link leaves, or a
    destination none enters, is replaced by the nearest node one does, as
    MATSim reaches a mode's network by walking: only the route's time and
    distance are used. Other modes route between the nodes as given."""
    if not modes.is_teleported_network_mode(mode):
        return origins, destinations
    net = modes.network
    out = []
    for nodes, outgoing in ((origins, True), (destinations, False)):
        nodes = np.array(nodes, dtype=np.int64)
        for k in np.flatnonzero(~net.mode_nodes(mode, outgoing)[nodes]).tolist():
            x, y = net.node_xy[nodes[k]].tolist()
            nodes[k] = net.nearest_mode_node(mode, x, y, outgoing)
        out.append(nodes)
    return out[0], out[1]


def route_plans(plans: Sequence[Plan], ctx: ReplanningContext,
                weights: Optional[Sequence] = None,
                persons: Optional[Sequence[Optional[int]]] = None) -> list[Plan]:
    """Route every network leg without a route, in all ``plans`` at once.

    Each plan is walked as :class:`Reroute` walks it (a leg departs when the
    previous activity ends, given the expected travel times of the legs
    before it). Legs are routed in rounds: every plan's first unrouted leg,
    then every plan's next one, and so on, with one ``route_many`` call per
    mode per round. Each route is the one ``router.route`` would return, so
    the result equals routing plan by plan, only faster. Routes on teleported
    legs are dropped. Plans that need nothing are returned as they are.

    ``weights``: one :class:`~mobslim.transit.RaptorWeights` (or ``None``:
    the router's own) per plan, for its transit legs. ``persons``: one person
    index (or ``None``) per plan, whose mode speeds time its teleported legs.
    """
    if weights is not None and all(w is None for w in weights):
        weights = None
    modes = ctx.modes
    out = list(plans)
    # per plan being routed: [index into out, elements, next element, time, changed, person]
    active = [[k, list(p.elements), 0, 0.0, False, None if persons is None else persons[k]]
              for k, p in enumerate(plans) if needs_routing(p, ctx)]
    pending = [s for s in active if _advance(s, modes)]
    while pending:
        by_mode: dict[str, list] = {}
        for s in pending:
            by_mode.setdefault(s[1][s[2]].mode, []).append(s)
        pending = []
        for mode, states in by_mode.items():
            router = ctx.router(mode)
            if modes.is_transit_mode(mode):
                net = modes.network
                args = ([s[1][s[2] - 1].xy(net) for s in states],
                        [s[1][s[2] + 1].xy(net) for s in states],
                        [s[3] for s in states])
                if weights is None:
                    routes = router.route_many_xy(*args)
                else:
                    routes = router.route_many_xy(*args, weights=[weights[s[0]] for s in states])
            else:
                origins = [s[1][s[2] - 1] for s in states]
                dests = [s[1][s[2] + 1] for s in states]
                ends = [_mode_ends(modes.network, mode, acts) for acts in (origins, dests)]
                o_nodes, d_nodes = _on_mode_network(modes, mode, ends[0][1], ends[1][1])
                routes = route_many_to_links(
                    router, modes.network, mode,
                    [int(v) for v in o_nodes], [None if v < 0 else int(v) for v in ends[0][0]],
                    [int(v) for v in d_nodes], [None if v < 0 else int(v) for v in ends[1][0]],
                    [s[3] for s in states],
                    _factors(router, [s[5] for s in states], ctx.iteration),
                    modes.free_link_times(mode),
                )
            for s, route in zip(states, routes):
                elements, i = s[1], s[2]
                elements[i] = replace(elements[i], route=route)
                s[2], s[3], s[4] = i + 1, s[3] + route.travel_time, True
                if _advance(s, modes):
                    pending.append(s)
    for k, elements, _, _, changed, _ in active:
        if changed:
            out[k] = out[k].with_elements(elements)
    return out


def _factors(router, persons, iteration: int):
    """:func:`router_factors` for persons that may be ``None`` (factor 1)."""
    if all(p is None for p in persons):
        return None
    known = np.array([p is not None for p in persons])
    f = router_factors(router, np.array([p if p is not None else 0 for p in persons]), iteration)
    return None if f is None else np.where(known, f, 1.0)


def _advance(state: list, modes) -> bool:
    """Walk ``state`` to its next network leg without a route (``True``) or
    to the end of the plan (``False``), updating the clock."""
    _, elements, i, time, changed, person = state
    n = len(elements)
    while i < n:
        element = elements[i]
        if i % 2 == 0:  # activity
            end = element.planned_end(time)
            time = end if end is not None else time
        elif modes.is_routed_mode(element.mode):
            if not _has_route(element, modes):
                state[2], state[3], state[4] = i, time, changed
                return True
            time += element.route.travel_time
        else:
            if element.route is not None:
                elements[i] = replace(element, route=None)
                changed = True
            net = modes.network
            time += modes.teleport(
                element.mode, elements[i - 1].xy(net), elements[i + 1].xy(net), element.travel_time,
                person,
            )[0]
        i += 1
    state[2], state[3], state[4] = i, time, changed
    return False


class TimeAllocationMutator:
    """Shift each activity's end time (or, without one, its duration) by
    ``U(-range, +range)`` (MATSim's ``TimeAllocationMutator``).

    The last activity is untouched. Times are clamped at 0, and end times
    at ``latest_end_time`` (MATSim's ``latestActivityEndTime``, 24:00 there;
    ``inf`` here unless set). With ``around_initial_end_time`` (MATSim's
    ``mutateAroundInitialEndTimeOnly``), end times are shifted from each
    person's initial end times (the context's ``initial_end_times``, kept
    by the controllers), not from the plan's, so mutations do not add up;
    durations are always shifted from the plan's. A person whose plan has a
    different number of activities than their initial one, or a context
    without initial end times, is shifted from the plan's.
    """

    def __init__(self, mutation_range: float = 1800.0, around_initial_end_time: bool = False,
                 latest_end_time: float = math.inf):
        self.mutation_range = mutation_range
        self.around_initial_end_time = around_initial_end_time
        self.latest_end_time = latest_end_time

    def _initial(self, ctx: ReplanningContext):
        return ctx.initial_end_times if self.around_initial_end_time else None

    def mutate(self, plan: Plan, ctx: ReplanningContext, rng: Random) -> Plan:
        r = self.mutation_range
        elements = list(plan.elements)
        initial = self._initial(ctx)
        base = None
        if initial is not None and ctx.person_index is not None:
            lo, hi = initial.offsets[ctx.person_index], initial.offsets[ctx.person_index + 1]
            if hi - lo == (len(elements) + 1) // 2:
                base = initial.end_time[lo:hi]
        for i in range(0, len(elements) - 1, 2):
            act: Activity = elements[i]
            shift = rng.uniform(-r, r)
            if act.end_time is not None:
                end = act.end_time
                if base is not None and not math.isnan(base[i // 2]):
                    end = float(base[i // 2])
                elements[i] = replace(act, end_time=min(max(0.0, end + shift), self.latest_end_time))
            elif act.duration is not None:
                elements[i] = replace(act, duration=max(0.0, act.duration + shift))
        return plan.with_elements(elements)

    def mutate_batch(self, batch: PlanBatch, persons, ctx: ReplanningContext, rng) -> PlanBatch:
        r = self.mutation_range
        shift = rng.uniform(-r, r, batch.n_acts)
        last = np.zeros(batch.n_acts, dtype=bool)
        last[batch.act_offsets[1:] - 1] = True
        end, dur = batch.act_end_time, batch.act_duration
        initial = self._initial(ctx)
        if initial is not None:
            persons = np.asarray(persons, dtype=np.int64)
            n_acts = np.diff(batch.act_offsets)
            lo = initial.offsets[persons]
            same = initial.offsets[persons + 1] - lo == n_acts  # plans shaped as the initial one
            plan_of = np.repeat(np.arange(len(n_acts)), n_acts)
            k = np.arange(batch.n_acts) - np.repeat(batch.act_offsets[:-1], n_acts)
            at = np.where(same[plan_of], lo[plan_of] + k, 0)
            base = np.where(same[plan_of], initial.end_time[at] if len(initial.end_time) else np.nan,
                            np.nan)
            end = np.where(np.isnan(base) | np.isnan(end), end, base)
        has_end = ~last & ~np.isnan(end)
        has_dur = ~last & np.isnan(end) & ~np.isnan(dur)
        new_end = np.where(has_end, np.minimum(np.maximum(0.0, end + shift), self.latest_end_time),
                           batch.act_end_time)
        new_dur = np.where(has_dur, np.maximum(0.0, dur + shift), dur)
        return replace(batch, act_end_time=new_end, act_duration=new_dur)


class ChangeTripMode:
    """Switch all legs to a randomly chosen different mode from ``modes``.

    Routes are dropped; combine with :class:`Reroute` in the same strategy.

    With ``ignore_car_availability=False`` (MATSim's
    ``changeMode.ignoreCarAvailability=false``), ``car_mode`` is not chosen
    for persons without a car; if no mode is left, the plan is unchanged.
    Who has none: with ``availability_attribute``, persons whose boolean
    attribute of that name is false (the mobslim config's
    ``persons.car_availability``); otherwise, as MATSim, persons whose
    ``carAvail`` attribute is ``"never"`` or whose ``hasLicense`` is ``"no"``.
    """

    def __init__(self, modes: Sequence[str], ignore_car_availability: bool = True,
                 car_mode: str = "car", availability_attribute: Optional[str] = None):
        if len(modes) < 2:
            raise ValueError("ChangeTripMode needs at least two modes.")
        self.modes = tuple(modes)
        self.ignore_car_availability = ignore_car_availability
        self.car_mode = car_mode
        self.availability_attribute = availability_attribute

    def _car_unavailable(self, ctx: ReplanningContext) -> bool:
        if self.availability_attribute is not None:
            return ctx.attribute(self.availability_attribute, True) is False
        return (ctx.attribute("carAvail") == "never"
                or ctx.attribute("hasLicense") == "no")

    def mutate(self, plan: Plan, ctx: ReplanningContext, rng: Random) -> Plan:
        legs = plan.legs
        if not legs:
            return plan
        current = legs[0].mode
        choices = [m for m in self.modes if m != current]
        if (not self.ignore_car_availability and self.car_mode in choices
                and ctx.attributes is not None and self._car_unavailable(ctx)):
            choices.remove(self.car_mode)
            if not choices:
                return plan
        mode = rng.choice(choices)
        elements = [
            Leg(mode) if isinstance(e, Leg) else e for e in plan.elements
        ]
        return plan.with_elements(elements)

    def _car_unavailable_many(self, ctx: ReplanningContext, persons: np.ndarray) -> np.ndarray:
        attrs = ctx.attributes

        def equals(name, value):
            col = attrs.get(name)
            if col is None:
                return np.zeros(len(persons), dtype=bool)
            return np.array([v == value and v is not None and type(v) is type(value)
                             for v in col[persons].tolist()], dtype=bool)

        if self.availability_attribute is not None:
            return equals(self.availability_attribute, False)
        return equals("carAvail", "never") | equals("hasLicense", "no")

    def mutate_batch(self, batch: PlanBatch, persons, ctx: ReplanningContext, rng) -> PlanBatch:
        persons = np.asarray(persons, dtype=np.int64)
        n = batch.n_plans
        n_legs = np.diff(batch.leg_offsets)
        u = rng.random(n)
        if not batch.n_legs:
            return batch
        modes = list(batch.modes)
        for m in self.modes:
            if m not in modes:
                modes.append(m)
        code = {m: i for i, m in enumerate(modes)}
        own = np.array([code[m] for m in self.modes], dtype=np.int64)
        has_legs = n_legs > 0
        first_leg = np.minimum(batch.leg_offsets[:-1], max(batch.n_legs - 1, 0))
        current = np.where(has_legs, batch.leg_mode[first_leg], -1)
        allowed = own[None, :] != current[:, None]  # (plans, modes): the choices
        if (not self.ignore_car_availability and self.car_mode in self.modes
                and ctx.attributes is not None):
            no_car = self._car_unavailable_many(ctx, persons)
            allowed[no_car, self.modes.index(self.car_mode)] = False
        count = allowed.sum(axis=1)
        change = has_legs & (count > 0)
        k = np.minimum((u * count).astype(np.int64), np.maximum(count - 1, 0))
        pick = (np.cumsum(allowed, axis=1) <= k[:, None]).sum(axis=1)  # k-th allowed mode
        new_mode = own[np.minimum(pick, len(own) - 1)]
        legs = batch.plan_of_leg()
        changed = change[legs]
        if not changed.any():
            return batch
        leg_mode = np.where(changed, new_mode[legs], batch.leg_mode).astype(np.int32)
        return _set_routes(replace(batch, modes=tuple(modes), leg_mode=leg_mode,
                                   leg_travel_time=np.where(changed, np.nan, batch.leg_travel_time)),
                           clear=changed)


# --------------------------------------------------------- subtour mode choice

# MATSim's SubtourModeChoice.Behavior values (fromAllModesToSpecifiedModes,
# deprecated in MATSim, is not supported)
BETWEEN_ALL = "betweenAllAndFewerConstraints"
FROM_SPECIFIED = "fromSpecifiedModesToSpecifiedModes"
SUBTOUR_BEHAVIORS = (BETWEEN_ALL, FROM_SPECIFIED)


@dataclass(eq=False)
class Subtour:
    """Trips ``first .. end - 1`` of a plan (with any subtours nested in
    them); ``closed``: they start and end at the same location (else the
    plan's open root); ``parent``: the smallest subtour containing it
    (``None``: a top-level subtour). As MATSim's ``TripStructureUtils.Subtour``."""

    first: int
    end: int
    closed: bool
    parent: Optional["Subtour"] = None


def _same(a, b, coord_distance: float = 0.0) -> bool:
    """Whether two locations (see :func:`_location`) are the same place: equal,
    or (``coord_distance > 0``) coordinates at most that far apart (MATSim's
    ``subtourModeChoice.coordDistance``)."""
    if a == b:
        return True
    if coord_distance > 0 and a is not None and b is not None and _is_xy(a) and _is_xy(b):
        return math.hypot(a[0] - b[0], a[1] - b[1]) <= coord_distance
    return False


def _is_xy(loc) -> bool:
    return isinstance(loc[0], float)


def subtour_tree(locations: Sequence, coord_distance: float = 0.0) -> list[Subtour]:
    """The subtours of a plan whose activities are at ``locations`` (one
    hashable per activity), as MATSim's ``TripStructureUtils.getSubtoursFromTrips``:
    trip ``i`` goes from ``locations[i]`` to ``locations[i + 1]``; a trip
    whose destination is the origin of an earlier trip not yet in a closed
    subtour (the last such; with ``coord_distance``, the last within that
    distance: see :func:`_same`) closes the subtour from there to it. In the
    order they close (inner before outer); if some trips close no subtour
    (an open plan), the open root (all trips, ``closed=False``) comes last.
    Each subtour's ``parent`` is the first later one that encloses it."""
    origins: list = []
    out: list[Subtour] = []
    n = max(len(locations) - 1, 0)
    in_closed = [False] * n

    def add(new: Subtour) -> None:
        for s in out:
            if s.parent is None and s.first >= new.first:
                s.parent = new
        out.append(new)

    for i in range(n):
        origins.append(locations[i])
        dest = locations[i + 1]
        for k in range(len(origins) - 1, -1, -1):  # lastIndexOf
            if origins[k] is not None and _same(origins[k], dest, coord_distance):
                for j in range(k, i + 1):
                    origins[j] = None  # visited inside a closed subtour: no anchor
                    in_closed[j] = True
                add(Subtour(k, i + 1, True))
                break
    if not all(in_closed):
        add(Subtour(0, n, False))
    return out


def subtours(locations: Sequence, coord_distance: float = 0.0) -> list[tuple[int, int]]:
    """The closed subtours of :func:`subtour_tree` as ``(first, end)``, in
    the order they close."""
    return [(s.first, s.end) for s in subtour_tree(locations, coord_distance) if s.closed]


def subtour_choice_set(locations: Sequence, trip_modes: Sequence[str], modes: Sequence[str],
                       chain_based: Sequence[str], permissible: Sequence[str],
                       single_trip_modes: Optional[Sequence[str]] = None,
                       behavior: str = "betweenAllAndFewerConstraints",
                       coord_distance: float = 0.0) -> list:
    """MATSim's ``ChooseRandomLegModeForSubtour.determineChoiceSet``:
    ``[(first, end, mode)]``, each subtour that may switch with each mode it
    may switch to (see :func:`_choice_set`)."""
    return [(s.first, s.end, m) for s, m in _choice_set(
        locations, trip_modes, modes, chain_based, permissible, single_trip_modes, behavior,
        coord_distance=coord_distance)[0]]


def _mixed(tree, s, trip_modes, chain_based) -> bool:
    """Whether subtour ``s`` (not the whole plan) mixes a chain-based mode
    with another among the trips outside its nested subtours."""
    if s.first == 0 and s.end == len(trip_modes):
        return False
    nested = set()
    for c in tree:
        if c.parent is s:
            nested.update(range(c.first, c.end))
    own = {trip_modes[t] for t in range(s.first, s.end) if t not in nested}
    return len(own) > 1 and bool(own & set(chain_based))


def _choice_set(locations, trip_modes, modes, chain_based, permissible, single_trip_modes,
                behavior, skip_mixed: bool = False, coord_distance: float = 0.0):
    """``([(Subtour, mode)], subtours)``. The subtours are those of
    :func:`subtour_tree`; with ``betweenAllAndFewerConstraints``, also the
    whole plan, first and without children or parent, if no subtour covers
    every trip. A subtour is skipped if a trip uses a mode not in ``modes``,
    and (``fromSpecifiedModesToSpecifiedModes``) if it is not closed.

    A subtour may switch only if it does not move a chain-based vehicle
    (each chain-based mode it uses leaves from where it last arrives), or
    (``betweenAllAndFewerConstraints``) if it is top-level. It may switch to
    any ``permissible`` mode, a chain-based one only if that vehicle is at
    the subtour's start: at the first activity's location, or where the
    last trip with that mode before the subtour ended (a one-trip subtour
    tests ``single_trip_modes``, default ``chain_based``; places compare
    with :func:`_same`). Excluded:
    ``betweenAllAndFewerConstraints``, a mode every trip of the subtour
    already uses; ``fromSpecifiedModesToSpecifiedModes``, its first trip's mode.
    """
    if behavior not in SUBTOUR_BEHAVIORS:
        raise ValueError(f"behavior must be one of {SUBTOUR_BEHAVIORS}, got {behavior!r}.")
    between = behavior == BETWEEN_ALL
    single = chain_based if single_trip_modes is None else single_trip_modes
    chain = set(chain_based)
    home = locations[0]
    known = set(modes)
    n = len(trip_modes)
    tree = subtour_tree(locations, coord_distance)
    candidates = list(tree)
    if between and n and not any(s.first == 0 and s.end == n for s in tree):
        candidates.insert(0, Subtour(0, n, False))  # the whole plan (MATSim's unclosed root)
    out = []
    for s in candidates:
        if not s.closed and not between:
            continue
        trips = range(s.first, s.end)
        if any(trip_modes[t] not in known for t in trips):
            continue
        if between and skip_mixed and _mixed(tree, s, trip_modes, chain_based):
            continue
        start = locations[s.first]
        usable_chain = set()
        for m in (single if s.end - s.first == 1 else chain_based):
            vehicle = home
            for t in range(s.first - 1, -1, -1):
                if trip_modes[t] == m:
                    vehicle = locations[t + 1]
                    break
            if _same(vehicle, start, coord_distance):
                usable_chain.add(m)
        usable = []
        if (_mass_conserving(locations, trip_modes, s.first, s.end, chain_based, coord_distance)
                or (between and s.parent is None)):
            usable = [m for m in permissible if m not in chain or m in usable_chain]
        if between:
            usable = [m for m in usable if not all(trip_modes[t] == m for t in trips)]
        else:
            usable = [m for m in usable if m != trip_modes[s.first]]
        out.extend((s, m) for m in usable)
    return out, tree


def _mass_conserving(locations, trip_modes, first: int, end: int, chain_based,
                     coord_distance: float = 0.0) -> bool:
    """Each chain-based mode the subtour uses leaves from where it last arrives."""
    for m in chain_based:
        used = [t for t in range(first, end) if trip_modes[t] == m]
        if used and not _same(locations[used[0]], locations[used[-1] + 1], coord_distance):
            return False
    return True


class SubtourModeChoice:
    """MATSim's ``SubtourModeChoice`` (``ChooseRandomLegModeForSubtour``):
    pick one subtour and one mode it may switch to (see :func:`_choice_set`),
    uniformly among all such pairs, and set every trip of the subtour to it.
    Routes of changed legs are dropped; put :class:`Reroute` after it.

    ``behavior`` (MATSim's ``subtourModeChoice.behavior``):
    ``"betweenAllAndFewerConstraints"`` (the default here; MATSim's default
    is the other) also switches open plans and the whole day at once, lets
    top-level subtours move a chain-based vehicle, and excludes only a mode
    every trip of the subtour already uses. As MATSim, it raises
    ``ValueError`` if the subtour it switches mixes a chain-based mode with
    another among the trips outside its nested subtours (and is not the
    whole plan): it could never switch back to that. ``on_mixed="skip"``
    leaves such subtours out of the choice set instead.
    ``"fromSpecifiedModesToSpecifiedModes"``: closed subtours only, vehicles
    never moved, the first trip's mode excluded.

    An activity's location is its coordinates, else its link, else its node
    (MATSim: its facility, else its link). With
    ``consider_car_availability``, ``car_mode`` is not permissible for
    persons without a car (as :class:`ChangeTripMode`). With probability
    ``proba_single_trip`` (and at least two non-chain-based ``modes``, and
    some trip not chain-based), one random trip using a non-chain-based mode
    switches to another non-chain-based mode instead (MATSim's
    ``probaForRandomSingleTripMode``).

    One trip is one leg here (mobslim has no stage activities).
    """

    def __init__(self, modes: Sequence[str], chain_based_modes: Sequence[str] = ("car",),
                 consider_car_availability: bool = False, proba_single_trip: float = 0.0,
                 car_mode: str = "car", availability_attribute: Optional[str] = None,
                 single_trip_subtour_modes: Optional[Sequence[str]] = None,
                 behavior: str = BETWEEN_ALL, on_mixed: str = "raise",
                 coord_distance: float = 0.0):
        if behavior not in SUBTOUR_BEHAVIORS:
            raise ValueError(f"behavior must be one of {SUBTOUR_BEHAVIORS}, got {behavior!r}.")
        if on_mixed not in ("raise", "skip"):
            raise ValueError(f"on_mixed must be 'raise' or 'skip', got {on_mixed!r}.")
        if coord_distance < 0:
            raise ValueError("coord_distance must be >= 0.")
        self.behavior = behavior
        self.on_mixed = on_mixed
        self.coord_distance = float(coord_distance)
        if len(modes) < 2:
            raise ValueError("SubtourModeChoice needs at least two modes.")
        if not 0 <= proba_single_trip <= 1:
            raise ValueError("proba_single_trip must be in [0, 1].")
        self.modes = tuple(modes)
        self.chain_based_modes = tuple(chain_based_modes)
        self.consider_car_availability = consider_car_availability
        self.proba_single_trip = proba_single_trip
        self.car_mode = car_mode
        self.availability_attribute = availability_attribute
        self.single_trip_subtour_modes = (None if single_trip_subtour_modes is None
                                          else tuple(single_trip_subtour_modes))
        self._non_chain = tuple(m for m in self.modes if m not in self.chain_based_modes)
        self._availability = ChangeTripMode(("_a", "_b"), car_mode=car_mode,
                                            availability_attribute=availability_attribute)

    def _permissible(self, no_car: bool) -> tuple:
        if no_car:
            return tuple(m for m in self.modes if m != self.car_mode)
        return self.modes

    def new_modes(self, locations: Sequence, trip_modes: Sequence[str], no_car: bool,
                  u_single: float, u_pick: float, u_mode: float) -> Optional[list]:
        """The plan's trip modes after the change (``None``: unchanged), from
        three uniform draws: single-trip-or-subtour, which candidate (or
        trip), which mode (single trip only)."""
        if not trip_modes:
            return None
        nc = self._non_chain
        if (self.proba_single_trip > 0 and len(nc) >= 2 and u_single < self.proba_single_trip
                and not all(m in self.chain_based_modes for m in trip_modes)):
            trips = [t for t, m in enumerate(trip_modes) if m in nc]
            t = trips[min(int(u_pick * len(trips)), len(trips) - 1)]
            others = [m for m in nc if m != trip_modes[t]]
            out = list(trip_modes)
            out[t] = others[min(int(u_mode * len(others)), len(others) - 1)]
            return out
        choices, tree = _choice_set(locations, trip_modes, self.modes, self.chain_based_modes,
                                    self._permissible(no_car), self.single_trip_subtour_modes,
                                    self.behavior, self.on_mixed == "skip",
                                    self.coord_distance)
        if not choices:
            return None
        s, mode = choices[min(int(u_pick * len(choices)), len(choices) - 1)]
        if self.behavior == BETWEEN_ALL and _mixed(tree, s, trip_modes, self.chain_based_modes):
            own = {trip_modes[t] for t in range(s.first, s.end)}
            raise ValueError(
                f"Subtour of trips {s.first}..{s.end - 1} mixes chain-based and other modes "
                f"({', '.join(sorted(own))}): subtour mode choice could never switch back to "
                "this (as MATSim, which raises). Adjust the plans, use on_mixed='skip', or "
                "behavior 'fromSpecifiedModesToSpecifiedModes'.")
        out = list(trip_modes)
        for t in range(s.first, s.end):
            if out[t] in self.modes:
                out[t] = mode
        return out

    def mutate(self, plan: Plan, ctx: ReplanningContext, rng: Random) -> Plan:
        acts, legs = plan.activities, plan.legs
        if not legs:
            return plan
        no_car = (self.consider_car_availability and ctx.attributes is not None
                  and self._availability._car_unavailable(ctx))
        cd = self.coord_distance
        locations = [_location(a.x, a.y, a.link, a.node, cd) for a in acts]
        new = self.new_modes(locations, [leg.mode for leg in legs], no_car,
                             rng.random(), rng.random(), rng.random())
        if new is None:
            return plan
        elements = list(plan.elements)
        for k, mode in enumerate(new):
            if mode != legs[k].mode:
                elements[2 * k + 1] = Leg(mode)
        return plan.with_elements(elements)

    def mutate_batch(self, batch: PlanBatch, persons, ctx: ReplanningContext, rng) -> PlanBatch:
        persons = np.asarray(persons, dtype=np.int64)
        n = batch.n_plans
        u = rng.random((n, 3))
        if not batch.n_legs:
            return batch
        no_car = np.zeros(n, dtype=bool)
        if self.consider_car_availability and ctx.attributes is not None:
            no_car = self._availability._car_unavailable_many(ctx, persons)
        modes = list(batch.modes)
        for m in self.modes:
            if m not in modes:
                modes.append(m)
        code = {m: i for i, m in enumerate(modes)}
        xy = batch.act_xy.tolist()
        link, node = batch.act_link.tolist(), batch.act_node.tolist()
        act_off, leg_off = batch.act_offsets.tolist(), batch.leg_offsets.tolist()
        leg_mode = batch.leg_mode.copy()
        names = [modes[c] for c in batch.leg_mode.tolist()]
        u_l, nc_l = u.tolist(), no_car.tolist()
        for p in range(n):
            a0, a1, l0, l1 = act_off[p], act_off[p + 1], leg_off[p], leg_off[p + 1]
            if l1 == l0:
                continue
            locations = [_location(xy[a][0], xy[a][1], link[a], node[a], self.coord_distance)
                         for a in range(a0, a1)]
            new = self.new_modes(locations, names[l0:l1], nc_l[p], *u_l[p])
            if new is not None:
                leg_mode[l0:l1] = [code[m] for m in new]
        changed = leg_mode != batch.leg_mode
        if not changed.any():
            return batch
        return _set_routes(replace(batch, modes=tuple(modes), leg_mode=leg_mode.astype(np.int32),
                                   leg_travel_time=np.where(changed, np.nan, batch.leg_travel_time)),
                           clear=changed)


def _location(x, y, link, node, coord_distance: float = 0.0):
    """An activity's location for subtours, as MATSim's (without facilities):
    its link, or with ``coord_distance > 0`` its coordinates (compared
    within that distance, :func:`_same`); else whichever of coordinates,
    link and node it has, in that order."""
    has_xy = x is not None and y is not None and x == x and y == y
    has_link = link is not None and link >= 0
    if has_xy and (coord_distance > 0 or not has_link):
        return (float(x), float(y))
    if has_link:
        return ("link", int(link))
    return ("node", int(node))


# ------------------------------------------------------------------ batches

def _set_routes(batch: PlanBatch, clear: np.ndarray, new: Optional[dict] = None,
                net: Optional[list] = None) -> PlanBatch:
    """``batch`` with the routes of legs ``clear`` (bool per leg) removed and
    ``new`` (``{leg: Route or TransitPassengerRoute}``) set; other legs keep theirs.
    ``net``: more new network routes, as blocks of arrays ``(legs, lengths,
    links, travel_time, distance)`` (see :func:`route_many_to_links_arrays`)."""
    new = new or {}
    n_legs = batch.n_legs
    new_legs = sorted(new)
    pt_legs = [leg for leg in new_legs if new[leg].__class__ is TransitPassengerRoute]
    net_legs = [leg for leg in new_legs if new[leg].__class__ is not TransitPassengerRoute]
    # every new network route as one block of arrays, in leg order
    blocks = list(net or ())
    if net_legs:
        blocks.append((np.array(net_legs, dtype=np.int64),
                       np.array([len(new[leg].data) >> 2 for leg in net_legs], dtype=np.int64),
                       np.frombuffer(b"".join(new[leg].data for leg in net_legs), dtype=_I32),
                       np.array([new[leg].travel_time for leg in net_legs], dtype=float),
                       np.array([new[leg].distance for leg in net_legs], dtype=float)))
    if blocks:
        legs = np.concatenate([b[0] for b in blocks]).astype(np.int64)
        lengths = np.concatenate([b[1] for b in blocks]).astype(np.int64)
        net_links = np.concatenate([b[2] for b in blocks]).astype(_I32, copy=False)
        net_tt = np.concatenate([b[3] for b in blocks])
        net_dist = np.concatenate([b[4] for b in blocks])
        order = np.argsort(legs, kind="stable")
        offsets = np.zeros(len(legs) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        idx, _ = csr_gather(offsets, order)
        legs, lengths, net_links = legs[order], lengths[order], net_links[idx]
        net_tt, net_dist = net_tt[order], net_dist[order]
    else:
        legs = np.zeros(0, dtype=np.int64)
        lengths = np.zeros(0, dtype=np.int64)
        net_links = np.zeros(0, dtype=_I32)
        net_tt = net_dist = np.zeros(0)
    new_net = np.zeros(n_legs, dtype=bool)
    new_net[legs] = True
    new_pt = np.zeros(n_legs, dtype=bool)
    new_pt[pt_legs] = True
    is_new = new_net | new_pt
    keep = batch.leg_routed & ~clear & ~is_new
    keep_net = keep & ~batch.leg_pt_route
    keep_pt = keep & batch.leg_pt_route

    def rebuild(old_offsets, keep_mask, new_mask, old_values, new_values, new_lengths, width):
        lengths = np.where(keep_mask, np.diff(old_offsets), 0)
        if new_mask.any():
            lengths[new_mask] = new_lengths
        offsets = np.zeros(n_legs + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        values = np.empty((offsets[-1], width), dtype=np.int32)
        dst, _ = csr_gather(offsets, np.flatnonzero(keep_mask))
        src, _ = csr_gather(old_offsets, np.flatnonzero(keep_mask))
        values[dst] = old_values[src]
        dst, _ = csr_gather(offsets, np.flatnonzero(new_mask))
        values[dst] = new_values
        return offsets, values

    route_offsets, links = rebuild(
        batch.route_offsets, keep_net, new_net, batch.route_links.reshape(-1, 1),
        net_links.reshape(-1, 1), lengths, 1)
    pt_data = [new[leg].data for leg in pt_legs]
    old_rides = np.column_stack([batch.ride_board_stop, batch.ride_alight_stop])
    ride_offsets, rides = rebuild(
        batch.ride_offsets, keep_pt, new_pt, old_rides,
        np.frombuffer(b"".join(pt_data), dtype=_I32).reshape(-1, 2),
        [len(d) // 8 for d in pt_data], 2)
    routed = keep | is_new
    rtime = np.where(keep, batch.leg_route_time, np.nan)
    rdist = np.where(keep, batch.leg_route_distance, np.nan)
    rtime[legs], rdist[legs] = net_tt, net_dist
    if pt_legs:
        rtime[pt_legs] = [new[leg].travel_time for leg in pt_legs]
        rdist[pt_legs] = [new[leg].distance for leg in pt_legs]
    return replace(
        batch, leg_routed=routed, leg_pt_route=(keep_pt | new_pt), route_offsets=route_offsets,
        route_links=links[:, 0].copy(), ride_offsets=ride_offsets,
        ride_board_stop=rides[:, 0].copy(), ride_alight_stop=rides[:, 1].copy(),
        leg_route_time=rtime, leg_route_distance=rdist)


def _mode_kinds(batch: PlanBatch, modes) -> tuple[np.ndarray, np.ndarray]:
    """Per leg: is its mode routed (network or transit), is it transit."""
    routed = np.array([modes.is_routed_mode(m) for m in batch.modes], dtype=bool)
    transit = np.array([modes.is_transit_mode(m) for m in batch.modes], dtype=bool)
    if not batch.n_legs:
        return np.zeros(0, bool), np.zeros(0, bool)
    return routed[batch.leg_mode], transit[batch.leg_mode]


def clear_routes_batch(batch: PlanBatch, ctx: ReplanningContext, keep_network: bool) -> PlanBatch:
    """Vectorised ``_clear_routes``: drop every route, except (with
    ``keep_network``) routed-mode legs' routes of the right type."""
    _, transit = _mode_kinds(batch, ctx.modes)
    # as _has_route: a route of the mode's type (teleported legs' routes are
    # dropped later, by routing)
    valid = batch.leg_routed & (batch.leg_pt_route == transit)
    clear = batch.leg_routed & ~(keep_network & valid)
    return _set_routes(batch, clear) if clear.any() else batch


def route_batch(batch: PlanBatch, ctx: ReplanningContext, persons=None,
                factor_persons=None) -> PlanBatch:
    """Vectorised :func:`route_plans`: route every routed-mode leg without a
    route of the right type and drop teleported legs' routes, for all plans
    of ``batch`` (``persons``: each plan's person index, for per-person
    transit weights and teleport speeds, and the distance-cost factors of a
    random travel disutility; ``factor_persons``: the latter's persons, if
    they differ).

    Every plan's clock is walked as :func:`route_plans` walks it (with the
    same arithmetic, so departure times are equal), leg position by leg
    position across plans; the legs to route at each position are routed
    with one ``route_many`` call per mode. The routes are therefore the ones
    :func:`route_plans` returns.
    """
    modes = ctx.modes
    net = modes.network
    routed, transit = _mode_kinds(batch, modes)
    valid = batch.leg_routed & (batch.leg_pt_route == transit)
    need = routed & ~valid
    drop = ~routed & batch.leg_routed
    if not (need.any() or drop.any()):
        return batch
    plan_of_leg = batch.plan_of_leg()
    active = np.zeros(batch.n_plans, dtype=bool)
    active[plan_of_leg[need | drop]] = True
    tw = ctx.transit_weights
    use_weights = tw is not None and tw.any and persons is not None
    persons = None if persons is None else np.asarray(persons, dtype=np.int64)
    factor_persons = persons if factor_persons is None else np.asarray(factor_persons, dtype=np.int64)
    xy = batch.resolved_act_xy(net)
    # where each leg enters and leaves the network (its mode's nearest link
    # where it may not use the activity's)
    leg_ol, leg_on, leg_dl, leg_dn = batch.leg_ends(net, modes.routed_network_modes)
    n_legs = np.diff(batch.leg_offsets)
    act_off, leg_off = batch.act_offsets, batch.leg_offsets
    end, dur = batch.act_end_time, batch.act_duration
    clock = np.zeros(batch.n_plans)
    new: dict[int, object] = {}
    net_routes: list = []  # blocks of network routes as arrays
    teleport_params = {m: modes.teleported[m] for m in batch.modes if m in modes.teleported}
    for j in range(int(n_legs[active].max(initial=0))):
        p = np.flatnonzero(active & (n_legs > j))
        a = act_off[p] + j
        t = clock[p]
        e, d = end[a], dur[a]
        t = np.where(~np.isnan(e), np.maximum(t, e), np.where(~np.isnan(d), t + d, t))
        legs = leg_off[p] + j
        # legs that keep their route
        ok = routed[legs] & ~need[legs]
        t[ok] = t[ok] + batch.leg_route_time[legs[ok]]
        # teleported legs (their routes, if any, are dropped below)
        tele = np.flatnonzero(~routed[legs])
        if len(tele):
            t[tele] = t[tele] + _teleport_times(batch, legs[tele], a[tele], xy, modes,
                                                teleport_params,
                                                None if persons is None else persons[p[tele]])
        # legs to route now, one route_many call per mode
        todo = np.flatnonzero(need[legs])
        todo_modes = batch.leg_mode[legs[todo]]
        for code in np.unique(todo_modes).tolist():
            mode = batch.modes[code]
            ks = todo[todo_modes == code]
            o, dst = a[ks], a[ks] + 1
            router = ctx.router(mode)
            lk = legs[ks]
            if not modes.is_transit_mode(mode):
                o_nodes, d_nodes = _on_mode_network(modes, mode, leg_on[lk], leg_dn[lk])
                factors = (None if factor_persons is None
                           else router_factors(router, factor_persons[p[ks]], ctx.iteration))
                arrays = route_many_to_links_arrays(
                    router, net, mode, o_nodes, leg_ol[lk],
                    d_nodes, leg_dl[lk], t[ks], factors, modes.free_link_times(mode))
                if arrays is not None:
                    net_routes.append((legs[ks], *arrays))
                    t[ks] = t[ks] + arrays[2]
                    continue
            if modes.is_transit_mode(mode):
                args = ([tuple(v) for v in xy[o].tolist()], [tuple(v) for v in xy[dst].tolist()],
                        t[ks].tolist())
                if use_weights:
                    w = [tw.of(int(i)) for i in persons[p[ks]]]
                    routes = (router.route_many_xy(*args, weights=w) if any(x is not None for x in w)
                              else router.route_many_xy(*args))
                else:
                    routes = router.route_many_xy(*args)
            else:
                o_nodes, d_nodes = _on_mode_network(modes, mode, leg_on[lk], leg_dn[lk])
                routes = route_many_to_links(
                    router, net, mode,
                    np.asarray(o_nodes).tolist(), [None if v < 0 else v for v in leg_ol[lk].tolist()],
                    np.asarray(d_nodes).tolist(), [None if v < 0 else v for v in leg_dl[lk].tolist()],
                    t[ks].tolist(),
                    None if factor_persons is None
                    else router_factors(router, factor_persons[p[ks]], ctx.iteration),
                    modes.free_link_times(mode))
            for k, route in zip(ks.tolist(), routes):
                new[int(legs[k])] = route
                t[k] = t[k] + route.travel_time
        clock[p] = t
    return _set_routes(batch, clear=drop | need, new=new, net=net_routes)


def _teleport_times(batch, legs, origin_acts, xy, modes, params, persons) -> np.ndarray:
    """Travel times of teleported ``legs`` (as ``Modes.teleport``: the fixed
    time if the leg has one, else beeline * factor / speed)."""
    out = np.empty(len(legs))
    fixed = batch.leg_travel_time[legs]
    o, d = xy[origin_acts], xy[origin_acts + 1]
    for k, (leg, f) in enumerate(zip(legs.tolist(), fixed.tolist())):
        if f == f:
            out[k] = f
            continue
        mode = batch.modes[batch.leg_mode[leg]]
        p = params[mode] if persons is None else modes.teleport_params(mode, int(persons[k]))
        distance = math.hypot(d[k, 0] - o[k, 0], d[k, 1] - o[k, 1]) * p.beeline_distance_factor
        out[k] = distance / p.speed
    return out
