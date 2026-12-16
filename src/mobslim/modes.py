"""Mode definitions: how a leg of each mode travels.

A :class:`Modes` object is the single place that answers "how does a leg of
this mode travel?". The :class:`~mobslim.scenario.Scenario` builds one
(``scenario.modes``), and the mobsim, replanning context and preparation all
use that same object, so the rules cannot drift apart.

Every mode is of one *kind* (:meth:`Modes.kind`), in this order of precedence:

* ``"transit"``: a passenger mode of the scenario's
  :class:`~mobslim.transit.Transit` (``TransitParams.passenger_modes``,
  ``("pt",)`` by default). Its legs ride scheduled vehicles and carry a
  :class:`~mobslim.population.TransitPassengerRoute`. It stays a transit mode even if some
  links list it (MATSim's pt-simple does).
* ``"network"``: at least one link allows it (and, if ``network_routed``
  is set, it is listed there). Its legs are routed on the
  network, and drive it in the mobsim if it is a *simulated* mode
  (``simulated``: MATSim's ``qsim.mainMode``; ``None``, the default: every
  network mode). Other network modes (MATSim's ride and bike, say) are
  teleported along their routes: in the leg's own travel time if it has
  one, else the route's (``Leg.travel_time``, ``Route.travel_time``), over
  the route's distance, as MATSim's QSim does.
* ``"teleported"``: listed in ``teleported`` (a mode links allow that is
  not in a set ``network_routed`` must be). Its legs travel at
  ``beeline * beeline_distance_factor / speed`` between the activities'
  coordinates.

Per-person speeds: ``person_max_speeds`` maps a mode to one maximum speed
[m/s] per person index (``NaN``: the mode's own). For a teleported mode
the person's maximum speed *is* their teleport speed. (Network modes are
not capped per person yet.)

Mode speeds: ``max_speeds`` maps a network mode to its vehicles' maximum
speed [m/s] (MATSim's vehicle type ``maximumVelocity``). Its legs are
routed at ``min(link free speed, max speed)`` at most
(:meth:`Modes.free_link_times`), so a network mode that is not simulated
(MATSim's bike, say) is teleported along its route at that speed. The
mobsims do not cap simulated modes' vehicles.

``network_routed`` (MATSim's ``routing.networkModes``; ``None``, the
default: every link mode) limits the network modes to those listed, so a
mode can be teleported though links allow it.

Learned travel times: by default one table, from every vehicle on the
network, routes every network mode. ``travel_time_sources`` (MATSim's
``travelTimeCalculator.separateModes`` with its ``analyzedModes``, and a
run's travel time bindings) maps a routed mode to the simulated mode whose
vehicles' times it routes at (``{"car": "car", "ride": "car", "truck":
"truck", "freight": "truck"}``): each source learns from its own vehicles
only. A network mode it leaves out routes at its free-flow times.

``free_speed_routed`` network modes are routed at those free-flow times
alone, never at the learned congested ones (MATSim runs that bind a mode's
own travel time, as Open Berlin does bike's ``BicycleTravelTime``).
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Iterable, Mapping, Optional

import numpy as np

from mobslim.network import Network
from mobslim.routing.teleport import TeleportedModeParams, teleport

if TYPE_CHECKING:
    from mobslim.transit import Transit

TRANSIT, NETWORK, TELEPORTED = "transit", "network", "teleported"


@dataclass(frozen=True, eq=False)
class Modes:
    network: Network
    teleported: Mapping[str, TeleportedModeParams] = field(default_factory=dict)
    transit: Optional["Transit"] = None
    person_max_speeds: Mapping[str, np.ndarray] = field(default_factory=dict)
    # network modes that drive the network in the mobsim (None: all of them)
    simulated: Optional[frozenset[str]] = None
    # passenger car equivalents of a simulated mode's vehicles (default 1): the
    # storage and flow they take (MATSim's vehicle types per mode)
    pce: Mapping[str, float] = field(default_factory=dict)
    # network mode -> its vehicles' maximum speed [m/s] (default: none)
    max_speeds: Mapping[str, float] = field(default_factory=dict)
    # network modes routed at their free-flow times (free_link_times), never
    # at the learned (congested) ones: e.g. Open Berlin's bike, which its run
    # routes at BicycleTravelTime. Others route at the learned times
    free_speed_routed: frozenset[str] = frozenset()
    # the only link modes routed on the network (MATSim's routing.networkModes;
    # None: all link modes); others are teleported
    network_routed: Optional[frozenset[str]] = None
    # routed mode -> the mode whose vehicles' learned times it routes at (None:
    # one table from all vehicles for every mode); modes left out: free flow
    travel_time_sources: Optional[Mapping[str, str]] = None

    def __post_init__(self):
        object.__setattr__(self, "teleported", dict(self.teleported))
        object.__setattr__(self, "free_speed_routed", frozenset(self.free_speed_routed))
        if self.simulated is not None:
            object.__setattr__(self, "simulated", frozenset(self.simulated))
        if self.network_routed is not None:
            object.__setattr__(self, "network_routed", frozenset(self.network_routed))
        if self.travel_time_sources is not None:
            object.__setattr__(self, "travel_time_sources", dict(self.travel_time_sources))
        object.__setattr__(self, "pce", {m: float(v) for m, v in dict(self.pce).items()})
        object.__setattr__(self, "max_speeds", {m: float(v) for m, v in dict(self.max_speeds).items()})
        bad = {m: v for m, v in self.max_speeds.items() if not v > 0}
        if bad:
            raise ValueError(f"Mode maximum speeds must be positive: {bad}")
        speeds = {}
        for mode, col in dict(self.person_max_speeds).items():
            col = np.asarray(col, dtype=float)
            col.flags.writeable = False
            speeds[mode] = col
        object.__setattr__(self, "person_max_speeds", speeds)

    def travel_time_groups(self) -> Optional[dict[str, frozenset]]:
        """``{source: frozenset({source})}`` for each source mode of
        ``travel_time_sources`` (``None`` if one table is shared): the legs
        each learned table is summed from."""
        if self.travel_time_sources is None:
            return None
        return {s: frozenset({s}) for s in dict.fromkeys(self.travel_time_sources.values())}

    def teleport_params(self, mode: str, person: Optional[int] = None) -> TeleportedModeParams:
        """The teleport parameters of ``mode`` for person index ``person``
        (their own maximum speed, if they have one)."""
        params = self.teleported[mode]
        if person is not None:
            col = self.person_max_speeds.get(mode)
            if col is not None:
                v = float(col[person])
                if v == v and v != params.speed:
                    return replace(params, speed=v)
        return params

    def free_link_times(self, mode: str) -> np.ndarray:
        """Each link's free-flow travel time [s] for ``mode``: ``length /
        min(free speed, the mode's maximum speed)`` (the network's free-speed
        times if the mode has none). Read-only, cached per mode."""
        cache = self.__dict__.setdefault("_free_link_times", {})
        times = cache.get(mode)
        if times is None:
            times = self.network.free_speed_travel_times()
            v = self.max_speeds.get(mode)
            if v is not None:
                times = np.maximum(times, np.asarray(self.network.length, dtype=float) / v)
                times.flags.writeable = False
            cache[mode] = times
        return times

    def speed_groups(self):
        """``(codes, representatives)``: persons with the same speeds in every
        mode share a code; ``representatives[c]`` is one person index of group
        ``c``. ``(None, None)`` if nobody has speeds of their own."""
        cached = self.__dict__.get("_speed_groups")
        if cached is None:
            if not self.person_max_speeds:
                cached = (None, None)
            else:
                cols = [np.where(np.isnan(c), self.teleported[m].speed if m in self.teleported else np.inf, c)
                        for m, c in self.person_max_speeds.items()]
                _, first, codes = np.unique(np.stack(cols, axis=1), axis=0, return_index=True,
                                            return_inverse=True)
                cached = (codes.reshape(-1).astype(np.int64), first.tolist())
            object.__setattr__(self, "_speed_groups", cached)
        return cached

    def teleport_speeds(self, mode: str, persons: np.ndarray) -> np.ndarray:
        """Teleport speed of ``mode`` for each of ``persons`` (person indices)."""
        default = self.teleported[mode].speed
        col = self.person_max_speeds.get(mode)
        if col is None:
            return np.full(len(persons), default)
        v = col[persons]
        return np.where(np.isnan(v), default, v)

    @property
    def transit_modes(self) -> frozenset[str]:
        if self.transit is None:
            return frozenset()
        return frozenset(self.transit.params.passenger_modes)

    @property
    def routed_network_modes(self) -> frozenset[str]:
        """Modes routed on the network: link modes that are not transit
        modes (and are in ``network_routed``, if set)."""
        modes = self.network.modes - self.transit_modes
        return modes if self.network_routed is None else modes & self.network_routed

    @property
    def network_modes(self) -> frozenset[str]:
        """Modes that drive the network in the mobsim: the routed network
        modes that are simulated (see ``simulated``)."""
        routed = self.routed_network_modes
        return routed if self.simulated is None else routed & self.simulated

    def is_teleported_network_mode(self, mode: str) -> bool:
        """Whether ``mode`` is routed on the network but teleported along its
        route in the mobsim (a network mode that is not simulated)."""
        return mode in self.routed_network_modes and mode not in self.network_modes

    def kind(self, mode: str) -> str:
        """``"transit"``, ``"network"`` or ``"teleported"`` (``KeyError`` if unknown)."""
        if mode in self.transit_modes:
            return TRANSIT
        if mode in self.routed_network_modes:
            return NETWORK
        if mode in self.teleported:
            return TELEPORTED
        raise KeyError(f"Unknown mode {mode!r}.")

    def is_transit_mode(self, mode: str) -> bool:
        return mode in self.transit_modes

    def is_network_mode(self, mode: str) -> bool:
        return mode in self.routed_network_modes

    def is_routed_mode(self, mode: str) -> bool:
        """Whether legs of ``mode`` need a route (network or transit)."""
        return mode in self.routed_network_modes or mode in self.transit_modes

    def is_known(self, mode: str) -> bool:
        return (mode in self.routed_network_modes or mode in self.teleported
                or mode in self.transit_modes)

    def teleport(
        self, mode: str, origin_xy, destination_xy, fixed_travel_time: Optional[float] = None,
        person: Optional[int] = None,
    ) -> tuple[float, float]:
        """``(travel_time, distance)`` for a teleported leg of ``mode`` between
        two points, by person index ``person`` (their own speed, if any)."""
        return teleport(origin_xy, destination_xy, self.teleport_params(mode, person),
                        fixed_travel_time)

    def validate(self, modes: Iterable[str]) -> None:
        """Raise ``ValueError`` if any of ``modes`` is of no kind."""
        unknown = {m for m in modes if not self.is_known(m)}
        if unknown:
            raise ValueError(
                f"Unknown leg modes {sorted(unknown)}: not on any network link, "
                f"not in teleported_modes {sorted(self.teleported)} and not a transit mode."
            )
