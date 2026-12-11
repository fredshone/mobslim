"""The mobsim interface.

A mobsim executes every person's *selected* plan on the network and returns
what happened as :class:`~mobslim.trajectories.Trajectories`: arrays aligned
with the executed plans (one value per activity, leg and route link). It may
also push events into an :class:`~mobslim.events.EventsManager` for any
handlers registered there, and must not mutate the scenario.

The controllers need two things from a run: the persons' link travel
times per time bin, to route on in the next iteration, and the plans as
simulated (activity and leg times, how far each leg got), to score. The
per-link entry times (``Trajectories.link_enter``) are needed for neither,
and are the largest output by far (one value per route link). So mobsims may
take two more keywords (flagged by ``sums_traversals = True``; see
:func:`run_mobsim`):

* ``traversal_bins=(bin_size, horizon)``: sum the link traversals per
  entry-time bin while simulating (``Trajectories.aggregate``), cheaper than
  summing them from the trajectories afterwards;
* ``link_times=False``: do not record the per-link entry times, only how
  many links each leg entered (``Trajectories.leg_entered``), which is what
  leg distances and experienced routes need.

The controllers ask for both, and for link times only in their output
iterations (the last, and every ``ControllerParams.link_times_interval``).
The built-in mobsims all take them; the compiled ones (``HermesSim``,
``PSim``, ``DSim``) act on them, the Python ones always record link times
and leave the summing to the trajectories.

**Weights.** Every built-in mobsim but ``DSim`` takes ``weights``: a
``scenario -> per-person weights or None`` callable, called each run (and
``run_batch(..., weights=array)``). A person of weight ``w`` takes ``w`` PCE
of the road (storage and flow) and ``w`` places in a transit vehicle;
weight 0 travels as a probe (it queues, waits, and is let through or
refused like anyone, but takes no capacity). ``None``: everyone weighs 1.
See :func:`~mobslim.replanning.innovation.best_plan_weights`.

That narrow contract (``Scenario`` in, arrays out) is the seam for swapping in
alternative implementations, e.g. a compiled (Rust) queue simulation or a
pseudo-simulation. A mobsim that only produces events can build its return
value with a :class:`~mobslim.trajectories.TrajectoryCollector`.
"""

from typing import Optional, Protocol, runtime_checkable

import numpy as np

from mobslim.events import EventsManager
from mobslim.scenario import Scenario
from mobslim.trajectories import Trajectories


class SimulationError(RuntimeError):
    """Raised when a plan cannot be executed (e.g. a network leg without a route)."""


def checked_weights(weights, n: int) -> Optional[np.ndarray]:
    """``weights`` as one finite, non-negative float per person (``None``
    stays ``None``); ``ValueError`` otherwise."""
    if weights is None:
        return None
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if w.shape != (n,) or not (np.isfinite(w).all() and (w >= 0).all()):
        raise ValueError("weights must be one finite, non-negative value per person.")
    return w


def person_weights(weights, scenario: Scenario) -> Optional[np.ndarray]:
    """Call a mobsim's ``weights`` (``scenario -> weights or None``) if set."""
    return None if weights is None else weights(scenario)


@runtime_checkable
class Mobsim(Protocol):
    def run(self, scenario: Scenario, events: EventsManager) -> Trajectories:
        """Simulate all selected plans; return their trajectories and push
        events to any registered handlers."""
        ...


def run_mobsim(mobsim: Mobsim, scenario: Scenario, events: EventsManager,
               traversal_bins: Optional[tuple[float, float]] = None,
               link_times: bool = True) -> Trajectories:
    """``mobsim.run(scenario, events)``, with the requests of mobsims that
    take them (a true ``sums_traversals`` attribute; see the module notes):

    * ``traversal_bins=(bin_size, horizon)``: link traversal sums in bins of
      ``bin_size`` seconds up to ``horizon``. Mobsims that build them while
      simulating hand them over in :attr:`Trajectories.aggregate
      <mobslim.trajectories.Trajectories.aggregate>`; either way,
      :meth:`~mobslim.trajectories.Trajectories.traversal_aggregate` gives
      the same sums.
    * ``link_times=False``: the per-link entry times may be left out
      (``Trajectories.link_enter`` is then ``None``); everything else is the
      same.

    Other mobsims are run as ``mobsim.run(scenario, events)``.
    """
    if getattr(mobsim, "sums_traversals", False):
        return mobsim.run(scenario, events, traversal_bins=traversal_bins, link_times=link_times)
    return mobsim.run(scenario, events)
