"""DSim: matsim-rust's parallel design, on mobslim's plans.

A second parallel mobsim, next to :mod:`mobslim.mobsim.psim`, built to
compare the two designs. It follows matsim-rust
(https://github.com/matsim-vsp/matsim-rust): reimplemented from its
documentation and design, no code taken (that project is GPL-3.0).

**Design.** The nodes are split into partitions (by default with METIS, as
matsim-rust does), one worker thread each. A worker owns everything on its
partition: its nodes, the links into them, the entry side (storage,
departures) of the links out of them, and the persons there. Moves inside a
partition take effect at once. A link between two partitions is *split*:
vehicles entering it are sent to the downstream worker and the space they
free is sent back. Every second, each worker exchanges one message with
each *neighbour* (a partition it shares a link with) and waits for its
neighbours only, not for all workers. It runs every second from the first
activity end until everyone is done (or ``end_time``).

**Link model**, as matsim-rust's queue dynamics (and MATSim's QSim), not
HermesSim's: a link has a queue and a buffer. A vehicle moves from queue to
buffer once past its free-speed time (floored to whole seconds, at least
one) if the link has flow capacity, accumulated per second and consumed on
entering the buffer. A node picks its
non-empty in-link buffers at random, weighted by flow capacity (one seeded
stream per node), and empties each into the next links while they have
storage, or the front vehicle has waited longer than ``stuck_time``.
Departures wait at their first link until it has storage (or they are
stuck); vehicles at the end of their route leave without using flow
capacity. An arrival starts its activity one second later; teleports take
at least one second. The extra second at each node and before an activity,
and free-speed times rounded down, are the default timing
(``junction_delays=True``, ``rounding="down"``); with
``junction_delays=False`` a tick moves links before nodes, so a vehicle
crosses a node in the tick it reaches it, and activities start on arrival.

**One deviation from matsim-rust, by default:** a vehicle in a buffer
keeps its storage on the link until it crosses the node, as in mobslim's
other mobsims, so a link never holds more than its storage capacity (bar
vehicles forced on after ``stuck_time``).
matsim-rust frees the storage when the vehicle enters the buffer, so each
link holds about one second's flow more; ``buffer_in_storage=False`` does
that.

**Kinematic waves** (``traffic_dynamics="kinematic_waves"``, MATSim's):
space freed on a link reaches its entry side as a hole, ``max(hole time,
1)`` ticks after it was freed (where the storage is freed: when the vehicle
crosses the node, or with ``buffer_in_storage=False`` enters the buffer, as
MATSim makes its holes); a node moves a vehicle into a link only while the
link's inflow capacity is positive (see :class:`~mobslim.mobsim._common.Inflow`).
Departures face storage only.

**Determinism.** Trajectories do not depend on the number of threads or
the partition (``tests/test_dsim.py`` checks it); events come in a
canonical order (by second, person, step). They depend on ``seed``.

Only the compiled kernel exists (``rust/mobslim-dsim``; ``uv sync --group
rust``). Passing links and kinematic waves run in a binary of their own,
``mobslim_dsim_variants`` (rust/mobslim-dsim-variants, the same source):
the default, FIFO links with queue traffic, runs 8-20% faster in a binary
holding no other kernel.

**Transit** follows the shared rules (``tests/test_transit.py``) on the
same clock as the other whole-second mobsims (see
:func:`~mobslim.mobsim._transit_tables.transit_times`), in MATSim's way: a
transit vehicle serves a stop when it reaches the front of its link's
queue, before moving to the buffer (at a blocking stop it holds the queue;
at a non-blocking one it leaves it and rejoins at the front), so with
junction delays it crosses the node one tick after it leaves the stop. A
link runs its stops' tasks (doors, boarding, alighting, departures) in the
links step; a trip's state travels with its vehicle. A trip in network mode
appears at the end of its first link at its departure time, taking its
storage from the next tick. With transit, workers that are not neighbours
stay within one tick of each other (passengers can walk anywhere).
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from mobslim.events import EventsManager
from mobslim.mobsim._common import (
    check_link_dynamics,
    check_timing,
    check_traffic_dynamics,
    link_parameters,
    validate,
)
from mobslim.mobsim.hermes import (
    KernelLegs,
    _event_mask,
    kernel_bins,
    kernel_results,
)
from mobslim.mobsim.partition import METHODS as PARTITIONERS
from mobslim.mobsim.partition import partition
from mobslim.mobsim.psim import psim_inputs
from mobslim.planbatch import PlanBatch
from mobslim.scenario import Scenario
from mobslim.trajectories import Trajectories

try:  # the compiled kernel (rust/mobslim-dsim); optional
    import mobslim_dsim as _rust
except ImportError:  # pragma: no cover - depends on the build
    _rust = None
try:  # its passing-link and kinematic-wave kernels (rust/mobslim-dsim-variants)
    import mobslim_dsim_variants as _rust_variants
except ImportError:  # pragma: no cover - depends on the build
    _rust_variants = None


def rust_available() -> bool:
    """Whether the compiled kernel (``mobslim_dsim``) is installed."""
    return _rust is not None


def variants_available() -> bool:
    """Whether the kernels for passing links and kinematic waves
    (``mobslim_dsim_variants``) are installed."""
    return _rust_variants is not None


def _is_default(params: "DSimParams") -> bool:
    """Whether ``params`` run the default kernel (FIFO links, queue traffic),
    which ``mobslim_dsim`` holds; the others are ``mobslim_dsim_variants``'s."""
    return params.link_dynamics == "fifo" and params.traffic_dynamics == "queue"


@dataclass(frozen=True)
class DSimParams:
    flow_capacity_factor: float = 1.0
    storage_capacity_factor: float = 1.0
    stuck_time: float = 10.0
    effective_cell_size: float = 7.5  # meters per vehicle (PCU)
    end_time: Optional[float] = None  # None: run until every plan is done
    validate_routes: bool = True
    threads: Optional[int] = None  # workers (= partitions); None: one per CPU
    partitioner: str = "metis"  # "metis" (as matsim-rust) or "morton"
    seed: int = 4711  # the nodes' random streams
    # True: a vehicle waiting in a link's buffer still takes storage there
    # until it crosses the node (as in mobslim's other mobsims); False: it
    # frees it on entering the buffer, as matsim-rust does
    buffer_in_storage: bool = True
    # timing (see mobslim.mobsim._common.check_timing): whole seconds only;
    # matsim-rust's: junction delays, road and teleport times rounded down
    continuous_time: bool = False
    junction_delays: bool = True
    rounding: str = "down"
    link_dynamics: str = "fifo"  # or "passing" (see HermesSimParams)
    # "queue" or "kinematic_waves" (see the module notes)
    traffic_dynamics: str = "queue"

    def __post_init__(self):
        check_link_dynamics("DSim", self.link_dynamics)
        check_traffic_dynamics("DSim", self.traffic_dynamics)
        if not self.stuck_time > 0:
            raise ValueError("stuck_time must be positive (inf disables it).")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads must be at least 1.")
        if self.partitioner not in PARTITIONERS:
            raise ValueError(f"partitioner must be one of {PARTITIONERS}, not {self.partitioner!r}.")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be in [0, 2**64).")
        check_timing("DSim", self.continuous_time, self.junction_delays, self.rounding,
                     continuous=False, whole=True)


def _no_weights(weights) -> None:
    if weights is not None:
        raise NotImplementedError(
            "DSim does not support per-person weights (e.g. best_plan_weights): its "
            "kernel (rust/mobslim-dsim) counts every car as 1 PCE and every passenger as "
            "1 place. Use HermesSim, PSim, QSim or AgentSim for weighted runs."
        )


class DSim:
    """matsim-rust's parallel queue mobsim (see the module docstring).
    Stateless between runs. Unlike the other mobsims it takes no per-person
    ``weights`` (see :mod:`mobslim.mobsim.base`)."""

    def __init__(self, params: DSimParams = DSimParams(), weights=None):
        self.params = params
        _no_weights(weights)
        if _is_default(params) and _rust is None:
            raise ImportError(
                "DSim needs the mobslim_dsim extension (rust/mobslim-dsim; "
                "`uv sync --group rust` builds it when cargo is installed)."
            )
        if not _is_default(params) and _rust_variants is None:
            raise ImportError(
                "DSim with passing links or kinematic waves needs the mobslim_dsim_variants "
                "extension (rust/mobslim-dsim-variants; `uv sync --group rust` builds it "
                "when cargo is installed)."
            )

    @property
    def threads(self) -> int:
        """Worker threads (= network partitions)."""
        if self.params.threads is not None:
            return self.params.threads
        return os.cpu_count() or 1

    sums_traversals = True  # takes ``traversal_bins`` (see run_mobsim)

    def run(self, scenario: Scenario, events: EventsManager,
            traversal_bins: Optional[tuple[float, float]] = None,
            link_times: bool = True) -> Trajectories:
        plans = scenario.population.selected_batch()
        return self.run_batch(scenario, plans, events, traversal_bins=traversal_bins,
                              link_times=link_times)

    def run_batch(self, scenario: Scenario, plans: PlanBatch, events: EventsManager,
                  node_part: Optional[np.ndarray] = None, *,
                  traversal_bins: Optional[tuple[float, float]] = None,
                  link_times: bool = True, weights=None) -> Trajectories:
        """Run already-encoded plans (``plans`` row ``i`` = person index ``i``).

        ``node_part`` assigns each node to a partition (default: by
        ``params.partitioner``); trajectories do not depend on it.
        ``traversal_bins``, ``link_times``: see
        :func:`~mobslim.mobsim.base.run_mobsim`. ``weights`` must be
        ``None``: DSim has no per-person weights.
        """
        _no_weights(weights)
        if plans.n_plans != len(scenario.population):
            raise ValueError("PlanBatch must have one plan per person.")
        cfg = self.params
        if cfg.validate_routes:
            validate(scenario, plans)
        inputs, legs = dsim_inputs(scenario, plans, cfg, _event_mask(events))
        net = scenario.network
        if node_part is None:
            node_part = partition(net, plans, self.threads, cfg.partitioner)
        node_part = np.asarray(node_part, dtype=np.int64)
        bins = traversal_bins and kernel_bins(*traversal_bins)
        kernel = _rust if _is_default(cfg) else _rust_variants
        out = kernel.run(**inputs, node_part=node_part,
                         n_parts=int(np.max(node_part, initial=0)) + 1, seed=int(cfg.seed),
                         buffer_in_storage=bool(cfg.buffer_in_storage), **(bins or {}),
                         link_times=bool(link_times))
        return kernel_results(scenario, plans, events, inputs, legs, out,
                              traversal_bins, link_times)


def dsim_inputs(scenario: Scenario, plans: PlanBatch, cfg: DSimParams,
                 event_mask: int) -> tuple[dict, "KernelLegs"]:
    """The kernel's keyword arguments (without the partition and seed), and
    what else the run needs of the legs (see
    :func:`~mobslim.mobsim.hermes.kernel_inputs`)."""
    inputs, legs = psim_inputs(scenario, plans, cfg, event_mask)
    _, headway, _ = link_parameters(
        scenario.network, cfg.flow_capacity_factor, cfg.storage_capacity_factor,
        cfg.effective_cell_size)
    # per speed class and link: the free-speed time, rounded (at least 1 s)
    queue_steps = np.maximum(inputs.pop("class_free_steps"), 1)
    del inputs["free_steps"], inputs["headway"], inputs["rs_node"]
    if scenario.transit is None:
        inputs["rs_link"] = np.zeros(0, dtype=np.int64)
    else:
        s = scenario.transit.schedule
        inputs["rs_link"] = s.stop_link[s.rs_stop].astype(np.int64)
    inputs["queue_steps"] = queue_steps
    headway = np.asarray(headway, dtype=float)
    with np.errstate(divide="ignore"):
        inputs["cap"] = np.where(np.isfinite(headway), 1.0 / headway, 0.0)
    return inputs, legs
