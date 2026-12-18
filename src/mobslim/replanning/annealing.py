"""MATSim's replanning annealer (``ReplanningAnnealer``, parameter
``globalInnovationRate``): the share of a strategy set's weight that goes
to innovative strategies, per iteration.

At iteration 0 the share is ``start``; from iteration 1 on it follows
``type`` (``t`` the iteration, ``h`` the half life in iterations: a
``half_life`` of at most 1 is a fraction of ``innovation_stop``, rounded
down, as MATSim does):

* ``linear``: ``start + t (end - start) / innovation_stop``;
* ``sigmoid``: ``end + (start - end) / (1 + exp(shape (t - h)))``;
* ``exponential``: ``start / exp(t / h)``;
* ``geometric``: ``start * shape ** t``;
* ``msa``: ``start / t ** shape``;

never below ``end``, and 0 after ``innovation_stop`` (MATSim's last
innovating iteration: ``fractionOfIterationsToDisableInnovation`` of the
iterations, rounded down). The strategy manager then scales its weights so
that its innovative strategies take the share and its selectors the rest,
each keeping their relative weights, as MATSim's annealer does.

MATSim's other annealed parameters (``BrainExpBeta``, ``PathSizeLogitBeta``,
``learningRate``) are not supported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ANNEAL_TYPES = ("linear", "sigmoid", "exponential", "geometric", "msa")


@dataclass(frozen=True)
class Annealing:
    type: str
    start: float
    end: float = 0.0001  # MATSim's default endValue
    half_life: float = 100.0  # iterations, or (<= 1) a fraction of innovation_stop
    shape: float = 0.9  # MATSim's default shapeFactor
    innovation_stop: int = 0  # the last iteration with innovation

    def __post_init__(self):
        if self.type not in ANNEAL_TYPES:
            raise ValueError(f"annealing type must be one of {ANNEAL_TYPES}, got {self.type!r}.")
        for name in ("start", "end"):
            v = getattr(self, name)
            if not 0 <= v <= 1:
                raise ValueError(f"annealing {name} must be in [0, 1], got {v}.")
        if self.innovation_stop < 0:
            raise ValueError("annealing innovation_stop must be >= 0.")
        if self.type == "exponential" and self._half_life() <= 0:
            raise ValueError("annealing half_life must be at least one iteration.")
        if self.type == "linear" and self.innovation_stop == 0:
            raise ValueError("linear annealing needs innovation_stop > 0.")

    def _half_life(self) -> int:
        return int(self.half_life * self.innovation_stop) if self.half_life <= 1 else int(self.half_life)

    def share(self, iteration: int) -> float:
        """The innovative strategies' share of the weight at ``iteration``."""
        t = iteration
        if t > self.innovation_stop:
            return 0.0
        if t <= 0:
            return self.start
        if self.type == "linear":
            v = self.start + t * (self.end - self.start) / self.innovation_stop
        elif self.type == "sigmoid":
            x = self.shape * (t - self._half_life())
            v = self.end + (self.start - self.end) / (1 + math.exp(x)) if x < 700 else self.end
        elif self.type == "exponential":
            v = self.start / math.exp(t / self._half_life())
        elif self.type == "geometric":
            v = self.start * self.shape ** t
        else:  # msa
            v = self.start / t ** self.shape
        return max(v, self.end)


def innovation_stop(iterations: int, fraction: float) -> int:
    """MATSim's last innovating iteration for a run of ``iterations``
    (numbered from 0, so ``lastIteration = iterations - 1``) and
    ``fractionOfIterationsToDisableInnovation``: innovation is off from the
    next iteration (``disable_innovation_at = innovation_stop + 1``)."""
    return int((iterations - 1) * fraction)
