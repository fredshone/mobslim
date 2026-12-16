"""The adaptive policies as run in the experiments, and the annealed share
of the baseline and naive methods.

An adaptive method id names its parts, joined by ``-``: the scope first,
then the share rule and the clock, then options (see
:mod:`mobslim.replanning.adaptive`):

* scope: ``share`` (one share) or ``kind`` (a share per kind of innovation);
* share rule: ``ratio`` (``G / (G + N)``), ``excess<p>`` (``(G - M) / G``,
  at least ``p``% while innovating) or ``fixed<p>`` (``p``% throughout);
* ``churnclock``: the stop's windows in plan changes, the only clock now
  (named in the ids of every run since 11 Dec);
* options: ``cap<p>`` (the share at most ``p``%), ``hold`` (the share
  holds while the noise falls), ``ztest`` (the margin ``N + z se``, and
  select-only ends once the noise is no longer significantly above its
  floor; the policy's default from 11 to 12 Dec, until it stopped
  early where gains vary widely; runs without ``ztest`` in their id ran the mean test,
  ``M = N``, the default again), ``rerunmemory`` (tracked plans
  remembered for at least the wait to be run again: for shares above
  1/2), ``settled`` (select-only ends at the first of the churn cap,
  the score and the noise both settled, and the iteration cap, 10% of it
  kept for select-only: the policy's default since 14 Dec; until 15 Dec
  the score or the noise alone ended it, and the runs that ended so are in
  ``results_settledeither/``). Likewise
  ``cap50`` is the policy's default; ids without a cap are uncapped, and
  ids without ``settled`` end select-only once the noise is back to its
  floor, with 100 iterations kept for select-only (the first runs' rule).

``share-ratio-churnclock-cap50-settled`` is Adaptive share,
``kind-ratio-churnclock-cap50-settled`` Adaptive per kind (the policy's
defaults). Runs whose
options were removed (``shareclock``: windows in innovations; ``beststop``,
``bestalways``: back to the best plan) and of earlier code (``aged-*``,
``vshare``, ...) are on disk only (see PROGRESS.md); the code before 11 Dec
is in git stash ``adaptive-innovation snapshot before refactor
(2026-12-11)``.
"""

from __future__ import annotations

from mobslim.replanning.adaptive import (
    AdaptiveShare,
    AdaptiveShareParams,
    InnovationShare,
)

SCOPES = ("share", "kind")
REMOVED = ("shareclock", "beststop", "bestalways")  # options tested and removed (11 Dec)


def is_adaptive(method: str) -> bool:
    parts = method.split("-")
    return len(parts) > 1 and parts[0] in SCOPES


def adaptive_params(method: str, max_iterations: int) -> AdaptiveShareParams:
    """The parameters a method id names (see the module docs)."""
    scope, *tokens = method.split("-")
    if scope not in SCOPES:
        raise ValueError(f"not an adaptive method: {method!r}")
    # ids name what differs from the first runs' defaults: the mean test, no cap
    kw: dict = {"per_kind": scope == "kind", "max_iterations": max_iterations, "stop_test": "mean",
                "share_max": 1.0, "select_end": "floor", "select_share": 100 / max_iterations}
    for t in tokens:
        if t == "ratio":
            kw["share_rule"] = "ratio"
        elif t.startswith("excess") and t[6:].isdigit():
            kw["share_rule"], kw["share_min"] = "excess", int(t[6:]) / 100
        elif t.startswith("fixed") and t[5:].isdigit():
            kw["share_rule"], kw["start"] = "fixed", int(t[5:]) / 100
        elif t == "churnclock":
            pass
        elif t.startswith("cap") and t[3:].isdigit():
            kw["share_max"] = int(t[3:]) / 100
        elif t == "hold":
            kw["hold_while_noise_falls"] = True
        elif t == "ztest":
            kw["stop_test"] = "z"
        elif t == "rerunmemory":
            kw["memory"] = "rerun"
        elif t == "settled":
            kw["select_end"], kw["select_share"] = "settled", AdaptiveShareParams.select_share
        elif t in REMOVED:
            raise ValueError(f"{method!r}: {t!r} was removed (its runs are on disk only)")
        else:
            raise ValueError(f"{method!r}: unknown part {t!r}")
    if "share_rule" not in kw:
        raise ValueError(f"{method!r}: name a share rule")
    return AdaptiveShareParams(**kw)


def adaptive_policy(method: str, base, max_iterations: int = 1500) -> AdaptiveShare:
    """The policy for an adaptive method id: the controller's strategy
    chooser and a listener."""
    return AdaptiveShare(base, adaptive_params(method, max_iterations))


class AnnealedShare(InnovationShare):
    """A fixed schedule, no learning: the innovation share falls from
    ``start`` (iteration 1) to ``end`` (the last innovating iteration,
    ``innovate_until - 1``), geometrically or (``linear=True``, which allows
    ``end=0``) linearly, then 0: select-only, like MATSim's
    ``disableAfterIteration``. The innovative strategies keep ``base``'s
    relative weights."""

    def __init__(self, base, start: float, end: float, innovate_until: int, linear: bool = False):
        super().__init__(base)
        self.start, self.end, self.innovate_until = start, end, innovate_until
        self.linear = linear
        self.share = start

    def share_at(self, iteration: int) -> float:
        if iteration >= self.innovate_until:
            self.share = 0.0
        else:
            last = max(self.innovate_until - 1, 2)
            frac = min(max(iteration - 1, 0) / (last - 1), 1.0)
            self.share = (self.start + (self.end - self.start) * frac if self.linear
                          else self.start * (self.end / self.start) ** frac)
        self.phase = "innovate" if self.share > 0 else "select"
        return self.share

    def describe(self) -> dict:
        return {"policy": "AnnealedShare", "start": self.start, "end": self.end,
                "linear": self.linear, "innovate_until": self.innovate_until,
                "strategies": self.names}
