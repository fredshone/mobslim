"""The adaptive policies as run in the experiments, with their frozen settings.

``TARGET`` and ``EPSILON`` (and the stability rule) were fixed in Phase 2
from the baseline runs, before any adaptive run existed: see PROGRESS.md.
Do not change them after adaptive results exist.
"""

from __future__ import annotations

from mobslim.replanning.adaptive import (
    AdaptiveShare,
    AdaptiveShareParams,
    AgentBandit,
    AgentBanditParams,
    StabilityRule,
)

# frozen in Phase 2 (see PROGRESS.md); per scenario
FROZEN = {
    "siouxfalls": dict(target=None, epsilon=None, max_iterations=1000),
    "multimodal": dict(target=0.8, epsilon=0.01, max_iterations=300),
    "modeonly": dict(target=0.8, epsilon=0.01, max_iterations=300),
}
STABILITY = StabilityRule(window=20, score_tol=0.001, share_tol=0.005)


def params_for(scenario: str) -> AdaptiveShareParams:
    f = FROZEN[scenario]
    if f["target"] is None or f["epsilon"] is None:
        raise RuntimeError(f"adaptive settings for {scenario} are not frozen yet (Phase 2)")
    return AdaptiveShareParams(target=f["target"], epsilon=f["epsilon"],
                               max_iterations=f["max_iterations"], stability=STABILITY)


def adaptive_policy(method: str, base, seed: int, scenario: str = "siouxfalls"):
    """``(policy, manager)`` for ``ashare`` / ``aagent`` / ``aagent-k0``.
    The policy is both the controller's strategy manager and a listener."""
    params = params_for(scenario)
    if method == "ashare":
        policy = AdaptiveShare(base, params)
    elif method.startswith("aagent"):
        k = 0.0 if method.endswith("-k0") else 3.0
        policy = AgentBandit(base, params, AgentBanditParams(k=k))
    else:
        raise ValueError(method)
    return policy, policy

