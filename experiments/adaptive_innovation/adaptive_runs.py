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
    # basis: the reference (no fast100 length equivalent for every seed);
    # target = EMA gain/drift at it. 1,450, epsilon = EMA gain at it. 2,900
    "siouxfalls": dict(target=0.2428, epsilon=0.00039, max_iterations=1000),
    "multimodal": dict(target=0.8, epsilon=0.01, max_iterations=300),
    "modeonly": dict(target=0.8, epsilon=0.01, max_iterations=300),
}
# calibrated on the reference's select-only end (holds after 67-69
# select-only iterations in all 3 seeds; the plan's 0.1% / 0.5 pp never held
# in 2 of 3): see PROGRESS.md
STABILITY = StabilityRule(window=20, score_tol=0.003, share_tol=0.01)
SELECT_TAIL = 100  # select-only iterations at the end, as MATSim default


def params_for(scenario: str) -> AdaptiveShareParams:
    f = FROZEN[scenario]
    if f["target"] is None or f["epsilon"] is None:
        raise RuntimeError(f"adaptive settings for {scenario} are not frozen yet (Phase 2)")
    return AdaptiveShareParams(target=f["target"], epsilon=f["epsilon"],
                               max_iterations=f["max_iterations"], stability=STABILITY,
                               min_select_iterations=SELECT_TAIL if scenario == "siouxfalls" else 0)


def adaptive_policy(method: str, base, seed: int, scenario: str = "siouxfalls"):
    """``(policy, manager)`` for ``ashare`` / ``aagent`` / ``aagent-k0``.
    The policy is both the controller's strategy manager and a listener."""
    from dataclasses import replace

    params = params_for(scenario)
    family, _, variant = method.partition("-")
    if family.endswith("2"):  # v2: also cool once pinned at share_min (PROGRESS.md)
        params = replace(params, cool_when_pinned=True)
        family = family[:-1]
    if family == "ashare":
        policy = AdaptiveShare(base, params)
    elif family == "aagent":
        k = 0.0 if variant == "k0" else 3.0
        disruption = None
        if variant == "w1":
            disruption = {s.name: 1.0 for _, s in base.strategies if s.is_innovative}
        policy = AgentBandit(base, params, AgentBanditParams(k=k, disruption=disruption))
    else:
        raise ValueError(method)
    return policy, policy

