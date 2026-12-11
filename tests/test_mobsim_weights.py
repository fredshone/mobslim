"""Per-person mobsim weights: the common interface (see mobslim.mobsim.base).

What a weight does is specified, for every mobsim, in ``tests/test_qsim.py``
and ``tests/test_transit.py``; HermesSim and PSim also check that their
kernels agree with weights (``tests/test_hermes.py``, ``tests/test_psim.py``).
"""

import numpy as np
import pytest

from mobslim import Controller, ControllerParams, Scenario
from mobslim.events import EventsManager
from mobslim.mobsim import (
    AgentSim,
    DSim,
    DSimParams,
    HermesSim,
    HermesSimParams,
    PSim,
    PSimParams,
    QSim,
)
from mobslim.replanning.innovation import best_plan_weights
from tests.conftest import chain_network, commuters, routed


def test_dsim_refuses_weights_with_a_useful_error():
    """Before anything else, so the message is the same with or without the
    compiled extension."""
    with pytest.raises(NotImplementedError, match="HermesSim, PSim, QSim or AgentSim"):
        DSim(DSimParams(), weights=best_plan_weights)


@pytest.mark.parametrize("make", [
    lambda w: QSim(weights=w),
    lambda w: AgentSim(weights=w),
    lambda w: HermesSim(HermesSimParams(backend="python"), weights=w),
    lambda w: PSim(PSimParams(backend="python"), weights=w),
], ids=["qsim", "agentsim", "hermes", "psim"])
def test_every_mobsim_calls_its_weights_and_checks_them(make):
    scenario = routed(Scenario(chain_network([100]), commuters(3, 0, 1)))
    seen = []

    def weights(s):
        seen.append(s)
        return np.array([1.0, 2.0, 0.0])

    make(weights).run(scenario, EventsManager([]))
    assert seen == [scenario]
    with pytest.raises(ValueError, match="weights"):
        make(lambda s: np.ones(2)).run(scenario, EventsManager([]))
    with pytest.raises(ValueError, match="weights"):
        make(lambda s: np.array([1.0, -1.0, 1.0])).run(scenario, EventsManager([]))


@pytest.mark.parametrize("mobsim", [QSim, lambda **kw: HermesSim(HermesSimParams(backend="python"), **kw)],
                         ids=["qsim", "hermes"])
def test_best_plan_weights_run_in_the_controller(mobsim):
    scenario = routed(Scenario(chain_network([100, 100]), commuters(5, 0, 2)))
    result = Controller(scenario, mobsim=mobsim(weights=best_plan_weights),
                        params=ControllerParams(iterations=3)).run()
    assert len(result.metrics) == 3
