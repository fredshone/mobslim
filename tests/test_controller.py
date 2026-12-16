import csv
import gzip

import numpy as np
import pytest

from mobslim import (
    Controller,
    ControllerListener,
    ControllerParams,
    EventRecorder,
    Scenario,
    StrategyManager,
    grid_network,
)
from mobslim.events import LinkEnter
from mobslim.replanning import ProcessPoolRunner, SerialRunner, VectorRunner
from mobslim.scoring import apply_scores
from tests.conftest import commuters


def test_equil_learns(equil_scenario):
    result = Controller(equil_scenario, params=ControllerParams(iterations=15)).run()
    m = result.metrics
    assert len(m) == 15
    assert m[-1]["score_best"] > m[0]["score_executed"]
    assert m[-1]["car_travel_time"] < m[0]["car_travel_time"]
    assert all(row["unfinished"] == 0 for row in m)
    assert all(len(p.plans) <= 5 for p in result.scenario.population)
    assert not np.isnan(result.scenario.population.selected_scores()).any()


def test_grid_spreads_traffic():
    net = grid_network(size=4, capacity=360)
    scenario = Scenario(net, commuters(30, net.node_index((0, 0)), net.node_index((4, 4))))
    strategies = StrategyManager.default()
    result = Controller(scenario, strategies=strategies, params=ControllerParams(iterations=10)).run()
    assert result.metrics[-1]["car_travel_time"] < result.metrics[0]["car_travel_time"]


def test_runs_are_reproducible(equil_scenario):
    a = Controller(equil_scenario, params=ControllerParams(iterations=4, seed=1)).run()
    b = Controller(equil_scenario, params=ControllerParams(iterations=4, seed=1)).run()
    assert a.metrics == b.metrics


def test_parallel_replanning_is_identical(equil_scenario):
    cfg = ControllerParams(iterations=3, seed=7)
    serial = Controller(equil_scenario, runner=SerialRunner(), params=cfg).run()
    parallel = Controller(equil_scenario, runner=ProcessPoolRunner(workers=2), params=cfg).run()
    assert serial.metrics == parallel.metrics


def test_vectorised_replanning_is_the_default_and_deterministic(equil_scenario):
    cfg = ControllerParams(iterations=4, seed=7)
    controller = Controller(equil_scenario, params=cfg)
    assert isinstance(controller.runner, VectorRunner)
    a, b = controller.run(), Controller(equil_scenario, params=cfg).run()
    assert a.metrics == b.metrics
    other = Controller(equil_scenario, params=ControllerParams(iterations=4, seed=8)).run()
    assert other.metrics != a.metrics


def test_listener_hook_order(equil_scenario):
    calls = []

    class Spy(ControllerListener):
        def __getattribute__(self, name):
            if name.startswith("on_"):
                return lambda *args: calls.append(name)
            return super().__getattribute__(name)

    Controller(equil_scenario, listeners=[Spy()], params=ControllerParams(iterations=2)).run()
    assert calls == [
        "on_startup",
        "on_iteration_start", "on_before_mobsim", "on_after_mobsim", "on_scored", "on_scoring",
        "on_iteration_end",
        "on_iteration_start", "on_after_replanning", "on_before_mobsim", "on_after_mobsim",
        "on_scored", "on_scoring", "on_iteration_end",
        "on_shutdown",
    ]


def test_event_recorder_keeps_last_iteration(equil_scenario):
    recorder = EventRecorder()
    Controller(equil_scenario, listeners=[recorder], params=ControllerParams(iterations=3)).run()
    assert list(recorder.events) == [2]
    assert any(isinstance(e, LinkEnter) for e in recorder.last)


def test_output_files(equil_scenario, tmp_path):
    cfg = ControllerParams(iterations=3, output_dir=tmp_path, write_events_interval=2)
    Controller(equil_scenario, params=cfg).run()
    rows = list(csv.DictReader(open(tmp_path / "metrics.csv")))
    assert [r["iteration"] for r in rows] == ["0", "1", "2"]
    written = sorted(p.parent.name for p in tmp_path.glob("ITERS/*/events.xml.gz"))
    assert written == ["it.0", "it.2"]
    assert "</events>" in gzip.open(tmp_path / "ITERS" / "it.2" / "events.xml.gz", "rt").read()


def test_unknown_mode_is_rejected(equil_scenario):
    net = equil_scenario.network
    scenario = Scenario(net, commuters(1, 0, 1, mode="hoverboard"))
    with pytest.raises(ValueError, match="hoverboard"):
        Controller(scenario, params=ControllerParams(iterations=1)).run()


def test_apply_scores_learning_rate(equil_scenario):
    pop = equil_scenario.population
    once = apply_scores(pop, [10.0] * len(pop), learning_rate=0.5)
    twice = apply_scores(once, [20.0] * len(pop), learning_rate=0.5)
    assert once[0].selected_score == 10.0
    assert twice[0].selected_score == 15.0
    assert pop[0].selected_score is None  # pure


@pytest.mark.parametrize("loop", ["controller", "weave"])
def test_time_mutation_around_initial_end_times_does_not_drift(equil_scenario, loop):
    """MATSim's mutateAroundInitialEndTimeOnly: however often a plan is
    mutated, its end times stay within the range of the initial ones (also
    in strands in worker processes); without it they drift."""
    from mobslim import PlanStrategy
    from mobslim.replanning import (
        ChangeExpBetaSelector,
        RandomSelector,
        Reroute,
        TimeAllocationMutator,
    )
    from mobslim.weave import ProcessLoom, Weave

    initial = {p.id: p.selected_plan.activities[0].end_time for p in equil_scenario.population}

    def spread(around):
        tam = TimeAllocationMutator(600, around_initial_end_time=around)
        strategies = StrategyManager([(0.5, PlanStrategy(ChangeExpBetaSelector())),
                                      (0.5, PlanStrategy(RandomSelector(), [tam, Reroute()]))])
        params = ControllerParams(iterations=10, seed=2)
        if loop == "controller":
            run = Controller(equil_scenario, strategies=strategies, params=params)
        else:
            run = Weave(equil_scenario, strands=2, innovation_rate=0.5, strategies=strategies,
                        loom=ProcessLoom(1, start_method="fork"), params=params)
        pop = run.run().scenario.population
        return max(abs(plan.activities[0].end_time - initial[p.id]) for p in pop for plan in p.plans)

    assert spread(True) <= 600
    assert spread(False) > 600


def test_unfinished_plans_are_split_into_selected_and_innovating():
    from mobslim.metrics import unfinished_metrics

    unfinished = np.array([True, False, False, False, True, True])
    new = np.array([False, False, False, False, True, False])
    m = unfinished_metrics(unfinished, new)
    assert m["unfinished"] == 3
    assert m["unfinished_selected_share"] == pytest.approx(2 / 5)
    assert m["unfinished_innovating_share"] == 1.0
    m = unfinished_metrics(unfinished)  # no new plans known: all selected
    assert m["unfinished_selected_share"] == 0.5 and m["unfinished_innovating_share"] == 0.0


def test_progress_logger_warns_about_unfinished_selected_plans(caplog):
    from mobslim.listeners import IterationState, ProgressLogger

    def state(selected, innovating):
        st = IterationState(3, False, None)
        st.metrics = {"iteration": 3, "score_executed": 1.0, "score_best": 1.0, "unfinished": 5,
                      "unfinished_selected_share": selected, "unfinished_innovating_share": innovating}
        return st

    log = ProgressLogger(unfinished_warning=0.01)
    with caplog.at_level("INFO", logger="mobslim"):
        log.on_iteration_end(state(0.005, 0.5))  # innovations failing alone: no warning
        assert not [r for r in caplog.records if r.levelname == "WARNING"]
        log.on_iteration_end(state(0.02, 0.5))
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "2.0% of selected plans" in warnings[0] and "50.0%" in warnings[0]


def test_new_plans_are_counted_as_innovating(monkeypatch, equil_scenario):
    import mobslim.controller as controller

    seen = []
    real = controller.iteration_metrics

    def spy(it, population, trajectories, new_plans=None, **kw):
        seen.append(None if new_plans is None else int(new_plans.sum()))
        return real(it, population, trajectories, new_plans, **kw)

    monkeypatch.setattr(controller, "iteration_metrics", spy)
    Controller(equil_scenario, params=ControllerParams(iterations=4)).run()
    assert seen[0] is None  # iteration 0: nothing new
    assert all(n > 0 for n in seen[1:])  # replanning makes new plans each iteration
