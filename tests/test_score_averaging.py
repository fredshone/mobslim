"""Score averaging (MSA) as MATSim's NewScoreAssignerImpl, and the
experienced scores beside it."""

import numpy as np
import pytest

from mobslim import Controller, ControllerParams, Plan, Population, Scenario
from mobslim.planstore import PlanStore
from mobslim.scoring import ScoreAveraging
from tests.conftest import chain_network


def plan(dest=1):
    return Plan.builder().act("h", 0, end_time=0.0).leg("car").act("w", dest).build()


def one_person():
    return Population.from_plans({"a": plan()})


def run(averaging, pop, scores):
    out = []
    for it, s in enumerate(scores):
        pop = averaging.apply(pop, [s], it)
        out.append(float(pop.selected_scores()[0]))
    return pop, out


def test_learning_rate_then_successive_averages():
    # MATSim: lr before msa_start; from it, the first execution replaces the
    # score, then 1/2, 1/3, ...: the mean of the executions since the start
    _, got = run(ScoreAveraging(0.5, msa_start=2), one_person(), [10, 20, 30, 40, 50])
    assert got == pytest.approx([10, 15, 30, 35, 40])
    _, got = run(ScoreAveraging(1.0, None), one_person(), [10, 20, 30])
    assert got == [10, 20, 30]


def test_a_new_plan_is_not_counted_at_first():
    # MATSim stores an unscored plan's first score without counting it, so
    # its next execution replaces it
    avg = ScoreAveraging(1.0, msa_start=0)
    pop, _ = run(avg, one_person(), [10])
    # an innovation: a new, unscored plan (row 1), selected
    pop = pop.with_plan_store(pop.plans.append(PlanStore.from_plans([plan(2)]).take([0])))
    pop = pop.add_plans([0], [1], select=True)
    for it, s in enumerate([20, 40, 60], start=1):
        pop = avg.apply(pop, [s], it)
    assert pop.scores[0].tolist() == pytest.approx([10, 50])  # 20 uncounted; 40, then (40+60)/2


def test_counts_follow_plans_through_a_compaction():
    plans = [plan(d % 2 + 1) for d in range(10)]
    store = PlanStore.from_plans(plans)
    pop = Population.from_tables(["a", "b"], store, [[7, 3], [9, -1]], scores=[[1, 2], [3, 0]],
                                 selected=[0, 0])
    avg = ScoreAveraging(1.0, msa_start=0)
    pop = avg.apply(pop, [10, 20], 0)  # counted: a/row 7, b/row 9
    pop = avg.apply(pop, [20, 40], 1)
    assert pop.selected_scores().tolist() == [15, 30]
    # replanning rebuilds the tables: the store is compacted (10 rows, 3 held)
    new = pop.with_tables(pop.plans, pop.plan_ids, pop.scores, pop.selected, pop.n_plans)
    assert new.plans.token != pop.plans.token and len(new.plans) == 3
    assert new.plan_ids.tolist() == [[1, 0], [2, -1]]
    new = avg.apply(new, [45, 50], 2)  # third executions: 1/3
    assert new.selected_scores().tolist() == pytest.approx([25, 110 / 3])
    # a's other plan (old row 3) was never counted
    new = new.with_tables(new.plans, new.plan_ids, new.scores, [1, 0], new.n_plans)
    new = avg.apply(new, [100, 50], 3)
    assert new.scores[0, 1] == pytest.approx(100)  # replaced (count 0), not averaged


def test_lost_lineage_raises():
    avg = ScoreAveraging(1.0, msa_start=0)
    avg.apply(one_person(), [1.0], 0)
    other = Population.from_plans({"a": plan()})  # an unrelated store
    with pytest.raises(RuntimeError, match="lost track"):
        avg.apply(other, [1.0], 1)


def test_controller_stores_averages_and_reports_experienced():
    net = chain_network([500, 500])
    pop = Population.from_plans({i: Plan.builder().act("h", 0, end_time=6 * 3600 + 60 * i)
                                 .leg("car").act("w", 2).build() for i in range(20)})
    res = Controller(Scenario(net, pop),
                     params=ControllerParams(iterations=4, score_msa_start=2)).run()
    for m in res.metrics:
        assert np.isfinite(m["score_experienced"])
    # one plan each, no congestion change: experienced == stored
    assert res.metrics[-1]["score_executed"] == pytest.approx(res.metrics[-1]["score_experienced"])
    with pytest.raises(ValueError, match="score_msa_start"):
        ControllerParams(score_msa_start=-1)


def test_matsim_config_reads_the_msa_start():
    from mobslim.config import MatsimConfig
    from mobslim.config.matsim import controller_params
    from tests.conftest import FIXTURES

    cfg = MatsimConfig.load(FIXTURES / "matsim_reference" / "equil-100" / "config.xml")
    assert controller_params(cfg)[0].score_msa_start is None
    cfg.set("controller", "lastIteration", "500").set(
        "scoring", "fractionOfIterationsToStartScoreMSA", "0.9")
    assert controller_params(cfg)[0].score_msa_start == 450
    cfg.set("controller", "lastIteration", "99")
    assert controller_params(cfg)[0].score_msa_start == 89  # int(99 * 0.9)


def test_mobslim_config_average_from(tmp_path):
    from mobslim.config.mobslim import MobslimConfig
    from tests.test_mobslim_config import _config

    cfg = MobslimConfig.load(_config(tmp_path, "scoring: {average_from: 0.9}", iterations=101))
    assert cfg.controller_params().score_msa_start == 90
    assert MobslimConfig.load(_config(tmp_path)).controller_params().score_msa_start is None


def test_lineage_through_appends_and_compactions():
    """Rows appended after a lineage began have no ancestor there; a
    compaction after such appends still maps the old rows."""
    store = PlanStore.from_plans([plan() for _ in range(4)])
    grown = store.append(PlanStore.from_plans([plan(2)] * 3).take([0, 1, 2]))  # rows 4..6
    small = grown.compact([6, 1, 5])
    assert small.rows_from(store.token).tolist() == [6, 1, 5]
    again = small.append(PlanStore.from_plans([plan()]).take([0])).compact([3, 1])
    # row 3 of `small` was appended to it: none in `store`
    assert again.rows_from(store.token).tolist() == [-1, 1]
    assert again.rows_from(small.token).tolist() == [3, 1]
