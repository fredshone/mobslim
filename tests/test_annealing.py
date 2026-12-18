"""MATSim's replanning annealer and strategies per subpopulation."""

import math
from pathlib import Path
from random import Random

import numpy as np
import pytest

from mobslim.config.matsim import MatsimConfig, strategy_manager
from mobslim.replanning import Annealing, PersonStrategyManager, StrategyManager
from mobslim.replanning.annealing import innovation_stop

EQUIL = Path(__file__).parent / "fixtures" / "matsim_reference" / "equil-100" / "config.xml"


def test_sigmoid_matches_matsims_annealing_rates():
    # annealingRates.txt of Open Kelheim (start 0.6) and Open Berlin (0.45), 2 iterations
    for start, logged in ((0.6, 0.3035), (0.45, 0.2289)):
        a = Annealing("sigmoid", start, 0.01, half_life=0.5, shape=0.01, innovation_stop=1)
        assert a.share(0) == start
        assert round(a.share(1), 4) == logged
        assert a.share(2) == 0.0  # after the innovation stop


def test_schedules():
    stop = innovation_stop(501, 0.9)  # lastIteration 500
    assert stop == 450
    s = Annealing("sigmoid", 0.45, 0.01, 0.5, 0.01, innovation_stop=stop)
    assert s.share(225) == pytest.approx(0.01 + 0.44 / 2)
    assert s.share(450) == pytest.approx(0.01 + 0.44 / (1 + math.exp(2.25)))
    assert s.share(451) == 0.0
    lin = Annealing("linear", 0.5, 0.1, innovation_stop=100)
    assert lin.share(50) == pytest.approx(0.3)
    assert lin.share(100) == pytest.approx(0.1)
    geo = Annealing("geometric", 0.5, 0.01, shape=0.5, innovation_stop=100)
    assert geo.share(2) == pytest.approx(0.125)
    assert geo.share(50) == 0.01  # never below end
    exp = Annealing("exponential", 0.5, 0.0, half_life=10, innovation_stop=100)
    assert exp.share(10) == pytest.approx(0.5 / math.e)
    msa = Annealing("msa", 0.5, 0.0, shape=1.0, innovation_stop=100)
    assert msa.share(4) == pytest.approx(0.125)
    with pytest.raises(ValueError):
        Annealing("cosine", 0.5)


def test_manager_scales_weights_to_the_share():
    m = StrategyManager.default()
    assert m.innovation_share(3) == pytest.approx(0.2)
    a = Annealing("linear", 0.6, 0.0, innovation_stop=10)
    m = StrategyManager(m.strategies, annealing=a, disable_innovation_at=11)
    assert m.innovation_share(0) == pytest.approx(0.6)
    assert m.innovation_share(5) == pytest.approx(0.3)
    weights = [w for w, _ in m.available(5)]
    assert weights[1] == pytest.approx(weights[2])  # relative weights kept
    assert m.innovation_share(11) == 0.0
    rng = Random(1)
    picks = [m.choose(5, rng).is_innovative for _ in range(20000)]
    assert np.mean(picks) == pytest.approx(0.3, abs=0.02)


CONFIG = """<?xml version="1.0" ?>
<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">
<config>
  <module name="controller"><param name="lastIteration" value="500"/></module>
  <module name="replanningAnnealer">
    <param name="activateAnnealingModule" value="true"/>
    <parameterset type="AnnealingVariable">
      <param name="annealParameter" value="globalInnovationRate"/>
      <param name="annealType" value="sigmoid"/>
      <param name="subpopulation" value="person"/>
      <param name="halfLife" value="0.5"/>
      <param name="shapeFactor" value="0.01"/>
      <param name="startValue" value="0.45"/>
      <param name="endValue" value="0.01"/>
    </parameterset>
  </module>
  <module name="replanning">
    <param name="fractionOfIterationsToDisableInnovation" value="0.9"/>
    <parameterset type="strategysettings">
      <param name="strategyName" value="ChangeExpBeta"/><param name="subpopulation" value="person"/>
      <param name="weight" value="0.85"/>
    </parameterset>
    <parameterset type="strategysettings">
      <param name="strategyName" value="TimeAllocationMutator"/><param name="subpopulation" value="person"/>
      <param name="weight" value="0.10"/>
    </parameterset>
    <parameterset type="strategysettings">
      <param name="strategyName" value="ChangeExpBeta"/><param name="subpopulation" value="freight"/>
      <param name="weight" value="0.95"/>
    </parameterset>
  </module>
</config>"""


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.xml"
    path.write_text(CONFIG)
    return MatsimConfig.load(path)


def test_innovation_stops_after_matsims_last_innovating_iteration(cfg):
    manager, _ = strategy_manager(cfg, subpopulations=np.array(["person"]))
    assert manager.managers[0].disable_innovation_at == 451  # MATSim still innovates at 450


def test_subpopulations_get_their_own_sets_and_annealer(cfg):
    subs = np.array(["person", "freight", "person", "freight"], dtype=object)
    extra = [{"strategyName": "ReRoute", "weight": 0.05, "subpopulation": "freight"}]
    manager, unsupported = strategy_manager(cfg, subpopulations=subs, extra=extra)
    assert unsupported == []
    assert isinstance(manager, PersonStrategyManager)
    assert manager.names == ("person", "freight")
    assert manager.codes.tolist() == [0, 1, 0, 1]
    person, freight = manager.managers
    assert person.innovation_share(0) == pytest.approx(0.45)
    assert person.innovation_share(225) == pytest.approx(0.23)
    assert freight.annealing is None
    assert freight.innovation_share(225) == pytest.approx(0.05)
    assert freight.innovation_share(451) == 0.0


def test_without_subpopulations_their_settings_are_unsupported(cfg):
    with pytest.raises(ValueError, match="no strategies without a subpopulation"):
        strategy_manager(cfg)


def test_a_subpopulation_without_strategies_is_an_error(cfg):
    with pytest.raises(ValueError, match="'truck'"):
        strategy_manager(cfg, subpopulations=np.array(["person", "truck"], dtype=object))


def test_annealer_without_start_value_starts_at_the_sets_share(cfg, tmp_path):
    path = tmp_path / "nostart.xml"
    path.write_text(CONFIG.replace('<param name="startValue" value="0.45"/>', ""))
    manager, _ = strategy_manager(MatsimConfig.load(path), subpopulations=np.array(["person", "freight"]),
                                  extra=[{"strategyName": "ReRoute", "weight": 0.05,
                                          "subpopulation": "freight"}])
    assert manager.managers[0].annealing.start == pytest.approx(0.10 / 0.95)


def test_convert_and_mobslim_config_build_the_same_managers(cfg):
    from mobslim.attributes import PersonAttributes
    from mobslim.config.convert import matsim_to_mobslim
    from mobslim.config.mobslim import MobslimConfig

    values, _ = matsim_to_mobslim(cfg)
    rp = values["replanning"]
    assert rp["annealing"]["person"] == {"type": "sigmoid", "start": 0.45, "end": 0.01,
                                         "half_life": 0.5, "shape": 0.01}
    equil, _ = matsim_to_mobslim(MatsimConfig.load(EQUIL))
    mc = MobslimConfig.from_dict({"inputs": equil["inputs"], "run": {"iterations": 501},
                                  "replanning": rp})
    attrs = PersonAttributes(2, {"subpopulation": np.array(["person", "freight"], dtype=object)})
    manager = mc.strategies(attrs)
    person = manager.managers[manager.names.index("person")]
    assert person.disable_innovation_at == 451
    assert person.innovation_share(225) == pytest.approx(0.23)
    assert manager.managers[manager.names.index("freight")].annealing is None
