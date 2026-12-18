"""``Controller.from_matsim_config`` on the frozen MATSim reference configs."""

import xml.etree.ElementTree as ET

import pytest

from mobslim import Controller, ControllerParams, HermesSim, QSim
from mobslim.config import MatsimConfig, UnsupportedConfigError
from mobslim.config.matsim import controller_kwargs
from tests.conftest import FIXTURES

REF = FIXTURES / "matsim_reference"
EQUIL = REF / "equil-100" / "config.xml"
PT = REF / "pt-tutorial" / "config.xml"


def test_equil_translates_fully():
    kwargs, unsupported = controller_kwargs(MatsimConfig.load(EQUIL))
    assert unsupported == []
    assert isinstance(kwargs["mobsim"], QSim)
    assert len(kwargs["scenario"].population) == 100
    assert kwargs["scenario"].transit is None
    c = kwargs["params"]
    assert (c.iterations, c.seed, c.output_dir) == (1, 4711, "./output")


def test_pt_tutorial_reads_transit_and_runs():
    controller = Controller.from_matsim_config(PT, strict=True, params=ControllerParams(iterations=2))
    assert controller.scenario.transit is not None
    assert controller.scenario.transit.params.passenger_modes == ("pt",)
    assert controller.strategies.max_plans == 5
    result = controller.run()
    assert len(result.metrics) == 2


def test_controller_params(tmp_path):
    cfg = (MatsimConfig.load(EQUIL)
           .set("controller", "lastIteration", 4)
           .set("global", "randomSeed", 42)
           .set("scoring", "learningRate", 0.5)
           .set("travelTimeCalculator", "traveltimeBinSize", "00:05:00"))
    c = Controller.from_matsim_config(cfg.write(tmp_path / "config.xml"), strict=True).params
    assert (c.iterations, c.seed, c.learning_rate, c.travel_time_bin_size) == (5, 42, 0.5, 300.0)


def test_time_allocation_mutator_settings():
    """mutateAroundInitialEndTimeOnly and latestActivityEndTime (MATSim's
    default 24:00) reach the mutator; mutationRangeStep is not honoured."""
    from mobslim.config.matsim import strategy_manager
    from mobslim.replanning import TimeAllocationMutator

    def mutator(cfg):
        manager, unsupported = strategy_manager(cfg)
        tams = [m for _, s in manager.strategies for m in s.modules
                if isinstance(m, TimeAllocationMutator)]
        return tams, unsupported

    cfg = MatsimConfig.load(PT)
    (tam,), unsupported = mutator(cfg)
    assert (tam.around_initial_end_time, tam.latest_end_time) == (False, 86400.0)
    assert unsupported == []
    cfg.set("timeAllocationMutator", "mutateAroundInitialEndTimeOnly", "true")
    cfg.set("timeAllocationMutator", "latestActivityEndTime", "30:00:00")
    cfg.set("timeAllocationMutator", "mutationRangeStep", "60")
    (tam,), unsupported = mutator(cfg)
    assert (tam.around_initial_end_time, tam.latest_end_time) == (True, 30 * 3600.0)
    assert unsupported == ["timeAllocationMutator.mutationRangeStep=60"]


def test_hermes_mobsim():
    cfg = MatsimConfig.load(EQUIL).set("controller", "mobsim", "hermes").set("hermes", "flowCapacityFactor", 0.5)
    sim = Controller.from_matsim_config(cfg, strict=True).mobsim
    assert isinstance(sim, HermesSim)
    assert sim.params.flow_capacity_factor == 0.5


def test_teleported_modes():
    cfg = MatsimConfig.load(EQUIL)
    routing = cfg._module("routing", create=True)
    ps = ET.SubElement(routing, "parameterset", type="teleportedModeParameters")
    ET.SubElement(ps, "param", name="mode", value="walk")
    ET.SubElement(ps, "param", name="teleportedModeSpeed", value="1.0")
    ET.SubElement(ps, "param", name="beelineDistanceFactor", value="1.5")
    modes = Controller.from_matsim_config(cfg, strict=True).scenario.teleported_modes
    assert (modes["walk"].speed, modes["walk"].beeline_distance_factor) == (1.0, 1.5)
    assert "bike" in modes  # defaults kept


def test_main_modes_and_vehicle_types(tmp_path):
    """qsim.mainMode: the network modes simulated; modeVehicleTypesFromVehiclesData:
    each mode's vehicle type's PCE."""
    vehicles = tmp_path / "vehicleTypes.xml"
    vehicles.write_text(
        '<vehicleDefinitions xmlns="http://www.matsim.org/files/dtd">'
        '<vehicleType id="car"><passengerCarEquivalents pce="1.0"/></vehicleType>'
        '<vehicleType id="truck"><passengerCarEquivalents pce="3.5"/></vehicleType>'
        '<vehicleType id="bike"><passengerCarEquivalents pce="0.2"/></vehicleType>'
        '</vehicleDefinitions>')
    cfg = MatsimConfig.load(EQUIL)
    cfg.set("qsim", "mainMode", "car,truck").set("qsim", "vehiclesSource",
                                                 "modeVehicleTypesFromVehiclesData")
    cfg.set("vehicles", "vehiclesFile", str(vehicles))
    sc = Controller.from_matsim_config(cfg, strict=True).scenario
    assert sc.simulated_modes == {"car", "truck"}
    assert sc.mode_pce == {"car": 1.0, "truck": 3.5}  # bike: not simulated
    plain = Controller.from_matsim_config(EQUIL, strict=True).scenario
    assert plain.simulated_modes == {"car"} and plain.mode_pce == {}  # MATSim's defaults


def test_routing_network_modes():
    """routing.networkModes: the only link modes routed on the network
    (MATSim's default: car)."""
    plain = Controller.from_matsim_config(EQUIL, strict=True).scenario
    assert plain.network_routed_modes == {"car"}
    assert plain.modes.routed_network_modes == {"car"}
    cfg = MatsimConfig.load(EQUIL)
    cfg.set("routing", "networkModes", "car, ride")
    sc = Controller.from_matsim_config(cfg, strict=True).scenario
    assert sc.network_routed_modes == {"car", "ride"}
    assert sc.modes.routed_network_modes == {"car"}  # equil's links allow car only
    cfg.set("routing", "networkModes", "ride")
    sc = Controller.from_matsim_config(cfg).scenario
    assert sc.modes.routed_network_modes == frozenset()


def test_travel_time_sources():
    """travelTimeCalculator.separateModes: one table per simulated network
    mode, whatever analyzedModes says (MATSim 2025), network modes without
    vehicles of their own (ride) at free flow; one shared table where that
    is the same."""
    from mobslim.config.matsim import travel_time_sources

    cfg = MatsimConfig.load(EQUIL)  # car only: shared, as before
    assert travel_time_sources(cfg) == (None, [])
    cfg.set("routing", "networkModes", "car,truck,ride,freight")
    cfg.set("qsim", "mainMode", "car,truck,freight")
    cfg.set("travelTimeCalculator", "analyzedModes", "car,truck")
    assert travel_time_sources(cfg) == ({"car": "car", "freight": "freight", "truck": "truck"}, [])
    cfg.set("travelTimeCalculator", "separateModes", "false")
    assert travel_time_sources(cfg) == (None, [])
    cfg.set("travelTimeCalculator", "filterModes", "true")
    assert travel_time_sources(cfg)[1] == ["travelTimeCalculator.filterModes=true"]
    cfg = MatsimConfig.load(EQUIL)
    cfg.set("qsim", "mainMode", "car,truck")  # trucks drive but are not car's
    assert travel_time_sources(cfg) == ({"car": "car"}, [])


def test_modes_maximum_speeds(tmp_path):
    """A mode's vehicle type maximumVelocity: its legs are routed and driven
    no faster (Scenario.mode_max_speeds)."""
    from mobslim.config.matsim import mode_max_speeds

    vehicles = tmp_path / "vehicleTypes.xml"
    vehicles.write_text(
        '<vehicleDefinitions xmlns="http://www.matsim.org/files/dtd">'
        '<vehicleType id="car"><maximumVelocity meterPerSecond="20.0"/></vehicleType>'
        '<vehicleType id="bike"><maximumVelocity meterPerSecond="2.98"/></vehicleType>'
        '</vehicleDefinitions>')
    cfg = MatsimConfig.load(EQUIL)
    cfg.set("qsim", "vehiclesSource", "modeVehicleTypesFromVehiclesData")
    cfg.set("vehicles", "vehiclesFile", str(vehicles))
    speeds, unsupported = mode_max_speeds(cfg)
    assert speeds == {"car": 20.0, "bike": 2.98}
    assert unsupported == []
    sc = Controller.from_matsim_config(cfg).scenario
    assert sc.mode_max_speeds == {"car": 20.0}  # equil's links are car only
    assert Controller.from_matsim_config(EQUIL, strict=True).scenario.mode_max_speeds == {}


def test_persons_own_vehicle_types(tmp_path):
    """A ``vehicleTypes`` person attribute (Open Berlin's commercial traffic):
    the person drives that type, of its PCE and no faster than its maximum
    velocity, in the mobsim too."""
    import dataclasses

    import numpy as np

    from mobslim.config.matsim import person_vehicles
    from mobslim.mobsim._common import leg_vehicles

    vehicles = tmp_path / "vehicleTypes.xml"
    vehicles.write_text(
        '<vehicleDefinitions xmlns="http://www.matsim.org/files/dtd">'
        '<vehicleType id="car"><passengerCarEquivalents pce="1.0"/></vehicleType>'
        '<vehicleType id="van"><maximumVelocity meterPerSecond="22.22"/>'
        '<passengerCarEquivalents pce="2.0"/></vehicleType>'
        '</vehicleDefinitions>')
    cfg = MatsimConfig.load(EQUIL)
    cfg.set("qsim", "vehiclesSource", "modeVehicleTypesFromVehiclesData")
    cfg.set("vehicles", "vehiclesFile", str(vehicles))
    sc = Controller.from_matsim_config(cfg).scenario
    ids = list(sc.population.ids)
    pop = sc.population.with_attributes({ids[1]: {"vehicleTypes": '{"car":"van"}'},
                                         ids[2]: {"vehicleTypes": '{"car":"bus"}'}})
    own, speeds, unsupported = person_vehicles(cfg, pop)
    assert own["car"][1] == 2.0 and np.isnan(own["car"][[0, 2]]).all()
    assert speeds["car"][1] == 22.22 and np.isnan(speeds["car"][[0, 2]]).all()
    assert unsupported == ["vehicleTypes: unknown vehicle type bus"]
    sim = dataclasses.replace(sc.with_population(pop), person_pce=own, person_vehicle_speeds=speeds)
    plans = pop.selected_batch()
    vehicles = leg_vehicles(sim, plans)
    plan = plans.plan_of_leg()
    car = plans.leg_mode == plans.modes.index("car")
    assert (vehicles.pce[car & (plan == 1)] == 2.0).all()
    assert (vehicles.pce[car & (plan != 1)] == 1.0).all()
    van = vehicles.class_speeds[vehicles.speed_class[car & (plan == 1)]]
    assert (van == 22.22).all() and (vehicles.speed_class[plan != 1] == 0).all()


def test_link_dynamics_and_access_egress_walks():
    """qsim.linkDynamics=PassingQ -> the mobsims' link_dynamics="passing"
    (SeepageQ is unsupported); routing.accessEgressType=
    accessEgressModeToLink -> Scenario.access_egress_mode, the walk
    teleported mode."""
    from mobslim.config.matsim import access_egress_mode, mobsim_params

    cfg = MatsimConfig.load(EQUIL)
    assert "link_dynamics" not in mobsim_params(cfg)[0]
    cfg.set("qsim", "linkDynamics", "PassingQ")
    kwargs, unsupported = mobsim_params(cfg)
    assert kwargs["link_dynamics"] == "passing" and unsupported == []
    cfg.set("qsim", "linkDynamics", "SeepageQ")
    assert "qsim.linkDynamics=SeepageQ" in mobsim_params(cfg)[1]

    walk = {"walk": object()}
    assert access_egress_mode(MatsimConfig.load(EQUIL), walk) == (None, [])
    cfg = MatsimConfig.load(EQUIL).set("routing", "accessEgressType", "accessEgressModeToLink")
    assert access_egress_mode(cfg, walk) == ("walk", [])
    assert access_egress_mode(cfg, {**walk, "non_network_walk": object()})[0] == "non_network_walk"
    cfg.set("routing", "accessEgressType", "walkConstantTimeToLink")
    assert access_egress_mode(cfg, walk) == (None, ["routing.accessEgressType=walkConstantTimeToLink"])
    old = MatsimConfig.load(EQUIL).set("routing", "insertingAccessEgressWalk", "true")
    assert access_egress_mode(old, walk)[0] == "walk"


def test_unsupported_warns_or_raises(caplog):
    cfg = MatsimConfig.load(EQUIL).set("qsim", "trafficDynamics", "withHoles")
    with pytest.raises(UnsupportedConfigError) as err:
        Controller.from_matsim_config(cfg, strict=True)
    assert err.value.unsupported == ["qsim.trafficDynamics=withHoles"]
    with caplog.at_level("WARNING", logger="mobslim"):
        Controller.from_matsim_config(cfg)
    assert "qsim.trafficDynamics=withHoles" in caplog.text


def test_overrides_replace_translated_arguments():
    sim = QSim()
    controller = Controller.from_matsim_config(EQUIL, mobsim=sim)
    assert controller.mobsim is sim
