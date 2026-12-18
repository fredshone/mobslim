"""The compiled events writer (``mobslim_io.format_events``, used by the
kernel mobsims' dispatch) writes byte for byte what the Python path writes."""

import gzip

import pytest

from mobslim import NetworkBuilder, Plan, Population, Scenario, route_scenario
from mobslim.events import EventLog, EventsManager, EventsXMLWriter, PersonMoney
from mobslim.mobsim import hermes
from tests.conftest import MOBSIMS, make_mobsim, transit_grid
from tests.test_vehicles_and_walks import CONGESTION, mixed_grid

pytest.importorskip("mobslim_io")
pytest.importorskip("mobslim_io._kernel", reason="mobslim_io extension not built")
COMPILED = hermes._write_xml
KERNELS = [k for k in ("hermes", "hermes_py", "psim", "psim_py", "dsim") if k in MOBSIMS]


def write(monkeypatch, tmp_path, name, scenario, kind, fast, extra=(), after=(),
          vehicle_per_trip=False, **cfg):
    monkeypatch.setattr(hermes, "_EVENTS_FAST", fast)
    wrote = []

    def spy(*args):
        done = COMPILED(*args)
        wrote.extend(done)
        return done

    monkeypatch.setattr(hermes, "_write_xml", spy)
    path = tmp_path / name
    writer = EventsXMLWriter(path, scenario.network, scenario.population, scenario.transit,
                             vehicle_per_trip=vehicle_per_trip)
    events = EventsManager([writer, *extra])
    make_mobsim(kind, **cfg).run(scenario, events)
    assert wrote == ([writer] if fast else [])  # the compiled writer wrote it (or not)
    for e in after:  # as the controller's money events, after the mobsim's
        events.process(e)
    writer.finish()
    return path


def assert_same(monkeypatch, tmp_path, scenario, kind, suffix=".xml.gz", **kw):
    fast = write(monkeypatch, tmp_path, "fast" + suffix, scenario, kind, True, **kw)
    slow = write(monkeypatch, tmp_path, "slow" + suffix, scenario, kind, False, **kw)
    read = gzip.open if suffix.endswith(".gz") else open
    with read(fast, "rt", encoding="utf-8") as f, read(slow, "rt", encoding="utf-8") as g:
        a, b = f.read(), g.read()
    assert a.count("\n") > 10
    assert a == b


@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("walks", [False, True])
@pytest.mark.parametrize("case", range(len(CONGESTION)))
def test_road_traffic(monkeypatch, tmp_path, kind, walks, case):
    assert_same(monkeypatch, tmp_path, mixed_grid(1, walks, persons=120), kind, **CONGESTION[case])


@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("vehicles", ["network", "schedule"])
def test_transit(monkeypatch, tmp_path, kind, vehicles):
    scenario = transit_grid(1, vehicles, persons=150)
    assert_same(monkeypatch, tmp_path, scenario, kind, vehicle_per_trip=vehicles == "schedule")


@pytest.mark.parametrize("kind", KERNELS[:1])
def test_plain_text_other_handlers_and_events_after_the_mobsim(monkeypatch, tmp_path, kind):
    scenario = mixed_grid(2, True, persons=60)
    money = [PersonMoney(86400.5, 3, -2.25, "pt fare", "pt"), PersonMoney(90000.0, 7, 1e-5, "x", "y")]
    log = EventLog()
    assert_same(monkeypatch, tmp_path, scenario, kind, suffix=".xml", after=money)
    assert_same(monkeypatch, tmp_path, scenario, kind, extra=(log,), after=money)
    assert log.events  # the other handler still gets Python events


@pytest.mark.parametrize("kind", KERNELS[:1])
def test_ids_are_escaped(monkeypatch, tmp_path, kind):
    b = NetworkBuilder()
    for i in range(3):
        b.add_node(f'n"{i}', 100.0 * i, 0.0)
    b.add_link("a&b", 'n"0', 'n"1', 100.0, 10.0, 3600.0, 1.0)
    b.add_link("<c>", 'n"1', 'n"2', 100.0, 10.0, 3600.0, 1.0)
    net = b.build()
    plans = {f"p&{i}": Plan.builder().act("h<o>me", 0, end_time=10.0 * i).leg("car")
             .act("w&rk", 2).build() for i in range(3)}
    scenario = route_scenario(Scenario(net, Population.from_plans(plans)))
    assert_same(monkeypatch, tmp_path, scenario, kind)
