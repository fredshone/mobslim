"""Small grid scenarios for tests and the docs demo (seconds per run).

* ``multimodal``: a 10x10-block grid (300 m blocks) of car roads, 3 bus
  lines that drive in traffic (row 2, row 5 and column 5, both ways, a stop
  at every node, every 5 minutes), walking, a car for 70% of persons, and
  home-work-home (60%) or home-work-shop-home (40%) days. Everyone starts by
  car if they have one, else by pt.
* ``modeonly``: the same grid with slow car roads that never congest
  (3 m/s, 3,000 veh/h) and fast buses that keep to the timetable (20 m/s,
  every 2 minutes); everyone has a car, starts by car, lives and works on a
  bus line and has a home-work-home day timed to the car trip. Rerouting
  (routes are already shortest) and retiming barely help; switching to the
  bus helps a lot: mode change is the innovation that pays.
"""

from __future__ import annotations

from random import Random

from mobslim import Population, Scenario, grid_network
from mobslim.population import Plan
from mobslim.routing import TeleportedModeParams
from mobslim.scoring import ActivityParams, ModeParams, ScoringParams
from mobslim.transit import TransitBuilder, TransitParams

H = 3600.0
SIZE = 10
SPACING = 300.0
WALK = TeleportedModeParams(speed=1.2, beeline_distance_factor=1.3)
MODES = ("car", "pt", "walk")


def scenario(kind: str = "multimodal", seed: int = 1, persons: int = 3000) -> Scenario:
    if kind not in ("multimodal", "modeonly"):
        raise ValueError(kind)
    mode_only = kind == "modeonly"
    net = grid_network(SIZE, spacing=SPACING, capacity=3000.0 if mode_only else 600.0,
                       freespeed=3.0 if mode_only else 10.0, modes=("car", "bus"))
    rng = Random(seed)
    b = TransitBuilder(net)
    b.vehicle_type("bus", seats=60, standing=40, access_time=1.0, egress_time=1.0, pce=2.0)
    stops: dict = {}

    def stop_on(link):
        if link not in stops:
            (_, v) = link
            stops[link] = f"S{v[0]}-{v[1]}-{len(stops)}"
            b.stop(stops[link], v[1] * SPACING, v[0] * SPACING, link=link)
        return stops[link]

    lines = [[(2, j) for j in range(SIZE + 1)], [(5, j) for j in range(SIZE + 1)],
             [(j, 5) for j in range(SIZE + 1)]]
    mode = "rail" if mode_only else "bus"
    step = SPACING / 20.0 if mode_only else SPACING / 8.0  # seconds between stops
    headway = 120.0 if mode_only else 300.0
    for n, nodes in enumerate(lines):
        for name, seq in (("a", nodes), ("b", nodes[::-1])):
            links = list(zip(seq, seq[1:]))
            offsets = [step * k for k in range(len(links))]
            b.route(f"L{n}", name, mode=mode, links=links,
                    stops=[(stop_on(lk), off, off + 5.0, True) for lk, off in zip(links, offsets)])
            first = 5 * H + rng.uniform(0, headway)
            b.departures(f"L{n}", name, times=[first + headway * k for k in range(int(16 * H / headway))],
                         vehicle_type="bus")
    transit = b.build(TransitParams(vehicles="network", walk=WALK,
                                    schedule_modes=("rail",) if mode_only else ()))
    node_index = {nid: i for i, nid in enumerate(net.node_ids)}
    on_line = sorted({node_index[n] for line in lines for n in line})
    plans, attributes = {}, {}
    for p in range(persons):
        pool = on_line if mode_only else range(net.n_nodes)
        home, work, shop = rng.sample(list(pool), 3)
        has_car = mode_only or rng.random() < 0.7
        m = "car" if has_car else "pt"
        start = 6.5 * H + rng.uniform(0, 2 * H)
        pb = Plan.builder().act("home", home, end_time=start).leg(m)
        if mode_only or rng.random() < 0.6:
            pb = pb.act("work", work, end_time=start + 8.5 * H).leg(m)
        else:
            pb = (pb.act("work", work, end_time=start + 8 * H).leg(m)
                  .act("shop", shop, duration=0.75 * H).leg(m))
        plans[p] = pb.act("home", home).build()
        attributes[p] = {"carAvail": "always" if has_car else "never"}
    pop = Population.from_plans(plans).with_attributes(attributes)
    return Scenario(net, pop, teleported_modes={"walk": WALK}, transit=transit)


def scoring(kind: str = "multimodal") -> ScoringParams:
    """Charypar-Nagel scoring. On ``modeonly`` the typical durations match
    the initial days (home 15 h, work 8.5 h), so retiming gains little."""
    mode_only = kind == "modeonly"
    return ScoringParams(
        performing=6.0,
        activities={
            "home": ActivityParams((15 if mode_only else 12) * H, zero_utility="relative"),
            "work": ActivityParams((8.5 if mode_only else 8) * H, zero_utility="relative",
                                   opening_time=7 * H,
                                   closing_time=19 * H, latest_start_time=9.5 * H),
            "shop": ActivityParams(1 * H, zero_utility="relative", opening_time=8 * H,
                                   closing_time=20 * H),
        },
        modes={"car": ModeParams(constant=-0.5, marginal_utility_of_traveling=-6.0),
               "pt": ModeParams(constant=-0.5, marginal_utility_of_traveling=-6.0),
               "walk": ModeParams(constant=0.0, marginal_utility_of_traveling=-12.0)},
        default_activity=None,
        marginal_utility_of_waiting_pt=-6.0,
        utility_of_line_switch=-1.0,
        late_arrival=-18.0,
    )


def strategies(weights=(0.7, 0.1, 0.1, 0.1), disable_innovation_at=None, max_plans: int = 6):
    """Select, reroute, mode change (subtours), time mutation, by ``weights``."""
    from mobslim.replanning import (
        ChangeExpBetaSelector,
        PlanStrategy,
        RandomSelector,
        Reroute,
        StrategyManager,
        SubtourModeChoice,
        TimeAllocationMutator,
    )

    smc = SubtourModeChoice(MODES, ("car",), consider_car_availability=True)
    return StrategyManager([
        (weights[0], PlanStrategy(ChangeExpBetaSelector())),
        (weights[1], PlanStrategy(RandomSelector(), [Reroute()])),
        (weights[2], PlanStrategy(RandomSelector(), [smc, Reroute()])),
        (weights[3], PlanStrategy(RandomSelector(), [TimeAllocationMutator(1800.0), Reroute()])),
    ], max_plans=max_plans, disable_innovation_at=disable_innovation_at)


def controller(kind: str, *, seed: int = 1, iterations: int = 50, strategies_=None,
               listeners=(), persons: int = 3000):
    from mobslim import Controller, ControllerParams, HermesSim
    from mobslim.scoring import CharyparNagelScorer

    return Controller(scenario(kind, seed=1, persons=persons), mobsim=HermesSim(),
                      scorer=CharyparNagelScorer(scoring(kind)),
                      strategies=strategies_ or strategies(), listeners=listeners,
                      params=ControllerParams(iterations=iterations, seed=seed))


def build(spec: dict, out):
    """``run.build`` for ``_g<multimodal|modeonly>`` run ids."""
    import math

    from mobslim.replanning.innovation import InnovationStatsListener

    kind, method, seed = spec["scenario"], spec["method"], spec["seed"]
    policy = None
    config = {"scenario": kind}
    if method == "fast":
        n = spec["length"] or 100
        manager = strategies(disable_innovation_at=n - math.ceil(0.05 * n))
    elif method.startswith("ashare") or method.startswith("aagent"):
        from experiments.adaptive_innovation.adaptive_runs import adaptive_policy

        n = spec["length"] or 300
        policy, manager = adaptive_policy(method, strategies(), seed, scenario=kind)
        config["policy"] = policy.describe()
    else:
        raise ValueError(f"grid runs: unknown method {method!r}")
    config.update({"method": method, "iterations_max": n, "seed": seed})
    stats = InnovationStatsListener(out, MODES, policy=policy)
    c = controller(kind, seed=seed, iterations=n, strategies_=manager,
                   listeners=[stats] + ([policy] if policy is not None else []))
    return c, policy, config
