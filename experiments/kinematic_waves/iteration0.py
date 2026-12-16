"""Kinematic waves on Open Kelheim 25% and Open Berlin 1%: one HermesSim run
of the routed input plans (iteration 0) with queue and with kinematic-wave
dynamics, the config's other qsim params as the adaptive-innovation
experiments use them. Reports travel times, unfinished plans, scores and
the kernel's run time.

    uv run --no-sync python -m experiments.kinematic_waves.iteration0 kelheim25pct berlin1pct
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"


def main(names):
    from experiments.adaptive_innovation.run import Setup
    from mobslim import HermesSim, HermesSimParams
    from mobslim.events import EventsManager
    from mobslim.mobsim import run_mobsim
    from mobslim.routing.traveltime import DEFAULT_HORIZON
    from mobslim.scoring import score_all

    OUT.mkdir(exist_ok=True)
    for name in names:
        setup = Setup(name)
        controller = setup.make(mobsim=HermesSim(HermesSimParams(**setup.mobsim)))
        t0 = time.perf_counter()
        scenario = controller.prepare(controller.scenario)
        print(f"{name}: prepared in {time.perf_counter() - t0:.0f} s; mobsim {setup.mobsim}",
              flush=True)
        rows = {}
        for dynamics in ("queue", "kinematic_waves"):
            sim = HermesSim(HermesSimParams(**{**setup.mobsim, "traffic_dynamics": dynamics}))
            times = []
            for _ in range(3):
                t = time.perf_counter()
                tr = run_mobsim(sim, scenario, EventsManager([]), (900.0, DEFAULT_HORIZON),
                                link_times=False)
                times.append(time.perf_counter() - t)
            b = tr.plans
            tt = tr.leg_arrival - tr.leg_departure
            car = b.leg_mode == b.modes.index("car") if "car" in b.modes else np.zeros(b.n_legs, bool)
            scores = score_all(controller.scorer, tr, scenario.population.attributes)
            row = {
                "mobsim_s": min(times),
                "car_legs": int(car.sum()),
                "car_mean_travel_s": float(np.nanmean(tt[car])),
                "car_p95_travel_s": float(np.nanpercentile(tt[car], 95)),
                "unfinished_persons": int(np.asarray(tr.stuck).sum()),
                "last_arrival_h": float(np.nanmax(tr.leg_arrival)) / 3600,
            }
            row["mean_score"] = float(np.nanmean(scores))
            rows[dynamics] = row
            print(f"  {dynamics:16s} {json.dumps(row)}", flush=True)
        (OUT / f"iteration0_{name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["kelheim25pct", "berlin1pct"])
