"""Run an adaptive-innovation run id with another mobsim (same params, same
weights), into OUT_ROOT/<run_id>_<variant>.

usage: python -m experiments.adaptive_innovation.mobsim_check OUT_ROOT VARIANT RUN_ID
(e.g. OUT_ROOT experiments/adaptive_innovation/results_mobsimcheck)
variants: hermes_matsimclock, qsim_continuous, qsim_matsimclock
"""
import json
import sys
import time
from pathlib import Path

from experiments.adaptive_innovation import run as R
from mobslim import HermesSim, HermesSimParams
from mobslim.mobsim.qsim import QSim, QSimParams

MATSIM_CLOCK = dict(continuous_time=False, junction_delays=True, rounding="down")
VARIANTS = {
    "hermes_matsimclock": lambda mp: HermesSim(HermesSimParams(**mp, junction_delays=True, rounding="down")),
    "qsim_continuous": lambda mp: QSim(QSimParams(**mp)),
    "qsim_matsimclock": lambda mp: QSim(QSimParams(**mp, **MATSIM_CLOCK)),
}

root, variant, run_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
out = root / f"{run_id}_{variant}"
if (out / "DONE").exists():
    sys.exit(f"{out.name}: done already")
out.mkdir(parents=True, exist_ok=True)
controller, policy, config = R.build(R.parse_run_id(run_id), out)
weights = controller.mobsim.weights
controller.mobsim = VARIANTS[variant](config["mobsim_params"])
controller.mobsim.weights = weights
config.update({"run_id": run_id, "mobsim": f"{variant}: {controller.mobsim.params}",
               "git_commit": R.git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")})
(out / "config.json").write_text(json.dumps(config, indent=1, default=str))
t = time.perf_counter()
result = controller.run()
config.update({"iterations_run": len(result.metrics), "wall_s": time.perf_counter() - t,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
(out / "config.json").write_text(json.dumps(config, indent=1, default=str))
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
