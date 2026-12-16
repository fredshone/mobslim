"""Time the compiled HermesSim kernel alone, on congested grids.

Inputs are built once per scenario and capacity (not timed); each variant
then runs the kernel ``--repeat`` times and reports the fastest. Use it to
check that a kernel change leaves other variants' speed alone, e.g. against
an installed build saved with ``--save``:

    uv run --no-sync python -m benchmarks.kernel_bench --save before
    # rebuild the kernel
    uv run --no-sync python -m benchmarks.kernel_bench --compare before
"""

import argparse
import gc
import json
import math
import pickle
import time
from pathlib import Path

from benchmarks.mobsim_sweep import _build

RESULTS = Path(__file__).resolve().parent / "results"
CACHE = RESULTS / "sweep_cache"

# name -> HermesSimParams overrides
VARIANTS = {
    "queue": {},
    "queue-passing": {"link_dynamics": "passing"},
    "kw": {"traffic_dynamics": "kinematic_waves"},
    "kw-passing": {"traffic_dynamics": "kinematic_waves", "link_dynamics": "passing"},
}


def scenario(size: int, persons: int):
    path = CACHE / f"grid{size}_p{persons}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    sc = _build(size, persons)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(sc))
    return sc


def main() -> None:
    from mobslim import HermesSimParams
    from mobslim.mobsim import hermes

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--density", type=float, default=4.0, help="persons per link")
    ap.add_argument("--capacity", type=float, nargs="*", default=[1.0, 0.1, 0.05])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()

    n_links = 4 * args.size * (args.size + 1)
    sc = scenario(args.size, int(args.density * n_links))
    plans = sc.population.selected_batch()
    base = json.loads((RESULTS / f"kernel_{args.compare}.json").read_text()) if args.compare else {}
    out = {}
    for cap in args.capacity:
        for name in args.variants:
            cfg = HermesSimParams(stuck_time=math.inf, flow_capacity_factor=cap,
                                  storage_capacity_factor=cap, **VARIANTS[name])
            try:
                inputs, _ = hermes.kernel_inputs(sc, plans, cfg, 0)
            except TypeError:
                continue
            if not inputs["kw"]:  # as an older build takes them
                for k in ("kw", "hole_steps", "inflow_headway"):
                    inputs.pop(k)
            times = []
            for _ in range(args.repeat):
                gc.collect()
                t0 = time.perf_counter()
                try:
                    hermes._rust.run(**inputs, link_times=False)
                except TypeError:  # an older build without this variant
                    break
                times.append(time.perf_counter() - t0)
            if not times:
                continue
            key = f"{cap}/{name}"
            out[key] = min(times)
            rel = f"  {out[key] / base[key]:6.3f}x" if key in base else ""
            print(f"cap {cap:<5} {name:<14} {out[key]:8.4f} s{rel}", flush=True)
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"kernel_{args.save}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
