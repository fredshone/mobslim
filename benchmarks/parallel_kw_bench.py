"""Time the compiled PSim and DSim kernels alone, on the 80x80 grid, with
FIFO and passing links, queue and kinematic-wave dynamics.

Each variant runs ``--repeat`` times; the time is the kernel call's (not the
Python on either side), fastest of the runs. Use it to check that a kernel
change leaves other variants' speed alone, against a build saved with
``--save``:

    uv run --no-sync python -m benchmarks.parallel_kw_bench --save before
    # rebuild the kernels
    uv run --no-sync python -m benchmarks.parallel_kw_bench --compare before
"""

import argparse
import gc
import json
import math
import time

from benchmarks.kernel_bench import RESULTS, scenario

# name -> mobsim params overrides
VARIANTS = {
    "queue": {},
    "queue-passing": {"link_dynamics": "passing"},
    "kw": {"traffic_dynamics": "kinematic_waves"},
    "kw-passing": {"traffic_dynamics": "kinematic_waves", "link_dynamics": "passing"},
}


class _Timed:
    """Stands in for a kernel module, timing its ``run``."""

    def __init__(self, module):
        self.module = module
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.module, name)

    def run(self, **kwargs):
        t0 = time.perf_counter()
        try:
            return self.module.run(**kwargs)
        finally:
            self.seconds += time.perf_counter() - t0


def main() -> None:
    from mobslim import DSim, DSimParams, PSim, PSimParams
    from mobslim.events import EventsManager
    from mobslim.mobsim import dsim, psim

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--capacity", type=float, nargs="*", default=[1.0, 0.1])
    ap.add_argument("--sims", nargs="*", default=["psim", "dsim"])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()
    base = json.loads((RESULTS / f"parallel_{args.compare}.json").read_text()) if args.compare else {}
    sc = scenario(80, 4 * 4 * 80 * 81)
    sims = {
        "psim": (psim, lambda **kw: PSim(PSimParams(threads=args.threads, **kw))),
        "dsim": (dsim, lambda **kw: DSim(DSimParams(threads=args.threads, partitioner="morton", **kw))),
    }
    out = {}
    for cap in args.capacity:
        for name in args.sims:
            module, make = sims[name]
            # DSim's passing and kinematic-wave kernels are a module of their own
            attrs = [a for a in ("_rust", "_rust_variants") if getattr(module, a, None) is not None]
            timers = {a: _Timed(getattr(module, a)) for a in attrs}
            for a, t in timers.items():
                setattr(module, a, t)
            try:
                for variant in args.variants:
                    sim = make(stuck_time=math.inf, flow_capacity_factor=cap,
                               storage_capacity_factor=cap, **VARIANTS[variant])
                    times = []
                    for _ in range(args.repeat):
                        gc.collect()
                        for t in timers.values():
                            t.seconds = 0.0
                        sim.run(sc, EventsManager([]), link_times=False)
                        times.append(sum(t.seconds for t in timers.values()))
                    key = f"{cap}/{name}/{variant}"
                    out[key] = min(times)
                    rel = f"  {out[key] / base[key]:6.3f}x" if key in base else ""
                    print(f"cap {cap:<4} {name} {variant:<14} {out[key]:7.3f} s{rel}", flush=True)
            finally:
                for a, t in timers.items():
                    setattr(module, a, t.module)
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"parallel_{args.save}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
