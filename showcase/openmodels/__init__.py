"""MobSlim against MATSim on three open VSP models: Open Berlin, Open Kelheim
and Open Lausitz.

Both sides run each model's whole co-evolutionary loop from the same initial
plans, with the model's defaults: MATSim through the model's own Java
runner (``matsim.py``), MobSlim through its controller with HermesSim on
one strand (no weaving; ``mobslim_run.py``). ``compare.py`` compares the
final days and the score curves, and the wall clock.

The three runs (decided 17 Dec 2026):

* **Open Berlin v6.4, 1%** (52k agents), from ``berlin-v6.4-1pct.plans-initial``;
* **Open Kelheim v3.1.1, 25%** (44k agents, its calibrated size), from its
  input plans (``kelheim-v3.0-25pct-plans``);
* **Open Lausitz v2024.2, 1%**, from ``lausitz-v2024.2-1pct.plans-initial``
  (v2024.2 is the last release with a 1% sample).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOWCASE = HERE.parent
ROOT = SHOWCASE.parent
OUT = SHOWCASE / "output" / "openmodels"
RESULTS = SHOWCASE / "results" / "openmodels"
SVN = "https://svn.vsp.tu-berlin.de/repos/public-svn/matsim/scenarios/countries/de/"


@dataclass(frozen=True)
class Model:
    name: str  # run id: open-berlin-1pct, ...
    title: str
    repo: str  # https://github.com/matsim-scenarios/<repo>
    tag: str
    main_class: str
    sample: str  # the runner's sample option, without "--"
    sample_size: float
    plans: str  # the initial plans' URL
    xmx: str
    args: tuple[str, ...] = ()  # more runner arguments
    overrides: dict = field(default_factory=dict)  # --config:<key>=<value>


LAUSITZ_INPUT = SVN + "lausitz/lausitz-v2024.2/input/lausitz-v2024.2-"

MODELS = {m.name: m for m in (
    Model("open-berlin-1pct", "Open Berlin v6.4, 1%", "matsim-berlin", "v6.4",
          "org.matsim.run.OpenBerlinScenario", "1pct", 0.01,
          SVN + "berlin/berlin-v6.4/input/berlin-v6.4-1pct.plans-initial.xml.gz", "24g"),
    Model("open-kelheim-25pct", "Open Kelheim v3.1.1, 25%", "matsim-kelheim", "v3.1.1",
          "org.matsim.run.RunKelheimScenario", "25pct", 0.25,
          SVN + "kelheim/kelheim-v3.0/input/kelheim-v3.0-25pct-plans.xml.gz", "24g"),
    # v2024.2's config points at input/v2024.2/, which SVN has moved to
    # lausitz-v2024.2/input/; the emissions analysis needs VSP's password
    Model("open-lausitz-1pct", "Open Lausitz v2024.2, 1%", "matsim-lausitz", "v2024.2",
          "org.matsim.run.RunLausitzScenario", "1pct", 0.01,
          LAUSITZ_INPUT + "1pct.plans-initial.xml.gz", "24g",
          args=("--emissions", "DO_NOT_PERFORM_EMISSIONS_ANALYSIS"),
          overrides={"network.inputNetworkFile": LAUSITZ_INPUT + "network-with-pt.xml.gz",
                     "vehicles.vehiclesFile": LAUSITZ_INPUT + "vehicle-types.xml",
                     "transit.transitScheduleFile": LAUSITZ_INPUT + "transitSchedule.xml.gz",
                     "transit.vehiclesFile": LAUSITZ_INPUT + "transitVehicles.xml.gz",
                     "counts.inputCountsFile": LAUSITZ_INPUT + "counts-bast.xml.gz"}),
)}
