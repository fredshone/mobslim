"""The MATSim Open Berlin scenario (v6.4) as a performance showcase case.

Open Berlin (TU Berlin, VSP; https://github.com/matsim-scenarios/matsim-berlin)
is a calibrated MATSim model of Berlin and Brandenburg: a network of car,
truck, freight, ride and bike links plus the pt lines, the timetable, and
1%, 3%, 10% samples of residents, commercial traffic and freight. Its inputs
and outputs are licensed CC BY 4.0. They are large, so they are downloaded
here (into ``showcase/output/perf/open-berlin-v6.4/download/``), not
committed.

:func:`prepare` writes a case's inputs: each person's selected plan from
the calibrated plans (routed, so both MATSim and MobSlim simulate the same
routes), or for a sample ending in :data:`INITIAL` from the initial plans
(unrouted: each side routes them), and a MATSim config for plain MATSim.

Open Berlin's own run (``OpenBerlinScenario``, v6.4) adds in Java:

* the scoring parameters of its activity types (``Activities``: typical
  duration from the suffix, ``home_86400`` 86,400 s, and each kind's opening
  and closing times): the config here carries them (:func:`activity_params`);
* ride's scoring from car's (``RideScoringParamsFromCarParams``, alpha 1):
  Open Berlin's config has those values already;
* the income-dependent marginal utility of money
  (``IncomeDependentUtilityOfMoneyPersonScoringParameters``; ``advancedScoring``
  is commented out in v6.4's config) and its replanning (ChangeExpBeta 1,
  ReRoute, TimeAllocationMutator and SubtourModeChoice 0.15 each for
  persons; ChangeExpBeta and ReRoute for the other subpopulations): set by
  the experiments (``experiments/adaptive_innovation/run.py``); the
  showcase runs no replanning;
* routing: ride at car's congested times, freight at truck's, bike at its
  own free-flow times (``BicycleTravelTime``: no gradient, surface or
  infrastructure attributes on this network, so ``min(2.98 m/s, free
  speed)``). MobSlim learns one travel-time table from cars and trucks
  together (MATSim: ``separateModes``); the experiments route bike at its
  free-flow times (``Scenario.free_speed_routed_modes``);
* the teleportation travel-time check: no effect here (walk's routed time
  is already above its straight line at its speed).

No pt fares or tolls. Further changes to Open Berlin's config:

* flow and storage capacity factors: the sample size (Open Berlin's own
  run uses the same factor for both);
* MATSim's default queue dynamics (``trafficDynamics=queue``) instead of
  kinematic waves, so that the performance showcase compares like with like
  (MATSim's Hermes has no kinematic waves; MobSlim's mobsims have them,
  ``traffic_dynamics``, and the adaptive-innovation experiments set them
  back); ``insertingWaitingVehiclesBeforeDrivingVehicles`` dropped: MobSlim's
  mobsims don't have it. ``linkDynamics=PassingQ`` is kept;
* modules of Open Berlin's code (simwrapper, annealing, counts) dropped.

The network routes car, truck, freight, ride and bike; only car, truck and
freight are simulated on the roads (``qsim.mainMode``), with their
vehicle types' sizes and speeds (``vehicleTypes.xml``); ride and bike are
teleported along their routes.
"""

from __future__ import annotations

import gzip
import re
import shutil
import urllib.request
from pathlib import Path

VERSION = "v6.4"
SVN = ("https://svn.vsp.tu-berlin.de/repos/public-svn/matsim/scenarios/countries/de/berlin/"
       f"berlin-{VERSION}/input/")
GITHUB = f"https://raw.githubusercontent.com/matsim-scenarios/matsim-berlin/{VERSION}/input/{VERSION}/"  # the release tag: main moves on
SHARED = {  # file -> URL, for every sample
    "network.xml.gz": SVN + f"berlin-{VERSION}-network-with-pt.xml.gz",
    "transitSchedule.xml.gz": SVN + f"berlin-{VERSION}-transitSchedule.xml.gz",
    "transitVehicles.xml.gz": SVN + f"berlin-{VERSION}-transitVehicles.xml.gz",
    "facilities.xml.gz": SVN + f"berlin-{VERSION}-facilities.xml.gz",
    "vehicleTypes.xml": GITHUB + f"berlin-{VERSION}-vehicleTypes.xml",
    "config.xml": GITHUB + f"berlin-{VERSION}.config.xml",
}
SAMPLES = {"1pct": 0.01, "3pct": 0.03, "10pct": 0.1}
INITIAL = "-initial"  # a sample's suffix for its initial plans ("1pct-initial"): before calibration


def _size(sample: str) -> str:
    """``"1pct"`` of ``"1pct"`` and ``"1pct-initial"``."""
    return sample.removesuffix(INITIAL)

# Open Berlin modules that plain MATSim does not know or the showcase does not use
DROP_MODULES = ("simwrapper", "replanningAnnealer", "counts", "informedModeChoice",
                "advancedScoring")
# qsim params left at MATSim's defaults: queue dynamics for the performance showcase
# (MATSim's Hermes has no kinematic waves), and MobSlim's mobsims don't insert waiting
# vehicles first (linkDynamics=PassingQ is kept: they pass)
DROP_QSIM = ("trafficDynamics", "insertingWaitingVehiclesBeforeDrivingVehicles", "numberOfThreads")

# Open Berlin's Activities (v6.4, org.matsim.run.Activities): opening and
# closing times in hours of each kind (the type without its "_<seconds>"
# suffix); kinds not listed are always open
OPENING_TIMES = {
    "edu_kiga": (7, 17), "edu_primary": (7, 17), "edu_secondary": (7, 17), "edu_higher": (7, 19),
    "edu_other": (7, 22), "work": (6, 21), "work_business": (8, 21), "personal_business": (8, 20),
    "leisure": (9, 27), "dining": (8, 27), "shop_daily": (8, 20), "shop_other": (8, 20),
}
# Activities' kinds (typical duration 6 h without a suffix) and its 1-hour types
ACTIVITY_KINDS = ("home", "other", "outside_recreation", "transport", "visit", *OPENING_TIMES, "service")
ONE_HOUR = ("commercial_start", "commercial_end", "freight_start", "freight_end")


def download_dir(out: Path) -> Path:
    return out / f"open-berlin-{VERSION}" / "download"


def _fetch(url: str, path: Path) -> Path:
    """``url`` saved at ``path``, unless it is there already."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    part.replace(path)
    return path


def download(out: Path, sample: str) -> Path:
    """The shared inputs and ``sample``'s plans, downloaded once: the
    calibrated plans, or with :data:`INITIAL` the initial ones (one unrouted
    plan per agent, with the synthetic demand's times and modes)."""
    d = download_dir(out)
    for name, url in SHARED.items():
        _fetch(url, d / name)
    kind = "plans-initial" if sample.endswith(INITIAL) else "plans"
    _fetch(SVN + f"berlin-{VERSION}-{_size(sample)}.{kind}.xml.gz", d / f"plans-{sample}.xml.gz")
    return d


def selected_plans(source: Path, target: Path) -> set[str]:
    """Each person of ``source`` with only their selected plan, written to
    ``target`` (streamed, line by line); returns the activity types used."""
    types: set[str] = set()
    plan_open = keep = False
    with gzip.open(source, "rt", encoding="utf-8") as src, \
            gzip.open(target.with_name(target.name + ".part"), "wt", encoding="utf-8",
                      compresslevel=3) as dst:
        for line in src:
            if not plan_open and "<plan " in line:
                plan_open, keep = True, 'selected="yes"' in line
            if not plan_open or keep:
                if keep and "<activity " in line:
                    types.add(re.search(r'type="([^"]+)"', line)[1])
                dst.write(line)
            if plan_open and "</plan>" in line:
                plan_open = False
    target.with_name(target.name + ".part").replace(target)
    return types


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def activity_params(types: set[str]) -> str:
    """Scoring parameter sets for ``types`` (stage activities excluded), as
    Open Berlin's code makes them (``Activities.addScoringParams``): the
    typical duration is the type's suffix in seconds (``leisure_5400``), 6
    hours for a kind without one, an hour for commercial and freight stops
    (and, here, for any other type); opening and closing times by kind
    (:data:`OPENING_TIMES`)."""
    sets = []
    for t in sorted(types):
        if t.endswith(" interaction"):
            continue
        m = re.search(r"^(.*)_(\d+)$", t)
        kind = m[1] if m else t
        typical = int(m[2]) if m else (6 * 3600 if t in ACTIVITY_KINDS else 3600)
        params = [("activityType", t), ("typicalDuration", _hms(typical))]
        if kind in OPENING_TIMES:
            start, end = OPENING_TIMES[kind]
            params += [("openingTime", _hms(start * 3600)), ("closingTime", _hms(end * 3600))]
        body = "".join(f'\t\t\t\t<param name="{k}" value="{v}"/>\n' for k, v in params)
        sets.append(f'\t\t\t<parameterset type="activityParams">\n{body}\t\t\t</parameterset>')
    return "\n".join(sets)


# OpenBerlinScenario's replanning (v6.4), as config strategy settings: every
# subpopulation ChangeExpBeta 1 and ReRoute 0.15, persons also
# TimeAllocationMutator and SubtourModeChoice 0.15
JAVA_SUBPOPULATIONS = ("person", "freight", "goodsTraffic", "commercialPersonTraffic",
                       "commercialPersonTraffic_service")
JAVA_STRATEGIES = tuple((sub, name, w) for sub in JAVA_SUBPOPULATIONS
                        for name, w in (("ChangeExpBeta", 1.0), ("ReRoute", 0.15))) + (
    ("person", "TimeAllocationMutator", 0.15), ("person", "SubtourModeChoice", 0.15))


def write_config(source: Path, target: Path, sample: float, plans: Path, files: Path,
                 types: set[str], java: bool = False) -> None:
    """Open Berlin's config made runnable by plain MATSim (see the module
    docs), or (``java``) as OpenBerlinScenario runs it, for the comparison
    of whole runs (``showcase/openmodels``): its strategies per
    subpopulation and its replanning annealer, kinematic waves and its own
    number of iterations kept."""
    from mobslim.config.matsim import MatsimConfig

    text = source.read_text(encoding="utf-8")
    # comments may hold markup (Open Berlin's config comments out whole modules)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    marker = '<parameterset type="scoringParameters">'
    if marker not in text:
        raise ValueError("Open Berlin config: no scoringParameters to add activity params to.")
    text = text.replace(marker, marker + "\n" + activity_params(types), 1)
    if java:
        sets = "".join(f'<parameterset type="strategysettings"><param name="strategyName" value="{n}"/>'
                       f'<param name="subpopulation" value="{sub}"/><param name="weight" value="{w}"/>'
                       f"</parameterset>" for sub, n, w in JAVA_STRATEGIES)
        text = text.replace('<module name="replanning">', '<module name="replanning">' + sets, 1)
    staged = target.with_name("config.source.xml")
    staged.write_text(text, encoding="utf-8")
    cfg = MatsimConfig.load(staged)
    for module in DROP_MODULES:
        if not (java and module == "replanningAnnealer"):
            cfg.drop_module(module)
    for param in DROP_QSIM:
        if not (java and param == "trafficDynamics"):
            cfg.drop("qsim", param)
    cfg.set("network", "inputNetworkFile", str(files / "network.xml.gz"))
    cfg.set("plans", "inputPlansFile", str(plans))
    cfg.drop("plans", "removingUnnecessaryPlanAttributes")
    cfg.set("transit", "transitScheduleFile", str(files / "transitSchedule.xml.gz"))
    cfg.set("transit", "vehiclesFile", str(files / "transitVehicles.xml.gz"))
    cfg.set("vehicles", "vehiclesFile", str(files / "vehicleTypes.xml"))
    cfg.set("facilities", "inputFacilitiesFile", str(files / "facilities.xml.gz"))
    cfg.set("qsim", "flowCapacityFactor", sample)
    cfg.set("qsim", "storageCapacityFactor", sample)
    if not java:
        cfg.set("controller", "lastIteration", 0)
    else:
        cfg.set("scoring", "writeExperiencedPlans", "true")
    cfg.set("controller", "outputDirectory", str(target.parent / "output"))
    cfg.set("controller", "overwriteFiles", "deleteDirectoryIfExists")
    cfg.set("vspExperimental", "vspDefaultsCheckingLevel", "ignore")
    cfg.write(target)
    staged.unlink()


def prepare(out: Path, sample: str, d: Path, java: bool = False) -> Path:
    """Case inputs in ``d``: ``plans.xml.gz`` (selected plans) and ``config.xml``
    (``java``: see :func:`write_config`)."""
    files = download(out, sample)
    d.mkdir(parents=True, exist_ok=True)
    plans = d / "plans.xml.gz"
    types = selected_plans(files / f"plans-{sample}.xml.gz", plans)
    cfg = d / "config.xml"
    write_config(files / "config.xml", cfg, SAMPLES[_size(sample)], plans, files, types, java)
    return cfg
