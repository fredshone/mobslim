"""The MATSim Open Kelheim scenario (v3.1.1, inputs v3.0), prepared for mobslim.

Open Kelheim (TU Berlin, VSP; https://github.com/matsim-scenarios/matsim-kelheim)
is a calibrated MATSim model of the district of Kelheim (Bavaria): a road
network with the pt lines, the timetable, and 1%, 10% and 25% samples of
residents plus freight (the model is calibrated at 25%). The inputs are
downloaded here (into ``showcase/output/perf/kelheim-v3.0/download/``),
not committed.

:func:`prepare` writes a sample's inputs (``showcase/output/perf/
open-kelheim-<sample>/``): the network with freight allowed on every car
link, and a MATSim config that carries what Open Kelheim's Java run
(``RunKelheimScenario``) adds in code, so that mobslim sees the same
scenario:

* the scoring parameters of every activity type used (``SnzActivities``:
  the typical duration from the type's suffix, ``work_3600``, and each
  kind's opening and closing times; ``freight_start``/``freight_end`` 15
  minutes);
* flow and storage capacity factors: the sample size;
* freight allowed on every car link (``prepareScenario``).

What it changes, as for Open Berlin (``showcase/open_berlin.py``):

* MATSim's default queue dynamics (``trafficDynamics=queue``, FIFO links)
  instead of kinematic waves, for the performance showcase (MATSim's Hermes
  has no kinematic waves; the adaptive-innovation experiments set them back,
  as the Java run), and ``insertingWaitingVehiclesBeforeDrivingVehicles``
  dropped: mobslim's mobsims don't have it;
* the replanning annealer dropped (the experiments set innovation);
* the strategies for persons kept without their ``subpopulation`` (mobslim
  has one strategy set); freight's (95% ChangeExpBeta, 5% ReRoute) dropped:
  the experiments keep freight on its initial plans, as on Open Berlin;
* the two ``transitRouter`` modules merged into one.

Not in the config, so set by the experiment (``experiments/
adaptive_innovation/run.py``, ``kelheim_scorer``): the income-dependent
marginal utility of money (``IncomeDependentUtilityOfMoneyPersonScoringParameters``)
and the distance-based pt fares (``kelheim_fares``: MATSim's
``DistanceBasedPtFareHandler`` with a 1.5 upper bound; mobslim's MATSim
config reader doesn't read ``ptFare``). Read now (15 Dec): ``SubtourModeChoice``'s
``behavior=betweenAllAndFewerConstraints``, ``routing.networkModes`` and
the MSA scores of the last 10% of iterations
(``fractionOfIterationsToStartScoreMSA``); not read: ``coordDistance=100``
(mobslim compares exact locations).

Also changed for mobslim: links keep only the config's network modes (car,
ride, freight) and pt, since mobslim routes any mode a link allows on the
network (Open Kelheim teleports bike); and the 3 pt links of length 0 get
1 mm.

Checked against MATSim (iteration 0 of the 25% sample's plans against the
scores MATSim stored in them; 15 Dec, with access/egress walks and pt
fares): persons score 0.25 lower on average (median 0.57 higher), correlation
0.944; without the 222 persons scored as stuck here (142 in MATSim) 0.998.
Pt users: median 0.02 apart with fares, 5.4 higher without them; a tail
pays more here (10% of pt users score 6 or more lower). Before walks (14
Dec) persons scored 2.24 higher. 1.2% of plans don't finish by the end
time (36:00:00).

Which MATSim scores: those are plan scores, so averaged over the
iterations that made them (MSA), against one execution here. Kelheim's
published output run (``kelheim-v3.0/output/25pct``, 1,000 iterations, MSA
from 900) publishes no raw last-iteration scores: its
``output_experienced_plans`` carry its ``output_plans`` scores bit for bit.
Executing that run's selected plans (with their routes) gives the same
result as above: persons 0.24 lower on average (median 0.57 higher),
correlation 0.944, 0.998 for the plans that finish here; freight within
0.46 for the plans that finish (correlation 0.9998), 302 of 1,937 not
finishing. A one-execution check needs a MATSim run of our own with
``scoring.writeExperiencedPlans=true``.
"""

from __future__ import annotations

import gzip
import re
import shutil
import urllib.request
from pathlib import Path

VERSION = "v3.1.1"  # the release; its inputs are v3.0's
INPUT = "v3.0"
SVN = ("https://svn.vsp.tu-berlin.de/repos/public-svn/matsim/scenarios/countries/de/kelheim/"
       f"kelheim-{INPUT}/input/")
GITHUB = f"https://raw.githubusercontent.com/matsim-scenarios/matsim-kelheim/{VERSION}/input/v3.1/"
SHARED = {  # file -> URL, for every sample
    "network.xml.gz": SVN + f"kelheim-{INPUT}-network-with-pt.xml.gz",
    "transitSchedule.xml.gz": SVN + f"kelheim-{INPUT}-transitSchedule.xml.gz",
    "transitVehicles.xml.gz": SVN + f"kelheim-{INPUT}-transitVehicles.xml.gz",
    "vehicleTypes.xml": SVN + f"kelheim-{INPUT}-vehicle-types.xml",
    "config.xml": GITHUB + "kelheim-v3.1-config.xml",
}
SAMPLES = {"1pct": 0.01, "10pct": 0.1, "25pct": 0.25}

# SnzActivities (matsim-libs, contrib vsp): opening and closing times in hours
SNZ_TIMES = {
    "home": None, "other": None, "visit": None, "accomp_children": None, "accomp_other": None,
    "educ_kiga": (7, 17), "educ_primary": (7, 16), "educ_secondary": (7, 17),
    "educ_tertiary": (7, 22), "educ_higher": (7, 19), "educ_other": (7, 22),
    "work": (6, 20), "business": (8, 20), "errands": (8, 20),
    "leisure": (9, 27), "restaurant": (8, 27), "shop_daily": (8, 20), "shop_other": (8, 20),
}
FIXED_DURATIONS = {"other": 1800, "freight_start": 900, "freight_end": 900}

DROP_MODULES = ("replanningAnnealer", "simwrapper")
DROP_QSIM = ("trafficDynamics", "linkDynamics", "insertingWaitingVehiclesBeforeDrivingVehicles", "useLanes",
             "numberOfThreads")


def download_dir(out: Path) -> Path:
    return out / f"kelheim-{INPUT}" / "download"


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
    """The shared inputs and ``sample``'s plans, downloaded once."""
    d = download_dir(out)
    for name, url in SHARED.items():
        _fetch(url, d / name)
    _fetch(SVN + f"kelheim-{INPUT}-{sample}-plans.xml.gz", d / f"plans-{sample}.xml.gz")
    return d


def activity_types(plans: Path) -> set[str]:
    types: set[str] = set()
    with gzip.open(plans, "rt", encoding="utf-8") as f:
        for line in f:
            if "<activity " in line:
                types.add(re.search(r'type="([^"]+)"', line)[1])
    return types


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def activity_params(types: set[str], fixed: dict = FIXED_DURATIONS) -> str:
    """Scoring parameter sets for ``types`` (stage activities excluded), as
    ``SnzActivities.addScoringParams`` makes them; ``fixed``: types with a
    typical duration (s) of their own."""
    sets = []
    for t in sorted(types):
        if t.endswith(" interaction"):
            continue
        params = {"activityType": t}
        if t in fixed:
            params["typicalDuration"] = _hms(fixed[t])
        else:
            m = re.fullmatch(r"(.+)_(\d+)", t)
            if not m or m[1] not in SNZ_TIMES:
                raise ValueError(f"activity type {t!r} is not one of SnzActivities")
            params["typicalDuration"] = _hms(int(m[2]))
            if (times := SNZ_TIMES[m[1]]) is not None:
                params["openingTime"] = _hms(times[0] * 3600)
                params["closingTime"] = _hms(times[1] * 3600)
        body = "".join(f'\t\t\t\t<param name="{k}" value="{v}"/>\n' for k, v in params.items())
        sets.append(f'\t\t\t<parameterset type="activityParams">\n{body}\t\t\t</parameterset>')
    return "\n".join(sets)


ZERO_LENGTH = "0.001"  # m: mobslim needs positive lengths (3 pt links; 0.01 s at their 0.1 m/s)


# the config's routing.networkModes, plus pt's own links. mobslim routes a
# mode on the network if any link allows it (it doesn't read networkModes),
# so the links lose bike (teleported in Open Kelheim), drt and av (unused)
LINK_MODES = ("car", "ride", "freight", "pt")


def network_with_freight(source: Path, target: Path) -> None:
    """``source`` with ``freight`` added to every link that allows ``car``,
    only :data:`LINK_MODES` left on links, and links of length 0 (MATSim
    allows them, mobslim doesn't) given :data:`ZERO_LENGTH` (streamed, line
    by line)."""
    if target.exists():
        return

    def add(m):
        modes = m[1].split(",")
        if "car" in modes and "freight" not in modes:
            modes.append("freight")
        kept = [x for x in modes if x in LINK_MODES]
        if not kept:
            raise ValueError(f"a link with none of {LINK_MODES}: modes {m[1]!r}")
        return f'modes="{",".join(kept)}"'

    part = target.with_name(target.name + ".part")
    with gzip.open(source, "rt", encoding="utf-8") as src, \
            gzip.open(part, "wt", encoding="utf-8", compresslevel=3) as dst:
        for line in src:
            if "<link " in line:
                line = re.sub(r'modes="([^"]*)"', add, line)
                line = re.sub(r'length="0(\.0*)?"', f'length="{ZERO_LENGTH}"', line)
            dst.write(line)
    part.replace(target)


def _strategies_for_persons(text: str) -> str:
    """The replanning module with the persons' strategies only, without
    their ``subpopulation``."""
    def keep(m):
        block = m[0]
        sub = re.search(r'name="subpopulation" value="([^"]*)"', block)
        if sub and sub[1] != "person":
            return ""
        return re.sub(r'\s*<param name="subpopulation" value="person"\s*/>', "", block)

    return re.sub(r'<parameterset type="strategysettings">.*?</parameterset>', keep, text, flags=re.S)


def _merge_transit_router(text: str) -> str:
    """Kelheim's config has two ``transitRouter`` modules: one, with both's params."""
    blocks = re.findall(r'<module name="transitRouter">(.*?)</module>', text, flags=re.S)
    if len(blocks) < 2:
        return text
    text = re.sub(r'\s*<module name="transitRouter">.*?</module>', "", text, flags=re.S)
    merged = '<module name="transitRouter">' + "".join(blocks) + "</module>\n"
    return text.replace("</config>", merged + "</config>")


def write_config(source: Path, target: Path, sample: float, plans: Path, network: Path,
                 files: Path, types: set[str], java: bool = False) -> None:
    """Open Kelheim's config as its Java run makes it (see the module docs);
    ``java``: also its replanning (strategies per subpopulation, the
    annealer) and kinematic waves, as RunKelheimScenario runs them, for the
    comparison of whole runs (``showcase/openmodels``)."""
    from mobslim.config.matsim import MatsimConfig

    text = source.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    marker = '<parameterset type="scoringParameters">'
    if marker not in text:
        raise ValueError("Open Kelheim config: no scoringParameters to add activity params to.")
    text = text.replace(marker, marker + "\n" + activity_params(types), 1)
    text = _merge_transit_router(text if java else _strategies_for_persons(text))
    staged = target.with_name("config.source.xml")
    staged.write_text(text, encoding="utf-8")
    cfg = MatsimConfig.load(staged)
    for module in DROP_MODULES:
        if not (java and module == "replanningAnnealer"):
            cfg.drop_module(module)
    for param in DROP_QSIM:
        if not (java and param in ("trafficDynamics", "linkDynamics")):
            cfg.drop("qsim", param)
    if java:
        cfg.set("scoring", "writeExperiencedPlans", "true")
    cfg.drop("network", "laneDefinitionsFile")
    cfg.set("network", "inputNetworkFile", str(network))
    cfg.set("plans", "inputPlansFile", str(plans))
    cfg.drop("plans", "removingUnnecessaryPlanAttributes")
    cfg.set("transit", "transitScheduleFile", str(files / "transitSchedule.xml.gz"))
    cfg.set("transit", "vehiclesFile", str(files / "transitVehicles.xml.gz"))
    cfg.set("vehicles", "vehiclesFile", str(files / "vehicleTypes.xml"))
    cfg.set("qsim", "flowCapacityFactor", sample)
    cfg.set("qsim", "storageCapacityFactor", sample)
    cfg.set("controller", "outputDirectory", str(target.parent / "output"))
    cfg.set("controller", "overwriteFiles", "deleteDirectoryIfExists")
    cfg.set("vspExperimental", "vspDefaultsCheckingLevel", "ignore")
    # set by RunKelheimScenario; mobslim reads access/egress walks as part of
    # each trip's main leg, so they take no time (as on Open Berlin)
    cfg.set("routing", "accessEgressType", "accessEgressModeToLink")
    cfg.write(target)
    staged.unlink()


def prepare(out: Path, sample: str, d: Path, java: bool = False) -> Path:
    """Inputs in ``d``: ``network.xml.gz`` (freight on car links) and
    ``config.xml`` (``java``: see :func:`write_config`); the plans are read
    where they were downloaded."""
    files = download(out, sample)
    d.mkdir(parents=True, exist_ok=True)
    plans = files / f"plans-{sample}.xml.gz"
    network = d / "network.xml.gz"
    network_with_freight(files / "network.xml.gz", network)
    cfg = d / "config.xml"
    write_config(files / "config.xml", cfg, SAMPLES[sample], plans, network, files,
                 activity_types(plans), java)
    return cfg


def default_out() -> Path:
    return Path(__file__).resolve().parent / "output" / "perf"


if __name__ == "__main__":
    import sys

    sample = sys.argv[1] if len(sys.argv) > 1 else "25pct"
    out = default_out()
    print(prepare(out, sample, out / f"open-kelheim-{sample}"))
