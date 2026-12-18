"""The MATSim Open Lausitz scenario (v2024.2), prepared for mobslim.

Open Lausitz (TU Berlin, VSP; https://github.com/matsim-scenarios/matsim-lausitz)
is a calibrated MATSim model of Lusatia (Brandenburg and Saxony): a road
network with the pt lines, the timetable, and samples of residents plus
commercial traffic and long-distance freight. v2024.2 is the last release
with a 1% sample (v2.0 has 10%, 25% and 100%); its config still points at
``input/v2024.2/`` on VSP's SVN, which has moved to
``lausitz-v2024.2/input/``. The inputs are downloaded here (into
``showcase/output/perf/lausitz-v2024.2/download/``), not committed.

:func:`prepare` writes a sample's inputs (``showcase/output/perf/
open-lausitz-<sample>/``): the network, the transit schedule with each
stop's fare zone, and a MATSim config that carries what Open Lausitz's Java
run (``LausitzScenario``, run by ``RunLausitzScenario``) adds in code, so
that mobslim sees the same scenario (checked against the
``output_config.xml`` of a MATSim run of our own, 17 Dec 2026):

* the scoring parameters of every activity type used (``SnzActivities``:
  the typical duration from the type's suffix, ``work_3600``, and each
  kind's opening and closing times; ``other`` 30 minutes), and 30 minutes
  for commercial traffic's ``commercial_start``, ``commercial_end``,
  ``service``, ``start``, ``end``, ``freight_start`` and ``freight_end``
  (``prepareCommercialTrafficConfig``, after ``SnzActivities``);
* ``performing`` 6.0; ride scored from car's parameters
  (``RideScoringParamsFromCarParams``, alpha 2): no daily constant, twice
  car's money per metre, and ``3 * car's - 2 * performing`` per hour
  travelling (-12);
* the commercial modes ``truck8t``, ``truck18t``, ``truck40t``: network and
  qsim main modes, MATSim's default mode scoring; on every car link (with
  ``longDistanceFreight``; ``PrepareNetwork.prepareFreightNetwork``);
* the strategies of the commercial subpopulations (``commercialPersonTraffic``,
  ``commercialPersonTraffic_service``, ``goodsTraffic``: 85% ChangeExpBeta,
  10% ReRoute), beside the config's (persons, with the replanning
  annealer; ``longDistanceFreight``): mobslim reads strategies per
  subpopulation and the annealer;
* flow and storage capacity factors: the sample size;
* ``accessEgressModeToLink``.

Set by the run, not in the config (:func:`fares`, and the scorer's
income-dependent marginal utility of money, as on Open Berlin): the pt fares
of ``PtFareModule``: the VVO Tarifzone 20 fare (3 EUR) for trips whose first
and last stops are in the zone (a shapefile, made a stop attribute here),
else the German-wide distance fare of 2024 (``DistanceBasedPtFareParams.
GERMAN_WIDE_FARE_2024``: two linear fits, beeline between the first and
last stop, at least 1.70 EUR), a day's fares at most 1.5 times the dearest.
Ride routes at car's learned travel times (``LausitzScenario``'s travel time
binding).

What it changes: ``insertingWaitingVehiclesBeforeDrivingVehicles`` dropped
(mobslim's mobsims don't have it), the emissions analysis and SimWrapper
dropped, and links of length 0 get 1 mm. Not modelled:
``coordDistance=100`` (SubtourModeChoice), ``usingTravelTimeCheckInTeleportation``,
the ``MultimodalNetworkCleaner`` run on the truck modes (the car network is
already connected).
"""

from __future__ import annotations

import gzip
import math
import re
import struct
from pathlib import Path

from showcase.open_kelheim import _fetch, activity_params, activity_types

VERSION = "v2024.2"
SVN = ("https://svn.vsp.tu-berlin.de/repos/public-svn/matsim/scenarios/countries/de/lausitz/"
       f"lausitz-{VERSION}/input/lausitz-{VERSION}-")
GITHUB = f"https://raw.githubusercontent.com/matsim-scenarios/matsim-lausitz/{VERSION}/input/{VERSION}/"
ZONE_SHP = "vvo_tarifzone20/vvo_tarifzone20_hoyerswerda_utm32n"
SHARED = {  # file -> URL, for every sample
    "network.xml.gz": SVN + "network-with-pt.xml.gz",
    "transitSchedule.xml.gz": SVN + "transitSchedule.xml.gz",
    "transitVehicles.xml.gz": SVN + "transitVehicles.xml.gz",
    "vehicleTypes.xml": SVN + "vehicle-types.xml",
    "config.xml": GITHUB + f"lausitz-{VERSION}-10pct.config.xml",
    **{f"{ZONE_SHP}.{ext}": GITHUB + f"{ZONE_SHP}.{ext}" for ext in ("shp", "shx", "dbf", "prj")},
}
SAMPLES = {"1pct": 0.01, "10pct": 0.1, "25pct": 0.25}

TRUCKS = ("truck8t", "truck18t", "truck40t")
FREIGHT = "longDistanceFreight"
COMMERCIAL = ("commercialPersonTraffic", "commercialPersonTraffic_service", "goodsTraffic")
FIXED_DURATIONS = {"other": 1800, **{t: 1800 for t in (
    "commercial_start", "commercial_end", "service", "start", "end", "freight_start", "freight_end")}}
PERFORMING = 6.0
RIDE_ALPHA = 2.0
LINK_MODES = ("car", "ride", "bike", FREIGHT, *TRUCKS, "pt")
ZONE_ATTRIBUTE = "vvo_fare_zone"  # stop attribute: the fare zone's id

DROP_MODULES = ("simwrapper", "emissions")
DROP_QSIM = ("insertingWaitingVehiclesBeforeDrivingVehicles", "numberOfThreads", "useLanes")
ZERO_LENGTH = "0.001"


def download_dir(out: Path) -> Path:
    return out / f"lausitz-{VERSION}" / "download"


def download(out: Path, sample: str) -> Path:
    """The shared inputs and ``sample``'s initial plans, downloaded once."""
    d = download_dir(out)
    for name, url in SHARED.items():
        _fetch(url, d / name)
    _fetch(SVN + f"{sample}.plans-initial.xml.gz", d / f"plans-{sample}.xml.gz")
    return d


# ------------------------------------------------------------ the fare zone

def read_zones(shp: Path) -> list[dict]:
    """The polygons of an ESRI shapefile (``.shp`` and ``.dbf`` beside it):
    ``[{"rings": [[(x, y), ...], ...], **attributes}]``. Enough for the
    fare zone (polygons, a few attributes), without a GIS library."""
    data = shp.read_bytes()
    pos, records = 100, []
    while pos < len(data):
        _, length = struct.unpack(">ii", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + 2 * length]
        pos += 8 + 2 * length
        kind = struct.unpack("<i", body[:4])[0]
        if kind == 0:
            records.append({"rings": []})
            continue
        if kind not in (5, 15, 25):
            raise ValueError(f"{shp}: shape type {kind}, expected polygons")
        n_parts, n_points = struct.unpack("<ii", body[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts])) + [n_points]
        start = 44 + 4 * n_parts
        pts = [struct.unpack("<dd", body[start + 16 * i:start + 16 * i + 16]) for i in range(n_points)]
        records.append({"rings": [pts[parts[k]:parts[k + 1]] for k in range(n_parts)]})
    for rec, attrs in zip(records, _read_dbf(shp.with_suffix(".dbf"))):
        rec.update(attrs)
    return records


def _read_dbf(path: Path) -> list[dict]:
    data = path.read_bytes()
    n, header, size = struct.unpack("<IHH", data[4:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\0")[0].decode()
        fields.append((name, chr(data[pos + 11]), data[pos + 16], data[pos + 17]))
        pos += 32
    rows = []
    for i in range(n):
        rec = data[header + i * size:header + (i + 1) * size]
        out, off = {}, 1  # the deletion flag first
        for name, kind, length, decimals in fields:
            raw = rec[off:off + length].decode("latin-1").strip()
            off += length
            out[name] = (float(raw) if decimals or "." in raw else int(raw)) if kind in "NF" and raw \
                else raw
        rows.append(out)
    return rows


def inside(rings, x: float, y: float) -> bool:
    """Even-odd rule over every ring (outer rings and holes)."""
    hit = False
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                hit = not hit
    return hit


def schedule_with_zones(source: Path, target: Path, zones: list[dict]) -> int:
    """``source`` with each stop inside a zone given :data:`ZONE_ATTRIBUTE`
    (the zone's ``id``); the number of such stops (streamed, line by line)."""
    count = 0
    part = target.with_name(target.name + ".part")
    with gzip.open(source, "rt", encoding="utf-8") as src, \
            gzip.open(part, "wt", encoding="utf-8", compresslevel=3) as dst:
        pending = None
        for line in src:
            if "<stopFacility " in line:
                x = float(re.search(r' x="([^"]+)"', line)[1])
                y = float(re.search(r' y="([^"]+)"', line)[1])
                zone = next((z for z in zones if inside(z["rings"], x, y)), None)
                pending = None
                if zone is not None:
                    count += 1
                    attr = (f'<attribute name="{ZONE_ATTRIBUTE}" class="java.lang.String">'
                            f'{zone["id"]}</attribute>')
                    if line.rstrip().endswith("/>"):  # no attributes yet
                        indent = line[:len(line) - len(line.lstrip())]
                        line = (line.rstrip()[:-2].rstrip() + ">\n" + f"{indent}\t<attributes>{attr}"
                                "</attributes>\n" + f"{indent}</stopFacility>\n")
                    else:
                        pending = attr
            elif pending is not None and "<attributes>" in line:
                line = line.replace("<attributes>", "<attributes>" + pending, 1)
                pending = None
            elif pending is not None and "</stopFacility>" in line:
                line = line.replace("</stopFacility>", f"<attributes>{pending}</attributes></stopFacility>", 1)
                pending = None
            dst.write(line)
    part.replace(target)
    return count


# ------------------------------------------------------------------- fares

# DistanceBasedPtFareParams.GERMAN_WIDE_FARE_2024 (MATSim 2025.0-PR3515):
# fares per km, fitted by least squares within each distance class
GERMAN_FARES_UNDER_100KM = ((1, 1.70), (2, 1.90), (3, 2.00), (4, 2.10), (5, 2.20), (6, 3.20), (7, 3.70),
                            (8, 3.80), (9, 3.90), (10, 4.10), (11, 5.00), (12, 5.40), (13, 5.60),
                            (14, 5.80), (15, 5.90), (16, 6.40), (17, 6.50), (18, 6.60), (19, 6.70),
                            (20, 6.90), (30, 9.90), (40, 13.70), (50, 16.30), (60, 18.10), (70, 20.10),
                            (80, 23.20), (90, 26.20), (100, 28.10))
GERMAN_FARES_LONG = ((100, 28.10), (200, 47.20), (300, 59.70), (400, 71.70), (500, 83.00), (600, 94.60),
                     (700, 106.30), (800, 118.20), (900, 130.10), (1000, 141.00), (1100, 148.60),
                     (1200, 158.10), (1300, 169.20), (1400, 179.80), (1500, 190.10), (1600, 201.50),
                     (1700, 212.80), (1800, 223.30), (1900, 233.90), (2000, 244.00))
GERMAN_MIN_FARE = 1.70


def _fit(points) -> tuple[float, float]:
    """(intercept, slope) of the least-squares line (Commons Math's SimpleRegression)."""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxy = sum((x - mx) * (y - my) for x, y in points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    slope = sxy / sxx
    return my - slope * mx, slope


def fares(out: Path | None = None):
    """Open Lausitz's pt fares (``LausitzScenario``, ``PtFareModule``): the
    zone fare of the VVO Tarifzone 20 shapefile for trips that start and end
    at stops in the zone, else the German-wide distance fare of 2024; a day's
    fares at most 1.5 times the dearest (``PtFareConfigGroup``'s default
    upper bound)."""
    from mobslim.scoring import DistanceClass, FareRule, Fares

    zones = read_zones(download_dir(out or default_out()) / f"{ZONE_SHP}.shp")
    rules = [FareRule("flat", name=f"VVO Tarifzone 20 ({z['id']})", price=float(z["fare"]),
                      zones=(str(z["id"]),), zone_attribute=ZONE_ATTRIBUTE,
                      transaction_partner="VVO Tarifzone 20") for z in zones]
    (a1, b1), (a2, b2) = _fit(GERMAN_FARES_UNDER_100KM), _fit(GERMAN_FARES_LONG)
    rules.append(FareRule("distance", name="Deutschlandtarif", distance="stops_beeline",
                          min_fare=GERMAN_MIN_FARE,
                          classes=(DistanceClass(100_000, a1, b1 / 1000), DistanceClass(math.inf, a2, b2 / 1000)),
                          transaction_partner="Deutschlandtarif"))
    return Fares(tuple(rules), cap_factor=1.5)


# ----------------------------------------------------------------- network

def network_with_freight(source: Path, target: Path) -> None:
    """``source`` with the truck modes and ``longDistanceFreight`` added to
    every link that allows ``car``, only :data:`LINK_MODES` on links, and
    links of length 0 given :data:`ZERO_LENGTH` (streamed)."""
    if target.exists():
        return

    def add(m):
        modes = m[1].split(",")
        if "car" in modes:
            modes += [x for x in (*TRUCKS, FREIGHT) if x not in modes]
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


# ------------------------------------------------------------------ config

def _mode_params(mode: str, **params) -> str:
    body = "".join(f'<param name="{k}" value="{v}"/>' for k, v in {"mode": mode, **params}.items())
    return f'<parameterset type="modeParams">{body}</parameterset>'


def _strategy(name: str, weight: float, subpopulation: str) -> str:
    return (f'<parameterset type="strategysettings"><param name="strategyName" value="{name}"/>'
            f'<param name="subpopulation" value="{subpopulation}"/>'
            f'<param name="weight" value="{weight}"/></parameterset>')


def _scoring_set(text: str) -> tuple[int, int]:
    """Start and end of the scoringParameters set's body."""
    m = re.search(r'<parameterset type="scoringParameters">', text)
    if m is None:
        raise ValueError("Open Lausitz config: no scoringParameters")
    depth, pos = 1, m.end()
    for t in re.finditer(r"<parameterset\b[^>]*?(/?)>|</parameterset>", text[pos:]):
        if t[0].startswith("</"):
            depth -= 1
        elif not t[1]:
            depth += 1
        if depth == 0:
            return m.end(), pos + t.start()
    raise ValueError("Open Lausitz config: unclosed scoringParameters")


def _car_param(block: str, name: str, default: float) -> float:
    m = re.search(rf'<param name="{name}" value="([^"]*)"', block)
    return float(m[1]) if m else default


def write_config(source: Path, target: Path, sample: float, plans: Path, network: Path, schedule: Path,
                 files: Path, types: set[str]) -> None:
    """Open Lausitz's config as its Java run makes it (see the module docs)."""
    from mobslim.config.matsim import MatsimConfig

    text = re.sub(r"<!--.*?-->", "", source.read_text(encoding="utf-8"), flags=re.S)
    start, end = _scoring_set(text)
    body = text[start:end]
    modes = {m[1]: m[0] for m in re.finditer(
        r'<parameterset type="modeParams">(?:(?!</parameterset>).)*?<param name="mode" value="([^"]+)"/>'
        r'(?:(?!</parameterset>).)*?</parameterset>', body, flags=re.S)}
    car = modes["car"]
    ride_constant = _car_param(modes.get("ride", ""), "constant", 0.0)
    ride = _mode_params(
        "ride", constant=ride_constant, dailyMonetaryConstant=0.0,
        monetaryDistanceRate=RIDE_ALPHA * _car_param(car, "monetaryDistanceRate", 0.0),
        marginalUtilityOfDistance_util_m=(RIDE_ALPHA + 1) * _car_param(car, "marginalUtilityOfDistance_util_m", 0.0),
        marginalUtilityOfTraveling_util_hr=((RIDE_ALPHA + 1) * _car_param(car, "marginalUtilityOfTraveling_util_hr", -6.0)
                                            - RIDE_ALPHA * PERFORMING))
    if "ride" in modes:
        body = body.replace(modes["ride"], ride)
    else:
        body += ride
    body = (f'<param name="performing" value="{PERFORMING}"/>' + body
            + "".join(_mode_params(t) for t in TRUCKS if t not in modes)
            + "\n" + activity_params(types, FIXED_DURATIONS))
    text = text[:start] + body + text[end:]
    sets = "".join(_strategy(n, w, sub) for sub in COMMERCIAL
                   for n, w in (("ChangeExpBeta", 0.85), ("ReRoute", 0.1)))
    text = text.replace('<module name="replanning">', '<module name="replanning">' + sets, 1)
    staged = target.with_name("config.source.xml")
    staged.write_text(text, encoding="utf-8")
    cfg = MatsimConfig.load(staged)
    for module in DROP_MODULES:
        cfg.drop_module(module)
    for param in DROP_QSIM:
        cfg.drop("qsim", param)
    cfg.drop("network", "laneDefinitionsFile")
    cfg.drop("counts", "inputCountsFile")
    cfg.set("network", "inputNetworkFile", str(network))
    cfg.set("plans", "inputPlansFile", str(plans))
    cfg.drop("plans", "removingUnnecessaryPlanAttributes")
    cfg.set("transit", "transitScheduleFile", str(schedule))
    cfg.set("transit", "vehiclesFile", str(files / "transitVehicles.xml.gz"))
    cfg.set("vehicles", "vehiclesFile", str(files / "vehicleTypes.xml"))
    cfg.set("qsim", "flowCapacityFactor", sample)
    cfg.set("qsim", "storageCapacityFactor", sample)
    main = [m for m in (cfg.get("qsim", "mainMode") or "car").split(",") if m]
    cfg.set("qsim", "mainMode", ",".join(main + [t for t in TRUCKS if t not in main]))
    net = [m for m in (cfg.get("routing", "networkModes") or "car").split(",") if m]
    cfg.set("routing", "networkModes", ",".join(net + [t for t in TRUCKS if t not in net]))
    cfg.set("routing", "accessEgressType", "accessEgressModeToLink")
    cfg.set("scoring", "writeExperiencedPlans", "true")
    cfg.set("controller", "outputDirectory", str(target.parent / "output"))
    cfg.set("controller", "overwriteFiles", "deleteDirectoryIfExists")
    cfg.set("vspExperimental", "vspDefaultsCheckingLevel", "ignore")
    cfg.write(target)
    staged.unlink()


def prepare(out: Path, sample: str, d: Path) -> Path:
    """Inputs in ``d``: ``network.xml.gz``, ``transitSchedule.xml.gz`` (stops
    with their fare zone) and ``config.xml``; the plans are read where they
    were downloaded."""
    files = download(out, sample)
    d.mkdir(parents=True, exist_ok=True)
    plans = files / f"plans-{sample}.xml.gz"
    network = d / "network.xml.gz"
    network_with_freight(files / "network.xml.gz", network)
    schedule = d / "transitSchedule.xml.gz"
    if not schedule.exists():
        n = schedule_with_zones(files / "transitSchedule.xml.gz", schedule,
                                read_zones(files / f"{ZONE_SHP}.shp"))
        print(f"  {n} stops in the VVO Tarifzone 20")
    cfg = d / "config.xml"
    write_config(files / "config.xml", cfg, SAMPLES[sample], plans, network, schedule, files,
                 activity_types(plans))
    return cfg


def default_out() -> Path:
    return Path(__file__).resolve().parent / "output" / "perf"


if __name__ == "__main__":
    import sys

    sample = sys.argv[1] if len(sys.argv) > 1 else "1pct"
    out = default_out()
    print(prepare(out, sample, out / f"open-lausitz-{sample}"))
