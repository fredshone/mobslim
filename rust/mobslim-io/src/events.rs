//! MATSim `events_v1` XML from the kernel mobsims' recorded events.
//!
//! A fast path for `mobslim.events.EventsXMLWriter` fed by
//! `mobslim.mobsim.hermes._dispatch`, not a second definition of the
//! format: it writes byte for byte the lines those two write, in the same
//! order (each recorded event, with a leg's walks to and from the network
//! expanded into MATSim's events, then the stuck persons). Anything it
//! does not know raises `FallBack` before a byte is written, and the Python
//! path writes the file.
//!
//! The events are cut into chunks that worker threads format, and, with
//! `level > 0`, gzip, each chunk into one gzip member: concatenated members
//! are one gzip stream to every reader (`gzip`, zlib, Java's
//! `GZIPInputStream`).

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use flate2::write::GzEncoder;
use flate2::Compression;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::FallBack;

type R<T> = Result<T, String>;

// the kernels' event kinds and packed codes (mobslim.mobsim.hermes)
const EV_ACT_START: i64 = 0;
const EV_ACT_END: i64 = 1;
const EV_DEPARTURE: i64 = 2;
const EV_ARRIVAL: i64 = 3;
const EV_LINK_ENTER: i64 = 4;
const EV_LINK_LEAVE: i64 = 5;
const EV_TELEPORT: i64 = 6;
const EV_DRIVER_START: i64 = 8;
const EV_VEH_ARRIVE: i64 = 9;
const EV_VEH_DEPART: i64 = 10;
const EV_WAITING: i64 = 11;
const EV_ENTER_VEH: i64 = 12;
const EV_LEAVE_VEH: i64 = 13;
const EV_VEH_LINK_ENTER: i64 = 14;
const EV_VEH_LINK_LEAVE: i64 = 15;
const EV_ACCESS: i64 = 16;
const EV_EGRESS: i64 = 17;
const KIND_SHIFT: u32 = 58;
const PERSON_SHIFT: u32 = 29;
const MASK: i64 = (1 << 29) - 1;

const CHUNK: usize = 1 << 19;

// ------------------------------------------------------------ values

/// `mobslim.events._xml_escape`.
pub(crate) fn escape(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'"' => out.extend_from_slice(b"&quot;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            _ => out.push(b),
        }
    }
    out
}

/// Python's `repr(float)`.
pub(crate) fn py_repr(x: f64, out: &mut Vec<u8>) {
    if x.is_nan() {
        out.extend_from_slice(b"nan");
        return;
    }
    if x.is_infinite() {
        out.extend_from_slice(if x > 0.0 { b"inf" } else { b"-inf" });
        return;
    }
    if x.fract() == 0.0 && x.abs() < 1e15 {
        // whole seconds, the common case: "21600.0"
        if x == 0.0 && x.is_sign_negative() {
            out.extend_from_slice(b"-0.0");
        } else {
            write!(out, "{}.0", x as i64).unwrap();
        }
        return;
    }
    // Rust's Debug is the shortest round-trip repr, as Python's, and goes
    // exponential at the same bounds (below 1e-4, from 1e16); Python writes
    // the exponent with a sign and at least two digits
    let s = format!("{x:?}");
    match s.find('e') {
        None => out.extend_from_slice(s.as_bytes()),
        Some(i) => {
            let exp: i32 = s[i + 1..].parse().unwrap();
            out.extend_from_slice(&s.as_bytes()[..i]);
            write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()).unwrap();
        }
    }
}

/// Python's `f"{x:.1f}"` (both round ties to even on the exact value).
pub(crate) fn fixed1(x: f64, out: &mut Vec<u8>) {
    if x.is_nan() {
        out.extend_from_slice(b"nan");
    } else {
        write!(out, "{x:.1}").unwrap();
    }
}

/// Python's `list[i]` (negative indices count from the end).
fn at<'v, T>(v: &'v [T], i: i64, what: &str) -> R<&'v T> {
    let n = v.len() as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n {
        return Err(format!("{what} index {i} out of range ({n})"));
    }
    Ok(&v[j as usize])
}

// ------------------------------------------------------------ tables

struct Walks<'a> {
    walked: &'a [u8],
    mode: Vec<u8>,
    access: &'a [f64],
    egress: &'a [f64],
}

struct Transit<'a> {
    vehicles: Vec<Vec<u8>>,
    lines: Vec<Vec<u8>>,
    routes: Vec<Vec<u8>>,
    departures: Vec<Vec<u8>>,
    stops: Vec<Vec<u8>>,
    rs_stop: &'a [i64],
    dep_time: &'a [f64],
    rs_arrival: &'a [f64],
    rs_departure: &'a [f64],
}

struct Tables<'a> {
    persons: Vec<Vec<u8>>,
    links: Vec<Vec<u8>>,
    nodes: Vec<Vec<u8>>,
    act_node: &'a [i64],
    act_type: &'a [i64],
    act_types: Vec<Vec<u8>>,
    /// the stage activity of each mode: "<mode> interaction"
    stages: Vec<Vec<u8>>,
    leg_mode: &'a [i64],
    modes: Vec<Vec<u8>>,
    distance: &'a [f64],
    walks: Option<Walks<'a>>,
    transit: Option<Transit<'a>>,
}

fn escaped(v: Vec<String>) -> Vec<Vec<u8>> {
    v.iter().map(|s| escape(s)).collect()
}

// ------------------------------------------------------------ lines

struct Line<'o> {
    out: &'o mut Vec<u8>,
}

fn begin<'o>(out: &'o mut Vec<u8>, time: f64, kind: &[u8]) -> Line<'o> {
    out.extend_from_slice(b"\t<event time=\"");
    py_repr(time, out);
    out.extend_from_slice(b"\" type=\"");
    out.extend_from_slice(kind);
    out.push(b'"');
    Line { out }
}

impl Line<'_> {
    fn s(self, key: &[u8], value: &[u8]) -> Self {
        self.out.push(b' ');
        self.out.extend_from_slice(key);
        self.out.extend_from_slice(b"=\"");
        self.out.extend_from_slice(value);
        self.out.push(b'"');
        self
    }

    fn f1(self, key: &[u8], value: f64) -> Self {
        self.out.push(b' ');
        self.out.extend_from_slice(key);
        self.out.extend_from_slice(b"=\"");
        fixed1(value, self.out);
        self.out.push(b'"');
        self
    }

    fn end(self) {
        self.out.extend_from_slice(b" />\n");
    }
}

impl Tables<'_> {
    fn mode(&self, leg: i64) -> R<&[u8]> {
        Ok(at(&self.modes, *at(self.leg_mode, leg, "leg")?, "mode")?)
    }

    fn stage(&self, leg: i64) -> R<&[u8]> {
        Ok(at(&self.stages, *at(self.leg_mode, leg, "leg")?, "mode")?)
    }

    fn node(&self, act: i64) -> R<&[u8]> {
        Ok(at(&self.nodes, *at(self.act_node, act, "activity")?, "node")?)
    }

    fn walked(&self, leg: i64) -> R<Option<&Walks<'_>>> {
        match &self.walks {
            Some(w) if *at(w.walked, leg, "leg")? != 0 => Ok(Some(w)),
            _ => Ok(None),
        }
    }

    fn transit(&self) -> R<&Transit<'_>> {
        self.transit.as_ref().ok_or_else(|| "a transit event without transit".to_string())
    }

    /// One recorded event's lines (`_dispatch_chunk`).
    fn event(&self, t: f64, kind: i64, p: i64, a: i64, out: &mut Vec<u8>) -> R<()> {
        match kind {
            EV_LINK_ENTER | EV_LINK_LEAVE => {
                let person = at(&self.persons, p, "person")?;
                let k: &[u8] = if kind == EV_LINK_ENTER { b"entered link" } else { b"left link" };
                begin(out, t, k).s(b"person", person).s(b"link", at(&self.links, a, "link")?)
                    .s(b"vehicle", person).end();
            }
            EV_ACT_START | EV_ACT_END => {
                let k: &[u8] = if kind == EV_ACT_START { b"actstart" } else { b"actend" };
                let ty = at(&self.act_types, *at(self.act_type, a, "activity")?, "activity type")?;
                begin(out, t, k).s(b"person", at(&self.persons, p, "person")?).s(b"actType", ty)
                    .s(b"node", self.node(a)?).end();
            }
            EV_DEPARTURE => {
                let mode = match self.walked(a)? {
                    Some(w) => &w.mode[..],
                    None => self.mode(a)?,
                };
                begin(out, t, b"departure").s(b"person", at(&self.persons, p, "person")?)
                    .s(b"legMode", mode).s(b"node", self.node(a + p)?).end();
            }
            EV_ARRIVAL => {
                let person = at(&self.persons, p, "person")?;
                let mode = match self.walked(a)? {
                    Some(w) => {
                        // the egress walk ends
                        begin(out, t, b"travelled").s(b"person", person).s(b"mode", &w.mode)
                            .f1(b"distance", *at(w.egress, a, "leg")?).end();
                        &w.mode[..]
                    }
                    None => self.mode(a)?,
                };
                begin(out, t, b"arrival").s(b"person", person).s(b"legMode", mode)
                    .s(b"node", self.node(a + p + 1)?).end();
            }
            EV_ACCESS | EV_EGRESS => {
                // _walk_events
                let w = self.walks.as_ref().ok_or_else(|| "a walk without walks".to_string())?;
                let person = at(&self.persons, p, "person")?;
                let (mode, stage) = (self.mode(a)?, self.stage(a)?);
                let (node, arrival, then) = if kind == EV_ACCESS {
                    let node = self.node(a + p)?;
                    begin(out, t, b"travelled").s(b"person", person).s(b"mode", &w.mode)
                        .f1(b"distance", *at(w.access, a, "leg")?).end();
                    (node, &w.mode[..], mode)
                } else {
                    (self.node(a + p + 1)?, mode, &w.mode[..])
                };
                begin(out, t, b"arrival").s(b"person", person).s(b"legMode", arrival)
                    .s(b"node", node).end();
                begin(out, t, b"actstart").s(b"person", person).s(b"actType", stage)
                    .s(b"node", node).end();
                begin(out, t, b"actend").s(b"person", person).s(b"actType", stage)
                    .s(b"node", node).end();
                begin(out, t, b"departure").s(b"person", person).s(b"legMode", then)
                    .s(b"node", node).end();
            }
            EV_TELEPORT => {
                begin(out, t, b"travelled").s(b"person", at(&self.persons, p, "person")?)
                    .s(b"mode", self.mode(a)?).f1(b"distance", *at(self.distance, a, "leg")?)
                    .end();
            }
            EV_VEH_LINK_ENTER | EV_VEH_LINK_LEAVE => {
                let tr = self.transit()?;
                let k: &[u8] =
                    if kind == EV_VEH_LINK_ENTER { b"entered link" } else { b"left link" };
                begin(out, t, k).s(b"link", at(&self.links, a, "link")?)
                    .s(b"vehicle", at(&tr.vehicles, p, "trip")?).end();
            }
            EV_ENTER_VEH | EV_LEAVE_VEH => {
                let tr = self.transit()?;
                let k: &[u8] =
                    if kind == EV_ENTER_VEH { b"PersonEntersVehicle" } else { b"PersonLeavesVehicle" };
                begin(out, t, k).s(b"person", at(&self.persons, p, "person")?)
                    .s(b"vehicle", at(&tr.vehicles, a, "trip")?).end();
            }
            EV_WAITING => {
                let tr = self.transit()?;
                let person = at(&self.persons, p, "person")?;
                let stop = at(&tr.stops, *at(tr.rs_stop, a, "route stop")?, "stop")?;
                begin(out, t, b"waitingForPt").s(b"person", person).s(b"agent", person)
                    .s(b"atStop", stop).end();
            }
            EV_VEH_ARRIVE | EV_VEH_DEPART => {
                let tr = self.transit()?;
                let (k, scheduled): (&[u8], f64) = if kind == EV_VEH_ARRIVE {
                    (b"VehicleArrivesAtFacility", *at(tr.rs_arrival, a, "route stop")?)
                } else {
                    (b"VehicleDepartsAtFacility", *at(tr.rs_departure, a, "route stop")?)
                };
                let delay = t - (*at(tr.dep_time, p, "trip")? + scheduled);
                let stop = at(&tr.stops, *at(tr.rs_stop, a, "route stop")?, "stop")?;
                begin(out, t, k).s(b"vehicle", at(&tr.vehicles, p, "trip")?)
                    .s(b"facility", stop).f1(b"delay", delay).end();
            }
            EV_DRIVER_START => {
                let tr = self.transit()?;
                let vehicle = at(&tr.vehicles, p, "trip")?;
                let mut driver = b"pt_".to_vec();
                driver.extend_from_slice(vehicle);
                begin(out, t, b"TransitDriverStarts").s(b"driverId", &driver)
                    .s(b"vehicleId", vehicle).s(b"transitLineId", at(&tr.lines, p, "trip")?)
                    .s(b"transitRouteId", at(&tr.routes, p, "trip")?)
                    .s(b"departureId", at(&tr.departures, p, "trip")?).end();
            }
            _ => return Err(format!("event kind {kind}")),
        }
        Ok(())
    }

    fn chunk(&self, time: &[f64], code: &[i64], out: &mut Vec<u8>) -> R<()> {
        for (&t, &c) in time.iter().zip(code) {
            let kind = c >> KIND_SHIFT;
            let p = (c >> PERSON_SHIFT) & MASK;
            let a = c & MASK;
            self.event(t, kind, p, a, out)?;
        }
        Ok(())
    }
}

/// Bytes into one gzip member (`level > 0`) or as they are.
enum Sink {
    Plain(Vec<u8>),
    Gz(Box<GzEncoder<Vec<u8>>>),
}

impl Sink {
    fn new(level: u32) -> Self {
        if level > 0 {
            Sink::Gz(Box::new(GzEncoder::new(Vec::new(), Compression::new(level))))
        } else {
            Sink::Plain(Vec::new())
        }
    }

    fn put(&mut self, buf: &mut Vec<u8>) {
        match self {
            Sink::Plain(v) => v.append(buf),
            Sink::Gz(g) => {
                g.write_all(buf).unwrap();
                buf.clear();
            }
        }
    }

    fn finish(self) -> Vec<u8> {
        match self {
            Sink::Plain(v) => v,
            Sink::Gz(g) => g.finish().unwrap(),
        }
    }
}

/// One chunk's lines, in pieces of about 64 kB into the sink.
fn piece(tables: &Tables, time: &[f64], code: &[i64], level: u32) -> R<Vec<u8>> {
    let mut sink = Sink::new(level);
    let mut buf = Vec::with_capacity(1 << 17);
    for (t, c) in time.chunks(512).zip(code.chunks(512)) {
        tables.chunk(t, c, &mut buf)?;
        if buf.len() >= 1 << 16 {
            sink.put(&mut buf);
        }
    }
    sink.put(&mut buf);
    Ok(sink.finish())
}

/// The kernel's recorded events as `events_v1` lines (see the module doc):
/// gzip members (`level` 1-9) or plain text (`level` 0). The tables are the
/// writer's ids as Python's `str` gives them (escaped here) and the arrays
/// `_dispatch` reads; the transit ones are empty without transit, the walk
/// ones without walks (`walk_mode=None`).
#[pyfunction]
#[pyo3(signature = (
    ev_time, ev_code, persons, links, nodes, act_node, act_type, act_types, leg_mode, modes,
    distance, stuck_person, stuck_leg, stuck_link, last_time,
    walk_mode=None, walked=None, access_distance=None, egress_distance=None,
    vehicles=None, lines=None, routes=None, departures=None, stops=None,
    rs_stop=None, dep_time=None, rs_arrival=None, rs_departure=None,
    level=6, threads=1,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn format_events<'py>(
    py: Python<'py>,
    ev_time: PyReadonlyArray1<'py, f64>,
    ev_code: PyReadonlyArray1<'py, i64>,
    persons: Vec<String>,
    links: Vec<String>,
    nodes: Vec<String>,
    act_node: PyReadonlyArray1<'py, i64>,
    act_type: PyReadonlyArray1<'py, i64>,
    act_types: Vec<String>,
    leg_mode: PyReadonlyArray1<'py, i64>,
    modes: Vec<String>,
    distance: PyReadonlyArray1<'py, f64>,
    stuck_person: PyReadonlyArray1<'py, i64>,
    stuck_leg: PyReadonlyArray1<'py, i64>,
    stuck_link: PyReadonlyArray1<'py, i64>,
    last_time: f64,
    walk_mode: Option<String>,
    walked: Option<PyReadonlyArray1<'py, u8>>,
    access_distance: Option<PyReadonlyArray1<'py, f64>>,
    egress_distance: Option<PyReadonlyArray1<'py, f64>>,
    vehicles: Option<Vec<String>>,
    lines: Option<Vec<String>>,
    routes: Option<Vec<String>>,
    departures: Option<Vec<String>>,
    stops: Option<Vec<String>>,
    rs_stop: Option<PyReadonlyArray1<'py, i64>>,
    dep_time: Option<PyReadonlyArray1<'py, f64>>,
    rs_arrival: Option<PyReadonlyArray1<'py, f64>>,
    rs_departure: Option<PyReadonlyArray1<'py, f64>>,
    level: u32,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let fall_back = |e: String| PyErr::new::<FallBack, _>(e);
    let walks = match (&walk_mode, &walked, &access_distance, &egress_distance) {
        (Some(m), Some(w), Some(acc), Some(egr)) => Some(Walks {
            walked: w.as_slice()?,
            mode: escape(m),
            access: acc.as_slice()?,
            egress: egr.as_slice()?,
        }),
        (None, ..) => None,
        _ => return Err(fall_back("incomplete walks".into())),
    };
    let transit = match (vehicles, lines, routes, departures, stops,
                         &rs_stop, &dep_time, &rs_arrival, &rs_departure) {
        (Some(v), Some(l), Some(r), Some(d), Some(s), Some(rs), Some(dt), Some(ra), Some(rd)) => {
            Some(Transit {
                vehicles: escaped(v),
                lines: escaped(l),
                routes: escaped(r),
                departures: escaped(d),
                stops: escaped(s),
                rs_stop: rs.as_slice()?,
                dep_time: dt.as_slice()?,
                rs_arrival: ra.as_slice()?,
                rs_departure: rd.as_slice()?,
            })
        }
        (None, None, None, None, None, None, None, None, None) => None,
        _ => return Err(fall_back("incomplete transit tables".into())),
    };
    let stages = modes.iter().map(|m| escape(&format!("{m} interaction"))).collect();
    let tables = Tables {
        persons: escaped(persons),
        links: escaped(links),
        nodes: escaped(nodes),
        act_node: act_node.as_slice()?,
        act_type: act_type.as_slice()?,
        act_types: escaped(act_types),
        stages,
        leg_mode: leg_mode.as_slice()?,
        modes: escaped(modes),
        distance: distance.as_slice()?,
        walks,
        transit,
    };
    let (time, code) = (ev_time.as_slice()?, ev_code.as_slice()?);
    if time.len() != code.len() {
        return Err(fall_back("ev_time and ev_code differ in length".into()));
    }
    let (sp, sl, sk) = (stuck_person.as_slice()?, stuck_leg.as_slice()?, stuck_link.as_slice()?);
    let level = level.min(9);
    let result: R<Vec<u8>> = py.allow_threads(|| {
        let n_chunks = time.len().div_ceil(CHUNK);
        let parts: Mutex<Vec<Option<R<Vec<u8>>>>> = Mutex::new((0..n_chunks).map(|_| None).collect());
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, n_chunks.max(1)) {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n_chunks {
                        break;
                    }
                    let r = (i * CHUNK, ((i + 1) * CHUNK).min(time.len()));
                    let part = piece(&tables, &time[r.0..r.1], &code[r.0..r.1], level);
                    parts.lock().unwrap()[i] = Some(part);
                });
            }
        });
        // the stuck persons (in person order), at the time the run ended
        let mut tail = Vec::new();
        for ((&p, &leg), &link) in sp.iter().zip(sl).zip(sk) {
            let mut line = begin(&mut tail, last_time, b"stuckAndAbort")
                .s(b"person", at(&tables.persons, p, "person")?);
            if leg >= 0 {
                line = line.s(b"legMode", tables.mode(leg)?);
            }
            if link >= 0 {
                line = line.s(b"link", at(&tables.links, link, "link")?);
            }
            line.end();
        }
        let mut out = Vec::new();
        for part in parts.into_inner().unwrap() {
            out.extend_from_slice(&part.expect("every chunk formatted")?);
        }
        if !tail.is_empty() {
            let mut sink = Sink::new(level);
            sink.put(&mut tail);
            out.extend_from_slice(&sink.finish());
        }
        Ok(out)
    });
    let out = result.map_err(fall_back)?;
    Ok(PyBytes::new(py, &out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repr(x: f64) -> String {
        let mut v = Vec::new();
        py_repr(x, &mut v);
        String::from_utf8(v).unwrap()
    }

    fn f1(x: f64) -> String {
        let mut v = Vec::new();
        fixed1(x, &mut v);
        String::from_utf8(v).unwrap()
    }

    #[test]
    fn floats_as_python() {
        assert_eq!(repr(21600.0), "21600.0");
        assert_eq!(repr(0.0), "0.0");
        assert_eq!(repr(-0.0), "-0.0");
        assert_eq!(repr(3.5), "3.5");
        assert_eq!(repr(0.1), "0.1");
        assert_eq!(repr(0.0001), "0.0001");
        assert_eq!(repr(0.00001), "1e-05");
        assert_eq!(repr(1.5e-7), "1.5e-07");
        assert_eq!(repr(1e16), "1e+16");
        assert_eq!(repr(1.2345e300), "1.2345e+300");
        assert_eq!(repr(1e15 + 0.5), "1000000000000000.5");
        assert_eq!(repr(f64::INFINITY), "inf");
        assert_eq!(f1(0.25), "0.2");
        assert_eq!(f1(0.35), "0.3"); // 0.34999... in binary
        assert_eq!(f1(2.5), "2.5");
        assert_eq!(f1(-0.04), "-0.0");
        assert_eq!(f1(1234.56), "1234.6");
    }

    #[test]
    fn escapes() {
        assert_eq!(escape("a&b\"<>"), b"a&amp;b&quot;&lt;&gt;".to_vec());
    }
}
