//! Compiled kernel for mobslim's `HermesSim`.
//!
//! A line-for-line port of `run_kernel` in `src/mobslim/mobsim/hermes.py`
//! (the reference, with the model documented there). Both must give
//! identical results; `tests/test_hermes.py` checks that they do.
//!
//! Time is whole seconds. The agenda is a vector of per-second buckets
//! (dense up to `DENSE_LIMIT`, then a `BTreeMap` for far-future entries such
//! as long stuck deadlines). Entries in a bucket run in push order, and
//! entries pushed for the current second are appended to the bucket being
//! drained. "Late" entries (transit stop departures) run after every other
//! entry of their second.
//!
//! Vehicles `0 .. n_plans` are the persons; `n_plans + d` is transit trip `d`.
//!
//! The kernel is compiled once per combination of three choices, each an
//! enum at run time and a type parameter of `Sim<L, S, T>` (see `dynamics`):
//! - link dynamics (`LinkDynamics`; `FifoLinks`, `PassingLinks`): FIFO
//!   links keep their queue as an intrusive list through the vehicles;
//!   passing links (MATSim's PassingQ) as a binary heap per link, by
//!   earliest exit;
//! - speed limits (`SpeedLimits`; `LinkSpeedLimits`, `VehicleSpeedLimits`):
//!   whether some leg's vehicle is slower than some link's free speed, so
//!   that free-speed times depend on its speed class;
//! - traffic dynamics (`TrafficDynamics`; `QueueTraffic`,
//!   `KinematicWaveTraffic`), whose type is also each link's state for
//!   them, in the same 128 bytes as the rest of the link's state.
//!
//! A FIFO queue run without speed caps compiles none of the heap code,
//! class lookups or holes, and its links stay one cache line.

use std::cmp::Reverse;
use std::marker::PhantomData;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

#[path = "../../shared/dynamics.rs"]
mod dynamics;
use dynamics::{FifoLinks, LinkDynamics, Links, PassingLinks, TrafficDynamics};

#[path = "../../shared/traversal_sums.rs"]
mod traversal_sums;
use traversal_sums::{SparseSums, TraversalSums};

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};

const EPS: f64 = 1e-9;
const NONE: i64 = i64::MIN;
const DENSE_LIMIT: i64 = 1 << 21; // ~24 days of one-second buckets

// recorded event kinds (bit `1 << kind` of the event mask)
const EV_ACT_START: u32 = 0;
const EV_ACT_END: u32 = 1;
const EV_DEPARTURE: u32 = 2;
const EV_ARRIVAL: u32 = 3;
const EV_LINK_ENTER: u32 = 4;
const EV_LINK_LEAVE: u32 = 5;
const EV_TELEPORT: u32 = 6;
const EV_DRIVER_START: u32 = 8;
const EV_VEH_ARRIVE: u32 = 9;
const EV_VEH_DEPART: u32 = 10;
const EV_WAITING: u32 = 11;
const EV_ENTER_VEH: u32 = 12;
const EV_LEAVE_VEH: u32 = 13;
const EV_VEH_LINK_ENTER: u32 = 14;
const EV_VEH_LINK_LEAVE: u32 = 15;
// walks to and from the network (ref: the leg): the access walk ends; the
// vehicle's leg ends and the egress walk starts
const EV_ACCESS: u32 = 16;
const EV_EGRESS: u32 = 17;
const N_EVENT_KINDS: usize = 18;
// packed event code: kind << 58 | person << 29 | ref
const KIND_SHIFT: u32 = 58;
const PERSON_SHIFT: u32 = 29;

// agenda entries: kind << 56 | token << 32 | index
const ACT_END: u64 = 0;
const TRY_LEAVE: u64 = 1;
const FORCE_LEAVE: u64 = 2;
const TRY_DEPART: u64 = 3;
const FORCE_DEPART: u64 = 4;
const TELEPORT_ARRIVE: u64 = 5;
const TRIP_START: u64 = 6;
const STOP_ARRIVE: u64 = 7;
const STOP_DEPART: u64 = 8;
const DOOR_OPEN: u64 = 9;
const ALIGHT_DONE: u64 = 10;
const BOARD_DONE: u64 = 11;
const DOOR_CLOSE: u64 = 12;
const PAX_AT_STOP: u64 = 13;
const PAX_ARRIVE: u64 = 14;
const ACT_START: u64 = 15;
const ACCESS_DONE: u64 = 16;
const EGRESS_DONE: u64 = 17;
const KW_WAKE: u64 = 18; // kinematic waves: wake a link's waiters
const TOKEN_MASK: u64 = (1 << 24) - 1;

// doors of a trip in network mode
const OPENING: u8 = 1;
const OPEN: u8 = 2;
const CLOSING: u8 = 3;
const CLOSED: u8 = 4;

// waiter tokens: links have the top bit set
const LINK_TOKEN: u64 = 1 << 63;
const END: u32 = u32::MAX; // queue entry: the link is the vehicle's last
const NIL: u32 = u32::MAX; // no vehicle

#[inline]
fn ceil_step(t: f64) -> i64 {
    (t - EPS).ceil() as i64
}

#[inline]
fn entry(kind: u64, token: u64, index: usize) -> u64 {
    (kind << 56) | ((token & TOKEN_MASK) << 32) | index as u64
}

struct Inputs {
    free_steps: Vec<i64>,
    headway: Vec<f64>,
    storage: Vec<f64>,
    act_offsets: Vec<i64>,
    act_end_time: Vec<f64>,
    act_duration: Vec<f64>,
    leg_network: Vec<u8>,
    leg_teleport_steps: Vec<i64>,
    route_offsets: Vec<i64>,
    route_links: Vec<u32>, // the plans' route links, then (network mode) the trips'
    n_plan_links: usize,
    stuck_time: f64,
    end_time: f64,
    event_mask: i64,
    // transit
    network_vehicles: bool,
    leg_transit: Vec<u8>,
    ride_offsets: Vec<i64>,
    ride_board: Vec<i64>,
    ride_alight: Vec<i64>,
    walk_before_steps: Vec<i64>,
    walk_after_steps: Vec<i64>,
    rs_stop: Vec<i64>,
    rs_link_pos: Vec<i64>,
    rs_await: Vec<u8>,
    stop_blocking: Vec<u8>,
    trip_k0: Vec<i64>,
    trip_k1: Vec<i64>,
    trip_start_step: Vec<i64>,
    trip_stop_offsets: Vec<i64>,
    trip_stop_arr_step: Vec<i64>,
    trip_stop_dep_step: Vec<i64>,
    trip_link_offsets: Vec<i64>,
    trip_link_steps: Vec<i64>,
    trip_capacity: Vec<f64>,
    trip_access_steps: Vec<i64>,
    trip_egress_steps: Vec<i64>,
    trip_parallel: Vec<u8>,
    door_open_steps: i64,
    door_close_steps: i64,
    trip_network: Vec<u8>, // per trip: 1 on the network, 0 on the timetable
    rs_network: Vec<u8>,   // per route stop: its route's trips' mode
    // per vehicle: the persons' weights (1 by default: their places in a
    // transit vehicle, and a multiple of their vehicles' PCE), then the
    // trips' PCE
    v_pce: Vec<f64>,
    // per leg: its vehicle's PCE and speed class; per class and link, the
    // free-speed time (`n_links` per class; class 0's is `free_steps`)
    leg_pce: Vec<f64>,
    leg_class: Vec<u32>,
    class_free: Vec<i32>,
    // per leg: the walks to and from the network in whole seconds (-1:
    // none); empty without walks
    leg_access: Vec<i64>,
    leg_egress: Vec<i64>,
    // 1: a vehicle leaves a link one second later if it crosses a junction
    // after it, and an activity starts one second after the arrival
    junction_delay: i64,
    // traversal sums: slots of `traversal_slot` s, each slot's bin (empty:
    // no sums; see traversal_sums.rs)
    traversal_slot_bin: Vec<u32>,
    traversal_slot: f64,
    // record the persons' link entry times (else only the trips')
    link_times: bool,
    // kinematic waves (empty without): per link, the hole time in whole
    // seconds and the inflow headway (s/PCE)
    hole_steps: Vec<i64>,
    inflow_headway: Vec<f64>,
}

#[derive(Default)]
struct Outputs {
    act_start: Vec<f64>,
    act_end: Vec<f64>,
    dep: Vec<f64>,
    arr: Vec<f64>,
    // link entries from route position `enter_base` on (0, or with
    // `link_times` off, the trips' only); whole seconds: exact to 194 days
    enter: Vec<f32>,
    leg_entered: Vec<i32>, // links entered per leg
    stuck: Vec<bool>,
    ev_time: Vec<f64>,
    ev_code: Vec<i64>,
    stuck_leg: Vec<i64>,
    stuck_link: Vec<i64>,
    last_time: f64,
    ride_wait: Vec<f64>,
    ride_board: Vec<f64>,
    ride_alight: Vec<f64>,
    ride_trip: Vec<i64>,
    stop_arr: Vec<f64>,
    stop_dep: Vec<f64>,
    sums: Option<SparseSums>, // the persons' link traversals, if asked for
}

/// A link's state and parameters that a vehicle move reads or writes, packed
/// into one cache line: the kernel is bound by memory latency, not compute.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct LinkHot<T> {
    occ: f64,     // storage in use (PCE; kinematic waves: PCE ever entered, see `KinematicWaveTraffic::rel`)
    nft: f64,     // next free flow slot (unrounded)
    headway: f64, // seconds per PCE
    storage: f64,
    blocked: i64, // since when the head is blocked downstream, or NONE
    pending: i64, // the time of the live TRY_LEAVE wake-up, or NONE
    waiting: i32, // the downstream link the head waits for, or -1
    free: i32,    // free-speed time in whole seconds
    nwait: u32,   // tokens in `l_waiters` (checked without touching the deque)
    head: u32,    // first vehicle in the queue, or NIL
    traffic: T,   // the traffic dynamics' state (`Traffic`)
}

/// What bounds a vehicle's free-speed time on a link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SpeedLimits {
    /// The link's free speed alone: no leg's vehicle is slower than any
    /// link's free speed.
    Links,
    /// The lower of the link's free speed and the vehicle's maximum speed
    /// (the leg's speed class).
    LinksAndVehicles,
}

/// The kernel's speed limits, as a type: `LinkSpeedLimits` or
/// `VehicleSpeedLimits` (see `dynamics` for why types).
trait Speeds {
    const LIMITS: SpeedLimits;
}

/// Free-speed times are the links' own: no speed-class lookups.
struct LinkSpeedLimits;

/// Free-speed times depend on each leg's vehicle's speed class.
struct VehicleSpeedLimits;

impl Speeds for LinkSpeedLimits {
    const LIMITS: SpeedLimits = SpeedLimits::Links;
}

impl Speeds for VehicleSpeedLimits {
    const LIMITS: SpeedLimits = SpeedLimits::LinksAndVehicles;
}

/// The kernel's traffic dynamics, as a type that is also each link's state
/// for them: `QueueTraffic` (none) or `KinematicWaveTraffic`.
trait Traffic: Copy {
    const DYNAMICS: TrafficDynamics;
    fn new(l: usize, inp: &Inputs) -> Self;
    /// The kinematic-wave state (called only with kinematic waves).
    fn waves(&mut self) -> &mut KinematicWaveTraffic;
}

/// Queue dynamics: a link needs no state for them, so its state stays one
/// cache line.
#[derive(Clone, Copy)]
struct QueueTraffic;

impl Traffic for QueueTraffic {
    const DYNAMICS: TrafficDynamics = TrafficDynamics::Queue;
    #[inline]
    fn new(_: usize, _: &Inputs) -> Self {
        QueueTraffic
    }
    #[inline]
    fn waves(&mut self) -> &mut KinematicWaveTraffic {
        unreachable!("queue links have no kinematic-wave state")
    }
}

/// A link's kinematic-wave state: the inflow zero time (see `Inflow` in
/// `_common.py`), the scheduled wake-up of its waiters, and its ring of
/// holes on their way upstream (arrival second, PCE) in `Sim::holes`,
/// oldest first (a link's hole time is fixed, so they arrive in order).
///
/// Storage in use is `occ - rel`: the PCE ever entered less the PCE of the
/// holes released. Both sums only grow, so a test `occ - rel < storage` that
/// passes with some arrived holes not yet released passes with all of them:
/// holes are released only when a link looks full (or its ring is), and the
/// result is the same as releasing each the second it arrives.
#[derive(Clone, Copy)]
#[repr(C)]
struct KinematicWaveTraffic {
    rel: f64,      // PCE of the holes released
    next_rel: i64, // arrival of the oldest hole not released, or i64::MAX
    izero: f64,
    ih: f64,   // inflow headway (s/PCE)
    wake: i64, // the live KW_WAKE time, or NONE
    hole: i32, // hole time in whole seconds
    cap: u32,  // ring capacity (a power of two; 0: no ring yet)
    off: u32,  // ring start in `Sim::holes`
    head: u32, // oldest hole's place in the ring
    len: u32,  // holes in the ring
}

impl Traffic for KinematicWaveTraffic {
    const DYNAMICS: TrafficDynamics = TrafficDynamics::KinematicWaves;
    fn new(l: usize, inp: &Inputs) -> Self {
        KinematicWaveTraffic {
            rel: 0.0,
            next_rel: i64::MAX,
            izero: f64::NEG_INFINITY,
            ih: inp.inflow_headway[l],
            wake: NONE,
            hole: inp.hole_steps[l] as i32,
            cap: 0,
            off: 0,
            head: 0,
            len: 0,
        }
    }
    #[inline]
    fn waves(&mut self) -> &mut KinematicWaveTraffic {
        self
    }
}

/// A vehicle's route position, current link, PCE and speed class, packed
/// together.
#[derive(Clone, Copy)]
#[repr(C)]
struct VehHot {
    rpos: usize, // position in `route_links` of its current link
    rend: usize, // end of its route in `route_links`
    link: i32,   // current link, or -1
    cls: u32,    // speed class of the current leg's vehicle (0: the links' free speeds)
    pce: f64,
    // its entry in its link's queue (a vehicle is in at most one)
    qnext: u32,     // the vehicle behind it, or NIL
    qnx: u32,       // its next link, or END
    qearliest: i64, // its earliest exit
}

/// The simulation, compiled for one combination of link dynamics (`L`),
/// speed limits (`S`) and traffic dynamics (`T`).
struct Sim<'a, L: Links, S: Speeds, T: Traffic> {
    lk: Vec<LinkHot<T>>,
    // kinematic waves: the links' rings of holes (arrival second, PCE), each
    // allocated at its link's first hole and moved to the end when it grows
    holes: Vec<(i64, f64)>,
    // passing links: per link, (earliest exit, entry order, vehicle), least
    // first; the head is also in `lk` (FIFO links: empty)
    l_heap: Vec<BinaryHeap<Reverse<(i64, u64, u32)>>>,
    qseq: u64,
    sums: TraversalSums,
    enter_base: usize,
    vh: Vec<VehHot>,
    inp: &'a Inputs,
    out: Outputs,
    rec: [bool; N_EVENT_KINDS],
    finite_stuck: bool,
    now: i64,
    n_plans: usize,
    // agenda
    dense: Vec<Vec<u64>>,
    dense_pending: usize,
    cursor: usize,
    overflow: BTreeMap<i64, Vec<u64>>,
    late: BTreeMap<i64, Vec<u64>>,
    cur: Vec<u64>,
    cur_late: Vec<u64>,
    pool: Vec<Vec<u64>>, // drained bucket vectors, reused to avoid reallocating
    // persons
    a_act: Vec<usize>,
    a_last: Vec<usize>,
    a_leg: Vec<i64>,
    a_done: Vec<bool>,
    // per person: walking from the network (its vehicle's route done)
    a_egress: Vec<bool>,
    // some leg's vehicle is not of PCE 1 (else a person's PCE stays their
    // weight, and departures read no per-leg vehicle)
    leg_pces: bool,
    a_ride: Vec<usize>,
    a_ride_end: Vec<usize>,
    // vehicles (persons, then trips)
    a_blocked: Vec<i64>,
    a_waiting: Vec<i64>,
    // links
    l_tail: Vec<u32>, // last vehicle in each link's queue (the head is in `lk`)
    l_waiters: Vec<VecDeque<u64>>,
    l_departing: Vec<VecDeque<usize>>, // vehicles blocked departing onto the link, FIFO
    // rides
    waiting: Vec<VecDeque<u32>>,
    at_stop: Vec<Vec<u32>>,
    // trips
    tr_rstart: Vec<usize>,
    tr_next: Vec<usize>,
    tr_onboard: Vec<Vec<u32>>,
    tr_load: Vec<f64>, // the onboard passengers' weights
    tr_visit: Vec<i64>,
    tr_state: Vec<u8>,
    tr_token: Vec<u64>,
    tr_alight_q: Vec<VecDeque<u32>>,
    tr_alight_busy: Vec<bool>,
    tr_board_busy: Vec<bool>,
    tr_boarding: Vec<i64>,
    tr_pulled: Vec<bool>,
    choice: PhantomData<(L, S)>,
}

impl<'a, L: Links, S: Speeds, T: Traffic> Sim<'a, L, S, T> {
    fn new(inp: &'a Inputs) -> Self {
        let n_plans = inp.act_offsets.len() - 1;
        let n_links = inp.free_steps.len();
        let n_acts = inp.act_end_time.len();
        let n_legs = inp.leg_network.len();
        let enter_base = if inp.link_times { 0 } else { inp.n_plan_links };
        let n_trips = inp.trip_k0.len();
        let n_veh = n_plans + n_trips;
        let n_rides = inp.ride_board.len();
        let n_rs = inp.rs_stop.len();
        let n_trip_stops = *inp.trip_stop_offsets.last().unwrap_or(&0) as usize;
        let nan = f64::NAN;
        let mut rec = [false; N_EVENT_KINDS];
        for (k, r) in rec.iter_mut().enumerate() {
            *r = inp.event_mask & (1 << k) != 0;
        }
        // reserve the most events each wanted person kind can produce
        let n_links_entered = inp.n_plan_links;
        let bound = [n_acts, n_acts, n_legs, n_legs, n_links_entered, n_links_entered, n_legs];
        let n_events: usize = bound.iter().zip(rec.iter()).filter(|(_, &r)| r).map(|(b, _)| b).sum();
        let tr_rstart = if inp.network_vehicles {
            inp.trip_link_offsets[..n_trips].iter().map(|&o| inp.n_plan_links + o as usize).collect()
        } else {
            vec![0; n_trips]
        };
        Sim {
            lk: (0..n_links)
                .map(|l| LinkHot {
                    occ: 0.0,
                    nft: 0.0,
                    headway: inp.headway[l],
                    storage: inp.storage[l],
                    blocked: NONE,
                    pending: NONE,
                    waiting: -1,
                    free: inp.free_steps[l] as i32,
                    nwait: 0,
                    head: NIL,
                    traffic: T::new(l, inp),
                })
                .collect(),
            holes: Vec::new(),
            l_heap: match L::DYNAMICS {
                LinkDynamics::Fifo => Vec::new(),
                LinkDynamics::Passing => (0..n_links).map(|_| BinaryHeap::new()).collect(),
            },
            qseq: 0,
            sums: TraversalSums::new(n_links, inp.traversal_slot_bin.clone(), inp.traversal_slot, None),
            enter_base,
            vh: (0..n_veh)
                .map(|v| VehHot { rpos: 0, rend: 0, link: -1, cls: 0, pce: inp.v_pce[v], qnext: NIL, qnx: END, qearliest: 0 })
                .collect(),
            inp,
            out: Outputs {
                act_start: vec![nan; n_acts],
                act_end: vec![nan; n_acts],
                dep: vec![nan; n_legs],
                arr: vec![nan; n_legs],
                enter: vec![f32::NAN; inp.route_links.len() - enter_base],
                stuck: vec![false; n_plans],
                ev_time: Vec::with_capacity(n_events),
                ev_code: Vec::with_capacity(n_events),
                ride_wait: vec![nan; n_rides],
                ride_board: vec![nan; n_rides],
                ride_alight: vec![nan; n_rides],
                ride_trip: vec![-1; n_rides],
                stop_arr: vec![nan; n_trip_stops],
                stop_dep: vec![nan; n_trip_stops],
                ..Default::default()
            },
            rec,
            finite_stuck: inp.stuck_time.is_finite(),
            now: 0,
            n_plans,
            dense: Vec::new(),
            dense_pending: 0,
            cursor: 0,
            overflow: BTreeMap::new(),
            late: BTreeMap::new(),
            cur: Vec::new(),
            cur_late: Vec::new(),
            pool: Vec::new(),
            a_act: inp.act_offsets[..n_plans].iter().map(|&o| o as usize).collect(),
            a_last: inp.act_offsets[1..].iter().map(|&o| o as usize - 1).collect(),
            a_leg: vec![-1; n_plans],
            a_done: vec![false; n_plans],
            a_egress: vec![false; if inp.leg_egress.is_empty() { 0 } else { n_plans }],
            leg_pces: inp.leg_pce.iter().any(|&x| x != 1.0),
            a_ride: vec![0; n_plans],
            a_ride_end: vec![0; n_plans],
            a_blocked: vec![NONE; n_veh],
            a_waiting: vec![-1; n_veh],
            l_tail: vec![NIL; n_links],
            l_waiters: (0..n_links).map(|_| VecDeque::new()).collect(),
            l_departing: (0..n_links).map(|_| VecDeque::new()).collect(),
            waiting: (0..n_rs).map(|_| VecDeque::new()).collect(),
            at_stop: (0..n_rs).map(|_| Vec::new()).collect(),
            tr_rstart,
            tr_next: inp.trip_k0.iter().map(|&k| k as usize).collect(),
            tr_onboard: (0..n_trips).map(|_| Vec::new()).collect(),
            tr_load: vec![0.0; n_trips],
            tr_visit: vec![-1; n_trips],
            tr_state: vec![0; n_trips],
            tr_token: vec![0; n_trips],
            tr_alight_q: (0..n_trips).map(|_| VecDeque::new()).collect(),
            tr_alight_busy: vec![false; n_trips],
            tr_board_busy: vec![false; n_trips],
            tr_boarding: vec![-1; n_trips],
            tr_pulled: vec![false; n_trips],
            choice: PhantomData,
        }
    }

    #[inline]
    fn record(&mut self, kind: u32, p: usize, r: usize) {
        self.out.ev_time.push(self.now as f64);
        self.out
            .ev_code
            .push(((kind as i64) << KIND_SHIFT) | ((p as i64) << PERSON_SHIFT) | r as i64);
    }

    // -- agenda -------------------------------------------------------------
    #[inline]
    fn schedule(&mut self, t: i64, kind: u64, index: usize) {
        self.push(t, entry(kind, 0, index));
    }

    fn push(&mut self, t: i64, e: u64) {
        debug_assert!(t >= self.now, "scheduled in the past: {t} < {}", self.now);
        if t == self.now {
            self.cur.push(e); // appended to the bucket being drained
        } else if t < DENSE_LIMIT {
            let i = t as usize;
            if i >= self.dense.len() {
                self.dense.resize_with(i + 1, Vec::new);
            }
            let bucket = &mut self.dense[i];
            if bucket.capacity() == 0 {
                if let Some(v) = self.pool.pop() {
                    *bucket = v;
                }
            }
            bucket.push(e);
            self.dense_pending += 1;
        } else {
            self.overflow.entry(t).or_default().push(e);
        }
    }

    /// Like `schedule`, but after every ordinary entry of second `t`.
    fn schedule_late(&mut self, t: i64, kind: u64, token: u64, index: usize) {
        let e = entry(kind, token, index);
        if t == self.now {
            self.cur_late.push(e);
        } else {
            self.late.entry(t).or_default().push(e);
        }
    }

    fn next_time(&mut self) -> Option<i64> {
        let normal = if self.dense_pending > 0 {
            while self.dense[self.cursor].is_empty() {
                self.cursor += 1;
            }
            Some(self.cursor as i64)
        } else {
            self.overflow.keys().next().copied()
        };
        match (normal, self.late.keys().next().copied()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn take_bucket(&mut self, t: i64) -> Vec<u64> {
        if t < DENSE_LIMIT {
            match self.dense.get_mut(t as usize) {
                Some(b) => {
                    let b = std::mem::take(b);
                    self.dense_pending -= b.len();
                    b
                }
                None => self.pool.pop().unwrap_or_default(),
            }
        } else {
            self.overflow.remove(&t).unwrap_or_default()
        }
    }

    fn dispatch(&mut self, e: u64) {
        let index = (e & 0xFFFF_FFFF) as usize;
        let token = (e >> 32) & TOKEN_MASK;
        match e >> 56 {
            ACT_END => self.end_activity(index),
            TRY_LEAVE => self.try_leave_event(index),
            FORCE_LEAVE => self.force_leave(index),
            TRY_DEPART => self.try_depart_event(index),
            FORCE_DEPART => self.force_depart(index),
            TELEPORT_ARRIVE => self.teleport_arrive(index),
            TRIP_START => self.trip_start(index),
            STOP_ARRIVE => self.sched_arrive(index),
            STOP_DEPART => self.stop_depart(index, token),
            DOOR_OPEN => self.door_open(index, token),
            ALIGHT_DONE => self.alight_done(index),
            BOARD_DONE => self.board_done(index),
            DOOR_CLOSE => self.door_close(index),
            PAX_AT_STOP => self.pax_at_stop(index),
            PAX_ARRIVE => self.arrive(index),
            ACT_START => self.start_activity(index),
            ACCESS_DONE => self.access_done(index),
            EGRESS_DONE => {
                self.a_egress[index] = false;
                self.arrive(index)
            }
            KW_WAKE => self.kw_wake(index),
            _ => unreachable!(),
        }
    }

    fn planned_end(&self, a: usize, start: i64) -> Option<i64> {
        let e = self.inp.act_end_time[a];
        if !e.is_nan() {
            return Some(if (start as f64) > e { start } else { ceil_step(e) });
        }
        let d = self.inp.act_duration[a];
        if !d.is_nan() {
            return Some(ceil_step(start as f64 + d).max(start));
        }
        None
    }

    // -- activities and legs ------------------------------------------------
    fn end_activity(&mut self, p: usize) {
        let now = self.now as f64;
        let a = self.a_act[p];
        self.out.act_end[a] = now;
        if self.rec[EV_ACT_END as usize] {
            self.record(EV_ACT_END, p, a);
        }
        let leg = a - p;
        self.a_leg[p] = leg as i64;
        self.out.dep[leg] = now;
        if self.rec[EV_DEPARTURE as usize] {
            self.record(EV_DEPARTURE, p, leg);
        }
        if !self.inp.leg_access.is_empty() && self.inp.leg_access[leg] >= 0 {
            // walks to the network first
            let t = self.now + self.inp.leg_access[leg];
            self.schedule(t, ACCESS_DONE, p);
            return;
        }
        self.start_leg(p, leg);
    }

    fn access_done(&mut self, p: usize) {
        let leg = self.a_leg[p] as usize;
        if self.rec[EV_ACCESS as usize] {
            self.record(EV_ACCESS, p, leg);
        }
        self.start_leg(p, leg);
    }

    /// The leg proper: drive, ride pt or teleport.
    fn start_leg(&mut self, p: usize, leg: usize) {
        if self.inp.leg_network[leg] != 0 {
            if self.leg_pces {
                self.vh[p].pce = self.inp.leg_pce[leg] * self.inp.v_pce[p];
            }
            if S::LIMITS == SpeedLimits::LinksAndVehicles {
                self.vh[p].cls = self.inp.leg_class[leg];
            }
            let r0 = self.inp.route_offsets[leg] as usize;
            let r1 = self.inp.route_offsets[leg + 1] as usize;
            if r0 == r1 {
                self.leg_done(p);
                return;
            }
            self.vh[p].rpos = r0;
            self.vh[p].rend = r1;
            self.try_depart(p, false);
        } else if self.inp.leg_transit[leg] != 0 {
            self.pt_depart(p);
        } else {
            let t = self.now + self.inp.leg_teleport_steps[leg];
            self.schedule(t, TELEPORT_ARRIVE, p);
        }
    }

    /// The vehicle's leg (or a teleport) ends: arrive, or walk from the
    /// network first.
    fn leg_done(&mut self, p: usize) {
        let leg = self.a_leg[p] as usize;
        if !self.inp.leg_egress.is_empty() && self.inp.leg_egress[leg] >= 0 {
            if self.rec[EV_EGRESS as usize] {
                self.record(EV_EGRESS, p, leg);
            }
            self.a_egress[p] = true;
            let t = self.now + self.inp.leg_egress[leg];
            self.schedule(t, EGRESS_DONE, p);
            return;
        }
        self.arrive(p);
    }

    fn teleport_arrive(&mut self, p: usize) {
        if self.rec[EV_TELEPORT as usize] {
            self.record(EV_TELEPORT, p, self.a_leg[p] as usize);
        }
        self.leg_done(p);
    }

    fn arrive(&mut self, p: usize) {
        let now = self.now as f64;
        let leg = self.a_leg[p] as usize;
        self.out.arr[leg] = now;
        if self.rec[EV_ARRIVAL as usize] {
            self.record(EV_ARRIVAL, p, leg);
        }
        self.a_leg[p] = -1;
        if self.inp.junction_delay != 0 {
            // the activity starts one second later
            self.schedule(self.now + 1, ACT_START, p);
        } else {
            self.start_activity(p);
        }
    }

    fn start_activity(&mut self, p: usize) {
        let now = self.now as f64;
        let a = self.a_act[p] + 1;
        self.a_act[p] = a;
        self.out.act_start[a] = now;
        if self.rec[EV_ACT_START as usize] {
            self.record(EV_ACT_START, p, a);
        }
        if a == self.a_last[p] {
            self.a_done[p] = true;
            return;
        }
        if let Some(t) = self.planned_end(a, self.now) {
            self.schedule(t, ACT_END, p);
        }
    }

    // -- departing onto the first link --------------------------------------
    fn try_depart_event(&mut self, v: usize) {
        if self.a_blocked[v] != NONE {
            self.try_depart(v, false);
        }
    }

    fn force_depart(&mut self, v: usize) {
        let since = self.a_blocked[v];
        if since != NONE && self.now >= ceil_step(since as f64 + self.inp.stuck_time) {
            self.try_depart(v, true);
        }
    }

    fn try_depart(&mut self, v: usize, force: bool) {
        let link = self.inp.route_links[self.vh[v].rpos] as usize;
        // others are waiting to depart here (MATSim's waiting list): queue behind
        if let Some(&front) = self.l_departing[link].front() {
            if front != v {
                self.l_departing[link].push_back(v);
                return;
            }
        }
        if force || self.has_space(link) {
            self.a_blocked[v] = NONE;
            self.a_waiting[v] = -1;
            let was_front = self.l_departing[link].pop_front().is_some();
            self.enter_link(v, link);
            if was_front {
                if let Some(&next) = self.l_departing[link].front() {
                    self.try_depart(next, false); // the next in line tries now
                }
            }
            return;
        }
        if self.l_departing[link].is_empty() {
            self.l_departing[link].push_back(v);
        }
        let was_blocked = self.a_blocked[v] != NONE;
        if !was_blocked {
            self.a_blocked[v] = self.now;
            if self.finite_stuck {
                let t = ceil_step(self.now as f64 + self.inp.stuck_time);
                self.schedule(t, FORCE_DEPART, v);
            }
        }
        if self.a_waiting[v] != link as i64 {
            self.a_waiting[v] = link as i64;
            let token = v as u64;
            if was_blocked {
                self.l_waiters[link].push_front(token);
                self.lk[link].nwait += 1;
            } else {
                self.l_waiters[link].push_back(token);
                self.lk[link].nwait += 1;
            }
            if T::DYNAMICS == TrafficDynamics::KinematicWaves {
                self.kw_arm(link);
            }
        }
    }

    // -- links --------------------------------------------------------------
    /// Append vehicle `v` to `link`'s queue (passing: by its earliest exit);
    /// true if it is now the head.
    #[inline]
    fn q_push_back(&mut self, link: usize, v: usize, nx: u32, earliest: i64) -> bool {
        let vh = &mut self.vh[v];
        vh.qnext = NIL;
        vh.qnx = nx;
        vh.qearliest = earliest;
        match L::DYNAMICS {
            LinkDynamics::Fifo => {
                let tail = self.l_tail[link];
                self.l_tail[link] = v as u32;
                if tail == NIL {
                    self.lk[link].head = v as u32;
                    true
                } else {
                    self.vh[tail as usize].qnext = v as u32;
                    false
                }
            }
            LinkDynamics::Passing => {
                self.qseq += 1;
                let heap = &mut self.l_heap[link];
                heap.push(Reverse((earliest, self.qseq, v as u32)));
                let head = heap.peek().expect("just pushed").0 .2;
                let is_new = head == v as u32;
                if is_new {
                    self.lk[link].head = head;
                }
                is_new
            }
        }
    }

    /// Put vehicle `v` at the head of `link`'s queue (passing too, whatever
    /// its earliest exit).
    fn q_push_front(&mut self, link: usize, v: usize, nx: u32, earliest: i64) {
        let head = self.lk[link].head;
        let vh = &mut self.vh[v];
        vh.qnext = head;
        vh.qnx = nx;
        vh.qearliest = earliest;
        self.lk[link].head = v as u32;
        match L::DYNAMICS {
            LinkDynamics::Fifo => {
                if head == NIL {
                    self.l_tail[link] = v as u32;
                }
            }
            LinkDynamics::Passing => {
                self.qseq += 1;
                self.l_heap[link].push(Reverse((i64::MIN, u64::MAX - self.qseq, v as u32)));
            }
        }
    }

    /// Remove and return the head of `link`'s (non-empty) queue.
    #[inline]
    fn q_pop_front(&mut self, link: usize) -> usize {
        match L::DYNAMICS {
            LinkDynamics::Fifo => {
                let v = self.lk[link].head as usize;
                let next = self.vh[v].qnext;
                self.lk[link].head = next;
                if next == NIL {
                    self.l_tail[link] = NIL;
                }
                v
            }
            LinkDynamics::Passing => {
                let heap = &mut self.l_heap[link];
                let v = heap.pop().expect("a queued vehicle").0 .2 as usize;
                self.lk[link].head = heap.peek().map_or(NIL, |e| e.0 .2);
                v
            }
        }
    }

    /// The link after vehicle `v`'s current one, or END. Read when the vehicle
    /// enters a link, while that part of the route is in cache, and kept in
    /// its queue entry for `try_leave`.
    #[inline]
    fn next_of(&self, v: usize) -> u32 {
        let r = self.vh[v].rpos + 1;
        if r < self.vh[v].rend { self.inp.route_links[r] } else { END }
    }

    fn enter_link(&mut self, v: usize, link: usize) {
        let rpos = self.vh[v].rpos;
        if rpos >= self.enter_base {
            self.out.enter[rpos - self.enter_base] = self.now as f32;
        }
        let nx = self.next_of(v);
        let earliest = if v < self.n_plans {
            if self.rec[EV_LINK_ENTER as usize] {
                self.record(EV_LINK_ENTER, v, link);
            }
            // a junction delay when it crosses into a next link
            let delay = if nx != END { self.inp.junction_delay } else { 0 };
            self.now + self.free_of(v, link) + delay
        } else {
            if self.rec[EV_VEH_LINK_ENTER as usize] {
                self.record(EV_VEH_LINK_ENTER, v - self.n_plans, link);
            }
            let delay = if nx != END { self.inp.junction_delay } else { 0 };
            self.now + self.inp.trip_link_steps[rpos - self.inp.n_plan_links] + delay
        };
        self.vh[v].link = link as i32;
        self.lk[link].occ += self.vh[v].pce;
        if self.q_push_back(link, v, nx, earliest) {
            let t = self.head_time(link);
            self.schedule_link(link, t);
        }
    }

    /// When the head may act: its earliest exit, and also the next flow slot
    /// unless it is a trip about to serve a stop.
    fn head_time(&self, link: usize) -> i64 {
        let v = self.lk[link].head as usize;
        let earliest = self.vh[v].qearliest;
        if v >= self.n_plans && self.has_stop_here(v - self.n_plans) {
            // it may have queued past the time it reaches the stop
            return (earliest - self.jd(v)).max(self.now);
        }
        earliest.max(ceil_step(self.lk[link].nft))
    }

    /// Person `v`'s free-speed time on `link`: its vehicle's speed class's.
    #[inline]
    fn free_of(&self, v: usize, link: usize) -> i64 {
        match S::LIMITS {
            SpeedLimits::Links => self.lk[link].free as i64,
            SpeedLimits::LinksAndVehicles => {
                let c = self.vh[v].cls as usize;
                if c == 0 {
                    self.lk[link].free as i64
                } else {
                    self.inp.class_free[c * self.lk.len() + link] as i64
                }
            }
        }
    }

    /// The junction delay after vehicle `v`'s current link (none after its last).
    #[inline]
    fn jd(&self, v: usize) -> i64 {
        if self.vh[v].rpos + 1 < self.vh[v].rend { self.inp.junction_delay } else { 0 }
    }

    #[inline]
    fn schedule_link(&mut self, link: usize, t: i64) {
        let pending = self.lk[link].pending;
        if pending != NONE && pending <= t {
            return;
        }
        self.lk[link].pending = t;
        self.schedule(t, TRY_LEAVE, link);
    }

    fn try_leave_event(&mut self, link: usize) {
        if self.lk[link].pending != self.now {
            return; // superseded by an earlier wake-up
        }
        self.lk[link].pending = NONE;
        self.try_leave(link, false);
    }

    fn force_leave(&mut self, link: usize) {
        let since = self.lk[link].blocked;
        if since != NONE && self.now >= ceil_step(since as f64 + self.inp.stuck_time) {
            self.try_leave(link, true);
        }
    }

    fn try_leave(&mut self, link: usize, force: bool) {
        let v = self.lk[link].head;
        if v == NIL {
            return;
        }
        let v = v as usize;
        let (nx, earliest) = (self.vh[v].qnx, self.vh[v].qearliest);
        if v >= self.n_plans && self.at_link_end(v - self.n_plans, link, earliest) {
            return;
        }
        let ready = earliest.max(ceil_step(self.lk[link].nft));
        if self.now < ready {
            self.schedule_link(link, ready);
            return;
        }
        if nx == END {
            // leaving the last link: arrive
            self.pop_head(link, ready);
            if v < self.n_plans {
                self.add_traversal(v, link, nx, earliest);
                self.leg_done(v);
            }
            return;
        }
        let nxt = nx as usize;
        let accepts = match T::DYNAMICS {
            TrafficDynamics::Queue => self.lk[nxt].occ < self.lk[nxt].storage,
            TrafficDynamics::KinematicWaves => self.kw_accepts(nxt),
        };
        if force || accepts {
            self.pop_head(link, ready);
            if v < self.n_plans {
                self.add_traversal(v, link, nx, earliest);
            }
            self.vh[v].rpos += 1;
            self.enter_link(v, nxt);
            if T::DYNAMICS == TrafficDynamics::KinematicWaves {
                // from upstream: takes inflow capacity
                let pce = self.vh[v].pce;
                let base = (self.now - 1) as f64;
                let k = self.lk[nxt].traffic.waves();
                k.izero = (if k.izero > base { k.izero } else { base }) + pce * k.ih;
            }
            return;
        }
        // blocked by downstream storage: wait for space (or stuck time)
        let was_blocked = self.lk[link].blocked != NONE;
        if !was_blocked {
            self.lk[link].blocked = self.now;
            if self.finite_stuck {
                let t = ceil_step(self.now as f64 + self.inp.stuck_time);
                self.schedule(t, FORCE_LEAVE, link);
            }
        }
        if self.lk[link].waiting != nxt as i32 {
            self.lk[link].waiting = nxt as i32;
            let token = LINK_TOKEN | link as u64;
            if was_blocked {
                self.l_waiters[nxt].push_front(token);
                self.lk[nxt].nwait += 1;
            } else {
                self.l_waiters[nxt].push_back(token);
                self.lk[nxt].nwait += 1;
            }
            if T::DYNAMICS == TrafficDynamics::KinematicWaves {
                self.kw_arm(nxt);
            }
        }
    }

    /// Links entered per leg: all of a network leg's route once it arrived,
    /// for a leg under way its links up to the current one, else none.
    fn leg_entered(&self) -> Vec<i32> {
        let inp = self.inp;
        let off = &inp.route_offsets;
        let mut out: Vec<i32> = (0..inp.leg_network.len())
            .map(|l| {
                let arrived = inp.leg_network[l] != 0 && !self.out.arr[l].is_nan();
                if arrived { (off[l + 1] - off[l]) as i32 } else { 0 }
            })
            .collect();
        for p in 0..self.n_plans {
            let leg = self.a_leg[p];
            if leg >= 0 && self.vh[p].link >= 0 {
                out[leg as usize] = (self.vh[p].rpos as i64 - off[leg as usize] + 1) as i32;
            } else if leg >= 0 && !self.a_egress.is_empty() && self.a_egress[p] {
                let l = leg as usize;
                out[l] = (off[l + 1] - off[l]) as i32; // walking from the network
            }
        }
        out
    }

    /// Person `v` (next link `nx`, earliest exit `earliest`) leaves `link`
    /// now: one traversal. Its entry is `earliest` less the link's free-speed
    /// time and junction delay (as `enter_link` set it), which are in cache
    /// here, where its recorded entry would be a memory read.
    #[inline]
    fn add_traversal(&mut self, v: usize, link: usize, nx: u32, earliest: i64) {
        if self.sums.is_on() {
            let delay = if nx != END { self.inp.junction_delay } else { 0 };
            let enter = earliest - self.free_of(v, link) - delay;
            debug_assert!(!self.inp.link_times
                || enter as f32 == self.out.enter[self.vh[v].rpos]);
            self.sums.add(link, enter as f64, self.now as f64);
        }
    }

    fn pop_head(&mut self, link: usize, ready: i64) {
        let v = self.q_pop_front(link);
        let earliest = self.vh[v].qearliest;
        if v < self.n_plans {
            if self.rec[EV_LINK_LEAVE as usize] {
                self.record(EV_LINK_LEAVE, v, link);
            }
        } else if self.rec[EV_VEH_LINK_LEAVE as usize] {
            self.record(EV_VEH_LINK_LEAVE, v - self.n_plans, link);
        }
        self.vh[v].link = -1;
        let pce = self.vh[v].pce;
        match T::DYNAMICS {
            TrafficDynamics::Queue => self.lk[link].occ -= pce,
            // the space reaches the upstream end later, as a hole
            TrafficDynamics::KinematicWaves => self.push_hole(link, pce),
        }
        // left at its first possible second: count the next slot from the
        // unrounded time (no drift); held up: from now
        let nft = self.lk[link].nft;
        let base = if self.now == ready {
            let e = earliest as f64;
            if e > nft { e } else { nft }
        } else {
            self.now as f64
        };
        let nft = base + self.lk[link].headway * pce;
        self.lk[link].nft = nft;
        self.lk[link].blocked = NONE;
        self.lk[link].waiting = -1;
        if self.lk[link].head != NIL {
            let t = self.head_time(link);
            self.schedule_link(link, t);
        }
        match T::DYNAMICS {
            // the space is free now: wake the first waiter
            TrafficDynamics::Queue => self.wake_one(link),
            // the waiters wake when the hole arrives (or inflow allows)
            TrafficDynamics::KinematicWaves => {
                if self.lk[link].nwait > 0 {
                    self.kw_arm(link);
                }
            }
        }
    }

    /// A slot was freed on `link`: wake the first valid waiter.
    fn wake_one(&mut self, link: usize) {
        while self.lk[link].nwait > 0 {
            self.lk[link].nwait -= 1;
            let token = self.l_waiters[link].pop_front().expect("counted waiter");
            if token & LINK_TOKEN != 0 {
                let up = (token & !LINK_TOKEN) as usize;
                if self.lk[up].waiting != link as i32 {
                    continue; // stale token
                }
                self.lk[up].waiting = -1;
                let now = self.now;
                self.schedule_link(up, now);
            } else {
                let a = token as usize;
                if self.a_waiting[a] != link as i64 {
                    continue;
                }
                self.a_waiting[a] = -1;
                let now = self.now;
                self.schedule(now, TRY_DEPART, a);
            }
            return;
        }
    }

    // -- kinematic waves ----------------------------------------------------
    /// Whether `link` has storage left (kinematic waves: counting the holes
    /// that reached its upstream end, released only when it looks full).
    #[inline]
    fn has_space(&mut self, link: usize) -> bool {
        if T::DYNAMICS == TrafficDynamics::Queue {
            return self.lk[link].occ < self.lk[link].storage;
        }
        let now = self.now;
        let lk = &mut self.lk[link];
        let k = *lk.traffic.waves();
        if lk.occ - k.rel < lk.storage {
            return true;
        }
        if now < k.next_rel {
            return false; // no hole back yet
        }
        self.release_holes(link);
        let lk = &mut self.lk[link];
        lk.occ - lk.traffic.waves().rel < lk.storage
    }

    /// Release the holes of `link` that reached its upstream end (some
    /// have: `next_rel <= now`).
    fn release_holes(&mut self, link: usize) {
        let now = self.now;
        let k = self.lk[link].traffic.waves();
        let mask = k.cap - 1;
        loop {
            let pce = self.holes[(k.off + k.head) as usize].1;
            k.head = (k.head + 1) & mask;
            k.len -= 1;
            k.rel += pce;
            if k.len == 0 {
                k.next_rel = i64::MAX;
                return;
            }
            let t = self.holes[(k.off + k.head) as usize].0;
            if t > now {
                k.next_rel = t;
                return;
            }
        }
    }

    /// A vehicle of `pce` leaves `link` now: a hole starts back upstream.
    #[inline]
    fn push_hole(&mut self, link: usize, pce: f64) {
        if pce == 0.0 {
            return; // a probe frees nothing
        }
        let now = self.now;
        let k = *self.lk[link].traffic.waves();
        if now >= k.next_rel {
            // release while it is cheap: the oldest hole on the cache line
            // about to be written (four holes a line), or the ring full
            let front = (k.off + k.head) as usize;
            let tail = (k.off + ((k.head + k.len) & (k.cap - 1))) as usize;
            if front / 4 == tail / 4 || k.len == k.cap {
                self.release_holes(link);
            }
        }
        let k = self.lk[link].traffic.waves();
        if k.len == k.cap {
            self.grow_holes(link);
        }
        let k = self.lk[link].traffic.waves();
        let i = (k.off + ((k.head + k.len) & (k.cap - 1))) as usize;
        let t = now + k.hole as i64;
        if k.len == 0 {
            k.next_rel = t;
        }
        k.len += 1;
        self.holes[i] = (t, pce);
    }

    /// Make room in `link`'s full (or missing) ring, whose holes are all on
    /// their way: move it to the end of the arena at twice the size.
    #[cold]
    fn grow_holes(&mut self, link: usize) {
        let headway = self.lk[link].headway;
        let k = self.lk[link].traffic.waves();
        let cap = if k.cap == 0 {
            // about the holes that fit in its hole time at its flow capacity
            let est = (k.hole as f64 / headway).ceil() as u32 + 2;
            est.clamp(2, 64).next_power_of_two()
        } else {
            k.cap * 2
        };
        let off = self.holes.len();
        assert!(off + cap as usize <= u32::MAX as usize, "too many holes");
        self.holes.resize(off + cap as usize, (0, 0.0));
        for i in 0..k.len {
            self.holes[off + i as usize] = self.holes[(k.off + ((k.head + i) & (k.cap - 1))) as usize];
        }
        k.off = off as u32;
        k.cap = cap;
        k.head = 0;
    }

    /// Whether `link`'s inflow capacity takes a vehicle now.
    #[inline]
    fn inflow_ok(&mut self, link: usize) -> bool {
        self.now as f64 > self.lk[link].traffic.waves().izero + EPS
    }

    /// Whether `link` takes a vehicle from upstream now: storage, and inflow
    /// capacity.
    #[inline]
    fn kw_accepts(&mut self, link: usize) -> bool {
        self.has_space(link) && self.inflow_ok(link)
    }

    /// The second from which `link` may take a vehicle from upstream, or
    /// NONE until a vehicle leaves it (full, no holes on their way).
    fn kw_ready(&mut self, link: usize) -> i64 {
        let mut t = self.now;
        if !self.has_space(link) {
            let next = self.lk[link].traffic.waves().next_rel;
            if next == i64::MAX {
                return NONE;
            }
            t = next;
        }
        if !self.inflow_ok(link) {
            t = t.max((self.lk[link].traffic.waves().izero + EPS).floor() as i64 + 1);
        }
        t
    }

    /// Ensure a wake-up of `link`'s waiters when it may next take a vehicle.
    fn kw_arm(&mut self, link: usize) {
        let t = self.kw_ready(link);
        if t == NONE {
            return;
        }
        let k = self.lk[link].traffic.waves();
        if k.wake != NONE && k.wake <= t {
            return;
        }
        k.wake = t;
        self.schedule(t, KW_WAKE, link);
    }

    /// Wake the first valid waiter if `link` takes a vehicle now, and then
    /// (in this second, after it) look again for the next one.
    fn kw_wake(&mut self, link: usize) {
        let now = self.now;
        let k = self.lk[link].traffic.waves();
        if k.wake != now {
            return; // superseded by an earlier wake-up
        }
        k.wake = NONE;
        if self.kw_ready(link) == now {
            self.wake_one(link);
        }
        if self.lk[link].nwait > 0 {
            self.kw_arm(link);
        }
    }

    // -- passengers ---------------------------------------------------------
    fn pt_depart(&mut self, p: usize) {
        let leg = self.a_leg[p] as usize;
        let r0 = self.inp.ride_offsets[leg] as usize;
        let r1 = self.inp.ride_offsets[leg + 1] as usize;
        if r0 == r1 {
            // walk only
            let t = self.now + self.inp.walk_after_steps[leg];
            self.schedule(t, PAX_ARRIVE, p);
            return;
        }
        self.a_ride[p] = r0;
        self.a_ride_end[p] = r1;
        let t = self.now + self.inp.walk_before_steps[r0];
        self.schedule(t, PAX_AT_STOP, p);
    }

    fn pax_at_stop(&mut self, p: usize) {
        let r = self.a_ride[p];
        let k = self.inp.ride_board[r] as usize;
        self.out.ride_wait[r] = self.now as f64;
        if self.rec[EV_WAITING as usize] {
            self.record(EV_WAITING, p, k);
        }
        let n = self.at_stop[k].len();
        if self.inp.rs_network[k] == 0 {
            for i in 0..n {
                let d = self.at_stop[k][i] as usize;
                if self.tr_load[d] < self.inp.trip_capacity[d] {
                    self.tr_load[d] += self.inp.v_pce[p];
                    self.board(d, p);
                    return;
                }
            }
            self.waiting[k].push_back(p as u32);
            return;
        }
        self.waiting[k].push_back(p as u32);
        for i in 0..n {
            let d = self.at_stop[k][i] as usize;
            if self.serve_new_boarder(d) {
                return;
            }
        }
    }

    fn board(&mut self, d: usize, p: usize) {
        let r = self.a_ride[p];
        self.out.ride_board[r] = self.now as f64;
        self.out.ride_trip[r] = d as i64;
        self.tr_onboard[d].push(p as u32);
        if self.rec[EV_ENTER_VEH as usize] {
            self.record(EV_ENTER_VEH, p, d);
        }
    }

    fn alight(&mut self, d: usize, p: usize) {
        let r = self.a_ride[p];
        self.out.ride_alight[r] = self.now as f64;
        let onboard = &mut self.tr_onboard[d];
        let i = onboard.iter().position(|&x| x as usize == p).expect("passenger on board");
        onboard.remove(i);
        self.tr_load[d] -= self.inp.v_pce[p];
        if self.rec[EV_LEAVE_VEH as usize] {
            self.record(EV_LEAVE_VEH, p, d);
        }
        if r + 1 < self.a_ride_end[p] {
            self.a_ride[p] = r + 1;
            let t = self.now + self.inp.walk_before_steps[r + 1];
            self.schedule(t, PAX_AT_STOP, p);
        } else {
            let t = self.now + self.inp.walk_after_steps[self.a_leg[p] as usize];
            self.schedule(t, PAX_ARRIVE, p);
        }
    }

    fn alighters(&self, d: usize, k: usize) -> Vec<u32> {
        self.tr_onboard[d]
            .iter()
            .copied()
            .filter(|&p| self.inp.ride_alight[self.a_ride[p as usize]] as usize == k)
            .collect()
    }

    #[inline]
    fn trip_stop(&self, d: usize, k: usize) -> usize {
        (self.inp.trip_stop_offsets[d] + k as i64 - self.inp.trip_k0[d]) as usize
    }

    // -- trips: common ------------------------------------------------------
    fn trip_start(&mut self, d: usize) {
        if self.rec[EV_DRIVER_START as usize] {
            self.record(EV_DRIVER_START, d, 0);
        }
        if self.inp.trip_network[d] != 0 {
            let v = self.n_plans + d;
            let n = (self.inp.trip_link_offsets[d + 1] - self.inp.trip_link_offsets[d]) as usize;
            self.vh[v].rpos = self.tr_rstart[d];
            self.vh[v].rend = self.tr_rstart[d] + n;
            self.try_depart(v, false);
        } else {
            let j = self.inp.trip_stop_offsets[d] as usize;
            let t = self.now.max(self.inp.trip_stop_arr_step[j]);
            self.schedule(t, STOP_ARRIVE, d);
        }
    }

    fn record_arrival(&mut self, d: usize, k: usize) {
        let j = self.trip_stop(d, k);
        self.out.stop_arr[j] = self.now as f64;
        if self.rec[EV_VEH_ARRIVE as usize] {
            self.record(EV_VEH_ARRIVE, d, k);
        }
        self.at_stop[k].push(d as u32);
    }

    fn stop_depart(&mut self, d: usize, token: u64) {
        if token != self.tr_token[d] & TOKEN_MASK {
            return;
        }
        let net = self.inp.trip_network[d] != 0;
        if net && self.tr_state[d] != CLOSED {
            return;
        }
        let k = self.tr_next[d];
        let j = self.trip_stop(d, k);
        self.out.stop_dep[j] = self.now as f64;
        if self.rec[EV_VEH_DEPART as usize] {
            self.record(EV_VEH_DEPART, d, k);
        }
        let trips = &mut self.at_stop[k];
        let i = trips.iter().position(|&x| x as usize == d).expect("trip at stop");
        trips.remove(i);
        self.tr_next[d] = k + 1;
        self.tr_visit[d] = -1;
        self.tr_state[d] = 0;
        if !net {
            if ((k + 1) as i64) < self.inp.trip_k1[d] {
                let t = self.now.max(self.inp.trip_stop_arr_step[j + 1]);
                self.schedule(t, STOP_ARRIVE, d);
            }
            return;
        }
        if self.has_stop_here(d) {
            // several stops on one link
            self.reach_stop(d);
            return;
        }
        let v = self.n_plans + d;
        let link = self.inp.route_links[self.vh[v].rpos] as usize;
        // it leaves the link from now, crossing a junction one second later
        let earliest = self.now + self.jd(v);
        if self.tr_pulled[d] {
            // back from the stop into the lane, as its head
            self.tr_pulled[d] = false;
            let nx = self.next_of(v);
            self.q_push_front(link, v, nx, earliest);
            self.lk[link].blocked = NONE;
            self.lk[link].waiting = -1;
        } else {
            self.vh[v].qearliest = earliest;
        }
        let t = earliest.max(ceil_step(self.lk[link].nft));
        self.schedule_link(link, t);
    }

    // -- trips: schedule mode -----------------------------------------------
    fn sched_arrive(&mut self, d: usize) {
        let k = self.tr_next[d];
        self.record_arrival(d, k);
        for p in self.alighters(d, k) {
            self.alight(d, p as usize);
        }
        while !self.waiting[k].is_empty() && self.tr_load[d] < self.inp.trip_capacity[d] {
            let p = self.waiting[k].pop_front().unwrap() as usize;
            self.tr_load[d] += self.inp.v_pce[p];
            self.board(d, p);
        }
        self.tr_token[d] += 1;
        let t = self.now.max(self.inp.trip_stop_dep_step[self.trip_stop(d, k)]);
        self.schedule_late(t, STOP_DEPART, self.tr_token[d], d);
    }

    // -- trips: network mode ------------------------------------------------
    fn has_stop_here(&self, d: usize) -> bool {
        let k = self.tr_next[d];
        (k as i64) < self.inp.trip_k1[d]
            && self.inp.rs_link_pos[k]
                == (self.vh[self.n_plans + d].rpos - self.tr_rstart[d]) as i64
    }

    /// `try_leave` hook for trip `d` at the head of `link`: true if it is
    /// (now) serving a stop instead of leaving.
    fn at_link_end(&mut self, d: usize, link: usize, earliest: i64) -> bool {
        if self.tr_visit[d] >= 0 {
            return true;
        }
        if !self.has_stop_here(d) {
            return false;
        }
        // it serves stops on reaching the link's end
        let reach = earliest - self.jd(self.n_plans + d);
        if self.now < reach {
            self.schedule_link(link, reach);
            return true;
        }
        let stop = self.inp.rs_stop[self.tr_next[d]] as usize;
        if self.inp.stop_blocking[stop] == 0 {
            self.q_pop_front(link); // into the stop: off the lane, still in storage
            self.tr_pulled[d] = true;
            if self.lk[link].head != NIL {
                let t = self.head_time(link);
                self.schedule_link(link, t);
            }
        }
        self.reach_stop(d);
        true
    }

    fn reach_stop(&mut self, d: usize) {
        let k = self.tr_next[d];
        self.tr_visit[d] = k as i64;
        self.record_arrival(d, k);
        self.tr_alight_q[d] = self.alighters(d, k).into_iter().collect();
        if !self.tr_alight_q[d].is_empty() || self.boarders(d) {
            self.open_doors(d);
        } else {
            self.ready(d);
        }
    }

    fn boarders(&self, d: usize) -> bool {
        let q = &self.waiting[self.tr_visit[d] as usize];
        if q.is_empty() {
            return false;
        }
        let alighting: f64 = self.tr_alight_q[d].iter().map(|&p| self.inp.v_pce[p as usize]).sum();
        self.tr_load[d] - alighting < self.inp.trip_capacity[d]
    }

    fn open_doors(&mut self, d: usize) {
        self.tr_state[d] = OPENING;
        self.tr_token[d] += 1;
        let t = self.now + self.inp.door_open_steps;
        self.push(t, entry(DOOR_OPEN, self.tr_token[d], d));
    }

    fn door_open(&mut self, d: usize, token: u64) {
        if token != self.tr_token[d] & TOKEN_MASK || self.tr_state[d] != OPENING {
            return;
        }
        self.tr_state[d] = OPEN;
        self.next_alight(d);
        if self.inp.trip_parallel[d] != 0 || !self.tr_alight_busy[d] {
            self.next_board(d);
        }
        self.maybe_close(d);
    }

    fn next_alight(&mut self, d: usize) {
        let busy = !self.tr_alight_q[d].is_empty();
        self.tr_alight_busy[d] = busy;
        if busy {
            let t = self.now + self.inp.trip_egress_steps[d];
            self.schedule(t, ALIGHT_DONE, d);
        }
    }

    fn alight_done(&mut self, d: usize) {
        let p = self.tr_alight_q[d].pop_front().expect("an alighting passenger") as usize;
        self.alight(d, p);
        self.next_alight(d);
        if self.inp.trip_parallel[d] == 0 && !self.tr_alight_busy[d] && !self.tr_board_busy[d] {
            self.next_board(d);
        }
        self.maybe_close(d);
    }

    fn next_board(&mut self, d: usize) {
        if self.boarders(d) {
            let k = self.tr_visit[d] as usize;
            let p = self.waiting[k].pop_front().unwrap();
            self.tr_load[d] += self.inp.v_pce[p as usize];
            self.tr_board_busy[d] = true;
            self.tr_boarding[d] = p as i64;
            let t = self.now + self.inp.trip_access_steps[d];
            self.schedule(t, BOARD_DONE, d);
        } else {
            self.tr_board_busy[d] = false;
        }
    }

    fn board_done(&mut self, d: usize) {
        let p = self.tr_boarding[d] as usize;
        self.tr_boarding[d] = -1;
        self.board(d, p);
        self.next_board(d);
        self.maybe_close(d);
    }

    fn maybe_close(&mut self, d: usize) {
        if self.tr_state[d] == OPEN && !self.tr_alight_busy[d] && !self.tr_board_busy[d] {
            self.tr_state[d] = CLOSING;
            let t = self.now + self.inp.door_close_steps;
            self.schedule(t, DOOR_CLOSE, d);
        }
    }

    fn door_close(&mut self, d: usize) {
        if self.tr_state[d] == CLOSING {
            self.ready(d);
        }
    }

    /// Doors closed and nobody to serve: depart (or await the departure).
    fn ready(&mut self, d: usize) {
        if self.boarders(d) {
            self.open_doors(d);
            return;
        }
        self.tr_state[d] = CLOSED;
        let k = self.tr_visit[d] as usize;
        let mut t = self.now;
        if self.inp.rs_await[k] != 0 {
            t = t.max(self.inp.trip_stop_dep_step[self.trip_stop(d, k)]);
        }
        self.tr_token[d] += 1;
        self.schedule_late(t, STOP_DEPART, self.tr_token[d], d);
    }

    /// A passenger joined the line at trip `d`'s stop: true if it takes them.
    fn serve_new_boarder(&mut self, d: usize) -> bool {
        if !self.boarders(d) {
            return false;
        }
        match self.tr_state[d] {
            OPEN => {
                if !self.tr_board_busy[d]
                    && (self.inp.trip_parallel[d] != 0 || !self.tr_alight_busy[d])
                {
                    self.next_board(d);
                }
                true
            }
            CLOSED => {
                self.open_doors(d);
                true
            }
            s => s == OPENING || s == CLOSING,
        }
    }

    // -- main loop ----------------------------------------------------------
    fn run(mut self) -> Outputs {
        let n_plans = self.n_plans;
        self.now = -1; // nothing is "current" before the loop starts
        for d in 0..self.inp.trip_k0.len() {
            // trips first, as the QSim schedules them
            let t = self.inp.trip_start_step[d].max(0);
            self.schedule(t, TRIP_START, d);
        }
        for p in 0..n_plans {
            if self.a_act[p] == self.a_last[p] {
                self.a_done[p] = true;
                continue;
            }
            if let Some(t) = self.planned_end(self.a_act[p], 0) {
                self.schedule(t, ACT_END, p);
            }
        }
        self.now = 0;
        let end_time = self.inp.end_time;
        while let Some(t) = self.next_time() {
            if (t as f64) > end_time {
                break;
            }
            self.now = t;
            if t < DENSE_LIMIT {
                self.cursor = t as usize; // nothing is pending before `t`
            }
            self.cur = self.take_bucket(t);
            self.cur_late = self.late.remove(&t).unwrap_or_default();
            let (mut i, mut j) = (0, 0);
            loop {
                while i < self.cur.len() {
                    let e = self.cur[i];
                    i += 1;
                    self.dispatch(e);
                }
                if j == self.cur_late.len() {
                    break;
                }
                let e = self.cur_late[j];
                j += 1;
                self.dispatch(e);
            }
            self.cur.clear();
            let drained = std::mem::take(&mut self.cur);
            self.pool.push(drained);
            self.cur_late.clear();
        }

        let mut now = self.now as f64;
        if end_time.is_finite() {
            now = now.max(end_time);
        }
        for p in 0..n_plans {
            if !self.a_done[p] {
                self.out.stuck[p] = true;
                self.out.stuck_leg.push(self.a_leg[p]);
                self.out.stuck_link.push(self.vh[p].link as i64);
            }
        }
        self.out.last_time = now;
        self.out.leg_entered = self.leg_entered();
        if self.sums.is_on() {
            self.out.sums = Some(std::mem::replace(&mut self.sums, TraversalSums::off()).into_sparse());
        }
        self.out
    }
}

fn err(msg: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(msg.to_string())
}

/// Each leg's vehicle, checked: `(leg_pce, leg_class, class_free)` (by
/// default PCE 1 and class 0, whose free-speed times are `free_steps`).
#[allow(clippy::type_complexity)]
fn leg_vehicle_inputs(
    n_legs: usize,
    n_links: usize,
    free_steps: &PyReadonlyArray1<'_, i64>,
    leg_pce: Option<PyReadonlyArray1<'_, f64>>,
    leg_class: Option<PyReadonlyArray1<'_, i64>>,
    class_free_steps: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<(Vec<f64>, Vec<u32>, Vec<i32>)> {
    let pce = match leg_pce {
        Some(a) if a.as_array().len() == n_legs => a.as_array().to_vec(),
        Some(_) => return Err(err("leg_pce must have one entry per leg")),
        None => vec![1.0; n_legs],
    };
    if pce.iter().any(|&x| !(x.is_finite() && x >= 0.0)) {
        return Err(err("leg_pce must be finite and non-negative"));
    }
    let free: Vec<i64> = match class_free_steps {
        Some(a) => a.as_array().to_vec(),
        None => free_steps.as_array().to_vec(),
    };
    if n_links == 0 && !free.is_empty() || n_links > 0 && (free.len() % n_links != 0 || free.is_empty()) {
        return Err(err("class_free_steps must have n_links entries per class"));
    }
    if free.iter().any(|&s| s < 0 || s > i32::MAX as i64) {
        return Err(err("free-speed times must be between 0 and 2^31 - 1 seconds"));
    }
    let n_classes = if n_links == 0 { 1 } else { free.len() / n_links };
    let class = match leg_class {
        Some(a) if a.as_array().len() == n_legs => a.as_array().to_vec(),
        Some(_) => return Err(err("leg_class must have one entry per leg")),
        None => vec![0; n_legs],
    };
    if class.iter().any(|&c| c < 0 || c as usize >= n_classes) {
        return Err(err("leg_class out of range"));
    }
    Ok((pce, class.iter().map(|&c| c as u32).collect(), free.iter().map(|&s| s as i32).collect()))
}

/// The walks to and from the network, checked: one entry per leg each, or
/// none.
fn walk_inputs(
    n_legs: usize,
    access: Option<PyReadonlyArray1<'_, i64>>,
    egress: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<(Vec<i64>, Vec<i64>)> {
    let a: Vec<i64> = access.map_or_else(Vec::new, |a| a.as_array().to_vec());
    let e: Vec<i64> = egress.map_or_else(Vec::new, |a| a.as_array().to_vec());
    if a.len() != e.len() || !(a.is_empty() || a.len() == n_legs) {
        return Err(err("leg_access_steps and leg_egress_steps must have one entry per leg, or none"));
    }
    Ok((a, e))
}

/// Run the kernel compiled for these choices: one choice per function, each
/// turning its enum into its type parameter.
fn simulate(inp: &Inputs, links: LinkDynamics, speeds: SpeedLimits, traffic: TrafficDynamics) -> Outputs {
    match links {
        LinkDynamics::Fifo => simulate_with_links::<FifoLinks>(inp, speeds, traffic),
        LinkDynamics::Passing => simulate_with_links::<PassingLinks>(inp, speeds, traffic),
    }
}

fn simulate_with_links<L: Links>(inp: &Inputs, speeds: SpeedLimits, traffic: TrafficDynamics) -> Outputs {
    match speeds {
        SpeedLimits::Links => simulate_with_speeds::<L, LinkSpeedLimits>(inp, traffic),
        SpeedLimits::LinksAndVehicles => simulate_with_speeds::<L, VehicleSpeedLimits>(inp, traffic),
    }
}

fn simulate_with_speeds<L: Links, S: Speeds>(inp: &Inputs, traffic: TrafficDynamics) -> Outputs {
    match traffic {
        TrafficDynamics::Queue => Sim::<L, S, QueueTraffic>::new(inp).run(),
        TrafficDynamics::KinematicWaves => Sim::<L, S, KinematicWaveTraffic>::new(inp).run(),
    }
}

/// Run the HermesSim kernel. Same arguments and results as
/// `mobslim.mobsim.hermes.run_kernel`.
#[pyfunction]
#[pyo3(signature = (*, free_steps, headway, storage, act_offsets, act_end_time, act_duration,
                    leg_network, leg_teleport_steps, route_offsets, route_links,
                    stuck_time, end_time, event_mask,
                    network_vehicles, leg_transit, ride_offsets, ride_board, ride_alight,
                    walk_before_steps, walk_after_steps, rs_stop, rs_link_pos, rs_await,
                    stop_blocking, trip_k0, trip_k1, trip_start_step, trip_stop_offsets,
                    trip_stop_arr_step, trip_stop_dep_step, trip_link_offsets, trip_links,
                    trip_link_steps, trip_capacity, trip_pce, trip_access_steps,
                    trip_egress_steps, trip_parallel, door_open_steps, door_close_steps,
                    trip_network, rs_network,
                    junction_delay=0, traversal_slot=0.0, traversal_slot_bin=None,
                    link_times=true, plan_weight=None, leg_pce=None, leg_class=None,
                    class_free_steps=None, leg_access_steps=None, leg_egress_steps=None,
                    passing=0, kw=0, hole_steps=None, inflow_headway=None))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    free_steps: PyReadonlyArray1<'py, i64>,
    headway: PyReadonlyArray1<'py, f64>,
    storage: PyReadonlyArray1<'py, f64>,
    act_offsets: PyReadonlyArray1<'py, i64>,
    act_end_time: PyReadonlyArray1<'py, f64>,
    act_duration: PyReadonlyArray1<'py, f64>,
    leg_network: PyReadonlyArray1<'py, u8>,
    leg_teleport_steps: PyReadonlyArray1<'py, i64>,
    route_offsets: PyReadonlyArray1<'py, i64>,
    route_links: PyReadonlyArray1<'py, i32>,
    stuck_time: f64,
    end_time: f64,
    event_mask: i64,
    network_vehicles: i64,
    leg_transit: PyReadonlyArray1<'py, u8>,
    ride_offsets: PyReadonlyArray1<'py, i64>,
    ride_board: PyReadonlyArray1<'py, i64>,
    ride_alight: PyReadonlyArray1<'py, i64>,
    walk_before_steps: PyReadonlyArray1<'py, i64>,
    walk_after_steps: PyReadonlyArray1<'py, i64>,
    rs_stop: PyReadonlyArray1<'py, i64>,
    rs_link_pos: PyReadonlyArray1<'py, i64>,
    rs_await: PyReadonlyArray1<'py, u8>,
    stop_blocking: PyReadonlyArray1<'py, u8>,
    trip_k0: PyReadonlyArray1<'py, i64>,
    trip_k1: PyReadonlyArray1<'py, i64>,
    trip_start_step: PyReadonlyArray1<'py, i64>,
    trip_stop_offsets: PyReadonlyArray1<'py, i64>,
    trip_stop_arr_step: PyReadonlyArray1<'py, i64>,
    trip_stop_dep_step: PyReadonlyArray1<'py, i64>,
    trip_link_offsets: PyReadonlyArray1<'py, i64>,
    trip_links: PyReadonlyArray1<'py, i64>,
    trip_link_steps: PyReadonlyArray1<'py, i64>,
    trip_capacity: PyReadonlyArray1<'py, f64>,
    trip_pce: PyReadonlyArray1<'py, f64>,
    trip_access_steps: PyReadonlyArray1<'py, i64>,
    trip_egress_steps: PyReadonlyArray1<'py, i64>,
    trip_parallel: PyReadonlyArray1<'py, u8>,
    door_open_steps: i64,
    door_close_steps: i64,
    trip_network: PyReadonlyArray1<'py, u8>,
    rs_network: PyReadonlyArray1<'py, u8>,
    junction_delay: i64,
    traversal_slot: f64,
    traversal_slot_bin: Option<PyReadonlyArray1<'py, i64>>,
    link_times: bool,
    plan_weight: Option<PyReadonlyArray1<'py, f64>>,
    leg_pce: Option<PyReadonlyArray1<'py, f64>>,
    leg_class: Option<PyReadonlyArray1<'py, i64>>,
    class_free_steps: Option<PyReadonlyArray1<'py, i64>>,
    leg_access_steps: Option<PyReadonlyArray1<'py, i64>>,
    leg_egress_steps: Option<PyReadonlyArray1<'py, i64>>,
    passing: i64,
    kw: i64,
    hole_steps: Option<PyReadonlyArray1<'py, i64>>,
    inflow_headway: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let n_links = free_steps.as_array().len();
    let net = network_vehicles != 0;
    // one u32 copy of the plans' links (then the trips'), checked on the way
    let plan_links = route_links.as_array();
    let n_plan_links = plan_links.len();
    let trip_links = trip_links.as_array();
    let mut links: Vec<u32> = Vec::with_capacity(n_plan_links + if net { trip_links.len() } else { 0 });
    let in_range = |l: i64| l >= 0 && (l as usize) < n_links;
    for &l in plan_links.iter() {
        if !in_range(l as i64) {
            return Err(err("route link index out of range"));
        }
        links.push(l as u32);
    }
    if net {
        for &l in trip_links.iter() {
            if !in_range(l) {
                return Err(err("route link index out of range"));
            }
            links.push(l as u32);
        }
    }
    let act_offsets = act_offsets.as_array().to_vec();
    if act_offsets.is_empty() {
        return Err(err("act_offsets must not be empty"));
    }
    let n_plans = act_offsets.len() - 1;
    let n_trips = trip_k0.as_array().len();
    // vehicle ids must stay below NIL; link ids fit `LinkHot::waiting` (i32)
    if n_plans + n_trips >= u32::MAX as usize || n_links > i32::MAX as usize {
        return Err(err("too many persons, trips or links"));
    }
    if free_steps.as_array().iter().any(|&s| s < 0 || s > i32::MAX as i64) {
        return Err(err("free-speed times must be between 0 and 2^31 - 1 seconds"));
    }
    let n_rs = rs_stop.as_array().len();
    let n_rides = ride_board.as_array().len();
    let rides_ok = ride_board.as_array().iter().chain(ride_alight.as_array().iter())
        .all(|&k| k >= 0 && (k as usize) < n_rs);
    let trips_ok = trip_k0.as_array().iter().zip(trip_k1.as_array().iter())
        .all(|(&a, &b)| 0 <= a && a <= b && (b as usize) <= n_rs);
    if !rides_ok || !trips_ok || ride_offsets.as_array().iter().any(|&o| o < 0 || o as usize > n_rides) {
        return Err(err("route stop index out of range"));
    }
    // per vehicle: each person's weight (default 1), then the trips' PCE
    let mut v_pce = match plan_weight {
        Some(w) => {
            let w = w.as_array();
            if w.len() != n_plans || w.iter().any(|&x| !(x.is_finite() && x >= 0.0)) {
                return Err(err("plan_weight must have one finite, non-negative weight per plan"));
            }
            w.to_vec()
        }
        None => vec![1.0; n_plans],
    };
    v_pce.extend(trip_pce.as_array().iter());
    let n_legs = leg_network.as_array().len();
    let vehicles = leg_vehicle_inputs(n_legs, n_links, &free_steps, leg_pce, leg_class, class_free_steps)?;
    let (leg_access, leg_egress) = walk_inputs(n_legs, leg_access_steps, leg_egress_steps)?;
    let inp = Inputs {
        free_steps: free_steps.as_array().to_vec(),
        headway: headway.as_array().to_vec(),
        storage: storage.as_array().to_vec(),
        act_offsets,
        act_end_time: act_end_time.as_array().to_vec(),
        act_duration: act_duration.as_array().to_vec(),
        leg_network: leg_network.as_array().to_vec(),
        leg_teleport_steps: leg_teleport_steps.as_array().to_vec(),
        route_offsets: route_offsets.as_array().to_vec(),
        route_links: links,
        n_plan_links,
        stuck_time,
        end_time,
        event_mask,
        network_vehicles: net,
        leg_transit: leg_transit.as_array().to_vec(),
        ride_offsets: ride_offsets.as_array().to_vec(),
        ride_board: ride_board.as_array().to_vec(),
        ride_alight: ride_alight.as_array().to_vec(),
        walk_before_steps: walk_before_steps.as_array().to_vec(),
        walk_after_steps: walk_after_steps.as_array().to_vec(),
        rs_stop: rs_stop.as_array().to_vec(),
        rs_link_pos: rs_link_pos.as_array().to_vec(),
        rs_await: rs_await.as_array().to_vec(),
        stop_blocking: stop_blocking.as_array().to_vec(),
        trip_k0: trip_k0.as_array().to_vec(),
        trip_k1: trip_k1.as_array().to_vec(),
        trip_start_step: trip_start_step.as_array().to_vec(),
        trip_stop_offsets: trip_stop_offsets.as_array().to_vec(),
        trip_stop_arr_step: trip_stop_arr_step.as_array().to_vec(),
        trip_stop_dep_step: trip_stop_dep_step.as_array().to_vec(),
        trip_link_offsets: trip_link_offsets.as_array().to_vec(),
        trip_link_steps: trip_link_steps.as_array().to_vec(),
        trip_capacity: trip_capacity.as_array().to_vec(),
        trip_access_steps: trip_access_steps.as_array().to_vec(),
        trip_egress_steps: trip_egress_steps.as_array().to_vec(),
        trip_parallel: trip_parallel.as_array().to_vec(),
        door_open_steps,
        door_close_steps,
        trip_network: trip_network.as_array().to_vec(),
        rs_network: rs_network.as_array().to_vec(),
        v_pce,
        leg_pce: vehicles.0,
        leg_class: vehicles.1,
        class_free: vehicles.2,
        leg_access,
        leg_egress,
        junction_delay,
        traversal_slot_bin: match traversal_slot_bin {
            Some(b) => {
                let b = b.as_array();
                if b.iter().any(|&x| x < 0 || x > u32::MAX as i64) {
                    return Err(err("traversal_slot_bin out of range"));
                }
                b.iter().map(|&x| x as u32).collect()
            }
            None => Vec::new(),
        },
        traversal_slot,
        link_times,
        hole_steps: hole_steps.map_or_else(Vec::new, |a| a.as_array().to_vec()),
        inflow_headway: inflow_headway.map_or_else(Vec::new, |a| a.as_array().to_vec()),
    };
    let link_dynamics = LinkDynamics::from_passing(passing);
    let traffic_dynamics = TrafficDynamics::from_kw(kw);
    if traffic_dynamics == TrafficDynamics::KinematicWaves
        && (inp.hole_steps.len() != n_links || inp.inflow_headway.len() != n_links)
    {
        return Err(err("kinematic waves need hole_steps and inflow_headway per link"));
    }
    let speed_limits =
        if inp.class_free.len() > n_links { SpeedLimits::LinksAndVehicles } else { SpeedLimits::Links };
    let mut o = py.allow_threads(|| simulate(&inp, link_dynamics, speed_limits, traffic_dynamics));
    let sums = match o.sums.take() {
        Some(s) => s.into_py(py)?,
        None => py.None().into_bound(py),
    };
    let items: Vec<Bound<'py, PyAny>> = vec![
        o.act_start.into_pyarray(py).into_any(),
        o.act_end.into_pyarray(py).into_any(),
        o.dep.into_pyarray(py).into_any(),
        o.arr.into_pyarray(py).into_any(),
        o.enter.into_pyarray(py).into_any(),
        o.stuck.into_pyarray(py).into_any(),
        o.ev_time.into_pyarray(py).into_any(),
        o.ev_code.into_pyarray(py).into_any(),
        o.stuck_leg.into_pyarray(py).into_any(),
        o.stuck_link.into_pyarray(py).into_any(),
        PyFloat::new(py, o.last_time).into_any(),
        o.ride_wait.into_pyarray(py).into_any(),
        o.ride_board.into_pyarray(py).into_any(),
        o.ride_alight.into_pyarray(py).into_any(),
        o.ride_trip.into_pyarray(py).into_any(),
        o.stop_arr.into_pyarray(py).into_any(),
        o.stop_dep.into_pyarray(py).into_any(),
        sums,
        o.leg_entered.into_pyarray(py).into_any(),
    ];
    PyTuple::new(py, items)
}

#[pymodule]
fn _kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    Ok(())
}
