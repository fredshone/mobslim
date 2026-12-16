//! A mobsim's link and traffic dynamics, chosen at run time and compiled
//! as separate kernels.
//!
//! Each choice is an enum (what the Python side asks for) and, for the
//! kernel, a type: the kernel is generic over a `Links` type and a traffic
//! type (each kernel's own, as it carries that kernel's per-link state),
//! whose associated constant names the variant. A test such as
//! `if L::DYNAMICS == LinkDynamics::Passing` compares two constants, so
//! each compiled kernel keeps only its own variant's code. Stable Rust
//! does not take enums as const generic parameters; these types stand in.
//!
//! The entry point turns the run-time enums into the kernel's types once,
//! before the run (a `match` over their combinations).

/// How a link lets its vehicles out (MATSim's `qsim.linkDynamics`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinkDynamics {
    /// In the order they entered (MATSim's FIFO).
    Fifo,
    /// By the time each may leave at its own speed (MATSim's PassingQ).
    Passing,
}

impl LinkDynamics {
    /// From the kernel's `passing` argument (0 or 1).
    pub fn from_passing(passing: i64) -> Self {
        if passing != 0 { LinkDynamics::Passing } else { LinkDynamics::Fifo }
    }
}

/// How space freed on a link reaches its upstream end, and whether it
/// limits inflow (MATSim's `qsim.trafficDynamics`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrafficDynamics {
    /// At once (MATSim's `queue`).
    Queue,
    /// As holes travelling back at a fixed speed, with an inflow capacity
    /// (MATSim's `kinematicWaves`).
    KinematicWaves,
}

impl TrafficDynamics {
    /// From the kernel's `kw` argument (0 or 1).
    pub fn from_kw(kw: i64) -> Self {
        if kw != 0 { TrafficDynamics::KinematicWaves } else { TrafficDynamics::Queue }
    }
}

/// A kernel's link dynamics, as a type: `FifoLinks` or `PassingLinks`.
pub trait Links: Send + Sync + 'static {
    const DYNAMICS: LinkDynamics;
}

/// Links that let vehicles out in the order they entered.
pub struct FifoLinks;

/// Links that let each vehicle out when it may leave at its own speed.
pub struct PassingLinks;

impl Links for FifoLinks {
    const DYNAMICS: LinkDynamics = LinkDynamics::Fifo;
}

impl Links for PassingLinks {
    const DYNAMICS: LinkDynamics = LinkDynamics::Passing;
}
