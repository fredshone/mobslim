# Adaptive innovation: progress

Branch `adaptive-innovation`. Newest entries first within each section.

## Phase 0: Windows setup (done, Fri 4 Dec)

- Rust updated 1.78 -> 1.100.1 (1.78 can't build `mobslim-io`:
  `byte_slice_trim_ascii`). `uv sync --group rust --extra parquet` builds
  all five kernels.
- `MOBSLIM_SIOUXFALLS` = `C:\Users\fred\Projects\matsim-libs\examples\scenarios\siouxfalls-2014`
  (user environment variable).
- Machine: 24 physical / 32 logical cores, 32 GB RAM. Sleep and hibernate off
  on AC.
- **s/iteration on Sioux Falls: ~0.38 s** (HermesSim, published strategies,
  ~4% innovation: 0.27 s simulation, 0.04 s replanning, rest scoring and
  travel times). A 3,000-iteration reference run is ~20 min, so the run
  budget is no constraint: Phase 2 keeps the full plan (3 reference seeds at
  3,000 iterations, 3 seeds of every sweep length).
- Test suite on Windows: 1,459 passed, 86 failed before any change:
  - 52 DSim tests: `pymetis` has no Windows wheel and doesn't build. DSim
    isn't used here. Not fixed.
  - 3 Weave tests: `fork` start method (Unix only). Not used here. Not fixed.
  - `test_traversal_sums::test_uneven_bins_sum_like_their_slots` failed in
    the full run, passes alone (order-dependent). Not investigated.
  - `test_transit_scenarios::test_siouxfalls_runs` (skipped on CI, which has
    no Sioux Falls): with network-routed buses 60 pt riders are stuck on the
    initial plans (buses late in car traffic). Expected; it clears in
    iteration ~12 of a run. Test left as is.

### Decisions

- **Mobsim: HermesSim** (Rust), not the published QSim (Python QSim is far
  slower). Same for every method, so comparisons are fair.
- **HermesSim stuck time 10 s (its default), no end time**, not the config's
  `stuckTime=3600`, `endTime=30:00:00`: with 3,600 s HermesSim gridlocks on
  the initial (all-car) plans (75k of 84k agents still travelling at 30 h).
  With 10 s: 26 stuck at iteration 0, 0 from iteration 12.
- Transit vehicles run on the network (MATSim QSim's behaviour; what
  `from_matsim_config` does).

## Phase 1: SubtourModeChoice (done, Fri 4 Dec)

- `replanning/modules.py`: `subtours`, `subtour_choice_set`,
  `SubtourModeChoice` (`mutate`, `mutate_batch`), ported from MATSim's
  `ChooseRandomLegModeForSubtour` / `TripStructureUtils.getSubtoursFromTrips`
  (matsim-libs checkout of 2026-01-20): behaviour
  `fromSpecifiedModesToSpecifiedModes`, chain-based modes, vehicle location,
  mass conservation, car availability, `probaForRandomSingleTripMode`,
  single-trip subtour modes.
- Location of an activity: coordinates, else link, else node (MATSim:
  facility, else link). Sioux Falls activities at one facility share
  coordinates, so this matches.
- Config: MATSim `subtourModeChoice` module and strategy `SubtourModeChoice`;
  mobslim strategy `subtour_mode_choice`. MATSim's per-strategy
  `disableAfterIteration` is now translated when every innovative strategy
  shares it (Sioux Falls: 2900 -> innovation off from iteration 2901).
- Gaps: `betweenAllAndFewerConstraints` behaviour and `coordDistance` are not
  implemented (Sioux Falls uses neither).
- Tests: `tests/test_subtour_mode_choice.py` (subtours incl. nested and
  repeated locations; hand-worked choice sets; MATSim's activity chains with
  the "car never teleports" check over long random walks; never car without
  availability; batch == per plan; config).
