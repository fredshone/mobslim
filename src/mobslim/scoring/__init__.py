"""Scoring: turning an experienced day into a utility.

:class:`CharyparNagelScorer` follows the structure of MATSim's default
scoring function:

* Activities earn ``performing * t_typ * ln(dur / t_0)`` (hours), with
  ``t_0 = t_typ * exp(-10 h / (t_typ * priority))`` (``"uniform"``) or
  ``t_typ * exp(-1 / priority)`` (``"relative"``, MATSim's default). Below
  ``t_0`` the utility continues linearly (so very short activities are
  penalised smoothly). As in MATSim's ``calcActScore``, the activity is only
  performed while open (``opening_time``/``closing_time``; the rest is
  ``waiting``), a start after ``latest_start_time`` pays ``late_arrival``, and
  an end before ``earliest_end_time`` or a duration below ``minimal_duration``
  pays ``early_departure``.
* Overnight wrap: if the first and last activity have the same type, they
  are scored as one activity from ``last.start`` to ``first.end + day``;
  otherwise from ``0`` to ``first.end`` and from ``last.start`` to ``day``.
  A lone activity (the person left it and never arrived anywhere) is scored
  from ``0`` to its end; one that never ended (the person stayed home all
  day) scores 0, as in MATSim, where such a person has no activity events.
* Legs earn ``constant + marginal_utility_of_traveling * hours +
  (marginal_utility_of_distance + monetary_distance_rate *
  marginal_utility_of_money) * meters`` per mode, plus each used mode's
  daily constants once per day.
* A person who got stuck receives ``stuck_penalty`` on top.
* A leg that walked to and from the network (``ExperiencedLeg.walk``:
  MATSim's ``accessEgressModeToLink``) has its door-to-door time above, and
  its walks (time ``w``, distance ``d``) add, with ``walk`` the
  ``walk_mode``'s parameters::

      walk.constant + (walk.beta_travel - main.beta_travel) * w h
      + walk.beta_distance * d m

  and the walk mode's daily constants once per day, unless the person also
  has a leg of the walk mode. MATSim scores the walks as legs of their own
  (a mode's constant once per trip): the same total. A stuck leg's walks
  are not scored.
* A pt leg (one leg per trip, walks implied) earns, with ``pt`` its mode's
  parameters and ``walk`` the ``"walk"`` mode's::

      pt.constant + pt.beta_travel * in-vehicle h + waiting_pt * wait h
      + walk.beta_travel * walk h + walk.beta_distance * walk m
      + pt.beta_distance * ride m + line_switch * max(rides - 1, 0)

  where walk time is the leg's travel time minus waiting and riding. This is
  MATSim's sum over the expanded legs, without the walk mode's constant.

Pt fares (:mod:`mobslim.scoring.fares`, the scorer's ``fares``): each pt
trip's fare, capped per person and day, is paid at
``fare_factor * marginal_utility_of_money``. Tolls are not modelled.

A scorer may also implement ``score_trajectories(trajectories) -> array``,
which scores every person at once from the mobsim's arrays. The controller
uses it when present (``CharyparNagelScorer`` does, with numpy, in one pass
over all persons) and falls back to ``score`` on each
:class:`ExperiencedPlan` otherwise.

Person attributes: if ``score_trajectories`` (or ``score``) takes an
``attributes`` keyword, :func:`score_all` passes the population's
:class:`~mobslim.attributes.PersonAttributes` (or, to ``score``, the
person's attributes as a dict). ``CharyparNagelScorer`` resolves them into
:class:`~mobslim.scoring.person.PersonParams`: a parameter set per person
(per-subpopulation :class:`ScoringParams`, MATSim's ``scoringParameters``
sets with a ``subpopulation``) plus per-person overrides of any parameter
from ``person_rules`` (see :mod:`mobslim.scoring.person`).

Modules: :mod:`~mobslim.scoring.params` (parameters, field paths, compiled
tables), :mod:`~mobslim.scoring.person` (person parameters and rules),
:mod:`~mobslim.scoring.charypar_nagel` (the scorer), :mod:`~mobslim.scoring.fares`
(pt fares).
"""

import inspect
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from mobslim.attributes import PersonAttributes
from mobslim.experience import ExperiencedPlan
from mobslim.population import Population
from mobslim.scoring.charypar_nagel import CharyparNagelScorer
from mobslim.scoring.fares import DistanceClass, FareRule, Fares, ZonePrice
from mobslim.scoring.params import (
    ACT_FIELDS,
    MODE_FIELDS,
    SCALAR_FIELDS,
    ActivityParams,
    ModeParams,
    ScoringParams,
    parse_field,
)
from mobslim.scoring.person import (
    FromAttributes,
    IncomeDependentMoney,
    ModeConstants,
    PersonParams,
    PersonParamsBuilder,
    PersonScoringRule,
    Subpopulation,
    numeric_column,
    resolve_person_params,
)
from mobslim.trajectories import Trajectories

__all__ = [
    "ACT_FIELDS",
    "MODE_FIELDS",
    "SCALAR_FIELDS",
    "ActivityParams",
    "CharyparNagelScorer",
    "DistanceClass",
    "FareRule",
    "Fares",
    "FromAttributes",
    "IncomeDependentMoney",
    "ModeConstants",
    "ModeParams",
    "PersonParams",
    "PersonParamsBuilder",
    "PersonScoringRule",
    "Scorer",
    "ScoringParams",
    "ZonePrice",
    "Subpopulation",
    "apply_scores",
    "ScoreAveraging",
    "numeric_column",
    "parse_field",
    "resolve_person_params",
    "score_all",
]


@runtime_checkable
class Scorer(Protocol):
    def score(self, plan: ExperiencedPlan) -> float: ...


def _takes_attributes(fn) -> bool:
    try:
        return "attributes" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def score_all(scorer: Scorer, trajectories: Trajectories,
              attributes: Optional[PersonAttributes] = None) -> np.ndarray:
    """Score every person: vectorised if the scorer supports it.

    ``attributes`` (the population's person attributes) are passed on to
    scorers whose ``score_trajectories``/``score`` take an ``attributes``
    keyword.
    """
    batch = getattr(scorer, "score_trajectories", None)
    if batch is not None:
        if attributes is not None and _takes_attributes(batch):
            return np.asarray(batch(trajectories, attributes=attributes), dtype=float)
        return np.asarray(batch(trajectories), dtype=float)
    plans = trajectories.experienced_plans()
    if attributes is not None and _takes_attributes(scorer.score):
        return np.array([scorer.score(p, attributes=attributes.row(i))
                         for i, p in enumerate(plans)], dtype=float)
    return np.array([scorer.score(p) for p in plans], dtype=float)


def apply_scores(
    population: Population, scores: Sequence[float], learning_rate: float = 1.0
) -> Population:
    """Store each person's observed score for their selected plan.

    With ``learning_rate < 1`` the new score is averaged with the old one:
    ``(1 - learning_rate) * old + learning_rate * observed`` (MATSim's
    ``BrainExpBeta``-style learning). ``scores`` is indexed by person index.
    """
    observed = np.asarray(scores, dtype=float)
    if observed.shape != (len(population),):
        raise ValueError(f"Expected {len(population)} scores, got {len(observed)}.")
    old = population.selected_scores()
    lr = learning_rate
    new = np.where(np.isnan(old), observed, (1 - lr) * old + lr * observed)
    return population.with_selected_scores(new)


class ScoreAveraging:
    """How a plan's stored score follows its executions, as MATSim's
    ``NewScoreAssignerImpl``: before ``msa_start`` (an iteration index;
    ``None``: never), :func:`apply_scores` with ``learning_rate``; from it,
    the method of successive averages (MATSim's
    ``fractionOfIterationsToStartScoreMSA``): a plan's ``n``-th execution
    since then weighs ``1/n``, so its score is the mean of those executions
    (its first replaces the score from before). As MATSim, an unscored plan
    (a new one) takes its score without counting, so its next execution
    replaces it.

    Plans are followed by person and plan-store row, through compactions
    (:meth:`~mobslim.planstore.PlanStore.rows_from`); call :meth:`apply`
    once an iteration, in order. Stored plan scores are then MATSim's plan
    scores (``output_plans``, ``scorestats``); the scores of one iteration's
    executions (MATSim's experienced plans) are the ``scores`` passed in."""

    def __init__(self, learning_rate: float = 1.0, msa_start: Optional[int] = None):
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1].")
        if msa_start is not None and msa_start < 0:
            raise ValueError("msa_start must be >= 0.")
        self.learning_rate = float(learning_rate)
        self.msa_start = msa_start
        self._token = None  # the plan store lineage the keys refer to
        self._keys = np.zeros(0, dtype=np.int64)  # person << 32 | row, sorted
        self._counts = np.zeros(0, dtype=np.int64)

    def apply(self, population: Population, scores: Sequence[float],
              iteration: int) -> Population:
        """``population`` with each person's selected plan scored."""
        if self.msa_start is None or iteration < self.msa_start:
            return apply_scores(population, scores, self.learning_rate)
        observed = np.asarray(scores, dtype=float)
        if observed.shape != (len(population),):
            raise ValueError(f"Expected {len(population)} scores, got {len(observed)}.")
        self._follow(population.plans)
        n = len(population)
        persons = np.arange(n, dtype=np.int64)
        rows = population.plan_ids[persons, population.selected].astype(np.int64)
        keys = (persons << 32) | rows
        old = population.selected_scores()
        pos = np.searchsorted(self._keys, keys)
        found = pos < len(self._keys)
        found[found] = self._keys[pos[found]] == keys[found]
        counts = np.zeros(n, dtype=np.int64)
        counts[found] = self._counts[pos[found]]
        scored = ~np.isnan(old)
        alpha = 1.0 / (counts + 1)
        new = np.where(scored, alpha * observed + (1 - alpha) * old, observed)
        # count the scored plans' executions (MATSim counts no first score)
        counts = counts + 1
        merged = np.concatenate([self._keys[~np.isin(self._keys, keys[scored])], keys[scored]])
        values = np.concatenate([self._counts[~np.isin(self._keys, keys[scored])],
                                 counts[scored]])
        order = np.argsort(merged, kind="stable")
        self._keys, self._counts = merged[order], values[order]
        return population.with_selected_scores(new)

    def _follow(self, store) -> None:
        """Re-key the counts to ``store``'s rows (the same lineage, or one
        compacted or branched from the last one seen)."""
        token = store.token
        if self._token is None or token == self._token:
            self._token = token
            return
        try:
            rows = store.rows_from(self._token)
        except KeyError:
            raise RuntimeError(
                "ScoreAveraging lost track of the plans: the plan store was rebuilt more "
                "than ORIGIN_DEPTH times since the last iteration.") from None
        self._token = token
        if rows is None or not len(self._keys):
            return
        old_rows = self._keys & 0xFFFFFFFF
        persons = self._keys >> 32
        # new row i was old row rows[i]: invert
        new_of_old = np.full(int(max(rows.max(initial=-1), old_rows.max(initial=-1))) + 1, -1,
                             dtype=np.int64)
        had = rows >= 0  # (-1: a row with no ancestor there)
        new_of_old[rows[had]] = np.flatnonzero(had)
        mapped = new_of_old[old_rows]
        keep = mapped >= 0
        keys = (persons[keep] << 32) | mapped[keep]
        order = np.argsort(keys, kind="stable")
        self._keys, self._counts = keys[order], self._counts[keep][order]
