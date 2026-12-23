"""Descriptive statistics, drift, the held-out classifier and the primary evaluation plan.

Scientific stance (also written into every output):

* One session of 20 trials is **descriptive only**. Trials of one recording share hardware,
  interference and slow drift, so trial-level random splits and trial-level significance tests
  are not valid; none is computed.
* Classification is only attempted across *sessions* (train on other validated participant
  sessions, test on the whole held-out session), never by splitting trials of one session.
* Accuracy above 50 % is not evidence by itself; the predefined decision rule is
  :func:`aggregate_primary_evaluation`.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from thought_experiment.analysis.blinding import AnalysisPlan, LabeledTrial
from thought_experiment.analysis.trial_features import FEATURE_NAMES
from thought_experiment.schedule import Task
from thought_experiment.session import SessionKind

CHANCE_LEVEL = 0.5


class StatsError(ValueError):
    """Statistics cannot be computed from the supplied data."""


# --------------------------------------------------------------------------------------
# Descriptive statistics and drift
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupStats:
    n: int
    mean: float
    std: float | None  # sample std (ddof=1); None for n < 2


@dataclass(frozen=True)
class FeatureComparison:
    feature: str
    task_a: GroupStats
    task_b: GroupStats
    mean_difference_a_minus_b: float
    standardized_difference: float | None  # Hedges g; None if undefined (n<2 or zero spread)
    significance_test: str


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    slope_per_minute: float
    total_change_over_session: float  # slope x elapsed time between first and last window
    pearson_r_with_time: float | None  # None if constant


@dataclass(frozen=True)
class DriftReport:
    n_windows: int
    elapsed_s: float
    features: list[FeatureDrift]
    task_a_time_correlation: float | None  # corr(is_task_A, time): schedule/drift confound


def _group(values: NDArray[np.float64]) -> GroupStats:
    n = int(values.size)
    if n == 0:
        raise StatsError("A task group has no trials.")
    return GroupStats(n, float(values.mean()), float(values.std(ddof=1)) if n > 1 else None)


def _hedges_g(a: NDArray[np.float64], b: NDArray[np.float64]) -> float | None:
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return None
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if not pooled > 0:
        return None
    correction = 1 - 3 / (4 * (na + nb) - 9)
    return float((a.mean() - b.mean()) / pooled * correction)


NO_TEST_NOTE = (
    "not performed: trials of one session are not independent (shared hardware, interference, "
    "drift), so a trial-level p-value would be invalid"
)


def _matrix(trials: list[LabeledTrial]) -> NDArray[np.float64]:
    return np.asarray([t.row.features.values() for t in trials], dtype=np.float64)


def compare_tasks(trials: list[LabeledTrial]) -> list[FeatureComparison]:
    """Per-feature task A vs task B description (means, spread, standardised difference)."""
    is_a: NDArray[np.bool_] = np.asarray([t.task is Task.A for t in trials], dtype=np.bool_)
    if is_a.all() or not is_a.any():
        raise StatsError("Both tasks are needed for a comparison.")
    x = _matrix(trials)
    out: list[FeatureComparison] = []
    for column, name in enumerate(FEATURE_NAMES):
        a, b = x[is_a, column], x[~is_a, column]
        out.append(
            FeatureComparison(
                feature=name,
                task_a=_group(a),
                task_b=_group(b),
                mean_difference_a_minus_b=float(a.mean() - b.mean()),
                standardized_difference=_hedges_g(a, b),
                significance_test=NO_TEST_NOTE,
            )
        )
    return out


def _corr(x: NDArray[np.float64], y: NDArray[np.float64]) -> float | None:
    if x.size < 3 or not x.std() > 0 or not y.std() > 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def measure_drift(trials: list[LabeledTrial]) -> DriftReport:
    """Linear drift of every feature over the session (all task windows, labels ignored)."""
    if len(trials) < 3:
        raise StatsError("At least three windows are needed to measure drift.")
    t_min = np.asarray([tr.row.window_start_s / 60.0 for tr in trials])
    x = _matrix(trials)
    elapsed = float(t_min.max() - t_min.min())
    features: list[FeatureDrift] = []
    for column, name in enumerate(FEATURE_NAMES):
        y = x[:, column]
        slope = float(np.polyfit(t_min, y, 1)[0]) if t_min.std() > 0 else 0.0
        features.append(FeatureDrift(name, slope, slope * elapsed, _corr(t_min, y)))
    is_a = np.asarray([tr.task is Task.A for tr in trials], dtype=np.float64)
    return DriftReport(len(trials), elapsed * 60.0, features, _corr(t_min, is_a))


# --------------------------------------------------------------------------------------
# Cross-session classifier (nearest centroid on training z-scores)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingSet:
    """Labelled feature vectors from *other* sessions, tagged with their session id."""

    session_ids: tuple[str, ...]  # one per row
    features: NDArray[np.float64]  # (n, n_features)
    is_task_a: NDArray[np.bool_]


def check_no_leakage(training_session_ids: set[str], evaluation_session_id: str) -> None:
    """The evaluation session (and thus any of its trials) must not be in the training data."""
    if evaluation_session_id in training_session_ids:
        raise StatsError(
            f"Leakage: evaluation session {evaluation_session_id} is part of the training data."
        )


def predict_nearest_centroid(training: TrainingSet, evaluation: NDArray[np.float64]) -> list[Task]:
    """Standardise with *training* statistics only; assign each row to the nearer class mean."""
    a, b = training.features[training.is_task_a], training.features[~training.is_task_a]
    if a.shape[0] == 0 or b.shape[0] == 0:
        raise StatsError("The training data must contain both tasks.")
    mean = training.features.mean(axis=0)
    scale = training.features.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    centroid_a = (a.mean(axis=0) - mean) / scale
    centroid_b = (b.mean(axis=0) - mean) / scale
    z = (evaluation - mean) / scale
    to_a = np.linalg.norm(z - centroid_a, axis=1)
    to_b = np.linalg.norm(z - centroid_b, axis=1)
    return [Task.A if da <= db else Task.B for da, db in zip(to_a, to_b, strict=True)]


def balanced_accuracy(truth: list[Task], predicted: list[Task]) -> float:
    """Mean of per-task recall (chance = 0.5 for any classifier on a two-class problem)."""
    if len(truth) != len(predicted) or not truth:
        raise StatsError("Truth and predictions must be non-empty and of equal length.")
    recalls: list[float] = []
    for task in Task:
        pairs = [p for t, p in zip(truth, predicted, strict=True) if t is task]
        if not pairs:
            raise StatsError(f"No trials of task {task.value}; balanced accuracy is undefined.")
        recalls.append(sum(p is task for p in pairs) / len(pairs))
    return sum(recalls) / len(recalls)


# --------------------------------------------------------------------------------------
# Primary evaluation plan (for later independent sessions)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HeldOutResult:
    session_id: str
    kind: SessionKind
    n_trials: int
    balanced_accuracy: float


class Verdict(StrEnum):
    NOT_EVALUABLE = "not_evaluable"
    NOT_ABOVE_CHANCE = "not_above_chance"  # negative/inconclusive; never proof of absence
    ABOVE_CHANCE_CANDIDATE = "above_chance_candidate"  # still needs independent replication


@dataclass(frozen=True)
class PrimaryEvaluation:
    verdict: Verdict
    n_participant_sessions: int
    n_control_sessions: int
    participant_mean_balanced_accuracy: float | None
    control_pooled_balanced_accuracy: float | None
    n_participant_sessions_above_chance: int
    sign_test_p_one_sided: float | None
    explanation: str
    plan: AnalysisPlan


def sign_test_p_value(successes: int, n: int) -> float:
    """One-sided exact binomial P(X >= successes) under p = 0.5."""
    if n < 1 or not 0 <= successes <= n:
        raise StatsError("Invalid sign-test counts.")
    return sum(math.comb(n, k) for k in range(successes, n + 1)) / 2**n


def aggregate_primary_evaluation(
    results: list[HeldOutResult], plan: AnalysisPlan
) -> PrimaryEvaluation:
    """The predefined decision rule over independent held-out sessions.

    ABOVE_CHANCE_CANDIDATE requires all of: at least ``min_participant_sessions`` participant
    sessions and ``min_control_sessions`` no-participant control sessions (all validated and
    held out); a one-sided exact sign test over participant sessions (balanced accuracy > 0.5)
    with p < alpha; and pooled control balanced accuracy <= ``control_max_...``. Failing the
    sample-size requirement is NOT_EVALUABLE; otherwise failing is NOT_ABOVE_CHANCE, which is
    an inconclusive/negative finding, not evidence of absence.
    """
    people = [r for r in results if r.kind is SessionKind.PARTICIPANT]
    controls = [r for r in results if r.kind is SessionKind.NO_PARTICIPANT_CONTROL]
    mean_people = float(np.mean([r.balanced_accuracy for r in people])) if people else None
    pooled_control = (
        float(
            np.average(
                [r.balanced_accuracy for r in controls], weights=[r.n_trials for r in controls]
            )
        )
        if controls
        else None
    )
    above = sum(r.balanced_accuracy > plan.chance_level for r in people)

    def result(verdict: Verdict, p: float | None, why: str) -> PrimaryEvaluation:
        return PrimaryEvaluation(
            verdict, len(people), len(controls), mean_people, pooled_control, above, p, why, plan
        )

    if len(people) < plan.min_participant_sessions or len(controls) < plan.min_control_sessions:
        return result(
            Verdict.NOT_EVALUABLE,
            None,
            f"Needs >= {plan.min_participant_sessions} participant and >= "
            f"{plan.min_control_sessions} no-participant control held-out sessions; have "
            f"{len(people)} and {len(controls)}. No claim can be made.",
        )
    p_value = sign_test_p_value(above, len(people))
    if p_value >= plan.alpha:
        return result(
            Verdict.NOT_ABOVE_CHANCE,
            p_value,
            f"Sign test p={p_value:.4f} >= alpha={plan.alpha}: no evidence of above-chance "
            "decoding (inconclusive or negative; this does not prove absence).",
        )
    if pooled_control is None or pooled_control > plan.control_max_pooled_balanced_accuracy:
        return result(
            Verdict.NOT_ABOVE_CHANCE,
            p_value,
            f"Participant sessions pass the sign test (p={p_value:.4f}) but the no-participant "
            f"controls are also above {plan.control_max_pooled_balanced_accuracy}: the effect "
            "cannot be attributed to the participant (setup or environment).",
        )
    return result(
        Verdict.ABOVE_CHANCE_CANDIDATE,
        p_value,
        f"Sign test p={p_value:.4f} < alpha={plan.alpha} with chance-level controls. This is a "
        "candidate finding only: it must be replicated with independently collected sessions "
        "and does not indicate thought transmission or a new form of energy.",
    )
