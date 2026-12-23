"""Descriptive statistics, drift, classifier metric and the predefined primary evaluation."""

import numpy as np
import pytest

from thought_experiment.analysis.blinding import BlindedRow, LabeledTrial, default_plan
from thought_experiment.analysis.trial_features import FEATURE_NAMES, TrialFeatures
from thought_experiment.analysis.trial_stats import (
    HeldOutResult,
    StatsError,
    Verdict,
    aggregate_primary_evaluation,
    balanced_accuracy,
    compare_tasks,
    measure_drift,
    sign_test_p_value,
)
from thought_experiment.schedule import IntervalKind, Task
from thought_experiment.session import SessionKind

PLAN = default_plan()


def trial(index: int, task: Task, value: float, *, start_s: float | None = None) -> LabeledTrial:
    row = BlindedRow(
        opaque_id=f"w{index:012x}",
        window_kind=IntervalKind.TASK,
        window_start_s=float(index * 20) if start_s is None else start_s,
        window_duration_s=10.0,
        features=TrialFeatures.from_values(tuple(value + 0.01 * k for k in range(5))),
        n_segments=100,
        flags=(),
    )
    return LabeledTrial(row, f"T{index + 1:02d}", task)


def test_zero_effect_is_reported_as_zero_and_never_as_significant() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(size=10)
    trials = [trial(i, Task.A, float(noise[i])) for i in range(10)]
    trials += [trial(10 + i, Task.B, float(noise[i])) for i in range(10)]  # identical values
    for comparison in compare_tasks(trials):
        assert comparison.mean_difference_a_minus_b == pytest.approx(0.0, abs=1e-12)
        assert comparison.standardized_difference == pytest.approx(0.0, abs=1e-9)
        assert comparison.task_a.n == comparison.task_b.n == 10
        assert "not performed" in comparison.significance_test


def test_negative_difference_and_constant_features_are_handled() -> None:
    trials = [trial(i, Task.A, 1.0 + 0.1 * (i % 3)) for i in range(6)]
    trials += [trial(6 + i, Task.B, 2.0 + 0.1 * (i % 3)) for i in range(6)]
    first = compare_tasks(trials)[0]
    assert first.feature == FEATURE_NAMES[0]
    assert first.mean_difference_a_minus_b == pytest.approx(-1.0)
    assert first.standardized_difference is not None
    assert first.standardized_difference < -5
    constant = [trial(i, Task.A, 1.0) for i in range(3)] + [
        trial(3 + i, Task.B, 1.0) for i in range(3)
    ]
    assert compare_tasks(constant)[0].standardized_difference is None  # zero spread: undefined


def test_missing_task_labels_are_an_error() -> None:
    with pytest.raises(StatsError, match="Both tasks"):
        compare_tasks([trial(i, Task.A, 1.0) for i in range(4)])
    with pytest.raises(StatsError, match="three windows"):
        measure_drift([trial(0, Task.A, 1.0), trial(1, Task.B, 1.0)])


def test_linear_drift_is_measured_independent_of_labels() -> None:
    trials = [trial(i, Task.A if i % 2 else Task.B, 0.5 * (i * 20 / 60.0)) for i in range(12)]
    report = measure_drift(trials)
    assert report.features[0].slope_per_minute == pytest.approx(0.5)
    assert report.features[0].pearson_r_with_time == pytest.approx(1.0)
    assert report.features[0].total_change_over_session == pytest.approx(0.5 * 11 * 20 / 60)
    assert report.n_windows == 12


def test_task_order_confounded_with_time_is_visible() -> None:
    blocked = [trial(i, Task.A if i < 6 else Task.B, 1.0) for i in range(12)]
    assert measure_drift(blocked).task_a_time_correlation == pytest.approx(-0.8660, abs=0.01)


def test_balanced_accuracy_has_chance_at_one_half() -> None:
    truth = [Task.A] * 5 + [Task.B] * 5
    assert balanced_accuracy(truth, truth) == 1.0
    assert balanced_accuracy(truth, [Task.B] * 5 + [Task.A] * 5) == 0.0  # below chance is reported
    assert balanced_accuracy(truth, [Task.A] * 10) == 0.5  # constant guess = chance
    skewed = [Task.A] * 9 + [Task.B]
    assert balanced_accuracy(skewed, [Task.A] * 10) == 0.5  # unlike plain accuracy (0.9)
    with pytest.raises(StatsError, match="No trials of task B"):
        balanced_accuracy([Task.A] * 3, [Task.A] * 3)
    with pytest.raises(StatsError, match="non-empty"):
        balanced_accuracy([], [])


def test_sign_test_p_values_are_exact() -> None:
    assert sign_test_p_value(5, 5) == pytest.approx(1 / 32)
    assert sign_test_p_value(0, 5) == 1.0
    assert sign_test_p_value(4, 5) == pytest.approx(6 / 32)
    with pytest.raises(StatsError):
        sign_test_p_value(6, 5)


def results(kind: SessionKind, accuracies: list[float], first: int = 1) -> list[HeldOutResult]:
    return [
        HeldOutResult(f"session-{first + i:03d}", kind, 20, a) for i, a in enumerate(accuracies)
    ]


def test_too_few_sessions_is_not_evaluable_whatever_the_accuracy() -> None:
    perfect = results(SessionKind.PARTICIPANT, [1.0] * 4)
    controls = results(SessionKind.NO_PARTICIPANT_CONTROL, [0.5, 0.5], first=10)
    outcome = aggregate_primary_evaluation([*perfect, *controls], PLAN)
    assert outcome.verdict is Verdict.NOT_EVALUABLE
    assert outcome.sign_test_p_one_sided is None
    assert aggregate_primary_evaluation([], PLAN).verdict is Verdict.NOT_EVALUABLE
    no_controls = aggregate_primary_evaluation(results(SessionKind.PARTICIPANT, [0.9] * 6), PLAN)
    assert no_controls.verdict is Verdict.NOT_EVALUABLE


def test_at_chance_zero_and_below_chance_results_are_negative_findings() -> None:
    controls = results(SessionKind.NO_PARTICIPANT_CONTROL, [0.5, 0.5], first=10)
    for accuracies in ([0.5] * 6, [0.0] * 6, [0.3, 0.4, 0.45, 0.5, 0.35, 0.55]):
        outcome = aggregate_primary_evaluation(
            [*results(SessionKind.PARTICIPANT, accuracies), *controls], PLAN
        )
        assert outcome.verdict is Verdict.NOT_ABOVE_CHANCE
        assert outcome.sign_test_p_one_sided is not None
        assert "does not prove absence" in outcome.explanation


def test_all_participants_above_chance_with_chance_controls_is_only_a_candidate() -> None:
    controls = results(SessionKind.NO_PARTICIPANT_CONTROL, [0.5, 0.45], first=10)
    outcome = aggregate_primary_evaluation(
        [*results(SessionKind.PARTICIPANT, [0.7] * 6), *controls], PLAN
    )
    assert outcome.verdict is Verdict.ABOVE_CHANCE_CANDIDATE
    assert outcome.sign_test_p_one_sided == pytest.approx(1 / 64)
    assert "replicated" in outcome.explanation
    assert "thought transmission" in outcome.explanation


def test_above_chance_controls_void_the_participant_result() -> None:
    controls = results(SessionKind.NO_PARTICIPANT_CONTROL, [0.8, 0.9], first=10)
    outcome = aggregate_primary_evaluation(
        [*results(SessionKind.PARTICIPANT, [0.7] * 6), *controls], PLAN
    )
    assert outcome.verdict is Verdict.NOT_ABOVE_CHANCE
    assert "cannot be attributed to the participant" in outcome.explanation


def test_five_of_six_sessions_above_chance_is_not_enough() -> None:
    controls = results(SessionKind.NO_PARTICIPANT_CONTROL, [0.5, 0.5], first=10)
    outcome = aggregate_primary_evaluation(
        [*results(SessionKind.PARTICIPANT, [0.7] * 5 + [0.4]), *controls], PLAN
    )
    assert outcome.n_participant_sessions_above_chance == 5
    assert outcome.verdict is Verdict.NOT_ABOVE_CHANCE  # p = 7/64 >= 0.05
