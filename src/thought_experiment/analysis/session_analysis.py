"""Blinded, per-session analysis workflow (extract -> lock -> unblind) for Experiment 002.

Output directory: ``<results>/experiment-002/<session-id>/``::

    trial_features.csv     blinded features (opaque IDs, no labels)        [extract]
    blinding_key.json      opaque ID -> trial / task (separate file)       [extract]
    predictions.csv        predictions made before unblinding (if any)     [lock]
    analysis_lock.json     hashes of plan, dataset and predictions         [lock]
    analysis_summary.json  descriptive statistics, drift, classification   [unblind]
    trial_features.png, drift.png                                          [unblind]
    heldout_result.json    input of the cross-session primary evaluation   [unblind]

Every file is created exclusively: nothing is overwritten, so the analysis cannot be quietly
re-run with different parameters after labels were seen.
"""

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from thought_experiment.acquisition import HostSecond, parse_acquisition_record
from thought_experiment.alignment import (
    SampleWindow,
    plan_windows,
    require_alignment,
)
from thought_experiment.analysis.blinding import (
    DATASET_FILE,
    KEY_FILE,
    LOCK_FILE,
    PREDICTIONS_FILE,
    AnalysisPlan,
    BlindedDataset,
    LabeledDataset,
    LabeledTrial,
    blind_measurements,
    default_plan,
    read_dataset,
    unblind_session,
    write_dataset,
    write_key,
    write_lock,
    write_predictions,
)
from thought_experiment.analysis.trial_features import FEATURE_NAMES, extract_measurements
from thought_experiment.analysis.trial_plots import plot_drift, plot_trial_features
from thought_experiment.analysis.trial_stats import (
    CHANCE_LEVEL,
    DriftReport,
    FeatureComparison,
    GroupStats,
    HeldOutResult,
    TrainingSet,
    balanced_accuracy,
    check_no_leakage,
    compare_tasks,
    measure_drift,
    predict_nearest_centroid,
)
from thought_experiment.io.summary_writer import write_json
from thought_experiment.registry import experiment_dir, sha256_file
from thought_experiment.schedule import IntervalKind, ProtocolConfig, Task
from thought_experiment.session import (
    AlignmentStatus,
    SessionBundle,
    SessionKind,
    list_session_ids,
    load_session,
    now_utc,
    results_dir,
)
from thought_experiment.session_recording import recording_path
from thought_experiment.strict_table import StrictTable

SUMMARY_FILE = "analysis_summary.json"
HELDOUT_FILE = "heldout_result.json"
SCHEMA_VERSION = 1
UNITS_NOTE = (
    "All powers are relative (dB re 1 FS^2 or FS^2/Hz; FS = ADC full scale). The receiver is "
    "not calibrated: nothing here is an absolute power such as dBm."
)
LIMITATIONS: tuple[str, ...] = (
    "Exploratory pilot. There is no established evidence that RF antennas can detect or decode "
    "thoughts; a difference between tasks is not evidence of a new form of energy.",
    "Alignment between SDR++ and the controller relies on a manual marker with an operator-"
    "declared (not measured) uncertainty; guard intervals discard samples near every boundary.",
    "Trials within one recording share hardware, interference and slow drift; trial-level "
    "significance tests and trial-level random train/test splits are invalid and not computed.",
    "Wi-Fi traffic, phones, computers, USB and mains pickup, and receiver gain/temperature "
    "drift can all vary with time and with the operator's presence; the no-participant control "
    "run exists to expose them.",
    "A negative or inconclusive result is a valid outcome and is reported as such.",
)


class AnalysisError(ValueError):
    """The analysis cannot proceed."""


class ClassificationStatus(StrEnum):
    BLOCKED_ALIGNMENT_NOT_VALIDATED = "blocked_alignment_not_validated"
    NOT_PERFORMED_NO_TRAINING_SESSIONS = "not_performed_no_training_sessions"
    PERFORMED = "performed"


@dataclass(frozen=True)
class SkippedWindow:
    interval_index: int
    trial_id: str | None
    kind: IntervalKind
    reason: str


@dataclass(frozen=True)
class ExtractionReport:
    session_id: str
    n_windows_planned: int
    n_windows_extracted: int
    skipped: list[SkippedWindow]
    results_dir: Path
    guard_s_each_edge: float


@dataclass(frozen=True)
class ClassificationReport:
    status: ClassificationStatus
    reason: str
    training_session_ids: list[str]
    skipped_training_sessions: list[str]
    n_test_trials: int | None
    balanced_accuracy: float | None
    chance_level: float
    exploratory: bool
    note: str


@dataclass(frozen=True)
class RestComparison:
    feature: str
    rest: GroupStats
    task: GroupStats


@dataclass(frozen=True)
class AlignmentSummary:
    status: AlignmentStatus
    method: str
    declared_uncertainty_s: float
    guard_s_each_edge: float
    validation_evidence: str | None
    checks: list[str]


@dataclass(frozen=True)
class SessionAnalysisSummary:
    schema_version: int
    experiment_id: str
    session_id: str
    generated_utc: str
    session_kind: SessionKind
    recording_file: str
    recording_sha256: str
    units_note: str
    protocol: ProtocolConfig
    alignment: AlignmentSummary
    plan: AnalysisPlan
    n_windows_planned: int
    n_task_trials: int
    n_rest_windows: int
    skipped_windows: list[SkippedWindow]
    n_windows_with_quality_flags: int
    operator_notes: list[str]
    task_comparison: list[FeatureComparison]
    rest_comparison: list[RestComparison] | None
    drift: DriftReport
    classification: ClassificationReport
    limitations: list[str]
    warnings: list[str]


# --------------------------------------------------------------------------------------
# Step 1: extract (blinded)
# --------------------------------------------------------------------------------------


def _windows(bundle: SessionBundle) -> tuple[list[SampleWindow], float]:
    recording = bundle.session.recording
    alignment = require_alignment(bundle.session, AlignmentStatus.CONSISTENCY_CHECKED)
    if recording is None:
        raise AnalysisError("No recording.")
    windows = plan_windows(
        bundle,
        sample_rate_hz=recording.sample_rate_hz,
        n_samples=recording.n_samples,
        uncertainty_s=alignment.declared_uncertainty_s,
        acquisition=recording.acquisition,
    )
    return (
        windows,
        alignment.declared_uncertainty_s + bundle.schedule.protocol.transition_exclusion_s,
    )


def extract_session(
    data_root: Path,
    processed_root: Path,
    results_root: Path,
    experiment_id: str,
    session_id: str,
    *,
    blinding_seed: int,
) -> ExtractionReport:
    """Compute features for every usable guarded window and write the blinded dataset + key."""
    bundle = load_session(processed_root, experiment_id, session_id)
    recording = bundle.session.recording
    center = bundle.session.environment.center_frequency_hz
    windows, guard = _windows(bundle)
    if recording is None or center is None:
        raise AnalysisError(f"{session_id} needs a recording and a known centre frequency.")
    path = recording_path(data_root, bundle)  # re-verifies SHA-256
    measurements = extract_measurements(
        path, windows, sample_rate_hz=recording.sample_rate_hz, center_frequency_hz=center
    )
    if not any(m.window.kind is IntervalKind.TASK for m in measurements):
        raise AnalysisError("No usable task windows remain after the guard intervals.")
    dataset, key = blind_measurements(session_id, measurements, blinding_seed)
    out = results_dir(results_root, experiment_id, session_id)
    write_dataset(dataset, out / DATASET_FILE)
    write_key(key, out / KEY_FILE)
    skipped = [
        SkippedWindow(w.interval_index, w.trial_id, w.kind, w.reason or "")
        for w in windows
        if not w.usable
    ]
    return ExtractionReport(session_id, len(windows), len(measurements), skipped, out, guard)


# --------------------------------------------------------------------------------------
# Step 2: lock (plan + predictions, before labels are read)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingSelection:
    training: TrainingSet | None
    used: list[str]
    skipped: list[str]


def build_training_set(
    processed_root: Path, results_root: Path, experiment_id: str, evaluation_session_id: str
) -> TrainingSelection:
    """Labelled data of *other*, already-unblinded, validated participant sessions."""
    ids: list[str] = []
    rows: list[tuple[float, ...]] = []
    is_a: list[bool] = []
    used: list[str] = []
    skipped: list[str] = []
    for other in list_session_ids(processed_root, experiment_id):
        if other == evaluation_session_id:
            continue
        session = load_session(processed_root, experiment_id, other).session
        out = results_dir(results_root, experiment_id, other)
        recording = session.recording
        if session.kind is not SessionKind.PARTICIPANT:
            skipped.append(f"{other}: not a participant session")
        elif recording is None or recording.alignment.status is not AlignmentStatus.VALIDATED:
            skipped.append(f"{other}: alignment not validated")
        elif not (out / SUMMARY_FILE).is_file():
            skipped.append(f"{other}: not analysed/unblinded yet")
        else:
            labeled, _, _ = unblind_session(out)
            for trial in labeled.trials:
                ids.append(other)
                rows.append(trial.row.features.values())
                is_a.append(trial.task is Task.A)
            used.append(other)
    if not used:
        return TrainingSelection(None, [], skipped)
    training = TrainingSet(
        tuple(ids),
        np.asarray(rows, dtype=np.float64),
        np.asarray(is_a, dtype=np.bool_),
    )
    check_no_leakage(set(training.session_ids), evaluation_session_id)
    return TrainingSelection(training, used, skipped)


def lock_session(
    processed_root: Path, results_root: Path, experiment_id: str, session_id: str
) -> Path:
    """Fix the plan and predictions *without reading labels*, then write the lock file."""
    bundle = load_session(processed_root, experiment_id, session_id)
    out = results_dir(results_root, experiment_id, session_id)
    dataset = read_dataset(out / DATASET_FILE)
    predictions_path: Path | None = None
    status = bundle.session.recording.alignment.status if bundle.session.recording else None
    if status is AlignmentStatus.VALIDATED:
        selection = build_training_set(processed_root, results_root, experiment_id, session_id)
        if selection.training is not None:
            predictions_path = out / PREDICTIONS_FILE
            write_predictions(_predict(selection.training, dataset), predictions_path)
    write_lock(
        out / LOCK_FILE,
        session_id=session_id,
        locked_utc=now_utc(),
        plan=default_plan(),
        dataset_path=out / DATASET_FILE,
        predictions_path=predictions_path,
    )
    return out / LOCK_FILE


def _predict(training: TrainingSet, dataset: BlindedDataset) -> dict[str, Task]:
    rows = [r for r in dataset.rows if r.window_kind is IntervalKind.TASK]
    matrix: NDArray[np.float64] = np.asarray([r.features.values() for r in rows], dtype=np.float64)
    predicted = predict_nearest_centroid(training, matrix)
    return {row.opaque_id: task for row, task in zip(rows, predicted, strict=True)}


# --------------------------------------------------------------------------------------
# Step 3: unblind and report
# --------------------------------------------------------------------------------------


def _classification(
    bundle: SessionBundle,
    labeled: LabeledDataset,
    predictions: dict[str, Task],
    selection: TrainingSelection,
) -> ClassificationReport:
    status = bundle.session.recording.alignment.status if bundle.session.recording else None
    base = {"training_session_ids": selection.used, "skipped_training_sessions": selection.skipped}
    if status is not AlignmentStatus.VALIDATED:
        return ClassificationReport(
            ClassificationStatus.BLOCKED_ALIGNMENT_NOT_VALIDATED,
            "Automated classification is blocked until the alignment is validated "
            "(`sessions validate-alignment`); consistency checks alone cannot show that the "
            "uncertainty bound holds.",
            n_test_trials=None,
            balanced_accuracy=None,
            chance_level=CHANCE_LEVEL,
            exploratory=True,
            note="Descriptive statistics only.",
            **base,
        )
    if not predictions:
        return ClassificationReport(
            ClassificationStatus.NOT_PERFORMED_NO_TRAINING_SESSIONS,
            "No other validated, unblinded participant session exists to train on. Splitting "
            "the trials of this one session would leak drift and shared interference.",
            n_test_trials=None,
            balanced_accuracy=None,
            chance_level=CHANCE_LEVEL,
            exploratory=True,
            note="Single-session pilot: descriptive and exploratory only; no classifier claim.",
            **base,
        )
    truth = [t.task for t in labeled.trials]
    predicted = [predictions[t.row.opaque_id] for t in labeled.trials]
    return ClassificationReport(
        ClassificationStatus.PERFORMED,
        "Trained on other sessions only; predictions were locked before unblinding.",
        n_test_trials=len(truth),
        balanced_accuracy=balanced_accuracy(truth, predicted),
        chance_level=CHANCE_LEVEL,
        exploratory=True,
        note=(
            "Exploratory. Balanced accuracy above 0.5 is not significance; use "
            "`sessions evaluate` (predefined plan over independent sessions)."
        ),
        **base,
    )


def _rest_comparison(labeled: LabeledDataset) -> list[RestComparison] | None:
    if not labeled.rest_rows:
        return None
    rest = np.asarray([r.features.values() for r in labeled.rest_rows], dtype=np.float64)
    task = np.asarray([t.row.features.values() for t in labeled.trials], dtype=np.float64)
    out: list[RestComparison] = []
    for column, name in enumerate(FEATURE_NAMES):
        out.append(RestComparison(name, _stats(rest[:, column]), _stats(task[:, column])))
    return out


def _stats(values: NDArray[np.float64]) -> GroupStats:
    n = int(values.size)
    return GroupStats(n, float(values.mean()), float(values.std(ddof=1)) if n > 1 else None)


HOST_DIFFERENCE_WARNING_FRACTION = 0.25  # a heuristic flag, not a statistical test


def _host_activity_warnings(
    data_root: Path, bundle: SessionBundle, windows: list[SampleWindow]
) -> list[str]:
    """Acquisition load (CPU, disk write time, queue depth) per task, as a confound diagnostic.

    The recorder does identical work whatever the participant is doing, but the host is never
    perfectly quiet; if its load differed between the two tasks, a task difference in the RF
    features could be an artifact of that load. The per-second values come from the sidecar.
    """
    recording = bundle.session.recording
    if recording is None or recording.acquisition is None:
        return []
    link = recording.acquisition
    path = experiment_dir(data_root, bundle.session.experiment_id) / link.sidecar_file
    try:
        if sha256_file(path) != link.sidecar_sha256:
            return [f"Acquisition sidecar {link.sidecar_file} differs from its registered SHA-256."]
        record = parse_acquisition_record(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        return [f"Acquisition sidecar {link.sidecar_file} could not be read: {exc}"]
    warnings: list[str] = []
    if link.dropped_samples:
        warnings.append(
            f"{link.dropped_samples} samples were dropped during acquisition; windows overlapping "
            "them were excluded."
        )
    by_second = {h.second: h for h in record.host_activity}
    rate = recording.sample_rate_hz
    per_task: dict[Task, list[HostSecond]] = {}
    for window in windows:
        if window.usable and window.task is not None:
            seconds = range(window.start_sample // rate, (window.end_sample - 1) // rate + 1)
            per_task.setdefault(window.task, []).extend(
                by_second[s] for s in seconds if s in by_second
            )
    means: dict[Task, tuple[float, float, float]] = {}
    for task, rows in per_task.items():
        if rows:
            means[task] = (
                float(np.mean([r.cpu_fraction for r in rows])),
                float(np.mean([r.max_write_ms for r in rows])),
                float(np.mean([r.max_queue_depth for r in rows])),
            )
    if Task.A not in means or Task.B not in means:
        return [*warnings, "Host activity could not be compared between the tasks."]
    a, b = means[Task.A], means[Task.B]
    names = ("CPU s per s", "max write ms", "queue depth")
    summary = "; ".join(
        f"{name}: A {x:.4g} vs B {y:.4g}" for name, x, y in zip(names, a, b, strict=True)
    )
    differing = [
        name
        for name, x, y in zip(names, a, b, strict=True)
        if abs(x - y) > HOST_DIFFERENCE_WARNING_FRACTION * max(x, y, 1e-12)
    ]
    if differing:
        warnings.append(
            f"Host activity differs by more than {HOST_DIFFERENCE_WARNING_FRACTION:.0%} between "
            f"tasks ({', '.join(differing)}); acquisition load could be mistaken for a task "
            f"effect. {summary}."
        )
    else:
        warnings.append(f"Host activity during acquisition was similar for both tasks. {summary}.")
    return warnings


def _warnings(
    bundle: SessionBundle, trials: list[LabeledTrial], skipped: list[SkippedWindow]
) -> list[str]:
    session = bundle.session
    warnings: list[str] = []
    if session.recording and session.recording.alignment.status is not AlignmentStatus.VALIDATED:
        warnings.append("Alignment is only consistency-checked, not validated.")
    flagged = [t.trial_id for t in trials if t.row.flags]
    if flagged:
        warnings.append(f"Quality flags (clipping / DC offset) on trials: {', '.join(flagged)}.")
    if session.operator_notes:
        warnings.append("The operator noted possible interference or artifacts (see notes).")
    if any(s.kind is IntervalKind.REST for s in skipped):
        warnings.append(
            "Rest windows between trials are too short after the guard intervals and were not "
            "analysed; task windows cannot be compared with rest."
        )
    if session.environment.unknown_fields:
        warnings.append(
            "Unknown environment values: " + ", ".join(session.environment.unknown_fields) + "."
        )
    if not session.participant_present:
        warnings.append(
            "No-participant control run: any task 'effect' here reflects setup, environment or "
            "analysis artifacts."
        )
    return warnings


def unblind_and_report(
    data_root: Path,
    processed_root: Path,
    results_root: Path,
    experiment_id: str,
    session_id: str,
) -> SessionAnalysisSummary:
    """Verify the lock, unblind, compute statistics/figures and write the summary."""
    bundle = load_session(processed_root, experiment_id, session_id)
    recording = bundle.session.recording
    if recording is None:
        raise AnalysisError(f"{session_id} has no recording.")
    out = results_dir(results_root, experiment_id, session_id)
    labeled, _, predictions = unblind_session(out)
    if labeled.session_id != session_id:
        raise AnalysisError("The results directory belongs to a different session.")
    trials = list(labeled.trials)
    selection = build_training_set(processed_root, results_root, experiment_id, session_id)
    classification = _classification(bundle, labeled, predictions, selection)

    windows, guard = _windows(bundle)
    skipped = [
        SkippedWindow(w.interval_index, w.trial_id, w.kind, w.reason or "")
        for w in windows
        if not w.usable
    ]
    alignment = recording.alignment
    summary = SessionAnalysisSummary(
        schema_version=SCHEMA_VERSION,
        experiment_id=experiment_id,
        session_id=session_id,
        generated_utc=now_utc(),
        session_kind=bundle.session.kind,
        recording_file=recording.file_name,
        recording_sha256=recording.sha256,
        units_note=UNITS_NOTE,
        protocol=bundle.schedule.protocol,
        alignment=AlignmentSummary(
            status=alignment.status,
            method=alignment.method.value,
            declared_uncertainty_s=alignment.declared_uncertainty_s,
            guard_s_each_edge=guard,
            validation_evidence=None
            if alignment.validation is None
            else alignment.validation.evidence,
            checks=[
                f"{'PASS' if c.passed else 'FAIL'} {c.name}: {c.detail}" for c in alignment.checks
            ],
        ),
        plan=default_plan(),
        n_windows_planned=len(windows),
        n_task_trials=len(trials),
        n_rest_windows=len(labeled.rest_rows),
        skipped_windows=skipped,
        n_windows_with_quality_flags=sum(1 for t in trials if t.row.flags),
        operator_notes=list(bundle.session.operator_notes),
        task_comparison=compare_tasks(trials),
        rest_comparison=_rest_comparison(labeled),
        drift=measure_drift(trials),
        classification=classification,
        limitations=list(LIMITATIONS),
        warnings=[
            *_warnings(bundle, trials, skipped),
            *_host_activity_warnings(data_root, bundle, windows),
        ],
    )
    write_json(summary, out / SUMMARY_FILE)  # written first: marks the session as unblinded
    plot_trial_features(trials, session_id, out / "trial_features.png")
    plot_drift(trials, summary.drift, session_id, out / "drift.png")
    if classification.balanced_accuracy is not None and classification.n_test_trials is not None:
        write_json(
            HeldOutResult(
                session_id,
                bundle.session.kind,
                classification.n_test_trials,
                classification.balanced_accuracy,
            ),
            out / HELDOUT_FILE,
        )
    return summary


# --------------------------------------------------------------------------------------
# Cross-session primary evaluation
# --------------------------------------------------------------------------------------


def read_heldout(path: Path) -> HeldOutResult:
    try:
        table = StrictTable.from_object(
            json.loads(path.read_text("utf-8")), "heldout", AnalysisError
        )
        kind = SessionKind(table.require_str("kind"))
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        raise AnalysisError(f"{path} is missing or malformed: {exc}") from exc
    result = HeldOutResult(
        table.require_str("session_id"),
        kind,
        table.require_int("n_trials"),
        table.require_float("balanced_accuracy"),
    )
    table.finish()
    return result


def collect_heldout_results(
    processed_root: Path, results_root: Path, experiment_id: str
) -> list[HeldOutResult]:
    found: list[HeldOutResult] = []
    for session_id in list_session_ids(processed_root, experiment_id):
        path = results_dir(results_root, experiment_id, session_id) / HELDOUT_FILE
        if path.is_file():
            found.append(read_heldout(path))
    return found
