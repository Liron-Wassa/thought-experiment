"""Alignment, guard intervals and the session-to-recording association."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.sim import (
    EXPERIMENT,
    SMALL_PROTOCOL,
    completed_session,
    prepare,
    sdrpp_name,
    write_session_recording,
)
from tests.synthetic import TEST_FS
from thought_experiment.alignment import (
    AlignmentError,
    RecordingFacts,
    actual_interval_timings,
    alignment_status,
    build_alignment,
    controller_span_s,
    evaluate_checks,
    parse_center_frequency_hz,
    plan_windows,
    require_alignment,
    validated_alignment,
)
from thought_experiment.config import Condition
from thought_experiment.registry import (
    ChecksumMismatchError,
    RecordingDetails,
    import_recording,
    load_experiment,
    verify_experiment,
)
from thought_experiment.schedule import IntervalKind
from thought_experiment.session import (
    AlignmentStatus,
    SessionError,
    load_session,
)
from thought_experiment.session_recording import (
    recording_path,
    register_session_recording,
    validate_session_alignment,
)

GUARD_S = SMALL_PROTOCOL.guard_s  # 0.5 s uncertainty + 0.25 s transition


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_windows_exclude_the_guard_at_both_edges_of_every_interval(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=0.5)
    tasks = [w for w in windows if w.kind is IntervalKind.TASK]
    assert len(tasks) == 4
    assert len(windows) == 4 + 3
    for window, timing in zip(
        tasks,
        [t for t in actual_interval_timings(bundle) if t.interval.kind is IntervalKind.TASK],
        strict=True,
    ):
        assert window.start_sample == round((timing.start_s + GUARD_S) * TEST_FS)
        assert window.end_sample == round((timing.end_s - GUARD_S) * TEST_FS)
        assert window.nominal_start_sample < window.start_sample
        assert window.end_sample < window.nominal_end_sample
        assert window.usable
        assert window.n_samples / TEST_FS == pytest.approx(4.0 - 2 * GUARD_S)


def test_short_rests_and_windows_beyond_the_recording_are_flagged_not_guessed(
    tmp_path: Path,
) -> None:
    bundle = completed_session(tmp_path)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=0.5)
    rests = [w for w in windows if w.kind is IntervalKind.REST]
    assert rests
    assert all(not w.usable for w in rests)
    assert all("remain after discarding" in (w.reason or "") for w in rests)
    short = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=8 * TEST_FS, uncertainty_s=0.5)
    reasons = {w.reason for w in short if w.kind is IntervalKind.TASK and not w.usable}
    assert "window extends beyond the recording" in reasons


def test_larger_declared_uncertainty_shrinks_windows(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    wide = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=1.2)
    task = next(w for w in wide if w.kind is IntervalKind.TASK)
    assert task.n_samples / TEST_FS == pytest.approx(4.0 - 2 * (1.2 + 0.25))


def _facts(bundle_name: str, seconds: float, rate: int = TEST_FS) -> RecordingFacts:
    return RecordingFacts(bundle_name, rate, round(seconds * rate))


def test_consistent_recording_passes_every_check(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    span = controller_span_s(bundle.session)
    checks = evaluate_checks(bundle, _facts(sdrpp_name(bundle), span), 0.5)
    assert {c.name for c in checks} == {
        "sample_rate",
        "center_frequency",
        "file_name_time",
        "duration_vs_controller_span",
        "covers_analysed_intervals",
    }
    assert all(c.passed for c in checks)
    alignment = build_alignment(checks, 0.5)
    assert alignment.status is AlignmentStatus.CONSISTENCY_CHECKED
    assert alignment.validation is None


@pytest.mark.parametrize(
    ("name_suffix", "seconds_delta", "rate", "failing"),
    [
        ("", 0.0, 44_100, "sample_rate"),
        ("", 7.0, TEST_FS, "duration_vs_controller_span"),
        ("", -20.0, TEST_FS, "covers_analysed_intervals"),
        ("freq", 0.0, TEST_FS, "center_frequency"),
        ("time", 0.0, TEST_FS, "file_name_time"),
        ("junk", 0.0, TEST_FS, "file_name_time"),
    ],
)
def test_implausible_or_ambiguous_recordings_are_rejected(
    tmp_path: Path, name_suffix: str, seconds_delta: float, rate: int, failing: str
) -> None:
    bundle = completed_session(tmp_path)
    name = {
        "freq": sdrpp_name(bundle, center_hz=150_100_000),
        "time": sdrpp_name(bundle).replace("10-00-00", "11-30-00"),
        "junk": "recording.wav",
    }.get(name_suffix, sdrpp_name(bundle))
    facts = _facts(name, controller_span_s(bundle.session) + seconds_delta, rate)
    with pytest.raises(AlignmentError, match=failing):
        build_alignment(evaluate_checks(bundle, facts, 0.5), 0.5)


def test_unknown_expected_environment_makes_association_ambiguous(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    env = replace(bundle.session.environment, sample_rate_hz=None, center_frequency_hz=None)
    unknown = replace(bundle, session=replace(bundle.session, environment=env))
    facts = _facts(sdrpp_name(bundle), controller_span_s(bundle.session))
    with pytest.raises(AlignmentError, match="sample_rate"):
        build_alignment(evaluate_checks(unknown, facts, 0.5), 0.5)


def test_parse_center_frequency() -> None:
    assert parse_center_frequency_hz("baseband_150000000Hz_12-44-15_23-12-2026.wav") == 150e6
    assert parse_center_frequency_hz("something.wav") is None


def test_register_copies_verifies_and_associates(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    incoming = tmp_path / "raw" / EXPERIMENT / "incoming"
    source = write_session_recording(incoming, bundle)
    before = (sha(source), source.stat().st_mtime_ns, source.read_bytes())
    association = register_session_recording(
        tmp_path / "raw", tmp_path / "processed", EXPERIMENT, "session-001", source
    )
    copy = tmp_path / "raw" / EXPERIMENT / source.name
    assert association.sha256 == before[0] == sha(copy)  # original SHA-256 preserved
    assert association.file_name == source.name
    assert association.alignment.status is AlignmentStatus.CONSISTENCY_CHECKED
    assert association.alignment.declared_uncertainty_s == 0.5
    assert all(c.passed for c in association.alignment.checks)
    # original untouched, still in incoming/, not renamed or deleted
    assert source.is_file()
    assert (sha(source), source.stat().st_mtime_ns, source.read_bytes()) == before
    record = load_experiment(tmp_path / "raw", EXPERIMENT).recordings[0]
    assert record.sha256 == association.sha256
    assert record.condition is Condition.CONTROL
    assert record.subject_present is True
    assert [r.ok for r in verify_experiment(tmp_path / "raw", EXPERIMENT)] == [True]
    stored = load_session(tmp_path / "processed", EXPERIMENT, "session-001")
    assert stored.session.recording == association
    assert alignment_status(stored.session) is AlignmentStatus.CONSISTENCY_CHECKED


def test_rejected_recording_changes_nothing(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    incoming = tmp_path / "raw" / EXPERIMENT / "incoming"
    wrong_rate = write_session_recording(incoming, bundle, sample_rate=44_100)
    session_json = tmp_path / "processed" / EXPERIMENT / "session-001" / "session.json"
    registry_json = tmp_path / "raw" / EXPERIMENT / "experiment.json"
    before = (session_json.read_bytes(), registry_json.read_bytes())
    with pytest.raises(AlignmentError, match="sample_rate"):
        register_session_recording(
            tmp_path / "raw", tmp_path / "processed", EXPERIMENT, "session-001", wrong_rate
        )
    assert (session_json.read_bytes(), registry_json.read_bytes()) == before
    assert sorted(p.name for p in (tmp_path / "raw" / EXPERIMENT).iterdir()) == [
        "experiment.json",
        "incoming",
    ]
    assert wrong_rate.is_file()


def test_incomplete_missing_and_duplicate_associations_are_rejected(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, session_id="session-009")
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    with pytest.raises(SessionError, match="only completed sessions"):
        register_session_recording(
            raw, processed, EXPERIMENT, prepared.session.session_id, tmp_path / "x.wav"
        )
    bundle = completed_session(tmp_path, session_id="session-002")
    done_id = bundle.session.session_id
    with pytest.raises(SessionError, match="not found"):
        register_session_recording(raw, processed, EXPERIMENT, done_id, tmp_path / "no.wav")
    source = write_session_recording(raw / EXPERIMENT / "incoming", bundle)
    register_session_recording(raw, processed, EXPERIMENT, done_id, source)
    with pytest.raises(SessionError, match="already has recording"):
        register_session_recording(raw, processed, EXPERIMENT, done_id, source)


def test_same_file_cannot_belong_to_two_sessions(tmp_path: Path) -> None:
    first = completed_session(tmp_path, seed=1, session_id="session-001")
    completed_session(tmp_path, seed=1, session_id="session-002")  # same clock => same timing
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    source = write_session_recording(raw / EXPERIMENT / "incoming", first)
    register_session_recording(raw, processed, EXPERIMENT, "session-001", source)
    with pytest.raises(SessionError, match="already associated with session-001"):
        register_session_recording(raw, processed, EXPERIMENT, "session-002", source)


def test_declared_uncertainty_cannot_be_smaller_than_the_schedule_guard(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    source = write_session_recording(tmp_path / "raw" / EXPERIMENT / "incoming", bundle)
    with pytest.raises(AlignmentError, match="cannot be smaller"):
        register_session_recording(
            tmp_path / "raw",
            tmp_path / "processed",
            EXPERIMENT,
            "session-001",
            source,
            sync_uncertainty_s=0.1,
        )


def test_interrupted_import_is_adopted_not_duplicated(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    source = write_session_recording(raw / EXPERIMENT / "incoming", bundle)
    import_recording(raw, EXPERIMENT, source, RecordingDetails(condition=Condition.CONTROL))
    association = register_session_recording(raw, processed, EXPERIMENT, "session-001", source)
    assert association.sha256 == sha(source)
    assert len(load_experiment(raw, EXPERIMENT).recordings) == 1


def test_registered_file_is_reverified_against_its_sha256(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    source = write_session_recording(raw / EXPERIMENT / "incoming", bundle)
    register_session_recording(raw, processed, EXPERIMENT, "session-001", source)
    stored = load_session(processed, EXPERIMENT, "session-001")
    copy = raw / EXPERIMENT / source.name
    assert recording_path(raw, stored) == copy
    os.chmod(copy, 0o644)
    with copy.open("r+b") as handle:  # flip one sample byte in the registered copy
        handle.seek(1000)
        handle.write(b"\xff")
    with pytest.raises(ChecksumMismatchError, match="does not match"):
        recording_path(raw, stored)
    assert [r.ok for r in verify_experiment(raw, EXPERIMENT)] == [False]


def test_session_without_recording_has_no_path(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    with pytest.raises(SessionError, match="no registered recording"):
        recording_path(tmp_path / "raw", bundle)


def test_validation_requires_evidence_and_a_bound_within_the_declared_one(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    with pytest.raises(AlignmentError, match="no registered recording"):
        validate_session_alignment(
            processed, EXPERIMENT, "session-001", measured_uncertainty_s=0.2, evidence="x"
        )
    source = write_session_recording(raw / EXPERIMENT / "incoming", bundle)
    association = register_session_recording(raw, processed, EXPERIMENT, "session-001", source)
    with pytest.raises(AlignmentError, match="evidence"):
        validated_alignment(association.alignment, 0.2, "  ", "2026-01-01T00:00:00+00:00")
    for bad in (0.0, -1.0, 0.6):
        with pytest.raises(AlignmentError, match="Measured uncertainty"):
            validated_alignment(association.alignment, bad, "e", "2026-01-01T00:00:00+00:00")
    stored = load_session(processed, EXPERIMENT, "session-001").session
    with pytest.raises(AlignmentError, match="'validated' is required"):
        require_alignment(stored, AlignmentStatus.VALIDATED)
    validate_session_alignment(
        processed,
        EXPERIMENT,
        "session-001",
        measured_uncertainty_s=0.3,
        evidence="router toggled at known times; onset seen within 0.3 s",
    )
    after = load_session(processed, EXPERIMENT, "session-001").session
    assert alignment_status(after) is AlignmentStatus.VALIDATED
    assert require_alignment(after, AlignmentStatus.VALIDATED).validation is not None


def test_nothing_is_aligned_without_a_recording(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    assert alignment_status(bundle.session) is AlignmentStatus.NOT_ALIGNED
    with pytest.raises(AlignmentError, match="not_aligned"):
        require_alignment(bundle.session, AlignmentStatus.CONSISTENCY_CHECKED)
