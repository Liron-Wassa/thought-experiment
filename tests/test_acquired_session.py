"""Direct acquisition integrated with the controller, registry and analysis (no hardware)."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.acq_sim import Opener, RadioClock, SimulatedRadio, failing_opener
from tests.sim import EXPERIMENT, START_WALL, ScriptedOperator, prepare, run_session
from tests.synthetic import TEST_FS, complex_noise
from thought_experiment.acquisition import (
    AcquisitionError,
    AcquisitionRecorder,
    RecorderSettings,
    Termination,
    exclusive_binary_opener,
    sidecar_path,
)
from thought_experiment.alignment import AlignmentError, plan_windows
from thought_experiment.analysis.session_analysis import (
    SessionAnalysisSummary,
    extract_session,
    lock_session,
    unblind_and_report,
)
from thought_experiment.controller import SessionController
from thought_experiment.registry import load_experiment, sha256_file, verify_experiment
from thought_experiment.schedule import IntervalKind, Task
from thought_experiment.session import (
    AcquisitionGap,
    AlignmentStatus,
    SessionError,
    SessionKind,
    SessionStatus,
    SyncMethod,
    load_session,
    parse_session,
    session_dir,
)
from thought_experiment.session_recording import (
    make_recorder,
    register_acquired_recording,
    validate_session_alignment,
)

NOISE_SIGMA2 = 4e-4  # ~2.5 LSB per component: 8-bit quantisation is dithered
TONE_AMPLITUDE = 0.1
TONE_HZ = 8_000.0
BUFFER_BYTES = 8192  # 4096 samples = 85 ms at the test rate


@dataclass
class Run:
    tmp: Path
    controller: SessionController
    radio: SimulatedRadio
    clock: RadioClock
    operator: ScriptedOperator
    recorder: AcquisitionRecorder

    @property
    def raw(self) -> Path:
        return self.tmp / "raw"

    @property
    def processed(self) -> Path:
        return self.tmp / "processed"

    @property
    def session_id(self) -> str:
        return self.controller.session.session_id


@dataclass
class Wiring:
    """Lets the signal generator see the controller's marks (set once the run is built)."""

    controller: SessionController | None = None
    radio: SimulatedRadio | None = None


def make_signal(wiring: Wiring, tone: bool) -> Callable[[int, int], NDArray[np.complex64]]:
    """Noise, plus (if ``tone``) +8 kHz in task A and -8 kHz in task B at their true times."""

    def signal(first: int, n: int) -> NDArray[np.complex64]:
        iq = complex_noise(n, NOISE_SIGMA2, seed=first + 1)
        controller, radio = wiring.controller, wiring.radio
        if not tone or controller is None or radio is None or not controller.session.events:
            return iq
        mark_rel = (controller.session.events[0].monotonic_ns - radio.t0_ns) / 1e9
        idx = first + np.arange(n)
        rel = idx / TEST_FS - mark_rel
        for interval in controller.bundle.schedule.intervals:
            if interval.kind is not IntervalKind.TASK:
                continue
            hz = TONE_HZ if interval.task is Task.A else -TONE_HZ
            hit = np.flatnonzero((rel >= interval.start_s) & (rel < interval.end_s))
            iq[hit] += (TONE_AMPLITUDE * np.exp(2j * np.pi * hz * idx[hit] / TEST_FS)).astype(
                np.complex64
            )
        return iq

    return signal


def build_run(
    tmp_path: Path,
    *,
    kind: SessionKind = SessionKind.PARTICIPANT,
    seed: int = 1,
    number: int = 1,
    tone: bool = True,
    lost: frozenset[int] = frozenset(),
    opener: Opener | None = None,
    interrupt_after_s: float | None = None,
    configure_error: str | None = None,
) -> Run:
    bundle = prepare(tmp_path, kind=kind, seed=seed, session_id=f"session-{number:03d}")
    clock = RadioClock(wall=START_WALL + timedelta(hours=number))
    wiring = Wiring()
    radio = SimulatedRadio(
        clock, make_signal(wiring, tone), lost=lost, configure_error=configure_error
    )
    if interrupt_after_s is not None:
        clock.interrupt_at_ns = clock.mono + round(interrupt_after_s * 1e9)
    settings = RecorderSettings(
        queue_buffers=8192, max_seconds=bundle.schedule.total_seconds + 60, join_timeout_s=10.0
    )
    recorder = make_recorder(
        tmp_path / "raw",
        bundle,
        radio,
        clock,
        recorder_settings=settings,
        buffer_bytes=BUFFER_BYTES,
        opener=opener or exclusive_binary_opener,
    )
    operator = ScriptedOperator(clock, ["begin"])
    controller = SessionController(
        bundle=bundle,
        processed_root=tmp_path / "processed",
        clock=clock,
        prompt=operator.prompt,
        emit=operator.emit,
        recorder=recorder,
    )
    wiring.controller, wiring.radio = controller, radio
    return Run(tmp_path, controller, radio, clock, operator, recorder)


def acquired_session(tmp_path: Path, **kwargs: object) -> Run:
    run = build_run(tmp_path, **kwargs)  # type: ignore[arg-type]
    run.controller.run()
    assert run.controller.outcome is not None
    return run


def cue_lines(operator: ScriptedOperator) -> list[str]:
    return [line for line in operator.shown if line.startswith("[")]


# --------------------------------------------------------------------------------------
# Lifecycle and registration
# --------------------------------------------------------------------------------------


def test_acquired_session_is_recorded_registered_in_place_and_not_overclaimed(
    tmp_path: Path,
) -> None:
    run = acquired_session(tmp_path)
    session = load_session(run.processed, EXPERIMENT, run.session_id).session
    assert session.status is SessionStatus.COMPLETED
    events = session.events
    assert events[0].kind.value == "record_start_mark"
    assert events[-1].kind.value == "record_stop_mark"
    outcome = run.controller.outcome
    assert outcome is not None
    assert outcome.record.termination is Termination.COMPLETED
    # the mark was set after the first buffer arrived, never before
    assert events[0].monotonic_ns >= (outcome.record.first_buffer_ns or 0)
    assert events[-1].monotonic_ns <= (outcome.record.stopped_ns or 0)

    association = register_acquired_recording(
        run.raw, run.processed, EXPERIMENT, run.session_id, outcome
    )
    link = association.acquisition
    assert link is not None
    assert association.alignment.method is SyncMethod.DRIVER_TIMING
    assert association.alignment.status is AlignmentStatus.CONSISTENCY_CHECKED  # not validated
    assert link.dropped_samples == 0
    assert link.gaps == ()
    assert link.timing_uncertainty_s > 0  # never claimed to be zero
    assert link.timing_uncertainty_s <= association.alignment.declared_uncertainty_s
    assert {c.name for c in association.alignment.checks} >= {
        "gain",
        "no_unexplained_loss",
        "timing_within_guard",
        "sample_count",
    }

    # registered where it was written: one copy, checksums stored, registry verifies
    directory = run.raw / EXPERIMENT
    assert association.file_name == outcome.wav_path.name
    assert outcome.wav_path.parent == directory
    assert [p.name for p in (directory / "incoming").iterdir()] == [".gitkeep"]  # no copy
    (record,) = load_experiment(run.raw, EXPERIMENT).recordings
    assert record.sha256 == association.sha256 == sha256_file(outcome.wav_path)
    assert record.subject_present is True
    assert all(r.ok for r in verify_experiment(run.raw, EXPERIMENT))
    assert link.sidecar_sha256 == sha256_file(sidecar_path(outcome.wav_path))

    with pytest.raises(SessionError, match="already has recording"):
        register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)


def test_sample_index_mapping_follows_the_stream_not_the_operator(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    association = register_acquired_recording(
        run.raw, run.processed, EXPERIMENT, run.session_id, outcome
    )
    link = association.acquisition
    assert link is not None
    bundle = load_session(run.processed, EXPERIMENT, run.session_id)
    mark_ns = bundle.session.events[0].monotonic_ns
    windows = plan_windows(
        bundle,
        sample_rate_hz=association.sample_rate_hz,
        n_samples=association.n_samples,
        uncertainty_s=association.alignment.declared_uncertainty_s,
        acquisition=link,
    )
    for window in windows:
        interval = bundle.schedule.intervals[window.interval_index]
        true_index = ((mark_ns + interval.start_s * 1e9) - run.radio.t0_ns) / 1e9 * TEST_FS
        # the stated uncertainty brackets the true index (here the truth is known exactly)
        assert abs(window.nominal_start_sample - true_index) <= link.timing_uncertainty_s * TEST_FS
        # and the mapping is NOT the "sample 0 == mark" assumption of the manual workflow
        assert window.nominal_start_sample > round(interval.start_s * TEST_FS)
    assert sum(w.usable for w in windows) == 4  # the four task windows


def test_acquisition_cues_are_the_same_as_the_manual_workflow(tmp_path: Path) -> None:
    acquired = build_run(tmp_path / "acq")
    acquired.controller.run()
    manual_bundle = prepare(tmp_path / "man", seed=1)
    _, _, manual_operator = run_session(tmp_path / "man", manual_bundle)
    assert cue_lines(acquired.operator) == cue_lines(manual_operator) != []
    # cues are plain text lines at boundaries only, in both modes
    assert all(
        e.cue_emitted
        for e in acquired.controller.session.events[1:-2]
        if e.kind.value == "interval_start"
    )


def test_manual_sdrpp_workflow_still_works_without_a_recorder(tmp_path: Path) -> None:
    bundle = prepare(tmp_path, seed=3)
    session, _, operator = run_session(tmp_path, bundle)
    assert session.status is SessionStatus.COMPLETED
    assert any("Press Record in SDR++" in p for p in operator.prompts)
    assert any("sessions register" in line for line in operator.shown)


# --------------------------------------------------------------------------------------
# Failure and interruption
# --------------------------------------------------------------------------------------


def test_receiver_that_cannot_start_leaves_the_session_prepared(tmp_path: Path) -> None:
    run = build_run(tmp_path, configure_error="rtlsdr_open failed (device busy)")
    with pytest.raises(AcquisitionError, match="device busy"):
        run.controller.run()
    session = load_session(run.processed, EXPERIMENT, run.session_id).session
    assert session.status is SessionStatus.PREPARED
    assert not session.events
    assert any("still prepared" in line for line in run.operator.shown)
    assert run.radio.closed
    assert not any(p.suffix in (".wav", ".part") for p in (run.raw / EXPERIMENT).iterdir())


def test_interrupted_acquisition_aborts_the_session_but_keeps_the_partial_recording(
    tmp_path: Path,
) -> None:
    run = build_run(tmp_path, interrupt_after_s=12.0)
    with pytest.raises(KeyboardInterrupt):
        run.controller.run()
    session = load_session(run.processed, EXPERIMENT, run.session_id).session
    assert session.status is SessionStatus.ABORTED
    assert "interrupted" in (session.abort_reason or "")
    outcome = run.controller.outcome
    assert outcome is not None
    assert outcome.record.termination is Termination.INTERRUPTED
    assert outcome.wav_path.is_file()
    assert sidecar_path(outcome.wav_path).is_file()
    assert run.radio.closed
    with pytest.raises(SessionError, match="only completed sessions"):
        register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    assert load_experiment(run.raw, EXPERIMENT).recordings == []  # nothing registered


def test_disk_failure_during_the_schedule_aborts_with_the_error_recorded(tmp_path: Path) -> None:
    run = build_run(tmp_path, opener=failing_opener(capacity=40 * BUFFER_BYTES))
    with pytest.raises(AcquisitionError, match="No space left"):
        run.controller.run()
    session = load_session(run.processed, EXPERIMENT, run.session_id).session
    assert session.status is SessionStatus.ABORTED
    assert "acquisition failed" in (session.abort_reason or "")
    outcome = run.controller.outcome
    assert outcome is not None
    assert outcome.record.termination is Termination.ERROR
    assert outcome.wav_path.name.endswith(".part")  # never published under the final name
    assert load_experiment(run.raw, EXPERIMENT).recordings == []
    assert any("Acquisition failed" in line for line in run.operator.shown)


def test_a_buffer_lost_in_the_driver_makes_registration_refuse_the_recording(
    tmp_path: Path,
) -> None:
    run = acquired_session(tmp_path, lost=frozenset({100}))
    outcome = run.controller.outcome
    assert outcome is not None
    assert outcome.record.timing.suspected_loss
    with pytest.raises(AlignmentError, match="no_unexplained_loss"):
        register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    assert load_experiment(run.raw, EXPERIMENT).recordings == []
    assert load_session(run.processed, EXPERIMENT, run.session_id).session.recording is None


def test_windows_overlapping_known_dropped_samples_are_excluded(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    association = register_acquired_recording(
        run.raw, run.processed, EXPERIMENT, run.session_id, outcome
    )
    bundle = load_session(run.processed, EXPERIMENT, run.session_id)
    link = association.acquisition
    assert link is not None

    def usable(gaps: tuple[AcquisitionGap, ...]) -> list[bool]:
        patched = replace(link, gaps=gaps, dropped_samples=sum(g.n_samples for g in gaps))
        return [
            w.usable
            for w in plan_windows(
                bundle,
                sample_rate_hz=association.sample_rate_hz,
                n_samples=association.n_samples,
                uncertainty_s=association.alignment.declared_uncertainty_s,
                acquisition=patched,
            )
            if w.kind is IntervalKind.TASK
        ]

    assert usable(()) == [True] * 4
    first = next(
        w
        for w in plan_windows(
            bundle,
            sample_rate_hz=association.sample_rate_hz,
            n_samples=association.n_samples,
            uncertainty_s=association.alignment.declared_uncertainty_s,
            acquisition=link,
        )
        if w.kind is IntervalKind.TASK
    )
    middle = (first.start_sample + first.end_sample) // 2
    assert usable((AcquisitionGap(middle, 10),)).count(False) == 1
    # a gap inside the discarded guard margin does not cost a window
    guard_edge = first.nominal_start_sample + 10
    assert usable((AcquisitionGap(guard_edge, 10),)) == [True] * 4


# --------------------------------------------------------------------------------------
# Analysis compatibility, control session, blinding
# --------------------------------------------------------------------------------------


def analyse(run: Run, results: Path) -> SessionAnalysisSummary:
    extract_session(run.raw, run.processed, results, EXPERIMENT, run.session_id, blinding_seed=11)
    lock_session(run.processed, results, EXPERIMENT, run.session_id)
    return unblind_and_report(run.raw, run.processed, results, EXPERIMENT, run.session_id)


def test_acquired_recording_runs_through_the_existing_blinded_pipeline(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    summary = analyse(run, tmp_path / "results")
    assert summary.n_task_trials == 4
    assert summary.alignment.method == "driver_timing"
    centroid = next(f for f in summary.task_comparison if f.feature == "spectral_centroid_khz")
    assert centroid.mean_difference_a_minus_b == pytest.approx(16.0, abs=2.0)  # +8 vs -8 kHz
    warnings: list[str] = summary.warnings
    assert any("consistency-checked, not validated" in w for w in warnings)
    # the host-load diagnostic is reported next to the RF result
    assert any(w.startswith("Host activity") for w in warnings)
    stored = json.loads(
        (tmp_path / "results" / EXPERIMENT / run.session_id / "analysis_summary.json").read_text()
    )
    assert stored["alignment"]["method"] == "driver_timing"


def test_labels_stay_blinded_until_unblind(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    results = tmp_path / "results"
    extract_session(run.raw, run.processed, results, EXPERIMENT, run.session_id, blinding_seed=5)
    dataset = (results / EXPERIMENT / run.session_id / "trial_features.csv").read_text()
    assert "task" not in dataset.lower().split("\n")[0]
    assert "trial-" not in dataset
    assert "A" not in {line.split(",")[0] for line in dataset.splitlines()[1:]}


def test_no_participant_control_uses_the_same_acquisition_and_cues(tmp_path: Path) -> None:
    participant = acquired_session(tmp_path, number=1, kind=SessionKind.PARTICIPANT)
    control = acquired_session(
        tmp_path, number=2, kind=SessionKind.NO_PARTICIPANT_CONTROL, tone=False
    )
    assert cue_lines(participant.operator) == cue_lines(control.operator)
    assert control.controller.outcome is not None
    assert participant.controller.outcome is not None
    assert (
        control.controller.outcome.record.requested
        == participant.controller.outcome.record.requested
    )
    association = register_acquired_recording(
        control.raw, control.processed, EXPERIMENT, control.session_id, control.controller.outcome
    )
    assert association.acquisition is not None
    (record,) = load_experiment(control.raw, EXPERIMENT).recordings
    assert record.subject_present is False
    assert record.condition.value == "baseline"
    summary = analyse(control, tmp_path / "results")
    centroid = next(f for f in summary.task_comparison if f.feature == "spectral_centroid_khz")
    assert abs(centroid.mean_difference_a_minus_b) < 3.0  # no tone, no task "effect"
    assert any("No-participant control" in w for w in summary.warnings)


def test_validation_is_still_the_only_route_to_a_validated_alignment(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    upgraded = validate_session_alignment(
        run.processed,
        EXPERIMENT,
        run.session_id,
        measured_uncertainty_s=0.2,
        evidence="synthetic: known pulse injected at a known time",
    )
    assert upgraded.alignment.status is AlignmentStatus.VALIDATED
    assert upgraded.acquisition is not None  # the timing facts survive the upgrade


def test_session_files_written_before_acquisition_existed_still_load(tmp_path: Path) -> None:
    run = acquired_session(tmp_path)
    outcome = run.controller.outcome
    assert outcome is not None
    register_acquired_recording(run.raw, run.processed, EXPERIMENT, run.session_id, outcome)
    path = session_dir(run.processed, EXPERIMENT, run.session_id) / "session.json"
    data = json.loads(path.read_text())
    assert data["recording"]["acquisition"] is not None
    manual = json.loads(path.read_text())
    del manual["recording"]["acquisition"]
    manual["recording"]["alignment"]["method"] = "manual_marker"
    assert parse_session(manual).recording is not None
    assert parse_session(manual).recording.acquisition is None  # type: ignore[union-attr]
    # driver-timing without timing facts is inconsistent and refused
    broken = json.loads(path.read_text())
    del broken["recording"]["acquisition"]
    with pytest.raises(SessionError, match="Acquisition timing"):
        parse_session(broken)
