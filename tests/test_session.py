"""Session metadata, persistence and the interactive controller (fake clock, no hardware)."""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import cast

import pytest

from tests.sim import (
    EXPERIMENT,
    FULL_ENV,
    ManualClock,
    ScriptedOperator,
    completed_session,
    prepare,
    run_session,
)
from thought_experiment.alignment import actual_interval_timings
from thought_experiment.controller import abort_interrupted
from thought_experiment.io.summary_writer import to_jsonable
from thought_experiment.session import (
    Alignment,
    AlignmentStatus,
    CueMode,
    Environment,
    EventKind,
    RecordingAssociation,
    SessionError,
    SessionKind,
    SessionStatus,
    SyncMethod,
    create_session,
    list_session_ids,
    load_session,
    parse_session,
    save_session,
)


def test_prepare_writes_schedule_files_and_never_overwrites(tmp_path: Path) -> None:
    bundle = prepare(tmp_path, session_id="session-001")
    directory = tmp_path / "processed" / EXPERIMENT / "session-001"
    assert {p.name for p in directory.iterdir()} == {
        "session.json",
        "schedule.json",
        "schedule.txt",
    }
    assert bundle.session.status is SessionStatus.PREPARED
    with pytest.raises(SessionError, match="refusing to overwrite"):
        prepare(tmp_path, session_id="session-001")
    assert prepare(tmp_path).session.session_id == "session-002"  # next free number
    assert list_session_ids(tmp_path / "processed", EXPERIMENT) == ["session-001", "session-002"]


def test_prepare_requires_registered_experiment(tmp_path: Path) -> None:
    with pytest.raises(SessionError, match="not registered"):
        create_session(tmp_path / "raw", tmp_path / "p", "experiment-009")


def test_unknown_environment_values_stay_unknown(tmp_path: Path) -> None:
    bundle = prepare(tmp_path, environment=Environment(router_status="active"))
    env = bundle.session.environment
    assert env.phone_status is None
    assert env.center_frequency_hz is None
    assert "phone_status" in env.unknown_fields
    assert "router_status" not in env.unknown_fields
    raw = json.loads(
        (tmp_path / "processed" / EXPERIMENT / "session-001" / "session.json").read_text()
    )
    assert raw["environment"]["phone_status"] is None
    assert load_session(tmp_path / "processed", EXPERIMENT, "session-001").session == bundle.session


def test_control_run_marks_no_participant_and_can_copy_a_schedule(tmp_path: Path) -> None:
    first = prepare(tmp_path, seed=5)
    data, processed = tmp_path / "raw", tmp_path / "processed"
    control = create_session(
        data,
        processed,
        EXPERIMENT,
        kind=SessionKind.NO_PARTICIPANT_CONTROL,
        like_session_id=first.session.session_id,
        environment=FULL_ENV,
    )
    assert control.schedule == first.schedule  # identical timing and cue order
    assert not control.session.participant_present
    assert control.session.environment.subject_position is not None
    assert "no-participant" in control.session.environment.subject_position
    with pytest.raises(SessionError, match="only for no-participant"):
        create_session(data, processed, EXPERIMENT, like_session_id="session-001")


def test_tampered_schedule_is_detected(tmp_path: Path) -> None:
    prepare(tmp_path, session_id="session-001")
    path = tmp_path / "processed" / EXPERIMENT / "session-001" / "schedule.json"
    path.write_text(path.read_text().replace('"seed"', '"seed" '))
    with pytest.raises(SessionError, match="modified"):
        load_session(tmp_path / "processed", EXPERIMENT, "session-001")


def test_controller_records_monotonic_events_in_schedule_order(tmp_path: Path) -> None:
    bundle = prepare(tmp_path)
    session, clock, operator = run_session(tmp_path, bundle)
    assert session.status is SessionStatus.COMPLETED
    kinds = [e.kind for e in session.events]
    n = len(bundle.schedule.intervals)
    assert kinds == [
        EventKind.RECORD_START_MARK,
        *[EventKind.INTERVAL_START] * n,
        EventKind.SCHEDULE_END,
        EventKind.RECORD_STOP_MARK,
    ]
    stamps = [e.monotonic_ns for e in session.events]
    assert stamps == sorted(stamps)
    loaded = load_session(tmp_path / "processed", EXPERIMENT, session.session_id)
    assert loaded.session == session
    timings = actual_interval_timings(loaded)
    for timing in timings:  # fake clock => exact scheduling
        assert timing.start_s == pytest.approx(timing.interval.start_s)
        assert timing.end_s == pytest.approx(timing.interval.end_s)
    assert operator.prompts[1].startswith("\nPress Record")
    assert clock.mono > 0


def test_terminal_cues_only_at_boundaries_and_silent_mode_prints_nothing(tmp_path: Path) -> None:
    bundle = prepare(tmp_path, seed=2)
    _, _, loud = run_session(tmp_path, bundle)
    cues = [line for line in loud.shown if line.startswith("[")]
    assert len(cues) == len(bundle.schedule.intervals)  # one line per boundary, nothing between
    silent_bundle = prepare(tmp_path, seed=2, cue_mode=CueMode.SILENT)
    session, _, quiet = run_session(tmp_path, silent_bundle)
    assert not [line for line in quiet.shown if line.startswith("[")]
    assert all(not e.cue_emitted for e in session.events)


def test_unknown_text_fields_are_prompted_and_may_stay_unknown(tmp_path: Path) -> None:
    bundle = prepare(tmp_path, environment=replace(FULL_ENV, phone_status=None, router_status=None))
    clock = ManualClock()
    operator = ScriptedOperator(clock, ["begin", "router off", ""])  # router: text, phone: Enter
    session, _, _ = run_session(tmp_path, bundle, clock=clock, operator=operator)
    assert session.environment.router_status == "router off"
    assert session.environment.phone_status is None
    assert session.environment.unknown_fields == ("phone_status",)


def test_operator_notes_are_stored(tmp_path: Path) -> None:
    bundle = prepare(tmp_path)
    clock = ManualClock()
    operator = ScriptedOperator(clock, ["begin", "", "", "phone buzzed near 01:20", ""])
    session, _, _ = run_session(tmp_path, bundle, clock=clock, operator=operator)
    assert session.operator_notes == ("phone buzzed near 01:20",)


def test_cancelling_before_recording_leaves_the_session_prepared_and_reusable(
    tmp_path: Path,
) -> None:
    bundle = prepare(tmp_path)
    clock = ManualClock()
    session, _, _ = run_session(
        tmp_path, bundle, clock=clock, operator=ScriptedOperator(clock, ["no"])
    )
    assert session.status is SessionStatus.PREPARED
    assert not session.events
    again, _, _ = run_session(
        tmp_path, load_session(tmp_path / "processed", EXPERIMENT, "session-001")
    )
    assert again.status is SessionStatus.COMPLETED


def test_interrupted_session_is_aborted_and_cannot_be_resumed_or_rerun(tmp_path: Path) -> None:
    bundle = prepare(tmp_path)
    clock = ManualClock()
    operator = ScriptedOperator(clock, ["begin"], raise_on="Stop the SDR++")
    with pytest.raises(KeyboardInterrupt):
        run_session(tmp_path, bundle, clock=clock, operator=operator)
    stored = load_session(tmp_path / "processed", EXPERIMENT, "session-001")
    assert stored.session.status is SessionStatus.ABORTED
    assert stored.session.abort_reason is not None
    with pytest.raises(SessionError, match="aborted"):
        run_session(tmp_path, stored)


def test_session_left_running_after_a_crash_is_refused_until_aborted(tmp_path: Path) -> None:
    bundle = prepare(tmp_path)
    clock = ManualClock()
    operator = ScriptedOperator(clock, ["begin"], raise_on="Stop the SDR++")
    with pytest.raises(KeyboardInterrupt):
        run_session(tmp_path, bundle, clock=clock, operator=operator)
    # Simulate a hard crash instead: rewrite the stored state as RUNNING (events kept).
    stored = load_session(tmp_path / "processed", EXPERIMENT, "session-001")
    running = replace(stored.session, status=SessionStatus.RUNNING, abort_reason=None)
    save_session(tmp_path / "processed", replace(stored, session=running))
    reloaded = load_session(tmp_path / "processed", EXPERIMENT, "session-001")
    with pytest.raises(SessionError, match="cannot be resumed"):
        run_session(tmp_path, reloaded)
    aborted = abort_interrupted(reloaded, tmp_path / "processed", "power cut")
    assert aborted.status is SessionStatus.ABORTED
    with pytest.raises(SessionError, match="Only an interrupted"):
        abort_interrupted(
            load_session(tmp_path / "processed", EXPERIMENT, "session-001"),
            tmp_path / "processed",
            "again",
        )


def test_completed_session_cannot_be_run_again(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    with pytest.raises(SessionError, match="completed"):
        run_session(tmp_path, bundle)


def _env(data: dict[str, object]) -> dict[str, object]:
    return cast(dict[str, object], data["environment"])


MUTATIONS: list[tuple[Callable[[dict[str, object]], object], str]] = [
    (lambda d: d.pop("seed"), "missing required key"),
    (lambda d: d.update(seed="x"), "must be an integer"),
    (lambda d: d.update(status="finished"), "Unknown session"),
    (lambda d: d.update(extra=1), "unknown key"),
    (lambda d: d.update(schema_version=99), "Unsupported schema"),
    (lambda d: d.update(session_id="s-1"), "session-NNN"),
    (lambda d: d.update(schedule_sha256="abc"), "schedule_sha256"),
    (lambda d: d.update(abort_reason="why"), "abort_reason must be set"),
    (lambda d: _env(d).update(unknown_fields=["phone_status"]), "inconsistent"),
    (lambda d: _env(d).update(sample_rate_hz=-5), "sample rate"),
    (lambda d: d.update(events=[{"kind": "interval_start"}]), "missing required key"),
]


@pytest.mark.parametrize(("mutate", "message"), MUTATIONS)
def test_invalid_session_metadata_is_rejected(
    tmp_path: Path, mutate: Callable[[dict[str, object]], object], message: str
) -> None:
    data = cast(dict[str, object], json.loads(json.dumps(to_jsonable(prepare(tmp_path).session))))
    mutate(data)
    with pytest.raises(SessionError, match=message):
        parse_session(data)


def _dummy_recording() -> RecordingAssociation:
    alignment = Alignment(AlignmentStatus.NOT_ALIGNED, SyncMethod.MANUAL_MARKER, 1.0, (), None)
    return RecordingAssociation(
        "a.wav", "0" * 64, 48000, 10, 1.0, "2026-01-01T00:00:00+00:00", alignment
    )


def test_event_and_status_consistency_is_enforced(tmp_path: Path) -> None:
    done = completed_session(tmp_path)
    with pytest.raises(SessionError, match="non-decreasing"):
        replace(done.session, events=tuple(reversed(done.session.events)))
    with pytest.raises(SessionError, match="prepared session has no events"):
        replace(done.session, status=SessionStatus.PREPARED)
    prepared = prepare(tmp_path).session
    with pytest.raises(SessionError, match="Only a completed session"):
        replace(prepared, recording=_dummy_recording())
    with pytest.raises(SessionError, match="end with a stop mark"):  # completed, no stop mark
        replace(done.session, events=done.session.events[:-1])


class JumpyClock(ManualClock):
    """Wall clock that jumps by years on every other reading; the monotonic clock is exact."""

    def __init__(self) -> None:
        super().__init__()
        self._reads = 0

    def wall_local(self) -> datetime:
        self._reads += 1
        base = super().wall_local()
        return base.replace(year=2030) if self._reads % 2 else base


def test_scheduling_uses_the_monotonic_clock_not_the_wall_clock(tmp_path: Path) -> None:
    bundle = prepare(tmp_path)
    session, _, _ = run_session(tmp_path, bundle, clock=JumpyClock())
    assert session.status is SessionStatus.COMPLETED
    loaded = load_session(tmp_path / "processed", EXPERIMENT, session.session_id)
    for timing in actual_interval_timings(loaded):
        assert timing.start_s == pytest.approx(timing.interval.start_s)
