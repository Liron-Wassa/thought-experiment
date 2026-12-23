"""Interactive terminal controller for one session.

Two modes share one lifecycle and one cue protocol.

*Manual (SDR++, the fallback)*: the controller never touches SDR++ or any hardware. The operator
presses Record in SDR++ and *then* Enter here; that Enter is the "record-start mark" (the
schedule origin).

*Direct acquisition*: with a ``recorder`` the controller starts the IQ stream itself, sets the
record-start mark right after the first buffer has arrived (no human reaction time involved),
watches the recorder while the schedule runs, and stops it after the schedule. Controller events
and buffer arrivals use the same monotonic clock, which is what makes sample indices derivable.

Everything is scheduled from a monotonic clock (immune to wall-clock adjustments), and the
actual time of every interval boundary is stored next to the planned one.

During measurement the terminal prints one text line at each interval boundary (``terminal``
cue mode) or nothing at all (``silent`` mode, for following the paper schedule). There is no
progress bar, countdown, colour change, bell or other changing cue inside an interval.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from thought_experiment.acquisition import AcquisitionError, AcquisitionOutcome, AcquisitionRecorder
from thought_experiment.schedule import (
    TASK_INSTRUCTIONS,
    Interval,
    IntervalKind,
    format_mmss,
    render_schedule_text,
)
from thought_experiment.session import (
    CueMode,
    Environment,
    Event,
    EventKind,
    Session,
    SessionBundle,
    SessionError,
    SessionStatus,
    save_session,
    with_abort,
    with_event,
)

_TEXT_ENVIRONMENT_FIELDS: tuple[str, ...] = (
    "receiver_position",
    "antenna_position",
    "router_status",
    "phone_status",
    "computer_position",
    "subject_position",
)

CHECKLIST = """\
BEFORE YOU BEGIN
  - Antenna, receiver and computer are in their final positions and will not be touched.
  - Router/phone/other emitters are in the state you will write down; nothing will be moved.
  - SDR++: Baseband recorder, WAV, Int16, 2.4 MS/s, 150 MHz, gain 25.4 dB, source running.
  - The participant (if any) is seated; the cue plan is understood. Do NOT start recording yet.
"""


class Clock(Protocol):
    def monotonic_ns(self) -> int: ...
    def wall_utc(self) -> datetime: ...
    def wall_local(self) -> datetime: ...  # naive local time
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def wall_utc(self) -> datetime:
        return datetime.now(UTC)

    def wall_local(self) -> datetime:
        # naive local time on purpose: SDR++ file names carry naive local time
        return datetime.now()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


ACQUIRE_CHECKLIST = """\
BEFORE YOU BEGIN
  - Antenna, receiver and computer are in their final positions and will not be touched.
  - Router/phone/other emitters are in the state you will write down; nothing will be moved.
  - SDR++ (and anything else using the receiver) is CLOSED. This program records directly.
  - The participant (if any) is seated; the cue plan is understood.
  - Do not use this computer during the session (no mouse, keyboard, windows or downloads).
"""
CHECK_SLICE_S = 0.5  # how often the recorder is polled while waiting


def describe_interval(interval: Interval) -> str:
    length = f"{interval.duration_s:g} s"
    if interval.task is not None and interval.trial_id is not None:
        text = TASK_INSTRUCTIONS[interval.task]
        return f"{interval.trial_id} TASK {interval.task.value}: {text} ({length})"
    return f"{interval.kind.value.upper()} ({length})"


@dataclass
class SessionController:
    bundle: SessionBundle
    processed_root: Path
    clock: Clock
    prompt: Callable[[str], str]
    emit: Callable[[str], None]
    recorder: AcquisitionRecorder | None = None
    outcome: AcquisitionOutcome | None = field(default=None, init=False)

    # -- state ---------------------------------------------------------------------------

    @property
    def session(self) -> Session:
        return self.bundle.session

    def _update(self, session: Session) -> None:
        self.bundle = replace(self.bundle, session=session)
        save_session(self.processed_root, self.bundle)

    def _event(self, kind: EventKind, index: int | None, planned: float | None, cue: bool) -> Event:
        return Event(
            kind=kind,
            interval_index=index,
            planned_offset_s=planned,
            monotonic_ns=self.clock.monotonic_ns(),
            wall_utc=self.clock.wall_utc().isoformat(timespec="milliseconds"),
            wall_local=self.clock.wall_local().isoformat(timespec="milliseconds"),
            cue_emitted=cue,
        )

    def _sleep_until(self, target_ns: int) -> None:
        while (remaining := target_ns - self.clock.monotonic_ns()) > 0:
            if self.recorder is None:
                self.clock.sleep(remaining / 1e9)
            else:
                self.clock.sleep(min(remaining / 1e9, CHECK_SLICE_S))
                self.recorder.check()  # raises if the disk or the receiver failed

    # -- run -----------------------------------------------------------------------------

    def run(self) -> Session:
        """Run the session. Returns the final session (``PREPARED`` if the operator cancelled).

        Only a session that has not yet started recording can be run. A session interrupted
        after the record-start mark is aborted and cannot be resumed: the continuous recording
        and the controller timeline would no longer be known to coincide.
        """
        status = self.session.status
        if status is SessionStatus.RUNNING:
            raise SessionError(
                f"{self.session.session_id} was interrupted after recording started. It cannot "
                "be resumed (the timeline has a gap). Mark it with `sessions abort` and "
                "prepare a new session."
            )
        if status is not SessionStatus.PREPARED:
            raise SessionError(f"{self.session.session_id} is {status.value}; it cannot be run.")

        self.emit(render_schedule_text(self.bundle.schedule, self.session.session_id))
        self.emit(CHECKLIST if self.recorder is None else ACQUIRE_CHECKLIST)
        if (
            self.prompt("Type 'begin' to start (anything else cancels): ").strip().lower()
            != "begin"
        ):
            self.emit("Cancelled. Nothing was recorded; the session is still prepared.")
            return self.session
        self._collect_environment()

        if self.recorder is None:
            self.prompt(
                "\nPress Record in SDR++, then IMMEDIATELY press Enter here (this is the "
                "record-start mark): "
            )
        else:
            self.emit("\nStarting the receiver ...")
            try:
                self.recorder.start()  # nothing is saved yet: a failure leaves the session prepared
            except AcquisitionError as exc:
                self.emit(f"Could not start recording: {exc}\nThe session is still prepared.")
                raise
        start = self._event(EventKind.RECORD_START_MARK, None, None, cue=False)
        self._update(with_event(self.session, start))
        self.emit(f"Record-start mark set at {start.wall_local} (local). Do not touch anything.")
        try:
            self._run_schedule(start.monotonic_ns)
            self.emit("\nSchedule finished.")
            if self.recorder is None:
                self.prompt("Stop the SDR++ recording now, then press Enter here: ")
                stop = self._event(EventKind.RECORD_STOP_MARK, None, None, cue=False)
            else:
                self.recorder.check()
                stop = self._event(EventKind.RECORD_STOP_MARK, None, None, cue=False)
                self.outcome = self.recorder.stop()
                if self.outcome.record.termination.value != "completed":
                    raise AcquisitionError(
                        f"The acquisition ended as '{self.outcome.record.termination.value}'"
                        + (f": {self.outcome.record.error}" if self.outcome.record.error else ".")
                    )
            self._update(with_event(self.session, stop))
        except (KeyboardInterrupt, EOFError):
            self._abort_acquisition("interrupted by operator after recording began", True)
            self.emit(
                "\nAborted. This session cannot be resumed; stop SDR++ and prepare a new one."
                if self.recorder is None
                else "\nAborted. The partial recording was kept (never deleted); prepare a new "
                "session."
            )
            raise
        except AcquisitionError as exc:
            self._abort_acquisition(f"acquisition failed: {exc}", False)
            self.emit(f"\nAcquisition failed: {exc}\nSession aborted; prepare a new one.")
            raise
        self._collect_notes()
        self.emit(self._completion_message())
        return self.session

    def _completion_message(self) -> str:
        experiment, session_id = self.session.experiment_id, self.session.session_id
        if self.outcome is None:
            return (
                f"Completed. Save the SDR++ file, then register it:\n  thought-experiment sessions "
                f"register <file.wav> --experiment {experiment} --session {session_id}"
            )
        return f"Completed. Recording: {self.outcome.wav_path}"

    def _abort_acquisition(self, reason: str, interrupted: bool) -> None:
        """Stop the recorder if it is still running, then mark the session aborted."""
        if self.recorder is not None and self.outcome is None:
            try:
                self.outcome = self.recorder.stop(interrupted=interrupted)
            except (AcquisitionError, OSError) as exc:
                reason += f" (and stopping the recorder failed: {exc})"
        self._update(with_abort(self.session, reason))

    def _run_schedule(self, origin_ns: int) -> None:
        schedule = self.bundle.schedule
        cue = self.session.cue_mode is CueMode.TERMINAL
        for index, interval in enumerate(schedule.intervals):
            self._sleep_until(origin_ns + round(interval.start_s * 1e9))
            event = self._event(EventKind.INTERVAL_START, index, interval.start_s, cue)
            if cue:
                self.emit(f"[{format_mmss(interval.start_s)}] {describe_interval(interval)}")
            self._update(with_event(self.session, event))
            if interval.kind is IntervalKind.SETUP and cue:
                self.emit("  (no further output until the first trial)")
        self._sleep_until(origin_ns + round(schedule.total_seconds * 1e9))
        self._update(
            with_event(self.session, self._event(EventKind.SCHEDULE_END, None, None, False))
        )

    def _collect_environment(self) -> None:
        values: dict[str, str | None] = {}
        for name in _TEXT_ENVIRONMENT_FIELDS:
            current: str | None = getattr(self.session.environment, name)
            if current is not None:
                continue
            answer = self.prompt(f"{name.replace('_', ' ')} (Enter = leave unknown): ").strip()
            values[name] = answer or None
        environment: Environment = replace(self.session.environment, **values)
        self._update(replace(self.session, environment=environment))

    def _collect_notes(self) -> None:
        self.emit("Note any interference or artifacts you noticed (blank line to finish).")
        notes = list(self.session.operator_notes)
        while note := self.prompt("note: ").strip():
            notes.append(note)
        self._update(replace(self.session, operator_notes=tuple(notes)))


def abort_interrupted(bundle: SessionBundle, processed_root: Path, reason: str) -> Session:
    """Mark an interrupted (``running``) session as aborted."""
    if bundle.session.status is not SessionStatus.RUNNING:
        raise SessionError("Only an interrupted (running) session can be aborted this way.")
    aborted = with_abort(bundle.session, reason)
    save_session(processed_root, replace(bundle, session=aborted))
    return aborted
