"""Experiment sessions: metadata, state machine and persistence (``data/processed``).

Layout (relative to the processed root, default ``data/processed``)::

    experiment-002/session-001/
        session.json      status, environment, timestamps of every controller event, the
                          recording association and its alignment (rewritten atomically)
        schedule.json     the complete pre-generated schedule (written once, never modified)
        schedule.txt      printable / paper version of the schedule (written once)

Principles: nothing is overwritten (a session directory is created exclusively), unknown values
are stored as explicit ``null`` and listed in ``unknown_fields``, and a session that was
interrupted after recording began is *aborted*, never resumed.
"""

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from thought_experiment.io.summary_writer import to_jsonable, write_json
from thought_experiment.registry import list_experiment_ids
from thought_experiment.schedule import (
    ProtocolConfig,
    Schedule,
    ScheduleError,
    generate_schedule,
    new_seed,
    parse_schedule,
    render_schedule_text,
    validate_reproducible,
)
from thought_experiment.strict_table import StrictTable

SCHEMA_VERSION = 1
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_RESULTS_DIR = Path("results")
SESSION_FILE = "session.json"
SCHEDULE_FILE = "schedule.json"
SCHEDULE_TEXT_FILE = "schedule.txt"
SESSION_ID_PATTERN = re.compile(r"^session-\d{3}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class SessionError(ValueError):
    """Invalid session metadata or an invalid session operation."""


class SessionKind(StrEnum):
    PARTICIPANT = "participant"
    NO_PARTICIPANT_CONTROL = "no_participant_control"


class SessionStatus(StrEnum):
    PREPARED = "prepared"
    RUNNING = "running"  # recording marked; a session found in this state was interrupted
    COMPLETED = "completed"
    ABORTED = "aborted"


class CueMode(StrEnum):
    TERMINAL = "terminal"  # one text line printed at each interval boundary, nothing else
    SILENT = "silent"  # nothing printed; the operator follows the paper schedule


class EventKind(StrEnum):
    RECORD_START_MARK = "record_start_mark"
    INTERVAL_START = "interval_start"
    SCHEDULE_END = "schedule_end"
    RECORD_STOP_MARK = "record_stop_mark"


class AlignmentStatus(StrEnum):
    NOT_ALIGNED = "not_aligned"
    CONSISTENCY_CHECKED = "consistency_checked"  # automatic plausibility checks passed
    VALIDATED = "validated"  # operator supplied evidence for the uncertainty bound


class SyncMethod(StrEnum):
    MANUAL_MARKER = "manual_marker"  # operator presses Enter right after pressing Record
    DRIVER_TIMING = "driver_timing"  # direct acquisition: buffer arrival times, monotonic clock


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SessionError(message)


def _parse_iso(value: str, what: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise SessionError(f"{what} is not an ISO-8601 timestamp: {value!r}") from None


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Environment:
    """Measurement conditions. ``None`` means *unknown*; nothing is assumed."""

    receiver_position: str | None = None
    antenna_position: str | None = None
    router_status: str | None = None
    phone_status: str | None = None
    computer_position: str | None = None
    subject_position: str | None = None
    center_frequency_hz: float | None = None
    receiver_gain_db: float | None = None
    sample_rate_hz: int | None = None
    unknown_fields: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.center_frequency_hz is not None:
            _check(
                math.isfinite(self.center_frequency_hz) and self.center_frequency_hz > 0,
                "center_frequency_hz must be finite and > 0.",
            )
        _check(
            self.receiver_gain_db is None or math.isfinite(self.receiver_gain_db),
            "receiver_gain_db must be finite.",
        )
        _check(self.sample_rate_hz is None or self.sample_rate_hz > 0, "sample rate must be > 0.")
        object.__setattr__(self, "unknown_fields", self._unknown())

    def _unknown(self) -> tuple[str, ...]:
        names = (
            "receiver_position",
            "antenna_position",
            "router_status",
            "phone_status",
            "computer_position",
            "subject_position",
            "center_frequency_hz",
            "receiver_gain_db",
            "sample_rate_hz",
        )
        return tuple(name for name in names if getattr(self, name) is None)


@dataclass(frozen=True)
class Event:
    """One controller event. ``monotonic_ns`` has an arbitrary origin: only differences count."""

    kind: EventKind
    interval_index: int | None
    planned_offset_s: float | None
    monotonic_ns: int
    wall_utc: str
    wall_local: str  # naive local time, comparable with the SDR++ file-name timestamp
    cue_emitted: bool

    def __post_init__(self) -> None:
        _check(self.monotonic_ns >= 0, "monotonic_ns must be >= 0.")
        _check(
            (self.kind is EventKind.INTERVAL_START) == (self.interval_index is not None),
            "Only interval_start events carry an interval_index.",
        )
        _parse_iso(self.wall_utc, "wall_utc")
        _check(
            _parse_iso(self.wall_local, "wall_local").tzinfo is None, "wall_local must be naive."
        )


@dataclass(frozen=True)
class AlignmentCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class AlignmentValidation:
    """Operator-supplied evidence that the stated uncertainty bound holds (not computed here)."""

    measured_uncertainty_s: float
    evidence: str
    validated_utc: str


@dataclass(frozen=True)
class Alignment:
    """How controller time maps onto the IQ stream, and how far that can be trusted.

    Sample 0 of the recording is *assumed* to coincide with the record-start mark, within
    ``declared_uncertainty_s`` (a conservative bound, not a measurement).
    """

    status: AlignmentStatus
    method: SyncMethod
    declared_uncertainty_s: float
    checks: tuple[AlignmentCheck, ...]
    validation: AlignmentValidation | None

    def __post_init__(self) -> None:
        _check(
            math.isfinite(self.declared_uncertainty_s) and self.declared_uncertainty_s > 0,
            "declared_uncertainty_s must be finite and > 0.",
        )
        _check(
            (self.status is AlignmentStatus.VALIDATED) == (self.validation is not None),
            "validation evidence is required for, and only for, a validated alignment.",
        )
        if self.status is not AlignmentStatus.NOT_ALIGNED:
            _check(
                bool(self.checks) and all(c.passed for c in self.checks),
                "An aligned recording must have passed every consistency check.",
            )
        if self.validation is not None:
            _check(
                math.isfinite(self.validation.measured_uncertainty_s)
                and 0 < self.validation.measured_uncertainty_s <= self.declared_uncertainty_s,
                "measured uncertainty must be > 0 and not exceed the declared uncertainty.",
            )
            _check(bool(self.validation.evidence.strip()), "validation evidence must be given.")


@dataclass(frozen=True)
class AcquisitionGap:
    """A run of samples the recorder had to drop (filled with mid-scale values in the file)."""

    start_sample: int
    n_samples: int


@dataclass(frozen=True)
class AcquisitionLink:
    """Timing facts of a direct acquisition (the sidecar holds the full per-buffer detail).

    ``mark_offset_s`` is the monotonic time of the record-start mark minus the *estimated* time
    of sample 0; the sample at controller time ``t`` (seconds after the mark) is therefore
    ``(t + mark_offset_s) * effective_sample_rate_hz``. ``timing_uncertainty_s`` includes the
    ASSUMED ``latency_bound_s`` (never observable with this driver) and has not been validated
    against an independent reference.
    """

    sidecar_file: str
    sidecar_sha256: str
    mark_offset_s: float
    effective_sample_rate_hz: float
    clock_error_ppm: float
    timing_uncertainty_s: float
    latency_bound_s: float
    dropped_samples: int
    gaps: tuple[AcquisitionGap, ...]

    def __post_init__(self) -> None:
        _check(bool(SHA256_PATTERN.match(self.sidecar_sha256)), "sidecar_sha256 is invalid.")
        _check(
            bool(self.sidecar_file) and "/" not in self.sidecar_file,
            "sidecar_file must be a bare file name.",
        )
        _check(
            all(
                math.isfinite(v)
                for v in (
                    self.mark_offset_s,
                    self.effective_sample_rate_hz,
                    self.clock_error_ppm,
                    self.timing_uncertainty_s,
                    self.latency_bound_s,
                )
            )
            and self.effective_sample_rate_hz > 0
            and self.timing_uncertainty_s > 0,
            "acquisition timing values must be finite; rate and uncertainty must be > 0.",
        )
        _check(
            self.dropped_samples == sum(g.n_samples for g in self.gaps),
            "dropped_samples must equal the sum of the gaps.",
        )


@dataclass(frozen=True)
class RecordingAssociation:
    """The registered recording that belongs to a session (checksum from the registry)."""

    file_name: str
    sha256: str
    sample_rate_hz: int
    n_samples: int
    duration_s: float
    registered_utc: str
    alignment: Alignment
    acquisition: AcquisitionLink | None = None  # set for direct acquisitions only

    def __post_init__(self) -> None:
        _check(
            (self.acquisition is not None) == (self.alignment.method is SyncMethod.DRIVER_TIMING),
            "Acquisition timing is required for, and only for, the driver-timing method.",
        )
        _check(
            bool(self.file_name) and "/" not in self.file_name,
            "file_name must be a bare file name.",
        )
        _check(bool(SHA256_PATTERN.match(self.sha256)), "sha256 must be 64 lowercase hex digits.")
        _check(self.sample_rate_hz > 0 and self.n_samples > 0, "sample rate/samples must be > 0.")
        _parse_iso(self.registered_utc, "registered_utc")


@dataclass(frozen=True)
class Session:
    schema_version: int
    session_id: str
    experiment_id: str
    kind: SessionKind
    status: SessionStatus
    created_utc: str
    seed: int
    schedule_sha256: str
    cue_mode: CueMode
    environment: Environment
    like_session_id: str | None  # a no-participant run that repeats another session's schedule
    events: tuple[Event, ...]
    abort_reason: str | None
    operator_notes: tuple[str, ...]
    recording: RecordingAssociation | None

    def __post_init__(self) -> None:
        _check(self.schema_version == SCHEMA_VERSION, f"Unsupported schema {self.schema_version}.")
        _check(bool(SESSION_ID_PATTERN.match(self.session_id)), "session_id must be 'session-NNN'.")
        _check(bool(SHA256_PATTERN.match(self.schedule_sha256)), "schedule_sha256 is invalid.")
        _parse_iso(self.created_utc, "created_utc")
        ns = [e.monotonic_ns for e in self.events]
        _check(ns == sorted(ns), "Event timestamps must be non-decreasing (monotonic clock).")
        _check(
            (self.status is SessionStatus.PREPARED) == (not self.events),
            "A prepared session has no events, and only a prepared session may lack them.",
        )
        _check(
            (self.status is SessionStatus.ABORTED) == (self.abort_reason is not None),
            "abort_reason must be set if, and only if, the session is aborted.",
        )
        if self.status is SessionStatus.COMPLETED:
            _check(
                self.events[0].kind is EventKind.RECORD_START_MARK
                and self.events[-1].kind is EventKind.RECORD_STOP_MARK,
                "A completed session must start with a record-start and end with a stop mark.",
            )
        if self.status is SessionStatus.RUNNING:
            _check(
                self.events[0].kind is EventKind.RECORD_START_MARK,
                "A running session starts with the record-start mark.",
            )
        _check(
            self.recording is None or self.status is SessionStatus.COMPLETED,
            "Only a completed session can have a recording.",
        )
        _check(
            self.like_session_id is None
            or (
                self.kind is SessionKind.NO_PARTICIPANT_CONTROL
                and bool(SESSION_ID_PATTERN.match(self.like_session_id))
            ),
            "like_session_id is only valid for a no-participant control session.",
        )

    @property
    def participant_present(self) -> bool:
        return self.kind is SessionKind.PARTICIPANT


@dataclass(frozen=True)
class SessionBundle:
    session: Session
    schedule: Schedule


# --------------------------------------------------------------------------------------
# Validation against the schedule
# --------------------------------------------------------------------------------------


def validate_session(session: Session, schedule: Schedule) -> None:
    """Check the events against the schedule (called on every load and save)."""
    n_intervals = len(schedule.intervals)
    starts = [e for e in session.events if e.kind is EventKind.INTERVAL_START]
    _check(
        [e.interval_index for e in starts] == list(range(len(starts))),
        "Interval-start events must be consecutive from interval 0.",
    )
    _check(len(starts) <= n_intervals, "More interval-start events than scheduled intervals.")
    for event in starts:
        index = -1 if event.interval_index is None else event.interval_index
        _check(
            event.planned_offset_s is not None
            and abs(event.planned_offset_s - schedule.intervals[index].start_s) < 1e-9,
            f"Event for interval {index} does not carry the scheduled offset.",
        )
    if session.status is SessionStatus.COMPLETED:
        _check(len(starts) == n_intervals, "A completed session has every interval-start event.")
        kinds = [e.kind for e in session.events]
        _check(
            kinds.count(EventKind.RECORD_START_MARK) == 1
            and kinds.count(EventKind.SCHEDULE_END) == 1
            and kinds.count(EventKind.RECORD_STOP_MARK) == 1
            and kinds[-2:] == [EventKind.SCHEDULE_END, EventKind.RECORD_STOP_MARK],
            "A completed session needs one start mark, schedule end and stop mark, in order.",
        )
    _check(session.like_session_id != session.session_id, "A session cannot be 'like' itself.")


# --------------------------------------------------------------------------------------
# Paths and persistence
# --------------------------------------------------------------------------------------


def session_dir(processed_root: Path, experiment_id: str, session_id: str) -> Path:
    _check(bool(SESSION_ID_PATTERN.match(session_id)), f"Bad session id {session_id!r}.")
    return processed_root / experiment_id / session_id


def results_dir(results_root: Path, experiment_id: str, session_id: str) -> Path:
    _check(bool(SESSION_ID_PATTERN.match(session_id)), f"Bad session id {session_id!r}.")
    return results_root / experiment_id / session_id


def list_session_ids(processed_root: Path, experiment_id: str) -> list[str]:
    base = processed_root / experiment_id
    if not base.is_dir():
        return []
    return sorted(
        d.name
        for d in base.iterdir()
        if SESSION_ID_PATTERN.match(d.name) and (d / SESSION_FILE).is_file()
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_environment(table: StrictTable) -> Environment:
    stored_unknown = table.require_str_list("unknown_fields")
    env = Environment(
        receiver_position=table.nullable_str("receiver_position"),
        antenna_position=table.nullable_str("antenna_position"),
        router_status=table.nullable_str("router_status"),
        phone_status=table.nullable_str("phone_status"),
        computer_position=table.nullable_str("computer_position"),
        subject_position=table.nullable_str("subject_position"),
        center_frequency_hz=table.nullable_float("center_frequency_hz"),
        receiver_gain_db=table.nullable_float("receiver_gain_db"),
        sample_rate_hz=table.nullable_int("sample_rate_hz"),
    )
    table.finish()
    _check(
        sorted(stored_unknown) == sorted(env.unknown_fields),
        "environment.unknown_fields is inconsistent with the null values.",
    )
    return env


def _parse_event(table: StrictTable) -> Event:
    try:
        kind = EventKind(table.require_str("kind"))
    except ValueError:
        raise SessionError("Unknown event kind.") from None
    event = Event(
        kind=kind,
        interval_index=table.nullable_int("interval_index"),
        planned_offset_s=table.nullable_float("planned_offset_s"),
        monotonic_ns=table.require_int("monotonic_ns"),
        wall_utc=table.require_str("wall_utc"),
        wall_local=table.require_str("wall_local"),
        cue_emitted=table.require_bool("cue_emitted"),
    )
    table.finish()
    return event


def _parse_alignment(table: StrictTable) -> Alignment:
    try:
        status = AlignmentStatus(table.require_str("status"))
        method = SyncMethod(table.require_str("method"))
    except ValueError:
        raise SessionError("Unknown alignment status or method.") from None
    checks = [
        AlignmentCheck(t.require_str("name"), t.require_bool("passed"), t.require_str("detail"))
        for t in table.require_table_list("checks")
    ]
    validation_table = table.nullable_table("validation")
    validation = None
    if validation_table is not None:
        validation = AlignmentValidation(
            validation_table.require_float("measured_uncertainty_s"),
            validation_table.require_str("evidence"),
            validation_table.require_str("validated_utc"),
        )
        validation_table.finish()
    alignment = Alignment(
        status, method, table.require_float("declared_uncertainty_s"), tuple(checks), validation
    )
    table.finish()
    return alignment


def _parse_acquisition(table: StrictTable) -> AcquisitionLink:
    link = AcquisitionLink(
        sidecar_file=table.require_str("sidecar_file"),
        sidecar_sha256=table.require_str("sidecar_sha256"),
        mark_offset_s=table.require_float("mark_offset_s"),
        effective_sample_rate_hz=table.require_float("effective_sample_rate_hz"),
        clock_error_ppm=table.require_float("clock_error_ppm"),
        timing_uncertainty_s=table.require_float("timing_uncertainty_s"),
        latency_bound_s=table.require_float("latency_bound_s"),
        dropped_samples=table.require_int("dropped_samples"),
        gaps=tuple(
            AcquisitionGap(g.require_int("start_sample"), g.require_int("n_samples"))
            for g in table.require_table_list("gaps")
        ),
    )
    table.finish()
    return link


def _parse_recording(table: StrictTable) -> RecordingAssociation:
    acquisition_table = table.sub("acquisition")  # absent in sessions made before acquisition
    recording = RecordingAssociation(
        file_name=table.require_str("file_name"),
        sha256=table.require_str("sha256"),
        sample_rate_hz=table.require_int("sample_rate_hz"),
        n_samples=table.require_int("n_samples"),
        duration_s=table.require_float("duration_s"),
        registered_utc=table.require_str("registered_utc"),
        alignment=_parse_alignment(table.require_table("alignment")),
        acquisition=None if acquisition_table is None else _parse_acquisition(acquisition_table),
    )
    table.finish()
    return recording


def parse_session(value: object) -> Session:
    table = StrictTable.from_object(value, "session", SessionError)
    try:
        kind = SessionKind(table.require_str("kind"))
        status = SessionStatus(table.require_str("status"))
        cue_mode = CueMode(table.require_str("cue_mode"))
    except ValueError:
        raise SessionError("Unknown session kind, status or cue_mode.") from None
    recording_table = table.nullable_table("recording")
    session = Session(
        schema_version=table.require_int("schema_version"),
        session_id=table.require_str("session_id"),
        experiment_id=table.require_str("experiment_id"),
        kind=kind,
        status=status,
        created_utc=table.require_str("created_utc"),
        seed=table.require_int("seed"),
        schedule_sha256=table.require_str("schedule_sha256"),
        cue_mode=cue_mode,
        environment=_parse_environment(table.require_table("environment")),
        like_session_id=table.nullable_str("like_session_id"),
        events=tuple(_parse_event(t) for t in table.require_table_list("events")),
        abort_reason=table.nullable_str("abort_reason"),
        operator_notes=tuple(table.require_str_list("operator_notes")),
        recording=None if recording_table is None else _parse_recording(recording_table),
    )
    table.finish()
    return session


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SessionError(f"{path} is missing.") from None
    except json.JSONDecodeError as exc:
        raise SessionError(f"{path} is not valid JSON: {exc}") from exc


def load_session(processed_root: Path, experiment_id: str, session_id: str) -> SessionBundle:
    directory = session_dir(processed_root, experiment_id, session_id)
    session = parse_session(_read_json(directory / SESSION_FILE))
    _check(
        (session.experiment_id, session.session_id) == (experiment_id, session_id),
        f"{directory / SESSION_FILE} declares a different experiment/session id.",
    )
    schedule_path = directory / SCHEDULE_FILE
    actual = (
        _sha256_text(schedule_path.read_text(encoding="utf-8")) if schedule_path.is_file() else ""
    )
    _check(
        actual == session.schedule_sha256,
        f"{schedule_path} is missing or was modified after the session was prepared.",
    )
    try:
        schedule = parse_schedule(_read_json(schedule_path))
        validate_reproducible(schedule)
    except ScheduleError as exc:
        raise SessionError(f"Invalid schedule in {schedule_path}: {exc}") from exc
    _check(schedule.seed == session.seed, "Session seed differs from the schedule seed.")
    validate_session(session, schedule)
    return SessionBundle(session, schedule)


def save_session(processed_root: Path, bundle: SessionBundle) -> None:
    """Validate and atomically rewrite ``session.json`` (the schedule is never rewritten)."""
    validate_session(bundle.session, bundle.schedule)
    directory = session_dir(processed_root, bundle.session.experiment_id, bundle.session.session_id)
    target = directory / SESSION_FILE
    _check(target.is_file(), f"{target} does not exist; sessions are created with prepare.")
    temp = target.with_suffix(".json.tmp")
    write_json(bundle.session, temp)
    os.replace(temp, target)


def next_session_id(processed_root: Path, experiment_id: str) -> str:
    numbers = [int(s.split("-")[1]) for s in list_session_ids(processed_root, experiment_id)]
    return f"session-{max(numbers, default=0) + 1:03d}"


def create_session(
    data_root: Path,
    processed_root: Path,
    experiment_id: str,
    *,
    kind: SessionKind = SessionKind.PARTICIPANT,
    session_id: str | None = None,
    seed: int | None = None,
    protocol: ProtocolConfig | None = None,
    cue_mode: CueMode = CueMode.TERMINAL,
    environment: Environment | None = None,
    like_session_id: str | None = None,
) -> SessionBundle:
    """Generate the full schedule and write a new session. Never overwrites anything.

    ``like_session_id`` copies the seed and protocol of an existing session so a no-participant
    control run uses the identical timing and cue order.
    """
    if experiment_id not in list_experiment_ids(data_root):
        raise SessionError(f"Experiment {experiment_id!r} is not registered under {data_root}.")
    environment = environment or Environment()
    if like_session_id is not None:
        _check(
            kind is SessionKind.NO_PARTICIPANT_CONTROL,
            "--like is only for no-participant control runs.",
        )
        reference = load_session(processed_root, experiment_id, like_session_id)
        _check(seed is None and protocol is None, "--like cannot be combined with --seed/protocol.")
        seed, protocol = reference.schedule.seed, reference.schedule.protocol
    if kind is SessionKind.NO_PARTICIPANT_CONTROL:
        environment = replace(
            environment, subject_position="none (no-participant control run; nobody near antenna)"
        )
    session_id = session_id or next_session_id(processed_root, experiment_id)
    directory = session_dir(processed_root, experiment_id, session_id)
    seed = new_seed() if seed is None else seed
    try:
        schedule = generate_schedule(seed, protocol)
    except ScheduleError as exc:
        raise SessionError(str(exc)) from exc
    schedule_text = json_text(schedule)
    session = Session(
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        experiment_id=experiment_id,
        kind=kind,
        status=SessionStatus.PREPARED,
        created_utc=now_utc(),
        seed=seed,
        schedule_sha256=_sha256_text(schedule_text),
        cue_mode=cue_mode,
        environment=environment,
        like_session_id=like_session_id,
        events=(),
        abort_reason=None,
        operator_notes=(),
        recording=None,
    )
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SessionError(
            f"{directory} already exists; refusing to overwrite a session."
        ) from None
    with (directory / SCHEDULE_FILE).open("x", encoding="utf-8") as handle:
        handle.write(schedule_text)
    with (directory / SCHEDULE_TEXT_FILE).open("x", encoding="utf-8") as handle:
        handle.write(render_schedule_text(schedule, session_id))
    with (directory / SESSION_FILE).open("x", encoding="utf-8") as handle:
        handle.write(json_text(session))
    return SessionBundle(session, schedule)


def json_text(value: object) -> str:
    """The exact text :func:`write_json` would write (so hashes match the file on disk)."""
    return json.dumps(to_jsonable(value), indent=2, allow_nan=False) + "\n"


# --------------------------------------------------------------------------------------
# State transitions (pure: each returns a new session)
# --------------------------------------------------------------------------------------


def with_event(session: Session, event: Event) -> Session:
    status = session.status
    if event.kind is EventKind.RECORD_START_MARK:
        _check(status is SessionStatus.PREPARED, "The record-start mark can only be set once.")
        status = SessionStatus.RUNNING
    elif event.kind is EventKind.RECORD_STOP_MARK:
        _check(status is SessionStatus.RUNNING, "Stop mark requires a running session.")
        status = SessionStatus.COMPLETED
    else:
        _check(status is SessionStatus.RUNNING, "Events require a running session.")
    return replace(session, status=status, events=(*session.events, event))


def with_abort(session: Session, reason: str) -> Session:
    _check(
        session.status in (SessionStatus.PREPARED, SessionStatus.RUNNING),
        f"A {session.status.value} session cannot be aborted.",
    )
    _check(bool(reason.strip()), "An abort reason is required.")
    return replace(session, status=SessionStatus.ABORTED, abort_reason=reason)
