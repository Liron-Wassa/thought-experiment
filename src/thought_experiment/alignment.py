"""Mapping controller time onto IQ sample offsets, and deciding how far that can be trusted.

What is and is not known
------------------------
SDR++ and the controller are separate programs. The only link between them is the operator
pressing Record in SDR++ and then Enter in the controller (the *record-start mark*). The file
name carries the start time with 1 s resolution; neither tells the exact sample at which the
mark occurred. This module therefore *assumes* sample 0 coincides with the mark and attaches a
conservative, operator-declared uncertainty (``declared_uncertainty_s``, default 2 s, roughly
human reaction plus window switching). That bound is **not measured**. Consequences:

* Every analysed window is shrunk by ``uncertainty + transition`` seconds at *both* edges, so
  that, if the bound holds, no sample from a neighbouring interval enters a window.
* Automatic checks (sample rate, centre frequency from the file name, file-name time versus mark
  time, file duration versus controller span, coverage of the schedule) can only reject files
  that are plainly wrong or ambiguous. They cannot prove the bound.
* Only evidence supplied by the operator (``validate_alignment``) can raise the status to
  ``validated``, which classification requires.

Direct acquisition (``SyncMethod.DRIVER_TIMING``)
-------------------------------------------------
When the recording was made by ``acquisition.py`` in the same process as the controller, both
use one monotonic clock and the recorder estimates the time of sample 0 from buffer arrival
times, with a measured scatter and an *assumed* latency bound (see that module). Sample indices
then follow from ``AcquisitionLink`` instead of from the assumption "sample 0 == mark". The
guard intervals still use the schedule's declared bound, so the estimate only has to be better
than that bound for the windows to stay conservative; it is not a proof, and the status stays
``consistency_checked`` until the operator supplies independent evidence. Windows that overlap
a known dropped-sample gap are excluded.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum

from thought_experiment.acquisition import AcquisitionRecord, Termination
from thought_experiment.registry import parse_recorded_at
from thought_experiment.schedule import Interval, IntervalKind, Task
from thought_experiment.session import (
    AcquisitionGap,
    AcquisitionLink,
    Alignment,
    AlignmentCheck,
    AlignmentStatus,
    AlignmentValidation,
    Event,
    EventKind,
    Session,
    SessionBundle,
    SessionStatus,
    SyncMethod,
)

_SDRPP_FREQUENCY = re.compile(r"^baseband_(\d+)Hz_")


class AlignmentError(ValueError):
    """Alignment is impossible, ambiguous or not validated well enough for the requested use."""


class _Rank(IntEnum):
    NOT_ALIGNED = 0
    CONSISTENCY_CHECKED = 1
    VALIDATED = 2


def parse_center_frequency_hz(file_name: str) -> float | None:
    """Centre frequency (Hz) from an SDR++ file name, or None if it does not match."""
    match = _SDRPP_FREQUENCY.match(file_name)
    return None if match is None else float(match.group(1))


@dataclass(frozen=True)
class RecordingFacts:
    """What is known about a recording before it is associated with a session."""

    file_name: str
    sample_rate_hz: int
    n_samples: int

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz


@dataclass(frozen=True)
class IntervalTiming:
    """Actual controller-time bounds of a scheduled interval (seconds after the start mark)."""

    interval_index: int
    interval: Interval
    start_s: float
    end_s: float


@dataclass(frozen=True)
class SampleWindow:
    """A candidate analysis window in IQ sample offsets (``[start_sample, end_sample)``)."""

    interval_index: int
    kind: IntervalKind
    task: Task | None
    trial_id: str | None
    nominal_start_sample: int
    nominal_end_sample: int
    start_sample: int
    end_sample: int
    usable: bool
    reason: str | None  # why it is unusable

    @property
    def n_samples(self) -> int:
        return self.end_sample - self.start_sample


def _event(session: Session, kind: EventKind) -> Event:
    for event in session.events:
        if event.kind is kind:
            return event
    raise AlignmentError(f"{session.session_id} has no {kind.value} event.")


def actual_interval_timings(bundle: SessionBundle) -> list[IntervalTiming]:
    """Actual (monotonic-clock) interval bounds relative to the record-start mark."""
    session = bundle.session
    if session.status is not SessionStatus.COMPLETED:
        raise AlignmentError(f"{session.session_id} is {session.status.value}, not completed.")
    origin = _event(session, EventKind.RECORD_START_MARK).monotonic_ns
    starts = [e for e in session.events if e.kind is EventKind.INTERVAL_START]
    ends = [
        *(e.monotonic_ns for e in starts[1:]),
        _event(session, EventKind.SCHEDULE_END).monotonic_ns,
    ]
    return [
        IntervalTiming(i, interval, (start.monotonic_ns - origin) / 1e9, (end - origin) / 1e9)
        for i, (interval, start, end) in enumerate(
            zip(bundle.schedule.intervals, starts, ends, strict=True)
        )
    ]


def controller_span_s(session: Session) -> float:
    start = _event(session, EventKind.RECORD_START_MARK).monotonic_ns
    stop = _event(session, EventKind.RECORD_STOP_MARK).monotonic_ns
    return (stop - start) / 1e9


def evaluate_checks(
    bundle: SessionBundle, facts: RecordingFacts, uncertainty_s: float
) -> tuple[AlignmentCheck, ...]:
    """Run every automatic plausibility check (all must pass; none proves the bound)."""
    session, env = bundle.session, bundle.session.environment
    checks: list[AlignmentCheck] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(AlignmentCheck(name, passed, detail))

    add(
        "sample_rate",
        env.sample_rate_hz is not None and facts.sample_rate_hz == env.sample_rate_hz,
        f"file {facts.sample_rate_hz} S/s, session expects {env.sample_rate_hz}",
    )
    name_freq = parse_center_frequency_hz(facts.file_name)
    add(
        "center_frequency",
        name_freq is not None
        and env.center_frequency_hz is not None
        and abs(name_freq - env.center_frequency_hz) < 1.0,
        f"file name says {name_freq} Hz, session expects {env.center_frequency_hz} Hz",
    )
    start_mark = _event(session, EventKind.RECORD_START_MARK)
    stamp = parse_recorded_at(facts.file_name)
    if stamp is None:
        add("file_name_time", False, "no SDR++ timestamp in the file name")
    else:
        diff = (
            datetime.fromisoformat(start_mark.wall_local) - datetime.fromisoformat(stamp)
        ).total_seconds()
        tolerance = uncertainty_s + 1.0  # +1 s: the file name is truncated to whole seconds
        add(
            "file_name_time",
            abs(diff) <= tolerance,
            f"start mark is {diff:+.1f} s from the file-name time (tolerance {tolerance:g} s)",
        )
    span = controller_span_s(session)
    add(
        "duration_vs_controller_span",
        abs(facts.duration_s - span) <= 2 * uncertainty_s,
        f"file {facts.duration_s:.2f} s, controller start->stop {span:.2f} s "
        f"(tolerance {2 * uncertainty_s:g} s)",
    )
    task_ends = [t.end_s for t in actual_interval_timings(bundle) if t.interval.task is not None]
    needed = max(task_ends) + uncertainty_s
    add(
        "covers_analysed_intervals",
        facts.duration_s >= needed,
        f"file {facts.duration_s:.2f} s, last trial ends at {max(task_ends):.2f} s "
        f"(+{uncertainty_s:g} s uncertainty)",
    )
    return tuple(checks)


def build_alignment(
    checks: tuple[AlignmentCheck, ...],
    uncertainty_s: float,
    method: SyncMethod = SyncMethod.MANUAL_MARKER,
) -> Alignment:
    """CONSISTENCY_CHECKED alignment, or :class:`AlignmentError` listing every failed check."""
    failed = [c for c in checks if not c.passed]
    if failed:
        raise AlignmentError(
            "Recording rejected, alignment is implausible or ambiguous: "
            + "; ".join(f"{c.name} ({c.detail})" for c in failed)
        )
    return Alignment(AlignmentStatus.CONSISTENCY_CHECKED, method, uncertainty_s, checks, None)


def acquisition_link(
    bundle: SessionBundle, record: AcquisitionRecord, sidecar_file: str, sidecar_sha256: str
) -> AcquisitionLink:
    """Timing facts for the session's recording (needs a valid timing model)."""
    model = record.timing
    if not model.valid:
        raise AlignmentError(f"The acquisition timing model is not valid: {model.reason}.")
    mark = _event(bundle.session, EventKind.RECORD_START_MARK)
    return AcquisitionLink(
        sidecar_file=sidecar_file,
        sidecar_sha256=sidecar_sha256,
        mark_offset_s=(mark.monotonic_ns - model.sample0_monotonic_ns) / 1e9,
        effective_sample_rate_hz=model.effective_sample_rate_hz,
        clock_error_ppm=model.clock_error_ppm,
        timing_uncertainty_s=model.uncertainty_s,
        latency_bound_s=model.latency_bound_s,
        dropped_samples=record.dropped_samples,
        gaps=tuple(AcquisitionGap(g.start_sample, g.n_samples) for g in record.gaps),
    )


def evaluate_acquisition_checks(
    bundle: SessionBundle,
    facts: RecordingFacts,
    record: AcquisitionRecord,
    link: AcquisitionLink,
    uncertainty_s: float,
) -> tuple[AlignmentCheck, ...]:
    """Plausibility checks for a direct acquisition (all must pass; none proves the bound)."""
    env = bundle.session.environment
    checks: list[AlignmentCheck] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(AlignmentCheck(name, passed, detail))

    device = record.device
    add(
        "sample_rate",
        env.sample_rate_hz is not None
        and facts.sample_rate_hz == env.sample_rate_hz == device.sample_rate_hz,
        f"file {facts.sample_rate_hz} S/s, device read-back {device.sample_rate_hz}, "
        f"session expects {env.sample_rate_hz}",
    )
    add(
        "center_frequency",
        env.center_frequency_hz is not None
        and abs(device.center_frequency_hz - env.center_frequency_hz) < 1.0,
        f"device read-back {device.center_frequency_hz} Hz, session expects "
        f"{env.center_frequency_hz} Hz",
    )
    add(
        "gain",
        env.receiver_gain_db is not None
        and abs(device.gain_tenth_db / 10 - env.receiver_gain_db) < 0.05,
        f"device read-back {device.gain_tenth_db / 10:g} dB, session expects "
        f"{env.receiver_gain_db} dB",
    )
    add(
        "acquisition_completed",
        record.termination is Termination.COMPLETED and record.wav_finalized,
        f"termination {record.termination.value}, finalized {record.wav_finalized}",
    )
    add(
        "sample_count",
        facts.n_samples == record.n_samples_written == record.n_samples_from_driver,
        f"file {facts.n_samples}, written {record.n_samples_written}, delivered by driver "
        f"{record.n_samples_from_driver}",
    )
    add(
        "no_unexplained_loss",
        record.timing.valid and not record.timing.suspected_loss,
        f"timing model valid={record.timing.valid}, suspected loss="
        f"{record.timing.suspected_loss}, clock error {link.clock_error_ppm:+.1f} ppm",
    )
    add(
        "timing_within_guard",
        link.timing_uncertainty_s <= uncertainty_s,
        f"driver-timing uncertainty +/-{link.timing_uncertainty_s:.3f} s (includes an ASSUMED "
        f"{link.latency_bound_s:g} s latency bound), declared bound +/-{uncertainty_s:g} s",
    )
    add(
        "mark_after_sample0",
        link.mark_offset_s > 0,
        f"record-start mark is {link.mark_offset_s:.3f} s after the estimated sample 0",
    )
    task_ends = [t.end_s for t in actual_interval_timings(bundle) if t.interval.task is not None]
    needed = (max(task_ends) + link.mark_offset_s) + uncertainty_s
    add(
        "covers_analysed_intervals",
        facts.duration_s >= needed,
        f"file {facts.duration_s:.2f} s, last trial ends at "
        f"{max(task_ends) + link.mark_offset_s:.2f} s in the file (+{uncertainty_s:g} s)",
    )
    return tuple(checks)


def alignment_status(session: Session) -> AlignmentStatus:
    if session.recording is None:
        return AlignmentStatus.NOT_ALIGNED
    return session.recording.alignment.status


def require_alignment(session: Session, minimum: AlignmentStatus) -> Alignment:
    """Return the session's alignment, or raise unless it reaches ``minimum``."""
    status = alignment_status(session)
    if _Rank[status.name] < _Rank[minimum.name] or session.recording is None:
        raise AlignmentError(
            f"{session.session_id} alignment is '{status.value}'; '{minimum.value}' is required "
            "for this step."
        )
    return session.recording.alignment


def validated_alignment(
    alignment: Alignment, measured_uncertainty_s: float, evidence: str, validated_utc: str
) -> Alignment:
    """Upgrade to VALIDATED using operator-supplied evidence (the bound is never computed)."""
    if alignment.status is AlignmentStatus.NOT_ALIGNED:
        raise AlignmentError("Cannot validate an alignment that has not passed its checks.")
    if not evidence.strip():
        raise AlignmentError("Validation requires a description of the evidence.")
    if not 0 < measured_uncertainty_s <= alignment.declared_uncertainty_s:
        raise AlignmentError(
            f"Measured uncertainty {measured_uncertainty_s:g} s must be > 0 and not exceed the "
            f"declared {alignment.declared_uncertainty_s:g} s (the guard intervals were sized "
            "for the declared value)."
        )
    return Alignment(
        AlignmentStatus.VALIDATED,
        alignment.method,
        alignment.declared_uncertainty_s,
        alignment.checks,
        AlignmentValidation(measured_uncertainty_s, evidence.strip(), validated_utc),
    )


def _overlapping_gap(gaps: Sequence[AcquisitionGap], start: int, end: int) -> AcquisitionGap | None:
    return next(
        (g for g in gaps if g.start_sample < end and g.start_sample + g.n_samples > start), None
    )


def plan_windows(
    bundle: SessionBundle,
    *,
    sample_rate_hz: int,
    n_samples: int,
    uncertainty_s: float,
    acquisition: AcquisitionLink | None = None,
) -> list[SampleWindow]:
    """Guarded analysis windows (TASK and REST intervals) as IQ sample ranges.

    Each interval loses ``uncertainty_s + transition_exclusion_s`` at both edges. Windows that
    become shorter than ``min_analysis_window_s`` (e.g. the 5 s rests under a 2 s uncertainty)
    or that leave the recording, or (direct acquisition) that overlap dropped samples, are kept
    in the list, flagged unusable with the reason.

    Without ``acquisition`` sample 0 is assumed to coincide with the record-start mark.
    """
    protocol = bundle.schedule.protocol
    offset_s = 0.0 if acquisition is None else acquisition.mark_offset_s
    rate = float(sample_rate_hz) if acquisition is None else acquisition.effective_sample_rate_hz
    gaps = () if acquisition is None else acquisition.gaps
    guard = uncertainty_s + protocol.transition_exclusion_s
    windows: list[SampleWindow] = []
    for timing in actual_interval_timings(bundle):
        kind = timing.interval.kind
        if kind not in (IntervalKind.TASK, IntervalKind.REST):
            continue
        nominal_start = round((timing.start_s + offset_s) * rate)
        nominal_end = round((timing.end_s + offset_s) * rate)
        start = round((timing.start_s + offset_s + guard) * rate)
        end = max(start, round((timing.end_s + offset_s - guard) * rate))
        reason: str | None = None
        gap = _overlapping_gap(gaps, start, end)
        if (end - start) / rate < protocol.min_analysis_window_s:
            reason = (
                f"only {(end - start) / rate:.2f} s remain after discarding "
                f"{guard:g} s at each edge (minimum {protocol.min_analysis_window_s:g} s)"
            )
        elif nominal_start < 0 or end > n_samples:
            reason = "window extends beyond the recording"
        elif gap is not None:
            reason = (
                f"overlaps {gap.n_samples} dropped samples starting at sample {gap.start_sample}"
            )
        windows.append(
            SampleWindow(
                interval_index=timing.interval_index,
                kind=kind,
                task=timing.interval.task,
                trial_id=timing.interval.trial_id,
                nominal_start_sample=nominal_start,
                nominal_end_sample=nominal_end,
                start_sample=start,
                end_sample=end,
                usable=reason is None,
                reason=reason,
            )
        )
    return windows
