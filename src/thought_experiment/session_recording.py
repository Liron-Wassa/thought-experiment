"""Associate a registered SDR++ recording with a completed session.

Order of operations (nothing is copied unless every check passes):

1. the session must be completed and have no recording yet;
2. the file must be a valid IQ WAV and pass every automatic alignment check
   (``alignment.evaluate_checks``): sample rate, centre frequency, file-name time versus start
   mark, duration versus controller span, coverage of the schedule;
3. no other session may already own the file (by SHA-256);
4. the file is imported with the existing verified-copy registry (SHA-256 checked, original left
   untouched in ``incoming/``), or an identical already-registered copy is adopted;
5. the association (registry checksum + alignment) is written to ``session.json``.

A recording made by direct acquisition (``acquisition.py``) is streamed straight into
``data/raw/<experiment>/`` and registered *in place* (no second copy); its ``.acquisition.json``
sidecar stays next to it and its SHA-256 is stored in the session. The alignment then comes
from the driver-timing checks instead of the file-name/duration plausibility checks.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from thought_experiment.acquisition import (
    DEFAULT_BUFFER_BYTES,
    AcquisitionOutcome,
    AcquisitionRecorder,
    DeviceSettings,
    MonotonicClock,
    RecorderSettings,
    SampleSource,
    exclusive_binary_opener,
    parse_acquisition_record,
    sidecar_path,
)
from thought_experiment.alignment import (
    AlignmentError,
    RecordingFacts,
    acquisition_link,
    build_alignment,
    evaluate_acquisition_checks,
    evaluate_checks,
    validated_alignment,
)
from thought_experiment.config import Condition, RecordingSpec
from thought_experiment.io.iq_reader import read_info
from thought_experiment.registry import (
    RecordingDetails,
    RecordingRecord,
    experiment_dir,
    import_recording,
    load_experiment,
    register_in_place,
    sha256_file,
    verify_spec,
)
from thought_experiment.session import (
    RecordingAssociation,
    SessionBundle,
    SessionError,
    SessionStatus,
    SyncMethod,
    list_session_ids,
    load_session,
    now_utc,
    save_session,
)


def _condition(bundle: SessionBundle) -> Condition:
    """Registry semantics of experiment-001: 'baseline' = nobody near the antenna."""
    return Condition.CONTROL if bundle.session.participant_present else Condition.BASELINE


def _owner_of(processed_root: Path, experiment_id: str, sha256: str) -> str | None:
    for session_id in list_session_ids(processed_root, experiment_id):
        recording = load_session(processed_root, experiment_id, session_id).session.recording
        if recording is not None and recording.sha256 == sha256:
            return session_id
    return None


def register_session_recording(
    data_root: Path,
    processed_root: Path,
    experiment_id: str,
    session_id: str,
    source: Path,
    *,
    sync_uncertainty_s: float | None = None,
) -> RecordingAssociation:
    """Register ``source`` for the session; raises (changing nothing) if anything is off."""
    bundle = load_session(processed_root, experiment_id, session_id)
    session = bundle.session
    if session.status is not SessionStatus.COMPLETED:
        raise SessionError(
            f"{session_id} is {session.status.value}; only completed sessions can own a recording."
        )
    if session.recording is not None:
        raise SessionError(f"{session_id} already has recording {session.recording.file_name}.")
    source = source.expanduser().resolve()
    if not source.is_file():
        raise SessionError(f"Recording not found: {source}")

    uncertainty = sync_uncertainty_s or bundle.schedule.protocol.sync_uncertainty_s
    if uncertainty < bundle.schedule.protocol.sync_uncertainty_s:
        raise AlignmentError(
            "Declared uncertainty cannot be smaller than the one the schedule's guard "
            "intervals were designed for; the windows would not be conservative."
        )
    info = read_info(source)
    facts = RecordingFacts(source.name, info.sample_rate_hz, info.n_samples)
    alignment = build_alignment(evaluate_checks(bundle, facts, uncertainty), uncertainty)

    digest = sha256_file(source)
    owner = _owner_of(processed_root, experiment_id, digest)
    if owner is not None:
        raise SessionError(f"{source.name} is already associated with {owner}.")

    existing = next(
        (r for r in load_experiment(data_root, experiment_id).recordings if r.sha256 == digest),
        None,
    )
    record: RecordingRecord
    if existing is not None:  # imported earlier, association interrupted: adopt it
        record = existing
    else:
        env = session.environment
        record = import_recording(
            data_root,
            experiment_id,
            source,
            RecordingDetails(
                condition=_condition(bundle),
                center_frequency_hz=env.center_frequency_hz,
                receiver_gain_db=env.receiver_gain_db,
                subject_present=session.participant_present,
                antenna_description=env.antenna_position,
            ),
        ).record
    association = RecordingAssociation(
        file_name=record.file_name,
        sha256=record.sha256,
        sample_rate_hz=record.sample_rate_hz,
        n_samples=record.n_samples,
        duration_s=record.duration_s,
        registered_utc=now_utc(),
        alignment=alignment,
    )
    save_session(processed_root, replace(bundle, session=replace(session, recording=association)))
    return association


def acquisition_file_name(center_frequency_hz: int, wall_local: datetime) -> str:
    """SDR++-style name, so the existing time/frequency parsing keeps working."""
    return f"baseband_{center_frequency_hz}Hz_{wall_local:%H-%M-%S_%d-%m-%Y}.wav"


def make_recorder(
    data_root: Path,
    bundle: SessionBundle,
    source: SampleSource,
    clock: MonotonicClock,
    *,
    recorder_settings: RecorderSettings | None = None,
    device_index: int = 0,
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
    opener: Callable[[Path], BinaryIO] = exclusive_binary_opener,
) -> AcquisitionRecorder:
    """A recorder for the session, using exactly the settings the session declares.

    The file is written directly to ``data_root/<experiment>/`` under a new name; an existing
    file is never overwritten (the recorder refuses to start).
    """
    env = bundle.session.environment
    if (
        env.center_frequency_hz is None
        or env.receiver_gain_db is None
        or env.sample_rate_hz is None
    ):
        raise SessionError(
            "Direct acquisition needs the session's centre frequency, gain and sample rate."
        )
    device = DeviceSettings(
        center_frequency_hz=round(env.center_frequency_hz),
        sample_rate_hz=env.sample_rate_hz,
        gain_tenth_db=round(env.receiver_gain_db * 10),
        device_index=device_index,
        buffer_bytes=buffer_bytes,
    )
    schedule_s = bundle.schedule.total_seconds
    settings = recorder_settings or RecorderSettings(max_seconds=min(800.0, schedule_s + 120.0))
    if settings.max_seconds < schedule_s + 5.0:
        raise SessionError(
            f"The recorder limit ({settings.max_seconds:g} s) is shorter than the schedule "
            f"({schedule_s:g} s)."
        )
    directory = experiment_dir(data_root, bundle.session.experiment_id)
    if not directory.is_dir():
        raise SessionError(f"{directory} does not exist.")
    path = directory / acquisition_file_name(device.center_frequency_hz, clock.wall_local())
    return AcquisitionRecorder(source, device, settings, clock, path, opener=opener)


def register_acquired_recording(
    data_root: Path,
    processed_root: Path,
    experiment_id: str,
    session_id: str,
    outcome: AcquisitionOutcome,
) -> RecordingAssociation:
    """Register a finished direct acquisition in place; raises (changing nothing) if unfit."""
    bundle = load_session(processed_root, experiment_id, session_id)
    session = bundle.session
    if session.status is not SessionStatus.COMPLETED:
        raise SessionError(
            f"{session_id} is {session.status.value}; only completed sessions can own a recording."
        )
    if session.recording is not None:
        raise SessionError(f"{session_id} already has recording {session.recording.file_name}.")
    wav = outcome.wav_path.resolve()
    sidecar = sidecar_path(wav)
    if not wav.is_file() or not sidecar.is_file():
        raise SessionError(f"{wav} or its acquisition sidecar is missing.")
    try:
        record = parse_acquisition_record(json.loads(sidecar.read_text("utf-8")))
    except (ValueError, OSError) as exc:
        raise SessionError(f"Unreadable acquisition sidecar {sidecar}: {exc}") from exc
    if record.file_name != wav.name:
        raise SessionError(f"The sidecar describes {record.file_name}, not {wav.name}.")

    uncertainty = bundle.schedule.protocol.sync_uncertainty_s
    info = read_info(wav)
    facts = RecordingFacts(wav.name, info.sample_rate_hz, info.n_samples)
    link = acquisition_link(bundle, record, sidecar.name, sha256_file(sidecar))
    checks = evaluate_acquisition_checks(bundle, facts, record, link, uncertainty)
    alignment = build_alignment(checks, uncertainty, SyncMethod.DRIVER_TIMING)

    digest = sha256_file(wav)
    owner = _owner_of(processed_root, experiment_id, digest)
    if owner is not None:
        raise SessionError(f"{wav.name} is already associated with {owner}.")
    existing = next(
        (r for r in load_experiment(data_root, experiment_id).recordings if r.sha256 == digest),
        None,
    )
    if existing is not None:  # registered earlier, association interrupted: adopt it
        file_record = existing
    else:
        env = session.environment
        file_record = register_in_place(
            data_root,
            experiment_id,
            wav,
            RecordingDetails(
                condition=_condition(bundle),
                center_frequency_hz=env.center_frequency_hz,
                receiver_gain_db=env.receiver_gain_db,
                subject_present=session.participant_present,
                antenna_description=env.antenna_position,
            ),
        ).record
    association = RecordingAssociation(
        file_name=file_record.file_name,
        sha256=file_record.sha256,
        sample_rate_hz=file_record.sample_rate_hz,
        n_samples=file_record.n_samples,
        duration_s=file_record.duration_s,
        registered_utc=now_utc(),
        alignment=alignment,
        acquisition=link,
    )
    save_session(processed_root, replace(bundle, session=replace(session, recording=association)))
    return association


def validate_session_alignment(
    processed_root: Path,
    experiment_id: str,
    session_id: str,
    *,
    measured_uncertainty_s: float,
    evidence: str,
) -> RecordingAssociation:
    """Record operator-supplied evidence that the uncertainty bound holds (see alignment.py)."""
    bundle = load_session(processed_root, experiment_id, session_id)
    recording = bundle.session.recording
    if recording is None:
        raise AlignmentError(f"{session_id} has no registered recording.")
    upgraded = replace(
        recording,
        alignment=validated_alignment(
            recording.alignment, measured_uncertainty_s, evidence, now_utc()
        ),
    )
    save_session(
        processed_root, replace(bundle, session=replace(bundle.session, recording=upgraded))
    )
    return upgraded


def recording_path(data_root: Path, bundle: SessionBundle) -> Path:
    """Path of the session's registered recording, re-verified against its SHA-256."""
    recording = bundle.session.recording
    if recording is None:
        raise SessionError(f"{bundle.session.session_id} has no registered recording.")
    path = experiment_dir(data_root, bundle.session.experiment_id) / recording.file_name
    registered = {
        r.file_name: r.sha256
        for r in load_experiment(data_root, bundle.session.experiment_id).recordings
    }
    if registered.get(recording.file_name) != recording.sha256:
        raise SessionError(
            f"{recording.file_name}: session checksum differs from the registry record."
        )
    verify_spec(
        RecordingSpec(
            path=path,
            label=recording.file_name,
            condition=Condition.CONTROL
            if bundle.session.participant_present
            else Condition.BASELINE,
            sha256=recording.sha256,
        )
    )
    return path
