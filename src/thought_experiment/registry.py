"""Minimal on-disk registry of experiments and their raw recordings.

Layout (relative to the data root, default ``data/raw``)::

    experiment-001/
        experiment.json         typed, validated metadata (this module)
        <original>.wav          byte-for-byte copies of the SDR++ recordings
        incoming/               drop zone for new SDR++ recordings (never read by analysis)

Principles
----------
* Recordings are only ever *copied* (never moved, re-encoded, overwritten or deleted), and the
  copy is verified by SHA-256 before it is registered.
* Missing information is stored explicitly as ``null`` and listed in ``unknown_fields``;
  nothing is guessed. Values measured from the file (sample rate, duration, size, checksum) are
  the only ones filled in automatically, plus the timestamp parsed from the SDR++ filename.
"""

import hashlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from thought_experiment.config import Condition, ExperimentConfig, RecordingSpec
from thought_experiment.io.iq_reader import read_info
from thought_experiment.io.summary_writer import write_json
from thought_experiment.strict_table import StrictTable

SCHEMA_VERSION = 1
DEFAULT_DATA_DIR = Path("data/raw")
METADATA_FILE = "experiment.json"
INCOMING_DIR = "incoming"
EXPERIMENT_ID_PATTERN = re.compile(r"^experiment-\d{3}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
# SDR++ names recordings baseband_<freq>Hz_<HH-MM-SS>_<DD-MM-YYYY>.wav (local time, no timezone).
_SDRPP_NAME = re.compile(r"_(\d{2})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{4})\.wav$")
_COPY_CHUNK = 8 << 20

# Fields an experimenter could know but may not; null values are listed in ``unknown_fields``.
_KNOWABLE: tuple[str, ...] = (
    "center_frequency_hz",
    "receiver_gain_db",
    "recorded_at_local",
    "subject_present",
    "subject_distance_m",
    "antenna_description",
)


class RegistryError(ValueError):
    """Invalid metadata or an invalid registry operation."""


class DuplicateRecordingError(RegistryError):
    """The recording (same checksum or same file name) is already registered."""


class ChecksumMismatchError(RegistryError):
    """A file's SHA-256 differs from the registered / expected value."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RegistryError(message)


def _parse_iso(value: str, what: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise RegistryError(f"{what} is not an ISO-8601 timestamp: {value!r}") from None


@dataclass(frozen=True)
class RecordingRecord:
    """One registered raw recording. ``None`` means *unknown* (or not applicable, see below)."""

    # measured from the file at import time
    file_name: str
    sha256: str
    size_bytes: int
    sample_rate_hz: int  # from the WAV header (SDR sample rate)
    n_samples: int
    duration_s: float
    # provenance of the import
    source_path: str
    imported_utc: str
    # supplied by the experimenter
    condition: Condition
    center_frequency_hz: float | None
    receiver_gain_db: float | None
    subject_present: bool | None
    subject_distance_m: float | None  # approximate; null is "not applicable" if no subject
    antenna_description: str | None
    # parsed from the SDR++ file name: naive local time, timezone not stored
    recorded_at_local: str | None
    unknown_fields: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        _check(
            bool(self.file_name) and "/" not in self.file_name and "\\" not in self.file_name,
            f"file_name must be a bare file name, got {self.file_name!r}.",
        )
        _check(bool(SHA256_PATTERN.match(self.sha256)), "sha256 must be 64 lowercase hex digits.")
        _check(self.size_bytes > 0, "size_bytes must be > 0.")
        _check(self.sample_rate_hz > 0 and self.n_samples > 0, "sample rate/samples must be > 0.")
        _check(
            math.isfinite(self.duration_s)
            and abs(self.duration_s - self.n_samples / self.sample_rate_hz) < 1e-6,
            "duration_s must equal n_samples / sample_rate_hz.",
        )
        _parse_iso(self.imported_utc, "imported_utc")
        if self.center_frequency_hz is not None:
            _check(
                math.isfinite(self.center_frequency_hz) and self.center_frequency_hz > 0,
                "center_frequency_hz must be finite and > 0.",
            )
        _check(
            self.receiver_gain_db is None or math.isfinite(self.receiver_gain_db),
            "receiver_gain_db must be finite.",
        )
        if self.subject_distance_m is not None:
            _check(
                math.isfinite(self.subject_distance_m) and self.subject_distance_m >= 0,
                "subject_distance_m must be finite and >= 0.",
            )
            _check(
                self.subject_present is not False,
                "subject_distance_m must be null when subject_present is false.",
            )
        if self.recorded_at_local is not None:
            parsed = _parse_iso(self.recorded_at_local, "recorded_at_local")
            _check(parsed.tzinfo is None, "recorded_at_local must be a naive local time.")
        object.__setattr__(self, "unknown_fields", self._expected_unknown())

    def _expected_unknown(self) -> tuple[str, ...]:
        unknown: list[str] = []
        for name in _KNOWABLE:
            if getattr(self, name) is not None:
                continue
            if name == "subject_distance_m" and self.subject_present is False:
                continue  # not applicable: nobody was near the antenna
            unknown.append(name)
        return tuple(unknown)


@dataclass(frozen=True)
class ExperimentMetadata:
    schema_version: int
    experiment_id: str
    created_utc: str
    description: str | None
    environment_notes: list[str]
    recordings: list[RecordingRecord]

    def __post_init__(self) -> None:
        _check(self.schema_version == SCHEMA_VERSION, f"Unsupported schema {self.schema_version}.")
        _check(
            bool(EXPERIMENT_ID_PATTERN.match(self.experiment_id)),
            f"experiment_id must look like 'experiment-001', got {self.experiment_id!r}.",
        )
        _parse_iso(self.created_utc, "created_utc")
        names = [r.file_name for r in self.recordings]
        hashes = [r.sha256 for r in self.recordings]
        _check(len(set(names)) == len(names), "Duplicate file_name among recordings.")
        _check(len(set(hashes)) == len(hashes), "Duplicate sha256 among recordings.")


@dataclass(frozen=True)
class RecordingDetails:
    """Experimenter-supplied facts for a new recording; ``None`` = unknown."""

    condition: Condition
    center_frequency_hz: float | None = None
    receiver_gain_db: float | None = None
    subject_present: bool | None = None
    subject_distance_m: float | None = None
    antenna_description: str | None = None
    recorded_at_local: str | None = None  # overrides the value parsed from the file name


@dataclass(frozen=True)
class ImportResult:
    record: RecordingRecord
    copied: bool  # False if an identical, unregistered file was already in place


@dataclass(frozen=True)
class VerificationResult:
    file_name: str
    ok: bool
    detail: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------
# Paths and (de)serialisation
# --------------------------------------------------------------------------------------


def experiment_dir(data_root: Path, experiment_id: str) -> Path:
    _check(
        bool(EXPERIMENT_ID_PATTERN.match(experiment_id)),
        f"experiment id must look like 'experiment-001', got {experiment_id!r}.",
    )
    return data_root / experiment_id


def list_experiment_ids(data_root: Path) -> list[str]:
    if not data_root.is_dir():
        return []
    return sorted(
        d.name
        for d in data_root.iterdir()
        if EXPERIMENT_ID_PATTERN.match(d.name) and (d / METADATA_FILE).is_file()
    )


def parse_recording(table: StrictTable) -> RecordingRecord:
    try:
        condition = Condition(table.require_str("condition"))
    except ValueError:
        raise RegistryError("condition must be 'baseline' or 'control'.") from None
    stored_unknown = table.require_str_list("unknown_fields")
    record = RecordingRecord(
        file_name=table.require_str("file_name"),
        sha256=table.require_str("sha256"),
        size_bytes=table.require_int("size_bytes"),
        sample_rate_hz=table.require_int("sample_rate_hz"),
        n_samples=table.require_int("n_samples"),
        duration_s=table.require_float("duration_s"),
        source_path=table.require_str("source_path"),
        imported_utc=table.require_str("imported_utc"),
        condition=condition,
        center_frequency_hz=table.nullable_float("center_frequency_hz"),
        receiver_gain_db=table.nullable_float("receiver_gain_db"),
        subject_present=table.nullable_bool("subject_present"),
        subject_distance_m=table.nullable_float("subject_distance_m"),
        antenna_description=table.nullable_str("antenna_description"),
        recorded_at_local=table.nullable_str("recorded_at_local"),
    )
    table.finish()
    _check(
        sorted(stored_unknown) == sorted(record.unknown_fields),
        f"unknown_fields {sorted(stored_unknown)} is inconsistent with the null values "
        f"{sorted(record.unknown_fields)} in {record.file_name}.",
    )
    return record


def parse_experiment(value: object) -> ExperimentMetadata:
    table = StrictTable.from_object(value, "experiment", RegistryError)
    recordings = [parse_recording(t) for t in table.require_table_list("recordings")]
    meta = ExperimentMetadata(
        schema_version=table.require_int("schema_version"),
        experiment_id=table.require_str("experiment_id"),
        created_utc=table.require_str("created_utc"),
        description=table.nullable_str("description"),
        environment_notes=table.require_str_list("environment_notes"),
        recordings=recordings,
    )
    table.finish()
    return meta


def load_experiment(data_root: Path, experiment_id: str) -> ExperimentMetadata:
    path = experiment_dir(data_root, experiment_id) / METADATA_FILE
    if not path.is_file():
        raise RegistryError(f"Experiment {experiment_id!r} is not registered ({path} missing).")
    try:
        meta = parse_experiment(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{path} is not valid JSON: {exc}") from exc
    _check(
        meta.experiment_id == experiment_id,
        f"{path} declares experiment_id {meta.experiment_id!r}, expected {experiment_id!r}.",
    )
    return meta


def _save(data_root: Path, meta: ExperimentMetadata) -> None:
    """Atomically write the metadata (validated by construction of ``meta``)."""
    target = experiment_dir(data_root, meta.experiment_id) / METADATA_FILE
    temp = target.with_suffix(".json.tmp")
    write_json(meta, temp)
    os.replace(temp, target)


# --------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------


def create_experiment(
    data_root: Path,
    experiment_id: str,
    *,
    description: str | None = None,
    environment_notes: list[str] | None = None,
) -> ExperimentMetadata:
    """Create ``experiment-XXX/`` with an empty ``incoming/`` drop zone and metadata file."""
    directory = experiment_dir(data_root, experiment_id)
    if (directory / METADATA_FILE).exists():
        raise RegistryError(f"Experiment {experiment_id!r} already exists.")
    meta = ExperimentMetadata(
        schema_version=SCHEMA_VERSION,
        experiment_id=experiment_id,
        created_utc=_now(),
        description=description,
        environment_notes=list(environment_notes or []),
        recordings=[],
    )
    (directory / INCOMING_DIR).mkdir(parents=True, exist_ok=True)
    (directory / INCOMING_DIR / ".gitkeep").touch()
    _save(data_root, meta)
    return meta


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_COPY_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def parse_recorded_at(file_name: str) -> str | None:
    """Naive local ISO timestamp from an SDR++ file name, or None if it does not match."""
    match = _SDRPP_NAME.search(file_name)
    if match is None:
        return None
    hh, mm, ss, day, month, year = (int(g) for g in match.groups())
    try:
        return datetime(year, month, day, hh, mm, ss).isoformat()
    except ValueError:
        return None


def copy_verified(source: Path, destination: Path, expected_sha256: str) -> None:
    """Copy ``source`` next to ``destination``, verify it, then publish it without overwriting.

    The bytes are streamed unchanged. The copy is written to ``<name>.part``, re-read from disk
    and compared with ``expected_sha256`` (and with the hash of the bytes as they were read);
    only then is it hard-linked to its final name (which fails if that name already exists).
    """
    temp = destination.with_name(destination.name + ".part")
    stream_digest = hashlib.sha256()
    try:
        with source.open("rb") as src, temp.open("xb") as dst:
            while block := src.read(_COPY_CHUNK):
                stream_digest.update(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        shutil.copystat(source, temp)  # keep the original modification time
        copied = sha256_file(temp)  # independent re-read of what is on disk
        if not (copied == stream_digest.hexdigest() == expected_sha256):
            raise ChecksumMismatchError(
                f"Copy of {source.name} failed verification (expected {expected_sha256}, "
                f"read {stream_digest.hexdigest()}, copy {copied}). The partial copy was "
                "removed; the source is untouched."
            )
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def import_recording(
    data_root: Path, experiment_id: str, source: Path, details: RecordingDetails
) -> ImportResult:
    """Copy ``source`` into the experiment, verify its SHA-256 and register it.

    The source is only read. Nothing is overwritten: a registered duplicate (same checksum
    anywhere in the registry, or same file name in this experiment) is rejected.
    """
    source = source.expanduser().resolve()
    if not source.is_file():
        raise RegistryError(f"Source recording not found: {source}")
    directory = experiment_dir(data_root, experiment_id)
    meta = load_experiment(data_root, experiment_id)
    destination = directory / source.name
    if destination.resolve() == source:
        raise RegistryError("Source is already the registered location; nothing to import.")
    info = read_info(source)  # validates it is a 2-channel 16-bit IQ WAV before copying

    digest = sha256_file(source)
    for other_id in list_experiment_ids(data_root):
        for existing in load_experiment(data_root, other_id).recordings:
            if existing.sha256 == digest:
                raise DuplicateRecordingError(
                    f"{source.name} is already registered as {existing.file_name} in "
                    f"{other_id} (sha256 {digest})."
                )
    if any(r.file_name == source.name for r in meta.recordings):
        raise DuplicateRecordingError(
            f"A different file named {source.name} is already registered in {experiment_id}."
        )

    copied = True
    if destination.exists():
        # Left over from an interrupted import? Adopt it only if it is byte-identical.
        if sha256_file(destination) != digest:
            raise ChecksumMismatchError(
                f"{destination} exists but differs from the source; refusing to overwrite."
            )
        copied = False
    else:
        copy_verified(source, destination, digest)

    record = RecordingRecord(
        file_name=source.name,
        sha256=digest,
        size_bytes=destination.stat().st_size,
        sample_rate_hz=info.sample_rate_hz,
        n_samples=info.n_samples,
        duration_s=info.n_samples / info.sample_rate_hz,
        source_path=str(source),
        imported_utc=_now(),
        condition=details.condition,
        center_frequency_hz=details.center_frequency_hz,
        receiver_gain_db=details.receiver_gain_db,
        subject_present=details.subject_present,
        subject_distance_m=details.subject_distance_m,
        antenna_description=details.antenna_description,
        recorded_at_local=details.recorded_at_local or parse_recorded_at(source.name),
    )
    _save(data_root, replace(meta, recordings=[*meta.recordings, record]))
    return ImportResult(record=record, copied=copied)


def register_in_place(
    data_root: Path, experiment_id: str, path: Path, details: RecordingDetails
) -> ImportResult:
    """Register a recording that was written *directly* into ``experiment-XXX/`` (no copy).

    Used by the direct RTL-SDR acquisition, which streams into its final location so that no
    second multi-gigabyte copy is needed. The file is only read: its SHA-256 is computed from
    what is on disk and stored. Duplicates (same checksum anywhere, same name here) and files
    outside the experiment directory are rejected; nothing is moved, renamed or overwritten.
    """
    path = path.expanduser().resolve()
    directory = experiment_dir(data_root, experiment_id).resolve()
    if path.parent != directory or not path.is_file():
        raise RegistryError(f"{path} is not a file directly inside {directory}.")
    meta = load_experiment(data_root, experiment_id)
    info = read_info(path)
    digest = sha256_file(path)
    for other_id in list_experiment_ids(data_root):
        for existing in load_experiment(data_root, other_id).recordings:
            if existing.sha256 == digest or (
                other_id == experiment_id and existing.file_name == path.name
            ):
                raise DuplicateRecordingError(
                    f"{path.name} is already registered as {existing.file_name} in {other_id}."
                )
    record = RecordingRecord(
        file_name=path.name,
        sha256=digest,
        size_bytes=path.stat().st_size,
        sample_rate_hz=info.sample_rate_hz,
        n_samples=info.n_samples,
        duration_s=info.n_samples / info.sample_rate_hz,
        source_path=str(path),
        imported_utc=_now(),
        condition=details.condition,
        center_frequency_hz=details.center_frequency_hz,
        receiver_gain_db=details.receiver_gain_db,
        subject_present=details.subject_present,
        subject_distance_m=details.subject_distance_m,
        antenna_description=details.antenna_description,
        recorded_at_local=details.recorded_at_local or parse_recorded_at(path.name),
    )
    _save(data_root, replace(meta, recordings=[*meta.recordings, record]))
    return ImportResult(record=record, copied=False)


def verify_experiment(data_root: Path, experiment_id: str) -> list[VerificationResult]:
    """Re-hash every registered file and compare with the stored SHA-256."""
    directory = experiment_dir(data_root, experiment_id)
    results: list[VerificationResult] = []
    for record in load_experiment(data_root, experiment_id).recordings:
        path = directory / record.file_name
        if not path.is_file():
            results.append(VerificationResult(record.file_name, False, "file is missing"))
        elif (actual := sha256_file(path)) != record.sha256:
            results.append(VerificationResult(record.file_name, False, f"sha256 is {actual}"))
        else:
            results.append(VerificationResult(record.file_name, True, "sha256 matches"))
    return results


def verify_spec(spec: RecordingSpec) -> None:
    """Raise if a registry-derived recording no longer matches its registered checksum."""
    if spec.sha256 is None:
        return
    if not spec.path.is_file():
        raise ChecksumMismatchError(f"Registered recording is missing: {spec.path}")
    actual = sha256_file(spec.path)
    if actual != spec.sha256:
        raise ChecksumMismatchError(
            f"{spec.path.name} does not match its registered checksum "
            f"(registered {spec.sha256}, actual {actual}). Analysis aborted."
        )


def _label(record: RecordingRecord) -> str:
    if record.condition is Condition.BASELINE:
        return "Baseline (no person)" if record.subject_present is False else "Baseline"
    if record.subject_present and record.subject_distance_m is not None:
        return f"Control (person ~{record.subject_distance_m:g} m)"
    return "Control (person present)" if record.subject_present else "Control"


def config_from_experiment(
    data_root: Path, experiment_id: str, *, center_frequency_hz: float | None = None
) -> ExperimentConfig:
    """Build the analysis config from a registered experiment's baseline and control recordings.

    Requires exactly one of each. The centre frequency comes from the metadata (all recordings
    must agree) unless ``center_frequency_hz`` overrides it; if neither is known, it is an error
    rather than a guess.
    """
    meta = load_experiment(data_root, experiment_id)
    directory = experiment_dir(data_root, experiment_id)
    chosen: dict[Condition, RecordingRecord] = {}
    for condition in Condition:
        matches = [r for r in meta.recordings if r.condition is condition]
        if len(matches) != 1:
            raise RegistryError(
                f"{experiment_id} needs exactly one {condition.value} recording to analyse; "
                f"found {len(matches)}."
            )
        chosen[condition] = matches[0]

    known = {r.center_frequency_hz for r in chosen.values() if r.center_frequency_hz is not None}
    if center_frequency_hz is None:
        if len(known) > 1:
            raise RegistryError(
                f"{experiment_id}: recordings disagree on center frequency {known}."
            )
        if not known:
            raise RegistryError(
                f"{experiment_id}: center frequency is unknown in the metadata; "
                "pass --center-frequency-hz."
            )
        center_frequency_hz = next(iter(known))

    def spec(record: RecordingRecord) -> RecordingSpec:
        return RecordingSpec(
            path=directory / record.file_name,
            label=_label(record),
            condition=record.condition,
            receiver_gain_db=record.receiver_gain_db,
            sha256=record.sha256,
        )

    return ExperimentConfig(
        baseline=spec(chosen[Condition.BASELINE]),
        control=spec(chosen[Condition.CONTROL]),
        center_frequency_hz=center_frequency_hz,
        experiment_id=experiment_id,
    )
