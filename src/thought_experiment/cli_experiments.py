"""``thought-experiment experiments ...``: create, register, list and verify recordings."""

import argparse
from pathlib import Path
from typing import Protocol

from thought_experiment.config import Condition
from thought_experiment.registry import (
    DEFAULT_DATA_DIR,
    RecordingDetails,
    RecordingRecord,
    RegistryError,
    create_experiment,
    experiment_dir,
    import_recording,
    list_experiment_ids,
    load_experiment,
    verify_experiment,
)


class _SubParsers(Protocol):
    def add_parser(self, name: str, *, help: str) -> argparse.ArgumentParser: ...


def add_experiment_parsers(sub: _SubParsers) -> None:
    """Attach the ``experiments`` command group to the top-level subparsers."""
    group = sub.add_parser("experiments", help="Manage experiments and their raw recordings.")
    group.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Registry root (default: data/raw)."
    )
    cmds = group.add_subparsers(dest="experiments_command", required=True)

    create = cmds.add_parser("create", help="Create experiment-XXX/ with an incoming/ directory.")
    create.add_argument("experiment_id", help="e.g. experiment-002")
    create.add_argument("--description", help="Free-text description (otherwise stored as null).")
    create.add_argument(
        "--note", action="append", default=[], help="Environment note; repeat for several."
    )

    add = cmds.add_parser(
        "add-recording",
        help="Copy a recording into an experiment, verify SHA-256 and register it. "
        "The source file is never modified, moved or deleted.",
    )
    add.add_argument("experiment_id")
    add.add_argument("file", type=Path, help="SDR++ WAV (e.g. from the incoming/ directory).")
    add.add_argument("--condition", required=True, choices=[c.value for c in Condition])
    add.add_argument("--center-frequency-hz", type=float, help="Omit if unknown.")
    add.add_argument("--gain-db", type=float, help="SDR gain in dB; omit if unknown.")
    add.add_argument(
        "--subject-present",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Was a person near the antenna? Omit if unknown.",
    )
    add.add_argument("--subject-distance-m", type=float, help="Approximate distance, metres.")
    add.add_argument("--antenna", help="Antenna description; omit if unknown.")
    add.add_argument(
        "--recorded-at",
        help="Local ISO time, e.g. 2026-12-23T12:44:15. Default: parsed from the SDR++ file name.",
    )

    lst = cmds.add_parser("list", help="List experiments and their recordings.")
    lst.add_argument("experiment_id", nargs="?", help="Only this experiment.")

    verify = cmds.add_parser("verify", help="Re-hash registered files and compare with metadata.")
    verify.add_argument("experiment_id", nargs="?", help="Only this experiment.")


def _format_recording(record: RecordingRecord) -> list[str]:
    def show(value: object) -> str:
        return "unknown" if value is None else str(value)

    subject = (
        "not applicable"
        if record.subject_present is False
        else show(record.subject_distance_m) + (" m" if record.subject_distance_m else "")
    )
    lines = [
        f"  [{record.condition.value}] {record.file_name}",
        f"      sha256 {record.sha256}",
        f"      {record.size_bytes:,} bytes, {record.sample_rate_hz:,} S/s, "
        f"{record.duration_s:.2f} s, recorded (local) {show(record.recorded_at_local)}",
        f"      center {show(record.center_frequency_hz)} Hz, "
        f"gain {show(record.receiver_gain_db)} dB, "
        f"subject present {show(record.subject_present)}, distance {subject}",
        f"      source {record.source_path}",
    ]
    if record.unknown_fields:
        lines.append(f"      unknown: {', '.join(record.unknown_fields)}")
    return lines


def run_experiments_command(ns: argparse.Namespace) -> int:
    root: Path = ns.data_dir
    command: str = ns.experiments_command

    if command == "create":
        meta = create_experiment(
            root, ns.experiment_id, description=ns.description, environment_notes=ns.note
        )
        directory = experiment_dir(root, meta.experiment_id)
        print(f"Created {directory}/ (metadata: experiment.json, drop zone: incoming/)")
        return 0

    if command == "add-recording":
        details = RecordingDetails(
            condition=Condition(ns.condition),
            center_frequency_hz=ns.center_frequency_hz,
            receiver_gain_db=ns.gain_db,
            subject_present=ns.subject_present,
            subject_distance_m=ns.subject_distance_m,
            antenna_description=ns.antenna,
            recorded_at_local=ns.recorded_at,
        )
        result = import_recording(root, ns.experiment_id, ns.file, details)
        verb = "Copied and verified" if result.copied else "Adopted identical existing file for"
        print(f"{verb} {result.record.file_name} -> {experiment_dir(root, ns.experiment_id)}")
        print("\n".join(_format_recording(result.record)))
        print("The original file was left untouched; delete it yourself once you are satisfied.")
        return 0

    ids = [ns.experiment_id] if ns.experiment_id else list_experiment_ids(root)
    if command == "list":
        if not ids:
            print(f"No experiments registered under {root}.")
        for experiment_id in ids:
            meta = load_experiment(root, experiment_id)
            print(
                f"{meta.experiment_id}  (created {meta.created_utc}, "
                f"{len(meta.recordings)} recordings)"
            )
            print(f"  description: {meta.description or 'unknown'}")
            for note in meta.environment_notes:
                print(f"  environment: {note}")
            for record in meta.recordings:
                print("\n".join(_format_recording(record)))
        return 0

    if command == "verify":
        failed = False
        for experiment_id in ids:
            for result in verify_experiment(root, experiment_id):
                failed |= not result.ok
                status = "OK  " if result.ok else "FAIL"
                print(f"{status} {experiment_id}/{result.file_name}: {result.detail}")
        return 1 if failed else 0

    raise RegistryError(f"Unknown experiments command {command!r}.")
