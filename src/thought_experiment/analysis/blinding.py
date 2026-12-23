"""Blinded analysis workflow: opaque IDs, separate label key, hash-locked plan and predictions.

Order enforced by this module (and checked again at unblinding):

1. ``blind_measurements`` gives every window an opaque random ID and splits the data into a
   :class:`BlindedDataset` (features only: its type has **no** label field) and a
   :class:`LabelKey` stored in a different file.
2. The analysis plan (features, classifier, metric, parameters) is fixed *before* labels are
   read: :func:`default_plan` is a constant of the code, and :func:`write_lock` stores its
   SHA-256 together with the SHA-256 of the blinded dataset and of the predictions file.
3. :func:`unblind_session` refuses to read the key unless the lock exists and the plan, dataset
   and predictions still hash to the locked values.

This is a *procedural* blind enforced by software ordering and hashes. It cannot stop an operator
who knows the schedule from deducing labels; document who ran which step.
"""

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from thought_experiment.analysis.trial_features import (
    FEATURE_BAND,
    FEATURE_NAMES,
    FEATURE_WELCH,
    QualityFlag,
    TrialFeatures,
    TrialMeasurement,
)
from thought_experiment.config import BandConfig, WelchConfig
from thought_experiment.io.summary_writer import to_jsonable
from thought_experiment.schedule import IntervalKind, Task
from thought_experiment.strict_table import StrictTable

DATASET_FILE = "trial_features.csv"
KEY_FILE = "blinding_key.json"
LOCK_FILE = "analysis_lock.json"
PREDICTIONS_FILE = "predictions.csv"
SCHEMA_VERSION = 1
_DATASET_COLUMNS = (
    "opaque_id",
    "window_kind",
    "window_start_s",
    "window_duration_s",
    *FEATURE_NAMES,
    "n_segments",
    "quality_flags",
)


class BlindingError(ValueError):
    """The blinded workflow was violated, or its files are missing, altered or inconsistent."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise BlindingError(message)


@dataclass(frozen=True)
class AnalysisPlan:
    """Everything that must be decided before looking at labels."""

    features: tuple[str, ...] = FEATURE_NAMES
    welch: WelchConfig = FEATURE_WELCH
    band: BandConfig = FEATURE_BAND
    classifier: str = "nearest_centroid_on_training_zscores"
    primary_metric: str = "balanced_accuracy"
    chance_level: float = 0.5
    evaluation: str = "train on other validated participant sessions, test on this whole session"
    min_participant_sessions: int = 5
    min_control_sessions: int = 2
    alpha: float = 0.05
    sign_test: str = "one-sided exact sign test over per-session balanced accuracy > chance"
    control_max_pooled_balanced_accuracy: float = 0.55
    tuning_on_evaluation_data: bool = False


def default_plan() -> AnalysisPlan:
    return AnalysisPlan()


def plan_sha256(plan: AnalysisPlan) -> str:
    return _sha256_text(json.dumps(to_jsonable(plan), sort_keys=True))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class BlindedRow:
    opaque_id: str
    window_kind: IntervalKind  # task or rest; never which task
    window_start_s: float
    window_duration_s: float
    features: TrialFeatures
    n_segments: int
    flags: tuple[QualityFlag, ...]


@dataclass(frozen=True)
class BlindedDataset:
    """Analysis input. Deliberately has no field that could hold a condition label."""

    rows: tuple[BlindedRow, ...]

    def __post_init__(self) -> None:
        ids = [r.opaque_id for r in self.rows]
        _check(len(set(ids)) == len(ids), "Duplicate opaque IDs in the dataset.")


@dataclass(frozen=True)
class KeyEntry:
    opaque_id: str
    interval_index: int
    trial_id: str | None
    task: Task | None  # None for rest windows


@dataclass(frozen=True)
class LabelKey:
    session_id: str
    blinding_seed: int
    entries: tuple[KeyEntry, ...]

    def __post_init__(self) -> None:
        ids = [e.opaque_id for e in self.entries]
        _check(len(set(ids)) == len(ids), "Duplicate opaque IDs in the key.")


@dataclass(frozen=True)
class LabeledTrial:
    """A task-window row joined with its label (exists only after unblinding)."""

    row: BlindedRow
    trial_id: str
    task: Task


@dataclass(frozen=True)
class LabeledDataset:
    session_id: str
    trials: tuple[LabeledTrial, ...]
    rest_rows: tuple[BlindedRow, ...]


@dataclass(frozen=True)
class AnalysisLock:
    schema_version: int
    session_id: str
    locked_utc: str
    plan_sha256: str
    dataset_sha256: str
    predictions_sha256: str | None  # None: no predictions were made (see classification report)


@dataclass(frozen=True)
class _LockDocument:
    """What is written to ``analysis_lock.json``: the lock plus the plan text for auditing."""

    lock: AnalysisLock
    plan: AnalysisPlan


def blind_measurements(
    session_id: str, measurements: list[TrialMeasurement], blinding_seed: int
) -> tuple[BlindedDataset, LabelKey]:
    """Assign opaque IDs, shuffle row order, and split features from labels."""
    rng = random.Random(blinding_seed)
    ids: set[str] = set()
    pairs: list[tuple[BlindedRow, KeyEntry]] = []
    for m in measurements:
        opaque = f"w{rng.getrandbits(48):012x}"
        while opaque in ids:
            opaque = f"w{rng.getrandbits(48):012x}"
        ids.add(opaque)
        row = BlindedRow(
            opaque_id=opaque,
            window_kind=m.window.kind,
            window_start_s=m.window_start_s,
            window_duration_s=m.window_duration_s,
            features=m.features,
            n_segments=m.n_segments,
            flags=m.flags,
        )
        entry = KeyEntry(opaque, m.window.interval_index, m.window.trial_id, m.window.task)
        pairs.append((row, entry))
    rng.shuffle(pairs)
    return (
        BlindedDataset(tuple(row for row, _ in pairs)),
        LabelKey(session_id, blinding_seed, tuple(entry for _, entry in pairs)),
    )


# --------------------------------------------------------------------------------------
# Files (all created exclusively: an existing file is never overwritten)
# --------------------------------------------------------------------------------------


def _create_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
    except FileExistsError:
        raise BlindingError(
            f"{path} already exists; refusing to overwrite. Delete the results directory "
            "deliberately if you really intend to restart this analysis."
        ) from None


def dataset_csv_text(dataset: BlindedDataset) -> str:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_DATASET_COLUMNS)
    for r in dataset.rows:
        writer.writerow(
            [
                r.opaque_id,
                r.window_kind.value,
                repr(r.window_start_s),
                repr(r.window_duration_s),
                *(repr(v) for v in r.features.values()),
                r.n_segments,
                ";".join(f.value for f in r.flags),
            ]
        )
    return buffer.getvalue()


def write_dataset(dataset: BlindedDataset, path: Path) -> None:
    _create_text(path, dataset_csv_text(dataset))


def read_dataset(path: Path) -> BlindedDataset:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            _check(
                tuple(reader.fieldnames or ()) == _DATASET_COLUMNS,
                f"{path} has unexpected columns {reader.fieldnames}.",
            )
            rows = [
                BlindedRow(
                    opaque_id=rec["opaque_id"],
                    window_kind=IntervalKind(rec["window_kind"]),
                    window_start_s=float(rec["window_start_s"]),
                    window_duration_s=float(rec["window_duration_s"]),
                    features=TrialFeatures.from_values(tuple(float(rec[n]) for n in FEATURE_NAMES)),
                    n_segments=int(rec["n_segments"]),
                    flags=tuple(QualityFlag(f) for f in rec["quality_flags"].split(";") if f),
                )
                for rec in reader
            ]
    except FileNotFoundError:
        raise BlindingError(f"{path} is missing.") from None
    except ValueError as exc:
        raise BlindingError(f"{path} is malformed: {exc}") from exc
    return BlindedDataset(tuple(rows))


def write_key(key: LabelKey, path: Path) -> None:
    _create_text(path, json.dumps(to_jsonable(key), indent=2) + "\n")


def read_key(path: Path) -> LabelKey:
    try:
        table = StrictTable.from_object(json.loads(path.read_text("utf-8")), "key", BlindingError)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise BlindingError(f"{path} is missing or not valid JSON.") from exc
    entries: list[KeyEntry] = []
    for t in table.require_table_list("entries"):
        raw_task = t.nullable_str("task")
        try:
            task = None if raw_task is None else Task(raw_task)
        except ValueError:
            raise BlindingError(f"Unknown task {raw_task!r} in key.") from None
        entries.append(
            KeyEntry(
                t.require_str("opaque_id"),
                t.require_int("interval_index"),
                t.nullable_str("trial_id"),
                task,
            )
        )
        t.finish()
    key = LabelKey(
        table.require_str("session_id"), table.require_int("blinding_seed"), tuple(entries)
    )
    table.finish()
    return key


def predictions_csv_text(predictions: dict[str, Task]) -> str:
    lines = [
        "opaque_id,predicted_task",
        *(f"{k},{v.value}" for k, v in sorted(predictions.items())),
    ]
    return "\n".join(lines) + "\n"


def write_predictions(predictions: dict[str, Task], path: Path) -> None:
    _create_text(path, predictions_csv_text(predictions))


def read_predictions(path: Path) -> dict[str, Task]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return {rec["opaque_id"]: Task(rec["predicted_task"]) for rec in csv.DictReader(handle)}
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise BlindingError(f"{path} is missing or malformed: {exc}") from exc


# --------------------------------------------------------------------------------------
# Lock and unblinding
# --------------------------------------------------------------------------------------


def write_lock(
    path: Path,
    *,
    session_id: str,
    locked_utc: str,
    plan: AnalysisPlan,
    dataset_path: Path,
    predictions_path: Path | None,
) -> AnalysisLock:
    lock = AnalysisLock(
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        locked_utc=locked_utc,
        plan_sha256=plan_sha256(plan),
        dataset_sha256=sha256_path(dataset_path),
        predictions_sha256=None if predictions_path is None else sha256_path(predictions_path),
    )
    _create_text(path, json.dumps(to_jsonable(_LockDocument(lock, plan)), indent=2) + "\n")
    return lock


def read_lock(path: Path) -> AnalysisLock:
    """Parse the lock; the stored plan is *not* trusted, only its recorded hashes are."""
    try:
        document = StrictTable.from_object(
            json.loads(path.read_text("utf-8")), "lock-file", BlindingError
        )
    except FileNotFoundError:
        raise BlindingError(
            f"{path} is missing: lock the analysis plan and predictions before unblinding."
        ) from None
    except json.JSONDecodeError as exc:
        raise BlindingError(f"{path} is not valid JSON: {exc}") from exc
    document.require_table("plan")  # human-readable copy; only the recorded hash is trusted
    table = document.require_table("lock")
    lock = AnalysisLock(
        schema_version=table.require_int("schema_version"),
        session_id=table.require_str("session_id"),
        locked_utc=table.require_str("locked_utc"),
        plan_sha256=table.require_str("plan_sha256"),
        dataset_sha256=table.require_str("dataset_sha256"),
        predictions_sha256=table.nullable_str("predictions_sha256"),
    )
    table.finish()
    document.finish()
    return lock


def verify_lock(
    lock: AnalysisLock, dataset_path: Path, predictions_path: Path | None, plan: AnalysisPlan
) -> None:
    """Raise unless plan, dataset and predictions are exactly what was locked."""
    _check(lock.schema_version == SCHEMA_VERSION, "Unsupported lock schema.")
    _check(
        plan_sha256(plan) == lock.plan_sha256,
        "The analysis plan differs from the one that was locked; results would not be "
        "pre-specified.",
    )
    _check(
        sha256_path(dataset_path) == lock.dataset_sha256,
        "The blinded dataset changed after locking.",
    )
    if lock.predictions_sha256 is None:
        _check(predictions_path is None, "Predictions exist but were not part of the lock.")
    else:
        _check(
            predictions_path is not None
            and predictions_path.is_file()
            and sha256_path(predictions_path) == lock.predictions_sha256,
            "The predictions are missing or changed after locking.",
        )


def unblind_session(
    results_dir: Path, plan: AnalysisPlan | None = None
) -> tuple[LabeledDataset, AnalysisLock, dict[str, Task]]:
    """Verify the lock, then (and only then) read the key and join labels onto the rows."""
    plan = plan or default_plan()
    lock = read_lock(results_dir / LOCK_FILE)
    dataset_path = results_dir / DATASET_FILE
    predictions_path = results_dir / PREDICTIONS_FILE
    has_predictions = lock.predictions_sha256 is not None
    verify_lock(lock, dataset_path, predictions_path if has_predictions else None, plan)
    predictions = read_predictions(predictions_path) if has_predictions else {}
    dataset = read_dataset(dataset_path)
    key = read_key(results_dir / KEY_FILE)
    _check(key.session_id == lock.session_id, "The key belongs to a different session.")
    by_id = {e.opaque_id: e for e in key.entries}
    _check(set(by_id) == {r.opaque_id for r in dataset.rows}, "Key and dataset IDs do not match.")
    trials: list[LabeledTrial] = []
    rest: list[BlindedRow] = []
    for row in dataset.rows:
        entry = by_id[row.opaque_id]
        if entry.task is None or entry.trial_id is None:
            rest.append(row)
        else:
            trials.append(LabeledTrial(row, entry.trial_id, entry.task))
    trials.sort(key=lambda t: t.trial_id)
    return LabeledDataset(lock.session_id, tuple(trials), tuple(rest)), lock, predictions
