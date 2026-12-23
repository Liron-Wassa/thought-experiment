"""Blind-label separation, locking, and training/evaluation leakage."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tests.sim import EXPERIMENT, completed_session, write_session_recording
from tests.synthetic import TEST_FS
from thought_experiment.alignment import plan_windows
from thought_experiment.analysis.blinding import (
    DATASET_FILE,
    KEY_FILE,
    LOCK_FILE,
    PREDICTIONS_FILE,
    BlindedDataset,
    BlindedRow,
    BlindingError,
    LabelKey,
    blind_measurements,
    default_plan,
    plan_sha256,
    read_dataset,
    read_key,
    unblind_session,
    write_dataset,
    write_key,
    write_lock,
    write_predictions,
)
from thought_experiment.analysis.trial_features import TrialMeasurement, extract_measurements
from thought_experiment.analysis.trial_stats import (
    StatsError,
    TrainingSet,
    check_no_leakage,
    predict_nearest_centroid,
)
from thought_experiment.schedule import Task


def _measurements(tmp_path: Path) -> list[TrialMeasurement]:
    bundle = completed_session(tmp_path)
    path = write_session_recording(tmp_path / "raw" / EXPERIMENT / "incoming", bundle)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=0.5)
    return extract_measurements(path, windows, sample_rate_hz=TEST_FS, center_frequency_hz=150e6)


def _prepared_results(tmp_path: Path) -> tuple[Path, list[TrialMeasurement]]:
    measurements = _measurements(tmp_path)
    dataset, key = blind_measurements("session-001", measurements, blinding_seed=99)
    out = tmp_path / "results" / "session-001"
    write_dataset(dataset, out / DATASET_FILE)
    write_key(key, out / KEY_FILE)
    return out, measurements


def test_blinded_dataset_has_no_labels_or_trial_ids(tmp_path: Path) -> None:
    out, measurements = _prepared_results(tmp_path)
    text = (out / DATASET_FILE).read_text()
    header = text.splitlines()[0].split(",")
    assert not {"task", "label", "trial_id", "condition"} & set(header)
    for m in measurements:
        assert m.window.trial_id is not None
        assert m.window.trial_id not in text
    assert "A:" not in text
    assert {f.name for f in BlindedRow.__dataclass_fields__.values()}.isdisjoint(
        {"task", "label", "trial_id"}
    )
    assert "task" not in BlindedDataset.__dataclass_fields__


def test_opaque_ids_are_unique_seeded_and_shuffled(tmp_path: Path) -> None:
    measurements = _measurements(tmp_path)
    first, key_a = blind_measurements("session-001", measurements, 5)
    again, key_b = blind_measurements("session-001", measurements, 5)
    other, _ = blind_measurements("session-001", measurements, 6)
    assert first == again
    assert key_a == key_b
    ids = [r.opaque_id for r in first.rows]
    assert len(set(ids)) == len(ids)
    assert ids != [r.opaque_id for r in other.rows]
    orders = {
        tuple(e.trial_id for e in blind_measurements("s", measurements, seed)[1].entries)
        for seed in range(20)
    }
    assert len(orders) > 1  # row order is not simply chronological
    with pytest.raises(BlindingError, match="Duplicate"):
        BlindedDataset((first.rows[0], first.rows[0]))


def test_dataset_and_key_round_trip_and_never_overwrite(tmp_path: Path) -> None:
    out, _ = _prepared_results(tmp_path)
    dataset = read_dataset(out / DATASET_FILE)
    key = read_key(out / KEY_FILE)
    assert {e.opaque_id for e in key.entries} == {r.opaque_id for r in dataset.rows}
    assert {e.task for e in key.entries} == {Task.A, Task.B}
    with pytest.raises(BlindingError, match="refusing to overwrite"):
        write_dataset(dataset, out / DATASET_FILE)
    with pytest.raises(BlindingError, match="refusing to overwrite"):
        write_key(key, out / KEY_FILE)


def test_labels_cannot_be_read_before_the_lock_exists(tmp_path: Path) -> None:
    out, _ = _prepared_results(tmp_path)
    with pytest.raises(BlindingError, match="lock the analysis plan"):
        unblind_session(out)


def _lock(out: Path, *, predictions: dict[str, Task] | None = None) -> None:
    predictions_path = None
    if predictions is not None:
        predictions_path = out / PREDICTIONS_FILE
        write_predictions(predictions, predictions_path)
    write_lock(
        out / LOCK_FILE,
        session_id="session-001",
        locked_utc="2026-12-24T10:00:00+00:00",
        plan=default_plan(),
        dataset_path=out / DATASET_FILE,
        predictions_path=predictions_path,
    )


def test_unblinding_after_a_valid_lock_joins_labels(tmp_path: Path) -> None:
    out, measurements = _prepared_results(tmp_path)
    _lock(out)
    labeled, lock, predictions = unblind_session(out)
    assert predictions == {}
    assert lock.predictions_sha256 is None
    assert len(labeled.trials) == len(measurements)
    assert [t.trial_id for t in labeled.trials] == ["T01", "T02", "T03", "T04"]
    assert {t.task for t in labeled.trials} == {Task.A, Task.B}


def test_changing_the_dataset_predictions_or_plan_after_locking_is_detected(
    tmp_path: Path,
) -> None:
    out, _ = _prepared_results(tmp_path)
    ids = [r.opaque_id for r in read_dataset(out / DATASET_FILE).rows]
    _lock(out, predictions=dict.fromkeys(ids, Task.A))
    unblind_session(out)  # intact lock verifies
    plan = default_plan()
    with pytest.raises(BlindingError, match="plan differs"):
        unblind_session(out, plan=type(plan)(alpha=0.2))
    (out / PREDICTIONS_FILE).write_text((out / PREDICTIONS_FILE).read_text().replace("A", "B"))
    with pytest.raises(BlindingError, match="predictions"):
        unblind_session(out)
    (out / PREDICTIONS_FILE).unlink()
    with pytest.raises(BlindingError, match="missing or changed"):
        unblind_session(out)


def test_dataset_tampering_after_locking_is_detected(tmp_path: Path) -> None:
    out, _ = _prepared_results(tmp_path)
    _lock(out)
    rows = list(csv.reader((out / DATASET_FILE).open()))
    rows[1][4] = "0.0"
    with (out / DATASET_FILE).open("w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    with pytest.raises(BlindingError, match="dataset changed"):
        unblind_session(out)


def test_missing_key_or_mismatched_key_is_an_error(tmp_path: Path) -> None:
    out, measurements = _prepared_results(tmp_path)
    _lock(out)
    key = read_key(out / KEY_FILE)
    (out / KEY_FILE).unlink()
    with pytest.raises(BlindingError, match="missing"):
        unblind_session(out)
    write_key(LabelKey(key.session_id, key.blinding_seed, key.entries[:-1]), out / KEY_FILE)
    with pytest.raises(BlindingError, match="do not match"):
        unblind_session(out)
    assert len(measurements) == len(key.entries)


def test_malformed_files_are_reported(tmp_path: Path) -> None:
    out, _ = _prepared_results(tmp_path)
    (out / DATASET_FILE).write_text("a,b\n1,2\n")
    with pytest.raises(BlindingError, match="unexpected columns"):
        read_dataset(out / DATASET_FILE)
    with pytest.raises(BlindingError, match="missing"):
        read_dataset(out / "nope.csv")
    (out / KEY_FILE).write_text("{not json")
    with pytest.raises(BlindingError, match="not valid JSON"):
        read_key(out / KEY_FILE)


def test_plan_hash_changes_with_any_parameter() -> None:
    assert plan_sha256(default_plan()) == plan_sha256(default_plan())
    assert plan_sha256(type(default_plan())(alpha=0.01)) != plan_sha256(default_plan())


# ---- leakage -------------------------------------------------------------------------


def test_evaluation_session_must_not_be_in_the_training_data() -> None:
    check_no_leakage({"session-001", "session-002"}, "session-003")
    with pytest.raises(StatsError, match="Leakage"):
        check_no_leakage({"session-001", "session-003"}, "session-003")


def test_standardisation_uses_training_statistics_only() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 5))
    is_a = np.arange(40) < 20
    features[is_a, 0] += 8.0
    training = TrainingSet(tuple(["session-001"] * 40), features, is_a)
    test_rows = rng.normal(size=(10, 5))
    test_rows[:5, 0] += 8.0
    expected = predict_nearest_centroid(training, test_rows)
    # adding evaluation rows to the batch (or rescaling them) must not change earlier predictions
    batch = np.vstack([test_rows, 1000.0 * rng.normal(size=(5, 5))])
    assert predict_nearest_centroid(training, batch)[:10] == expected
    assert expected[:5] == [Task.A] * 5
    assert expected[5:] == [Task.B] * 5
    only_a = TrainingSet(("s",) * 20, features[:20], np.ones(20, dtype=np.bool_))
    with pytest.raises(StatsError, match="both tasks"):
        predict_nearest_centroid(only_a, test_rows)
