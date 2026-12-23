"""End-to-end blinded analysis of synthetic sessions, and the ``sessions`` CLI."""

import json
from datetime import timedelta
from pathlib import Path

import pytest

from tests.sim import EXPERIMENT, START_WALL, completed_session, write_session_recording
from thought_experiment.alignment import AlignmentError
from thought_experiment.analysis.blinding import (
    DATASET_FILE,
    KEY_FILE,
    LOCK_FILE,
    PREDICTIONS_FILE,
    BlindingError,
)
from thought_experiment.analysis.session_analysis import (
    HELDOUT_FILE,
    SUMMARY_FILE,
    ClassificationStatus,
    SessionAnalysisSummary,
    build_training_set,
    collect_heldout_results,
    extract_session,
    lock_session,
    unblind_and_report,
)
from thought_experiment.analysis.trial_stats import Verdict
from thought_experiment.cli import main
from thought_experiment.registry import create_experiment
from thought_experiment.schedule import IntervalKind
from thought_experiment.session import SessionKind, load_session, results_dir
from thought_experiment.session_recording import (
    register_session_recording,
    validate_session_alignment,
)


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.raw = tmp_path / "raw"
        self.processed = tmp_path / "processed"
        self.results = tmp_path / "results"

    def add_session(
        self,
        number: int,
        *,
        validated: bool = False,
        kind: SessionKind = SessionKind.PARTICIPANT,
        register: bool = True,
    ) -> str:
        session_id = f"session-{number:03d}"
        bundle = completed_session(
            self.tmp,
            seed=number,
            kind=kind,
            session_id=session_id,
            wall=START_WALL + timedelta(hours=number),
        )
        if register:
            source = write_session_recording(
                self.raw / EXPERIMENT / "incoming", bundle, seed=100 + number
            )
            register_session_recording(self.raw, self.processed, EXPERIMENT, session_id, source)
            if validated:
                validate_session_alignment(
                    self.processed,
                    EXPERIMENT,
                    session_id,
                    measured_uncertainty_s=0.4,
                    evidence="synthetic test evidence",
                )
        return session_id

    def analyze(self, session_id: str) -> SessionAnalysisSummary:
        extract_session(
            self.raw, self.processed, self.results, EXPERIMENT, session_id, blinding_seed=7
        )
        lock_session(self.processed, self.results, EXPERIMENT, session_id)
        return unblind_and_report(self.raw, self.processed, self.results, EXPERIMENT, session_id)

    def out(self, session_id: str) -> Path:
        return results_dir(self.results, EXPERIMENT, session_id)


def test_single_session_pilot_is_descriptive_and_blocks_classification(tmp_path: Path) -> None:
    env = Env(tmp_path)
    sid = env.add_session(1)
    summary = env.analyze(sid)
    out = env.out(sid)
    for name in (
        DATASET_FILE,
        KEY_FILE,
        LOCK_FILE,
        SUMMARY_FILE,
        "trial_features.png",
        "drift.png",
    ):
        assert (out / name).is_file(), name
    assert not (out / PREDICTIONS_FILE).exists()
    assert not (out / HELDOUT_FILE).exists()
    c = summary.classification
    assert c.status is ClassificationStatus.BLOCKED_ALIGNMENT_NOT_VALIDATED
    assert c.balanced_accuracy is None
    assert summary.n_task_trials == 4
    centroid = next(f for f in summary.task_comparison if f.feature == "spectral_centroid_khz")
    assert centroid.mean_difference_a_minus_b == pytest.approx(16.0, abs=1.0)  # +8 kHz vs -8 kHz
    assert all("not performed" in f.significance_test for f in summary.task_comparison)
    assert summary.rest_comparison is None
    assert {s.kind for s in summary.skipped_windows} == {IntervalKind.REST}
    assert any("consistency-checked, not validated" in w for w in summary.warnings)
    assert any("Rest windows" in w for w in summary.warnings)
    stored = json.loads((out / SUMMARY_FILE).read_text())
    assert stored["alignment"]["status"] == "consistency_checked"
    assert stored["alignment"]["guard_s_each_edge"] == pytest.approx(0.75)
    assert stored["classification"]["exploratory"] is True
    assert any("no established evidence" in line for line in stored["limitations"])
    assert "dBm" in stored["units_note"]


def test_validated_single_session_has_no_training_data_and_makes_no_claim(tmp_path: Path) -> None:
    env = Env(tmp_path)
    sid = env.add_session(1, validated=True)
    summary = env.analyze(sid)
    assert summary.classification.status is ClassificationStatus.NOT_PERFORMED_NO_TRAINING_SESSIONS
    assert "leak" in summary.classification.reason
    assert "no classifier claim" in summary.classification.note


def test_later_session_is_classified_by_a_model_trained_on_other_sessions_only(
    tmp_path: Path,
) -> None:
    env = Env(tmp_path)
    first = env.add_session(1, validated=True)
    second = env.add_session(2, validated=True)
    third = env.add_session(3, validated=True)
    ghost = env.add_session(4, validated=True)  # never analysed: cannot be used for training
    unvalidated = env.add_session(5)
    control = env.add_session(6, validated=True, kind=SessionKind.NO_PARTICIPANT_CONTROL)
    env.analyze(first)
    # the evaluation session itself is never part of its own training data
    assert build_training_set(env.processed, env.results, EXPERIMENT, first).used == []
    summary = env.analyze(second)
    c = summary.classification
    assert c.status is ClassificationStatus.PERFORMED
    assert c.training_session_ids == [first]
    assert second not in c.training_session_ids
    assert any(f"{ghost}: not analysed" in s for s in c.skipped_training_sessions)
    assert any(f"{unvalidated}: alignment not validated" in s for s in c.skipped_training_sessions)
    assert any(f"{control}: not a participant" in s for s in c.skipped_training_sessions)
    assert c.n_test_trials == 4
    assert c.balanced_accuracy is not None
    assert 0.0 <= c.balanced_accuracy <= 1.0  # value depends on 4 noisy training trials
    assert len((env.out(second) / PREDICTIONS_FILE).read_text().splitlines()) == 1 + 4
    assert c.exploratory is True
    assert "not significance" in c.note
    assert (env.out(second) / PREDICTIONS_FILE).is_file()
    # predictions were locked before labels were read
    lock = json.loads((env.out(second) / LOCK_FILE).read_text())
    assert lock["lock"]["predictions_sha256"] is not None
    env.analyze(third)
    results = collect_heldout_results(env.processed, env.results, EXPERIMENT)
    assert [r.session_id for r in results] == [second, third]
    assert build_training_set(env.processed, env.results, EXPERIMENT, third).used == [first, second]


def test_analysis_refuses_to_run_twice(tmp_path: Path) -> None:
    env = Env(tmp_path)
    sid = env.add_session(1)
    env.analyze(sid)
    with pytest.raises(BlindingError, match="refusing to overwrite"):
        extract_session(env.raw, env.processed, env.results, EXPERIMENT, sid, blinding_seed=8)
    with pytest.raises(BlindingError, match="refusing to overwrite"):
        lock_session(env.processed, env.results, EXPERIMENT, sid)


def test_missing_recording_or_missing_lock_stops_the_analysis(tmp_path: Path) -> None:
    env = Env(tmp_path)
    no_recording = env.add_session(1, register=False)
    with pytest.raises(AlignmentError, match="not_aligned"):
        extract_session(
            env.raw, env.processed, env.results, EXPERIMENT, no_recording, blinding_seed=1
        )
    sid = env.add_session(2)
    extract_session(env.raw, env.processed, env.results, EXPERIMENT, sid, blinding_seed=1)
    with pytest.raises(BlindingError, match="lock the analysis plan"):
        unblind_and_report(env.raw, env.processed, env.results, EXPERIMENT, sid)


def test_altered_recording_aborts_extraction(tmp_path: Path) -> None:
    env = Env(tmp_path)
    sid = env.add_session(1)
    copy = next(p for p in (env.raw / EXPERIMENT).glob("*.wav"))
    with copy.open("r+b") as handle:
        handle.seek(5000)
        handle.write(b"\x7f\x7f")
    with pytest.raises(Exception, match="does not match its registered checksum"):
        extract_session(env.raw, env.processed, env.results, EXPERIMENT, sid, blinding_seed=1)


def test_cli_prepare_list_register_analyze_and_evaluate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = Env(tmp_path)
    base = [
        "sessions",
        "--data-dir", str(env.raw),
        "--processed-dir", str(env.processed),
        "--results-dir", str(env.results),
    ]  # fmt: skip
    create_experiment(env.raw, EXPERIMENT)
    assert main([*base, "prepare", "--seed", "3", "--session", "session-001"]) == 0
    out = capsys.readouterr().out
    assert "T20" in out
    assert "seed 3" in out
    assert main([*base, "prepare", "--seed", "3", "--session", "session-001"]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert main([*base, "prepare", "--control-run", "--like", "session-001"]) == 0
    capsys.readouterr()
    assert main([*base, "list"]) == 0
    listing = capsys.readouterr().out
    assert "session-001  [participant]  prepared" in listing
    assert "session-002  [no_participant_control]  prepared" in listing
    assert "(like session-001)" in listing
    assert main([*base, "evaluate"]) == 0
    assert "not_evaluable" in capsys.readouterr().out
    evaluation = json.loads((env.results / EXPERIMENT / "primary_evaluation.json").read_text())
    assert evaluation["verdict"] == Verdict.NOT_EVALUABLE.value
    assert main([*base, "register", "x.wav", "--session", "session-001"]) == 2
    assert "only completed sessions" in capsys.readouterr().err
    assert main([*base, "schedule", "--session", "session-009"]) == 2
    capsys.readouterr()

    # a completed session through the CLI register / analyze path
    sid = env.add_session(7, register=False)
    bundle_source = write_session_recording(
        env.raw / EXPERIMENT / "incoming",
        load_session(env.processed, EXPERIMENT, sid),
        seed=5,
    )
    assert main([*base, "register", str(bundle_source), "--session", sid]) == 0
    assert "NOT measured" in capsys.readouterr().out
    assert main([*base, "analyze", "--session", sid, "--blinding-seed", "4"]) == 0
    report = capsys.readouterr().out
    assert "blocked_alignment_not_validated" in report
    assert "NO significance test is valid here" in report
    assert main([*base, "validate-alignment", "--session", sid,
                 "--measured-uncertainty-s", "0.4", "--evidence", "e"]) == 0  # fmt: skip
