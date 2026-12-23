"""Registry tests: metadata validation, imports, checksum verification, duplicate handling."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic import TEST_FS, complex_noise, complex_tone, write_iq_wav
from thought_experiment.cli import main
from thought_experiment.config import Condition, ConfigError, RecordingSpec, load_config
from thought_experiment.io.iq_reader import InvalidWavFormatError
from thought_experiment.registry import (
    ChecksumMismatchError,
    DuplicateRecordingError,
    ExperimentMetadata,
    RecordingDetails,
    RecordingRecord,
    RegistryError,
    config_from_experiment,
    copy_verified,
    create_experiment,
    import_recording,
    list_experiment_ids,
    load_experiment,
    parse_experiment,
    parse_recorded_at,
    verify_experiment,
    verify_spec,
)

BASE_NAME = "baseband_100000000Hz_12-44-15_23-12-2026.wav"
CTRL_NAME = "baseband_100000000Hz_12-47-06_23-12-2026.wav"
BASELINE = RecordingDetails(
    condition=Condition.BASELINE,
    center_frequency_hz=100e6,
    receiver_gain_db=25.4,
    subject_present=False,
)
CONTROL = RecordingDetails(
    condition=Condition.CONTROL,
    center_frequency_hz=100e6,
    receiver_gain_db=25.4,
    subject_present=True,
    subject_distance_m=1.0,
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source(directory: Path, name: str, seed: int = 1, seconds: int = 4) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    n = TEST_FS * seconds
    iq = (complex_noise(n, 1e-4, seed=seed) + complex_tone(n, 6000.0, 0.05)).astype(np.complex64)
    return write_iq_wav(directory / name, iq)


GOOD_RECORD = RecordingRecord(
    file_name="a.wav",
    sha256="a" * 64,
    size_bytes=1000,
    sample_rate_hz=48_000,
    n_samples=96_000,
    duration_s=2.0,
    source_path="/somewhere/a.wav",
    imported_utc="2026-12-23T13:00:00+00:00",
    condition=Condition.BASELINE,
    center_frequency_hz=150e6,
    receiver_gain_db=25.4,
    subject_present=False,
    subject_distance_m=None,
    antenna_description="whip",
    recorded_at_local="2026-12-23T12:44:15",
)


def valid_record(**overrides: object) -> RecordingRecord:
    return replace(GOOD_RECORD, **overrides)


def make_meta(
    experiment_id: str = "experiment-001",
    schema_version: int = 1,
    recordings: list[RecordingRecord] | None = None,
) -> ExperimentMetadata:
    return ExperimentMetadata(
        schema_version=schema_version,
        experiment_id=experiment_id,
        created_utc="2026-12-23T13:00:00+00:00",
        description=None,
        environment_notes=[],
        recordings=recordings or [],
    )


# --------------------------------------------------------------------------------------
# metadata validation
# --------------------------------------------------------------------------------------


def test_valid_record_lists_only_genuinely_unknown_fields() -> None:
    # Baseline with no subject: distance is "not applicable", not unknown.
    record = valid_record(antenna_description=None, recorded_at_local=None, receiver_gain_db=None)
    assert record.unknown_fields == ("receiver_gain_db", "recorded_at_local", "antenna_description")
    # With an unknown subject presence, the distance is unknown too.
    unsure = valid_record(subject_present=None)
    assert unsure.unknown_fields == ("subject_present", "subject_distance_m")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"file_name": "dir/a.wav"}, "bare file name"),
        ({"file_name": ""}, "bare file name"),
        ({"sha256": "XYZ"}, "sha256"),
        ({"sha256": "A" * 64}, "sha256"),  # must be lowercase
        ({"size_bytes": 0}, "size_bytes"),
        ({"duration_s": 3.0}, "duration_s"),
        ({"center_frequency_hz": -1.0}, "center_frequency_hz"),
        ({"receiver_gain_db": float("nan")}, "receiver_gain_db"),
        ({"subject_present": True, "subject_distance_m": -0.5}, "subject_distance_m"),
        ({"subject_present": False, "subject_distance_m": 1.0}, "must be null"),
        ({"recorded_at_local": "yesterday"}, "ISO-8601"),
        ({"recorded_at_local": "2026-12-23T12:44:15+02:00"}, "naive"),
        ({"imported_utc": "never"}, "imported_utc"),
    ],
)
def test_invalid_record_values_are_rejected(override: dict[str, object], message: str) -> None:
    with pytest.raises(RegistryError, match=message):
        valid_record(**override)


def test_experiment_level_validation() -> None:
    make_meta("experiment-007")
    for bad_id in ("experiment-1", "exp-001", "experiment-001/../x", "Experiment-001"):
        with pytest.raises(RegistryError, match="experiment_id"):
            make_meta(bad_id)
    with pytest.raises(RegistryError, match="schema"):
        make_meta(schema_version=2)
    same_name = [valid_record(), valid_record(sha256="b" * 64)]
    with pytest.raises(RegistryError, match="file_name"):
        make_meta(recordings=same_name)
    same_hash = [valid_record(), valid_record(file_name="b.wav")]
    with pytest.raises(RegistryError, match="sha256"):
        make_meta(recordings=same_hash)


def test_json_round_trip_writes_explicit_nulls(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001", environment_notes=["router"])
    src = make_source(tmp_path / "src", BASE_NAME)
    import_recording(root, "experiment-001", src, RecordingDetails(condition=Condition.BASELINE))
    on_disk = json.loads((root / "experiment-001" / "experiment.json").read_text())
    rec = on_disk["recordings"][0]
    # missing values are present as explicit nulls and named in unknown_fields
    assert rec["center_frequency_hz"] is None
    assert rec["receiver_gain_db"] is None
    assert rec["subject_present"] is None
    assert set(rec["unknown_fields"]) == {
        "center_frequency_hz",
        "receiver_gain_db",
        "subject_present",
        "subject_distance_m",
        "antenna_description",
    }
    assert on_disk["description"] is None
    assert parse_experiment(on_disk) == load_experiment(root, "experiment-001")


def test_parser_rejects_missing_keys_unknown_keys_and_inconsistent_unknowns(
    tmp_path: Path,
) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    import_recording(root, "experiment-001", make_source(tmp_path / "s", BASE_NAME), BASELINE)
    good = json.loads((root / "experiment-001" / "experiment.json").read_text())

    missing = json.loads(json.dumps(good))
    del missing["recordings"][0]["receiver_gain_db"]
    with pytest.raises(RegistryError, match="missing required key 'receiver_gain_db'"):
        parse_experiment(missing)

    extra = json.loads(json.dumps(good))
    extra["surprise"] = 1
    with pytest.raises(RegistryError, match="unknown key"):
        parse_experiment(extra)

    inconsistent = json.loads(json.dumps(good))
    inconsistent["recordings"][0]["unknown_fields"] = ["receiver_gain_db"]
    with pytest.raises(RegistryError, match="inconsistent"):
        parse_experiment(inconsistent)

    wrong_type = json.loads(json.dumps(good))
    wrong_type["recordings"][0]["subject_present"] = "yes"
    with pytest.raises(RegistryError, match="true, false or null"):
        parse_experiment(wrong_type)

    bad_condition = json.loads(json.dumps(good))
    bad_condition["recordings"][0]["condition"] = "sham"
    with pytest.raises(RegistryError, match="condition"):
        parse_experiment(bad_condition)

    (root / "experiment-001" / "experiment.json").write_text("{ not json")
    with pytest.raises(RegistryError, match="not valid JSON"):
        load_experiment(root, "experiment-001")


# --------------------------------------------------------------------------------------
# create / import
# --------------------------------------------------------------------------------------


def test_create_experiment_prepares_incoming_and_refuses_to_recreate(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-002", description="next run")
    assert (root / "experiment-002" / "incoming" / ".gitkeep").is_file()
    assert load_experiment(root, "experiment-002").recordings == []
    assert list_experiment_ids(root) == ["experiment-002"]
    with pytest.raises(RegistryError, match="already exists"):
        create_experiment(root, "experiment-002")
    with pytest.raises(RegistryError, match="not registered"):
        load_experiment(root, "experiment-009")


def test_import_copies_bytes_verifies_checksum_and_records_provenance(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    source = make_source(tmp_path / "sdrpp", BASE_NAME)
    before = (sha256_of(source), source.stat().st_mtime_ns, source.stat().st_size)

    result = import_recording(root, "experiment-001", source, BASELINE)

    copy = root / "experiment-001" / BASE_NAME  # original file name preserved
    assert result.copied
    assert copy.read_bytes() == source.read_bytes()  # byte-identical, no re-encoding
    assert result.record.sha256 == sha256_of(copy) == before[0]
    assert (sha256_of(source), source.stat().st_mtime_ns, source.stat().st_size) == before
    assert not list(copy.parent.glob("*.part"))
    rec = result.record
    assert rec.source_path == str(source.resolve())
    assert rec.size_bytes == source.stat().st_size
    assert rec.sample_rate_hz == TEST_FS
    assert rec.n_samples == 4 * TEST_FS
    assert rec.duration_s == pytest.approx(4.0)
    assert rec.recorded_at_local == "2026-12-23T12:44:15"  # parsed from the SDR++ name
    assert rec.unknown_fields == ("antenna_description",)
    assert load_experiment(root, "experiment-001").recordings == [rec]


def test_recorded_at_is_not_invented_when_name_does_not_match(tmp_path: Path) -> None:
    assert parse_recorded_at("capture.wav") is None
    assert parse_recorded_at("x_99-99-99_99-99-2026.wav") is None
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    source = make_source(tmp_path / "s", "capture.wav")
    record = import_recording(root, "experiment-001", source, BASELINE).record
    assert record.recorded_at_local is None
    assert "recorded_at_local" in record.unknown_fields
    explicit = replace(BASELINE, recorded_at_local="2026-01-02T03:04:05")
    other = make_source(tmp_path / "s", "capture2.wav", seed=9)
    assert import_recording(root, "experiment-001", other, explicit).record.recorded_at_local == (
        "2026-01-02T03:04:05"
    )


def test_invalid_sources_are_rejected_before_anything_is_copied(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    with pytest.raises(RegistryError, match="not found"):
        import_recording(root, "experiment-001", tmp_path / "missing.wav", BASELINE)
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not a wav")
    with pytest.raises(InvalidWavFormatError):
        import_recording(root, "experiment-001", junk, BASELINE)
    assert [p.name for p in (root / "experiment-001").iterdir()] == [
        "incoming",
        "experiment.json",
    ] or {p.name for p in (root / "experiment-001").iterdir()} == {"incoming", "experiment.json"}
    with pytest.raises(RegistryError, match="not registered"):
        import_recording(root, "experiment-005", make_source(tmp_path / "s", BASE_NAME), BASELINE)


# --------------------------------------------------------------------------------------
# duplicates
# --------------------------------------------------------------------------------------


def test_importing_the_same_recording_twice_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    source = make_source(tmp_path / "s", BASE_NAME)
    import_recording(root, "experiment-001", source, BASELINE)
    with pytest.raises(DuplicateRecordingError, match="already registered"):
        import_recording(root, "experiment-001", source, BASELINE)
    assert len(load_experiment(root, "experiment-001").recordings) == 1


def test_identical_content_under_a_new_name_or_experiment_is_a_duplicate(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    create_experiment(root, "experiment-002")
    source = make_source(tmp_path / "s", BASE_NAME)
    import_recording(root, "experiment-001", source, BASELINE)
    renamed = tmp_path / "s" / "renamed.wav"
    shutil.copyfile(source, renamed)
    with pytest.raises(DuplicateRecordingError, match="experiment-001"):
        import_recording(root, "experiment-001", renamed, BASELINE)
    with pytest.raises(DuplicateRecordingError, match="experiment-001"):
        import_recording(root, "experiment-002", renamed, BASELINE)
    assert not (root / "experiment-002" / "renamed.wav").exists()


def test_same_name_different_content_never_overwrites(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    first = make_source(tmp_path / "a", BASE_NAME, seed=1)
    import_recording(root, "experiment-001", first, BASELINE)
    registered = root / "experiment-001" / BASE_NAME
    digest = sha256_of(registered)
    clash = make_source(tmp_path / "b", BASE_NAME, seed=2)
    with pytest.raises(DuplicateRecordingError, match="different file named"):
        import_recording(root, "experiment-001", clash, CONTROL)
    assert sha256_of(registered) == digest

    create_experiment(root, "experiment-002")
    stray = root / "experiment-002" / BASE_NAME  # unregistered file already in the way
    shutil.copyfile(clash, stray)
    other = make_source(tmp_path / "c", BASE_NAME, seed=3)
    with pytest.raises(ChecksumMismatchError, match="refusing to overwrite"):
        import_recording(root, "experiment-002", other, BASELINE)
    assert sha256_of(stray) == sha256_of(clash)


def test_identical_leftover_file_from_an_interrupted_import_is_adopted(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    source = make_source(tmp_path / "s", BASE_NAME)
    shutil.copyfile(source, root / "experiment-001" / BASE_NAME)  # copied, never registered
    result = import_recording(root, "experiment-001", source, BASELINE)
    assert not result.copied
    assert len(load_experiment(root, "experiment-001").recordings) == 1


def test_source_inside_the_registered_location_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    inside = make_source(root / "experiment-001", BASE_NAME)
    with pytest.raises(RegistryError, match="already the registered location"):
        import_recording(root, "experiment-001", inside, BASELINE)


# --------------------------------------------------------------------------------------
# checksum verification
# --------------------------------------------------------------------------------------


def _registered(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    import_recording(root, "experiment-001", make_source(tmp_path / "s", BASE_NAME, 1), BASELINE)
    import_recording(root, "experiment-001", make_source(tmp_path / "s", CTRL_NAME, 2), CONTROL)
    return root, root / "experiment-001"


def test_verify_detects_corruption_and_missing_files(tmp_path: Path) -> None:
    root, directory = _registered(tmp_path)
    assert all(r.ok for r in verify_experiment(root, "experiment-001"))
    with (directory / BASE_NAME).open("r+b") as handle:
        handle.seek(1000)
        handle.write(b"\xff\xff")
    (directory / CTRL_NAME).unlink()
    by_name = {r.file_name: r for r in verify_experiment(root, "experiment-001")}
    assert not by_name[BASE_NAME].ok
    assert "sha256 is" in by_name[BASE_NAME].detail
    assert not by_name[CTRL_NAME].ok
    assert by_name[CTRL_NAME].detail == "file is missing"


def test_copy_verified_rejects_a_wrong_checksum_and_cleans_up(tmp_path: Path) -> None:
    source = make_source(tmp_path / "s", BASE_NAME)
    destination = tmp_path / "dest.wav"
    with pytest.raises(ChecksumMismatchError, match="failed verification"):
        copy_verified(source, destination, "0" * 64)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))
    copy_verified(source, destination, sha256_of(source))
    assert destination.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):  # never overwrites an existing destination
        copy_verified(source, destination, sha256_of(source))


def test_verify_spec_guards_analysis_against_modified_files(tmp_path: Path) -> None:
    root, directory = _registered(tmp_path)
    config = config_from_experiment(root, "experiment-001")
    verify_spec(config.baseline)
    verify_spec(RecordingSpec(tmp_path / "anything.wav", "x", Condition.BASELINE))  # no checksum
    with (directory / BASE_NAME).open("r+b") as handle:
        handle.seek(500)
        handle.write(b"\x01")
    with pytest.raises(ChecksumMismatchError, match="registered checksum"):
        verify_spec(config.baseline)
    (directory / CTRL_NAME).unlink()
    with pytest.raises(ChecksumMismatchError, match="missing"):
        verify_spec(config.control)


# --------------------------------------------------------------------------------------
# registry -> analysis config
# --------------------------------------------------------------------------------------


def test_config_from_experiment_uses_registered_metadata(tmp_path: Path) -> None:
    root, directory = _registered(tmp_path)
    config = config_from_experiment(root, "experiment-001")
    assert config.experiment_id == "experiment-001"
    assert config.baseline.path == directory / BASE_NAME
    assert config.baseline.sha256 == sha256_of(directory / BASE_NAME)
    assert config.baseline.receiver_gain_db == 25.4
    assert config.baseline.label == "Baseline (no person)"
    assert config.control.label == "Control (person ~1 m)"
    assert config.center_frequency_hz == 100e6


def test_config_from_experiment_does_not_guess_missing_information(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    create_experiment(root, "experiment-001")
    with pytest.raises(RegistryError, match="exactly one baseline"):
        config_from_experiment(root, "experiment-001")
    unknown = RecordingDetails(condition=Condition.BASELINE)
    import_recording(root, "experiment-001", make_source(tmp_path / "s", BASE_NAME, 1), unknown)
    import_recording(
        root,
        "experiment-001",
        make_source(tmp_path / "s", CTRL_NAME, 2),
        RecordingDetails(condition=Condition.CONTROL),
    )
    with pytest.raises(RegistryError, match="center frequency is unknown"):
        config_from_experiment(root, "experiment-001")
    config = config_from_experiment(root, "experiment-001", center_frequency_hz=99e6)
    assert config.center_frequency_hz == 99e6
    assert config.baseline.receiver_gain_db is None  # stays unknown, not defaulted
    assert config.baseline.label == "Baseline"

    root2 = tmp_path / "raw2"
    create_experiment(root2, "experiment-001")
    import_recording(root2, "experiment-001", make_source(tmp_path / "t", BASE_NAME, 1), BASELINE)
    other = replace(CONTROL, center_frequency_hz=101e6)
    import_recording(root2, "experiment-001", make_source(tmp_path / "t", CTRL_NAME, 2), other)
    with pytest.raises(RegistryError, match="disagree"):
        config_from_experiment(root2, "experiment-001")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def test_cli_register_list_verify_and_analyze(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "raw"
    sources = tmp_path / "sdrpp"
    base = make_source(sources, BASE_NAME, 1)
    ctrl = make_source(sources, CTRL_NAME, 2, seconds=5)
    data = ["experiments", "--data-dir", str(root)]

    assert main([*data, "create", "experiment-001", "--note", "Wi-Fi router active nearby"]) == 0
    assert (
        main(
            [
                *data,
                "add-recording",
                "experiment-001",
                str(base),
                "--condition",
                "baseline",
                "--center-frequency-hz",
                "100000000",
                "--gain-db",
                "25.4",
                "--no-subject-present",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                *data,
                "add-recording",
                "experiment-001",
                str(ctrl),
                "--condition",
                "control",
                "--center-frequency-hz",
                "100000000",
                "--gain-db",
                "25.4",
                "--subject-present",
                "--subject-distance-m",
                "1",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Copied and verified" in out
    assert "original file was left untouched" in out
    assert base.is_file()
    assert ctrl.is_file()

    assert main([*data, "list"]) == 0
    listing = capsys.readouterr().out
    assert "Wi-Fi router active nearby" in listing
    assert sha256_of(base) in listing
    assert "unknown: antenna_description" in listing

    assert (
        main([*data, "add-recording", "experiment-001", str(base), "--condition", "baseline"]) == 2
    )
    assert "already registered" in capsys.readouterr().err

    assert main([*data, "verify"]) == 0
    assert "OK" in capsys.readouterr().out

    settings = tmp_path / "settings.toml"
    settings.write_text(
        "[window]\nskip_seconds = 0.5\nduration_seconds = 3.0\n"
        "[welch]\nnperseg = 1024\nchunk_seconds = 0.25\nblock_seconds = 0.5\n"
        "[band]\nlow_mhz = 99.985\nhigh_mhz = 100.015\ndc_exclusion_half_width_hz = 200\n"
        "usable_half_bandwidth_hz = 20000\n"
    )
    out_dir = tmp_path / "results"
    analyze = ["analyze", "--data-dir", str(root), "--experiment", "experiment-001"]
    assert main([*analyze, "--config", str(settings), "--output-dir", str(out_dir)]) == 0
    capsys.readouterr()
    doc = json.loads((out_dir / "analysis_summary.json").read_text())
    assert doc["experiment_id"] == "experiment-001"
    assert [r["sha256"] for r in doc["recordings"]] == [sha256_of(base), sha256_of(ctrl)]
    assert [r["file_path"] for r in doc["recordings"]] == [
        str(root / "experiment-001" / BASE_NAME),
        str(root / "experiment-001" / CTRL_NAME),
    ]
    assert doc["recordings"][0]["receiver_gain_db"]["value"] == 25.4

    # a registered file that was altered afterwards aborts the analysis
    with (root / "experiment-001" / BASE_NAME).open("r+b") as handle:
        handle.seek(200)
        handle.write(b"\x07")
    assert main([*analyze, "--config", str(settings), "--output-dir", str(out_dir)]) == 2
    assert "registered checksum" in capsys.readouterr().err
    assert main([*data, "verify", "experiment-001"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_analyze_without_registered_experiment_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["analyze", "--data-dir", str(tmp_path / "raw")]) == 2
    assert "not registered" in capsys.readouterr().err
    assert main(["analyze", "--baseline", str(tmp_path / "x.wav")]) == 2  # no experiment, one file
    assert "error:" in capsys.readouterr().err


def test_config_only_analysis_requires_both_recordings(tmp_path: Path) -> None:
    config = tmp_path / "c.toml"
    config.write_text('[baseline]\npath = "a.wav"\n')
    with pytest.raises(ConfigError, match="control"):
        load_config(config)
