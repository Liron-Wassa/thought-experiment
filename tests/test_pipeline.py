"""End-to-end tests on tiny synthetic recordings (config, pipeline, JSON, CLI)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic import TEST_FS, complex_noise, complex_tone, write_iq_wav
from thought_experiment.analysis.pipeline import run_analysis, write_outputs
from thought_experiment.cli import main
from thought_experiment.config import (
    BandConfig,
    Condition,
    ConfigError,
    ExperimentConfig,
    PeakConfig,
    RecordingSpec,
    WelchConfig,
    WindowSelection,
    load_config,
)
from thought_experiment.io.summary_writer import to_jsonable


def _config(tmp_path: Path) -> ExperimentConfig:
    base = complex_noise(TEST_FS * 4, 1e-4, seed=1) + complex_tone(TEST_FS * 4, 6000.0, 0.05)
    ctrl = complex_noise(TEST_FS * 5, 1e-4, seed=2) + complex_tone(TEST_FS * 5, 6000.0, 0.1)
    a = write_iq_wav(tmp_path / "base.wav", base.astype(np.complex64))
    b = write_iq_wav(tmp_path / "ctrl.wav", ctrl.astype(np.complex64))
    return ExperimentConfig(
        baseline=RecordingSpec(a, "Base", Condition.BASELINE, receiver_gain_db=25.4),
        control=RecordingSpec(b, "Ctrl", Condition.CONTROL, receiver_gain_db=None),
        center_frequency_hz=100e6,
        window=WindowSelection(skip_seconds=0.5, duration_seconds=3.0),
        welch=WelchConfig(nperseg=1024, chunk_seconds=0.25, block_seconds=0.5),
        band=BandConfig(
            low_mhz=99.985,
            high_mhz=100.015,
            dc_exclusion_half_width_hz=200.0,
            usable_half_bandwidth_hz=20_000.0,
        ),
        peaks=PeakConfig(threshold_db_above_noise_floor=12.0, min_prominence_db=8.0),
        output_dir=tmp_path / "out",
    )


def test_pipeline_writes_figures_and_strict_json(tmp_path: Path) -> None:
    config = _config(tmp_path)
    output = run_analysis(config)
    paths = write_outputs(output, config)
    for p in (paths.comparison_figure, paths.difference_figure, paths.summary_json):
        assert p.is_file()
        assert p.stat().st_size > 0
    assert paths.comparison_figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    doc = json.loads(paths.summary_json.read_text(), parse_constant=_reject_constant)
    assert [r["file_name"] for r in doc["recordings"]] == ["base.wav", "ctrl.wav"]
    assert doc["recordings"][0]["receiver_gain_db"]["value"] == 25.4
    assert "user-supplied" in doc["recordings"][0]["receiver_gain_db"]["provenance"]
    assert doc["recordings"][1]["receiver_gain_db"]["value"] is None
    assert doc["recordings"][0]["analysis_start_s"] == 0.5
    assert doc["recordings"][0]["analysis_end_s"] == 3.5
    assert doc["parameters"]["center_frequency_hz"] == 100e6
    assert doc["metrics"]["integrated_power_difference_db_control_minus_baseline"] == pytest.approx(
        6.02, abs=0.1
    )
    assert {x["reason"] for x in doc["excluded_ranges"]} == {
        "receiver_dc_spike_region",
        "lower_bandwidth_edge",
        "upper_bandwidth_edge",
    }
    assert doc["limitations"]
    assert any("not simultaneous" in w or "sequentially" in w for w in doc["limitations"])
    assert any("gain" in w.lower() for w in doc["warnings"])  # control gain unknown
    assert any("File lengths differ" in w for w in doc["warnings"])


def _reject_constant(name: str) -> float:
    raise AssertionError(f"JSON contains non-standard constant {name}")


def test_window_longer_than_recording_fails_cleanly(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path), window=WindowSelection(skip_seconds=2.0, duration_seconds=30.0)
    )
    from thought_experiment.io.iq_reader import InvalidRangeError

    with pytest.raises(InvalidRangeError):
        run_analysis(config)


def test_to_jsonable_rejects_non_finite_and_unknown_types() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        to_jsonable(float("nan"))
    with pytest.raises(TypeError):
        to_jsonable(object())


def test_config_validation() -> None:
    with pytest.raises(ConfigError):
        WindowSelection(skip_seconds=-1.0)
    with pytest.raises(ConfigError):
        BandConfig(low_mhz=151.0, high_mhz=149.0)
    with pytest.raises(ConfigError):
        WelchConfig(overlap_fraction=1.0)
    with pytest.raises(ConfigError):
        PeakConfig(max_peaks=0)


def test_toml_loading_and_unknown_keys(tmp_path: Path) -> None:
    cfg = tmp_path / "exp.toml"
    cfg.write_text(
        'center_frequency_hz = 99500000\n[baseline]\npath = "rel/base.wav"\n'
        '[window]\nskip_seconds = 1.5\n[welch]\nnperseg = 4096\nwindow = "blackman"\n'
        "[peaks]\nmax_peaks = 5\n"
    )
    with pytest.raises(ConfigError, match="control"):  # standalone files must name both
        load_config(cfg)
    config = load_config(cfg, base=_config(tmp_path))
    assert config.center_frequency_hz == 99_500_000.0
    assert config.baseline.path == tmp_path / "rel" / "base.wav"
    assert config.baseline.receiver_gain_db is None  # gain is not inherited by a new file
    assert config.window.skip_seconds == 1.5
    assert config.window.duration_seconds == 3.0  # inherited from the base config
    assert config.welch.nperseg == 4096
    assert config.welch.window.value == "blackman"
    assert config.peaks.max_peaks == 5

    cfg.write_text("[welch]\nnperseg_typo = 1\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(cfg, base=config)
    cfg.write_text('[welch]\nwindow = "triangle"\n')
    with pytest.raises(ConfigError, match="not valid"):
        load_config(cfg, base=config)
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_example_toml_matches_builtin_defaults() -> None:
    example = Path(__file__).resolve().parent.parent / "experiment.example.toml"
    loaded = load_config(example)
    default = ExperimentConfig(baseline=loaded.baseline, control=loaded.control)
    assert loaded.window == default.window
    assert loaded.welch == default.welch
    assert loaded.band == default.band
    assert loaded.peaks == default.peaks
    assert loaded.baseline.path.name.startswith("baseband_150000000Hz_12-44-15")
    assert loaded.control.path.name.startswith("baseband_150000000Hz_12-47-06")


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _config(tmp_path)
    toml = tmp_path / "exp.toml"
    toml.write_text(
        f'center_frequency_hz = 100000000\n[baseline]\npath = "{config.baseline.path}"\n'
        f'[control]\npath = "{config.control.path}"\n'
        "[window]\nskip_seconds = 0.5\nduration_seconds = 3.0\n"
        "[welch]\nnperseg = 1024\nchunk_seconds = 0.25\nblock_seconds = 0.5\n"
        "[band]\nlow_mhz = 99.985\nhigh_mhz = 100.015\ndc_exclusion_half_width_hz = 200\n"
        "usable_half_bandwidth_hz = 20000\n"
    )
    out = tmp_path / "cli_out"
    code = main(["analyze", "--config", str(toml), "--gain-db", "10", "--output-dir", str(out)])
    assert code == 0
    assert (out / "analysis_summary.json").is_file()
    doc = json.loads((out / "analysis_summary.json").read_text())
    assert doc["recordings"][0]["receiver_gain_db"]["value"] == 10.0
    assert "descriptive RF measurement only" in capsys.readouterr().out


def test_cli_reports_errors_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["analyze", "--baseline", str(tmp_path / "x.wav"), "--control", str(tmp_path / "y.wav")]
    )
    assert code == 2
    assert "Recording not found" in capsys.readouterr().err
