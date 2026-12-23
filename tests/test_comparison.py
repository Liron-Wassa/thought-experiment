from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.synthetic import TEST_FS, complex_noise, complex_tone, write_iq_wav
from thought_experiment.analysis.comparison import ComparisonError, ComparisonResult, compare_psds
from thought_experiment.analysis.spectrum import estimate_psd
from thought_experiment.config import BandConfig, PeakConfig, WelchConfig
from thought_experiment.models import PsdEstimate

CENTER_HZ = 100e6
WELCH = WelchConfig(nperseg=1024, chunk_seconds=0.25, block_seconds=0.5)
BAND = BandConfig(
    low_mhz=CENTER_HZ / 1e6 - 0.015,
    high_mhz=CENTER_HZ / 1e6 + 0.015,
    dc_exclusion_half_width_hz=200.0,
    usable_half_bandwidth_hz=20_000.0,
)
PEAKS = PeakConfig(
    threshold_db_above_noise_floor=12.0, min_prominence_db=8.0, merge_tolerance_hz=200.0
)


def _signal(n: int, amplitude: float = 0.05, seed: int = 1) -> NDArray[np.complex64]:
    noise = complex_noise(n, 1e-4, seed=seed)
    return (noise + complex_tone(n, 6000.0, amplitude)).astype(np.complex64)


def _psd(path: Path, start_s: float = 0.5, duration_s: float = 2.0) -> PsdEstimate:
    return estimate_psd(path, start_s=start_s, duration_s=duration_s, settings=WELCH)


def _compare(a: PsdEstimate, b: PsdEstimate) -> ComparisonResult:
    return compare_psds(a, b, center_frequency_hz=CENTER_HZ, band=BAND, peaks=PEAKS)


def test_identical_recordings_give_zero_difference(tmp_path: Path) -> None:
    path = write_iq_wav(tmp_path / "a.wav", _signal(TEST_FS * 3))
    est = _psd(path)
    result = _compare(est, est)
    assert np.all(result.difference_db == 0.0)
    m = result.metrics
    assert m.integrated_power_difference_db_control_minus_baseline == 0.0
    assert m.integrated_power_ratio_control_over_baseline == pytest.approx(1.0)
    assert m.spectral_difference.max_abs_db == 0.0
    assert m.spectral_difference.rms_db == 0.0
    assert all(p.control_minus_baseline_db == 0.0 for p in m.compared_peaks)


def test_same_samples_in_different_files_give_zero_difference(tmp_path: Path) -> None:
    x = _signal(TEST_FS * 3)
    a = write_iq_wav(tmp_path / "a.wav", x)
    b = write_iq_wav(tmp_path / "b.wav", x)
    result = _compare(_psd(a), _psd(b))
    assert result.metrics.spectral_difference.max_abs_db == 0.0


def test_doubling_amplitude_gives_six_db(tmp_path: Path) -> None:
    quiet = write_iq_wav(tmp_path / "q.wav", _signal(TEST_FS * 3, amplitude=0.05))
    loud_signal = (_signal(TEST_FS * 3, amplitude=0.05) * np.float32(2.0)).astype(np.complex64)
    loud = write_iq_wav(tmp_path / "l.wav", loud_signal)
    result = _compare(_psd(quiet), _psd(loud))
    m = result.metrics
    assert m.integrated_power_difference_db_control_minus_baseline == pytest.approx(6.02, abs=0.05)
    assert m.integrated_power_ratio_control_over_baseline == pytest.approx(4.0, rel=0.02)
    assert m.spectral_difference.mean_db == pytest.approx(6.02, abs=0.05)


def test_integrated_power_matches_known_tone_power(tmp_path: Path) -> None:
    amp = 0.1
    path = write_iq_wav(tmp_path / "t.wav", complex_tone(TEST_FS * 3, 6000.0, amp))
    result = _compare(_psd(path), _psd(path))
    # the band (+-15 kHz) contains the tone, so integrated power ~ amp^2 (quantisation aside)
    assert result.metrics.baseline.integrated_band_power_fs2 == pytest.approx(amp**2, rel=0.01)


def test_recordings_of_different_lengths_use_identical_windows(tmp_path: Path) -> None:
    short = write_iq_wav(tmp_path / "short.wav", _signal(TEST_FS * 3, seed=1))
    long = write_iq_wav(tmp_path / "long.wav", _signal(TEST_FS * 5, seed=2))
    a, b = _psd(short), _psd(long)
    assert a.n_samples == b.n_samples == 2 * TEST_FS
    assert a.n_segments == b.n_segments
    result = _compare(a, b)
    assert result.baseline_db.shape == result.control_db.shape
    assert np.isfinite(result.difference_db).all()


def test_peak_present_in_only_one_recording_is_flagged(tmp_path: Path) -> None:
    with_tone = write_iq_wav(tmp_path / "a.wav", _signal(TEST_FS * 3, amplitude=0.05))
    without = write_iq_wav(tmp_path / "b.wav", complex_noise(TEST_FS * 3, 1e-4, seed=3))
    result = _compare(_psd(without), _psd(with_tone))
    peaks = result.metrics.compared_peaks
    assert len(peaks) == 1
    peak = peaks[0]
    assert peak.frequency_mhz * 1e6 == pytest.approx(
        CENTER_HZ + 6000.0, abs=WELCH.nperseg / 10 + 50
    )
    assert peak.detected_in_control
    assert not peak.detected_in_baseline
    assert peak.control_minus_baseline_db > 20.0


def test_mismatched_grids_are_rejected(tmp_path: Path) -> None:
    path = write_iq_wav(tmp_path / "a.wav", _signal(TEST_FS * 3))
    est = _psd(path)
    other = replace(est, sample_rate_hz=est.sample_rate_hz * 2)
    with pytest.raises(ComparisonError, match="Sample rates"):
        _compare(est, other)
    smaller = replace(
        est, nperseg=512, psd=est.psd[:512], freqs_offset_hz=est.freqs_offset_hz[:512]
    )
    with pytest.raises(ComparisonError, match="FFT sizes"):
        _compare(est, smaller)


def test_band_outside_valid_bins_is_rejected(tmp_path: Path) -> None:
    path = write_iq_wav(tmp_path / "a.wav", _signal(TEST_FS * 3))
    est = _psd(path)
    bad = BandConfig(
        low_mhz=120.0,
        high_mhz=121.0,
        dc_exclusion_half_width_hz=200.0,
        usable_half_bandwidth_hz=20_000.0,
    )
    with pytest.raises(ComparisonError, match="No valid frequency bins"):
        compare_psds(est, est, center_frequency_hz=CENTER_HZ, band=bad, peaks=PEAKS)
