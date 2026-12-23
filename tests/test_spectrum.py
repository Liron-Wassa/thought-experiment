from pathlib import Path

import numpy as np
import pytest
import scipy.signal
from numpy.typing import NDArray

from tests.synthetic import TEST_FS, complex_noise, complex_tone, write_iq_wav
from thought_experiment.analysis.spectrum import (
    SpectrumError,
    WelchAccumulator,
    block_band_powers,
    build_masks,
    detect_peaks,
    estimate_psd,
    integrate_band_power,
    noise_floor_db,
    to_db,
)
from thought_experiment.config import BandConfig, Detrend, PeakConfig, WelchConfig
from thought_experiment.models import PsdEstimate

NPERSEG = 1024
SETTINGS = WelchConfig(nperseg=NPERSEG, chunk_seconds=0.1, block_seconds=0.5)
DF = TEST_FS / NPERSEG


def _psd_of(
    x: NDArray[np.complex64], chunk: int = 5000, settings: WelchConfig = SETTINGS
) -> PsdEstimate:
    acc = WelchAccumulator(float(TEST_FS), settings)
    for start in range(0, x.size, chunk):
        acc.update(x[start : start + chunk])
    return acc.finalize()


def test_tone_is_detected_at_known_positive_frequency() -> None:
    f0 = 100 * DF  # exactly on a bin centre: 4687.5 Hz
    est = _psd_of(complex_tone(TEST_FS * 2, f0, 0.5))
    assert est.freqs_offset_hz[int(np.argmax(est.psd))] == pytest.approx(f0)


def test_two_sided_frequency_mapping_distinguishes_negative_frequencies() -> None:
    f0 = -200 * DF
    est = _psd_of(complex_tone(TEST_FS * 2, f0, 0.5))
    peak = est.freqs_offset_hz[int(np.argmax(est.psd))]
    assert peak == pytest.approx(f0)
    assert peak < 0  # a real-signal (one-sided) analysis could not tell +f from -f


def test_frequency_axis_is_shifted_and_monotonic() -> None:
    est = _psd_of(complex_noise(TEST_FS, 1.0))
    f = est.freqs_offset_hz
    assert f[0] == pytest.approx(-TEST_FS / 2)
    assert f[-1] == pytest.approx(TEST_FS / 2 - DF)
    assert np.all(np.diff(f) > 0)
    assert f[NPERSEG // 2] == 0.0  # DC sits in the middle after fftshift


def test_matches_scipy_welch_across_odd_chunk_boundaries() -> None:
    x = complex_noise(TEST_FS, 0.3) + complex_tone(TEST_FS, 3000.0, 0.2)
    est = _psd_of(x, chunk=777)
    f, p = scipy.signal.welch(
        x,
        fs=TEST_FS,
        window="hann",
        nperseg=NPERSEG,
        noverlap=NPERSEG // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    np.testing.assert_allclose(est.freqs_offset_hz, np.fft.fftshift(f))
    np.testing.assert_allclose(est.psd, np.fft.fftshift(p), rtol=1e-5)


def test_result_is_independent_of_chunk_size() -> None:
    x = complex_noise(TEST_FS, 1.0)
    a = _psd_of(x, chunk=333)
    b = _psd_of(x, chunk=x.size)
    assert a.n_segments == b.n_segments
    np.testing.assert_allclose(a.psd, b.psd, rtol=1e-9)


def test_white_noise_psd_scaling() -> None:
    sigma2 = 2.5
    est = _psd_of(complex_noise(TEST_FS * 4, sigma2))
    # complex white noise of power sigma2 has a flat two-sided PSD of sigma2 / fs
    assert float(np.mean(est.psd)) == pytest.approx(sigma2 / TEST_FS, rel=0.02)
    # integrating the PSD over all bins recovers the mean power (Parseval)
    total = integrate_band_power(est.freqs_offset_hz, est.psd, np.ones(est.psd.size, dtype=bool))
    assert total == pytest.approx(sigma2, rel=0.03)
    assert est.mean_power_fs2 == pytest.approx(sigma2, rel=0.02)


def test_tone_integrated_power_equals_amplitude_squared() -> None:
    amplitude = 0.5
    est = _psd_of(complex_tone(TEST_FS * 2, 37.3 * DF, amplitude))  # off-bin on purpose
    everything = np.ones(est.psd.size, dtype=bool)
    assert integrate_band_power(est.freqs_offset_hz, est.psd, everything) == pytest.approx(
        amplitude**2, rel=1e-4
    )


def test_integration_over_partial_band_is_sum_times_bin_width() -> None:
    freqs = np.arange(-4, 4, dtype=np.float64) * 10.0  # df = 10 Hz
    psd = np.arange(1, 9, dtype=np.float64)
    mask = (freqs >= -10.0) & (freqs <= 10.0)  # 3 bins: values 4, 5, 6
    assert integrate_band_power(freqs, psd, mask) == pytest.approx((4 + 5 + 6) * 10.0)


def test_averaging_happens_in_linear_units_then_converts_to_db() -> None:
    # One second of power 1 followed by one second of power 100 (a 20 dB step).
    x = np.concatenate([complex_noise(TEST_FS, 1.0), complex_noise(TEST_FS, 100.0, seed=7)])
    est = _psd_of(x)
    level_db = float(10 * np.log10(np.mean(est.psd)))
    linear_mean_db = 10 * np.log10(50.5 / TEST_FS)  # mean of the two linear PSDs
    mean_of_db = 10 * np.log10(10.0 / TEST_FS)  # (0 dB + 20 dB) / 2: what log-averaging gives
    assert level_db == pytest.approx(linear_mean_db, abs=0.3)
    assert abs(level_db - mean_of_db) > 6.0


def test_dc_offset_is_measured_and_visible_without_detrending() -> None:
    x = (complex_noise(TEST_FS * 2, 0.01) + np.complex64(0.1 + 0.05j)).astype(np.complex64)
    est = _psd_of(x)
    assert est.dc_offset_i_fs == pytest.approx(0.1, abs=2e-3)
    assert est.dc_offset_q_fs == pytest.approx(0.05, abs=2e-3)
    assert int(np.argmax(est.psd)) == NPERSEG // 2
    detrended = _psd_of(
        x, settings=WelchConfig(nperseg=NPERSEG, detrend=Detrend.MEAN, block_seconds=0.5)
    )
    assert detrended.psd[NPERSEG // 2] < est.psd[NPERSEG // 2] / 100


def test_clipping_fraction() -> None:
    x = np.zeros(1000, dtype=np.complex64)
    x[:10] = np.complex64(-1.0 + 0j)  # I at the negative rail
    x[10:20] = np.complex64(0 + (32767 / 32768) * 1j)  # Q at the positive rail
    assert _psd_of(np.tile(x, 5)).clipping_fraction == pytest.approx(0.02)


def test_too_few_samples_raises() -> None:
    with pytest.raises(SpectrumError):
        _psd_of(complex_noise(NPERSEG - 1, 1.0))


def test_blocks_partition_the_segments() -> None:
    est = _psd_of(complex_noise(TEST_FS * 3, 1.0))  # block_seconds=0.5 -> ~6 blocks
    assert est.block_psd.shape[1] == NPERSEG
    assert int(est.block_n_segments.sum()) == est.n_segments
    assert est.block_psd.shape[0] in (6, 7)
    powers = block_band_powers(est, np.ones(NPERSEG, dtype=bool))
    assert powers.size <= est.block_psd.shape[0]
    assert np.all(powers > 0)


def test_masks_report_dc_and_edges() -> None:
    f = np.fft.fftshift(np.fft.fftfreq(NPERSEG, 1 / TEST_FS))
    band = BandConfig(
        low_mhz=99.99,
        high_mhz=100.01,
        dc_exclusion_half_width_hz=100.0,
        usable_half_bandwidth_hz=20_000.0,
    )
    masks = build_masks(np.asarray(f, dtype=np.float64), 100e6, band)
    assert masks.dc[NPERSEG // 2]
    assert masks.dc.sum() == 5
    assert masks.lower_edge[0]
    assert masks.upper_edge[-1]
    assert not (masks.valid & (masks.dc | masks.lower_edge | masks.upper_edge)).any()
    assert masks.band.sum() > 0
    assert not (masks.band & ~masks.valid).any()


def _detect(psd: NDArray[np.float64], config: PeakConfig) -> list[float]:
    f = np.fft.fftshift(np.fft.fftfreq(psd.size, 1 / TEST_FS))
    db = to_db(psd)
    valid = np.abs(f) > 200.0
    det = detect_peaks(np.asarray(f, dtype=np.float64), db, valid, 0.0, config)
    return [p.frequency_mhz * 1e6 for p in det.peaks]


def test_peak_detection_finds_synthetic_tone_and_honours_threshold() -> None:
    x = complex_noise(TEST_FS * 2, 1e-4) + complex_tone(TEST_FS * 2, 5000 * DF / 100, 0.05)
    est = _psd_of(x)
    f0 = 5000 * DF / 100
    found = _detect(
        est.psd, PeakConfig(threshold_db_above_noise_floor=15.0, min_prominence_db=10.0)
    )
    assert len(found) == 1
    assert found[0] == pytest.approx(f0, abs=DF)
    # an unreachable threshold reports nothing; the exclusion of a bin range hides nothing silently
    assert _detect(est.psd, PeakConfig(threshold_db_above_noise_floor=200.0)) == []


def test_peak_detection_ignores_pure_noise_at_default_thresholds() -> None:
    est = _psd_of(complex_noise(TEST_FS * 8, 1.0))
    assert _detect(est.psd, PeakConfig()) == []
    assert noise_floor_db(to_db(est.psd), np.ones(est.psd.size, dtype=bool)) == pytest.approx(
        10 * np.log10(1.0 / TEST_FS), abs=0.3
    )


def test_estimate_psd_from_file_matches_in_memory(tmp_path: Path) -> None:
    x = complex_noise(TEST_FS * 3, 0.01) + complex_tone(TEST_FS * 3, 2000.0, 0.1)
    path = write_iq_wav(tmp_path / "f.wav", x)
    est = estimate_psd(path, start_s=0.5, duration_s=2.0, settings=SETTINGS)
    assert est.n_samples == 2 * TEST_FS
    peak = est.freqs_offset_hz[int(np.argmax(est.psd))]
    assert peak == pytest.approx(2000.0, abs=DF)
    assert est.sample_rate_hz == TEST_FS
    assert est.n_segments == (2 * TEST_FS - NPERSEG) // (NPERSEG // 2) + 1
