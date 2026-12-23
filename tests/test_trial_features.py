"""Two-sided PSD features and trial extraction from synthetic IQ."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.sim import EXPERIMENT, completed_session, write_session_recording
from tests.synthetic import TEST_FS, complex_noise, complex_tone
from thought_experiment.alignment import SampleWindow, plan_windows
from thought_experiment.analysis.spectrum import WelchAccumulator
from thought_experiment.analysis.trial_features import (
    FEATURE_NAMES,
    FEATURE_WELCH,
    FeatureError,
    QualityFlag,
    TrialFeatures,
    TrialMeasurement,
    compute_features,
    extract_measurements,
)
from thought_experiment.models import PsdEstimate
from thought_experiment.schedule import IntervalKind, Task

CENTER_HZ = 150e6
SECONDS = 6


def _estimate(iq: NDArray[np.complex64]) -> PsdEstimate:
    accumulator = WelchAccumulator(float(TEST_FS), FEATURE_WELCH)
    accumulator.update(iq)
    return accumulator.finalize()


def _tone_plus_noise(freq_hz: float) -> NDArray[np.complex64]:
    n = SECONDS * TEST_FS
    iq = complex_noise(n, 1e-4) + complex_tone(n, freq_hz, 0.05)
    return iq.astype(np.complex64)


def test_positive_and_negative_offsets_are_kept_apart() -> None:
    above = compute_features(_estimate(_tone_plus_noise(+8_000.0)), CENTER_HZ)
    below = compute_features(_estimate(_tone_plus_noise(-8_000.0)), CENTER_HZ)
    assert above.negative_side_power_fraction < 0.02
    assert below.negative_side_power_fraction > 0.98
    assert above.spectral_centroid_khz == pytest.approx(+8.0, abs=0.6)
    assert below.spectral_centroid_khz == pytest.approx(-8.0, abs=0.6)
    # a tone of amplitude 0.05 carries 2.5e-3 FS^2, plus ~1e-4 of noise in the band
    expected_db = 10 * np.log10(0.05**2 + 1e-4)
    assert above.band_power_db == pytest.approx(expected_db, abs=0.5)
    assert below.band_power_db == pytest.approx(above.band_power_db, abs=0.2)  # symmetric power


def test_features_are_in_the_documented_order_and_round_trip() -> None:
    features = compute_features(_estimate(_tone_plus_noise(5_000.0)), CENTER_HZ)
    assert tuple(f.name for f in dataclasses.fields(features)) == FEATURE_NAMES
    assert TrialFeatures.from_values(features.values()) == features
    with pytest.raises(FeatureError, match="Expected 5"):
        TrialFeatures.from_values((1.0, 2.0))


def test_dc_spike_region_is_excluded_from_features() -> None:
    clean = _tone_plus_noise(8_000.0)
    with_dc = (clean + np.complex64(0.2 + 0.1j)).astype(np.complex64)
    a = compute_features(_estimate(clean), CENTER_HZ)
    b = compute_features(_estimate(with_dc), CENTER_HZ)
    assert b.band_power_db == pytest.approx(a.band_power_db, abs=0.05)
    assert b.negative_side_power_fraction == pytest.approx(a.negative_side_power_fraction, abs=0.01)


def test_empty_or_too_short_windows_are_rejected() -> None:
    silence = np.zeros(SECONDS * TEST_FS, dtype=np.complex64)
    with pytest.raises(FeatureError, match="zero"):
        compute_features(_estimate(silence), CENTER_HZ)
    short = _tone_plus_noise(8_000.0)[: int(1.2 * TEST_FS)]
    with pytest.raises(FeatureError, match="two 1 s blocks"):
        compute_features(_estimate(short), CENTER_HZ)


def test_trials_are_extracted_from_the_right_samples(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    path = write_session_recording(tmp_path / "raw" / EXPERIMENT / "incoming", bundle)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=0.5)
    measurements = extract_measurements(
        path, windows, sample_rate_hz=TEST_FS, center_frequency_hz=CENTER_HZ
    )
    assert [m.window.trial_id for m in measurements] == ["T01", "T02", "T03", "T04"]
    assert all(m.window.kind is IntervalKind.TASK for m in measurements)  # short rests skipped
    for m in measurements:
        assert m.window_duration_s == pytest.approx(2.5)
        assert m.n_segments > 10
        assert m.flags == ()
        if m.window.task is Task.A:
            assert m.features.negative_side_power_fraction < 0.05
            assert m.features.spectral_centroid_khz > 7.0
        else:
            assert m.features.negative_side_power_fraction > 0.95
            assert m.features.spectral_centroid_khz < -7.0


def test_transition_samples_never_enter_a_window(tmp_path: Path) -> None:
    bundle = completed_session(tmp_path)
    clean = write_session_recording(tmp_path / "a", bundle, name="clean.wav")
    burst = write_session_recording(tmp_path / "b", bundle, name="burst.wav", burst_in_guards=True)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=0.5)

    def extract(path: Path, wins: list[SampleWindow]) -> list[TrialMeasurement]:
        return extract_measurements(
            path, wins, sample_rate_hz=TEST_FS, center_frequency_hz=CENTER_HZ
        )

    ref = extract(clean, windows)
    guarded = extract(burst, windows)
    for a, b in zip(ref, guarded, strict=True):
        assert a.features == b.features  # bit-identical: the bursts sit entirely in the guards
    # control experiment: with (almost) no guard the same bursts do change the features
    naked = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=10**9, uncertainty_s=1e-6)
    unguarded = extract(burst, naked)
    base = extract(clean, naked)
    shift = abs(unguarded[0].features.band_power_db - base[0].features.band_power_db)
    assert shift > 1.0


def test_quality_flags_report_clipping_and_dc_offset(tmp_path: Path) -> None:
    from tests.synthetic import write_iq_wav

    bundle = completed_session(tmp_path)
    n = 12 * TEST_FS
    iq = (complex_noise(n, 1e-4) + np.complex64(0.2 + 0.2j)).astype(np.complex64)
    iq[::50] = np.complex64(1.0 + 1.0j)  # 2 % of samples at the ADC rail
    path = write_iq_wav(tmp_path / "flags.wav", iq)
    windows = plan_windows(bundle, sample_rate_hz=TEST_FS, n_samples=n, uncertainty_s=0.5)
    first = extract_measurements(
        path, windows[:1], sample_rate_hz=TEST_FS, center_frequency_hz=CENTER_HZ
    )[0]
    assert set(first.flags) == {QualityFlag.CLIPPING, QualityFlag.LARGE_DC_OFFSET}
