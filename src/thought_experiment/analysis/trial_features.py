"""Per-window spectral features for Experiment 002 (a small, predefined set).

Every window is analysed with the *same* fixed Welch settings and the same band and exclusion
rules (DC spike region and bandwidth edges are excluded and reported by ``build_masks``). All
features are **relative**: power is in dB re 1 FS^2 (ADC full scale), not calibrated dBm.

The feature set is fixed in advance and deliberately avoids any search over frequencies:

``band_power_db``                 integrated PSD over the valid band, dB re 1 FS^2
``noise_floor_db``                median PSD over the valid band, dB re 1 FS^2/Hz
``spectral_centroid_khz``         PSD-weighted mean baseband offset (two-sided), kHz
``negative_side_power_fraction``  share of band power at negative offsets (below the centre)
``block_power_std_db``            sample std of band power over 1 s blocks, dB (within-window
                                  variability)
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from thought_experiment.alignment import SampleWindow
from thought_experiment.analysis.spectrum import (
    SpectrumError,
    block_band_powers,
    build_masks,
    estimate_psd,
    integrate_band_power,
    noise_floor_db,
    to_db,
)
from thought_experiment.config import BandConfig, WelchConfig
from thought_experiment.models import PsdEstimate

FEATURE_NAMES: tuple[str, ...] = (
    "band_power_db",
    "noise_floor_db",
    "spectral_centroid_khz",
    "negative_side_power_fraction",
    "block_power_std_db",
)
FEATURE_WELCH = WelchConfig()  # nperseg 8192, 50 % overlap, Hann, no detrend, 1 s blocks
FEATURE_BAND = BandConfig()  # 149-151 MHz, DC +/-5 kHz and edges beyond +/-1 MHz excluded
CLIPPING_FLAG_FRACTION = 1e-3
DC_OFFSET_FLAG_FS = 0.05


class FeatureError(ValueError):
    """Features cannot be computed from the supplied window."""


class QualityFlag(StrEnum):
    CLIPPING = "clipping"
    LARGE_DC_OFFSET = "large_dc_offset"


@dataclass(frozen=True)
class TrialFeatures:
    band_power_db: float
    noise_floor_db: float
    spectral_centroid_khz: float
    negative_side_power_fraction: float
    block_power_std_db: float

    def values(self) -> tuple[float, ...]:
        """Feature values in ``FEATURE_NAMES`` order."""
        return (
            self.band_power_db,
            self.noise_floor_db,
            self.spectral_centroid_khz,
            self.negative_side_power_fraction,
            self.block_power_std_db,
        )

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "TrialFeatures":
        if len(values) != len(FEATURE_NAMES):
            raise FeatureError(f"Expected {len(FEATURE_NAMES)} feature values, got {len(values)}.")
        return cls(*values)


@dataclass(frozen=True)
class TrialMeasurement:
    """Features and quality indicators of one analysis window (still carries its label)."""

    window: SampleWindow
    window_start_s: float
    window_duration_s: float
    features: TrialFeatures
    n_segments: int
    dc_offset_fs: float
    clipping_fraction: float
    flags: tuple[QualityFlag, ...]


def compute_features(
    estimate: PsdEstimate, center_frequency_hz: float, band: BandConfig = FEATURE_BAND
) -> TrialFeatures:
    """Features from a two-sided PSD (positive and negative baseband offsets kept apart)."""
    masks = build_masks(estimate.freqs_offset_hz, center_frequency_hz, band)
    if not masks.band.any():
        raise FeatureError("No PSD bins remain inside the analysis band after exclusions.")
    freqs, psd = estimate.freqs_offset_hz, estimate.psd
    total = float(np.sum(psd[masks.band]))
    if not total > 0:
        raise FeatureError("Band power is zero; the window holds no signal at all.")
    block_db = to_db(block_band_powers(estimate, masks.band))
    if block_db.size < 2:
        raise FeatureError("Fewer than two 1 s blocks in the window; it is too short.")
    return TrialFeatures(
        band_power_db=float(to_db(np.asarray([integrate_band_power(freqs, psd, masks.band)]))[0]),
        noise_floor_db=noise_floor_db(to_db(psd), masks.band),
        spectral_centroid_khz=float(np.sum(freqs[masks.band] * psd[masks.band]) / total) / 1e3,
        negative_side_power_fraction=float(np.sum(psd[masks.band & (freqs < 0)]) / total),
        block_power_std_db=float(np.std(block_db, ddof=1)),
    )


def _flags(clipping_fraction: float, dc_offset_fs: float) -> tuple[QualityFlag, ...]:
    flags: list[QualityFlag] = []
    if clipping_fraction > CLIPPING_FLAG_FRACTION:
        flags.append(QualityFlag.CLIPPING)
    if dc_offset_fs > DC_OFFSET_FLAG_FS:
        flags.append(QualityFlag.LARGE_DC_OFFSET)
    return tuple(flags)


def extract_measurements(
    path: Path,
    windows: list[SampleWindow],
    *,
    sample_rate_hz: int,
    center_frequency_hz: float,
    welch: WelchConfig = FEATURE_WELCH,
    band: BandConfig = FEATURE_BAND,
) -> list[TrialMeasurement]:
    """Features for every *usable* window; unusable windows are skipped (never guessed)."""
    measurements: list[TrialMeasurement] = []
    for window in windows:
        if not window.usable:
            continue
        start_s = window.start_sample / sample_rate_hz
        duration_s = window.n_samples / sample_rate_hz
        try:
            estimate = estimate_psd(path, start_s=start_s, duration_s=duration_s, settings=welch)
        except SpectrumError as exc:
            raise FeatureError(f"Window {window.interval_index}: {exc}") from exc
        dc = math.hypot(estimate.dc_offset_i_fs, estimate.dc_offset_q_fs)
        measurements.append(
            TrialMeasurement(
                window=window,
                window_start_s=start_s,
                window_duration_s=duration_s,
                features=compute_features(estimate, center_frequency_hz, band),
                n_segments=estimate.n_segments,
                dc_offset_fs=dc,
                clipping_fraction=estimate.clipping_fraction,
                flags=_flags(estimate.clipping_fraction, dc),
            )
        )
    return measurements
