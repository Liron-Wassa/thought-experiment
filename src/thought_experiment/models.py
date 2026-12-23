"""Typed result models.

Units used throughout (all *relative*, because the receiver is not calibrated):

* amplitudes / sample values: fractions of ADC full scale (FS), i.e. int16 / 32768
* PSD: FS^2 / Hz (linear) or dB re 1 FS^2/Hz
* integrated power: FS^2 (linear) or dB re 1 FS^2
* spectral differences: dB (a ratio of two PSD estimates)

Nothing here is an absolute power such as dBm.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from thought_experiment.config import Condition, ExperimentConfig

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PsdEstimate:
    """Averaged two-sided Welch PSD of one recording window (in-memory, not serialised).

    ``freqs_offset_hz`` are baseband frequency offsets from the tuned centre frequency, already
    ``fftshift``-ed so they increase monotonically from -fs/2 to +fs/2 - df.
    ``psd`` is linear power spectral density in FS^2/Hz, averaged in linear units.
    """

    freqs_offset_hz: NDArray[np.float64]
    psd: NDArray[np.float64]
    block_psd: NDArray[np.float64]  # (n_blocks, n_bins) per-block averaged PSD, linear
    block_n_segments: NDArray[np.int64]
    block_seconds: float
    sample_rate_hz: float
    nperseg: int
    n_segments: int
    n_samples: int
    enbw_hz: float  # equivalent noise bandwidth of the window
    dc_offset_i_fs: float
    dc_offset_q_fs: float
    mean_power_fs2: float
    clipping_fraction: float

    @property
    def bin_width_hz(self) -> float:
        return self.sample_rate_hz / self.nperseg


@dataclass(frozen=True)
class UserSuppliedFloat:
    """A value typed in by the experimenter rather than measured or read from the file."""

    value: float | None
    provenance: str = "user-supplied metadata; not stored in the WAV file and not verified"


class ExclusionReason(StrEnum):
    DC_ARTIFACT = "receiver_dc_spike_region"
    LOWER_EDGE = "lower_bandwidth_edge"
    UPPER_EDGE = "upper_bandwidth_edge"


@dataclass(frozen=True)
class ExcludedRange:
    """A frequency range excluded from integrated power, difference metrics and peak search."""

    reason: ExclusionReason
    low_mhz: float
    high_mhz: float
    n_bins: int
    explanation: str


@dataclass(frozen=True)
class SpectralPeak:
    """A detected spectral peak; levels are dB re 1 FS^2/Hz (relative, uncalibrated)."""

    frequency_mhz: float
    offset_from_center_khz: float
    level_db: float
    height_above_noise_floor_db: float
    prominence_db: float


@dataclass(frozen=True)
class ComparedPeak:
    """A peak detected in at least one recording, with the PSD level read from both."""

    frequency_mhz: float
    baseline_level_db: float
    control_level_db: float
    control_minus_baseline_db: float
    detected_in_baseline: bool
    detected_in_control: bool


@dataclass(frozen=True)
class BlockPowerStats:
    """Spread of integrated band power over short consecutive blocks within one recording.

    This is a descriptive indication of how much the band power drifts *within* a single
    recording, i.e. without any change of experimental condition.
    """

    block_seconds: float
    n_blocks: int
    mean_db: float
    std_db: float | None
    min_db: float
    max_db: float


@dataclass(frozen=True)
class RecordingSpectrumMetrics:
    integrated_band_power_fs2: float
    integrated_band_power_db: float
    noise_floor_db: float
    dc_region_peak_above_noise_floor_db: float | None
    edge_regions_peak_above_noise_floor_db: float | None
    band_power_over_blocks: BlockPowerStats
    n_peaks_detected: int
    peaks: list[SpectralPeak]


@dataclass(frozen=True)
class BandDefinition:
    low_mhz: float
    high_mhz: float
    n_bins_integrated: int
    bin_width_hz: float
    effective_bandwidth_hz: float


@dataclass(frozen=True)
class SpectralDifferenceMetrics:
    """Per-bin dB difference (control - baseline) summarised over the integration band."""

    mean_db: float
    mean_abs_db: float
    rms_db: float
    max_abs_db: float
    frequency_of_max_abs_mhz: float


@dataclass(frozen=True)
class ComparisonMetrics:
    band: BandDefinition
    baseline: RecordingSpectrumMetrics
    control: RecordingSpectrumMetrics
    integrated_power_difference_db_control_minus_baseline: float
    integrated_power_ratio_control_over_baseline: float
    spectral_difference: SpectralDifferenceMetrics
    compared_peaks: list[ComparedPeak]


@dataclass(frozen=True)
class RecordingSummary:
    label: str
    condition: Condition
    file_name: str
    file_path: str
    sha256: str | None  # registry checksum; None for unregistered input files
    sample_rate_hz: float
    file_duration_s: float
    analysis_start_s: float
    analysis_end_s: float
    analysis_duration_s: float
    n_samples_analyzed: int
    n_welch_segments: int
    center_frequency_hz: float
    receiver_gain_db: UserSuppliedFloat
    dc_offset_i_fs: float
    dc_offset_q_fs: float
    mean_power_fs2: float
    clipping_fraction: float


@dataclass(frozen=True)
class DerivedSpectralSettings:
    """Quantities derived from the settings and the data, for reproducibility."""

    bin_width_hz: float
    window_enbw_hz: float
    n_bins: int


@dataclass(frozen=True)
class AnalysisSummary:
    """Top-level object serialised to ``analysis_summary.json``."""

    schema_version: int
    tool_version: str
    experiment_id: str | None
    generated_utc: str
    units_note: str
    recordings: list[RecordingSummary]
    parameters: ExperimentConfig
    derived: DerivedSpectralSettings
    excluded_ranges: list[ExcludedRange]
    metrics: ComparisonMetrics
    limitations: list[str]
    warnings: list[str]
