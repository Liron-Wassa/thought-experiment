"""Descriptive comparison of two PSD estimates (control minus baseline).

Nothing here is a statistical test. A difference spectrum between two sequential recordings
mixes any effect of the experimental condition with environmental drift, receiver drift,
interference changes and AGC/thermal effects.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from thought_experiment.analysis.spectrum import (
    FrequencyMasks,
    PeakDetection,
    bin_width_hz,
    block_band_powers,
    build_masks,
    detect_peaks,
    integrate_band_power,
    region_peak_above_floor_db,
    to_db,
)
from thought_experiment.config import BandConfig, PeakConfig
from thought_experiment.models import (
    BandDefinition,
    BlockPowerStats,
    ComparedPeak,
    ComparisonMetrics,
    PsdEstimate,
    RecordingSpectrumMetrics,
    SpectralDifferenceMetrics,
    SpectralPeak,
)


class ComparisonError(ValueError):
    """Raised when two PSD estimates cannot be compared."""


@dataclass(frozen=True)
class ComparisonResult:
    """Arrays needed for plotting plus the serialisable metrics."""

    freqs_offset_hz: NDArray[np.float64]
    baseline_db: NDArray[np.float64]
    control_db: NDArray[np.float64]
    difference_db: NDArray[np.float64]  # control - baseline, every bin (incl. excluded ones)
    masks: FrequencyMasks
    baseline_block_power_db: NDArray[np.float64]
    control_block_power_db: NDArray[np.float64]
    metrics: ComparisonMetrics


def _check_same_grid(a: PsdEstimate, b: PsdEstimate) -> None:
    if a.sample_rate_hz != b.sample_rate_hz:
        raise ComparisonError(
            f"Sample rates differ ({a.sample_rate_hz} vs {b.sample_rate_hz} Hz); "
            "the PSDs are on different frequency grids."
        )
    if a.nperseg != b.nperseg or a.psd.shape != b.psd.shape:
        raise ComparisonError("PSD estimates use different FFT sizes.")
    if not np.allclose(a.freqs_offset_hz, b.freqs_offset_hz):
        raise ComparisonError("PSD frequency grids differ.")


def _block_stats(block_power_fs2: NDArray[np.float64], block_seconds: float) -> BlockPowerStats:
    db = to_db(block_power_fs2)
    return BlockPowerStats(
        block_seconds=block_seconds,
        n_blocks=int(db.size),
        mean_db=float(np.mean(db)),
        std_db=float(np.std(db, ddof=1)) if db.size >= 2 else None,
        min_db=float(np.min(db)),
        max_db=float(np.max(db)),
    )


def _recording_metrics(
    estimate: PsdEstimate,
    psd_db: NDArray[np.float64],
    masks: FrequencyMasks,
    detection: PeakDetection,
) -> tuple[RecordingSpectrumMetrics, NDArray[np.float64]]:
    band_power = integrate_band_power(estimate.freqs_offset_hz, estimate.psd, masks.band)
    blocks = block_band_powers(estimate, masks.band)
    floor = detection.noise_floor_db
    edges = masks.lower_edge | masks.upper_edge
    metrics = RecordingSpectrumMetrics(
        integrated_band_power_fs2=band_power,
        integrated_band_power_db=float(to_db(np.asarray([band_power]))[0]),
        noise_floor_db=floor,
        dc_region_peak_above_noise_floor_db=region_peak_above_floor_db(psd_db, masks.dc, floor),
        edge_regions_peak_above_noise_floor_db=region_peak_above_floor_db(psd_db, edges, floor),
        band_power_over_blocks=_block_stats(blocks, estimate.block_seconds),
        n_peaks_detected=detection.n_detected,
        peaks=detection.peaks,
    )
    return metrics, to_db(blocks)


def _level_near(psd_db: NDArray[np.float64], index: int) -> float:
    lo, hi = max(0, index - 1), min(psd_db.size, index + 2)
    return float(np.max(psd_db[lo:hi]))


def _merge_peaks(
    freqs_offset_hz: NDArray[np.float64],
    center_frequency_hz: float,
    baseline_db: NDArray[np.float64],
    control_db: NDArray[np.float64],
    baseline_peaks: list[SpectralPeak],
    control_peaks: list[SpectralPeak],
    tolerance_hz: float,
) -> list[ComparedPeak]:
    """Union of the two peak lists, merging peaks closer than ``tolerance_hz``."""
    tagged = [(p, True, False) for p in baseline_peaks] + [(p, False, True) for p in control_peaks]
    tagged.sort(key=lambda item: item[0].frequency_mhz)
    groups: list[list[tuple[SpectralPeak, bool, bool]]] = []
    for item in tagged:
        if (
            groups
            and (item[0].frequency_mhz - groups[-1][-1][0].frequency_mhz) * 1e6 <= tolerance_hz
        ):
            groups[-1].append(item)
        else:
            groups.append([item])
    result: list[ComparedPeak] = []
    for group in groups:
        strongest = max((g[0] for g in group), key=lambda p: p.level_db)
        offset = strongest.frequency_mhz * 1e6 - center_frequency_hz
        index = int(np.argmin(np.abs(freqs_offset_hz - offset)))
        base_level = _level_near(baseline_db, index)
        ctrl_level = _level_near(control_db, index)
        result.append(
            ComparedPeak(
                frequency_mhz=strongest.frequency_mhz,
                baseline_level_db=base_level,
                control_level_db=ctrl_level,
                control_minus_baseline_db=ctrl_level - base_level,
                detected_in_baseline=any(g[1] for g in group),
                detected_in_control=any(g[2] for g in group),
            )
        )
    return result


def compare_psds(
    baseline: PsdEstimate,
    control: PsdEstimate,
    *,
    center_frequency_hz: float,
    band: BandConfig,
    peaks: PeakConfig,
) -> ComparisonResult:
    """Compare two PSD estimates that were computed with identical settings."""
    _check_same_grid(baseline, control)
    freqs = baseline.freqs_offset_hz
    masks = build_masks(freqs, center_frequency_hz, band)
    if not masks.band.any():
        raise ComparisonError(
            f"No valid frequency bins fall inside {band.low_mhz}-{band.high_mhz} MHz "
            f"(centre {center_frequency_hz / 1e6} MHz, usable half-bandwidth "
            f"{band.usable_half_bandwidth_hz} Hz)."
        )

    baseline_db = to_db(baseline.psd)
    control_db = to_db(control.psd)
    difference_db = control_db - baseline_db

    base_detection = detect_peaks(freqs, baseline_db, masks.valid, center_frequency_hz, peaks)
    ctrl_detection = detect_peaks(freqs, control_db, masks.valid, center_frequency_hz, peaks)
    base_metrics, base_blocks_db = _recording_metrics(baseline, baseline_db, masks, base_detection)
    ctrl_metrics, ctrl_blocks_db = _recording_metrics(control, control_db, masks, ctrl_detection)

    band_diff = difference_db[masks.band]
    worst = int(np.argmax(np.abs(band_diff)))
    worst_offset = float(freqs[masks.band][worst])
    spectral = SpectralDifferenceMetrics(
        mean_db=float(np.mean(band_diff)),
        mean_abs_db=float(np.mean(np.abs(band_diff))),
        rms_db=float(np.sqrt(np.mean(band_diff**2))),
        max_abs_db=float(np.abs(band_diff[worst])),
        frequency_of_max_abs_mhz=(center_frequency_hz + worst_offset) / 1e6,
    )

    n_bins = int(np.count_nonzero(masks.band))
    df = bin_width_hz(freqs)
    ratio = ctrl_metrics.integrated_band_power_fs2 / max(
        base_metrics.integrated_band_power_fs2, 1e-300
    )
    metrics = ComparisonMetrics(
        band=BandDefinition(
            low_mhz=band.low_mhz,
            high_mhz=band.high_mhz,
            n_bins_integrated=n_bins,
            bin_width_hz=df,
            effective_bandwidth_hz=n_bins * df,
        ),
        baseline=base_metrics,
        control=ctrl_metrics,
        integrated_power_difference_db_control_minus_baseline=(
            ctrl_metrics.integrated_band_power_db - base_metrics.integrated_band_power_db
        ),
        integrated_power_ratio_control_over_baseline=ratio,
        spectral_difference=spectral,
        compared_peaks=_merge_peaks(
            freqs,
            center_frequency_hz,
            baseline_db,
            control_db,
            base_detection.peaks,
            ctrl_detection.peaks,
            peaks.merge_tolerance_hz,
        ),
    )
    return ComparisonResult(
        freqs_offset_hz=freqs,
        baseline_db=baseline_db,
        control_db=control_db,
        difference_db=difference_db,
        masks=masks,
        baseline_block_power_db=base_blocks_db,
        control_block_power_db=ctrl_blocks_db,
        metrics=metrics,
    )
