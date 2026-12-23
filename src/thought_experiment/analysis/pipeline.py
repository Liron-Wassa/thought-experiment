"""End-to-end orchestration: read -> PSD -> compare -> summary -> figures and JSON."""

from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from thought_experiment.analysis.comparison import ComparisonResult, compare_psds
from thought_experiment.analysis.plotting import plot_spectrum_comparison, plot_spectrum_difference
from thought_experiment.analysis.spectrum import estimate_psd
from thought_experiment.config import ExperimentConfig, RecordingSpec
from thought_experiment.io.iq_reader import IqRecordingInfo, read_info
from thought_experiment.io.summary_writer import write_json
from thought_experiment.models import (
    SCHEMA_VERSION,
    AnalysisSummary,
    ComparisonMetrics,
    DerivedSpectralSettings,
    ExcludedRange,
    ExclusionReason,
    PsdEstimate,
    RecordingSummary,
    UserSuppliedFloat,
)

UNITS_NOTE = (
    "All power values are RELATIVE to ADC full scale (FS): PSD in FS^2/Hz (dB re 1 FS^2/Hz), "
    "integrated power in FS^2 (dB re 1 FS^2). The receiver is not calibrated, so none of these "
    "are absolute powers (not dBm). 'control_minus_baseline' differences are dB ratios of two "
    "relative estimates."
)

LIMITATIONS: tuple[str, ...] = (
    "The two recordings were captured sequentially, not simultaneously; any difference may "
    "reflect environmental or receiver changes over time.",
    "RF interference (including the operating Wi-Fi router and other transmitters) varies over "
    "time and was not controlled.",
    "A person near the antenna can change antenna reception by reflection, absorption and "
    "detuning, independent of any hypothetical signal from the person.",
    "The RTL-SDR is not a validated detector of any hypothetical thought-related signal.",
    "Differences between recordings do not demonstrate thought transmission or brain activity; "
    "no such conclusion is supported by this analysis.",
    "There is a single baseline/control pair with no repetition, randomisation, blinding or "
    "sham condition; the difference spectrum is descriptive and establishes no statistical "
    "significance.",
    "Receiver gain and centre frequency are user-supplied metadata, not verified from the files.",
    "Values are relative (ADC full scale) and uncalibrated; they are not absolute dBm.",
)

_CLIPPING_WARN_FRACTION = 1e-4
_DC_OFFSET_WARN_FS = 0.01
_SPIKE_WARN_DB = 10.0


@dataclass(frozen=True)
class AnalysisOutput:
    summary: AnalysisSummary
    comparison: ComparisonResult


@dataclass(frozen=True)
class OutputPaths:
    comparison_figure: Path
    difference_figure: Path
    summary_json: Path


def _tool_version() -> str:
    try:
        return version("thought-experiment")
    except PackageNotFoundError:
        return "unknown"


def _summarize_recording(
    spec: RecordingSpec,
    info: IqRecordingInfo,
    estimate: PsdEstimate,
    config: ExperimentConfig,
) -> RecordingSummary:
    return RecordingSummary(
        label=spec.label,
        condition=spec.condition,
        file_name=spec.path.name,
        file_path=str(spec.path),
        sha256=spec.sha256,
        sample_rate_hz=float(info.sample_rate_hz),
        file_duration_s=info.duration_s,
        analysis_start_s=config.window.skip_seconds,
        analysis_end_s=config.window.skip_seconds + config.window.duration_seconds,
        analysis_duration_s=config.window.duration_seconds,
        n_samples_analyzed=estimate.n_samples,
        n_welch_segments=estimate.n_segments,
        center_frequency_hz=config.center_frequency_hz,
        receiver_gain_db=UserSuppliedFloat(value=spec.receiver_gain_db),
        dc_offset_i_fs=estimate.dc_offset_i_fs,
        dc_offset_q_fs=estimate.dc_offset_q_fs,
        mean_power_fs2=estimate.mean_power_fs2,
        clipping_fraction=estimate.clipping_fraction,
    )


def _excluded_ranges(result: ComparisonResult, config: ExperimentConfig) -> list[ExcludedRange]:
    masks = result.masks
    band = config.band
    specs = (
        (
            ExclusionReason.DC_ARTIFACT,
            masks.dc,
            f"|offset| <= {band.dc_exclusion_half_width_hz:g} Hz around the tuned centre: "
            "RTL-SDR DC spike / local-oscillator leakage and DC offset.",
        ),
        (
            ExclusionReason.LOWER_EDGE,
            masks.lower_edge,
            f"offset < -{band.usable_half_bandwidth_hz:g} Hz: anti-alias filter roll-off and "
            "aliasing near the edge of the sampled bandwidth.",
        ),
        (
            ExclusionReason.UPPER_EDGE,
            masks.upper_edge,
            f"offset > +{band.usable_half_bandwidth_hz:g} Hz: anti-alias filter roll-off and "
            "aliasing near the edge of the sampled bandwidth.",
        ),
    )
    ranges: list[ExcludedRange] = []
    for reason, mask, explanation in specs:
        if not mask.any():
            continue
        offsets = result.freqs_offset_hz[mask]
        ranges.append(
            ExcludedRange(
                reason=reason,
                low_mhz=(config.center_frequency_hz + float(offsets[0])) / 1e6,
                high_mhz=(config.center_frequency_hz + float(offsets[-1])) / 1e6,
                n_bins=int(np.count_nonzero(mask)),
                explanation=explanation,
            )
        )
    return ranges


def _warnings(recordings: list[RecordingSummary], metrics: ComparisonMetrics) -> list[str]:
    notes: list[str] = []
    for rec, spec_metrics in zip(recordings, (metrics.baseline, metrics.control), strict=True):
        name = rec.label
        if rec.clipping_fraction > _CLIPPING_WARN_FRACTION:
            notes.append(
                f"{name}: {rec.clipping_fraction:.3%} of samples are at the ADC rail "
                "(possible overload; spectrum may contain intermodulation products)."
            )
        offset = float(np.hypot(rec.dc_offset_i_fs, rec.dc_offset_q_fs))
        if offset > _DC_OFFSET_WARN_FS:
            notes.append(f"{name}: large DC offset ({offset:.4f} FS).")
        spike = spec_metrics.dc_region_peak_above_noise_floor_db
        if spike is not None and spike > _SPIKE_WARN_DB:
            notes.append(
                f"{name}: the DC region reaches {spike:.1f} dB above the noise floor; it is "
                "excluded from all metrics."
            )
        edge = spec_metrics.edge_regions_peak_above_noise_floor_db
        if edge is not None and edge > _SPIKE_WARN_DB:
            notes.append(
                f"{name}: band-edge regions reach {edge:.1f} dB above the noise floor; they "
                "are excluded from all metrics."
            )
    a, b = recordings
    if a.receiver_gain_db.value != b.receiver_gain_db.value or a.receiver_gain_db.value is None:
        notes.append(
            "Receiver gain is unknown or differs between recordings (user-supplied metadata)."
        )
    if abs(a.file_duration_s - b.file_duration_s) > 1e-6:
        notes.append(
            f"File lengths differ ({a.file_duration_s:.2f} s vs {b.file_duration_s:.2f} s); "
            "identical analysis windows were used, so averaging depth is identical."
        )
    diff = metrics.integrated_power_difference_db_control_minus_baseline
    blocks = (metrics.baseline.band_power_over_blocks, metrics.control.band_power_over_blocks)
    if any(abs(diff) <= blk.max_db - blk.min_db for blk in blocks):
        notes.append(
            f"The integrated-power difference ({diff:+.2f} dB) is not larger than the spread of "
            "block-level band power inside at least one single recording "
            f"({blocks[0].max_db - blocks[0].min_db:.2f} dB baseline, "
            f"{blocks[1].max_db - blocks[1].min_db:.2f} dB control)."
        )
    return notes


def run_analysis(config: ExperimentConfig) -> AnalysisOutput:
    """Run the full baseline-vs-control analysis for ``config``."""
    infos = (read_info(config.baseline.path), read_info(config.control.path))
    estimates = tuple(
        estimate_psd(
            spec.path,
            start_s=config.window.skip_seconds,
            duration_s=config.window.duration_seconds,
            settings=config.welch,
        )
        for spec in (config.baseline, config.control)
    )
    baseline_est, control_est = estimates
    comparison = compare_psds(
        baseline_est,
        control_est,
        center_frequency_hz=config.center_frequency_hz,
        band=config.band,
        peaks=config.peaks,
    )
    recordings = [
        _summarize_recording(spec, info, est, config)
        for spec, info, est in zip((config.baseline, config.control), infos, estimates, strict=True)
    ]
    summary = AnalysisSummary(
        schema_version=SCHEMA_VERSION,
        tool_version=_tool_version(),
        experiment_id=config.experiment_id,
        generated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        units_note=UNITS_NOTE,
        recordings=recordings,
        parameters=config,
        derived=DerivedSpectralSettings(
            bin_width_hz=baseline_est.bin_width_hz,
            window_enbw_hz=baseline_est.enbw_hz,
            n_bins=int(baseline_est.psd.size),
        ),
        excluded_ranges=_excluded_ranges(comparison, config),
        metrics=comparison.metrics,
        limitations=list(LIMITATIONS),
        warnings=_warnings(recordings, comparison.metrics),
    )
    return AnalysisOutput(summary=summary, comparison=comparison)


def write_outputs(output: AnalysisOutput, config: ExperimentConfig) -> OutputPaths:
    """Write the two figures and the JSON summary under ``config.output_dir``."""
    paths = OutputPaths(
        comparison_figure=config.output_dir / "figures" / "spectrum_comparison.png",
        difference_figure=config.output_dir / "figures" / "spectrum_difference.png",
        summary_json=config.output_dir / "analysis_summary.json",
    )
    plot_spectrum_comparison(output.comparison, config, paths.comparison_figure)
    plot_spectrum_difference(output.comparison, config, paths.difference_figure)
    write_json(output.summary, paths.summary_json)
    return paths
