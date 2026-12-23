"""Command-line interface: ``thought-experiment analyze``."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from thought_experiment.analysis.comparison import ComparisonError
from thought_experiment.analysis.pipeline import AnalysisOutput, run_analysis, write_outputs
from thought_experiment.analysis.spectrum import SpectrumError
from thought_experiment.config import ConfigError, ExperimentConfig, load_config
from thought_experiment.io.iq_reader import IqReaderError


@dataclass(frozen=True)
class AnalyzeArgs:
    config: Path | None
    baseline: Path | None
    control: Path | None
    gain_db: float | None
    center_frequency_hz: float | None
    skip_seconds: float | None
    duration_seconds: float | None
    output_dir: Path | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thought-experiment",
        description="Analyse RTL-SDR baseband (IQ) recordings. Descriptive RF measurement only.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser(
        "analyze",
        help="Compare a baseline and a control recording (defaults to the two known recordings).",
    )
    analyze.add_argument("--config", type=Path, help="TOML experiment file (see README).")
    analyze.add_argument("--baseline", type=Path, help="Baseline WAV (overrides config).")
    analyze.add_argument("--control", type=Path, help="Control WAV (overrides config).")
    analyze.add_argument(
        "--gain-db", type=float, help="User-supplied receiver gain (dB) recorded for both files."
    )
    analyze.add_argument("--center-frequency-hz", type=float, help="Tuned centre frequency (Hz).")
    analyze.add_argument("--skip-seconds", type=float, help="Seconds skipped at the start.")
    analyze.add_argument("--duration-seconds", type=float, help="Seconds analysed per recording.")
    analyze.add_argument("--output-dir", type=Path, help="Output directory (default: ./results).")
    return parser


def _parse(argv: Sequence[str] | None) -> AnalyzeArgs:
    ns = build_parser().parse_args(argv)
    return AnalyzeArgs(
        config=ns.config,
        baseline=ns.baseline,
        control=ns.control,
        gain_db=ns.gain_db,
        center_frequency_hz=ns.center_frequency_hz,
        skip_seconds=ns.skip_seconds,
        duration_seconds=ns.duration_seconds,
        output_dir=ns.output_dir,
    )


def resolve_config(args: AnalyzeArgs) -> ExperimentConfig:
    """Defaults -> TOML file -> CLI flags."""
    config = load_config(args.config) if args.config else ExperimentConfig()
    if args.baseline is not None:
        # The gain of the default file does not apply to a different file.
        config = replace(
            config, baseline=replace(config.baseline, path=args.baseline, receiver_gain_db=None)
        )
    if args.control is not None:
        config = replace(
            config, control=replace(config.control, path=args.control, receiver_gain_db=None)
        )
    if args.gain_db is not None:
        config = replace(
            config,
            baseline=replace(config.baseline, receiver_gain_db=args.gain_db),
            control=replace(config.control, receiver_gain_db=args.gain_db),
        )
    if args.center_frequency_hz is not None:
        config = replace(config, center_frequency_hz=args.center_frequency_hz)
    if args.skip_seconds is not None or args.duration_seconds is not None:
        window = replace(
            config.window,
            skip_seconds=(
                config.window.skip_seconds if args.skip_seconds is None else args.skip_seconds
            ),
            duration_seconds=(
                config.window.duration_seconds
                if args.duration_seconds is None
                else args.duration_seconds
            ),
        )
        config = replace(config, window=window)
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir)
    return config


def format_report(output: AnalysisOutput) -> str:
    """Human-readable console report (all numbers come from the analysis summary)."""
    s = output.summary
    m = s.metrics
    lines: list[str] = ["Recordings"]
    for rec in s.recordings:
        gain = rec.receiver_gain_db.value
        lines.append(
            f"  {rec.label}: {rec.file_name}\n"
            f"    fs={rec.sample_rate_hz:,.0f} Hz, file {rec.file_duration_s:.2f} s, analysed "
            f"{rec.analysis_start_s:g}-{rec.analysis_end_s:g} s, "
            f"{rec.n_welch_segments:,} segments\n"
            f"    gain (user-supplied)={'n/a' if gain is None else f'{gain:g} dB'}, "
            f"DC offset I/Q={rec.dc_offset_i_fs:+.5f}/{rec.dc_offset_q_fs:+.5f} FS, "
            f"clipped={rec.clipping_fraction:.4%}"
        )
    lines.append(
        f"\nIntegrated band power {m.band.low_mhz:g}-{m.band.high_mhz:g} MHz "
        f"({m.band.n_bins_integrated:,} bins, {m.band.effective_bandwidth_hz / 1e6:.4f} MHz "
        "after exclusions; relative, uncalibrated)"
    )
    for rec, rm in zip(s.recordings, (m.baseline, m.control), strict=True):
        lines.append(
            f"  {rec.label}: {rm.integrated_band_power_fs2:.4e} FS^2 "
            f"({rm.integrated_band_power_db:.2f} dB re 1 FS^2), noise floor "
            f"{rm.noise_floor_db:.1f} dB re 1 FS^2/Hz"
        )
    lines.append(
        f"  control - baseline: {m.integrated_power_difference_db_control_minus_baseline:+.3f} dB "
        f"(ratio {m.integrated_power_ratio_control_over_baseline:.4f})"
    )
    sd = m.spectral_difference
    lines.append(
        f"  per-bin difference over band: mean {sd.mean_db:+.3f} dB, "
        f"mean|d| {sd.mean_abs_db:.3f} dB, rms {sd.rms_db:.3f} dB, "
        f"max|d| {sd.max_abs_db:.2f} dB at {sd.frequency_of_max_abs_mhz:.4f} MHz"
    )
    lines.append("\nExcluded ranges (reported, not hidden)")
    lines.extend(
        f"  {ex.reason.value}: {ex.low_mhz:.4f}-{ex.high_mhz:.4f} MHz ({ex.n_bins} bins)"
        for ex in s.excluded_ranges
    )
    lines.append(f"\nPeaks (detected in either recording): {len(m.compared_peaks)}")
    for peak in m.compared_peaks:
        where = ("B" if peak.detected_in_baseline else "-") + (
            "C" if peak.detected_in_control else "-"
        )
        lines.append(
            f"  {peak.frequency_mhz:9.4f} MHz [{where}] "
            f"baseline {peak.baseline_level_db:7.2f} dB, control {peak.control_level_db:7.2f} dB, "
            f"diff {peak.control_minus_baseline_db:+6.2f} dB"
        )
    if s.warnings:
        lines.append("\nWarnings")
        lines.extend(f"  - {w}" for w in s.warnings)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        config = resolve_config(_parse(argv))
        output = run_analysis(config)
        paths = write_outputs(output, config)
    except (ConfigError, IqReaderError, SpectrumError, ComparisonError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(output))
    print("\nWrote:")
    for path in (paths.comparison_figure, paths.difference_figure, paths.summary_json):
        print(f"  {path}")
    print(
        "\nNote: descriptive RF measurement only. Differences between sequential recordings do "
        "not demonstrate any thought-related signal."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
