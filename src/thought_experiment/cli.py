"""Command-line interface: ``analyze``, ``experiments`` and ``sessions`` (Experiment 002)."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from thought_experiment.alignment import AlignmentError
from thought_experiment.analysis.blinding import BlindingError
from thought_experiment.analysis.comparison import ComparisonError
from thought_experiment.analysis.pipeline import AnalysisOutput, run_analysis, write_outputs
from thought_experiment.analysis.session_analysis import AnalysisError
from thought_experiment.analysis.spectrum import SpectrumError
from thought_experiment.analysis.trial_features import FeatureError
from thought_experiment.analysis.trial_stats import StatsError
from thought_experiment.cli_experiments import add_experiment_parsers, run_experiments_command
from thought_experiment.cli_sessions import add_session_parsers, run_sessions_command
from thought_experiment.config import (
    Condition,
    ConfigError,
    ExperimentConfig,
    RecordingSpec,
    load_config,
)
from thought_experiment.io.iq_reader import IqReaderError
from thought_experiment.registry import (
    DEFAULT_DATA_DIR,
    RegistryError,
    config_from_experiment,
    verify_spec,
)
from thought_experiment.schedule import ScheduleError
from thought_experiment.session import SessionError

DEFAULT_EXPERIMENT_ID = "experiment-001"


@dataclass(frozen=True)
class AnalyzeArgs:
    experiment: str | None
    data_dir: Path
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
        help=f"Compare the baseline and control recordings of a registered experiment "
        f"(default: {DEFAULT_EXPERIMENT_ID}).",
    )
    analyze.add_argument("--experiment", help="Registered experiment ID, e.g. experiment-002.")
    analyze.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Registry root (default: data/raw)."
    )
    analyze.add_argument("--config", type=Path, help="TOML experiment file (see README).")
    analyze.add_argument("--baseline", type=Path, help="Baseline WAV (overrides the registry).")
    analyze.add_argument("--control", type=Path, help="Control WAV (overrides the registry).")
    analyze.add_argument(
        "--gain-db", type=float, help="User-supplied receiver gain (dB) recorded for both files."
    )
    analyze.add_argument("--center-frequency-hz", type=float, help="Tuned centre frequency (Hz).")
    analyze.add_argument("--skip-seconds", type=float, help="Seconds skipped at the start.")
    analyze.add_argument("--duration-seconds", type=float, help="Seconds analysed per recording.")
    analyze.add_argument("--output-dir", type=Path, help="Output directory (default: ./results).")
    add_experiment_parsers(sub)
    add_session_parsers(sub)
    return parser


def _analyze_args(ns: argparse.Namespace) -> AnalyzeArgs:
    return AnalyzeArgs(
        experiment=ns.experiment,
        data_dir=ns.data_dir,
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
    """Registered experiment (or explicit files) -> TOML file -> CLI flags.

    The registry is used when ``--experiment`` is given, or when neither a config file nor both
    ``--baseline``/``--control`` files are supplied (then ``experiment-001``).
    """
    both_files = args.baseline is not None and args.control is not None
    base: ExperimentConfig | None = None
    if args.experiment is not None or (args.config is None and not both_files):
        base = config_from_experiment(
            args.data_dir,
            args.experiment or DEFAULT_EXPERIMENT_ID,
            center_frequency_hz=args.center_frequency_hz,
        )
    if args.config is not None:
        config = load_config(args.config, base)
    elif base is not None:
        config = base
    else:
        if args.baseline is None or args.control is None:
            raise ConfigError("Provide --experiment, --config, or both --baseline and --control.")
        config = ExperimentConfig(
            baseline=RecordingSpec(args.baseline, "Baseline", Condition.BASELINE),
            control=RecordingSpec(args.control, "Control", Condition.CONTROL),
        )
    if args.baseline is not None:
        # Gain/checksum/provenance describe the registered file, not a replacement.
        config = replace(
            config,
            baseline=replace(
                config.baseline, path=args.baseline, receiver_gain_db=None, sha256=None
            ),
            experiment_id=None,
        )
    if args.control is not None:
        config = replace(
            config,
            control=replace(config.control, path=args.control, receiver_gain_db=None, sha256=None),
            experiment_id=None,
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


def _analyze(args: AnalyzeArgs) -> int:
    config = resolve_config(args)
    for spec in (config.baseline, config.control):
        verify_spec(spec)  # registered recordings must still match their SHA-256
    output = run_analysis(config)
    paths = write_outputs(output, config)
    print(format_report(output))
    print("\nWrote:")
    for path in (paths.comparison_figure, paths.difference_figure, paths.summary_json):
        print(f"  {path}")
    print(
        "\nNote: descriptive RF measurement only. Differences between sequential recordings do "
        "not demonstrate any thought-related signal."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        if ns.command == "analyze":
            return _analyze(_analyze_args(ns))
        if ns.command == "sessions":
            return run_sessions_command(ns)
        return run_experiments_command(ns)
    except (
        ConfigError,
        RegistryError,
        IqReaderError,
        SpectrumError,
        ComparisonError,
        SessionError,
        ScheduleError,
        AlignmentError,
        BlindingError,
        AnalysisError,
        FeatureError,
        StatsError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
