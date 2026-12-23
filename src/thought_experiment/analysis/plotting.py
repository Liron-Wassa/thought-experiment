# pyright: reportUnknownMemberType=false
# Justification (the only type-check relaxation in the project): matplotlib's published type
# stubs leave ``**kwargs`` of Axes/Figure methods unannotated, so strict mode reports every call
# as "partially unknown" even though all arguments and results used here are fully typed.
"""Figures: spectrum comparison and difference spectrum.

All levels are relative (dB re 1 FS^2/Hz). Axes say so explicitly; nothing is labelled dBm.
Colours are the Okabe-Ito colour-blind-safe pair.
"""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from thought_experiment.analysis.comparison import ComparisonResult
from thought_experiment.config import ExperimentConfig

BASELINE_COLOR = "#0072B2"
CONTROL_COLOR = "#D55E00"
EXCLUDED_COLOR = "#999999"
_PSD_LABEL = "PSD (dB re 1 FS$^2$/Hz, relative; uncalibrated)"
_DPI = 150


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Inclusive (first, last) index pairs of contiguous True runs."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, splits)]


def _shade_exclusions(ax: Axes, result: ComparisonResult, freqs_mhz: NDArray[np.float64]) -> None:
    excluded = ~result.masks.valid
    half = float(freqs_mhz[1] - freqs_mhz[0]) / 2
    for number, (first, last) in enumerate(_runs(excluded)):
        ax.axvspan(
            float(freqs_mhz[first]) - half,
            float(freqs_mhz[last]) + half,
            color=EXCLUDED_COLOR,
            alpha=0.25,
            lw=0,
            label="Excluded from metrics (DC region / band edges)" if number == 0 else None,
        )


def _freqs_mhz(result: ComparisonResult, config: ExperimentConfig) -> NDArray[np.float64]:
    return (config.center_frequency_hz + result.freqs_offset_hz) / 1e6


def _caption(config: ExperimentConfig, result: ComparisonResult) -> str:
    w = config.welch
    return (
        f"Welch: {w.window.value} window, nperseg={w.nperseg}, overlap={w.overlap_fraction:.0%}, "
        f"detrend={w.detrend.value}; bin width {result.metrics.band.bin_width_hz:.1f} Hz; "
        f"window {config.window.skip_seconds:g}-"
        f"{config.window.skip_seconds + config.window.duration_seconds:g} s of each file. "
        "Descriptive only: sequential recordings, no significance implied."
    )


def plot_spectrum_comparison(
    result: ComparisonResult, config: ExperimentConfig, path: Path
) -> None:
    """Overlay of the two averaged PSDs (dB computed after linear averaging)."""
    freqs = _freqs_mhz(result, config)
    fig = Figure(figsize=(12, 6.5), layout="constrained")
    ax = fig.subplots()
    _shade_exclusions(ax, result, freqs)
    ax.plot(freqs, result.baseline_db, color=BASELINE_COLOR, lw=0.9, label=config.baseline.label)
    ax.plot(
        freqs,
        result.control_db,
        color=CONTROL_COLOR,
        lw=0.9,
        alpha=0.85,
        label=config.control.label,
    )
    for edge in (config.band.low_mhz, config.band.high_mhz):
        ax.axvline(edge, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.plot([], [], color="black", ls="--", lw=0.8, label="Integration band edges")

    peaks = result.metrics.compared_peaks
    for peak in peaks:
        ax.plot(
            peak.frequency_mhz,
            max(peak.baseline_level_db, peak.control_level_db),
            marker="v",
            color="black",
            ms=5,
            ls="",
        )
    ax.plot([], [], marker="v", color="black", ls="", label="Detected peak (either recording)")
    for peak in sorted(peaks, key=lambda p: -max(p.baseline_level_db, p.control_level_db))[:8]:
        ax.annotate(
            f"{peak.frequency_mhz:.3f}",
            (peak.frequency_mhz, max(peak.baseline_level_db, peak.control_level_db)),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )

    ax.set_xlim(float(freqs[0]), float(freqs[-1]))
    ax.set_xlabel(f"Frequency (MHz), tuned centre = {config.center_frequency_hz / 1e6:g} MHz")
    ax.set_ylabel(_PSD_LABEL)
    ax.set_title("Averaged two-sided Welch PSD: baseline vs control")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.supxlabel(_caption(config, result), x=0.01, ha="left", fontsize=7.5, color="#444444")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)


def plot_spectrum_difference(
    result: ComparisonResult, config: ExperimentConfig, path: Path
) -> None:
    """Per-bin dB difference (control - baseline) and band power over time within each file."""
    freqs = _freqs_mhz(result, config)
    fig = Figure(figsize=(12, 8.5), layout="constrained")
    top, bottom = fig.subplots(2, 1, height_ratios=(3, 2))

    _shade_exclusions(top, result, freqs)
    top.plot(freqs, result.difference_db, color="#444444", lw=0.7)
    top.axhline(0.0, color="black", lw=1.0)
    diff = result.metrics.integrated_power_difference_db_control_minus_baseline
    top.axhline(
        diff,
        color=CONTROL_COLOR,
        ls="--",
        lw=1.2,
        label=f"Integrated band power difference: {diff:+.2f} dB",
    )
    for edge in (config.band.low_mhz, config.band.high_mhz):
        top.axvline(edge, color="black", ls="--", lw=0.8, alpha=0.6)
    top.set_xlim(float(freqs[0]), float(freqs[-1]))
    top.set_xlabel("Frequency (MHz)")
    top.set_ylabel("Control - baseline (dB)")
    top.set_title(
        "Difference spectrum (ratio of two PSD estimates; descriptive, not a significance test)"
    )
    top.grid(alpha=0.3)
    top.legend(loc="upper right", fontsize=9)

    block_s = result.metrics.baseline.band_power_over_blocks.block_seconds
    for series, color, label in (
        (result.baseline_block_power_db, BASELINE_COLOR, config.baseline.label),
        (result.control_block_power_db, CONTROL_COLOR, config.control.label),
    ):
        t = (np.arange(series.size) + 0.5) * block_s
        bottom.plot(t, series, color=color, marker="o", ms=3, lw=1.0, label=label)
    bottom.set_xlabel("Time within the analysed window (s)")
    bottom.set_ylabel("Integrated band power\n(dB re 1 FS$^2$, relative)")
    bottom.set_title(
        f"Integrated power in {config.band.low_mhz:g}-{config.band.high_mhz:g} MHz per "
        f"{block_s:g} s block: drift within each recording"
    )
    bottom.grid(alpha=0.3)
    bottom.legend(loc="best", fontsize=9)
    fig.supxlabel(_caption(config, result), x=0.01, ha="left", fontsize=7.5, color="#444444")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)
