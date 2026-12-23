# pyright: reportUnknownMemberType=false
# Justification: identical to ``plotting.py`` (matplotlib's stubs leave ``**kwargs`` of Axes/Figure
# methods unannotated, so strict mode reports every call as partially unknown).
"""Per-trial feature plot and drift plot for one session (relative, uncalibrated units)."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from thought_experiment.analysis.blinding import LabeledTrial
from thought_experiment.analysis.trial_features import FEATURE_NAMES
from thought_experiment.analysis.trial_stats import DriftReport
from thought_experiment.schedule import Task

_COLORS = {Task.A: "#0072B2", Task.B: "#D55E00"}  # Okabe-Ito
_LABELS = {Task.A: "A: red circle", Task.B: "B: blue triangle"}
_DPI = 150
_NOTE = "Descriptive only: single session, adjacent trials share hardware, interference and drift."


def plot_trial_features(trials: list[LabeledTrial], session_id: str, path: Path) -> None:
    """Each feature of each trial, in trial order, coloured by task."""
    fig = Figure(figsize=(11, 2.3 * len(FEATURE_NAMES)), layout="constrained")
    axes = fig.subplots(len(FEATURE_NAMES), 1, sharex=True)
    order = sorted(trials, key=lambda t: t.trial_id)
    x = np.arange(1, len(order) + 1, dtype=np.float64)
    for column, (ax, name) in enumerate(zip(axes, FEATURE_NAMES, strict=True)):
        y = np.asarray([t.row.features.values()[column] for t in order])
        ax.plot(x, y, color="#999999", lw=0.8, zorder=1)
        for task in Task:
            mask: NDArray[np.bool_] = np.asarray([t.task is task for t in order], dtype=np.bool_)
            ax.scatter(x[mask], y[mask], color=_COLORS[task], label=_LABELS[task], zorder=2)
        ax.set_ylabel(name, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("Trial number (order of presentation)")
    axes[-1].set_xticks(x.tolist(), [t.trial_id for t in order], rotation=90, fontsize=7)
    fig.suptitle(f"{session_id}: spectral features per trial (power in dB re 1 FS$^2$, relative)")
    fig.supxlabel(_NOTE, x=0.01, ha="left", fontsize=7.5, color="#444444")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)


def plot_drift(trials: list[LabeledTrial], drift: DriftReport, session_id: str, path: Path) -> None:
    """Each feature against time with its least-squares line: within-session drift."""
    fig = Figure(figsize=(11, 2.3 * len(FEATURE_NAMES)), layout="constrained")
    axes = fig.subplots(len(FEATURE_NAMES), 1, sharex=True)
    t_min = np.asarray([t.row.window_start_s / 60.0 for t in trials])
    for column, (ax, name) in enumerate(zip(axes, FEATURE_NAMES, strict=True)):
        y = np.asarray([t.row.features.values()[column] for t in trials])
        ax.scatter(t_min, y, color="#444444", s=14)
        info = drift.features[column]
        if t_min.std() > 0:
            slope, intercept = np.polyfit(t_min, y, 1)
            line = np.array([t_min.min(), t_min.max()])
            ax.plot(line, slope * line + intercept, color="#CC79A7", lw=1.4)
        ax.set_ylabel(name, fontsize=8)
        ax.set_title(
            f"slope {info.slope_per_minute:+.3g} per min, "
            f"total {info.total_change_over_session:+.3g}",
            fontsize=8,
            loc="right",
        )
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time since the record-start mark (min); window start")
    fig.suptitle(f"{session_id}: within-session drift of each feature (all trials, labels ignored)")
    fig.supxlabel(_NOTE, x=0.01, ha="left", fontsize=7.5, color="#444444")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)
