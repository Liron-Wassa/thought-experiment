"""Typed experiment configuration, defaults and TOML loading.

Layering (lowest to highest precedence): built-in defaults -> optional TOML file -> CLI flags.
All validation errors are raised as :class:`ConfigError`.
"""

import math
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from thought_experiment.strict_table import StrictTable

DEFAULT_CENTER_FREQUENCY_HZ = 150_000_000.0


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


class Condition(StrEnum):
    """Experimental condition of a recording."""

    BASELINE = "baseline"
    CONTROL = "control"


class WindowFunction(StrEnum):
    """FFT window functions supported for Welch estimation."""

    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    BLACKMAN_HARRIS = "blackmanharris"
    FLATTOP = "flattop"


class Detrend(StrEnum):
    """Per-segment detrending. ``NONE`` keeps any DC offset visible in the spectrum."""

    NONE = "none"
    MEAN = "mean"


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class RecordingSpec:
    """One input recording and its (user-supplied) experimental metadata."""

    path: Path
    label: str
    condition: Condition
    receiver_gain_db: float | None = None  # user-supplied; never read from the WAV file
    sha256: str | None = None  # set when the file comes from the registry

    def __post_init__(self) -> None:
        _check(bool(self.label.strip()), "Recording label must not be empty.")
        _check(
            self.receiver_gain_db is None or math.isfinite(self.receiver_gain_db),
            "receiver_gain_db must be finite.",
        )


@dataclass(frozen=True)
class WindowSelection:
    """Time window analysed in every recording (same length for both)."""

    skip_seconds: float = 2.0
    duration_seconds: float = 30.0

    def __post_init__(self) -> None:
        _check(
            math.isfinite(self.skip_seconds) and self.skip_seconds >= 0,
            "skip_seconds must be finite and >= 0.",
        )
        _check(
            math.isfinite(self.duration_seconds) and self.duration_seconds > 0,
            "duration_seconds must be finite and > 0.",
        )


@dataclass(frozen=True)
class WelchConfig:
    """Welch PSD estimation settings."""

    nperseg: int = 8192
    overlap_fraction: float = 0.5
    window: WindowFunction = WindowFunction.HANN
    detrend: Detrend = Detrend.NONE
    chunk_seconds: float = 1.0  # file read granularity; does not affect results
    block_seconds: float = 1.0  # sub-window length for the band-power-over-time diagnostic

    def __post_init__(self) -> None:
        _check(self.nperseg >= 16, "nperseg must be >= 16.")
        _check(0.0 <= self.overlap_fraction < 1.0, "overlap_fraction must be in [0, 1).")
        _check(self.chunk_seconds > 0, "chunk_seconds must be > 0.")
        _check(self.block_seconds > 0, "block_seconds must be > 0.")


@dataclass(frozen=True)
class BandConfig:
    """Common integration band and the documented exclusion regions."""

    low_mhz: float = 149.0
    high_mhz: float = 151.0
    dc_exclusion_half_width_hz: float = 5_000.0
    usable_half_bandwidth_hz: float = 1_000_000.0

    def __post_init__(self) -> None:
        _check(0 < self.low_mhz < self.high_mhz, "Band must satisfy 0 < low_mhz < high_mhz.")
        _check(self.dc_exclusion_half_width_hz >= 0, "dc_exclusion_half_width_hz must be >= 0.")
        _check(
            self.usable_half_bandwidth_hz > self.dc_exclusion_half_width_hz,
            "usable_half_bandwidth_hz must exceed dc_exclusion_half_width_hz.",
        )


@dataclass(frozen=True)
class PeakConfig:
    """Peak-detection thresholds (all in dB, relative)."""

    threshold_db_above_noise_floor: float = 10.0
    min_prominence_db: float = 6.0
    max_peaks: int = 25
    merge_tolerance_hz: float = 2_000.0

    def __post_init__(self) -> None:
        _check(self.threshold_db_above_noise_floor >= 0, "peak threshold must be >= 0 dB.")
        _check(self.min_prominence_db >= 0, "min_prominence_db must be >= 0.")
        _check(self.max_peaks >= 1, "max_peaks must be >= 1.")
        _check(self.merge_tolerance_hz >= 0, "merge_tolerance_hz must be >= 0.")


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything needed to run one baseline-vs-control comparison."""

    baseline: RecordingSpec
    control: RecordingSpec
    center_frequency_hz: float = DEFAULT_CENTER_FREQUENCY_HZ  # user-supplied (not in WAV header)
    window: WindowSelection = field(default_factory=WindowSelection)
    welch: WelchConfig = field(default_factory=WelchConfig)
    band: BandConfig = field(default_factory=BandConfig)
    peaks: PeakConfig = field(default_factory=PeakConfig)
    output_dir: Path = Path("results")
    experiment_id: str | None = None  # set when recordings come from the registry

    def __post_init__(self) -> None:
        _check(self.baseline.condition is Condition.BASELINE, "baseline must have BASELINE.")
        _check(self.control.condition is Condition.CONTROL, "control must have CONTROL.")
        _check(
            math.isfinite(self.center_frequency_hz) and self.center_frequency_hz > 0,
            "center_frequency_hz must be finite and > 0.",
        )


# --------------------------------------------------------------------------------------
# TOML loading
# --------------------------------------------------------------------------------------


def _enum_value[E: StrEnum](enum_type: type[E], raw: str, where: str) -> E:
    try:
        return enum_type(raw)
    except ValueError:
        allowed = ", ".join(member.value for member in enum_type)
        raise ConfigError(f"{where}: {raw!r} is not valid; expected one of: {allowed}") from None


def _parse_recording(
    table: StrictTable | None, condition: Condition, base: RecordingSpec | None, base_dir: Path
) -> RecordingSpec:
    if table is None:
        if base is None:
            raise ConfigError(f"[{condition.value}] section with a path is required.")
        return base
    if base is None and not table.has("path"):
        raise ConfigError(f"[{condition.value}] path is required.")
    default_label = base.label if base else condition.value.capitalize()
    path = Path(table.get_str("path", str(base.path) if base else "")).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    spec = RecordingSpec(
        path=path,
        label=table.get_str("label", default_label),
        condition=condition,
        # Gain/checksum describe *that file*, so they are not inherited from the base.
        receiver_gain_db=table.get_opt_float("receiver_gain_db", None),
    )
    table.finish()
    return spec


def load_config(path: Path, base: ExperimentConfig | None = None) -> ExperimentConfig:
    """Load a TOML experiment file.

    With ``base`` the file overrides it; without, the file itself must name both recordings and
    every other setting falls back to the built-in defaults.
    """
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"Config file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc

    root = StrictTable(raw, "root", ConfigError)
    base_dir = path.resolve().parent

    baseline = _parse_recording(
        root.sub("baseline"), Condition.BASELINE, base.baseline if base else None, base_dir
    )
    control = _parse_recording(
        root.sub("control"), Condition.CONTROL, base.control if base else None, base_dir
    )
    base = base or ExperimentConfig(baseline=baseline, control=control)

    window = base.window
    if (t := root.sub("window")) is not None:
        window = WindowSelection(
            skip_seconds=t.get_float("skip_seconds", window.skip_seconds),
            duration_seconds=t.get_float("duration_seconds", window.duration_seconds),
        )
        t.finish()

    welch = base.welch
    if (t := root.sub("welch")) is not None:
        welch = WelchConfig(
            nperseg=t.get_int("nperseg", welch.nperseg),
            overlap_fraction=t.get_float("overlap_fraction", welch.overlap_fraction),
            window=_enum_value(
                WindowFunction, t.get_str("window", welch.window.value), "welch.window"
            ),
            detrend=_enum_value(
                Detrend, t.get_str("detrend", welch.detrend.value), "welch.detrend"
            ),
            chunk_seconds=t.get_float("chunk_seconds", welch.chunk_seconds),
            block_seconds=t.get_float("block_seconds", welch.block_seconds),
        )
        t.finish()

    band = base.band
    if (t := root.sub("band")) is not None:
        band = BandConfig(
            low_mhz=t.get_float("low_mhz", band.low_mhz),
            high_mhz=t.get_float("high_mhz", band.high_mhz),
            dc_exclusion_half_width_hz=t.get_float(
                "dc_exclusion_half_width_hz", band.dc_exclusion_half_width_hz
            ),
            usable_half_bandwidth_hz=t.get_float(
                "usable_half_bandwidth_hz", band.usable_half_bandwidth_hz
            ),
        )
        t.finish()

    peaks = base.peaks
    if (t := root.sub("peaks")) is not None:
        peaks = PeakConfig(
            threshold_db_above_noise_floor=t.get_float(
                "threshold_db_above_noise_floor", peaks.threshold_db_above_noise_floor
            ),
            min_prominence_db=t.get_float("min_prominence_db", peaks.min_prominence_db),
            max_peaks=t.get_int("max_peaks", peaks.max_peaks),
            merge_tolerance_hz=t.get_float("merge_tolerance_hz", peaks.merge_tolerance_hz),
        )
        t.finish()

    config = ExperimentConfig(
        baseline=baseline,
        control=control,
        center_frequency_hz=root.get_float("center_frequency_hz", base.center_frequency_hz),
        window=window,
        welch=welch,
        band=band,
        peaks=peaks,
        output_dir=Path(root.get_str("output_dir", str(base.output_dir))).expanduser(),
        experiment_id=(
            base.experiment_id
            if (baseline.path, control.path) == (base.baseline.path, base.control.path)
            else None
        ),
    )
    root.finish()
    return config
