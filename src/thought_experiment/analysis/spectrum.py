"""Streaming two-sided Welch PSD estimation for complex IQ, plus band/peak helpers.

Estimator
---------
Segments of ``nperseg`` complex samples start every ``hop = nperseg - noverlap`` samples
(counted from the first analysed sample). Each segment is optionally mean-detrended, multiplied
by a window ``w``, FFT-ed, and converted to a density::

    P_k = |X_k|^2 / (fs * sum(w^2))          [FS^2 / Hz]

Segment periodograms are **averaged in linear units**; conversion to dB happens afterwards.
For complex input the spectrum is two-sided, so no factor 2 is applied. The result is the same
as ``scipy.signal.welch(..., return_onesided=False, scaling="density")`` followed by
``fftshift``, but is computed chunk-by-chunk so the recording is never held in memory.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.fft
import scipy.signal
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from thought_experiment.config import BandConfig, Detrend, PeakConfig, WelchConfig
from thought_experiment.io.iq_reader import iter_iq_chunks, read_info
from thought_experiment.models import PsdEstimate, SpectralPeak

POWER_FLOOR = 1e-30  # avoids log10(0); far below any real PSD value (FS^2/Hz)
_CLIP_THRESHOLD = np.float32(32767.0 / 32768.0)
_BATCH_SEGMENTS = 128


class SpectrumError(ValueError):
    """Raised when a PSD cannot be estimated from the supplied data."""


def to_db(power: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert linear power to dB (10*log10), flooring at ``POWER_FLOOR`` to avoid -inf."""
    return np.asarray(10.0 * np.log10(np.maximum(power, POWER_FLOOR)), dtype=np.float64)


class WelchAccumulator:
    """Incrementally accumulates Welch periodograms from consecutive IQ chunks."""

    def __init__(self, sample_rate_hz: float, settings: WelchConfig) -> None:
        self._fs = sample_rate_hz
        self._nperseg = settings.nperseg
        noverlap = int(settings.nperseg * settings.overlap_fraction)
        self._hop = settings.nperseg - noverlap
        self._detrend = settings.detrend
        self._window = np.asarray(
            scipy.signal.get_window(settings.window.value, settings.nperseg), dtype=np.float64
        )
        self._block_samples = max(1, round(settings.block_seconds * sample_rate_hz))
        self._buffer: NDArray[np.complex64] = np.empty(0, dtype=np.complex64)
        self._buffer_start = 0  # absolute sample index of self._buffer[0]
        self._block_sums: list[NDArray[np.float64]] = []
        self._block_counts: list[int] = []
        self._block_seconds = settings.block_seconds
        self._n_samples = 0
        self._sum_iq = 0j
        self._sum_power = 0.0
        self._n_clipped = 0

    def update(self, chunk: NDArray[np.complex64]) -> None:
        """Feed the next consecutive chunk of samples."""
        if chunk.size == 0:
            return
        self._n_samples += chunk.size
        self._sum_iq += complex(chunk.sum(dtype=np.complex128))
        re = chunk.real.astype(np.float64)
        im = chunk.imag.astype(np.float64)
        self._sum_power += float(np.sum(re * re + im * im))
        clipped = (np.abs(chunk.real) >= _CLIP_THRESHOLD) | (np.abs(chunk.imag) >= _CLIP_THRESHOLD)
        self._n_clipped += int(np.count_nonzero(clipped))

        buffer = np.concatenate((self._buffer, chunk)) if self._buffer.size else chunk
        n_seg = 0 if buffer.size < self._nperseg else (buffer.size - self._nperseg) // self._hop + 1
        if n_seg > 0:
            segments = sliding_window_view(buffer, self._nperseg)[:: self._hop][:n_seg]
            for first in range(0, n_seg, _BATCH_SEGMENTS):
                batch = segments[first : first + _BATCH_SEGMENTS]
                offsets = np.arange(first, first + batch.shape[0], dtype=np.int64)
                starts: NDArray[np.int64] = self._buffer_start + offsets * self._hop
                self._accumulate(self._periodograms(batch), starts)
        consumed = n_seg * self._hop
        self._buffer = buffer[consumed:].copy()
        self._buffer_start += consumed

    def _periodograms(self, batch: NDArray[np.complex64]) -> NDArray[np.float64]:
        seg = batch.astype(np.complex128)
        if self._detrend is Detrend.MEAN:
            seg -= seg.mean(axis=1, keepdims=True)
        seg *= self._window
        spec = scipy.fft.fft(seg, axis=1)
        return np.asarray(spec.real**2 + spec.imag**2, dtype=np.float64)

    def _accumulate(self, power: NDArray[np.float64], starts: NDArray[np.int64]) -> None:
        blocks = starts // self._block_samples
        for block in np.unique(blocks):
            index = int(block)
            while len(self._block_sums) <= index:
                self._block_sums.append(np.zeros(self._nperseg, dtype=np.float64))
                self._block_counts.append(0)
            rows = power[blocks == block]
            self._block_sums[index] += rows.sum(axis=0)
            self._block_counts[index] += rows.shape[0]

    def finalize(self) -> PsdEstimate:
        """Return the averaged PSD. Raises if fewer samples than one segment were supplied."""
        total_segments = sum(self._block_counts)
        if total_segments == 0:
            raise SpectrumError(
                f"Not enough samples ({self._n_samples}) for one segment of {self._nperseg}."
            )
        w2 = float(np.sum(self._window**2))
        scale = 1.0 / (self._fs * w2)
        total = np.sum(np.stack(self._block_sums), axis=0) / total_segments * scale
        filled = [i for i, n in enumerate(self._block_counts) if n > 0]
        block_psd = np.stack([self._block_sums[i] / self._block_counts[i] * scale for i in filled])
        freqs = np.fft.fftshift(np.fft.fftfreq(self._nperseg, d=1.0 / self._fs))
        return PsdEstimate(
            freqs_offset_hz=np.asarray(freqs, dtype=np.float64),
            psd=np.asarray(np.fft.fftshift(total), dtype=np.float64),
            block_psd=np.asarray(np.fft.fftshift(block_psd, axes=1), dtype=np.float64),
            block_n_segments=np.asarray([self._block_counts[i] for i in filled], dtype=np.int64),
            block_seconds=self._block_seconds,
            sample_rate_hz=self._fs,
            nperseg=self._nperseg,
            n_segments=total_segments,
            n_samples=self._n_samples,
            enbw_hz=self._fs * w2 / float(np.sum(self._window)) ** 2,
            dc_offset_i_fs=self._sum_iq.real / self._n_samples,
            dc_offset_q_fs=self._sum_iq.imag / self._n_samples,
            mean_power_fs2=self._sum_power / self._n_samples,
            clipping_fraction=self._n_clipped / self._n_samples,
        )


def estimate_psd(
    path: Path,
    *,
    start_s: float,
    duration_s: float,
    settings: WelchConfig,
) -> PsdEstimate:
    """Estimate the averaged two-sided PSD of ``[start_s, start_s + duration_s)`` of a file."""
    info = read_info(path)
    chunk_samples = max(1, round(settings.chunk_seconds * info.sample_rate_hz))
    accumulator = WelchAccumulator(float(info.sample_rate_hz), settings)
    chunks: Iterator[NDArray[np.complex64]] = iter_iq_chunks(
        path, start_s=start_s, duration_s=duration_s, chunk_samples=chunk_samples
    )
    for chunk in chunks:
        accumulator.update(chunk)
    return accumulator.finalize()


# --------------------------------------------------------------------------------------
# Frequency masks, band integration, noise floor, peaks
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrequencyMasks:
    """Boolean masks over the (shifted) PSD frequency grid."""

    dc: NDArray[np.bool_]
    lower_edge: NDArray[np.bool_]
    upper_edge: NDArray[np.bool_]
    valid: NDArray[np.bool_]  # not excluded for any reason
    band: NDArray[np.bool_]  # valid AND inside the integration band


def build_masks(
    freqs_offset_hz: NDArray[np.float64], center_frequency_hz: float, band: BandConfig
) -> FrequencyMasks:
    """Build exclusion and integration masks. Excluded bins are *reported*, never silently dropped.

    * DC region: ``|f| <= dc_exclusion_half_width_hz`` (RTL-SDR DC spike / LO leakage).
    * Edges: ``|f| > usable_half_bandwidth_hz`` (anti-alias filter roll-off and aliasing).
    """
    dc = np.abs(freqs_offset_hz) <= band.dc_exclusion_half_width_hz
    lower = freqs_offset_hz < -band.usable_half_bandwidth_hz
    upper = freqs_offset_hz > band.usable_half_bandwidth_hz
    valid = ~(dc | lower | upper)
    absolute_mhz = (center_frequency_hz + freqs_offset_hz) / 1e6
    in_band = (absolute_mhz >= band.low_mhz) & (absolute_mhz <= band.high_mhz)
    return FrequencyMasks(
        dc=dc, lower_edge=lower, upper_edge=upper, valid=valid, band=valid & in_band
    )


def bin_width_hz(freqs_offset_hz: NDArray[np.float64]) -> float:
    return float(freqs_offset_hz[1] - freqs_offset_hz[0])


def integrate_band_power(
    freqs_offset_hz: NDArray[np.float64], psd: NDArray[np.float64], mask: NDArray[np.bool_]
) -> float:
    """Integrated power (FS^2) = sum of PSD (FS^2/Hz) over selected bins times bin width (Hz).

    Rectangle rule on the uniform FFT grid; a bin belongs to the band if its centre does.
    """
    return float(np.sum(psd[mask]) * bin_width_hz(freqs_offset_hz))


def block_band_powers(
    estimate: PsdEstimate, mask: NDArray[np.bool_], *, min_fill: float = 0.5
) -> NDArray[np.float64]:
    """Integrated band power (FS^2) of each time block.

    Trailing blocks holding fewer than ``min_fill`` of the nominal segment count are dropped
    because their PSD is too noisy to compare with full blocks.
    """
    nominal = estimate.block_n_segments.max()
    keep = estimate.block_n_segments >= min_fill * nominal
    per_block = estimate.block_psd[keep][:, mask].sum(axis=1) * estimate.bin_width_hz
    return np.asarray(per_block, dtype=np.float64)


def noise_floor_db(psd_db: NDArray[np.float64], valid: NDArray[np.bool_]) -> float:
    """Median PSD (dB) over valid bins: a robust but crude noise-floor proxy.

    It is biased upward when signals occupy more than half of the valid bins.
    """
    return float(np.median(psd_db[valid]))


def region_peak_above_floor_db(
    psd_db: NDArray[np.float64], region: NDArray[np.bool_], floor_db: float
) -> float | None:
    """Maximum PSD in an excluded region relative to the noise floor (None if region is empty)."""
    if not region.any():
        return None
    return float(np.max(psd_db[region])) - floor_db


@dataclass(frozen=True)
class PeakDetection:
    noise_floor_db: float
    n_detected: int  # before truncation to ``max_peaks``
    peaks: list[SpectralPeak]  # strongest-first, at most ``max_peaks``


def detect_peaks(
    freqs_offset_hz: NDArray[np.float64],
    psd_db: NDArray[np.float64],
    valid: NDArray[np.bool_],
    center_frequency_hz: float,
    config: PeakConfig,
) -> PeakDetection:
    """Find local maxima that are both high above the noise floor and prominent.

    A peak is reported when its level is at least ``threshold_db_above_noise_floor`` above the
    median valid-bin level *and* its topographic prominence is at least ``min_prominence_db``.
    Search runs separately on each contiguous run of valid bins so exclusion boundaries never
    create artificial peaks.
    """
    floor = noise_floor_db(psd_db, valid)
    indices = np.flatnonzero(valid)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if indices.size else []
    found: list[SpectralPeak] = []
    for run in runs:
        if run.size < 3:
            continue
        local, props = scipy.signal.find_peaks(
            psd_db[run],
            height=floor + config.threshold_db_above_noise_floor,
            prominence=config.min_prominence_db,
        )
        prominences = props["prominences"]
        for position, prominence in zip(local, prominences, strict=True):
            idx = int(run[int(position)])
            offset = float(freqs_offset_hz[idx])
            level = float(psd_db[idx])
            found.append(
                SpectralPeak(
                    frequency_mhz=(center_frequency_hz + offset) / 1e6,
                    offset_from_center_khz=offset / 1e3,
                    level_db=level,
                    height_above_noise_floor_db=level - floor,
                    prominence_db=float(prominence),
                )
            )
    found.sort(key=lambda p: p.prominence_db, reverse=True)
    return PeakDetection(
        noise_floor_db=floor, n_detected=len(found), peaks=found[: config.max_peaks]
    )
