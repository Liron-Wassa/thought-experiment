"""Typed, chunked reader for SDR++ "Baseband" WAV recordings.

SDR++ stores baseband recordings as 2-channel 16-bit PCM WAV files. Channel 0 is the in-phase
(I) component and channel 1 is the quadrature (Q) component, both signed little-endian.
The WAV header's "sample rate" is the SDR sample rate (e.g. 2.4 MS/s), *not* an audio rate,
and the two channels are one complex signal, *not* a stereo pair.

16-bit samples are normalised by 32768 so that full scale maps to [-1.0, +1.0). Unsigned 8-bit WAVs
(the RTL-SDR's native samples, written by the direct acquisition module) are mapped as
``(u - 127.5) / 127.5`` so that the ADC rails 0 and 255 land exactly on -1.0 and +1.0 and are
counted as clipping. All amplitudes in this project are relative to ADC full scale (FS), not to
any calibrated physical unit.

Assumes a little-endian host (x86_64), matching the data on disk.
"""

import math
import wave
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

INT16_FULL_SCALE = 32768.0
DEFAULT_CHUNK_SAMPLES = 1 << 20
_SUPPORTED_WIDTHS = (1, 2)  # bytes per sample: unsigned 8-bit or signed 16-bit


class IqReaderError(Exception):
    """Base class for all IQ reader failures."""


class RecordingNotFoundError(IqReaderError):
    """The requested file does not exist or is not a regular file."""


class InvalidWavFormatError(IqReaderError):
    """The file is not a 2-channel, 16-bit PCM WAV (or is truncated/corrupt)."""


class InvalidRangeError(IqReaderError):
    """The requested start offset, duration or chunk size is invalid for this recording."""


@dataclass(frozen=True)
class IqRecordingInfo:
    """Header-derived metadata of an IQ recording."""

    path: Path
    sample_rate_hz: int
    n_samples: int

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz


@contextmanager
def _open_wav(path: Path) -> Generator[wave.Wave_read]:
    if not path.exists():
        raise RecordingNotFoundError(f"Recording not found: {path}")
    if not path.is_file():
        raise RecordingNotFoundError(f"Not a regular file: {path}")
    try:
        wav = wave.Wave_read(str(path))
    except (wave.Error, EOFError) as exc:
        raise InvalidWavFormatError(f"{path} is not a readable PCM WAV file: {exc}") from exc
    try:
        _validate_format(path, wav)
        yield wav
    finally:
        wav.close()


def _validate_format(path: Path, wav: wave.Wave_read) -> None:
    if wav.getnchannels() != 2:
        raise InvalidWavFormatError(
            f"{path}: expected 2 channels (I and Q), found {wav.getnchannels()}."
        )
    if wav.getsampwidth() not in _SUPPORTED_WIDTHS:
        raise InvalidWavFormatError(
            f"{path}: expected 16-bit (or unsigned 8-bit) samples, "
            f"found {8 * wav.getsampwidth()}-bit."
        )
    if wav.getcomptype() != "NONE":
        raise InvalidWavFormatError(f"{path}: compressed WAV ({wav.getcomptype()}) is unsupported.")
    if wav.getframerate() <= 0:
        raise InvalidWavFormatError(f"{path}: invalid sample rate {wav.getframerate()}.")
    if wav.getnframes() <= 0:
        raise InvalidWavFormatError(f"{path}: contains no samples.")


def read_info(path: Path) -> IqRecordingInfo:
    """Validate the WAV header and return its metadata."""
    with _open_wav(path) as wav:
        return IqRecordingInfo(
            path=path, sample_rate_hz=wav.getframerate(), n_samples=wav.getnframes()
        )


def resolve_window(
    info: IqRecordingInfo, start_s: float, duration_s: float | None
) -> tuple[int, int]:
    """Convert a (start, duration) request in seconds to (start_sample, n_samples).

    ``duration_s=None`` means "until the end of the recording". Requests that do not fit
    inside the recording raise :class:`InvalidRangeError` (they are never silently truncated).
    """
    if not math.isfinite(start_s) or start_s < 0:
        raise InvalidRangeError(f"start_s must be finite and >= 0, got {start_s}.")
    start = round(start_s * info.sample_rate_hz)
    if start >= info.n_samples:
        raise InvalidRangeError(
            f"start_s={start_s} is beyond the end of {info.path.name} ({info.duration_s:.3f} s)."
        )
    if duration_s is None:
        return start, info.n_samples - start
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise InvalidRangeError(f"duration_s must be finite and > 0, got {duration_s}.")
    count = round(duration_s * info.sample_rate_hz)
    if count < 1:
        raise InvalidRangeError(f"duration_s={duration_s} is shorter than one sample.")
    if start + count > info.n_samples:
        raise InvalidRangeError(
            f"Requested window [{start_s}, {start_s + duration_s}] s exceeds the "
            f"{info.duration_s:.3f} s length of {info.path.name}."
        )
    return start, count


def iter_iq_chunks(
    path: Path,
    *,
    start_s: float = 0.0,
    duration_s: float | None = None,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> Iterator[NDArray[np.complex64]]:
    """Yield normalised complex64 IQ chunks without loading the whole file.

    Arguments are validated eagerly (before the first chunk is requested).
    """
    if chunk_samples < 1:
        raise InvalidRangeError(f"chunk_samples must be >= 1, got {chunk_samples}.")
    info = read_info(path)
    start, count = resolve_window(info, start_s, duration_s)
    return _generate_chunks(path, start, count, chunk_samples)


def _generate_chunks(
    path: Path, start: int, count: int, chunk_samples: int
) -> Iterator[NDArray[np.complex64]]:
    with _open_wav(path) as wav:
        wav.setpos(start)
        width = wav.getsampwidth()
        remaining = count
        while remaining > 0:
            want = min(chunk_samples, remaining)
            data = wav.readframes(want)
            if len(data) != want * 2 * width:
                raise InvalidWavFormatError(
                    f"{path} is truncated: header promises more samples than the file holds."
                )
            yield _frames_to_complex(data, width)
            remaining -= want


def _frames_to_complex(data: bytes, width: int = 2) -> NDArray[np.complex64]:
    iq_out = np.empty(len(data) // (2 * width), dtype=np.complex64)
    if width == 1:
        raw8 = np.frombuffer(data, dtype=np.uint8).reshape(-1, 2).astype(np.float32)
        iq_out.real = (raw8[:, 0] - np.float32(127.5)) / np.float32(127.5)
        iq_out.imag = (raw8[:, 1] - np.float32(127.5)) / np.float32(127.5)
        return iq_out
    raw = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
    iq_out.real = raw[:, 0] / np.float32(INT16_FULL_SCALE)
    iq_out.imag = raw[:, 1] / np.float32(INT16_FULL_SCALE)
    return iq_out
