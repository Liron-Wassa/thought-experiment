"""Deterministic synthetic IQ signals and WAV writers for tests (no hardware, no real data)."""

import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SEED = 12345
TEST_FS = 48_000  # "SDR sample rate" for tests; any rate is valid in a WAV header


def complex_tone(
    n: int, freq_hz: float, amplitude: float, fs: float = TEST_FS, phase: float = 0.0
) -> NDArray[np.complex64]:
    t = np.arange(n) / fs
    return np.asarray(
        amplitude * np.exp(1j * (2 * np.pi * freq_hz * t + phase)), dtype=np.complex64
    )


def complex_noise(n: int, sigma2: float, seed: int = SEED) -> NDArray[np.complex64]:
    """Complex white Gaussian noise with E|x|^2 = sigma2."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(sigma2 / 2.0)
    return np.asarray(
        scale * (rng.standard_normal(n) + 1j * rng.standard_normal(n)), dtype=np.complex64
    )


def iq_to_int16(iq: NDArray[np.complex64]) -> NDArray[np.int16]:
    """Quantise normalised IQ to interleaved int16 frames, shape (n, 2)."""
    scaled = np.clip(np.round(np.stack([iq.real, iq.imag], axis=1) * 32768.0), -32768, 32767)
    return scaled.astype(np.int16)


def write_wav_int16(path: Path, frames: NDArray[np.int16], sample_rate: int = TEST_FS) -> Path:
    """Write interleaved (n, channels) int16 frames as a PCM WAV."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(frames.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames.astype("<i2").tobytes())
    return path


def write_iq_wav(path: Path, iq: NDArray[np.complex64], sample_rate: int = TEST_FS) -> Path:
    return write_wav_int16(path, iq_to_int16(iq), sample_rate)
