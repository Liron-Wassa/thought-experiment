import wave
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.synthetic import SEED, TEST_FS, write_wav_int16
from thought_experiment.io.iq_reader import (
    DEFAULT_CHUNK_SAMPLES,
    InvalidRangeError,
    InvalidWavFormatError,
    RecordingNotFoundError,
    iter_iq_chunks,
    read_info,
)


def _ramp_frames(n: int) -> NDArray[np.int16]:
    rng = np.random.default_rng(SEED)
    return rng.integers(-32768, 32768, size=(n, 2), dtype=np.int16)


def _read_all(
    path: Path,
    start_s: float = 0.0,
    duration_s: float | None = None,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> NDArray[np.complex64]:
    chunks = iter_iq_chunks(
        path, start_s=start_s, duration_s=duration_s, chunk_samples=chunk_samples
    )
    return np.concatenate(list(chunks))


def test_metadata_extraction(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "a.wav", _ramp_frames(48_000 * 2), sample_rate=2_400_000)
    info = read_info(path)
    assert info.sample_rate_hz == 2_400_000  # SDR rate, not an audio rate
    assert info.n_samples == 96_000
    assert info.duration_s == pytest.approx(96_000 / 2_400_000)


def test_iq_reconstruction_and_normalisation(tmp_path: Path) -> None:
    frames = np.array([[0, 0], [16384, -16384], [-32768, 32767], [1, -1]], dtype=np.int16)
    path = write_wav_int16(tmp_path / "iq.wav", frames)
    iq = _read_all(path)
    assert iq.dtype == np.complex64
    # channel 0 -> I (real), channel 1 -> Q (imag), scaled by 1/32768
    assert iq[1] == np.complex64(0.5 - 0.5j)
    assert iq[2].real == -1.0
    assert iq[2].imag == pytest.approx(32767 / 32768)
    assert iq[3] == np.complex64(1 / 32768 - 1j / 32768)


def test_missing_file_and_directory(tmp_path: Path) -> None:
    with pytest.raises(RecordingNotFoundError):
        read_info(tmp_path / "nope.wav")
    with pytest.raises(RecordingNotFoundError):
        read_info(tmp_path)


def test_rejects_non_wav_and_empty_files(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"this is not a wav file at all, just text")
    with pytest.raises(InvalidWavFormatError):
        read_info(garbage)
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(InvalidWavFormatError):
        read_info(empty)


def test_rejects_wrong_channel_count(tmp_path: Path) -> None:
    mono = write_wav_int16(tmp_path / "mono.wav", np.zeros((100, 1), dtype=np.int16))
    with pytest.raises(InvalidWavFormatError, match="2 channels"):
        read_info(mono)


def test_rejects_unsupported_sample_widths(tmp_path: Path) -> None:
    path = tmp_path / "wide.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(3)
        wav.setframerate(TEST_FS)
        wav.writeframes(bytes(200))
    with pytest.raises(InvalidWavFormatError, match="16-bit"):
        read_info(path)


def test_unsigned_8_bit_iq_is_read_with_i_first_and_rails_at_full_scale(tmp_path: Path) -> None:
    """The RTL-SDR's native format: interleaved unsigned bytes, I first, Q second."""
    frames = bytes([0, 255, 127, 128, 255, 0])  # (I,Q) = (0,255), (127,128), (255,0)
    path = tmp_path / "native.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(1)
        wav.setframerate(TEST_FS)
        wav.writeframes(frames)
    assert read_info(path).n_samples == 3
    (chunk,) = iter_iq_chunks(path)
    assert chunk.dtype == np.complex64
    np.testing.assert_allclose(chunk.real, [-1.0, -0.5 / 127.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(chunk.imag, [1.0, 0.5 / 127.5, -1.0], atol=1e-6)


def test_rejects_zero_samples(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "zero.wav", np.zeros((0, 2), dtype=np.int16))
    with pytest.raises(InvalidWavFormatError, match="no samples"):
        read_info(path)


def test_truncated_file_is_detected(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "t.wav", _ramp_frames(1000))
    path.write_bytes(path.read_bytes()[:-400])  # header still promises 1000 frames
    with pytest.raises(InvalidWavFormatError, match="truncated"):
        _read_all(path)


@pytest.mark.parametrize(
    ("start_s", "duration_s"),
    [(-1.0, 0.1), (float("nan"), 0.1), (0.0, 0.0), (0.0, -1.0), (0.0, float("inf"))],
)
def test_invalid_window_arguments(tmp_path: Path, start_s: float, duration_s: float) -> None:
    path = write_wav_int16(tmp_path / "w.wav", _ramp_frames(TEST_FS))  # 1 s
    with pytest.raises(InvalidRangeError):
        iter_iq_chunks(path, start_s=start_s, duration_s=duration_s)


def test_window_beyond_end_is_rejected_not_truncated(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "w.wav", _ramp_frames(TEST_FS))  # 1 s
    with pytest.raises(InvalidRangeError, match="exceeds"):
        iter_iq_chunks(path, start_s=0.5, duration_s=0.6)
    with pytest.raises(InvalidRangeError, match="beyond"):
        iter_iq_chunks(path, start_s=1.0, duration_s=None)
    with pytest.raises(InvalidRangeError, match="chunk_samples"):
        iter_iq_chunks(path, chunk_samples=0)


def test_start_offset_and_duration_select_correct_samples(tmp_path: Path) -> None:
    frames = _ramp_frames(TEST_FS)
    path = write_wav_int16(tmp_path / "w.wav", frames)
    iq = _read_all(path, start_s=0.25, duration_s=0.5)
    start, count = TEST_FS // 4, TEST_FS // 2
    expected = (frames[start : start + count, 0] + 1j * frames[start : start + count, 1]) / 32768
    assert iq.shape == (count,)
    np.testing.assert_array_equal(iq, expected.astype(np.complex64))


def test_duration_none_reads_to_end(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "w.wav", _ramp_frames(1000))
    assert _read_all(path, start_s=0.0, duration_s=None).size == 1000


def test_chunked_reading_matches_single_read(tmp_path: Path) -> None:
    path = write_wav_int16(tmp_path / "w.wav", _ramp_frames(10_007))
    chunks = list(iter_iq_chunks(path, chunk_samples=1000))
    assert [c.size for c in chunks] == [1000] * 10 + [7]
    whole = _read_all(path, chunk_samples=1 << 20)
    np.testing.assert_array_equal(np.concatenate(chunks), whole)
