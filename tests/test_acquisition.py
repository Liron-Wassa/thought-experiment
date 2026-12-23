"""Direct IQ acquisition: recorder lifecycle, format, timing model, loss and failure handling."""

import json
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from tests.acq_sim import (
    FakeSource,
    Opener,
    StepClock,
    device_report,
    failing_opener,
    gated_opener,
    iq_to_u8_bytes,
)
from tests.synthetic import TEST_FS
from thought_experiment.acquisition import (
    FILL_BYTE,
    AcquisitionError,
    AcquisitionOutcome,
    AcquisitionRecorder,
    BufferArrivals,
    DeviceSettings,
    RecorderSettings,
    Termination,
    estimate_timing,
    exclusive_binary_opener,
    parse_acquisition_record,
    sample_index_at,
    sidecar_path,
)
from thought_experiment.io.iq_reader import iter_iq_chunks, read_info

BUFFER_BYTES = 4096  # 2048 samples = 42.7 ms at the test rate
BUF = BUFFER_BYTES // 2
DEVICE = DeviceSettings(sample_rate_hz=TEST_FS, buffer_bytes=BUFFER_BYTES, buffer_count=4)


def numbered_buffers(count: int) -> list[bytes]:
    """Buffer k holds I = (k + i) % 256 and Q = 255 - I: ordering errors cannot cancel out."""
    out: list[bytes] = []
    for k in range(count):
        i = (np.arange(BUF) + k) % 256
        out.append(np.stack([i, 255 - i], axis=1).astype(np.uint8).tobytes())
    return out


def make_recorder(
    tmp_path: Path,
    source: FakeSource,
    clock: StepClock,
    *,
    settings: RecorderSettings | None = None,
    opener: Opener | None = None,
) -> AcquisitionRecorder:
    return AcquisitionRecorder(
        source,
        DEVICE,
        settings or RecorderSettings(queue_buffers=512, start_timeout_s=5.0, join_timeout_s=10.0),
        clock,
        tmp_path / "baseband_150000000Hz_10-00-00_24-12-2026.wav",
        opener=opener or exclusive_binary_opener,
    )


def record_all(
    tmp_path: Path, buffers: list[bytes], **source_kwargs: object
) -> tuple[AcquisitionOutcome, FakeSource]:
    clock = StepClock()
    source = FakeSource(clock, buffers, sample_rate=TEST_FS, **source_kwargs)  # type: ignore[arg-type]
    recorder = make_recorder(tmp_path, source, clock)
    recorder.start()
    assert source.delivered.wait(30)
    return recorder.stop(), source


# --------------------------------------------------------------------------------------
# Lifecycle, format, ordering
# --------------------------------------------------------------------------------------


def test_recording_is_lossless_8_bit_iq_with_i_first_and_complete_metadata(tmp_path: Path) -> None:
    buffers = numbered_buffers(200)  # 8.5 s
    outcome, source = record_all(tmp_path, buffers)
    rec = outcome.record
    assert rec.termination is Termination.COMPLETED
    assert rec.wav_finalized
    assert outcome.wav_path.name == "baseband_150000000Hz_10-00-00_24-12-2026.wav"
    assert not outcome.wav_path.with_name(outcome.wav_path.name + ".part").exists()
    assert source.closed
    assert source.settings == DEVICE

    with wave.open(str(outcome.wav_path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (2, 1, TEST_FS)
        assert wav.readframes(wav.getnframes()) == b"".join(buffers)  # bit-exact, I then Q
    info = read_info(outcome.wav_path)
    assert info.n_samples == 200 * BUF == rec.n_samples_written == rec.n_samples_from_driver
    first = next(iter_iq_chunks(outcome.wav_path, chunk_samples=BUF))
    assert first.real[1] == pytest.approx((1 - 127.5) / 127.5)  # I of sample 1
    assert first.imag[1] == pytest.approx((254 - 127.5) / 127.5)  # Q = 255 - I

    assert rec.stream_requested_ns <= (rec.first_buffer_ns or 0)
    assert (rec.first_buffer_ns or 0) <= (rec.last_buffer_ns or 0) <= (rec.stopped_ns or 0)
    assert rec.n_buffers == 200
    assert rec.dropped_samples == 0
    assert rec.device.gain_tenth_db == 254
    assert rec.requested == DEVICE
    assert rec.started_wall_local.startswith("2026-12-24T10:00:00")


def test_sidecar_round_trips_and_is_created_exclusively(tmp_path: Path) -> None:
    outcome, _ = record_all(tmp_path, numbered_buffers(150))
    side = sidecar_path(outcome.wav_path)
    parsed = parse_acquisition_record(json.loads(side.read_text(encoding="utf-8")))
    assert parsed.arrivals == outcome.record.arrivals
    assert parsed.timing == outcome.record.timing
    assert parsed.gaps == []
    assert parsed.host_activity == outcome.record.host_activity
    assert parsed.termination is Termination.COMPLETED
    assert "unsigned 8-bit" in parsed.format_note
    with pytest.raises(FileExistsError):
        side.open("x")


def test_existing_recordings_are_never_overwritten(tmp_path: Path) -> None:
    clock = StepClock()
    final = tmp_path / "baseband_150000000Hz_10-00-00_24-12-2026.wav"
    final.write_bytes(b"precious")
    source = FakeSource(clock, numbered_buffers(5), sample_rate=TEST_FS)
    with pytest.raises(AcquisitionError, match="already exists"):
        make_recorder(tmp_path, source, clock).start()
    assert final.read_bytes() == b"precious"
    assert source.closed
    final.unlink()
    part = final.with_name(final.name + ".part")
    part.write_bytes(b"interrupted earlier")
    with pytest.raises(AcquisitionError, match="already exists"):
        make_recorder(tmp_path, FakeSource(clock, [], sample_rate=TEST_FS), clock).start()
    assert part.read_bytes() == b"interrupted earlier"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"gain_tenth_db": 280}, "gain"),
        ({"sample_rate_hz": 2_048_000}, "sample rate"),
        ({"center_frequency_hz": 100_000_000}, "center frequency"),
        ({"agc_enabled": True}, "AGC"),
        ({"bias_tee_enabled": True}, "bias tee"),
        ({"direct_sampling": 1}, "direct sampling"),
    ],
)
def test_device_read_back_must_match_the_request(
    tmp_path: Path, override: dict[str, object], message: str
) -> None:
    clock = StepClock()
    source = FakeSource(clock, numbered_buffers(5), sample_rate=TEST_FS, report=override)
    with pytest.raises(AcquisitionError, match=message):
        make_recorder(tmp_path, source, clock).start()
    assert source.closed
    assert list(tmp_path.iterdir()) == []  # nothing was created


def test_no_samples_within_the_timeout_is_an_error_and_leaves_no_final_file(
    tmp_path: Path,
) -> None:
    clock = StepClock()
    source = FakeSource(clock, [], sample_rate=TEST_FS)
    recorder = make_recorder(
        tmp_path, source, clock, settings=RecorderSettings(start_timeout_s=0.3, join_timeout_s=2.0)
    )
    with pytest.raises(AcquisitionError, match="No samples arrived"):
        recorder.start()
    assert source.closed
    assert not any(p.name.endswith(".wav") for p in tmp_path.iterdir())


def test_settings_are_validated() -> None:
    with pytest.raises(AcquisitionError):
        DeviceSettings(buffer_bytes=1000)
    with pytest.raises(AcquisitionError):
        RecorderSettings(max_seconds=0)
    with pytest.raises(AcquisitionError):
        RecorderSettings(queue_buffers=0)
    assert device_report(DEVICE).gain_tenth_db == 254


# --------------------------------------------------------------------------------------
# Cancellation, limits, disk failure
# --------------------------------------------------------------------------------------


def test_interruption_keeps_the_samples_recorded_so_far(tmp_path: Path) -> None:
    clock = StepClock()
    buffers = numbered_buffers(400)
    first_buffer_seen = threading.Event()
    source = FakeSource(clock, buffers, sample_rate=TEST_FS, after_first=first_buffer_seen.set)
    recorder = make_recorder(tmp_path, source, clock)
    recorder.start()
    first_buffer_seen.wait(5)
    outcome = recorder.stop(interrupted=True)  # operator pressed Ctrl-C
    rec = outcome.record
    assert rec.termination is Termination.INTERRUPTED
    assert rec.wav_finalized
    assert 0 < rec.n_samples_written <= 400 * BUF
    assert read_info(outcome.wav_path).n_samples == rec.n_samples_written
    assert rec.n_samples_written == rec.n_samples_from_driver  # what arrived was all written
    assert sidecar_path(outcome.wav_path).is_file()
    assert source.closed
    with pytest.raises(AcquisitionError, match="already called"):
        recorder.stop()


def test_reaching_max_seconds_is_reported_by_check(tmp_path: Path) -> None:
    clock = StepClock()
    source = FakeSource(clock, numbered_buffers(100), sample_rate=TEST_FS)
    recorder = make_recorder(
        tmp_path, source, clock, settings=RecorderSettings(max_seconds=1.0, queue_buffers=512)
    )
    recorder.start()
    assert source.cancelled.wait(10)  # the recorder cancelled the stream itself
    with pytest.raises(AcquisitionError, match="max_seconds"):
        recorder.check()
    outcome = recorder.stop()
    assert outcome.record.termination is Termination.LIMIT_REACHED
    assert outcome.record.n_samples_written >= TEST_FS


def test_disk_write_failure_is_detected_and_nothing_is_published(tmp_path: Path) -> None:
    clock = StepClock()
    started = threading.Event()  # keeps the source from racing ahead of start()

    def wait_for_start() -> None:
        started.wait(5)

    source = FakeSource(
        clock, numbered_buffers(300), sample_rate=TEST_FS, after_first=wait_for_start
    )
    recorder = make_recorder(
        tmp_path, source, clock, opener=failing_opener(capacity=6 * BUFFER_BYTES)
    )
    recorder.start()
    started.set()
    assert source.cancelled.wait(10)  # the writer asked the source to stop
    with pytest.raises(AcquisitionError, match="No space left"):
        recorder.check()
    outcome = recorder.stop()
    rec = outcome.record
    assert rec.termination is Termination.ERROR
    assert not rec.wav_finalized
    assert rec.error is not None
    assert "No space left" in rec.error
    final = tmp_path / "baseband_150000000Hz_10-00-00_24-12-2026.wav"
    assert not final.exists()  # a failed recording never gets the final name
    assert outcome.wav_path == final.with_name(final.name + ".part")
    assert outcome.wav_path.exists()
    assert sidecar_path(final).is_file()  # the failure is documented, nothing deleted
    assert source.closed


# --------------------------------------------------------------------------------------
# Dropped samples
# --------------------------------------------------------------------------------------


def test_buffers_dropped_by_a_slow_disk_become_counted_gaps_and_keep_indexes_aligned(
    tmp_path: Path,
) -> None:
    clock = StepClock()
    gate, writing = threading.Event(), threading.Event()
    buffers = numbered_buffers(60)
    # the source hands over buffer 0 only once the writer is stuck inside its first write

    def wait_for_writer() -> None:
        writing.wait(5)

    source = FakeSource(clock, buffers, sample_rate=TEST_FS, after_first=wait_for_writer)
    recorder = make_recorder(
        tmp_path,
        source,
        clock,
        settings=RecorderSettings(queue_buffers=3, join_timeout_s=10.0),
        opener=gated_opener(gate, writing),
    )
    recorder.start()
    assert source.delivered.wait(30)
    gate.set()
    outcome = recorder.stop()
    rec = outcome.record
    # buffer 0 is being written, 1..3 are queued, 4..59 are dropped
    assert [(g.start_sample, g.n_samples) for g in rec.gaps] == [(4 * BUF, 56 * BUF)]
    assert rec.dropped_samples == 56 * BUF
    assert rec.n_samples_written == rec.n_samples_from_driver == 60 * BUF  # indexes preserved
    raw = _frames(outcome.wav_path)
    assert raw[: 4 * BUFFER_BYTES] == b"".join(buffers[:4])
    assert set(raw[4 * BUFFER_BYTES :]) == {FILL_BYTE}
    assert not rec.timing.suspected_loss  # counted drops do not disturb the sample count


def _frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes())


def test_a_buffer_lost_inside_the_driver_is_flagged_as_suspected_loss(tmp_path: Path) -> None:
    outcome, _ = record_all(tmp_path, numbered_buffers(300), lost=frozenset({150}))
    timing = outcome.record.timing
    assert timing.suspected_loss
    assert timing.max_step_s == pytest.approx(BUF / TEST_FS, rel=0.05)  # one buffer duration
    assert outcome.record.dropped_samples == 0  # invisible to the recorder: only suspected


# --------------------------------------------------------------------------------------
# Timing model
# --------------------------------------------------------------------------------------


def test_timing_model_measures_clock_error_and_brackets_the_true_start(tmp_path: Path) -> None:
    outcome, source = record_all(tmp_path, numbered_buffers(300), ppm=40.0, latency_s=0.004)
    model = outcome.record.timing
    assert model.valid
    assert not model.suspected_loss
    assert model.clock_error_ppm == pytest.approx(40.0, abs=1.0)
    assert model.effective_sample_rate_hz == pytest.approx(TEST_FS / (1 + 40e-6), rel=1e-7)
    # the true start (source.t0_ns) is inside the stated uncertainty, which is NOT zero
    error_s = (model.sample0_monotonic_ns - source.t0_ns) / 1e9
    assert model.uncertainty_s >= 0.05 > 0
    assert abs(error_s) <= model.uncertainty_s
    index = sample_index_at(model, source.t0_ns + 6_000_000_000)
    assert abs(index - 6 * model.effective_sample_rate_hz) <= model.uncertainty_s * TEST_FS


def test_timing_model_is_invalid_for_very_short_recordings(tmp_path: Path) -> None:
    outcome, _ = record_all(tmp_path, numbered_buffers(20))  # 0.85 s
    assert not outcome.record.timing.valid
    assert "3 s" in (outcome.record.timing.reason or "")


def _arrivals(seconds: int, lost_at: int | None, fs: int = 2_400_000) -> BufferArrivals:
    buf = 131_072
    per_second = fs // buf
    times: list[int] = []
    cumulative: list[int] = []
    total = 0
    for k in range(seconds * per_second):
        total_true = (k + 1) * buf
        if lost_at is not None and k == lost_at:
            continue
        total += buf
        times.append(round((total_true / fs + 0.003 + 0.0002 * ((k * 7) % 5)) * 1e9))
        cumulative.append(total)
    return BufferArrivals(times, cumulative)


def test_a_single_lost_buffer_is_detected_even_in_a_ten_minute_recording() -> None:
    fs, buf_s = 2_400_000, 131_072 / 2_400_000
    clean = estimate_timing(_arrivals(600, None), fs, 0.1, buf_s / 2)
    assert clean.valid
    assert not clean.suspected_loss
    lossy = estimate_timing(_arrivals(600, 5000), fs, 0.1, buf_s / 2)
    assert lossy.suspected_loss
    assert lossy.max_step_s == pytest.approx(buf_s, rel=0.05)


def test_timing_uncertainty_grows_with_the_measured_scatter() -> None:
    fs = 2_400_000
    steady = estimate_timing(_arrivals(20, None), fs, 0.1, 0.027)
    arrivals = _arrivals(20, None)
    noisy_times = [
        t + (30_000_000 if (i // 18) % 2 else 0) for i, t in enumerate(arrivals.arrival_ns)
    ]
    noisy = estimate_timing(BufferArrivals(noisy_times, arrivals.cumulative_samples), fs, 0.1, 0.5)
    assert noisy.uncertainty_s > steady.uncertainty_s


def test_synthetic_iq_helper_produces_in_range_bytes() -> None:
    iq = np.array([1.0 + 1.0j, -1.0 - 1.0j, 0.0 + 0.0j], dtype=np.complex64)
    assert list(iq_to_u8_bytes(iq)) == [255, 255, 0, 0, 128, 128]
