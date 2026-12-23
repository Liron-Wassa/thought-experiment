"""Direct, bounded, streaming IQ acquisition with measured (not assumed) timing.

Data path::

    librtlsdr async thread --callback--> bounded queue --writer thread--> 8-bit WAV (.part)

* The callback only stamps the arrival time (monotonic clock), copies the buffer and enqueues
  it. If the queue is full the buffer is *dropped on purpose*, counted exactly, and a gap of the
  right length (filled with mid-scale bytes) is written in its place so that sample index <->
  time stays consistent. Any such gap makes the recording unfit for analysis.
* Samples are stored unchanged: unsigned 8-bit, interleaved I then Q, in a stereo WAV
  (``wave`` module). 8 bits is the receiver's native resolution, so storage is lossless, uses
  half the disk bandwidth of 16 bit, and keeps a 10-minute recording under the 4 GiB WAV limit.
* The file is written as ``<name>.wav.part`` and only given its final name when complete; it is
  never overwritten and never deleted by this module. ``<name>.wav.acquisition.json`` (created
  exclusively) records the device read-back, every timing event, the arrival time of every
  buffer, gaps and per-second host activity.

Timing (what is measured and what is assumed)
---------------------------------------------
The driver gives no timestamps, so the only observable is *when each buffer reached Python*
(``a_k``) together with the cumulative number of samples ``N_k``. ``a_k - N_k/fs`` equals the
(unknown) time of sample 0 plus a non-negative delivery latency. The lower envelope of that
series (the minimum per second) is fitted with a line: its slope is the sample-clock error
relative to the monotonic clock (measured), its intercept is the time of sample 0 plus the
*minimum* delivery latency. The minimum latency cannot be observed; it is bounded by an
**assumed** ``latency_bound_s`` (default 0.1 s). The reported uncertainty is half that bound plus
the measured scatter of the envelope. An unexplained step of the envelope between consecutive
seconds (a lost USB buffer shifts it by one buffer duration), a large fit residual or an
implausible clock error mark the recording as having *suspected lost samples*. None of this
has been validated against an independent timing reference.
"""

import contextlib
import io
import json
import os
import queue
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Protocol

import numpy as np

from thought_experiment.io.summary_writer import to_jsonable
from thought_experiment.strict_table import StrictTable

SCHEMA_VERSION = 1
FILL_BYTE = 128  # mid-scale; used only inside recorded gaps
DEFAULT_BUFFER_BYTES = 262_144
MAX_CLOCK_ERROR_PPM = 200.0  # measured here: 45-70 ppm; losses are caught by the step test
SIDECAR_SUFFIX = ".acquisition.json"
PART_SUFFIX = ".part"
FORMAT_NOTE = (
    "WAV, 2 channels, unsigned 8-bit, interleaved I then Q exactly as delivered by librtlsdr; "
    "normalised value = (byte - 127.5) / 127.5; bytes 0 and 255 are the ADC rails."
)
_MAX_WAV_BYTES = 4_000_000_000


class AcquisitionError(ValueError):
    """The acquisition could not start, failed while running, or produced unusable data."""


class Termination(StrEnum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    LIMIT_REACHED = "limit_reached"
    ERROR = "error"


@dataclass(frozen=True)
class DeviceSettings:
    center_frequency_hz: int = 150_000_000
    sample_rate_hz: int = 2_400_000
    gain_tenth_db: int = 254  # 25.4 dB
    device_index: int = 0
    buffer_bytes: int = (
        DEFAULT_BUFFER_BYTES  # 131072 samples = 54.6 ms at 2.4 MS/s; multiple of 512
    )
    buffer_count: int = 15

    def __post_init__(self) -> None:
        if self.center_frequency_hz <= 0 or self.sample_rate_hz <= 0 or self.device_index < 0:
            raise AcquisitionError("Frequency, sample rate must be > 0 and device index >= 0.")
        if self.buffer_bytes <= 0 or self.buffer_bytes % 512 != 0 or self.buffer_count < 1:
            raise AcquisitionError("buffer_bytes must be a positive multiple of 512.")

    @property
    def buffer_samples(self) -> int:
        return self.buffer_bytes // 2

    @property
    def buffer_seconds(self) -> float:
        return self.buffer_samples / self.sample_rate_hz


@dataclass(frozen=True)
class DeviceReport:
    """What the driver reported *after* configuration (read back, not echoed)."""

    driver: str
    device_name: str
    usb_manufacturer: str | None
    usb_product: str | None
    usb_serial: str | None
    tuner_type: str
    center_frequency_hz: int
    sample_rate_hz: int
    gain_tenth_db: int
    supported_gains_tenth_db: list[int]
    agc_enabled: bool
    bias_tee_enabled: bool
    direct_sampling: int


@dataclass(frozen=True)
class RecorderSettings:
    queue_buffers: int = 64
    max_seconds: float = 600.0
    latency_bound_s: float = 0.1  # ASSUMED bound on the minimum delivery latency
    gap_residual_threshold_s: float | None = None  # default: half a buffer duration
    start_timeout_s: float = 5.0
    join_timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if self.queue_buffers < 1 or not 0 < self.max_seconds <= 800:
            raise AcquisitionError("queue_buffers >= 1 and 0 < max_seconds <= 800 required.")
        if not self.latency_bound_s > 0:
            raise AcquisitionError("latency_bound_s must be > 0.")


class SampleSource(Protocol):
    def configure(self, settings: DeviceSettings) -> DeviceReport: ...
    def stream(self, on_buffer: Callable[[bytes], None]) -> None: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...


class MonotonicClock(Protocol):
    def monotonic_ns(self) -> int: ...
    def wall_utc(self) -> datetime: ...
    def wall_local(self) -> datetime: ...


# --------------------------------------------------------------------------------------
# Timing model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferArrivals:
    arrival_ns: list[int]
    cumulative_samples: list[int]  # samples delivered by the driver, including this buffer


@dataclass(frozen=True)
class TimingModel:
    valid: bool
    reason: str | None
    sample0_monotonic_ns: int
    effective_sample_rate_hz: float
    clock_error_ppm: float
    latency_bound_s: float  # assumed
    residual_std_s: float  # measured scatter of the lower envelope
    max_abs_residual_s: float
    max_step_s: float  # largest jump of the envelope between consecutive seconds
    uncertainty_s: float  # meaningless (0.0) when ``valid`` is false
    suspected_loss: bool
    n_groups: int


def estimate_timing(
    arrivals: BufferArrivals,
    sample_rate_hz: float,
    latency_bound_s: float,
    gap_threshold_s: float,
) -> TimingModel:
    """Fit the lower envelope of ``a_k - N_k/fs`` (see the module docstring)."""

    def invalid(reason: str) -> TimingModel:
        first = arrivals.arrival_ns[0] if arrivals.arrival_ns else 0
        return TimingModel(
            False, reason, first, sample_rate_hz, 0.0, latency_bound_s,
            0.0, 0.0, 0.0, 0.0, False, 0,
        )  # fmt: skip

    if len(arrivals.arrival_ns) != len(arrivals.cumulative_samples) or not arrivals.arrival_ns:
        return invalid("no buffers were received")
    t = (np.asarray(arrivals.arrival_ns, dtype=np.float64) - arrivals.arrival_ns[0]) / 1e9
    n = np.asarray(arrivals.cumulative_samples, dtype=np.float64) / sample_rate_hz
    offset = t - n
    groups = np.floor(n).astype(np.int64)
    xs: list[float] = []
    ys: list[float] = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        best = idx[int(np.argmin(offset[idx]))]
        xs.append(float(n[best]))
        ys.append(float(offset[best]))
    if len(xs) < 3:
        return invalid("fewer than 3 s of data; the clock error cannot be estimated")
    x, y = np.asarray(xs), np.asarray(ys)
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    resid = y - (intercept + slope * x)
    std = float(np.std(resid, ddof=1))
    worst = float(np.max(np.abs(resid)))
    ppm = slope * 1e6
    # A lost USB buffer shifts the whole envelope by one buffer duration from then on. Over a
    # long recording the line fit absorbs much of such a step, so look at the jump itself.
    jumps = np.diff(y)
    step = float(np.max(np.abs(jumps - np.median(jumps)))) if jumps.size else 0.0
    uncertainty = latency_bound_s / 2 + max(3 * std, worst)
    sample0_s = intercept - latency_bound_s / 2  # relative to the first arrival
    sample0_ns = arrivals.arrival_ns[0] + round(sample0_s * 1e9)
    return TimingModel(
        valid=True,
        reason=None,
        sample0_monotonic_ns=sample0_ns,
        effective_sample_rate_hz=sample_rate_hz / (1.0 + slope),
        clock_error_ppm=ppm,
        latency_bound_s=latency_bound_s,
        residual_std_s=std,
        max_abs_residual_s=worst,
        max_step_s=step,
        uncertainty_s=uncertainty,
        suspected_loss=max(worst, step) > gap_threshold_s or abs(ppm) > MAX_CLOCK_ERROR_PPM,
        n_groups=len(xs),
    )


def sample_index_at(model: TimingModel, monotonic_ns: int) -> float:
    """Sample index (fractional) that was being captured at ``monotonic_ns``."""
    return (monotonic_ns - model.sample0_monotonic_ns) / 1e9 * model.effective_sample_rate_hz


# --------------------------------------------------------------------------------------
# Sidecar record
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gap:
    start_sample: int
    n_samples: int


@dataclass(frozen=True)
class HostSecond:
    """Host-side activity during one second of the recording (a confound diagnostic)."""

    second: int
    max_queue_depth: int
    max_write_ms: float
    cpu_fraction: float


@dataclass(frozen=True)
class AcquisitionRecord:
    schema_version: int
    file_name: str
    wav_finalized: bool
    format_note: str
    device: DeviceReport
    requested: DeviceSettings
    recorder: RecorderSettings
    termination: Termination
    error: str | None
    started_wall_local: str
    started_wall_utc: str
    stream_requested_ns: int
    first_buffer_ns: int | None
    last_buffer_ns: int | None
    stop_requested_ns: int | None
    stopped_ns: int | None
    n_samples_written: int
    n_samples_from_driver: int
    n_buffers: int
    gaps: list[Gap]
    arrivals: BufferArrivals
    timing: TimingModel
    host_activity: list[HostSecond]

    @property
    def dropped_samples(self) -> int:
        return sum(g.n_samples for g in self.gaps)


def sidecar_path(wav: Path) -> Path:
    return wav.with_name(wav.name + SIDECAR_SUFFIX)


def _parse_device(t: StrictTable) -> DeviceReport:
    report = DeviceReport(
        driver=t.require_str("driver"),
        device_name=t.require_str("device_name"),
        usb_manufacturer=t.nullable_str("usb_manufacturer"),
        usb_product=t.nullable_str("usb_product"),
        usb_serial=t.nullable_str("usb_serial"),
        tuner_type=t.require_str("tuner_type"),
        center_frequency_hz=t.require_int("center_frequency_hz"),
        sample_rate_hz=t.require_int("sample_rate_hz"),
        gain_tenth_db=t.require_int("gain_tenth_db"),
        supported_gains_tenth_db=t.require_int_list("supported_gains_tenth_db"),
        agc_enabled=t.require_bool("agc_enabled"),
        bias_tee_enabled=t.require_bool("bias_tee_enabled"),
        direct_sampling=t.require_int("direct_sampling"),
    )
    t.finish()
    return report


def parse_acquisition_record(value: object) -> AcquisitionRecord:
    t = StrictTable.from_object(value, "acquisition", AcquisitionError)
    req = t.require_table("requested")
    requested = DeviceSettings(
        req.require_int("center_frequency_hz"),
        req.require_int("sample_rate_hz"),
        req.require_int("gain_tenth_db"),
        req.require_int("device_index"),
        req.require_int("buffer_bytes"),
        req.require_int("buffer_count"),
    )
    req.finish()
    rec = t.require_table("recorder")
    recorder = RecorderSettings(
        rec.require_int("queue_buffers"),
        rec.require_float("max_seconds"),
        rec.require_float("latency_bound_s"),
        rec.nullable_float("gap_residual_threshold_s"),
        rec.require_float("start_timeout_s"),
        rec.require_float("join_timeout_s"),
    )
    rec.finish()
    arr = t.require_table("arrivals")
    arrivals = BufferArrivals(
        arr.require_int_list("arrival_ns"), arr.require_int_list("cumulative_samples")
    )
    arr.finish()
    tm = t.require_table("timing")
    timing = TimingModel(
        tm.require_bool("valid"),
        tm.nullable_str("reason"),
        tm.require_int("sample0_monotonic_ns"),
        tm.require_float("effective_sample_rate_hz"),
        tm.require_float("clock_error_ppm"),
        tm.require_float("latency_bound_s"),
        tm.require_float("residual_std_s"),
        tm.require_float("max_abs_residual_s"),
        tm.require_float("max_step_s"),
        tm.require_float("uncertainty_s"),
        tm.require_bool("suspected_loss"),
        tm.require_int("n_groups"),
    )
    tm.finish()
    gaps = [
        Gap(g.require_int("start_sample"), g.require_int("n_samples"))
        for g in t.require_table_list("gaps")
    ]
    host = [
        HostSecond(h.require_int("second"), h.require_int("max_queue_depth"),
                   h.require_float("max_write_ms"), h.require_float("cpu_fraction"))
        for h in t.require_table_list("host_activity")
    ]  # fmt: skip
    try:
        termination = Termination(t.require_str("termination"))
    except ValueError:
        raise AcquisitionError("Unknown termination value in acquisition record.") from None
    record = AcquisitionRecord(
        schema_version=t.require_int("schema_version"),
        file_name=t.require_str("file_name"),
        wav_finalized=t.require_bool("wav_finalized"),
        format_note=t.require_str("format_note"),
        device=_parse_device(t.require_table("device")),
        requested=requested,
        recorder=recorder,
        termination=termination,
        error=t.nullable_str("error"),
        started_wall_local=t.require_str("started_wall_local"),
        started_wall_utc=t.require_str("started_wall_utc"),
        stream_requested_ns=t.require_int("stream_requested_ns"),
        first_buffer_ns=t.nullable_int("first_buffer_ns"),
        last_buffer_ns=t.nullable_int("last_buffer_ns"),
        stop_requested_ns=t.nullable_int("stop_requested_ns"),
        stopped_ns=t.nullable_int("stopped_ns"),
        n_samples_written=t.require_int("n_samples_written"),
        n_samples_from_driver=t.require_int("n_samples_from_driver"),
        n_buffers=t.require_int("n_buffers"),
        gaps=gaps,
        arrivals=arrivals,
        timing=timing,
        host_activity=host,
    )
    t.finish()
    if record.schema_version != SCHEMA_VERSION:
        raise AcquisitionError(f"Unsupported acquisition schema {record.schema_version}.")
    return record


# --------------------------------------------------------------------------------------
# Recorder
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AcquisitionOutcome:
    wav_path: Path  # final name if finalized, otherwise the ``.part`` file
    sidecar: Path
    record: AcquisitionRecord


@dataclass(frozen=True)
class _GapMarker:
    n_samples: int


def exclusive_binary_opener(path: Path) -> BinaryIO:
    return path.open("xb")


@dataclass
class _HostStats:
    queue_depth: dict[int, int] = field(default_factory=dict[int, int])
    write_ms: dict[int, float] = field(default_factory=dict[int, float])
    cpu: dict[int, float] = field(default_factory=dict[int, float])


class AcquisitionRecorder:
    """One recording: ``start()`` once, ``check()`` while it runs, ``stop()`` exactly once."""

    def __init__(
        self,
        source: SampleSource,
        device: DeviceSettings,
        settings: RecorderSettings,
        clock: MonotonicClock,
        wav_path: Path,
        *,
        opener: Callable[[Path], BinaryIO] = exclusive_binary_opener,
    ) -> None:
        self._source, self._device, self._settings = source, device, settings
        self._clock = clock
        self._final = wav_path
        self._part = wav_path.with_name(wav_path.name + PART_SUFFIX)
        self._opener = opener
        self._queue: queue.Queue[bytes | _GapMarker | None] = queue.Queue(settings.queue_buffers)
        self._error: BaseException | None = None
        self._first_buffer = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._file: BinaryIO | None = None
        self._wav: wave.Wave_write | None = None
        self._report: DeviceReport | None = None
        self._arrival_ns: list[int] = []
        self._cumulative: list[int] = []
        self._pending_drop = 0
        self._gaps: list[Gap] = []
        self._written = 0
        self._host = _HostStats()
        self._stream_requested = 0
        self._stop_requested: int | None = None
        self._wall: tuple[str, str] = ("", "")
        self._limit_reached = False
        self._stopped = False
        self._max_samples = round(settings.max_seconds * device.sample_rate_hz)

    # -- lifecycle -----------------------------------------------------------------------

    def start(self) -> None:
        """Configure the device, open the file and begin streaming; return after buffer 1."""
        try:
            if self._final.exists() or self._part.exists():
                raise AcquisitionError(f"{self._final} (or its .part file) already exists.")
            report = self._source.configure(self._device)
            self._verify_readback(report)
            self._report = report
            self._file = self._opener(self._part)
            wav = wave.open(self._file, "wb")  # noqa: SIM115 - closed in stop()
            wav.setnchannels(2)
            wav.setsampwidth(1)
            wav.setframerate(self._device.sample_rate_hz)
            self._wav = wav
        except (OSError, AcquisitionError) as exc:
            self._source.close()
            raise AcquisitionError(f"Could not start acquisition: {exc}") from exc
        self._wall = (
            self._clock.wall_local().isoformat(timespec="milliseconds"),
            self._clock.wall_utc().isoformat(timespec="milliseconds"),
        )
        self._writer_thread = threading.Thread(target=self._writer, name="iq-writer", daemon=True)
        self._stream_thread = threading.Thread(target=self._stream, name="iq-stream", daemon=True)
        self._writer_thread.start()
        self._stream_requested = self._clock.monotonic_ns()
        self._stream_thread.start()
        arrived = self._first_buffer.wait(self._settings.start_timeout_s)
        if not arrived or self._error:
            self._stop_threads()
            self._release()
            if self._error is not None:
                raise AcquisitionError(f"Acquisition failed while starting: {self._error}")
            raise AcquisitionError(
                f"No samples arrived within {self._settings.start_timeout_s:g} s."
            )

    def _verify_readback(self, report: DeviceReport) -> None:
        wanted = self._device
        problems = [
            f"{name}: requested {want}, device reports {got}"
            for name, want, got in (
                ("center frequency (Hz)", wanted.center_frequency_hz, report.center_frequency_hz),
                ("sample rate (S/s)", wanted.sample_rate_hz, report.sample_rate_hz),
                ("gain (tenth dB)", wanted.gain_tenth_db, report.gain_tenth_db),
            )
            if want != got
        ]
        if report.agc_enabled or report.bias_tee_enabled or report.direct_sampling != 0:
            problems.append("AGC, bias tee or direct sampling is enabled")
        if problems:
            raise AcquisitionError("Device configuration mismatch: " + "; ".join(problems))

    def check(self) -> None:
        """Raise if the acquisition has failed (disk error, device error, limit reached early)."""
        if self._error is not None:
            raise AcquisitionError(f"Acquisition failed: {self._error}") from self._error
        if self._limit_reached:
            raise AcquisitionError("Acquisition stopped: max_seconds reached before the schedule.")

    def stop(self, *, interrupted: bool = False) -> AcquisitionOutcome:
        """Stop streaming, finalise the file and write the sidecar. Call once."""
        if self._stopped:
            raise AcquisitionError("stop() was already called.")
        self._stopped = True
        self._stop_requested = self._clock.monotonic_ns()
        self._stop_threads()
        stopped_ns = self._clock.monotonic_ns()
        finalize_error = self._release()
        if self._error is not None:
            termination, error = Termination.ERROR, str(self._error)
        elif finalize_error is not None:
            termination, error = Termination.ERROR, finalize_error
        elif self._limit_reached:
            termination, error = Termination.LIMIT_REACHED, None
        else:
            termination = Termination.INTERRUPTED if interrupted else Termination.COMPLETED
            error = None
        finalized = False
        if termination in (
            Termination.COMPLETED,
            Termination.INTERRUPTED,
            Termination.LIMIT_REACHED,
        ):
            try:
                os.link(self._part, self._final)  # fails rather than overwrite
                self._part.unlink()
                finalized = True
            except OSError as exc:
                termination, error = Termination.ERROR, f"Could not publish the recording: {exc}"
        record = self._record(termination, error, finalized, stopped_ns)
        side = sidecar_path(self._final)
        with side.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(to_jsonable(record), indent=2, allow_nan=False) + "\n")
        return AcquisitionOutcome(self._final if finalized else self._part, side, record)

    # -- threads -------------------------------------------------------------------------

    def _stream(self) -> None:
        try:
            self._source.stream(self._on_buffer)
        except Exception as exc:
            self._error = self._error or exc
            self._first_buffer.set()

    def _on_buffer(self, data: bytes) -> None:
        try:
            arrival = self._clock.monotonic_ns()
            if len(data) % 2:
                raise AcquisitionError("Odd number of bytes in an I/Q buffer.")
            n = len(data) // 2
            self._arrival_ns.append(arrival)
            self._cumulative.append((self._cumulative[-1] if self._cumulative else 0) + n)
            self._first_buffer.set()
            if self._cumulative[-1] >= self._max_samples:
                self._limit_reached = True
            if self._error is not None:
                self._source.cancel()
                return
            if self._pending_drop and not self._offer(_GapMarker(self._pending_drop)):
                self._pending_drop += n
                if self._limit_reached:
                    self._source.cancel()
                return
            self._pending_drop = 0
            if not self._offer(data):
                self._pending_drop += n
            if self._limit_reached:  # this buffer was still written, so the counts agree
                self._source.cancel()
        except Exception as exc:
            self._error = self._error or exc
            self._first_buffer.set()
            self._source.cancel()

    def _offer(self, item: bytes | _GapMarker) -> bool:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            return False
        return True

    def _writer(self) -> None:
        sample_rate = self._device.sample_rate_hz
        last_cpu = time.process_time()
        try:
            while (item := self._queue.get()) is not None:
                depth = self._queue.qsize() + 1
                started = time.perf_counter()
                if isinstance(item, _GapMarker):
                    self._gaps.append(Gap(self._written, item.n_samples))
                    self._write(bytes([FILL_BYTE]) * (2 * item.n_samples))
                    self._written += item.n_samples
                    continue
                second = self._written // sample_rate
                self._write(item)
                self._written += len(item) // 2
                took_ms = (time.perf_counter() - started) * 1e3
                cpu = time.process_time()
                host = self._host
                host.queue_depth[second] = max(host.queue_depth.get(second, 0), depth)
                host.write_ms[second] = max(host.write_ms.get(second, 0.0), took_ms)
                host.cpu[second] = host.cpu.get(second, 0.0) + (cpu - last_cpu)
                last_cpu = cpu
        except OSError as exc:
            self._error = self._error or exc
            self._source.cancel()

    def _write(self, data: bytes) -> None:
        if self._wav is None:
            raise AcquisitionError("The WAV file is not open.")
        self._wav.writeframes(data)

    def _stop_threads(self) -> None:
        self._source.cancel()
        join = self._settings.join_timeout_s
        if self._stream_thread is not None:
            self._stream_thread.join(join)
            if self._stream_thread.is_alive():
                self._error = self._error or AcquisitionError("The stream thread did not stop.")
        if self._pending_drop:  # buffers dropped at the very end still leave a gap
            with contextlib.suppress(queue.Full):
                self._queue.put(_GapMarker(self._pending_drop), timeout=join)
            self._pending_drop = 0
        if self._writer_thread is not None and self._writer_thread.is_alive():
            with contextlib.suppress(queue.Full):
                self._queue.put(None, timeout=1.0)
            self._writer_thread.join(join)

    def _release(self) -> str | None:
        """Close the WAV (patching its header), fsync and close the file, close the device."""
        problem: str | None = None
        try:
            if self._wav is not None:
                self._wav.close()
            if self._file is not None:
                self._file.flush()
                with contextlib.suppress(AttributeError, io.UnsupportedOperation):
                    os.fsync(self._file.fileno())
                self._file.close()
        except (OSError, wave.Error) as exc:
            problem = f"Could not finalise the WAV file: {exc}"
        self._wav = self._file = None
        self._source.close()
        return problem

    # -- record --------------------------------------------------------------------------

    def _record(
        self, termination: Termination, error: str | None, finalized: bool, stopped_ns: int
    ) -> AcquisitionRecord:
        settings, device = self._settings, self._device
        threshold = settings.gap_residual_threshold_s
        arrivals = BufferArrivals(list(self._arrival_ns), list(self._cumulative))
        model = estimate_timing(
            arrivals,
            float(device.sample_rate_hz),
            settings.latency_bound_s,
            device.buffer_seconds / 2 if threshold is None else threshold,
        )
        host = [
            HostSecond(
                s, self._host.queue_depth[s], self._host.write_ms[s], self._host.cpu.get(s, 0.0)
            )
            for s in sorted(self._host.queue_depth)
        ]
        if self._report is None:
            raise AcquisitionError("Recorder was never configured.")
        return AcquisitionRecord(
            schema_version=SCHEMA_VERSION,
            file_name=self._final.name,
            wav_finalized=finalized,
            format_note=FORMAT_NOTE,
            device=self._report,
            requested=device,
            recorder=settings,
            termination=termination,
            error=error,
            started_wall_local=self._wall[0],
            started_wall_utc=self._wall[1],
            stream_requested_ns=self._stream_requested,
            first_buffer_ns=arrivals.arrival_ns[0] if arrivals.arrival_ns else None,
            last_buffer_ns=arrivals.arrival_ns[-1] if arrivals.arrival_ns else None,
            stop_requested_ns=self._stop_requested,
            stopped_ns=stopped_ns,
            n_samples_written=self._written,
            n_samples_from_driver=arrivals.cumulative_samples[-1]
            if arrivals.cumulative_samples
            else 0,
            n_buffers=len(arrivals.arrival_ns),
            gaps=list(self._gaps),
            arrivals=arrivals,
            timing=model,
            host_activity=host,
        )


# --------------------------------------------------------------------------------------
# Human-readable report (stand-alone hardware test)
# --------------------------------------------------------------------------------------


def format_acquisition_report(outcome: AcquisitionOutcome) -> str:
    """Summarise a finished acquisition: what was measured and what was only assumed."""
    from thought_experiment.io.iq_reader import iter_iq_chunks

    rec = outcome.record
    fs = rec.device.sample_rate_hz
    lines = [
        f"Termination: {rec.termination.value}" + (f" ({rec.error})" if rec.error else ""),
        f"Device: {rec.device.device_name}; tuner {rec.device.tuner_type}; "
        f"{rec.device.center_frequency_hz} Hz, {fs} S/s, {rec.device.gain_tenth_db / 10:g} dB "
        "(read back from the driver)",
        f"Samples written {rec.n_samples_written} ({rec.n_samples_written / fs:.2f} s), delivered "
        f"by driver {rec.n_samples_from_driver}, buffers {rec.n_buffers}",
        f"Dropped samples (known gaps): {rec.dropped_samples} in {len(rec.gaps)} gap(s)",
    ]
    t = rec.timing
    if t.valid:
        lines.append(
            f"Timing: clock error {t.clock_error_ppm:+.2f} ppm, envelope scatter "
            f"{t.residual_std_s * 1e3:.2f} ms (max {t.max_abs_residual_s * 1e3:.2f} ms, largest "
            f"step {t.max_step_s * 1e3:.2f} ms), "
            f"uncertainty of sample 0 +/-{t.uncertainty_s * 1e3:.0f} ms "
            f"(includes an ASSUMED {t.latency_bound_s:g} s delivery-latency bound; NOT validated)"
        )
        lines.append(f"Suspected unexplained sample loss: {'YES' if t.suspected_loss else 'no'}")
    else:
        lines.append(f"Timing model not valid: {t.reason}")
    if rec.host_activity:
        lines.append(
            f"Host: max queue depth {max(h.max_queue_depth for h in rec.host_activity)}"
            f"/{rec.recorder.queue_buffers}, max write "
            f"{max(h.max_write_ms for h in rec.host_activity):.1f} ms"
        )
    if outcome.record.wav_finalized:
        total = clipped = 0
        sums = np.zeros(2)
        squares = np.zeros(2)
        for chunk in iter_iq_chunks(outcome.wav_path):
            total += chunk.size
            clipped += int(
                np.count_nonzero((np.abs(chunk.real) >= 1.0) | (np.abs(chunk.imag) >= 1.0))
            )
            sums += (chunk.real.sum(dtype=np.float64), chunk.imag.sum(dtype=np.float64))
            squares += (
                np.square(chunk.real, dtype=np.float64).sum(),
                np.square(chunk.imag, dtype=np.float64).sum(),
            )
        mean, rms = sums / total, np.sqrt(squares / total)
        lines.append(
            f"Signal (full scale = 1): mean I {mean[0]:+.4f} Q {mean[1]:+.4f}; rms I {rms[0]:.4f} "
            f"Q {rms[1]:.4f}; samples at an ADC rail {100 * clipped / total:.4f} %"
        )
    return "\n".join(lines)
