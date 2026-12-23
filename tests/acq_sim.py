"""Deterministic stand-ins for the RTL-SDR: no hardware, no real-time waiting.

``FakeSource`` feeds a *list of buffers* with exactly specified arrival times (for recorder-level
tests). ``SimulatedRadio`` is pumped by the controller's fake clock (for whole-session tests):
every ``clock.sleep`` delivers the buffers that would have arrived meanwhile, so a 30 s session
runs in milliseconds and the timeline is exact.
"""

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
from numpy.typing import NDArray

from tests.sim import START_WALL, ManualClock
from tests.synthetic import TEST_FS
from thought_experiment.acquisition import AcquisitionError, DeviceReport, DeviceSettings


def iq_to_u8_bytes(iq: NDArray[np.complex64]) -> bytes:
    """Interleaved unsigned 8-bit I,Q exactly as librtlsdr delivers them."""
    scaled = np.stack([iq.real, iq.imag], axis=1) * 127.5 + 127.5
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8).tobytes()


def device_report(settings: DeviceSettings, **overrides: object) -> DeviceReport:
    """A read-back identical to the request unless overridden (a mismatch must be refused)."""
    values: dict[str, object] = {
        "driver": "fake",
        "device_name": "Simulated RTL-SDR",
        "usb_manufacturer": None,
        "usb_product": None,
        "usb_serial": None,
        "tuner_type": "R820T",
        "center_frequency_hz": settings.center_frequency_hz,
        "sample_rate_hz": settings.sample_rate_hz,
        "gain_tenth_db": settings.gain_tenth_db,
        "supported_gains_tenth_db": [settings.gain_tenth_db],
        "agc_enabled": False,
        "bias_tee_enabled": False,
        "direct_sampling": 0,
    }
    values.update(overrides)
    return DeviceReport(**values)  # type: ignore[arg-type]


class StepClock:
    """Clock that the fake source sets to each buffer's arrival time."""

    def __init__(self, mono_ns: int = 1_000_000_000) -> None:
        self.mono = mono_ns

    def monotonic_ns(self) -> int:
        return self.mono

    def wall_local(self) -> datetime:
        return START_WALL

    def wall_utc(self) -> datetime:
        return START_WALL.replace(tzinfo=UTC)


class FakeSource:
    """Delivers ``buffers`` with arrival ``t0 + cumulative/fs * (1 + ppm) + latency``."""

    def __init__(
        self,
        clock: StepClock,
        buffers: Sequence[bytes],
        *,
        sample_rate: int,
        latency_s: float = 0.004,
        ppm: float = 0.0,
        lost: frozenset[int] = frozenset(),
        report: dict[str, object] | None = None,
        after_first: Callable[[], None] | None = None,
    ) -> None:
        self.clock, self.buffers, self.fs = clock, list(buffers), sample_rate
        self.latency_s, self.ppm, self.lost = latency_s, ppm, lost
        self.report, self.after_first = report or {}, after_first
        self.delivered = threading.Event()  # all buffers were handed over
        self.cancelled = threading.Event()
        self.closed = False
        self.settings: DeviceSettings | None = None
        self.t0_ns = 0

    def configure(self, settings: DeviceSettings) -> DeviceReport:
        self.settings = settings
        return device_report(settings, **self.report)

    def stream(self, on_buffer: Callable[[bytes], None]) -> None:
        self.t0_ns = self.clock.mono
        samples = 0
        for k, data in enumerate(self.buffers):
            if self.cancelled.is_set():
                break
            samples += len(data) // 2  # the radio's own sample count keeps running if lost
            if k in self.lost:
                continue
            seconds = samples / self.fs * (1 + self.ppm * 1e-6) + self.latency_s
            self.clock.mono = self.t0_ns + round(seconds * 1e9)
            on_buffer(data)
            if k == 0 and self.after_first is not None:
                self.after_first()
        self.delivered.set()
        self.cancelled.wait(30)

    def cancel(self) -> None:
        self.cancelled.set()

    def close(self) -> None:
        self.closed = True


class GatedFile:
    """File whose bulk writes block until ``gate`` is set (a slow disk)."""

    def __init__(self, path: Path, gate: threading.Event, started: threading.Event) -> None:
        self._file = path.open("xb")
        self._gate, self._started = gate, started

    def write(self, data: bytes) -> int:
        if len(data) > 1024:
            self._started.set()
            self._gate.wait(30)
        return self._file.write(data)

    def __getattr__(self, name: str) -> object:
        return getattr(self._file, name)


class FailingFile:
    """File that raises ``OSError(ENOSPC)`` once ``capacity`` bytes were written."""

    def __init__(self, path: Path, capacity: int) -> None:
        self._file = path.open("xb")
        self._capacity, self._written = capacity, 0

    def write(self, data: bytes) -> int:
        if self._written + len(data) > self._capacity:
            raise OSError(28, "No space left on device")
        self._written += len(data)
        return self._file.write(data)

    def __getattr__(self, name: str) -> object:
        return getattr(self._file, name)


Opener = Callable[[Path], BinaryIO]


def gated_opener(gate: threading.Event, started: threading.Event) -> Opener:
    return lambda path: cast(BinaryIO, GatedFile(path, gate, started))


def failing_opener(capacity: int) -> Opener:
    return lambda path: cast(BinaryIO, FailingFile(path, capacity))


# --------------------------------------------------------------------------------------
# Whole-session simulation
# --------------------------------------------------------------------------------------


class RadioClock(ManualClock):
    """``sleep`` delivers the radio's buffers up to the new time (and may simulate Ctrl-C)."""

    def __init__(self, wall: datetime = START_WALL) -> None:
        super().__init__(wall=wall)
        self.radio: SimulatedRadio | None = None
        self.interrupt_at_ns: int | None = None

    def sleep(self, seconds: float) -> None:
        target = self.mono + round(seconds * 1e9)
        if self.radio is not None:
            self.radio.pump(target)
        self.mono = target
        if self.interrupt_at_ns is not None and target >= self.interrupt_at_ns:
            raise KeyboardInterrupt


class SimulatedRadio:
    """Receiver whose buffers are produced on demand from ``signal(first_sample, n)``."""

    def __init__(
        self,
        clock: RadioClock,
        signal: Callable[[int, int], NDArray[np.complex64]],
        *,
        latency_s: float = 0.004,
        lost: frozenset[int] = frozenset(),
        configure_error: str | None = None,
    ) -> None:
        self.clock, self.signal, self.latency_s, self.lost = clock, signal, latency_s, lost
        self.configure_error = configure_error
        self.t0_ns = 0
        self.closed = False
        self.sample_rate = TEST_FS
        self._buffer_samples = 0
        self._k = 0
        self._callback: Callable[[bytes], None] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        clock.radio = self

    def configure(self, settings: DeviceSettings) -> DeviceReport:
        if self.configure_error is not None:
            raise AcquisitionError(self.configure_error)
        self.sample_rate = settings.sample_rate_hz
        self._buffer_samples = settings.buffer_samples
        return device_report(settings)

    def _arrival_ns(self, k: int) -> int:
        return self.t0_ns + round(
            ((k + 1) * self._buffer_samples / self.sample_rate + self.latency_s) * 1e9
        )

    def _deliver_next(self) -> None:
        k, self._k = self._k, self._k + 1
        if k in self.lost or self._callback is None:
            return
        self.clock.mono = self._arrival_ns(k)
        self._callback(iq_to_u8_bytes(self.signal(k * self._buffer_samples, self._buffer_samples)))

    def stream(self, on_buffer: Callable[[bytes], None]) -> None:
        with self._lock:
            self.t0_ns = self.clock.mono
            self._callback = on_buffer
            self._deliver_next()
        self._stop.wait(60)

    def pump(self, until_ns: int) -> None:
        with self._lock:
            while (
                self._callback is not None
                and not self._stop.is_set()
                and self._arrival_ns(self._k) <= until_ns
            ):
                self._deliver_next()

    def cancel(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.closed = True
