"""Minimal ``ctypes`` binding to the installed Osmocom ``librtlsdr`` (receive only).

Only receiving calls are bound: nothing here can transmit (the RTL2832U cannot). The library
delivers *unsigned 8-bit* samples, interleaved ``I, Q, I, Q, ...`` (``0`` and ``255`` are the ADC
rails, mid-scale is 127.5). The driver offers no per-buffer timestamp or sequence number, so
lost buffers cannot be seen directly (see ``acquisition.py`` for how loss is detected).

The library is located with ``ctypes.util.find_library("rtlsdr")``; nothing is installed or
modified. Opening a device that another program (e.g. SDR++) is using fails with an explicit
error.
"""

import ctypes
import ctypes.util
from collections.abc import Callable
from ctypes import CDLL, POINTER, c_char_p, c_int, c_uint32, c_void_p

from thought_experiment.acquisition import (
    AcquisitionError,
    DeviceReport,
    DeviceSettings,
)

_CALLBACK = ctypes.CFUNCTYPE(None, c_void_p, c_uint32, c_void_p)
_TUNER_NAMES = {
    0: "unknown",
    1: "E4000",
    2: "FC0012",
    3: "FC0013",
    4: "FC2580",
    5: "R820T",
    6: "R828D",
}
_BUSY_HINT = "Close SDR++ (or any other program using the receiver) and try again."


def _load() -> CDLL:
    name = ctypes.util.find_library("rtlsdr")
    if name is None:
        raise AcquisitionError("librtlsdr was not found by the dynamic loader.")
    lib = CDLL(name)
    lib.rtlsdr_get_device_count.restype = c_uint32
    lib.rtlsdr_get_device_name.restype = c_char_p
    lib.rtlsdr_get_device_name.argtypes = [c_uint32]
    lib.rtlsdr_open.argtypes = [POINTER(c_void_p), c_uint32]
    lib.rtlsdr_close.argtypes = [c_void_p]
    lib.rtlsdr_get_usb_strings.argtypes = [c_void_p, c_char_p, c_char_p, c_char_p]
    lib.rtlsdr_get_tuner_type.argtypes = [c_void_p]
    lib.rtlsdr_set_center_freq.argtypes = [c_void_p, c_uint32]
    lib.rtlsdr_get_center_freq.argtypes = [c_void_p]
    lib.rtlsdr_get_center_freq.restype = c_uint32
    lib.rtlsdr_set_sample_rate.argtypes = [c_void_p, c_uint32]
    lib.rtlsdr_get_sample_rate.argtypes = [c_void_p]
    lib.rtlsdr_get_sample_rate.restype = c_uint32
    lib.rtlsdr_set_tuner_gain_mode.argtypes = [c_void_p, c_int]
    lib.rtlsdr_set_tuner_gain.argtypes = [c_void_p, c_int]
    lib.rtlsdr_get_tuner_gain.argtypes = [c_void_p]
    lib.rtlsdr_get_tuner_gains.argtypes = [c_void_p, POINTER(c_int)]
    lib.rtlsdr_set_agc_mode.argtypes = [c_void_p, c_int]
    lib.rtlsdr_set_direct_sampling.argtypes = [c_void_p, c_int]
    lib.rtlsdr_set_bias_tee.argtypes = [c_void_p, c_int]
    lib.rtlsdr_reset_buffer.argtypes = [c_void_p]
    lib.rtlsdr_read_async.argtypes = [c_void_p, _CALLBACK, c_void_p, c_uint32, c_uint32]
    lib.rtlsdr_cancel_async.argtypes = [c_void_p]
    return lib


class RtlSdrSource:
    """An opened RTL-SDR (``SampleSource`` implementation backed by ``librtlsdr``)."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = _load()
        self._index = device_index
        self._handle = c_void_p()
        self._buffer_bytes = 0
        self._buffer_count = 0
        self._callback: object | None = None  # keeps the ctypes trampoline alive
        count = int(self._lib.rtlsdr_get_device_count())
        if device_index >= count:
            raise AcquisitionError(f"No RTL-SDR device {device_index} (found {count}).")
        status = int(self._lib.rtlsdr_open(ctypes.byref(self._handle), device_index))
        if status != 0:
            raise AcquisitionError(
                f"rtlsdr_open failed (code {status}). {_BUSY_HINT} Also check USB permissions."
            )

    def _call(self, what: str, status: int) -> None:
        if status < 0:
            raise AcquisitionError(f"{what} failed (librtlsdr code {status}).")

    def configure(self, settings: DeviceSettings) -> DeviceReport:
        lib, handle = self._lib, self._handle
        self._call("set_direct_sampling(0)", int(lib.rtlsdr_set_direct_sampling(handle, 0)))
        self._call("set_bias_tee(off)", int(lib.rtlsdr_set_bias_tee(handle, 0)))
        self._call(
            "set_sample_rate", int(lib.rtlsdr_set_sample_rate(handle, settings.sample_rate_hz))
        )
        self._call(
            "set_center_freq", int(lib.rtlsdr_set_center_freq(handle, settings.center_frequency_hz))
        )
        self._call("set_tuner_gain_mode(manual)", int(lib.rtlsdr_set_tuner_gain_mode(handle, 1)))
        self._call("set_agc_mode(off)", int(lib.rtlsdr_set_agc_mode(handle, 0)))
        n_gains = int(lib.rtlsdr_get_tuner_gains(handle, None))
        gains = (c_int * max(n_gains, 0))()
        if n_gains > 0:
            lib.rtlsdr_get_tuner_gains(handle, gains)
        supported = [int(g) for g in gains]
        if settings.gain_tenth_db not in supported:
            raise AcquisitionError(
                f"Gain {settings.gain_tenth_db / 10:g} dB is not offered by this tuner "
                f"(supported tenth-dB values: {supported})."
            )
        self._call("set_tuner_gain", int(lib.rtlsdr_set_tuner_gain(handle, settings.gain_tenth_db)))
        self._call("reset_buffer", int(lib.rtlsdr_reset_buffer(handle)))
        manufacturer, product, serial = (ctypes.create_string_buffer(256) for _ in range(3))
        usb_ok = int(lib.rtlsdr_get_usb_strings(handle, manufacturer, product, serial)) == 0
        self._buffer_bytes, self._buffer_count = settings.buffer_bytes, settings.buffer_count
        return DeviceReport(
            driver="librtlsdr (Osmocom) via ctypes",
            device_name=(lib.rtlsdr_get_device_name(self._index) or b"").decode(errors="replace"),
            usb_manufacturer=manufacturer.value.decode(errors="replace") if usb_ok else None,
            usb_product=product.value.decode(errors="replace") if usb_ok else None,
            usb_serial=serial.value.decode(errors="replace") if usb_ok else None,
            tuner_type=_TUNER_NAMES.get(int(lib.rtlsdr_get_tuner_type(handle)), "unknown"),
            center_frequency_hz=int(lib.rtlsdr_get_center_freq(handle)),
            sample_rate_hz=int(lib.rtlsdr_get_sample_rate(handle)),
            gain_tenth_db=int(lib.rtlsdr_get_tuner_gain(handle)),
            supported_gains_tenth_db=supported,
            agc_enabled=False,
            bias_tee_enabled=False,
            direct_sampling=0,
        )

    def stream(self, on_buffer: Callable[[bytes], None]) -> None:
        def trampoline(buf: int | None, length: int, _ctx: int | None) -> None:
            on_buffer(ctypes.string_at(buf, length) if buf else b"")

        callback = _CALLBACK(trampoline)
        self._callback = callback
        status = int(
            self._lib.rtlsdr_read_async(
                self._handle, callback, None, self._buffer_count, self._buffer_bytes
            )
        )
        if status < 0:
            raise AcquisitionError(f"rtlsdr_read_async ended with error code {status}.")

    def cancel(self) -> None:
        self._lib.rtlsdr_cancel_async(self._handle)

    def close(self) -> None:
        if self._handle:
            self._lib.rtlsdr_close(self._handle)
            self._handle = c_void_p()
