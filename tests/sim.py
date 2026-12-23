"""Deterministic simulation of an Experiment-002 session: fake clock, scripted operator, IQ."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tests.synthetic import TEST_FS, complex_noise, complex_tone, write_iq_wav
from thought_experiment.alignment import actual_interval_timings
from thought_experiment.controller import SessionController
from thought_experiment.registry import create_experiment
from thought_experiment.schedule import IntervalKind, ProtocolConfig, Task
from thought_experiment.session import (
    CueMode,
    Environment,
    Session,
    SessionBundle,
    SessionKind,
    create_session,
    load_session,
)

EXPERIMENT = "experiment-002"
START_WALL = datetime(2026, 12, 24, 10, 0, 0)
FULL_ENV = Environment(
    receiver_position="desk, fixed",
    antenna_position="tripod, fixed",
    router_status="nearby and active",
    phone_status="off, in another room",
    computer_position="2 m from antenna",
    subject_position="seated 1 m from antenna",
    center_frequency_hz=150e6,
    receiver_gain_db=25.4,
    sample_rate_hz=TEST_FS,
)
# Short protocol so synthetic recordings stay small: 4 trials, 0.75 s guard, 2.5 s task windows.
SMALL_PROTOCOL = ProtocolConfig(
    trials_per_task=2,
    task_seconds=4.0,
    rest_seconds=1.0,
    setup_seconds=2.0,
    cooldown_seconds=2.0,
    sync_uncertainty_s=0.5,
    transition_exclusion_s=0.25,
    min_analysis_window_s=2.0,
)
TONE_HZ = 8_000.0
TONE_AMPLITUDE = 0.05
NOISE_SIGMA2 = 1e-4
START_LATENCY_S = 0.3  # SDR++ Record pressed this long before Enter in the controller
STOP_LATENCY_S = 0.4


class ManualClock:
    """Clock that only moves when told to (``sleep`` advances it exactly)."""

    def __init__(self, mono_ns: int = 5_000_000_000, wall: datetime = START_WALL) -> None:
        self.mono = mono_ns
        self._mono0 = mono_ns
        self._wall0 = wall

    def advance(self, seconds: float) -> None:
        self.mono += round(seconds * 1e9)

    def monotonic_ns(self) -> int:
        return self.mono

    def wall_local(self) -> datetime:
        return self._wall0 + timedelta(microseconds=(self.mono - self._mono0) / 1e3)

    def wall_utc(self) -> datetime:
        return self.wall_local().replace(tzinfo=UTC)

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)


@dataclass
class ScriptedOperator:
    """Answers prompts in order; simulates reaction delays before the marks are 'pressed'."""

    clock: ManualClock
    answers: list[str]
    start_latency_s: float = START_LATENCY_S
    stop_latency_s: float = STOP_LATENCY_S
    raise_on: str | None = None  # substring of a prompt at which Ctrl-C is simulated

    def __post_init__(self) -> None:
        self.shown: list[str] = []
        self.prompts: list[str] = []

    def prompt(self, text: str) -> str:
        self.prompts.append(text)
        if self.raise_on is not None and self.raise_on in text:
            raise KeyboardInterrupt
        if "record-start mark" in text:
            self.clock.advance(self.start_latency_s)
        if "Stop the SDR++" in text:
            self.clock.advance(self.stop_latency_s)
        return self.answers.pop(0) if self.answers else ""

    def emit(self, text: str) -> None:
        self.shown.append(text)


def make_experiment(tmp_path: Path) -> tuple[Path, Path, Path]:
    data, processed, results = tmp_path / "raw", tmp_path / "processed", tmp_path / "results"
    create_experiment(data, EXPERIMENT, description="test")
    return data, processed, results


def prepare(
    tmp_path: Path,
    *,
    kind: SessionKind = SessionKind.PARTICIPANT,
    seed: int = 1,
    cue_mode: CueMode = CueMode.TERMINAL,
    environment: Environment = FULL_ENV,
    protocol: ProtocolConfig = SMALL_PROTOCOL,
    session_id: str | None = None,
) -> SessionBundle:
    data, processed, _ = tmp_path / "raw", tmp_path / "processed", tmp_path / "results"
    if not (data / EXPERIMENT).exists():
        make_experiment(tmp_path)
    return create_session(
        data,
        processed,
        EXPERIMENT,
        kind=kind,
        seed=seed,
        protocol=protocol,
        cue_mode=cue_mode,
        environment=environment,
        session_id=session_id,
    )


def run_session(
    tmp_path: Path,
    bundle: SessionBundle,
    *,
    clock: ManualClock | None = None,
    operator: ScriptedOperator | None = None,
) -> tuple[Session, ManualClock, ScriptedOperator]:
    clock = clock or ManualClock()
    operator = operator or ScriptedOperator(clock, ["begin"])
    controller = SessionController(
        bundle=bundle,
        processed_root=tmp_path / "processed",
        clock=clock,
        prompt=operator.prompt,
        emit=operator.emit,
    )
    return controller.run(), clock, operator


def synth_iq(
    bundle: SessionBundle,
    *,
    seed: int = 1,
    start_latency_s: float = START_LATENCY_S,
    stop_latency_s: float = STOP_LATENCY_S,
    burst_in_guards: bool = False,
    tone_by_task: bool = True,
) -> NDArray[np.complex64]:
    """IQ whose content follows the *actual* task timing.

    Task A carries a +8 kHz tone, task B a -8 kHz tone, shifted by the operator's start latency
    (sample 0 happened ``start_latency_s`` before the record-start mark). With
    ``burst_in_guards`` a strong +12 kHz burst fills the guard region at the start of each task.
    """
    timings = actual_interval_timings(bundle)
    stop_span = (
        bundle.session.events[-1].monotonic_ns - bundle.session.events[0].monotonic_ns
    ) / 1e9
    duration = stop_span + start_latency_s - stop_latency_s
    n = round(duration * TEST_FS)
    iq = complex_noise(n, NOISE_SIGMA2, seed=seed).astype(np.complex64)
    protocol = bundle.schedule.protocol
    guard = protocol.guard_s
    for timing in timings:
        if timing.interval.kind is not IntervalKind.TASK or timing.interval.task is None:
            continue
        first = round((timing.start_s + start_latency_s) * TEST_FS)
        last = round((timing.end_s + start_latency_s) * TEST_FS)
        if tone_by_task:
            freq = TONE_HZ if timing.interval.task is Task.A else -TONE_HZ
            iq[first:last] += complex_tone(last - first, freq, TONE_AMPLITUDE)
        if burst_in_guards:
            # In *file* coordinates under the assumed mapping (sample 0 == mark): strictly inside
            # the margin that the guarded window discards at each edge.
            edge = round(guard * TEST_FS) - 50
            nominal_first = round(timing.start_s * TEST_FS)
            nominal_last = round(timing.end_s * TEST_FS)
            iq[nominal_first : nominal_first + edge] += complex_tone(edge, 12_000.0, 0.2)
            iq[nominal_last - edge : nominal_last] += complex_tone(edge, 12_000.0, 0.2)
    return iq


def sdrpp_name(bundle: SessionBundle, center_hz: int = 150_000_000) -> str:
    start = bundle.session.events[0].wall_local
    stamp = datetime.fromisoformat(start).replace(microsecond=0) - timedelta(seconds=0)
    return f"baseband_{center_hz}Hz_{stamp:%H-%M-%S_%d-%m-%Y}.wav"


def write_session_recording(
    directory: Path,
    bundle: SessionBundle,
    *,
    seed: int = 1,
    name: str | None = None,
    burst_in_guards: bool = False,
    sample_rate: int = TEST_FS,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    iq = synth_iq(bundle, seed=seed, burst_in_guards=burst_in_guards)
    return write_iq_wav(directory / (name or sdrpp_name(bundle)), iq, sample_rate=sample_rate)


def completed_session(
    tmp_path: Path,
    *,
    seed: int = 1,
    kind: SessionKind = SessionKind.PARTICIPANT,
    session_id: str | None = None,
    wall: datetime = START_WALL,
) -> SessionBundle:
    bundle = prepare(tmp_path, seed=seed, kind=kind, session_id=session_id)
    _, _, _ = run_session(tmp_path, bundle, clock=ManualClock(wall=wall))
    return load_session(tmp_path / "processed", EXPERIMENT, bundle.session.session_id)
