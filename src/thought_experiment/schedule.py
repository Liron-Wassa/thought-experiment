"""Trial schedule for Experiment 002 (thought-signal pilot): generation, validation, rendering.

The complete schedule is generated *before* recording from a stored integer seed, so the exact
same order can be regenerated and audited. All times are offsets in seconds from the *schedule
origin*, i.e. the moment the operator presses Enter in the controller right after pressing
Record in SDR++ (the "record-start mark"). The origin is **not** sample 0 of the recording: see
``alignment.py`` for how the uncertainty between the two is handled.

Timeline: SETUP, then ``2 * trials_per_task`` trials (TASK, REST, TASK, ...) with a REST between
consecutive tasks, then COOLDOWN.
"""

import itertools
import math
import secrets
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from thought_experiment.strict_table import StrictTable

SCHEMA_VERSION = 1
MAX_GENERATION_ATTEMPTS = 100_000
_EPS = 1e-9


class ScheduleError(ValueError):
    """Invalid protocol parameters, schedule or schedule file."""


class Task(StrEnum):
    A = "A"
    B = "B"


TASK_INSTRUCTIONS: dict[Task, str] = {
    Task.A: "Imagine a red circle.",
    Task.B: "Imagine a blue triangle.",
}


class IntervalKind(StrEnum):
    SETUP = "setup"
    TASK = "task"
    REST = "rest"
    COOLDOWN = "cooldown"


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ScheduleError(message)


def _positive(value: float, name: str) -> None:
    _check(math.isfinite(value) and value > 0, f"{name} must be finite and > 0.")


@dataclass(frozen=True)
class ProtocolConfig:
    """Timing and synchronisation parameters (stored with every schedule)."""

    trials_per_task: int = 10
    task_seconds: float = 15.0
    rest_seconds: float = 5.0
    setup_seconds: float = 60.0
    cooldown_seconds: float = 30.0
    # Conservative bound on |true time of an event in the IQ stream - controller time|.
    sync_uncertainty_s: float = 2.0
    # Extra margin after the synchronisation guard for the participant to start/stop imagery.
    transition_exclusion_s: float = 0.5
    min_analysis_window_s: float = 4.0
    max_run_length: int = 3

    def __post_init__(self) -> None:
        _check(self.trials_per_task >= 2, "trials_per_task must be >= 2.")
        for name in ("task_seconds", "rest_seconds", "setup_seconds", "cooldown_seconds"):
            _positive(getattr(self, name), name)
        _positive(self.sync_uncertainty_s, "sync_uncertainty_s")
        _check(
            math.isfinite(self.transition_exclusion_s) and self.transition_exclusion_s >= 0,
            "transition_exclusion_s must be finite and >= 0.",
        )
        _positive(self.min_analysis_window_s, "min_analysis_window_s")
        _check(self.max_run_length >= 1, "max_run_length must be >= 1.")

    @property
    def guard_s(self) -> float:
        """Seconds discarded at *each* edge of every interval before analysis."""
        return self.sync_uncertainty_s + self.transition_exclusion_s


@dataclass(frozen=True)
class Interval:
    kind: IntervalKind
    task: Task | None
    trial_id: str | None
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        _check(
            math.isfinite(self.start_s) and math.isfinite(self.end_s) and self.end_s > self.start_s,
            "Interval must have finite start_s < end_s.",
        )
        is_task = self.kind is IntervalKind.TASK
        _check(
            is_task == (self.task is not None) and is_task == (self.trial_id is not None),
            "Only TASK intervals carry a task and trial_id.",
        )

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def trial_id(index: int) -> str:
    return f"T{index + 1:02d}"


def order_problems(order: list[Task], max_run_length: int) -> list[str]:
    """Reasons why a task order is unacceptable (empty list = acceptable)."""
    problems: list[str] = []
    n = len(order)
    if n >= 4 and all(order[i] != order[i + 1] for i in range(n - 1)):
        problems.append("order strictly alternates A/B")
    run = longest = 1
    for previous, current in itertools.pairwise(order):
        run = run + 1 if previous == current else 1
        longest = max(longest, run)
    if longest > max_run_length:
        problems.append(f"run of {longest} identical tasks exceeds {max_run_length}")
    half = n // 2
    first_half_a = sum(1 for task in order[:half] if task is Task.A)
    if abs(first_half_a - half / 2) > 1:
        problems.append(f"first half holds {first_half_a}/{half} task-A trials (drift imbalance)")
    return problems


def task_order(seed: int, protocol: ProtocolConfig) -> list[Task]:
    """Balanced, randomised order: exactly ``trials_per_task`` of each, no simple patterns."""
    n = protocol.trials_per_task
    rng = np.random.default_rng(seed)
    for _ in range(MAX_GENERATION_ATTEMPTS):
        is_a = rng.permutation(np.arange(2 * n) < n)
        order = [Task.A if flag else Task.B for flag in is_a.tolist()]
        if not order_problems(order, protocol.max_run_length):
            return order
    raise ScheduleError(f"No acceptable task order found for seed {seed} and this protocol.")


@dataclass(frozen=True)
class Schedule:
    schema_version: int
    seed: int
    protocol: ProtocolConfig
    intervals: tuple[Interval, ...]

    def __post_init__(self) -> None:
        validate_schedule(self)

    @property
    def tasks(self) -> list[Task]:
        return [i.task for i in self.intervals if i.task is not None]

    @property
    def trials(self) -> list[Interval]:
        return [i for i in self.intervals if i.kind is IntervalKind.TASK]

    @property
    def total_seconds(self) -> float:
        return self.intervals[-1].end_s


def generate_schedule(seed: int, protocol: ProtocolConfig | None = None) -> Schedule:
    protocol = protocol or ProtocolConfig()
    order = task_order(seed, protocol)
    intervals: list[Interval] = []
    cursor = 0.0

    def add(
        kind: IntervalKind, length: float, task: Task | None = None, tid: str | None = None
    ) -> None:
        nonlocal cursor
        intervals.append(Interval(kind, task, tid, cursor, cursor + length))
        cursor += length

    add(IntervalKind.SETUP, protocol.setup_seconds)
    for index, task in enumerate(order):
        if index > 0:
            add(IntervalKind.REST, protocol.rest_seconds)
        add(IntervalKind.TASK, protocol.task_seconds, task, trial_id(index))
    add(IntervalKind.COOLDOWN, protocol.cooldown_seconds)
    return Schedule(SCHEMA_VERSION, seed, protocol, tuple(intervals))


def new_seed() -> int:
    """A fresh random seed (it is stored, so the schedule stays reproducible)."""
    return secrets.randbits(32)


def validate_schedule(schedule: Schedule) -> None:
    """Raise :class:`ScheduleError` unless the schedule is complete, balanced and consistent."""
    _check(schedule.schema_version == SCHEMA_VERSION, "Unsupported schedule schema.")
    _check(0 <= schedule.seed < 2**64, "seed must be in [0, 2**64).")
    p = schedule.protocol
    ivs = schedule.intervals
    n = p.trials_per_task
    _check(len(ivs) == 4 * n + 1, f"Expected {4 * n + 1} intervals, got {len(ivs)}.")
    _check(abs(ivs[0].start_s) < _EPS, "Schedule must start at offset 0.")
    for previous, current in itertools.pairwise(ivs):
        _check(
            abs(previous.end_s - current.start_s) < _EPS,
            "Intervals must be contiguous and non-overlapping.",
        )
    kinds = [i.kind for i in ivs]
    expected = [IntervalKind.SETUP]
    for index in range(2 * n):
        if index > 0:
            expected.append(IntervalKind.REST)
        expected.append(IntervalKind.TASK)
    expected.append(IntervalKind.COOLDOWN)
    _check(kinds == expected, "Interval kinds must be SETUP, TASK (REST TASK)*, COOLDOWN.")
    lengths = {
        IntervalKind.SETUP: p.setup_seconds,
        IntervalKind.TASK: p.task_seconds,
        IntervalKind.REST: p.rest_seconds,
        IntervalKind.COOLDOWN: p.cooldown_seconds,
    }
    for interval in ivs:
        _check(
            abs(interval.duration_s - lengths[interval.kind]) < _EPS,
            f"{interval.kind.value} interval has the wrong duration.",
        )
    trials = schedule.trials
    _check(
        [t.trial_id for t in trials] == [trial_id(i) for i in range(2 * n)],
        "Trial identifiers must be T01.. in order and unique.",
    )
    order = schedule.tasks
    _check(
        order.count(Task.A) == n and order.count(Task.B) == n,
        f"Schedule must hold exactly {n} trials of each task.",
    )
    problems = order_problems(order, p.max_run_length)
    _check(not problems, "Unacceptable task order: " + "; ".join(problems))


def validate_reproducible(schedule: Schedule) -> None:
    """Check that ``schedule`` is exactly what its stored seed and protocol generate."""
    _check(
        generate_schedule(schedule.seed, schedule.protocol) == schedule,
        "Schedule does not match the one regenerated from its seed.",
    )


def format_mmss(seconds: float) -> str:
    whole = round(seconds)
    return f"{whole // 60:02d}:{whole % 60:02d}"


def render_schedule_text(schedule: Schedule, session_id: str) -> str:
    """Printable schedule (also the offline paper fallback)."""
    p = schedule.protocol
    lines = [
        f"EXPERIMENT 002 - THOUGHT SIGNAL DETECTION (exploratory) - {session_id}",
        f"seed {schedule.seed}; {2 * p.trials_per_task} trials ({p.trials_per_task} x A, "
        f"{p.trials_per_task} x B); task {p.task_seconds:g} s, rest {p.rest_seconds:g} s",
        f"setup {p.setup_seconds:g} s before trial 1, cooldown {p.cooldown_seconds:g} s after the "
        "last trial",
        f"Times are mm:ss from the RECORD MARK (press Record in SDR++, then Enter in the "
        f"controller). Declared sync uncertainty +/-{p.sync_uncertainty_s:g} s; "
        f"{p.guard_s:g} s is discarded at each edge of every interval.",
        "",
        "Task A: " + TASK_INSTRUCTIONS[Task.A],
        "Task B: " + TASK_INSTRUCTIONS[Task.B],
        "Rest: relax and do not imagine either shape.",
        "",
        "  start  -  end    interval",
    ]
    for interval in schedule.intervals:
        what = interval.kind.value.upper()
        if interval.task is not None and interval.trial_id is not None:
            instruction = TASK_INSTRUCTIONS[interval.task]
            what = f"{interval.trial_id}  TASK {interval.task.value}: {instruction}"
        lines.append(f"  {format_mmss(interval.start_s)} - {format_mmss(interval.end_s)}  {what}")
    lines += ["", f"Total: {format_mmss(schedule.total_seconds)} (+ time to stop the recording)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Parsing (strict; used when loading schedule.json)
# --------------------------------------------------------------------------------------


def parse_schedule(value: object) -> Schedule:
    table = StrictTable.from_object(value, "schedule", ScheduleError)
    p = table.require_table("protocol")
    protocol = ProtocolConfig(
        trials_per_task=p.require_int("trials_per_task"),
        task_seconds=p.require_float("task_seconds"),
        rest_seconds=p.require_float("rest_seconds"),
        setup_seconds=p.require_float("setup_seconds"),
        cooldown_seconds=p.require_float("cooldown_seconds"),
        sync_uncertainty_s=p.require_float("sync_uncertainty_s"),
        transition_exclusion_s=p.require_float("transition_exclusion_s"),
        min_analysis_window_s=p.require_float("min_analysis_window_s"),
        max_run_length=p.require_int("max_run_length"),
    )
    p.finish()
    intervals: list[Interval] = []
    for t in table.require_table_list("intervals"):
        raw_task = t.nullable_str("task")
        try:
            kind = IntervalKind(t.require_str("kind"))
            task = None if raw_task is None else Task(raw_task)
        except ValueError:
            raise ScheduleError("Unknown interval kind or task in schedule.") from None
        intervals.append(
            Interval(
                kind,
                task,
                t.nullable_str("trial_id"),
                t.require_float("start_s"),
                t.require_float("end_s"),
            )
        )
        t.finish()
    schedule = Schedule(
        schema_version=table.require_int("schema_version"),
        seed=table.require_int("seed"),
        protocol=protocol,
        intervals=tuple(intervals),
    )
    table.finish()
    return schedule
