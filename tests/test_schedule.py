"""Schedule generation, validation and serialisation."""

import itertools
import json
from dataclasses import replace

import pytest

from thought_experiment.io.summary_writer import to_jsonable
from thought_experiment.schedule import (
    Interval,
    IntervalKind,
    ProtocolConfig,
    Schedule,
    ScheduleError,
    Task,
    generate_schedule,
    order_problems,
    parse_schedule,
    render_schedule_text,
    task_order,
    validate_reproducible,
)

SEEDS = range(40)


@pytest.mark.parametrize("seed", SEEDS)
def test_schedule_is_balanced_and_irregular(seed: int) -> None:
    schedule = generate_schedule(seed)
    order = schedule.tasks
    assert len(schedule.trials) == 20
    assert order.count(Task.A) == 10
    assert order.count(Task.B) == 10
    assert not order_problems(order, schedule.protocol.max_run_length)
    assert any(a == b for a, b in itertools.pairwise(order)), "must not alternate"


def test_same_seed_reproduces_exactly_and_other_seeds_differ() -> None:
    assert generate_schedule(7) == generate_schedule(7)
    assert task_order(7, ProtocolConfig()) != task_order(8, ProtocolConfig())
    orders = {tuple(task_order(s, ProtocolConfig())) for s in SEEDS}
    assert len(orders) > 30  # not a fixed template


def test_intervals_are_ordered_contiguous_and_non_overlapping() -> None:
    schedule = generate_schedule(3)
    intervals = schedule.intervals
    assert intervals[0].kind is IntervalKind.SETUP
    assert intervals[0].start_s == 0
    assert intervals[-1].kind is IntervalKind.COOLDOWN
    for previous, current in itertools.pairwise(intervals):
        assert previous.end_s == pytest.approx(current.start_s)
        assert previous.start_s < previous.end_s
    assert [t.trial_id for t in schedule.trials] == [f"T{i:02d}" for i in range(1, 21)]
    assert all(t.duration_s == 15 for t in schedule.trials)
    rests = [i for i in intervals if i.kind is IntervalKind.REST]
    assert len(rests) == 19
    assert all(r.duration_s == 5 for r in rests)
    assert schedule.total_seconds == 60 + 20 * 15 + 19 * 5 + 30


def test_overlapping_intervals_are_rejected() -> None:
    schedule = generate_schedule(3)
    bad = list(schedule.intervals)
    bad[2] = replace(bad[2], start_s=bad[2].start_s - 1.0)
    with pytest.raises(ScheduleError, match="contiguous"):
        Schedule(schedule.schema_version, schedule.seed, schedule.protocol, tuple(bad))


def test_unbalanced_schedule_is_rejected() -> None:
    schedule = generate_schedule(3)
    bad = [
        replace(i, task=Task.A) if i.kind is IntervalKind.TASK else i for i in schedule.intervals
    ]
    with pytest.raises(ScheduleError, match="exactly"):
        Schedule(schedule.schema_version, schedule.seed, schedule.protocol, tuple(bad))


def test_alternating_order_is_rejected() -> None:
    schedule = generate_schedule(3)
    alternating = [Task.A, Task.B] * 10
    tasks = iter(alternating)
    bad = [
        replace(i, task=next(tasks)) if i.kind is IntervalKind.TASK else i
        for i in schedule.intervals
    ]
    with pytest.raises(ScheduleError, match="alternates"):
        Schedule(schedule.schema_version, schedule.seed, schedule.protocol, tuple(bad))
    assert order_problems([Task.A] * 4 + [Task.B] * 4, 3)  # run of four


def test_schedule_not_matching_its_seed_is_detected() -> None:
    schedule = generate_schedule(3)
    other = generate_schedule(4, schedule.protocol)
    forged = Schedule(schedule.schema_version, 3, schedule.protocol, other.intervals)
    with pytest.raises(ScheduleError, match="regenerated"):
        validate_reproducible(forged)


def test_json_round_trip_and_strict_parsing() -> None:
    schedule = generate_schedule(11)
    data = json.loads(json.dumps(to_jsonable(schedule)))
    assert parse_schedule(data) == schedule
    data["surprise"] = 1
    with pytest.raises(ScheduleError, match="unknown key"):
        parse_schedule(data)
    with pytest.raises(ScheduleError):
        parse_schedule([])


def test_invalid_protocols_are_rejected() -> None:
    for kwargs in (
        {"trials_per_task": 1},
        {"task_seconds": 0.0},
        {"rest_seconds": -1.0},
        {"sync_uncertainty_s": float("nan")},
        {"transition_exclusion_s": -0.1},
    ):
        with pytest.raises(ScheduleError):
            ProtocolConfig(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ScheduleError):
        Interval(IntervalKind.TASK, None, None, 0.0, 1.0)
    with pytest.raises(ScheduleError):
        Interval(IntervalKind.REST, None, None, 2.0, 1.0)


def test_printable_schedule_lists_every_trial_and_the_seed() -> None:
    schedule = generate_schedule(5)
    text = render_schedule_text(schedule, "session-001")
    assert "seed 5" in text
    assert "RECORD MARK" in text
    for trial in schedule.trials:
        assert str(trial.trial_id) in text
    assert "Imagine a red circle." in text
    assert "Imagine a blue triangle." in text
