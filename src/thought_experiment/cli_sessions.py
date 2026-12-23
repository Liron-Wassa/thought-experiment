"""``thought-experiment sessions ...``: prepare, run, register and analyse Experiment 002."""

import argparse
import secrets
from pathlib import Path
from typing import Protocol

from thought_experiment.acquisition import format_acquisition_report
from thought_experiment.alignment import alignment_status
from thought_experiment.analysis.blinding import (
    DATASET_FILE,
    KEY_FILE,
    LOCK_FILE,
    default_plan,
)
from thought_experiment.analysis.session_analysis import (
    SUMMARY_FILE,
    SessionAnalysisSummary,
    collect_heldout_results,
    extract_session,
    lock_session,
    unblind_and_report,
)
from thought_experiment.analysis.trial_stats import aggregate_primary_evaluation
from thought_experiment.controller import SessionController, SystemClock, abort_interrupted
from thought_experiment.io.summary_writer import write_json
from thought_experiment.registry import DEFAULT_DATA_DIR
from thought_experiment.schedule import ProtocolConfig, render_schedule_text
from thought_experiment.session import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RESULTS_DIR,
    CueMode,
    Environment,
    RecordingAssociation,
    SessionBundle,
    SessionError,
    SessionKind,
    SessionStatus,
    create_session,
    list_session_ids,
    load_session,
    results_dir,
    session_dir,
)
from thought_experiment.session_recording import (
    acquisition_file_name,
    make_recorder,
    register_acquired_recording,
    register_session_recording,
    validate_session_alignment,
)

DEFAULT_EXPERIMENT = "experiment-002"
DEFAULT_ROUTER_STATUS = "Wi-Fi router nearby and active"


class _SubParsers(Protocol):
    def add_parser(self, name: str, *, help: str) -> argparse.ArgumentParser: ...


def add_session_parsers(sub: _SubParsers) -> None:
    group = sub.add_parser("sessions", help="Experiment 002: prepare, run and analyse sessions.")
    group.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Raw registry root.")
    group.add_argument(
        "--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Session metadata root."
    )
    group.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Results root."
    )
    cmds = group.add_subparsers(dest="sessions_command", required=True)

    def common(p: argparse.ArgumentParser, *, session: bool = True) -> None:
        p.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="Default: experiment-002.")
        if session:
            p.add_argument("--session", required=True, help="e.g. session-001")

    prep = cmds.add_parser("prepare", help="Generate and save the complete schedule.")
    common(prep, session=False)
    prep.add_argument("--session", help="Session id (default: next free number).")
    prep.add_argument("--seed", type=int, help="Schedule seed (default: random, stored).")
    prep.add_argument("--control-run", action="store_true", help="No participant near the antenna.")
    prep.add_argument("--like", help="Reuse the seed/protocol of this session (control runs).")
    prep.add_argument("--cue-mode", choices=[m.value for m in CueMode], default="terminal")
    prep.add_argument("--sync-uncertainty-s", type=float, help="Declared sync bound (default 2).")
    for name in (
        "receiver-position",
        "antenna-position",
        "phone-status",
        "computer-position",
        "subject-position",
    ):
        prep.add_argument(f"--{name}", help="Omit if unknown (stored as unknown).")
    prep.add_argument("--router-status", default=DEFAULT_ROUTER_STATUS)
    prep.add_argument("--center-frequency-hz", type=float, default=150_000_000.0)
    prep.add_argument("--gain-db", type=float, default=25.4)
    prep.add_argument("--sample-rate-hz", type=int, default=2_400_000)

    run = cmds.add_parser("run", help="Run a prepared session interactively.")
    run.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    run.add_argument("--session", help="Default: the only prepared session.")
    run.add_argument(
        "--acquire",
        action="store_true",
        help="Record the IQ stream directly (RTL-SDR via librtlsdr; close SDR++ first). "
        "Without it, the SDR++ manual-recording workflow is used.",
    )
    run.add_argument("--device-index", type=int, default=0, help="RTL-SDR index (--acquire).")

    test = cmds.add_parser(
        "acquire-test",
        help="Record a short stand-alone IQ test (not registered, not part of any session).",
    )
    test.add_argument("--seconds", type=float, default=10.0, help="Duration (>= 5; default 10).")
    test.add_argument("--device-index", type=int, default=0)
    test.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/acquisition-tests"),
        help="Where the test WAV and sidecar go (never inside data/raw).",
    )

    lst = cmds.add_parser("list", help="List sessions and their state.")
    lst.add_argument("--experiment", default=DEFAULT_EXPERIMENT)

    show = cmds.add_parser("schedule", help="Print a session's printable schedule.")
    common(show)

    abort = cmds.add_parser("abort", help="Mark an interrupted (running) session as aborted.")
    common(abort)
    abort.add_argument("--reason", required=True)

    reg = cmds.add_parser("register", help="Register an SDR++ recording for a completed session.")
    common(reg)
    reg.add_argument("file", type=Path)
    reg.add_argument("--sync-uncertainty-s", type=float, help="Declared bound (>= the schedule's).")

    val = cmds.add_parser(
        "validate-alignment", help="Record operator evidence for the sync-uncertainty bound."
    )
    common(val)
    val.add_argument("--measured-uncertainty-s", type=float, required=True)
    val.add_argument("--evidence", required=True, help="How the bound was established.")

    for name, text in (
        ("extract", "Step 1: guarded windows -> blinded features + separate key."),
        ("lock", "Step 2: lock plan and (if eligible) cross-session predictions."),
        ("unblind", "Step 3: verify lock, unblind, write summary and figures."),
        ("analyze", "Run extract, lock and unblind in order."),
    ):
        p = cmds.add_parser(name, help=text)
        common(p)
        if name in ("extract", "analyze"):
            p.add_argument("--blinding-seed", type=int, help="Default: random.")

    ev = cmds.add_parser("evaluate", help="Apply the predefined primary evaluation plan.")
    ev.add_argument("--experiment", default=DEFAULT_EXPERIMENT)


def _results_state(results: Path) -> str:
    if (results / SUMMARY_FILE).is_file():
        return "unblinded+analysed"
    if (results / LOCK_FILE).is_file():
        return "locked"
    if (results / DATASET_FILE).is_file() and (results / KEY_FILE).is_file():
        return "extracted (blinded)"
    return "not analysed"


def _describe(bundle: SessionBundle, results_root: Path) -> list[str]:
    s = bundle.session
    rec = s.recording
    lines = [
        f"{s.session_id}  [{s.kind.value}]  {s.status.value}  seed {s.seed}"
        + (f"  (like {s.like_session_id})" if s.like_session_id else ""),
        f"    recording: {rec.file_name if rec else 'none'}; alignment: "
        f"{alignment_status(s).value}"
        + (f" (+/-{rec.alignment.declared_uncertainty_s:g} s declared)" if rec else ""),
        f"    analysis: {_results_state(results_dir(results_root, s.experiment_id, s.session_id))}",
    ]
    if s.environment.unknown_fields:
        lines.append(f"    unknown: {', '.join(s.environment.unknown_fields)}")
    if s.status is SessionStatus.RUNNING:
        lines.append("    WARNING: interrupted while recording; cannot be resumed (use `abort`).")
    lines.extend(f"    note: {note}" for note in s.operator_notes)
    return lines


def format_summary(summary: SessionAnalysisSummary) -> str:
    c = summary.classification
    lines = [
        f"{summary.session_id} ({summary.session_kind.value}): {summary.n_task_trials} task "
        f"windows analysed of {summary.n_windows_planned} planned; guard "
        f"{summary.alignment.guard_s_each_edge:g} s at each edge; alignment "
        f"{summary.alignment.status.value}",
        "Task A - task B (mean difference, Hedges g; NO significance test is valid here):",
    ]
    for f in summary.task_comparison:
        g = "n/a" if f.standardized_difference is None else f"{f.standardized_difference:+.2f}"
        lines.append(f"  {f.feature:30s} {f.mean_difference_a_minus_b:+.4g}   g={g}")
    lines.append("Drift over the session (slope per minute):")
    lines.extend(f"  {d.feature:30s} {d.slope_per_minute:+.4g}" for d in summary.drift.features)
    lines.append(f"Classification: {c.status.value} - {c.reason}")
    if c.balanced_accuracy is not None:
        lines.append(f"  exploratory balanced accuracy {c.balanced_accuracy:.3f} (chance 0.5)")
    lines.extend(f"WARNING: {w}" for w in summary.warnings)
    return "\n".join(lines)


def _pick_session(ns: argparse.Namespace) -> str:
    if ns.session:
        return str(ns.session)
    prepared = [
        i
        for i in list_session_ids(ns.processed_dir, ns.experiment)
        if load_session(ns.processed_dir, ns.experiment, i).session.status is SessionStatus.PREPARED
    ]
    if len(prepared) != 1:
        raise SessionError(
            f"Found {len(prepared)} prepared sessions; choose one with --session ({prepared})."
        )
    return prepared[0]


def _format_acquired_registration(association: RecordingAssociation) -> str:
    link = association.acquisition
    alignment = association.alignment
    lines = [
        f"Registered {association.file_name} (sha256 {association.sha256}) in place; no copy made.",
        f"Alignment: {alignment.status.value}, method {alignment.method.value}.",
    ]
    if link is not None:
        lines.append(
            f"  sample 0 estimated {link.mark_offset_s:.3f} s before the start mark; clock error "
            f"{link.clock_error_ppm:+.1f} ppm; timing uncertainty "
            f"+/-{link.timing_uncertainty_s:.3f} s (includes an ASSUMED "
            f"{link.latency_bound_s:g} s latency bound, not validated against an independent "
            f"reference); dropped samples {link.dropped_samples}."
        )
    lines.extend(f"  PASS {c.name}: {c.detail}" for c in alignment.checks)
    lines.append("Classification stays blocked until `validate-alignment` is given evidence.")
    return "\n".join(lines)


def _acquire_test(ns: argparse.Namespace) -> int:
    """A short receive-only capture that exercises the whole acquisition path."""
    import time

    from thought_experiment.acquisition import (
        AcquisitionRecorder,
        DeviceSettings,
        RecorderSettings,
        sidecar_path,
    )
    from thought_experiment.rtlsdr_driver import RtlSdrSource

    seconds = float(ns.seconds)
    if seconds < 5.0:
        raise SessionError("--seconds must be at least 5 (the clock error needs a few seconds).")
    clock = SystemClock()
    ns.output_dir.mkdir(parents=True, exist_ok=True)
    wav = ns.output_dir / acquisition_file_name(150_000_000, clock.wall_local())
    recorder = AcquisitionRecorder(
        RtlSdrSource(ns.device_index),
        DeviceSettings(device_index=ns.device_index),
        RecorderSettings(max_seconds=seconds + 30.0),
        clock,
        wav,
    )
    recorder.start()
    interrupted = False
    deadline = clock.monotonic_ns() + round(seconds * 1e9)
    try:
        while clock.monotonic_ns() < deadline:
            time.sleep(0.25)
            recorder.check()
    except KeyboardInterrupt:
        interrupted = True
    outcome = recorder.stop(interrupted=interrupted)
    print(format_acquisition_report(outcome))
    print(f"Files: {outcome.wav_path}\n       {sidecar_path(outcome.wav_path)}")
    return 0 if outcome.record.termination.value == "completed" else 1


def run_sessions_command(ns: argparse.Namespace) -> int:
    command: str = ns.sessions_command
    if command == "acquire-test":
        return _acquire_test(ns)
    data, processed, results = ns.data_dir, ns.processed_dir, ns.results_dir
    experiment: str = ns.experiment

    if command == "prepare":
        protocol = ProtocolConfig()
        if ns.sync_uncertainty_s is not None:
            protocol = ProtocolConfig(sync_uncertainty_s=ns.sync_uncertainty_s)
        control = bool(ns.control_run)
        bundle = create_session(
            data,
            processed,
            experiment,
            kind=SessionKind.NO_PARTICIPANT_CONTROL if control else SessionKind.PARTICIPANT,
            session_id=ns.session,
            seed=ns.seed,
            protocol=None if ns.like else protocol,
            cue_mode=CueMode(ns.cue_mode),
            like_session_id=ns.like,
            environment=Environment(
                receiver_position=ns.receiver_position,
                antenna_position=ns.antenna_position,
                router_status=ns.router_status,
                phone_status=ns.phone_status,
                computer_position=ns.computer_position,
                subject_position=ns.subject_position,
                center_frequency_hz=ns.center_frequency_hz,
                receiver_gain_db=ns.gain_db,
                sample_rate_hz=ns.sample_rate_hz,
            ),
        )
        directory = session_dir(processed, experiment, bundle.session.session_id)
        print(render_schedule_text(bundle.schedule, bundle.session.session_id))
        print(f"Saved session.json, schedule.json and schedule.txt in {directory}/")
        print(f"seed {bundle.schedule.seed}. Inspect the schedule above, then: sessions run")
        return 0

    if command == "list":
        ids = list_session_ids(processed, experiment)
        if not ids:
            print(f"No sessions for {experiment} under {processed}.")
        for session_id in ids:
            print("\n".join(_describe(load_session(processed, experiment, session_id), results)))
        return 0

    if command == "evaluate":
        found = collect_heldout_results(processed, results, experiment)
        evaluation = aggregate_primary_evaluation(found, default_plan())
        path = results / experiment / "primary_evaluation.json"
        write_json(evaluation, path)
        print(f"{evaluation.verdict.value}: {evaluation.explanation}\nWrote {path}")
        return 0

    if command == "run":
        session_id = _pick_session(ns)
        bundle = load_session(processed, experiment, session_id)
        clock = SystemClock()
        recorder = None
        if ns.acquire:
            from thought_experiment.rtlsdr_driver import RtlSdrSource

            recorder = make_recorder(
                data, bundle, RtlSdrSource(ns.device_index), clock, device_index=ns.device_index
            )
        controller = SessionController(
            bundle=bundle,
            processed_root=processed,
            clock=clock,
            prompt=input,
            emit=print,
            recorder=recorder,
        )
        try:
            controller.run()
        except (KeyboardInterrupt, EOFError):
            return 130
        if controller.outcome is not None:
            association = register_acquired_recording(
                data, processed, experiment, session_id, controller.outcome
            )
            print(_format_acquired_registration(association))
        return 0

    session_id = str(ns.session)
    if command == "schedule":
        bundle = load_session(processed, experiment, session_id)
        print(render_schedule_text(bundle.schedule, session_id))
        return 0
    if command == "abort":
        abort_interrupted(load_session(processed, experiment, session_id), processed, ns.reason)
        print(f"{session_id} marked aborted.")
        return 0
    if command == "register":
        association = register_session_recording(
            data,
            processed,
            experiment,
            session_id,
            ns.file,
            sync_uncertainty_s=ns.sync_uncertainty_s,
        )
        alignment = association.alignment
        print(f"Registered {association.file_name} (sha256 {association.sha256}) for {session_id}.")
        print(
            f"Alignment: {alignment.status.value}, method {alignment.method.value}, declared "
            f"uncertainty +/-{alignment.declared_uncertainty_s:g} s (NOT measured)."
        )
        print("\n".join(f"  PASS {c.name}: {c.detail}" for c in alignment.checks))
        print("Classification stays blocked until `validate-alignment`. The original is untouched.")
        return 0
    if command == "validate-alignment":
        validate_session_alignment(
            processed,
            experiment,
            session_id,
            measured_uncertainty_s=ns.measured_uncertainty_s,
            evidence=ns.evidence,
        )
        print(f"{session_id}: alignment recorded as validated with your evidence.")
        return 0

    if command in ("extract", "analyze"):
        seed = ns.blinding_seed if ns.blinding_seed is not None else secrets.randbits(48)
        report = extract_session(
            data, processed, results, experiment, session_id, blinding_seed=seed
        )
        print(
            f"Extracted {report.n_windows_extracted}/{report.n_windows_planned} windows "
            f"(guard {report.guard_s_each_edge:g} s at each edge) -> {report.results_dir}/"
        )
        reasons = {(w.kind.value, w.reason) for w in report.skipped}
        for kind, reason in sorted(reasons):
            count = sum(1 for w in report.skipped if (w.kind.value, w.reason) == (kind, reason))
            print(f"  skipped {count} {kind} window(s): {reason}")
    if command in ("lock", "analyze"):
        lock_path = lock_session(processed, results, experiment, session_id)
        print(f"Locked plan and predictions: {lock_path}")
    if command in ("unblind", "analyze"):
        summary = unblind_and_report(data, processed, results, experiment, session_id)
        print(format_summary(summary))
        print(f"Wrote {results_dir(results, experiment, session_id)}/ ({SUMMARY_FILE}, *.png)")
    return 0
