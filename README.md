# thought-experiment

A small, strictly typed Python toolkit for analysing RF recordings made with an **RTL-SDR Blog V4**
and recorded with **SDR++** (Baseband / WAV / Int16).

## Purpose

The project investigates a **speculative** hypothesis: that human thought might be associated with an
unknown physical signal. **There is no established scientific evidence for this hypothesis**, and this
project does not try to prove it or to read minds.

Its goal is narrower and purely engineering: a reliable, reproducible RF measurement and analysis
workflow that can describe differences between recordings *while making the confounders visible* —
environmental interference, receiver artifacts, drift, and experimental design limits.

Experiment 002 (below) is an exploratory, controlled imagery-task pilot.

The first experiment compares a **baseline** (no person near the antenna) with a **control** (a person
about 1 m from the antenna). The two recordings were made one after the other, not simultaneously.

## Install and run

Requirements: Linux, Python ≥ 3.12 and [`uv`](https://docs.astral.sh/uv/) (installed here with
`brew install uv`; any method works).

```bash
cd thought-experiment
uv sync                              # creates .venv and installs everything from uv.lock
uv run thought-experiment analyze    # analyse the baseline/control pair of experiment-001
```

`analyze` reads the **registered** recordings of an experiment (see below), first re-checking their
SHA-256 against the metadata, and aborts if a file changed. Without arguments it uses
`experiment-001`; choose another with `--experiment experiment-002`. Run all commands from the
project directory (paths such as `data/raw` and `results` are relative to it).

Outputs (relative to the current directory, or `--output-dir`):

* `results/figures/spectrum_comparison.png`
* `results/figures/spectrum_difference.png`
* `results/analysis_summary.json` (includes the experiment ID and each recording's SHA-256)

A console report is also printed. It takes roughly 15 s for the two files in experiment-001.

### Validation

```bash
./scripts/check.sh        # pyright (strict) + ruff check + ruff format --check + pytest
```

or individually: `uv run pyright`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`.
The tests use only deterministic synthetic signals; they need neither hardware nor the real recordings.

## Experiments and raw recordings

Raw data lives under `data/raw/experiment-XXX/`:

```
data/raw/experiment-001/
  experiment.json                                   typed, validated metadata (tracked in Git)
  baseband_150000000Hz_12-44-15_23-12-2026.wav      byte-for-byte copies, original names kept
  baseband_150000000Hz_12-47-06_23-12-2026.wav      (ignored by Git)
data/raw/experiment-002/
  experiment.json
  incoming/                                         drop zone for new SDR++ recordings
```

Rules the tooling enforces:

* Recordings are only ever **copied**, never moved, re-encoded, renamed (the file name is kept),
  overwritten or deleted. The copy is written to a `.part` file, re-read from disk, compared with
  the source SHA-256 and only then published. **Originals are never deleted automatically**;
  delete the SDR++ copy yourself once you are satisfied.
* The same recording cannot be registered twice (same SHA-256 anywhere in the registry, or same
  file name with different content in an experiment). Nothing is ever overwritten.
* Missing metadata is stored as an explicit `null` and listed in `unknown_fields`; nothing is
  guessed. A person's distance is `null` and *not* "unknown" when the subject was absent.

### Commands

```bash
uv run thought-experiment experiments create experiment-003 \
    --description "..." --note "Wi-Fi router active nearby"      # makes incoming/ too
uv run thought-experiment experiments add-recording experiment-003 \
    data/raw/experiment-003/incoming/baseband_..._23-12-2026.wav \
    --condition baseline --center-frequency-hz 150000000 --gain-db 25.4 --no-subject-present
uv run thought-experiment experiments add-recording experiment-003 <file.wav> \
    --condition control --center-frequency-hz 150000000 --gain-db 25.4 \
    --subject-present --subject-distance-m 1 --antenna "whip, 1 m above desk"
uv run thought-experiment experiments list [experiment-003]      # metadata, checksums, unknowns
uv run thought-experiment experiments verify [experiment-003]    # re-hash; exit code 1 on mismatch
uv run thought-experiment analyze --experiment experiment-003
```

Only `--condition` is required for `add-recording`; every omitted option is recorded as unknown.
Measured automatically from the file: SHA-256, size, sample rate, number of samples and duration.
Parsed from the SDR++ file name (`..._HH-MM-SS_DD-MM-YYYY.wav`): the recording time, stored as a
naive local time (SDR++ does not store a timezone; day-month-year order is assumed); use
`--recorded-at` to override it, and it is `null` if the name does not match. Everything else
(condition, centre frequency, gain, subject presence/distance, antenna) is user-supplied.

The metadata file (`schema_version` 1) holds, per experiment: ID, creation time, description and
environment notes; and per recording: file name, `sha256`, `size_bytes`, `source_path`,
`imported_utc`, `condition`, `sample_rate_hz`, `n_samples`, `duration_s`, `center_frequency_hz`,
`receiver_gain_db`, `subject_present`, `subject_distance_m`, `antenna_description`,
`recorded_at_local` and `unknown_fields`.

### Recording into `incoming/` with SDR++

1. Create the experiment (`experiments create experiment-003 ...`); this makes
   `data/raw/experiment-003/incoming/`.
2. In SDR++ open the **Recorder** panel in the left menu. Set **Mode** to *Baseband*,
   **Container** to *WAV* and **Sample type** to *Int16*, as for the existing recordings.
3. Point the recorder's **recording folder** field (a text box with a folder-browse button; its
   default is `%ROOT%/recordings`, i.e. `~/.config/sdrpp/recordings`) at the **absolute path** of
   `.../thought-experiment/data/raw/experiment-003/incoming`. Keep the default file-name template
   so the timestamp can be parsed.
4. Record, stop, and check that the new `.wav` appears in `incoming/`. If it landed in the old
   folder instead, the setting was not applied (labels differ slightly between SDR++ versions).
5. Register it with `experiments add-recording` (above). This *copies* it into the experiment
   directory and verifies it; the file in `incoming/` stays as it is.

Note the gain and centre frequency shown in SDR++ at that moment; the WAV file does not contain
them. Files in `incoming/` are never read by the analysis and are ignored by Git.

### Direct RTL-SDR acquisition (optional; the SDR++ workflow above remains the fallback)

`sessions run --acquire` records the IQ stream itself through the installed Osmocom `librtlsdr`
(bound with `ctypes`; nothing was installed or modified, receive-only), so no Record/Enter
hand-off is needed. **Close SDR++ first**: only one program can open the receiver.

```bash
# 1. short stand-alone hardware test (10 s, not registered, never inside data/raw)
uv run thought-experiment sessions acquire-test --seconds 10
# 2. a real session: prepare as usual, then
uv run thought-experiment sessions run --session session-001 --acquire
```

* Settings come from the session (150 MHz, 2.4 MS/s, 25.4 dB by default) and are **read back from
  the driver and compared**; AGC, bias tee and direct sampling are forced off. A mismatch aborts.
* Samples are stored **unchanged**: WAV, 2 channels, unsigned 8-bit, I then Q, exactly as
  `librtlsdr` delivers them (the receiver's native resolution, so lossless; the reader maps
  `(byte - 127.5) / 127.5`). The channel order is taken from the library's documented format and is
  verified bit-exactly in software by the tests; it has not been cross-checked against a known
  transmitter. Data are streamed through a bounded queue to disk (`.wav.part`, renamed when
  complete, never overwritten, never deleted), 10 minutes is about 2.9 GB.
* The file is written directly into `data/raw/<experiment>/` and registered **in place** (no second
  copy); its `<name>.wav.acquisition.json` sidecar (device read-back, every buffer's arrival time,
  gaps, per-second host load) stays next to it and its SHA-256 is stored in `session.json`.
* The controller and recorder share one process and one monotonic clock. The record-start mark is
  set right after the first buffer arrived, so there is **no human reaction time** in the mapping.
* Cues, schedule and guard intervals are identical to the manual workflow, and
  `prepare --control-run --like ...` works unchanged for no-participant controls.

What is measured, and what is not: the driver provides no per-buffer timestamps, only *when a buffer
reached Python*. The recorder fits the lower envelope of (arrival time - samples/rate) to obtain the
sample-clock error (measured; about +45 to +70 ppm on this receiver against the host clock) and the
time of sample 0, whose uncertainty combines the measured scatter (about 0.1 ms) with an **assumed**
0.1 s bound on the minimum USB/driver latency, i.e. about **±50 ms**. That bound has **not** been
validated against an independent reference, so alignment stays `consistency_checked` (never
`validated`) and the schedule's guard intervals (2.5 s by default) are *not* shortened. Dropped
buffers are counted (queue overflow, filled with mid-scale bytes so indices stay valid and windows
overlapping them are excluded); buffers lost inside the driver are invisible and are only
*suspected* from a step in the arrival envelope, in which case registration is refused. Host CPU,
write time and queue depth per second are stored and compared between tasks A and B in the
analysis warnings. Display and terminal activity are limited to one text line per boundary, which
falls inside the discarded guard margins.

### Analysing other files or custom settings

```bash
uv run thought-experiment analyze --experiment experiment-003 --config settings.toml \
    --skip-seconds 2 --duration-seconds 30 --output-dir results/run3
uv run thought-experiment analyze --baseline a.wav --control b.wav --gain-db 25.4 \
    --center-frequency-hz 150000000        # unregistered files: no checksum, no provenance
```

Precedence: registered experiment → TOML file ([`experiment.example.toml`](experiment.example.toml))
→ CLI flags. A TOML file used without `--experiment` must name both recordings. Unknown TOML keys
are rejected. Overriding a recording with `--baseline`/`--control` drops the registered gain and
checksum for that file (they describe the registered file, not its replacement).

* Both recordings must have the same sample rate and are analysed over the **same window length**, so
  recordings of different durations are compared with identical averaging depth. A window that does not
  fit inside a file is an error, not silently truncated.
* Use a different `--output-dir` for each run so earlier results are not overwritten.

## What the analysis computes

1. **IQ reading** — SDR++ stores I and Q as the two channels of a 16-bit PCM WAV. They are read in
   chunks, as signed little-endian integers, divided by 32768 and combined into complex samples. The
   WAV "sample rate" is the SDR sample rate (2.4 MS/s), not an audio rate.
2. **PSD (Welch)** — The power spectral density says how signal power is distributed over frequency, in
   power per hertz. The estimate uses 8192-point Hann-windowed segments with 50 % overlap (293 Hz bin
   spacing), a two-sided spectrum of the complex signal, and frequency offsets in MHz around the 150 MHz
   tuned centre. Periodograms are **averaged in linear power** and converted to dB only afterwards. The
   estimator is streamed chunk by chunk and tested against `scipy.signal.welch`.
3. **Exclusions (always reported)** — in `analysis_summary.json` (`excluded_ranges`) and in the figures
   (grey bands):
   * DC region, |offset| ≤ 5 kHz: the RTL-SDR's centre spike / DC offset;
   * band edges, |offset| > 1.0 MHz: anti-alias filter roll-off and aliasing.

   Excluded bins are left in the plotted spectra, and the JSON states how far their peaks rise above
   the noise floor, so that nothing is hidden. They are omitted only from integrated power, difference
   metrics and peak search.
4. **Integrated power** over the common band 149–151 MHz (bins outside the exclusions): the sum of PSD
   bins times the bin width, in FS².
5. **Peaks** — local maxima that are ≥ 10 dB above the median PSD of the valid bins *and* have ≥ 6 dB
   prominence (both configurable in `[peaks]`). The default thresholds are deliberately strict; lower
   `threshold_db_above_noise_floor` to see more of the weaker spurs.
6. **Within-recording drift** — the integrated band power of every 1 s block, to show how much the
   level moves inside a single recording without any change of condition.

### Units — read this before quoting a number

The receiver is not calibrated, so everything is **relative to ADC full scale (FS)**, never dBm:

| Quantity                                  | Unit                                        |
| ----------------------------------------- | ------------------------------------------- |
| PSD                                       | FS²/Hz, plotted as dB re 1 FS²/Hz           |
| Integrated band power                     | FS² (and dB re 1 FS²)                       |
| Difference spectrum / power difference    | dB ratio of two relative estimates (control − baseline) |

### The graphs

* `spectrum_comparison.png` — the two averaged PSDs overlaid. Grey = excluded regions, dashed lines =
  integration band, triangles = detected peaks.
* `spectrum_difference.png` — top: control − baseline in dB per bin, with the integrated-power
  difference as a dashed line. Bottom: the 1 s-block band power over time for each recording.

## What can and cannot be concluded

**Justified:** a difference spectrum and integrated powers describe how the two particular recordings
differ in this receiver setup, and the block series shows how far the level drifts within one recording.

**Not justified:**

* attributing any difference to brain activity, thought, or any signal from the person;
* any claim of statistical significance — the difference spectrum is purely descriptive and there is no
  repeated trial, randomisation, blinding or sham condition;
* absolute power statements (no calibration).

A finding would need at least: interleaved or simultaneous reference measurements, many repetitions in
randomised order, a sham/decoy condition, a second receiver/antenna, shielding or RF-quiet surroundings,
and a pre-registered statistical analysis.

## Experimental limitations

* The recordings are **not simultaneous**; anything that changed between them is a confounder.
* **RF interference varies over time** (broadcast, business radio, other electronics).
* **Human proximity can change antenna reception** (reflection, absorption, detuning) regardless of any
  hypothetical signal.
* The **Wi-Fi router** next to the antenna remained active and may introduce time-varying interference.
* The **RTL-SDR is not a validated detector** of unknown thought-related signals; it is an 8-bit
  general-purpose receiver with its own DC spike, gain drift, thermal drift and spurious responses.
* **Differences between recordings do not demonstrate thought transmission.**

## Experiment 002: thought-signal pilot (exploratory)

> **Read this first.** There is no established scientific evidence that an ordinary RF antenna
> can detect or decode human thoughts. Experiment 002 is an *exploratory measurement* of whether the
> RF spectrum seen by an RTL-SDR shows **reproducible** differences between two mental-imagery tasks
> (**A**: imagine a red circle, **B**: imagine a blue triangle), while controlling for interference,
> drift and artifacts. A correlation, even a repeatable one, is **not** evidence of thought
> transmission, a new form of energy, or mind reading. Null and inconclusive results are expected
> and are valid outcomes.

### Design in one paragraph

One continuous SDR++ baseband recording per session (about 8 minutes) and a separate terminal
**controller** that follows a pre-generated, seeded schedule: 60 s setup, then 20 trials (10 × A,
10 × B in a balanced random order that never simply alternates, at most 3 identical in a row, and
the first half balanced against drift), 15 s per task, 5 s rest between trials, 30 s cooldown. The
controller schedules from the **monotonic clock** and stores the planned and actual time of every
boundary. The terminal prints one text line at each boundary and *nothing inside a measurement
window* (no progress bar, countdown, colour change, bell or audio). A silent mode and a printable
paper schedule are available.

### What the synchronisation can and cannot guarantee

SDR++ and the controller are separate programs; **no sample-accurate synchronisation exists** and
none is claimed. The only link is the operator pressing **Record in SDR++ and then Enter in the
controller** (the *record-start mark*). The file name holds the start time only to 1 s.

* Sample 0 of the file is *assumed* to coincide with the mark, within a **declared** bound of
  **±2 s** (default; `--sync-uncertainty-s`). This is a conservative guess about human reaction time,
  **not a measurement**.
* Therefore **2.5 s (2 s uncertainty + 0.5 s for the participant to start/stop) is discarded at
  both edges of every interval**. A 15 s task leaves a 10 s analysis window. The 5 s rests become
  shorter than the minimum window (4 s) and are **not analysed** (they are listed as skipped); the
  design therefore compares A with B, not with rest.
* Automatic checks at registration only reject recordings that are clearly wrong or ambiguous:
  sample rate, centre frequency in the file name, file-name time vs. the start mark (±3 s), file
  duration vs. the controller's start→stop span (±4 s), and coverage of the schedule. They cannot
  prove the bound. Passing them gives alignment status `consistency_checked`.
* Status `validated` requires **evidence you supply** (`sessions validate-alignment --evidence ...`),
  e.g. a separate timing check (below). **Automated classification is blocked until a session is
  `validated`**; descriptive statistics are produced from `consistency_checked` sessions.
* An interrupted session is **aborted, never resumed** (the controller timeline would have a gap).
  Only a session that has not yet set the record-start mark can be cancelled and re-run.

*Optional timing check (manual; no tooling included):* in a separate, dedicated recording, use the
same Record→Enter routine and switch a battery- or mains-powered device you already own (not the SDR,
not a transmitter) on and off at stopwatch times, then look at the IQ power envelope over time to see
how closely the onsets match your controller times. If they agree within X s (X ≤ the declared
bound), record that sentence as the evidence. The program does not measure or verify it.

### Operator checklist (print this)

```
BEFORE (nothing is recording yet)
[ ] Receiver, antenna, computer, router, phone are in their FINAL positions. Write them down.
[ ] Phone: off or in another room (state which). Router: on, same as always (state it).
[ ] SDR++ v1.3.2: source RTL-SDR Blog V4, centre 150 000 000 Hz, sample rate 2.4 MS/s,
    gain 25.4 dB, Recorder = Baseband, WAV, Int16, folder = data/raw/experiment-002/incoming
[ ] Source is RUNNING, but Record is NOT pressed. Disable screensaver / notifications.
[ ] Participant seated at the marked spot (or NOBODY near the antenna for a control run).
[ ] Schedule printed (schedule.txt) and has been inspected.
DURING
[ ] Controller: type  begin , answer the environment questions (Enter = leave unknown).
[ ] Press Record in SDR++, THEN IMMEDIATELY press Enter in the controller. Hands off.
[ ] Do not touch the keyboard, mouse, antenna, cables or router until the schedule ends.
[ ] Note anything unusual with a time (door, phone, router LED, someone walking by).
AFTER
[ ] Controller says "Schedule finished": press Stop in SDR++, THEN Enter in the controller.
[ ] Enter the notes when asked. Register the recording at once (see below).
```

### Step by step

All commands run from the project directory; `--experiment` defaults to `experiment-002`.

1. **Generate and inspect the schedule** (nothing is recorded; refuses to overwrite a session):

   ```bash
   uv run thought-experiment sessions prepare --experiment experiment-002 \
       --antenna-position "tripod, 1 m above desk" --receiver-position "on desk, USB cable fixed" \
       --computer-position "1.5 m left of antenna" --phone-status "off, other room" \
       --subject-position "seated 1 m in front of antenna"
   uv run thought-experiment sessions schedule --session session-001   # reprint / paper version
   ```

   This writes `data/processed/experiment-002/session-001/` with `session.json`, `schedule.json`
   (the full schedule, seed, protocol) and `schedule.txt` (printable offline fallback). The seed is
   random unless you pass `--seed`; it is stored. Defaults describe your setup (150 MHz, 2.4 MS/s,
   25.4 dB, router "nearby and active"); every option you omit stays **unknown** and is asked for
   (Enter = leave unknown) when the session runs.
   Use `--cue-mode silent` to print nothing during the run and follow the paper schedule.
2. **Start SDR++** as in the checklist (**do not press Record yet**).
3. **Run the controller**, then follow the on-screen prompts:

   ```bash
   uv run thought-experiment sessions run --experiment experiment-002
   ```

   It shows the schedule and checklist, asks you to type `begin`, then to press Record in SDR++ and
   Enter in the controller. At the end it asks you to stop SDR++ and press Enter, then collects notes.
4. **Register the recording** (verified copy, SHA-256 kept, original left in `incoming/`):

   ```bash
   uv run thought-experiment sessions register \
       data/raw/experiment-002/incoming/baseband_150000000Hz_HH-MM-SS_DD-MM-YYYY.wav --session session-001
   ```

   Rejected (and nothing copied) if the sample rate, centre frequency, file-name time, duration or
   coverage do not match the session, if the name is not an SDR++ name, or if the file already
   belongs to a session. A file from an earlier trial tuned to 150.1 MHz is already in `incoming/`;
   it will be rejected for exactly that reason and is left untouched.
5. **Analyse** (blinded, in three locked steps; `analyze` runs all three):

   ```bash
   uv run thought-experiment sessions analyze --session session-001
   # or step by step: sessions extract | sessions lock | sessions unblind
   ```

6. Optional, only with real evidence: `sessions validate-alignment --session session-001
   --measured-uncertainty-s 0.5 --evidence "how you established it"`.
7. After several independent sessions: `sessions evaluate` applies the predefined plan.
8. `sessions list` shows every session, its recording, alignment status and analysis state.

### No-participant control run

Same room, same positions, same schedule and cues, **nobody near the antenna** (the person who
would be the participant stays away or out of the room; say which):

```bash
uv run thought-experiment sessions prepare --control-run --like session-001
```

`--like` copies the seed and protocol so the timing and cue order are identical. The control is
analysed with the same pipeline. Any "task effect" in a control run comes from the setup, the
environment or the analysis, and must be understood before any participant effect is believed.
Control sessions are never used for training.

### Outputs

Session metadata: `data/processed/experiment-002/<session>/` (`session.json`, `schedule.json`,
`schedule.txt`). Results: `results/experiment-002/<session>/`. Everything generated is ignored by Git
(`data/processed/*`, `results/*`); recordings are ignored by `*.wav`. Existing files are never
overwritten; to deliberately restart an analysis delete its results folder yourself.

| File | Meaning |
| --- | --- |
| `session.json` | status, environment (unknown = `null` + `unknown_fields`), every controller event with monotonic timestamps and planned offsets, operator notes, the recording (file, SHA-256) and its alignment (method, declared uncertainty, checks, validation evidence) |
| `schedule.json` / `schedule.txt` | the complete schedule: seed, protocol, trial IDs T01–T20, task and interval times |
| `trial_features.csv` | **blinded** features per analysis window: opaque ID, window kind, start time, 5 features, quality flags. No task labels, no trial IDs |
| `blinding_key.json` | opaque ID → trial and task (separate file; open it only after locking) |
| `predictions.csv`, `analysis_lock.json` | predictions made before unblinding and the SHA-256 of plan, dataset and predictions |
| `analysis_summary.json` | descriptive A-vs-B comparison, drift, window accounting, warnings, classification status, limitations |
| `trial_features.png` | each feature of each trial in order, coloured by task |
| `drift.png` | each feature against time with its fitted line (within-session drift) |
| `heldout_result.json` | balanced accuracy of a held-out session (only when a classification ran) |
| `primary_evaluation.json` | verdict of the predefined plan over all held-out sessions |

**Features** (fixed in advance, no frequency search; all *relative*, never calibrated dBm): per
window, Welch two-sided PSD (8192 points, Hann, 50 % overlap, no detrend), DC region (|offset| ≤ 5 kHz)
and edges (|offset| > 1 MHz) excluded, band 149–151 MHz:
`band_power_db` (integrated power, dB re 1 FS²), `noise_floor_db` (median PSD), `spectral_centroid_khz`
(PSD-weighted offset, signed), `negative_side_power_fraction` (share of power below the centre), and
`block_power_std_db` (variability of 1 s block power). Windows are flagged for clipping (> 0.1 % of
samples at the rail) and a large DC offset (> 0.05 FS).

### How the analysis stays honest

* **Blinding.** Windows get random opaque IDs; the labels live in a separate key file; the plan
  (features, classifier, metric, thresholds) is a constant of the code whose hash is stored in the
  lock *with the predictions* before the key is read; the lock cannot be recreated. This is a
  *procedural* blind enforced by ordering and hashes; it does not stop a person who knows the
  schedule from guessing labels, so write down who ran which step.
* **One session = descriptive only.** Trials in one recording share hardware, interference and
  drift, so trial-level random train/test splits and trial-level p-values are invalid. None is
  computed; the summary states this. A pilot cannot establish a classifier.
* **Classification only across sessions**, and only when the evaluated session and every training
  session are `validated`: train on the other (participant, already analysed) sessions, test on the
  whole held-out session; standardisation uses training data only; the evaluated session is never
  in its own training set. The metric is balanced accuracy, **chance = 0.5**; below-chance results
  are reported as they are.
* **Predefined primary evaluation** (`sessions evaluate`, for later independent sessions): at least
  5 participant and 2 no-participant control held-out sessions; a one-sided exact sign test over
  participant sessions (balanced accuracy > 0.5), α = 0.05; pooled control accuracy ≤ 0.55.
  Verdicts: `not_evaluable`, `not_above_chance` (negative/inconclusive, never proof of absence),
  `above_chance_candidate` (still needs independent replication). Accuracy above 50 % alone is never
  called significant.

### Avoiding artifacts and false positives

* Do not move, bump or re-route the antenna, receiver, USB cable or router during or between
  sessions; leave the same objects in the same places for every session, including controls.
* A person's presence or posture changes antenna loading and reflections: that is why control runs
  without a participant exist, and why the participant must sit still and in the same place.
* Keep the phone, laptop screen, charger and other electronics in the same state; note any change.
  The computer running SDR++ is itself an interferer; do not use it during the run.
* Randomised order protects against drift only partially; check `drift.png` and
  `drift.task_a_time_correlation` in `analysis_summary.json` (task order vs. time).
* Do not interpret peaks you happen to find. Only the five predefined features are used.
* Repeat on different days; compare against control runs; treat a single session as a pilot.

### Manual steps that remain

Physical setup and operation (SDR++ settings, Record/Stop at the right moments), writing down the
environment, registering files, supplying any `validate-alignment` evidence, and deleting the
originals in `incoming/` if you want them gone (the software never does).

## Layout

```
src/thought_experiment/
  config.py            typed dataclasses, defaults, strict TOML loader
  strict_table.py      typed accessor that rejects wrong types / unknown keys (TOML and JSON)
  registry.py          experiment metadata model, verified import, checksums, listing
  cli_experiments.py   `thought-experiment experiments ...`
  models.py            typed result models (PSD estimate, metrics, JSON summary)
  io/iq_reader.py      validated, chunked SDR++ IQ WAV reader
  io/summary_writer.py strict JSON serialisation (rejects NaN/Infinity)
  analysis/spectrum.py streaming Welch PSD, masks, band integration, peak detection
  analysis/comparison.py   difference metrics and peak merging
  analysis/plotting.py     the two figures
  analysis/pipeline.py     orchestration and summary construction
  cli.py               `thought-experiment analyze` (and the command groups below)
  schedule.py          Experiment 002: seeded, balanced, validated trial schedule + printable text
  session.py           session metadata, state machine, atomic persistence (data/processed)
  controller.py        interactive terminal controller (monotonic clock, injectable for tests)
  alignment.py         controller time -> IQ sample windows, guard intervals, alignment checks
  acquisition.py       direct IQ acquisition: bounded streaming WAV writer, timing model, sidecar
  rtlsdr_driver.py     receive-only ctypes binding to the installed librtlsdr
  session_recording.py registering SDR++ files / finished direct acquisitions with a session
  cli_sessions.py      `thought-experiment sessions ...`
  analysis/trial_features.py  fixed feature set per window    analysis/blinding.py  blind/lock/unblind
  analysis/trial_stats.py     descriptive stats, drift, classifier, primary evaluation plan
  analysis/trial_plots.py     trial_features.png, drift.png
  analysis/session_analysis.py  extract -> lock -> unblind workflow
data/raw/              registered recordings (+ experiment.json); recordings are not in Git
tests/                 synthetic-signal tests (no hardware, no real data)
```

Tooling: `uv`, `pyright` (strict), `ruff`, `pytest`, `numpy`, `scipy`, `matplotlib`. The only type-check
relaxation is a documented file-level `reportUnknownMemberType` setting in `analysis/plotting.py`,
because matplotlib's stubs leave `**kwargs` untyped.
