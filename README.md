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

The first experiment compares a **baseline** (no person near the antenna) with a **control** (a person
about 1 m from the antenna). The two recordings were made one after the other, not simultaneously.

## Install and run

Requirements: Linux, Python ≥ 3.12 and [`uv`](https://docs.astral.sh/uv/) (installed here with
`brew install uv`; any method works).

```bash
cd thought-experiment
uv sync                              # creates .venv and installs everything from uv.lock
uv run thought-experiment analyze    # analyse the two known recordings
```

`analyze` reads (read-only) these files from `~/.config/sdrpp/recordings/` and never copies or modifies
them:

| Role     | File                                              | Notes                    |
| -------- | ------------------------------------------------- | ------------------------ |
| Baseline | `baseband_150000000Hz_12-44-15_23-12-2026.wav`    | no person, 33.05 s       |
| Control  | `baseband_150000000Hz_12-47-06_23-12-2026.wav`    | person ≈ 1 m, 42.87 s    |

Outputs (relative to the current directory, or `--output-dir`):

* `results/figures/spectrum_comparison.png`
* `results/figures/spectrum_difference.png`
* `results/analysis_summary.json`

A console report is also printed. It takes roughly 15 s for the two files above.

### Validation

```bash
./scripts/check.sh        # pyright (strict) + ruff check + ruff format --check + pytest
```

or individually: `uv run pyright`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`.
The tests use only deterministic synthetic signals; they need neither hardware nor the real recordings.

## Analysing future recordings

Without editing any source code, use flags:

```bash
uv run thought-experiment analyze \
  --baseline ~/.config/sdrpp/recordings/new_baseline.wav \
  --control  ~/.config/sdrpp/recordings/new_control.wav \
  --gain-db 25.4 --center-frequency-hz 150000000 \
  --skip-seconds 2 --duration-seconds 30 --output-dir results/run2
```

or a TOML file (copy [`experiment.example.toml`](experiment.example.toml)):

```bash
uv run thought-experiment analyze --config my_experiment.toml
```

Precedence: built-in defaults → TOML file → CLI flags. Unknown TOML keys are rejected. Notes:

* The WAV header does not store the centre frequency or the gain. Both are **user-supplied metadata**
  and are labelled as such in the JSON. The default gain (25.4 dB) is applied only to the two default
  files; if you pass a different file without `--gain-db`/a TOML value, the gain is recorded as unknown.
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

## Layout

```
src/thought_experiment/
  config.py            typed dataclasses, defaults, strict TOML loader
  models.py            typed result models (PSD estimate, metrics, JSON summary)
  io/iq_reader.py      validated, chunked SDR++ IQ WAV reader
  io/summary_writer.py strict JSON serialisation (rejects NaN/Infinity)
  analysis/spectrum.py streaming Welch PSD, masks, band integration, peak detection
  analysis/comparison.py   difference metrics and peak merging
  analysis/plotting.py     the two figures
  analysis/pipeline.py     orchestration and summary construction
  cli.py               `thought-experiment analyze`
tests/                 synthetic-signal tests (no hardware, no real data)
```

Tooling: `uv`, `pyright` (strict), `ruff`, `pytest`, `numpy`, `scipy`, `matplotlib`. The only type-check
relaxation is a documented file-level `reportUnknownMemberType` setting in `analysis/plotting.py`,
because matplotlib's stubs leave `**kwargs` untyped.
