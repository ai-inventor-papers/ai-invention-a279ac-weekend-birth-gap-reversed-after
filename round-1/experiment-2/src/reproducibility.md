# Reproduction instructions

These steps reproduce the full analysis from a fresh clone on Ubuntu Linux.
Every path below is relative to the artifact folder (the directory containing
`method.py` and `pyproject.toml`), apart from the full aii skill script paths
noted in steps 4e and 4f.

## 1. Getting the artifact

Clone the public GitHub repository and change into the artifact folder.
The exact subfolder path depends on the repository layout at the time of
publication. Once inside the folder you should see `method.py`,
`pyproject.toml`, `uv.lock`, `data/`, `src/`, and `results/`.

## 2. System and Python environment

**Platform used for the production run.**
Ubuntu Linux x86_64, kernel 6.8.0-155-generic, CPU-only Intel Xeon Gold 6348
at 2.60 GHz, compute slot profile cpu_basic (2 vCPUs, 16 GB RAM, 100 GB disk).
No GPU, no VRAM, no GPU drivers.

**Python.**
CPython 3.12.14, managed by uv 0.6.14. The virtual environment `.venv` is
created automatically by `uv run` (or `uv sync`) from `pyproject.toml` and
`uv.lock`. No separate pip install step is needed. The `.venv/pyvenv.cfg`
records uv 0.6.14, CPython 3.12.14, and
`include-system-site-packages = false`.

**Pinned libraries.**
`uv pip freeze --python .venv/bin/python` lists exactly two packages:

| Package | Version |
|---------|---------|
| loguru  | 0.8.0   |
| numpy   | 2.6.0   |

`pyproject.toml` pins `numpy==2.6.0` and `loguru==0.8.0`, sets
`requires-python = ">=3.12"`, names the project `gen-art-experiment-2`
version 0.1.0, and sets `tool.uv.package = false`.

**System packages.**
Only `git` (to clone the repository). The method's primary download path uses
Python's `urllib`; `curl` is a fallback downloader used only if `urllib` fails
three times. No GPU drivers, no OpenRouter or LLM calls, no API keys, no
Hugging Face variables or model checkpoints.

## 3. Data and environment variables

**Raw data tables.**
Two fixed FiveThirtyEight CSV files are needed.

| Label | URL |
|-------|-----|
| CDC   | https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv |
| SSA   | https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv |

Both files are already committed in the repository at their expected paths:

| File | Bytes | Rows | SHA-256 |
|------|-------|------|---------|
| `data/US_births_1994-2003_CDC_NCHS.csv` | 64,494 | 3,652 | `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011` |
| `data/US_births_2000-2014_SSA.csv` | 96,748 | 5,479 | `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910` |

If a file is absent or its SHA-256 hash does not match, `uv run method.py`
verifies or auto-downloads it: primary URL with up to three `urllib` attempts,
then mirror URLs, then a `curl -L --fail` fallback. Network access is required
only in that case.

**Environment variables.**
No environment variables are needed to run the method. No API keys or secrets
are used. There are no user-provided data dependencies.

The only optional variable is `AII_FIG_GEN_CHARTS_SCRIPTS`, needed only for
figure regeneration (step 4e below). It must point to the `charts/scripts`
directory of the installed aii-fig-gen skill. On the production machine the
assignment was made to that directory of the installed skill.

## 4. Commands, in the order they were run

All commands are run from the artifact folder.

### 4a. Mini diagnostic run

```
uv run method.py --mini
```

Runs a small schema-shaped test with 25 bootstrap draws and 10 toy draws.
Writes `scratch/mini_test_out.json` (78,744 bytes) and
`scratch/mini_sizing_report.json` (1,156 bytes), 79,900 bytes in total. Wall
time about 0.82 to 0.92 seconds across recorded runs (0.92 seconds on the final
check). The mini output is schema-valid with 53 example records
and estimates the full output size at about 362,423 bytes (band 289,938 to
434,908 bytes).

### 4b. Full pre-registered run

```
uv run method.py
```

Seed 12345 for bootstrap resampling only. B = 2,000 draws in both designs (not
reduced). CPU-only. Writes all files in `results/`, the log at `logs/run.log`,
and the single output file `full_method_out.json`. Wall time about 0.78 to
1.50 seconds across recorded runs (0.78 and 0.94 seconds on the final check).

The run performs 46 checks in total, of which 37 are hard. All 37 hard checks
pass with 0 failures. The full output file is 309,318 bytes and
`results/results.json` is 170,680 bytes. The actual-to-estimate ratio is
0.8535, within the mini sizing band.

The output payload's single dataset holds 53 worked examples: 7 weekday change
rows, 5 grouped change rows, 1 pooled baseline and gap row, 1 verdict row, 21
annual weekday-versus-weekend gap rows for 1994 through 2014, 4 overlap
calibration rows for 2000 through 2003, 7 descriptive weekday contrast rows for
1994 through 2010, and 7 descriptive holiday-excluded weekday rows for 2010
through 2014. Every example input and output value is taken from actual computed
results rows; none is placeholder, copied, or estimated. The payload example
check requires at least 50 examples and passes with 53.

### 4c. Deterministic rerun

```
uv run method.py
```

Running the same command a second time confirms byte-identical outputs. The
determinism check inside the method also verifies that both bootstrap array
sets and all point tables are identical across runs (seed 12345,
numpy 2.6.0).

### 4d. Independent audit

```
uv run python results/independent_recheck.py
```

Wall time about 0.70 to 0.86 seconds across recorded runs (0.70 seconds on the
final check). This script reads the two raw CSV tables
directly, imports no code from `src/`, and recomputes every headline number
by separate logic. It writes `results/independent_recheck.json`. All weekday
point changes (7 rows), both full bootstrap summaries (26 rows each), gap
values, decomposition, baselines, and verdict booleans match the produced CSV
and JSON rows with maximum absolute difference 0.0. Placebo tests (constant
births by weekday, uniform weekday fall with no weekend rise, and five
shuffled-birth trials with seeds 101 through 505) all fail the expected-branch
test, with 0 out of 5 shuffled trials passing.

### 4e. Figure regeneration (optional)

The figures are prebuilt in the repository and are not needed for the JSON
outputs.

**Paper figure.** Requires system `python3` with matplotlib installed. Set
`AII_FIG_GEN_CHARTS_SCRIPTS` to the charts/scripts directory of the installed
aii-fig-gen skill.

```
python3 src/render_figure.py --results-dir results --spec-out results/fig_weekday_changes_spec.json --out-stem results/fig_weekday_changes
```

**Card figure.**

```
python3 /ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py --spec card/figure_spec.json --out card/figure --format png --card
```

Writes `card/figure.png` (card-mode horizontal bar chart from
`card/figure_spec.json`). Optional.

### 4f. Output-format helpers (optional)

Format the full output into mini and preview variants:

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input full_method_out.json
```

Writes `mini_method_out.json` (240,253 bytes, about 240 KB, 3 examples) and
`preview_method_out.json` (175,121 bytes, about 175 KB, 3 examples with truncated
strings) beside the full file.

Validate the output against the exp_gen_sol_out schema:

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file full_method_out.json
```

Prints "Validation PASSED". The full output file is 309,318 bytes, far below
the 100 MB limit.

## 5. Outputs and where they appear

**Primary output file.**
`full_method_out.json` (309,318 bytes, exp_gen_sol_out schema). The metadata
sample fingerprint is
`98d31343d688f9440c1407e486ed79f1879c4ceb7edd703124b79cfa30b24b5b`, covering
7,670 harmonized dates.

**Weekday point percent changes (2010 to 2014).**

| Weekday   | Point change (%) | Rounded |
|-----------|------------------|---------|
| Monday    | +0.4383          | +0.44   |
| Tuesday   | -2.3727          | -2.37   |
| Wednesday | -4.6883          | -4.69   |
| Thursday  | -3.8537          | -3.85   |
| Friday    | -0.1039          | -0.10   |
| Saturday  | +3.3551          | +3.36   |
| Sunday    | +2.9611          | +2.96   |

**Day-level 95% percentile intervals (seed 12345, B = 2,000).**
Tuesday [-3.6396, -1.0496], Wednesday [-6.7823, -2.7703],
Thursday [-7.0447, -0.7949], Saturday [+1.6383, +5.2368],
Sunday [+1.3304, +4.5778]. Monday and Friday intervals hold zero.

**Block-level 95% intervals confirm the day-level pattern.**
Tuesday [-3.7350, -1.1001], Wednesday [-6.9069, -2.6928],
Thursday [-6.9449, -0.8358], Saturday [+1.6409, +5.2905],
Sunday [+1.3411, +4.6229].

**Combined groups.**
TTh -3.6380%, weekend +3.1698%, WTh -4.2716%, MonFri +0.1516%,
weekday (pooled) -2.1652%.

**Gap and decomposition.**
Gap G: 1994 26.6320%, 2010 38.8810%, 2014 35.5481%. Gap fall 3.3329 points.
Day-level CI [2.2896, 4.3626], block-level CI [2.2745, 4.3675].
Weekday-only contribution 1.3527 points (share 0.4059), weekend-only 1.9802
points (share 0.5941).

**Baselines.**
Total births 4,055,975 (2010) to 4,010,532 (2014), change -1.1204%.
Pooled weekday per-date change -2.1652%.

**Verdict.**
Branch (a): "as expected: weekday redistribution toward weekends." All
criterion booleans true. 46 checks, 37 hard, 0 hard failures.

**Output files.**

| File | Contents |
|------|----------|
| `results/verdict.txt` | Human-readable verdict record |
| `results/results.json` | Full structured results (about 171 KB) |
| `results/weekday_changes_2010_2014.csv` | 7 rows, per-weekday changes |
| `results/bootstrap_stats.csv` | 26 rows, day-level and block-level stats |
| `results/gap_series_1994_2014.csv` | 21 rows, annual gap series |
| `results/reference_checks.csv` | 55 rows, all hard reference checks |
| `results/holiday_excluded_weekday_changes.csv` | 7 rows, descriptive |
| `results/fig_weekday_changes.png` / `.pdf` | Paper figure |
| `results/fig_weekday_changes_spec.json` | Figure specification |
| `results/independent_recheck.py` | Audit script |
| `results/independent_recheck.json` | Audit results |
| `card/figure.png` | Card figure (about 74 KB) |
| `card/figure_spec.json` | Card figure specification |
| `mini_method_out.json` | Mini output (240,253 bytes, 3 examples) |
| `preview_method_out.json` | Preview output (175,121 bytes, truncated) |
| `README.md` | Documentation |

The paper uses the headline verdict and weekday-change table with interval
numbers in its primary results and method-comparison discussion, the gap and
baseline numbers in the comparison with pooled trends, and the checks and
sensitivity results in validation and the appendix.

**Independent audit.**
The script `results/independent_recheck.py` rederived all headline numbers
from the raw tables by separate code. The maximum absolute difference between
the audit values and the produced CSV/JSON rows is 0.0 across the 7 weekday
rows, 26 bootstrap statistic rows, gap values, decomposition, baselines, and
verdict criteria. Placebo inputs fail the expected-branch test: constant
births by weekday produce zero change, uniform weekday fall with no weekend
rise fails the shape criterion, and all five shuffled-birth trials (seeds 101
through 505) fail with 0 passes.
