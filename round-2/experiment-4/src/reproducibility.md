# Reproducing this artifact

These instructions reproduce the exact `2009`-anchored birth-gap experiment from a fresh checkout of the published repository folder. Every command below is run from that artifact folder (the folder containing `method.py`, `README.md`, `pyproject.toml`, `uv.lock`, and `data/`). All paths are relative to that folder.

## 1. Getting the artifact

Set the shell variable `REPO_URL` to the clone URL of the GitHub repository that publishes this artifact (copy it from the repository page or your git remote), clone it, and change into the published artifact folder (the folder holding `method.py` and this file; if it is a subfolder, `cd` into that subfolder after the clone):

```bash
git clone "$REPO_URL" birthgap-repo
cd birthgap-repo
# if method.py lives in a subfolder, cd into that subfolder
```

No other artifact workspace is needed. The two input CSVs are published inside this folder under `data/`. If your checkout omits them, fetch them from the fixed public URLs in section 3.

## 2. Operating system, Python, venv, and pinned packages

Tested and generated on a CPU-only Linux x86_64 host with glibc 2.36 (Ubuntu 24.x-class userland; kernel 6.8.0), using Python **3.12.14** and uv **0.6.14**. No GPU was used, so VRAM is not applicable. No extra apt packages were installed during this run; the scientific wheels are manylinux wheels. `git` is needed for cloning and `curl` only if the CSVs must be re-fetched.

The final environment was created and frozen as follows:

```bash
uv venv .venv --python=3.12
uv sync --frozen                 # on a fresh clone; uv.lock pins the resolved versions
uv pip freeze --python .venv/bin/python
```

`uv.lock` is consistent with `pyproject.toml` and the final `.venv`; an offline dry-run (`uv sync --dry-run --offline`) reported `Would make no changes`. `uv pip freeze --python .venv/bin/python` returned exactly these installed packages:

```text
contourpy==1.4.0
cycler==0.12.1
fonttools==4.69.1
kiwisolver==1.5.1
loguru==0.8.0
matplotlib==3.11.2
numpy==2.6.0
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pyparsing==3.3.4
python-dateutil==4.0.0
tzdata==2026.6
```

Those exact versions are pinned in the `[project].dependencies` list of `pyproject.toml`; the lock also records platform-only extras (`colorama`, `win32-setctime`) that are not installed on Linux. `pyproject.toml` has the required project name, version, `requires-python`, and exact dependency pins.

No API keys, service credentials, runtime environment overrides, language-model calls, model downloads, or checkpoints are needed. (`REPO_URL` in section 1 is only the clone location you supply to git.) The only network access is installing those PyPI wheels, or re-fetching the public CSV fallback below.

## 3. Data inputs and verification

The full analysis reads the two staged FiveThirtyEight daily U.S. birth tables from `data/`. They were staged from the declared dependency copies and validated before analysis:

| File under `data/` | Data rows | Bytes | SHA-256 |
|---|---:|---:|---|
| `US_births_1994-2003_CDC_NCHS.csv` | 3,652 | 64,494 | `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011` |
| `US_births_2000-2014_SSA.csv` | 5,479 | 96,748 | `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910` |

Both files use the header `year,month,date_of_month,day_of_week,births` and end without a final newline, so `wc -l` shows 3,652 and 5,479 newline-terminated lines; the Python readers count 3,652 and 5,479 data records. Check bytes and hashes with:

```bash
wc -c data/US_births_1994-2003_CDC_NCHS.csv data/US_births_2000-2014_SSA.csv
sha256sum data/*.csv
```

If a file is absent from the checkout, download it into `data/` and verify the same bytes and hashes (the pipeline aborts on mismatch rather than synthesizing data):

```bash
mkdir -p data
curl -fsSL -o data/US_births_1994-2003_CDC_NCHS.csv \
  https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv
curl -fsSL -o data/US_births_2000-2014_SSA.csv \
  https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv
sha256sum data/*.csv
```

The harmonized series keeps CDC rows for years 1994–1999 (2,191 rows) and SSA rows for years 2000–2014 (5,479 rows): 7,670 dates, 1994-01-01 through 2014-12-31. CDC–SSA overlap for 2000–2003 (1,461 dates) is calibration only and never enters the inferential series. The inferential sample is the SSA rows of 2009 and 2014 only (730 dates; fingerprint `615e774ed21fc74a0f3c10f158c2a8737aa2a23e5a559e2e5461b9963ad3aa9e`).

## 4. Exact commands and runtime

After section 2 and section 3, the main reproducible sequence is:

```bash
uv run method.py
uv run results/descriptive_claim_audit.py      # optional independent descriptive audit; writes its JSON
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input full_method_out.json
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file full_method_out.json
```

`uv run method.py` runs the complete pipeline in one pass with seed **12345**, **B = 2000** draws, and no command-line overrides. It validates the CSVs and calendar weekdays, harmonizes the series, computes the 730-date point estimates, runs the day-level stratified date bootstrap and the whole-block shared trimmed seven-day bootstrap plus the baseline `2010→2014` comparison and diagnostics, writes `results/`, launches `results/independent_recheck.py` as a separate raw-CSV process, runs all 104 checks, renders the forest figure through the `aii-fig-gen` chart generator from `results/fig_weekday_changes_2009_2014.json`, and writes `full_method_out.json`.

Full passes take a few seconds wall time on CPU only: builder-reported single-pass runtimes were single-digit seconds (timer noise; the exact runtime of the current pass is stored as `runtime_seconds` in `full_method_out.json`). During development this same command was rerun after fixing a hard-coded full-scale gate count (54 finite stats, not 52), two prose inequalities, and path-portability fields; the final pass after those fixes was deterministic and produced the numbers below. The optional smoke check is a small setting, not scientific output:

```bash
uv run method.py --mode smoke --no-figure \
  --out scratch/smoke/full_method_out.json --results-dir scratch/smoke/results
```

It uses B = 20, takes roughly 2 seconds, writes only under `scratch/smoke/`, passes the output schema, and intentionally fails six full-scale/B2000 checks in that smoke setting; never treat `scratch/smoke/full_method_out.json` as the full result.

The independent recheck can also be invoked alone after the full run (it reads `data/` and `results/experiment_results.json` and rewrites `results/independent_recheck.json` identically):

```bash
uv run results/independent_recheck.py
```

The descriptive audit command above reads the staged raw CSVs with the standard-library `csv`/`datetime` modules and no `src` imports; it crosses its recomputed annual rows, primary weekday/group means, holiday-excluded tables and gaps, and 2009–2010 contrast against the written result files. The chart generator is an `aii-fig-gen` skill command; if that tool is unavailable, `uv run method.py --no-figure` reproduces every numeric file and the full JSON but not the PDF/PNG (the figure spec is still in `full_method_out.json`).

## 5. Output files and expected numbers

Running the main command produces the following (all paths relative to the artifact folder):

- `full_method_out.json` (~200 KB): one dataset object and **54 worked examples** (7 weekday, 5 group, 1 pooled/gap, 1 decomposition, 1 verdict, 21 annual, 4 overlap-calibration, 7 holiday-excluded, 7 2009–2010 contrast), with metadata prose, hashes, checks, deviations, independent-recheck summary, and figure spec. It validates against the `exp_gen_sol_out` schema.
- `mini_method_out.json` (~77 KB, first 3 examples) and `preview_method_out.json` (~42 KB, first 3 examples with long strings truncated): standard companions written by the formatter; the full file remains complete.
- `results/weekday_changes_2009_2014.csv`, `results/group_changes_2009_2014.csv`, `results/gap_decomposition_2009_2014.csv`, `results/bootstrap_summary.json`, `results/verdict.json`, `results/verdict.txt`, `results/baseline_comparison_2010_2014.json`, `results/reporting_values.json`, `results/experiment_results.json`, `results/data_provenance.json`, `results/annual_gap_series.csv`, `results/harmonization_checks.json`, `results/holiday_exclusion.json`, `results/holiday_excluded_2009_2014.csv`, `results/independent_recheck.py`, `results/independent_recheck.json`, `results/descriptive_claim_audit.py`, `results/descriptive_claim_audit.json`, `results/checks.json`.
- Figure files: `results/fig_weekday_changes_2009_2014.json`, `results/fig_weekday_changes_2009_2014.pdf`, `results/fig_weekday_changes_2009_2014.png`.

Reader-facing headline values expected from the final pass:

- **2009-anchor verdict:** `weekday_only_fall`, confirmed at both day-level and seven-day-block strata (`block_confirms_boolean=true`, effective `verdict=weekday_only_fall`). **2010-anchor baseline:** `expected_weekday_redistribution`.
- Per-weekday 2009→2014 percent changes: Monday `-3.14%`, Tuesday `-6.15%`, Wednesday `-7.66%`, Thursday `-5.91%`, Friday `-3.44%`, Saturday `-0.49%`, Sunday `+0.22%`.
- Combined groups: Tuesday–Thursday `-6.57%`, Wednesday–Thursday `-6.78%`, weekend `-0.16%`, Monday–Friday `-3.29%`, all weekday `-5.32%`. Day-level intervals: TTh `[-8.04, -5.16]`, weekend `[-1.18, 0.91]`, D `[-5.94, -0.68]`; block-level: TTh `[-8.41, -4.82]`, weekend `[-1.57, 1.19]`, D `[-5.37, -1.48]` (percentage points).
- Pooled gap `G=100*(W-E)/W`: `38.877%` in 2009, `38.881%` in 2010 (tie `0.003979 pp`), `35.548%` in 2014; 2009→2014 delta `-3.3289 pp` (fall `3.3289 pp`), 2010→2014 delta `-3.3329 pp`. Decomposition on 2009: weekend-only `C_E=+0.0973 pp`, weekday-only `C_W=-3.4316 pp`, sum `-3.3344`, interaction `+0.00546`, share weekday `1.0309`, share weekend `-0.0292`, recovery `1.0016`; uniform proportional baseline delta `0.0`.
- Baseline 2010→2014: Saturday `+3.36%`, Sunday `+2.96%`, Tuesday–Thursday combined `-3.64%` (individual Tuesday `-2.37%`, Wednesday `-4.69%`, Thursday `-3.85%`), weekday-only share `0.406`, weekend-only share `0.581`.
- Holiday-excluded 2009→2014 gap delta `-3.3088 pp` (reported `-3.31`), 2010→2014 `-3.0966 pp` (`-3.10`); removed dates 10/11/10 in 2009/2010/2014 (weekdays/weekends 9+1, 9+2, 10+0). Holiday exclusion changed individual weekday point estimates by at most `0.5622 pp` (`< 0.6`, Wednesday `-7.10%` versus primary `-7.66%`, Friday `-3.96%` versus `-3.44%`).
- 2009→2010 descriptive contrast: pooled weekday mean fell `-3.220%`, pooled weekend mean fell `-3.227%`; annual gap rows for 1994–2014 and overlap differences `0.161–0.280 pp` are descriptive/calibration context.

Audits and checks expected:

- `results/checks.json`: **104 checks, 101 passed, 3 failed**, exactly the documented deviations below; no check is silently dropped.
- `results/independent_recheck.json`: `overall_max_abs_diff=0.0`, `booleans_equal=true`, `all_digests_match=true`, `n_numeric_fields_compared=2178`; it recomputes primary/baseline point estimates, group/gap/decomposition/uniform/both bootstrap strata and draw digests from raw rows through separate code.
- `results/descriptive_claim_audit.json`: `overall_max_abs_diff≈5.3e-15` (fits `1e-9` tolerance), `holiday_vs_primary_max_abs_pp=0.562151`, `holiday_below_0_6_pp=true`, day-level CI widths `2.658868 pp` (Tuesday minimum) to `7.333937 pp` (Thursday maximum), bounds claim true.
- Determinism: the builder's repeated runs with the same seed are byte-identical, recheck digests match, and the final sample fingerprint remains `615e774ed21fc74a0f3c10f158c2a8737aa2a23e5a559e2e5461b9963ad3aa9e`.
- Figure: the forest plot shows the seven day-level percent changes with asymmetric 95% percentile intervals, null line 0; Monday–Friday bars are filled blue because their intervals lie wholly below zero, and Saturday/Sunday bars are hollow grey because their intervals include zero.

The three recorded check deviations are immutable facts of this run, not suppressed errors:

1. `reference_2009_quoted_means_list_transcription`: the plan's quoted 2009 Wednesday mean `13,253.0` differs from raw recomputation `13,254.1346` by `1.1346 births/date`; the pipeline uses raw recomputed means.
2. `shuffled_placebo_seed_303_not_weekday_only_fall`: shuffled-birth placebo seed 303 produced `weekday_only_fall` at both strata, contrary to the planned expectation; seeds 101 and 202 gave `cannot_tell` and `no_material_difference`, and diagnostic seeds 404–808 did not trigger the verdict.
3. `shuffled_placebo_seeds_101_202_303_aggregate_expected_no_weekday_only`: fails because it depends on all three individual seeds and seed 303 triggers.

## 6. Re-verifying the materials

After the formatter and validator commands, check file presence, sizes, and schema:

```bash
ls -lh full_method_out.json mini_method_out.json preview_method_out.json
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file full_method_out.json
```

All result and metadata hashes in `full_method_out.json` refer to files under the workspace and can be checked from the listed `artifacts` and `figures` entries. `full_method_out.json` is about 200 KB, far below the aii-json 100 MB file-size limit, so no splitting is needed. A fresh clone may omit `scratch/` (development-only smoke and figure-test files) and `.venv/`; both are disposable and never enter the full output. The staged CSVs are small and kept under `data/`; `.aii/manifest.yaml` has no heavy-file entries because every payload file is below 20 MB beyond the ignored environment/cache trees.
