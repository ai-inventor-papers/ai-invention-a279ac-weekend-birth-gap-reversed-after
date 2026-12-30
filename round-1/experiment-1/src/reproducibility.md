# Reproducing the weekday-weekend birth gap experiment

All commands below are run from the artifact folder root (the folder that contains `method.py` and this file). Every path is relative to that folder, except the commands for the published `aii-` skills, which use their full skill paths.

## 1. What actually ran

- Host: Debian GNU/Linux 12 (bookworm), x86_64, kernel 6.8.0-155-generic, glibc 2.36, no GPU. The same commands work on Ubuntu 24.04; install `uv` and Python 3.12 first (see step 2), and use `python3` where this file writes `python3`.
- Python interpreter for the experiment: `.venv/bin/python`, Python 3.12.14, numpy 2.6.0, matplotlib 3.11.2, loguru 0.8.0.
- Resources recorded by the final run: cgroup CPU quota 2 cores (`cpu.max` = `200000 100000`), cgroup memory limit 16 GiB (17,179,869,184 bytes), RAM budget 1 GB, `RLIMIT_AS` 3 GB, process memory at the end 434,958,336 bytes (414.8 MiB).
- Final method run had no arguments: `.venv/bin/python method.py`. Recorded total runtime 23.961 s in `metadata.runtime_seconds.total` (the log totals 23.995 s); the same-seed determinism recheck stage took 12.442 s.
- Unit tests: 22 tests ran in 0.613 s (11 verdict, 11 pipeline). The independent audit script runs in a few seconds.
- Runtime settings created inside `method.py`: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`. No API key, environment variable, login, or other credential is needed. Data files are already present; if missing, `method.py` downloads them from FiveThirtyEight's public GitHub repository on branch `master` (raw.githubusercontent.com/fivethirtyeight/data, with jsDelivr, GitHub API and git-clone fallbacks) and checks their hashes and row counts. No download is needed when `data/*.csv` are present. The chart scripts use the locally installed `aii-fig-gen` skill and its packaged fonts; no external download is required.

## 2. Ubuntu setup and exact pinned packages

Install `uv` (official standalone installer from astral.sh), then create the environment and install exactly the 12 versions recorded by `uv pip freeze --python .venv/bin/python`. The same pins appear in `pyproject.toml`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
  contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 \
  loguru==0.8.0 matplotlib==3.11.2 numpy==2.6.0 packaging==26.4 \
  pillow==13.0.0 pyparsing==3.3.4 python-dateutil==4.0.0 tzdata==2026.6
```

The run was made with these exact versions; `uv pip freeze --python .venv/bin/python` prints that same list. Python 3.12.14 was the interpreter behind `.venv/bin/python`.

## 3. Run the experiment and derived outputs

Seeds and configuration are fixed in `birthgap/config.py`: seed 12345, B = 2000 draws per scheme, day-level, seven-day-block and complete-week (`block_alt`, diagnostic) schemes; quadratic center year 2002.5; post-2010 center 2012; break candidates 1996-2013; 53 seven-day blocks per year; calibration band 0.16-0.28 percentage points; tie tolerance and verdict thresholds as coded. No CLI seed option exists.

```bash
.venv/bin/python method.py
```

Expected: exit 0; writes `results/annual_series.csv`, `results/calibration_overlap.csv`, `results/point_fits.json`, `results/anchor_checks.json`, `results/bootstrap_draws_day.csv`, `results/bootstrap_draws_block.csv`, `results/bootstrap_draws_block_alt.csv`, `results/bootstrap_summary.json`, `results/verdict.json`, `results/report_tables.md`, `results/gap_series_spec.json`, and `full_method_out.json`; log ends with `verdict=reversal_supported`, `runtime_total` near 24 s. The optional flag `--skip-determinism-recheck` reduces runtime to about 12 s but marks `T7_determinism` as skipped, so do not use it to reproduce the exact checks below.

Render the saved chart specification (the skill command is the allowed full-path exception):

```bash
python3 /ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py --spec results/gap_series_spec.json --out results/gap_series
python3 /ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py --spec card/figure_spec.json --out card/figure
```

Expected: the first writes `results/gap_series.png` and `results/gap_series.pdf`; the second writes `card/figure.png` and `card/figure.pdf` (bar chart for 1994, 2009, 2010 and 2014 with printed values 26.63, 38.88, 38.88 and 35.55). The final PNGs are about 117 KiB and 54 KiB.

Run the tests, validate the schema, make mini and preview versions, and rerun the independent raw-data audit:

```bash
.venv/bin/python -m unittest tests.test_verdict tests.test_pipeline -v
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file full_method_out.json
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input full_method_out.json
.venv/bin/python results/independent_recheck.py
ls -lh full_method_out.json mini_method_out.json preview_method_out.json
```

Expected messages: `Ran 22 tests` and `OK` (11 verdict tests, 11 pipeline tests); `Format: exp_gen_sol_out` followed by `Validation PASSED`; `Generated 3 versions: Full (56 items), Mini (3 items), Preview (3 items, truncated)`, writing `mini_method_out.json` and `preview_method_out.json` beside `full_method_out.json`; the audit prints a JSON line with `"all_checks_passed": true`, `"n_checks": 31`, and verdicts `reversal_supported` for day, block and block_alt. File sizes are about 269 KiB (full), 237 KiB (mini) and 179 KiB (preview), all far below the 100 MB limit.

## 4. Expected results and where each number appears

- `results/annual_series.csv` (21 data rows; columns year, n_dates, n_weekday, n_weekend, total_births, weekday_total, weekend_total, W, E, G, sd_weekday, sd_weekend, se_diff, sd_weekday_pop, sd_weekend_pop, se_diff_pop). Headline G: 1994 = 26.6319827910%, 2009 = 38.8770260711%, 2010 = 38.8810053179%, 2014 = 35.5481150349%; 2010-to-2014 fall = 3.3328902830 percentage points; 1994-to-2010 rise = 12.2490225269 pp; 1994-to-2014 rise = 8.9161322439 pp. The raw source files: CDC 64,494 bytes, 3,652 rows, SHA-256 `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011`; SSA 96,748 bytes, 5,479 rows, SHA-256 `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910`. Harmonized series has 7,670 dates covering 1994-01-01 through 2014-12-31 exactly once (CDC 1994-1999 = 2,191 rows; SSA 2000-2014 = 5,479 rows; 0 weekday mismatches).
- `results/calibration_overlap.csv` (4 rows, 2000-2003, 1,461 overlap dates): absolute CDC-SSA annual gap differences 0.1609840305, 0.2084167502, 0.2799887771 and 0.2739636906 pp; range 0.1610 to 0.2800 pp. The harmonized series uses SSA from 2000 onward.
- `results/point_fits.json`: straight-line slope +0.5941703299 pp/yr, SSE 82.7110687670, R2 0.7667158, AICc 33.4541176; quadratic q = -0.0545431515, concave, vertex 2009.4467913, fitted at vertex 37.8819345 pp, SSE 15.9748863662, R2 0.9549433, AICc 1.6681691; best continuous one-break line at break 2007, level 39.1996347 pp, slope before +1.0099856 pp/yr, slope after -0.4193794 pp/yr, SSE 6.0892217116, R2 0.9828255, AICc -15.4980454 (k = 4); post-2010 slope -0.8668110176 pp/yr, SSE 0.0927583947, R2 0.988. Candidate broken-line SSEs appear in `candidate_fits`.
- `results/anchor_checks.json`: 85 records, 82 `pass`, 3 `discrepancy`, 0 unexpected failures. The discrepancies are the 2010 standard-deviation columns: plan-quoted 968.1, 586.0, 83.0 are ddof=0 population values; the sample ddof=1 formula gives 969.964478, 588.883730, 83.301734. Both ddof=0 columns (`sd_weekday_pop`, `sd_weekend_pop`, `se_diff_pop`) and ddof=1 primary columns are in `annual_series.csv`.
- `results/bootstrap_draws_day.csv`, `bootstrap_draws_block.csv`, `bootstrap_draws_block_alt.csv`: 2,000 draw rows each (seed 12345). The summary is in `results/bootstrap_summary.json`. Day-level: P(peak year in {2009, 2010}) = 0.716 (2009 0.3465, 2010 0.3695); concave fraction 1.000 (all 2,000 draws concave); vertex median 2009.484248, 2.5-97.5% interval [2008.682171, 2010.351947]; post-2010 slope median -0.864907 pp/yr, interval [-1.211272, -0.522484]; fall median 3.322095 pp, interval [1.879824, 4.827125]; P(negative post-break slope) = 1.000 (every draw has negative `slope_after`); modal breakpoint 2007 with frequency 0.331, 95% breakpoint interval [2006, 2009]. Seven-day block: P(peak) = 0.9355; all concave; vertex median 2009.451755, interval [2008.997408, 2009.964431]; post slope median -0.863987, interval [-1.074954, -0.667839]; fall median 3.319959, interval [2.520231, 4.214973]; P(negative post-break slope) = 1.000; modal breakpoint 2007 frequency 0.4915. `block_alt` diagnostic: P(peak) = 0.9345; all concave; P(negative post-break slope) = 1.000; modal breakpoint 2007 frequency 0.4890.
- `results/verdict.json`: `verdict`, `verdict_day_level`, `verdict_block_level`, `verdict_block_alt_level` all `reversal_supported`; support flags A-E all true on every scheme; contradiction flags X1-X4 all false; no block disagreement or downgrade; weekday-specific clause evaluated false because it belongs to a separate weekday-specific analysis.
- `results/report_tables.md`: 14,598 bytes, 239 lines, containing the annual series, calibration, fit comparison, anchors, bootstrap summary, verdict and limits text. `results/gap_series_spec.json` is the saved chart spec (title `US weekday-weekend birth gap, 1994-2014`, 21 annual G points, observed and bootstrap bands, fitted descriptions).
- `full_method_out.json`: root keys only `metadata` and `datasets` (one dataset and 56 examples: the verdict synthesis, each compared description, the three resampling schemes, CDC-SSA calibration, 21 yearly gap rows, four calibration years and 21 day-level bootstrap yearly intervals); `metadata.summary` and `metadata.answer` come from `docs/result_text.json`; `metadata.point_fits`, `metadata.bootstrap_summary`, `metadata.verdict_details`, `metadata.verdict`, `metadata.checks` (40 records) hold the numbers above. `metadata.checks` has only two non-pass statuses: `T1_sd_ddof_discrepancy` (status `discrepancy`) and `T6_forecast_sanity` (status `informational`); `T7_determinism` is `pass` with byte-identical repeated summaries/verdict. Summary SHA-256 `4a78f26dc7c85ef81fb57a6311d333565e9a49a4b510bdce861c2cdb88cf45ac`; verdict document SHA-256 `2c48a3d4c62a2afeca28730b68b6bfe9d13df35703c55904b375e9e271ed9520`. `metadata.runtime_seconds.total` is about 23.96 s; `metadata.hardware.python_executable` is `.venv/bin/python`.
- `results/independent_recheck.py` and `results/independent_recheck.json`: a separate script using only raw source CSVs and raw draw CSVs, with means from Python's `statistics`, normal-equation OLS and its own percentile code. It checks 31 claims (headline data claims plus the 8 synthetic verdict cases and 22 unit tests), all pass; its placebo checks on a constant 21-year series and a deterministically shuffled 21-year series give verdict `contradicted` (not `reversal_supported`), and none of 200 fixed shuffled permutations is `reversal_supported`.
- `mini_method_out.json` and `preview_method_out.json` are generated from the final `full_method_out.json` and contain one dataset item; preview truncates strings to 200 characters. `.aii/manifest.yaml` has `entries: []` (nothing marked deleted); `logs/`, `.venv/`, `scratch/` and `__pycache__/` are upload-excluded, not required deliverables.

## 5. Final check

The commands in this file and in `README.md`'s "How to rerun" section were executed against the final files after the last edit: `method.py` full run, both chart renders, the card render, the two unittest modules (22 passed), schema validation (passed), mini/preview generation, and `results/independent_recheck.py` (31 checks passed). The output paths and counts above are from those final runs.
