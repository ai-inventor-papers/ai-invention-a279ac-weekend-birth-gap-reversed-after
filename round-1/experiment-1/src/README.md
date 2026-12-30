# Weekday-weekend US birth-gap turning-point experiment

## Question

Fewer babies are born on weekends than on weekdays in the United States. This experiment asks whether the weekday-weekend birth gap peaked in 2009-2010 and then fell by 2014, rather than continuing to rise. The gap measure is G = 100\*(W - E)/W percent, where W is the mean births per weekday date (Monday-Friday) and E is the mean births per weekend date (Saturday-Sunday) in a given year. A positive G means fewer births per weekend date.

## Data

The analysis uses two public tables republished by FiveThirtyEight. The CDC/NCHS file covers daily US births for 1994-2003 (3,652 rows, 64,494 bytes). The SSA file covers 2000-2014 (5,479 rows, 96,748 bytes). Both share columns for year, month, date\_of\_month, day\_of\_week (1 = Monday through 7 = Sunday), and births.

The harmonized series takes CDC rows for 1994-1999 (2,191 rows) and SSA rows for 2000-2014 (5,479 rows). The result is 7,670 dates covering every calendar day from 1994-01-01 through 2014-12-31 exactly once (21 years). Calendar weekday assignments match every row. There are no duplicates, missing dates, or negative birth counts.

CDC and SSA overlap for 2000-2003 (1,461 dates). The absolute difference |G\_CDC - G\_SSA| for those four years ranges from 0.16 to 0.28 pp, all inside the planned calibration band. The harmonized series uses SSA for 2000-2003.

Both source files matched their expected SHA-256 checksums and row counts (CDC `2d0d0c27...c011`, SSA `67ed396c...0910`). `data/provenance.json` records URLs, download attempts, byte sizes, SHA-256 hashes, and row checks. If a data file is missing, `method.py` redownloads it with raw GitHub, jsDelivr, GitHub API, and git-clone fallbacks, then verifies size, hash, and row count.

## Method

For each of the 21 years, the script computes G from per-date weekday and weekend means. Four descriptions are fit to the annual gap series:

- **Straight line** (OLS, no turning point): slope +0.594 pp/yr, R-squared 0.767, AICc 33.45.
- **Quadratic**: concave, with vertex at year 2009.45 and fitted value 37.88 pp at the vertex. R-squared 0.955, AICc 1.67.
- **Continuous broken line** (best integer break searched over 1996-2013): best break at 2007, slope before +1.010 pp/yr, slope after -0.419 pp/yr. R-squared 0.983, AICc -15.50. Runner-up breaks at 2006 (SSE 7.196) and 2008 (SSE 6.409) have higher SSE but are close.
- **Post-2010 linear** (2010-2014 only): slope -0.867 pp/yr, R-squared 0.988.

Three bootstrap resampling designs (seed 12345, B = 2,000 draws each) provide percentile intervals and probability summaries:

1. **Day-level**: within each year, resample weekday dates independently and weekend dates independently, keeping the same counts; recompute W, E, G; refit all descriptions.
2. **Seven-day block**: split each year into 53 consecutive 7-date blocks (the last block is partial); resample blocks with replacement; recompute G and refit.
3. **Complete-week alternative** (`block_alt`, diagnostic only): resample whole Monday-Sunday weeks inside each year. This scheme drops 1-9 boundary dates per year by design and serves only as a robustness check.

A deterministic verdict rule classifies the outcome as `reversal_supported`, `contradicted`, `no_material_difference`, or `cannot_tell`. It evaluates five support flags (A-E) and four contradiction flags (X1-X4). The rule does not use p-values and is not a formal hypothesis test.

## Findings

The gap rose from G = 26.63% in 1994 to 38.88% in both 2009 and 2010. The difference between those two peak years is 0.004 pp, essentially flat. The gap then fell to 35.55% by 2014, a decline of 3.33 pp from the 2010 value. The total rise from 1994 to 2014 is 8.92 pp.

**Day-level bootstrap.** The probability that the peak year falls in {2009, 2010} is 0.716 (2009: 0.347, 2010: 0.370). All 2,000 draws produced a concave quadratic with vertex median 2009.48, 95% interval [2008.68, 2010.35]. The post-2010 slope median is -0.865 pp/yr, interval [-1.211, -0.522]. The fall from 2010 to 2014 has median 3.32 pp, interval [1.88, 4.83]. Every draw has a negative post-break slope (P(b2 < 0) = 1.0). The modal breakpoint is 2007 (frequency 0.331), with 95% interval [2006, 2009].

**Seven-day block bootstrap.** P(peak in {2009, 2010}) = 0.936. Vertex median 2009.45, interval [2009.00, 2009.96]. Post-2010 slope median -0.864 pp/yr, interval [-1.075, -0.668]. Fall median 3.32 pp, interval [2.52, 4.21]. Concave fraction 1.000, P(b2 < 0) = 1.0. Modal breakpoint 2007 (frequency 0.492).

The `block_alt` diagnostic agrees on all flags (P(peak in {2009, 2010}) = 0.935, concave fraction 1.0, P(b2 < 0) = 1.0).

All five support flags (A-E) are true for every scheme. No contradiction flag (X1-X4) is true. The final verdict is `reversal_supported` with no block disagreement or downgrade.

## Checks and limitations

Of 85 protocol anchor checks, 82 pass and 3 are documented discrepancies. The three discrepancies concern the 2010 standard-deviation columns. Plan-quoted values 968.1, 586.0, 83.0 are population (ddof=0) estimates; the plan formula uses sample ddof=1, giving 969.964, 588.884, 83.302. Both sets are reported and ddof=1 remains primary. No rule was adjusted.

Additional checks: 8 of 8 synthetic verdict-rule cases pass; 22 unit tests pass (11 verdict, 11 pipeline); a smoke bootstrap with B = 50 runs before the full run; block bootstrap structure and exact all-blocks-once reproduction are verified; bootstrap mass sums equal 1; a same-seed in-process determinism repeat confirms byte-identical bootstrap summaries and verdict. `full_method_out.json` passes validation against the `exp_gen_sol_out` schema.

**Limitations.** Data end at 2014, so no statement applies to later years. The analysis describes weekday/weekend differences and turning points but does not test holidays, policy, or other mechanisms. Any timing coincidence with external events is descriptive co-timing, not causation. Bootstrap percentile intervals depend on the harmonized annual G and seeded resampling (seed 12345, B = 2,000). CDC-SSA calibration differences are small but not zero (0.16-0.28 pp). Weekday-specific per-day changes between 2010 and 2014 (Tuesday-Thursday decline, Saturday-Sunday rise, Monday/Friday changes within +/-0.5%) are descriptive context only. The weekday-specific verdict clause belongs to a separate weekday-specific analysis and is not evaluated here.

## Restoring removed files

`.aii/manifest.yaml` has an empty `entries` list. No produced file is marked for deletion. Results, data tables, code, and JSON outputs remain at their relative paths. The directories `.venv/`, `scratch/`, `__pycache__/`, and `logs/` are excluded from upload by `upload_ignore_regexes` and are not part of the repository deliverables. No file needs restoring from an external source.

To recreate the excluded virtual environment:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy loguru matplotlib
```

If the two data CSV files are missing, `method.py` downloads and verifies them automatically on the next run. For manual download:

```bash
mkdir -p data
curl -fsSL -o data/US_births_1994-2003_CDC_NCHS.csv \
  https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv
curl -fsSL -o data/US_births_2000-2014_SSA.csv \
  https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv
```

Expected: CDC 64,494 bytes, 3,652 rows, SHA-256 `2d0d0c27...c011`; SSA 96,748 bytes, 5,479 rows, SHA-256 `67ed396c...0910`.

## How to rerun

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy loguru matplotlib
.venv/bin/python method.py
.venv/bin/python -m unittest tests.test_verdict tests.test_pipeline -v
```

The flag `--skip-determinism-recheck` omits the in-process second same-seed run, reducing runtime from about 24 seconds to about 12 seconds. The default full run uses about 415 MiB of memory recorded at the end under a 1 GB budget and 2-CPU quota.

The chart is rendered separately from the saved specification:

```bash
python3 /ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py --spec results/gap_series_spec.json --out results/gap_series
```

This writes `results/gap_series.png` and `results/gap_series.pdf`.

## Repository layout

- `method.py` -- orchestrator for download, validation, harmonization, fits, bootstrap, verdict, report, figure spec, checks, and `full_method_out.json`.
- `birthgap/` -- package with `config.py` (constants, paths), `data.py` (download, validation, harmonization, calibration, weekday context, block inputs), `models.py` (OLS, model fits, AICc, anchors), `bootstrap.py` (day/block resampling, summaries, ties), `verdict.py` (flags, priority rule, synthetic cases), `report.py` (report tables, schema-compliant output), `figure.py` (chart spec).
- `results/` -- `annual_series.csv`, `calibration_overlap.csv`, `point_fits.json`, `anchor_checks.json`, `bootstrap_draws_day.csv`, `bootstrap_draws_block.csv`, `bootstrap_draws_block_alt.csv`, `bootstrap_summary.json`, `verdict.json`, `report_tables.md`, `gap_series_spec.json`, `gap_series.png`, `gap_series.pdf`.
- `data/` -- source CSV files and `provenance.json`.
- `docs/` -- `build_spec.md` (internal build notes), `result_text.json` (reader-facing strings for the chart and report).
- `tests/` -- `test_verdict.py` (11 tests), `test_pipeline.py` (11 tests).
- `scripts/explore.py` -- independent exploratory checks.
- `full_method_out.json` -- schema-compliant output with root keys `metadata` and `datasets`; one dataset with 56 examples covering the verdict synthesis, every compared description, the three resampling schemes, CDC-SSA calibration, 21 yearly gap rows, four calibration years and 21 day-level bootstrap yearly intervals.
- `reproducibility.md` -- complete step-by-step reproduction instructions.
- `card/figure_spec.json` -- bar-chart specification for the slide figure.
- `card/figure.png`, `card/figure.pdf` -- slide figure: weekday-weekend birth gap at four years.
- `mini_method_out.json`, `preview_method_out.json` -- mini and preview versions of `full_method_out.json`.
- `docs/artifact_text.json` -- title, layman summary, summary, and slide card text.
- `results/independent_recheck.py`, `results/independent_recheck.json` -- independent raw-data audit of headline numbers.
- `.aii/manifest.yaml` -- manifest with empty entries list.
