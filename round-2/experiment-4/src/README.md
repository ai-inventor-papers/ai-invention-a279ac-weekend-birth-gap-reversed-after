# Starting the birth gap comparison at 2009

U.S. births fell from about 4.19 million in 2009 to about 4.01 million in 2014, narrowing the weekday-weekend birth gap by 3.33 percentage points. Anchoring the comparison at the 2009 peak year, Tuesday-through-Thursday per-date means fell 5.9 to 7.7 percent while Saturday and Sunday stayed within half a percentage point of their 2009 levels, a pattern classified by both bootstrap strata (day-level and seven-day block, B = 2000) as a weekday-only fall. The arithmetic gap decomposition assigned 103 percent of the observed decline to weekday changes alone, with the weekend-only contribution indistinguishable from zero.

Switching the anchor to 2010 produced the same total gap fall but a different pattern, with weekend births rising about 3 percent and the verdict changing to expected weekday redistribution. The two anchor years had nearly identical gaps (difference 0.004 percentage points), so the classification depends on which side of the 2009-to-2010 weekend decline serves as the reference. An independent recheck reproduced all statistics with zero maximum absolute difference, and 101 of 104 automated checks passed; the three recorded deviations (a one-birth rounding discrepancy in a transcribed mean, a single placebo seed triggering the real-data verdict, and the aggregate placebo check that depends on it) are documented openly.

## Research question

Starting the comparison from the 2009 peak year instead of 2010, did the post-peak U.S. birth gap fall through a weekday-only drop concentrated on Tuesday through Thursday, with weekend births staying flat?

## Key findings

**Verdict (2009 anchor): `weekday_only_fall`**, confirmed by both day-level and block-level bootstrap strata.

| Day | 2009 mean | 2014 mean | Change |
|-----|-----------|-----------|--------|
| Monday | 12,258 | 11,873 | -3.1% |
| Tuesday | 13,559 | 12,725 | -6.2% |
| Wednesday | 13,254 | 12,238 | -7.7% |
| Thursday | 12,946 | 12,182 | -5.9% |
| Friday | 12,545 | 12,113 | -3.4% |
| Saturday | 8,405 | 8,363 | -0.5% |
| Sunday | 7,380 | 7,397 | +0.2% |

The combined Tuesday-through-Thursday group fell 6.6 percent with a 95 percent interval entirely below zero (day: -8.0 to -5.2 pp; block: -8.4 to -4.8 pp). The combined weekend interval straddled zero (day: -1.2 to +0.9 pp; block: -1.6 to +1.2 pp). The gap fell from 38.88 percent in 2009 to 35.55 percent in 2014. The weekday-only contribution to that fall was -3.43 pp (103 percent of the total), and the weekend-only contribution was +0.10 pp (interval including zero).

## Baseline comparison (2010 anchor)

The 2010-to-2014 baseline returned `expected_weekday_redistribution`. Saturday rose 3.4 percent and Sunday rose 3.0 percent, both with intervals wholly above zero, while Tuesday through Thursday still fell 2.4 to 4.7 percent. The gap fell the same 3.33 points, but the decomposition split it into 58 percent weekend-only contribution and 41 percent weekday-only contribution, with both negative. The anchor year determines whether the gap fall appears as a pure weekday decline or as a weekday decline paired with a weekend rise.

## Checks and known deviations

Of 104 automated checks, 101 passed. Three expected deviations are recorded.

1. **`reference_2009_quoted_means_list_transcription`** -- The plan transcribed the 2009 Wednesday per-date mean as 13,253.0 births. The computed value from the SSA data is 13,254.1 births, a rounding discrepancy of about one birth per date. The pipeline uses computed means throughout.
2. **`shuffled_placebo_seed_303_not_weekday_only_fall`** -- Shuffled-birth placebo seed 303 triggered `weekday_only_fall` at both strata, contrary to expectation. Seeds 101 and 202 returned `cannot_tell` and `no_material_difference`. Five additional seeds (404 through 808) did not trigger `weekday_only_fall`.
3. **`shuffled_placebo_seeds_101_202_303_aggregate_expected_no_weekday_only`** -- Fails because it depends on all three individual seeds passing and seed 303 triggered.

Determinism was verified by repeating the same seed across four builders and comparing byte-identical arrays. The independent recheck (`results/independent_recheck.py`) reads the raw CSVs with stdlib and numpy only, imports no source code, and reproduced all point estimates, groups, gap decomposition, uniform baseline, and bootstrap digests with a maximum absolute difference of zero.

## Limits

Aggregate daily tables lack delivery method (cesarean, induction, or spontaneous), gestational age, and place of birth. The co-timing with the 39-week scheduling guideline is an association only. Out-of-hospital births rose about 80 percent over this period, but the data contain no place variable and total out-of-hospital volume remained small. Each day of the week contributes 52 or 53 dates per year, so individual-day intervals rest on small samples. The bootstrap treats dates as independent draws without modeling autocorrelation or seasonality. The 2009 and 2010 gaps differ by only 0.004 percentage points, and the anchor choice changes the verdict. Holiday exclusion is descriptive and was not bootstrapped. CDC-to-SSA overlap calibration (2000 through 2003) showed gap differences of 0.16 to 0.28 percentage points, within the declared tolerance; CDC rows do not enter the harmonized series used for inference.

## Repository layout

```
.aii/
  manifest.yaml
data/
  US_births_1994-2003_CDC_NCHS.csv
  US_births_2000-2014_SSA.csv
src/
  __init__.py
  analyze.py
  bootstrap.py
  bootstrap_diagnostics.py
  checks_common.py
  checks_data.py
  checks_ref.py
  checks_toy.py
  checks_gates.py
  checks.py
  config.py
  core.py
  data_io.py
  example_formats.py
  examples_core.py
  examples_advanced.py
  examples_context.py
  examples_build.py
  figure.py
  final_output.py
  holidays.py
  results_export.py
  results_bundle.py
  verdict.py
results/
  weekday_changes_2009_2014.csv
  group_changes_2009_2014.csv
  gap_decomposition_2009_2014.csv
  annual_gap_series.csv
  holiday_excluded_2009_2014.csv
  holiday_exclusion.json
  harmonization_checks.json
  bootstrap_summary.json
  verdict.json
  verdict.txt
  baseline_comparison_2010_2014.json
  reporting_values.json
  data_provenance.json
  experiment_results.json
  independent_recheck.py
  independent_recheck.json
  descriptive_claim_audit.py
  descriptive_claim_audit.json
  checks.json
  fig_weekday_changes_2009_2014.json
  fig_weekday_changes_2009_2014.pdf
  fig_weekday_changes_2009_2014.png
method.py
full_method_out.json
mini_method_out.json
preview_method_out.json
prose_fields.json
pyproject.toml
reproducibility.md
README.md
logs/
scratch/
```

## Quick start

Run from the repository root with Python 3.12 and uv. Dependencies are pinned exactly in `pyproject.toml` and `uv.lock`.

```bash
uv venv .venv --python=3.12
uv sync --frozen
uv run method.py
```

This writes `full_method_out.json` and all files under `results/` in a single deterministic pass with B = 2000, seed 12345. The figure `results/fig_weekday_changes_2009_2014.pdf` is rendered by the chart generator from the spec in `results/fig_weekday_changes_2009_2014.json`. A smoke test that runs B = 20 purely to check pipeline and schema flow (not scientific results) is available as follows.

```bash
uv run method.py --mode smoke --no-figure --out scratch/smoke/full_method_out.json --results-dir scratch/smoke/results
```

The independent recheck can be run separately.

```bash
uv run results/independent_recheck.py
```

It reads the raw CSVs directly and writes `results/independent_recheck.json`.

## Output reading guide

- **`results/weekday_changes_2009_2014.csv`** -- Per-date means and percent changes for each day of the week, 2009 versus 2014.
- **`results/group_changes_2009_2014.csv`** -- Combined group statistics (Tuesday-through-Thursday, Wednesday-Thursday, Monday-Friday, all weekday, weekend).
- **`results/gap_decomposition_2009_2014.csv`** -- Arithmetic decomposition of the gap fall into weekday-only and weekend-only contributions, with interaction and recovery terms.
- **`results/annual_gap_series.csv`** -- Descriptive weekday-weekend gap for each year from 1994 to 2014 using the harmonized CDC (years up to 1999) and SSA (years 2000 onward) series.
- **`results/holiday_excluded_2009_2014.csv`** -- Per-weekday changes after removing federal holidays; descriptive sensitivity only.
- **`results/bootstrap_summary.json`** -- Full bootstrap arrays, percentile intervals, draw digests, and diagnostic variants (block-leftover-shared, independent per-weekday block, pooled day) for both primary and baseline.
- **`results/verdict.json`** and **`results/verdict.txt`** -- Boolean precedence path and effective verdict for primary and baseline, with block confirmation.
- **`results/baseline_comparison_2010_2014.json`** -- All 2010-anchor statistics, intervals, decomposition, and verdict.
- **`results/reporting_values.json`** -- Rounded reader-facing numbers used in prose.
- **`results/data_provenance.json`** -- SHA-256 hashes, row counts, byte sizes, URLs, and harmonization details for both source CSVs.
- **`results/checks.json`** -- All 104 check results with pass/fail status and deviation explanations.
- **`full_method_out.json`** -- Complete pipeline output containing one dataset and 54 example categories (7 weekday, 5 group, 1 pooled, 1 decomposition, 1 verdict, 21 annual, 4 calibration, 7 holiday, 7 contrast).

## Figure

![Per-date birth changes by day of the week, 2009 to 2014](results/fig_weekday_changes_2009_2014.png)

Per-date birth changes by day of the week from 2009 to 2014, with 95 percent bootstrap percentile intervals (B = 2000, seed 12345, day-level stratified resampling). Solid bars mark days whose interval lies entirely below zero (Monday through Friday), and hollow grey bars mark days whose interval includes zero (Saturday and Sunday). Tuesday, Wednesday, and Thursday show the largest declines, at -6.2, -7.7, and -5.9 percent respectively, while Saturday (-0.5 percent) and Sunday (+0.2 percent) remain near the null line. The figure shows the primary 2009-anchor results only; baseline 2010-anchor results appear in `results/baseline_comparison_2010_2014.json`.

PDF version: [results/fig_weekday_changes_2009_2014.pdf](results/fig_weekday_changes_2009_2014.pdf)

## Restoring removed files

No files were removed by this artifact. The `.aii/manifest.yaml` has no heavy-file entries and no deletion decisions; all payload files are under 20 MB. The staged CSVs remain in `data/` with SHA-256 verification. If they are missing from a fresh checkout, fetch them from the fixed upstream URLs and verify bytes, SHA-256, and row counts before regenerating.

| File | Bytes | Rows | SHA-256 |
|------|-------|------|---------|
| `US_births_1994-2003_CDC_NCHS.csv` | 64,494 | 3,652 | `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011` |
| `US_births_2000-2014_SSA.csv` | 96,748 | 5,479 | `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910` |

Sources:
- `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv`
- `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv`

Harmonization keeps CDC rows for years up to 1999 and SSA rows for years 2000 onward, giving 7,670 dates total (2,191 CDC + 5,479 SSA). Abort rather than synthesize data if hashes do not match. Regenerate all outputs with `uv run method.py`; the figure is rendered by the same command (pass `--no-figure` if the chart tool is unavailable).
