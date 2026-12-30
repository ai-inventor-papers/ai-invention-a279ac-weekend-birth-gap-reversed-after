# Did weekday births fall evenly after 2009?

U.S. births fell 4.31 percent from 2009 to 2014, but Tuesday-through-Thursday births fell 6.57 percent while the combined Monday-and-Friday average fell only 3.29 percent. The contrast between these two groups is negative 3.28 percentage points. Two independent bootstrap resampling designs place the 95 percent interval for this contrast entirely below zero, and a pre-registered decision rule labels the decline a weekday-specific fall rather than a uniform one.

## Data

Two public FiveThirtyEight CSV tables supply all birth counts.

- **CDC/NCHS 1994-2003**: 3,652 rows, 64,494 bytes, SHA-256 `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011`. Source: `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv`
- **SSA 2000-2014**: 5,479 rows, 96,748 bytes, SHA-256 `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910`. Source: `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv`

The harmonised long-run series uses CDC for 1994-1999 and SSA for 2000-2014 (7,670 dates). The 2000-2003 overlap (1,461 shared dates) is used only for calibration and never enters the analysis series. Same-year weekday-weekend gaps in the overlap differ by 0.16 to 0.28 points between sources.

## Method

The primary sample is all 365 dates of 2009 and all 365 dates of 2014 from the SSA table (730 dates; 4,190,991 and 4,010,532 births). For each weekday, the average births per calendar date and its percent change are computed. The "weekday excess" is a weekday's percent change minus the overall change of negative 4.31 percent. The contrast is the combined Tuesday-through-Thursday percent change minus the combined Monday-and-Friday percent change.

Two bootstrap strata, each with 2,000 draws at seed 12345, provide 95 percent intervals (2.5th and 97.5th percentiles, linear interpolation). Day-level draws resample calendar dates with replacement within each year and weekday. Seven-day-block draws resample 52 whole blocks of seven dates from the first 364 dates of each year, dropping December 31. A pre-registered rule applies to the contrast point and both strata intervals: if the contrast is at most negative 1.0 point and both upper endpoints are below zero, the fall is weekday-specific. If both strata intervals contain zero, the fall is uniform. Otherwise the result is inconclusive.

Additional analyses include a uniform proportional-decline baseline, five shuffled-birth placebo trials (seeds 101 through 505), a fixed-2009 gap decomposition, an alternative-seed sensitivity run at seed 12346, an exact same-seed reproducibility rerun, and an independent stdlib-only audit of 173 comparisons.

## Results

| Measure | Point | Day 95% interval | Block 95% interval |
|---|---|---|---|
| Combined Tue-Thu change | -6.57% | -8.04 to -5.16 | -8.41 to -4.82 |
| Combined Mon and Fri change | -3.29% | -5.38 to -1.01 | -5.27 to -1.34 |
| Contrast D | -3.28 pp | -5.94 to -0.68 | -5.37 to -1.48 |
| Weekday-weekend gap 2009 | 38.88% | 38.13 to 39.61 | 38.45 to 39.30 |
| Weekday-weekend gap 2014 | 35.55% | 34.78 to 36.23 | 34.84 to 36.14 |
| Gap change | -3.33 pp | -4.39 to -2.31 | -4.16 to -2.58 |

The verdict is weekday-specific fall: D is at most negative 1.0 point and both strata upper endpoints lie below zero. Each weekday from Monday through Friday shows a negative percent change with both strata intervals below zero; Saturday and Sunday intervals contain zero. A uniform proportional decline predicts contrast zero and unchanged gap, so it fails. The alternative seed 12346 left the verdict unchanged (day: negative 5.91 to negative 0.79; block: negative 5.43 to negative 1.29).

## Verification

The full protocol run recorded 193 checks: 185 PASS, 8 WARN, 0 FAIL, 0 SKIP. The independent stdlib-only audit passed all 173 comparisons. An exact same-seed rerun reproduced every derived draw array identically (34 arrays compared). The smoke test (B=20, seed 12345) writes only under `smoke/` and is test-only, never protocol evidence.

## Deviations and limitations

The 8 WARN flags cover these known deviations.

- **Naive identity residuals**: weighting weekday percent changes by 2009 or 2014 birth shares misses the overall change by negative 0.001356 or positive 0.061838 percentage points, because the Wednesday and Thursday calendar date counts swap between years (52 to 53 and 53 to 52). A corrected identity retaining date-count factors passes at machine precision.
- **Trimmed-window shifts**: dropping December 31 (the block strata design) shifts the contrast point by 0.053, the largest weekday excess by 0.159, and the largest weekday percent change by 0.178 percentage points, all small relative to interval widths.
- **Placebo anomaly**: four of five shuffled-birth placebos showed both-strata intervals containing zero. One (seed 202) produced a strata disagreement: the day interval contained zero while the block interval lay just above zero (lower endpoint positive 0.04). No placebo trial supported a weekday-specific fall. The strict all-five-both-zero expectation was not met, so the aggregate flags record this honestly (all-zero false, inconclusive true).
- **Scope**: the sample covers only 2009 and 2014 SSA dates; holiday effects, out-of-hospital births, hospital scheduling, and the 2009-versus-2010 gap near-tie (difference about 0.004 points) are not examined. The fixed base year 2009 is directed, not selected. No long-run verdict is drawn.

## Repository layout

- `method.py` -- CLI entry point for smoke, full, and payload runs
- `src/run_weekday_specific.py` -- full analysis implementation
- `pyproject.toml`, `uv.lock` -- dependencies (numpy, pandas, matplotlib, loguru; Python 3.12)
- `data/US_births_1994-2003_CDC_NCHS.csv` -- CDC raw birth table
- `data/US_births_2000-2014_SSA.csv` -- SSA raw birth table
- `results/data_provenance.json` -- source URLs, checksums, row/byte counts
- `results/year_means_2009_2014.csv` -- per-weekday averages for 2009 and 2014
- `results/weekday_changes_2009_2014.csv` -- per-weekday percent changes and excess
- `results/group_changes_2009_2014.csv` -- combined group changes (Tue-Thu, Mon,Fri, weekday, weekend, overall)
- `results/D_summary.json`, `results/D_summary.csv` -- contrast point, intervals, verdict
- `results/bootstrap_summary.json`, `results/bootstrap_draws.npz` -- bootstrap medians, SEs, draw arrays
- `results/verdict.json` -- machine-readable verdict and rule clause
- `results/placebo_trials.csv`, `results/placebo_trials.json` -- five shuffled-birth trials and aggregate flags
- `results/uniform_baseline.csv`, `results/uniform_baseline.json` -- predicted values under uniform decline
- `results/annual_gap_series_1994_2014.csv` -- long-run gap series for context
- `results/trimmed_window_diagnostics.csv`, `results/trimmed_window_diagnostics.json` -- Dec 31 drop shifts
- `results/toy_unit_tests.json` -- unit test outcomes
- `results/alt_seed_sensitivity.json` -- seed 12346 intervals and verdict
- `results/reproducibility_rerun.json` -- same-seed exact rerun confirmation
- `results/overlap_calibration.csv` -- CDC-SSA overlap gap comparison
- `results/identity_checks.json` -- naive and corrected identity residuals
- `results/gap_decomposition_context.json`, `results/gap_decomposition_summary.csv` -- fixed-2009 decomposition
- `results/reference_checks.csv` -- cross-reference consistency checks
- `results/reporting_values.json` -- rounded display values for all prose
- `results/checks.json`, `results/checks.csv` -- full 193-check log
- `results/independent_recheck.py`, `results/independent_recheck.json` -- stdlib-only audit script and 173 comparisons
- `results/figure_spec.json`, `results/figure_plotted_values.json`, `results/figure_interval_diagnostics.json` -- chart specification and diagnostics
- `results/weekday_excess_and_D.png`, `results/weekday_excess_and_D.pdf` -- rendered forest plot
- `results/reader_text.json` -- reader-facing text for all prose fields
- `logs/run.log` -- runtime log
- `smoke/` -- test-only B=20 output (never protocol evidence)
- `scratch/` -- disposable intermediate files (never kept or published)
- `.venv/` -- local Python environment (not published or kept)
- `full_method_out.json` -- single exp_gen_sol_out payload with metadata and 34 worked examples
- `mini_method_out.json`, `preview_method_out.json` -- three-example mini and truncated preview versions of the full payload
- `reproducibility.md` -- complete step-by-step reproduction instructions
- `card/figure_spec.json`, `card/figure.png`, `card/figure.pdf` -- slide card forest figure and its chart spec
- `.aii/manifest.yaml` -- manifest with `entries: []` (no deletions; all deliverables kept)
- `README.md` -- this file

## How to run

```bash
uv venv .venv --python=3.12
uv pip install --python .venv/bin/python \
  contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 \
  loguru==0.8.0 matplotlib==3.11.2 numpy==2.6.0 packaging==26.4 \
  pandas==2.3.3 pillow==13.0.0 pyparsing==3.3.4 python-dateutil==4.0.0 \
  pytz==2026.6 tzdata==2026.6
uv lock

# Smoke test (B=20, writes only smoke/)
uv run method.py --smoke

# Full analysis without payload file
uv run method.py --skip-payload

# Full analysis with payload (B=2000, seed 12345)
uv run method.py

# Equivalent smoke form
uv run method.py --out-root smoke --B 20
```

The optional figure is rendered when the environment variable `AII_FIG_SKILL_DIR` points to a local aii-fig-gen charts folder. Without it the PNG and PDF are skipped but the spec JSON remains.

Validate the output payload against the exp_gen_sol_out schema:

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file full_method_out.json
```

Fixed seeds: 12345 (main), 12346 (alt sensitivity), 101/202/303/404/505 (placebos).

## Restoring removed files

The manifest at `.aii/manifest.yaml` has `entries: []`. No files were deleted; all deliverables are small text and data files and are kept. If the raw tables are absent after a fresh checkout, re-fetch them:

```bash
curl -L https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv \
  -o data/US_births_1994-2003_CDC_NCHS.csv
curl -L https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv \
  -o data/US_births_2000-2014_SSA.csv
```

Verify checksums with `sha256sum data/US_births_1994-2003_CDC_NCHS.csv` (expect `2d0d0c...c011`) and `sha256sum data/US_births_2000-2014_SSA.csv` (expect `67ed39...d910`). Then recreate the environment with the commands above and run `uv run method.py --smoke` to confirm.
