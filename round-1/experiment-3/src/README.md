# U.S. daily births weekday-weekend gap study

## What this artifact does

This artifact asks two questions about U.S. daily births. First, are fewer babies born per weekend date than per weekday date, and has that gap grown since 1994? Second, what drove the 2010-2014 fall in the weekend birth gap?

The analysis uses two public daily birth tables republished by FiveThirtyEight. One table is from the Centers for Disease Control and Prevention's National Center for Health Statistics (CDC/NCHS, 1994-2003), and the other from the Social Security Administration (SSA, 2000-2014). The main decomposition covers 730 SSA dates in 2010 and 2014, both non-leap years with 365 dates each. A harmonized series of 7,670 dates from both tables spans 1994-2014 for descriptive annual context.

The weekday-weekend gap is defined as 100 times (1 minus weekend per-date mean divided by weekday per-date mean), in percentage points. An arithmetic counterfactual decomposition splits the 2010-2014 gap change into a weekend-only contribution, a weekday-only contribution, and an interaction term. Bootstrap resampling (B=2,000, seed 12345) at day-level and seven-day-block strata provides uncertainty intervals. A predeclared verdict rule determines whether one side or both sides account for the fall.

## How to run

Environment: Python 3.12, CPU only, 2 vCPUs, 16 GB. All packages installed with uv (not pip).

```
uv venv .venv --python=3.12
uv pip install numpy pandas matplotlib requests loguru jsonschema
```

Smoke test (fast, B=20, no prose file needed):

```
.venv/bin/python method.py --smoke
```

Full run (B=2,000, requires `prose.json` beside `method.py`):

```
.venv/bin/python method.py
```

The smoke test writes outputs to `smoke/` and is not a scientific result. The full run writes the complete artifact to `full_method_out.json` at the repository root and all checks to `results/checks.json`. If `prose.json` is absent, the full run refuses with an explicit check failure.

Data files are downloaded automatically into `data/` from the FiveThirtyEight GitHub repository (`fivethirtyeight/data`, births folder), with fallback URLs (raw GitHub, jsDelivr mirror, GitHub contents API). SHA-256 hashes and byte sizes are verified before use.

## Repository layout

- `method.py` -- main orchestrator covering download, harmonization, decomposition, bootstrap, verdict, secondary checks, schema validation, and output writing
- `birthgap_data.py` -- download, table contract, harmonization, calibration, grouping, blocks, holidays, annual series, weekday profile
- `birthgap_core.py` -- gap arithmetic, baselines, bootstrap resampling (day-level and seven-day block), verdict rule, unit tests
- `birthgap_report.py` -- schema validation, prose loading, rounding helpers, result-file writers, examples builder
- `prose.json` -- reader-facing prose embedded verbatim into metadata and chart specs
- `pyproject.toml` -- pinned project metadata and the 24 exact dependency versions matching `.venv`
- `reproducibility.md` -- complete reproduction steps, commands, pinned versions, observed runtimes, outputs, and audit caveat
- `data/US_births_1994-2003_CDC_NCHS.csv` -- raw CDC/NCHS table (3,652 rows, 64,494 bytes)
- `data/US_births_2000-2014_SSA.csv` -- raw SSA table (5,479 rows, 96,748 bytes)
- `results/data_provenance.json` -- download URLs, fallback attempts, hashes, environment versions, contract summary
- `results/year_means.csv` -- per-year date counts, means, population SD, SE, and gap for 2010 and 2014
- `results/decomposition.csv` -- 14 statistics with point estimates, bootstrap medians, 2.5% and 97.5% bounds
- `results/bootstrap_summary.json` -- protocol parameters, strata definitions, medians, intervals, fraction-negative counts
- `results/bootstrap_draws.npz` -- per-replicate draw values for recomputing intervals
- `results/verdict.json` -- exact label, clause booleans, literal flags, thresholds, rule text
- `results/secondary_checks.json` -- holiday variants, out-of-hospital context, annual reference points
- `results/reporting_values.json` -- rounded and raw presentation values, tables, baselines, direction checkpoints
- `results/annual_gap_series.csv` -- 21 rows, 1994-2014 annual gap, means, totals, and source (CDC 1994-1999, SSA 2000-2014)
- `results/weekday_profile.csv` and `results/weekday_profile_changes.csv` -- weekday mean changes, descriptive only
- `results/gap_decomposition.png` and `results/gap_decomposition.pdf` -- waterfall chart of the decomposition
- `results/checks.json` -- complete checks log with status, values, limits, and summary counts
- `results/independent_headline_audit.py` and `results/independent_headline_audit.json` -- independent re-derivation script reading raw CSV rows and raw bootstrap draws, and its result file
- `figures/gap_decomposition_spec.json` -- chart specification for the waterfall figure
- `card/figure.png` and `card/figure_spec.json` -- card waterfall figure and chart specification, separate from `results/gap_decomposition` (same five values, different canvas and labels)
- `card/card_text.json` -- plain card text with title, summaries, setup, caption, and review passes
- `full_method_out.json` -- complete artifact output with `datasets` (117 examples: 13 whole-study answers plus 104 seven-day-block raw-count cases) and `metadata` (results, deviations, checks, provenance, prose)
- `mini_method_out.json` and `preview_method_out.json` -- compact schema-format outputs from the full output (three example items retained)
- `logs/` -- run logs (excluded from publication)
- `smoke/` -- smoke-run outputs (excluded from publication)
- `.aii/manifest.yaml` -- manifest with empty entries list
- `.venv/` -- local Python environment (excluded from publication)

## Findings

The weekday-weekend gap fell from 38.88 to 35.55 percentage points between 2010 and 2014, a drop of 3.33 points. Weekend per-date births rose 3.17% (from 7,637.9 to 7,880.0 births per weekend date) while weekday per-date births fell 2.17% (from 12,496.7 to 12,226.1 per weekday date). Total births fell 1.12% (from 4,055,975 to 4,010,532). The proportional-decline baseline confirms that scaling all dates by the total ratio (about 0.989) leaves the gap unchanged at 38.88 points, so the fall reflects differential weekday and weekend changes.

Arithmetic counterfactual decomposition of the gap change:

- Weekend-only contribution: -1.94 percentage points (what-if gap 36.94, holding weekday mean at 2010)
- Weekday-only contribution: -1.35 percentage points (what-if gap 37.53, holding weekend mean at 2010)
- Interaction: -0.04 percentage points
- Sum of contributions: -3.29 points, recovering 98.7% of the observed 3.33-point fall
- Weekend-only share: 58.1%, weekday-only share: 40.6%

Bootstrap uncertainty (B=2,000, seed 12345, day-level strata of 261 weekday and 104 weekend dates per year):

- Weekend-only contribution: median -1.94, 95% interval from -3.16 to -0.67
- Weekday-only contribution: median -1.35, interval from -2.17 to -0.55
- Gap change: median -3.35, interval from -4.84 to -1.86

Seven-day-block sensitivity (52 blocks of 7 consecutive dates, strata of 260 weekday and 104 weekend dates per year):

- Weekend-only contribution: median -1.94, interval from -2.94 to -0.97
- Weekday-only contribution: median -1.37, interval from -2.30 to -0.53
- Gap change: median -3.38, interval from -4.26 to -2.61

All intervals exclude zero in both strata structures. The predeclared verdict is "both sides contribute as expected." Both contributions are negative with magnitude above 0.5 points, and both 95% intervals exclude zero. Their sum recovers at least 80% of the observed fall, and neither single contribution reaches the full fall in magnitude.

Over 1994-2014, the gap rose from 26.63 percentage points in 1994 to 38.88 in 2010, a rise of 12.25 points. It then fell to 35.55 in 2014, a net rise of 8.92 points since 1994. This descriptive context uses CDC/NCHS data for 1994-1999 and SSA data for 2000-2014.

Secondary holiday-exclusion checks (six federal holidays removed per year) give a gap change of -3.02 points with the same verdict label. A weekday-holiday-only variant gives a point-only delta of -3.17 points with no bootstrap.

Out-of-hospital births rose from 32,596 in 2009 (0.79% of births) to 58,743 in 2014 (1.47% of births), a gain of 26,147 (80.2%). This gain is similar in size to the raw weekend birth rise of 25,179. The tables lack a place-of-birth variable, so this comparison is contextual arithmetic with no causal attribution.

## Deviations and limits

1. The `exp_gen_sol_out` schema allows only `datasets` and `metadata` at top level, so the results payload is nested at `metadata.results` with flat alias fields.
2. Year-level SD uses population SD (ddof=0) to match protocol reference checkpoints. Sample SD (ddof=1) is stored in separate diagnostic columns. SD and SE values do not enter bootstrap intervals or the verdict.
3. Point recovery is 98.71% raw and 98.71% from rounded one-decimal inputs, while the protocol prints 98.8% from its rounded components (-3.29 over -3.33). Weekday total fall is 70,622 raw versus headline -70,627. Weekend rise is 25,179 raw versus about 25,180. Per-date gap fall is 416.50 births/date versus about 416 (hypothesis 417). All within protocol tolerances.
4. Seven-day blocks use the first 364 dates per year, dropping Dec 31. The largest gap-change or contribution shift is 0.047 points (under the 0.05 heuristic), but the trimmed weekend-only what-if gap shift is 0.053 points, slightly above 0.05, and is recorded as a warning. The verdict is unchanged.
5. Holiday-exclusion variants are secondary checks. The weekday-holiday-only variant is point-only with no bootstrap and no verdict beyond the point decomposition.
6. Out-of-hospital context uses approximate arithmetic. The tables lack a place-of-birth variable, so no causal attribution is possible.
7. Three companion shared-protocol clauses were skipped and not adjudicated: the 2009-2010 gap peak, the Tuesday-Thursday versus Monday/Friday pattern, and the post-2010 slope comparison. Weekday-profile and annual-gap series are descriptive context only.
8. External schema validation ran through the aii-json validator and passed. It is documented as external, not inside metadata.checks.

## Verification

Key checks run during the full pipeline:

- Row counts and lengths: 3,652 CDC, 5,479 SSA, 7,670 harmonized, 730 decomposition dates
- Day strata: 261/104 day-level, 260/104 seven-day block with 52 blocks of 7
- SHA-256 and byte-size verification on both raw files
- Calendar-mismatch count of zero and no duplicate dates
- All 2,000 bootstrap draws finite with zero NaN ratios
- Interval ordering and algebraic identities within tolerance
- Verdict precedence and literal flag checks
- JSON schema shape and strict no-NaN serialization

All hard checks passed. One warning deviation (the trimmed weekend-only gap shift of 0.053 above the 0.05 heuristic) and skips for companion clauses are recorded. The full check log is `results/checks.json`.

A separate script (`results/independent_headline_audit.py`) re-derived headline point estimates, six displayed interval endpoints, verdict booleans, and file hashes from raw CSV rows and raw bootstrap draws. It used a code path independent of the main analysis modules. The audit passed (`overall` true), and a shuffled-birth placebo failed the direction-specific verdict as expected. In the placebo, shuffled birth counts produced a gap change of only 0.569 points, below the 1.0-point threshold, so the rule labeled it "no material difference." The audit did not independently re-derive holiday bootstrap intervals, seven-day-block grouping, or weekday-profile and full annual intermediates beyond 1994, 2010, and 2014. Those remain covered by the method checks.

External schema validation passed. Full run checks totaled 225 PASS, 1 WARN, 3 SKIP, and 0 FAIL. Smoke checks totaled 213 PASS, 1 WARN, 10 SKIP, and 0 FAIL.

## Publication exclusions

Paths matching these patterns are excluded from the published repository: `smoke/`, `scratch/`, `__pycache__/`, `.venv/`, `logs/`, `.repl_agent.ptylog`, and `.aii_claude_session.json`. These patterns are recorded in `metadata.upload_ignore_regexes` in the output artifact.

## Restoring removed files

No files were removed. The manifest at `.aii/manifest.yaml` has an empty entries list with no delete decisions. The two raw CSV tables are present in `data/` and can be re-fetched by running `.venv/bin/python method.py`. The script downloads them from the FiveThirtyEight GitHub repository with fallback URLs recorded in `results/data_provenance.json`. The local environment can be recreated with the two install commands above, and smoke outputs with `method.py --smoke`.
