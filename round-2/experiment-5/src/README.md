# Weekday births alone account for the 2009-to-2014 U.S. birth-gap decline

## Overview

U.S. births cluster on weekdays and thin out on weekends. The weekday-weekend gap, defined as 100 times (1 minus weekend mean divided by weekday mean), fell from 38.88 percent in 2009 to 35.55 percent in 2014, a decline of 3.33 percentage points. This experiment asks whether that fall is explained by changes on weekdays alone, on weekends alone, or on both. The analysis uses an arithmetic what-if decomposition on SSA daily birth counts for the two years. It is not a causal model. The underlying data contain only dates, day-of-week labels, and birth counts, with no delivery method, gestational age, indication, state, hospital, or hour-of-day fields.

## What was done and results

The pipeline harmonizes two public daily birth tables republished by FiveThirtyEight: a CDC/NCHS file (1994 through 2003, 3,652 rows) and an SSA file (2000 through 2014, 5,479 rows). The harmonized series spans 7,670 unique dates. CDC rows fill 1994 through 1999, SSA rows fill 2000 through 2014, and the 2000 through 2003 overlap serves as a calibration check.

The main analysis uses SSA rows for 2009 and 2014, 730 dates total (261 weekday and 104 weekend per year).

- 2009: weekday mean 12,912.5 births, weekend mean 7,892.5 births, gap 38.88 percent.
- 2014: weekday mean 12,226.1 births, weekend mean 7,880.0 births, gap 35.55 percent.

The weekday mean fell by 686.4 births per date (5.32 percent), while the weekend mean barely moved, down 12.6 births per date (0.16 percent). A uniform proportional decline (K = 0.957) would leave the gap unchanged at 38.88 percent, so the observed fall reflects differential decline.

The weekday-only contribution to the gap change is -3.43 points and the weekend-only contribution is +0.10 points. The two terms sum to -3.33 points (recovery 1.002), with a negligible interaction of +0.01 points. These are arithmetic identities, not causal attributions.

Bootstrap uncertainty (B = 2,000, fixed seed 12345, day-level resampling within each year) gives 95 percent intervals of -4.30 to -2.60 for the weekday-only contribution and -1.11 to +1.29 for the weekend-only contribution. The weekend-only interval includes zero, while every weekday-only draw is negative. A seven-day-block bootstrap confirms the same zero-inclusion pattern. Bootstrap intervals summarize within-year date-resampling variability. The point estimate is reported separately from the draw median.

## Verdict and anchor sensitivity

Under the fixed literal rule, one side alone accounts for the whole fall (weekday-only). The weekday-only contribution (3.43 points in magnitude) exceeds the observed decline (3.33 points). The weekend-only contribution is near zero and its 95 percent bootstrap interval includes zero. Both day-level and block-level strata agree.

This verdict is anchor-dependent. The 2010 gap is 38.88 percent, nearly identical to 2009 (a raw difference of less than 0.01 points), yet the 2010-anchored contrast produces a both-sides-expected label. Under the 2010 anchor, weekend births rose from 7,637.9 to 7,880.0 per weekend date (up about 242.1 births, +3.17 percent) while weekday births fell from 12,496.7 to 12,226.1 (down about 270.6, -2.17 percent). Both 2010-anchor contributions are negative (-1.94 points weekend, -1.35 points weekday), both intervals exclude zero, and recovery is 0.987. From 2009 to 2014, weekend births barely changed (-0.16 percent), so only the weekday side matters. The difference in verdicts arises because weekend births rose from the low 2010 level but held steady from 2009. Any interpretation should carry this anchor dependence as a qualification.

## Scope and caveats

The decomposition is a what-if bookkeeping exercise. It partitions the observed gap change into additive terms but does not identify causes. The data contain no delivery method, scheduling indication, gestational age, state, hospital type, or time-of-day field.

The 95 percent bootstrap intervals use a fixed seed and B = 2,000 draws. They summarize within-year date-resampling variability and are not confidence intervals for a population parameter. The 1.0-point materiality threshold and the one-side criterion are fixed ex ante and never tuned to the data.

## Repository layout and outputs

- `method.py` -- full pipeline CLI (smoke, compute-only, and default modes).
- `src/birthgap_core_2009.py` -- core formulas, bootstrap, and verdict logic.
- `src/birthgap_data_2009.py` -- data validation, harmonization, and strata helpers.
- `data/` -- staged raw CSV tables and `dependency_reference/` fixtures for the 2010-anchor contrast.
- `results/` -- `decomposition_2009_anchor.csv`, `verdict.json`, `year_means.csv`, `anchor_comparison.csv`, `bootstrap_summary.json`, `bootstrap_draws.npz`, `reporting_values.json`, `secondary_checks.json`, and other diagnostic outputs.
- `prose.json` -- writer-supplied title, summary, and interpretation.
- `full_method_out.json` -- final structured output conforming to the exp_gen_sol_out schema.

No figure was produced and no caption is included.

## Running and reproduction

Requires Python 3.12 (CPU-only). Set up the environment with:

```
uv venv .venv --python=3.12
uv pip install numpy==2.6.0 pandas==3.1.2 requests==2.34.2 loguru==0.8.0
```

Run modes (flags are mutually exclusive):

- Smoke schema test: `.venv/bin/python method.py --smoke` (B = 20, writes `smoke/` only).
- Compute-only: `.venv/bin/python method.py --compute-only` (B = 2,000, writes `results/` and `checks.json`).
- Full definitive run: `.venv/bin/python method.py` (requires `prose.json`; writes `full_method_out.json` and all results).

Same-seed repeat runs produce byte-identical outputs.

## Checks and gates

The pipeline records every gate in `results/checks.json`. The compute-only run produced 610 PASS, 0 WARN, 0 FAIL, and 5 SKIP records. The final full run adds payload, schema, and artifact checks and is also expected to have zero failures or warnings.

## Deviations and limitations

- The optional waterfall figure was omitted under the time budget. No figure was produced.
- The 2010-anchor bootstrap intervals come from a staged dependency reference fixture rather than a fresh recomputation.
- A dependency artifact reports a residual weekend term of 1.98 points using a different formula; that value is excluded here, and the direct weekend-only contribution of -1.94 points is used for the 2010 contrast.
- The holiday-excluded diagnostic uses its own federal-holiday definition and does not quote the dependency's holiday figure.
- Five SKIP records cover four companion clauses and the omitted figure.

## Restoring removed files

No heavy file is marked for deletion. The manifest (entries: []) is empty, so there are no removed-file restoration commands. The `.venv/` directory can be regenerated with the environment setup commands above. If raw CSV files are missing, the pipeline attempts documented public download routes and fails closed with a data-unavailable verdict rather than fabricating results.

## Manifest and upload exclusions

Upload-ignore patterns exclude `smoke/`, `scratch/`, `__pycache__/`, `.venv/`, and `.repl_agent.ptylog`. The `.aii/` directory is present and untouched. Manifest entries: [].
