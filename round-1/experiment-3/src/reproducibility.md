# Reproduction steps

## Prerequisites

Ubuntu Linux, CPU only, 2 vCPUs, 16 GB RAM, no GPU. Python 3.12.14 and uv must be available on a standard Ubuntu base. No extra apt packages, API keys, environment variables, or system services are needed.

## Clone and set up

Clone the repository and change into the artifact directory that holds `method.py`.

Create a virtual environment and install packages with uv (not pip).

```
uv venv .venv --python=3.12
uv pip install numpy pandas matplotlib requests loguru jsonschema
```

That unpinned install resolves to the 24 exact versions recorded in `pyproject.toml` (project name `birthgap-weekday-weekend-gap-study`, version 0.1.0, requires Python >=3.12,<3.13). To reproduce the exact frozen set, install the pinned versions directly.

```
uv pip install \
  attrs==26.1.0 certifi==2026.11.20 charset-normalizer==3.5.3 \
  contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 idna==3.22 \
  jsonschema==4.26.0 jsonschema-specifications==2025.9.1 \
  kiwisolver==1.5.1 loguru==0.8.0 matplotlib==3.11.2 numpy==2.6.0 \
  packaging==26.4 pandas==3.1.2 pillow==13.0.0 pyparsing==3.3.4 \
  python-dateutil==4.0.0 referencing==0.37.0 requests==2.34.2 \
  rpds-py==2026.12.2 typing-extensions==4.16.0 tzdata==2026.6 \
  urllib3==2.8.1
```

Verify that the installed set matches.

```
uv pip freeze --python .venv/bin/python
```

## Data

`method.py` downloads both datasets automatically into `data/` on first run if they are absent. No other data are downloaded and no data are synthesized.

| File | Rows | Bytes | SHA-256 |
|------|------|-------|---------|
| `US_births_1994-2003_CDC_NCHS.csv` | 3,652 | 64,494 | `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011` |
| `US_births_2000-2014_SSA.csv` | 5,479 | 96,748 | `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910` |

The primary download URL is `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/<filename>`. Fallback URLs (jsDelivr mirror, GitHub contents API) are recorded in `results/data_provenance.json`. Hashes and byte sizes are verified before use. The files are also present in `data/` after any run.

## Run steps

All steps run in order. Use the virtual environment Python at `.venv/bin/python`.

### 1. Smoke test

```
.venv/bin/python method.py --smoke
```

A small test with B=20 bootstrap resamples. It writes outputs to `smoke/`, including `smoke/full_method_out.json` (390,007 bytes). Observed runtime was 1.719 seconds inside the method and 2.85 seconds finished. Checks totaled 224 with 213 PASS, 1 WARN, 10 SKIP, and 0 FAIL. Smoke outputs are excluded from publication and are not a scientific result.

### 2. Full run

```
.venv/bin/python method.py
```

The full run uses B=2,000 bootstrap resamples with seed 12345 and requires `prose.json` beside `method.py`. Observed runtime was 2.516 seconds inside the method and 2.69 seconds finished. It writes `full_method_out.json` (393,849 bytes) at the repository root and all files under `results/`. Checks totaled 229 with 225 PASS, 1 WARN, 3 SKIP, and 0 FAIL. No randomness runs outside the seeded bootstrap resamples.

### 3. Compact output formatting

Generate compact copies of the full output.

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py \
  --input full_method_out.json
```

This writes `mini_method_out.json` (290,815 bytes) and `preview_method_out.json` (127,841 bytes), keeping three example items and compacting or truncating the rest. The original `full_method_out.json` stays at 393,849 bytes. Verify sizes with the following command, expecting about 385K, 284K, and 125K.

```
ls -lh full_method_out.json mini_method_out.json preview_method_out.json
```

All three are well below the 100 MB file-size limit and need no splitting.

### 4. Schema validation

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py \
  --format exp_gen_sol_out --file full_method_out.json
```

The expected result is PASSED with exit code 0. The value in `metadata.sample_fingerprint` is `98d31343d688f9440c1407e486ed79f1879c4ceb7edd703124b79cfa30b24b5b` for 7,670 harmonized dates. The value in `metadata.piece_sample_fingerprint` is `ca84ee5cd3e91ab74a052d8f711fc341993615d8853273427312b58f0a22b675` for 730 piece dates.

### 5. Paper waterfall figure

A separate chart generator reads `figures/gap_decomposition_spec.json` and renders a waterfall chart of the five values in the gap change (the 2010 gap at 38.88, the weekend-only step at -1.94, the weekday-only step at -1.35, the interaction at -0.04, and the 2014 gap at 35.55). It writes `results/gap_decomposition.pdf` and `results/gap_decomposition.png`. Font fallback warnings about CMU Serif are harmless. The PNG is listed in the artifact.

### 6. Card waterfall figure

The same chart generator, in its card-canvas mode, reads `card/figure_spec.json` and writes `card/figure.png`. This card figure uses the same five values as the paper figure but with a different canvas layout and labels. It is a separate figure from `results/gap_decomposition.png`.

### 7. Independent headline audit

```
.venv/bin/python results/independent_headline_audit.py
```

This script re-derives headline results from raw CSV rows and raw bootstrap draw arrays with a code path independent of `birthgap_core.py` and `birthgap_data.py`. It rewrites `results/independent_headline_audit.json`. The expected top-level booleans are all true.

- `audit_pass_claims` true
- `audit_pass_ci` true
- `audit_pass_placebo_fails` true
- `audit_overall_pass` true
- `claim_failures` empty list

The audit independently re-derived from raw data the following items:

- Row, byte, and SHA-256 checks on both CSV files
- Harmonized 7,670-row series and 1,461-date overlap
- Main decomposition series of 730 dates with 261 weekday and 104 weekend dates per year
- Headline per-date means, totals, gap values, what-if steps, shares, and recovery
- Key annual gaps for 1994, 2010, and 2014
- Seven-day trimmed shifts and the sole 0.053-point warning
- Holiday-exclusion point variants (all-holiday and weekday-holiday-only)
- Out-of-hospital arithmetic
- Checks summary counts (225 PASS, 1 WARN, 3 SKIP, 0 FAIL)
- Draw finiteness, zero denominator events, and stored-draw match
- Six displayed bootstrap interval endpoints for the weekend-only step, weekday-only step, and gap change in both day-level and block strata, with their zero-exclusion claims
- Verdict booleans for day-level, block-level, and alternate seed 12346

The audit also ran a shuffled-birth placebo. Birth counts were shuffled within each year using permutation seed 20261230, then resampled with seed 12345 and B=2,000. Placebo point values were G2010 -1.3475, G2014 -0.7782, delta 0.5693, weekend-only step 1.5371, weekday-only step -0.9827, sum 0.5544, recovery 0.9738. Because the absolute delta of 0.569 falls below the 1.0-point threshold, the verdict rule labels this "no material difference" and the direction-specific test fails as expected.

**Audit caveat.** The audit did not independently rebuild seven-day-block date grouping or holiday bootstrap intervals. It did not re-derive the weekday profile or full 21-year annual intermediate values beyond the key years 1994, 2010, and 2014. Those quantities remain covered by the method's own checks (225 PASS, 1 WARN, 3 SKIP, 0 FAIL in the full run).

## Expected outputs and key numbers

Top-level result files and the metadata fields where headline numbers appear are listed below. There is no separate paper draft file in this repository. The downstream report draws its numbers from `metadata.results`, `metadata.summary`, `metadata.interpretation`, and `metadata.figure_caption` in the output artifact, and the complete findings are in `README.md`.

- `full_method_out.json` -- complete artifact with 117 computed examples and headline numbers in `metadata.results.decomposition.point`, `metadata.results.bootstrap`, `metadata.results.verdict`, `metadata.results.secondary`, `metadata.results.auxiliary`, `metadata.results.reporting_values`, `metadata.summary`, `metadata.interpretation`, and `metadata.figure_caption`
- `results/decomposition.csv` -- 14 statistics with point, median, and interval bounds
- `results/bootstrap_summary.json` -- parameters, medians, intervals, fraction-negative counts
- `results/bootstrap_draws.npz` -- per-replicate draw values
- `results/verdict.json` -- exact label, clause booleans, thresholds
- `results/reporting_values.json` -- rounded and raw presentation values
- `results/annual_gap_series.csv` -- 21 rows, 1994-2014 annual gap and means
- `results/weekday_profile.csv` -- weekday mean changes, descriptive only
- `results/checks.json` -- complete check log with summary counts
- `results/independent_headline_audit.json` -- audit result
- `results/gap_decomposition.png` and `.pdf` -- paper waterfall chart
- `card/figure.png` -- card waterfall chart
- `card/card_text.json` -- plain card text
- `mini_method_out.json` and `preview_method_out.json` -- compact outputs
- `README.md` -- complete findings

### Principal headline numbers

The main decomposition dataset covers 730 SSA dates (365 per year), with 261 weekday and 104 weekend dates per year.

| Quantity | 2010 | 2014 | Change |
|----------|------|------|--------|
| Total births | 4,055,975 | 4,010,532 | -45,443 (-1.12%) |
| Weekday total | 3,261,638 | 3,191,016 | -70,622 |
| Weekend total | 794,337 | 819,516 | +25,179 |
| Weekday per-date mean | 12,496.7 | 12,226.1 | -2.17% |
| Weekend per-date mean | 7,637.9 | 7,880.0 | +3.17% |
| Weekend birth share | 19.58% | 20.43% | +0.85 percentage points |
| Weekday-weekend gap | 38.88 points | 35.55 points | -3.33 points |

What-if steps in the 3.33-point gap fall (point estimates, separate from bootstrap medians):

| Step | Points | Share |
|------|--------|-------|
| Weekend-only (what-if gap 36.94) | -1.94 | 58.1% |
| Weekday-only (what-if gap 37.53) | -1.35 | 40.6% |
| Interaction | -0.04 | not applicable |
| Sum of steps | -3.29 | recovery 98.7% |

Recovery is 98.71% raw (0.9871353). The protocol headline of 98.8% comes from rounded components (-3.29 / -3.33 = 0.98799).

Baselines. The uniform-date reference gives gap 0 (weekday date share 5/7, weekend 2/7). The uniform proportional decline scales all dates by K = 4,010,532 / 4,055,975 (about 0.989) and leaves the gap at 38.88 with zero change.

Day-level bootstrap (B=2,000, seed 12345, strata of 261 weekday and 104 weekend dates per year):

| Quantity | Median | 95% interval |
|----------|--------|--------------|
| Weekend-only step | -1.94 | -3.16 to -0.67 |
| Weekday-only step | -1.35 | -2.17 to -0.55 |
| Gap change | -3.35 | -4.84 to -1.86 |

Block sensitivity (52 blocks of 7 consecutive dates per year, 260 weekday and 104 weekend dates; Dec 31 dropped with births of 9,751 on 2010-12-31 and 11,990 on 2014-12-31):

| Quantity | Median | 95% interval |
|----------|--------|--------------|
| Weekend-only step | -1.94 | -2.94 to -0.97 |
| Weekday-only step | -1.37 | -2.30 to -0.53 |
| Gap change | -3.38 | -4.26 to -2.61 |

All six displayed step and gap-change intervals exclude zero in both strata. The verdict is "both sides contribute as expected" in both strata structures and with alternate seed 12346. Both steps are negative with magnitude above 0.5 points, both intervals exclude zero, their sum recovers at least 80% of the observed fall, and neither alone reaches the full fall.

Seven-day trimmed shifts. The largest gap-change or step shift is 0.047 points, below the 0.05 heuristic (PASS). The trimmed weekend-only what-if gap shift is 0.053 points, above 0.05 (sole WARN). This warning is in `metadata.deviations` and the verdict is unchanged.

Holiday checks. Six federal holidays removed per year (2010 holidays Jan 1, May 31, Jul 4, Sep 6, Nov 25, Dec 25; 2014 holidays Jan 1, May 26, Jul 4, Sep 1, Nov 27, Dec 25). All-holiday strata have 257 weekday and 102 weekend dates in 2010, 255 weekday and 104 in 2014. All-holiday point gap change is -3.02 with weekend-only step -1.78 and weekday-only step -1.21. Holiday bootstrap (B=2,000, seed 12345) gives weekend-only step median -1.77 with interval -2.91 to -0.49, weekday-only step median -1.21 with interval -1.79 to -0.57, and gap change median -3.01 with interval -4.41 to -1.61. Weekday-holiday-only variant (point-only, no bootstrap) gives gap change -3.17, weekend-only step -1.93, weekday-only step -1.20. Only the all-holiday variant has a verdict label. The weekday-holiday-only variant is point-only.

Annual context from the harmonized 7,670-date series (1994-2014). The gap in 1994 was 26.63 points (weekday mean 11,728.0, weekend mean 8,604.6). The gap rose 12.25 points from 1994 to 2010 and stands 8.92 points above 1994 at the 2014 value. SSA and CDC overlap 2000-2003 (1,461 dates, yearly gap differences up to 0.28 points, used for calibration only).

Out-of-hospital births rose from 32,596 in 2009 (0.79% of births) to 58,743 in 2014 (1.47%), a gain of 26,147 (80.2%). This gain is similar in size to the raw weekend birth rise of 25,179. The tables lack a place-of-birth variable, so this is arithmetic context with no causal attribution.

## Summary of checks

All hard checks passed. External schema validation passed. One warning (trimmed weekend-only gap shift of 0.053) and three skips (companion protocol clauses) are recorded. The independent audit passed with `overall` true, and the placebo failure confirms that the direction-specific test is not a generic labeling rule.

`logs/` and `smoke/` are excluded from publication and are optional diagnostic outputs. No files were deleted.
