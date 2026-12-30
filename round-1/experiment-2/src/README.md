# Which weekdays lost births between 2010 and 2014?

## Question

Did births per day on Tuesday, Wednesday and Thursday dates fall by at least 2%
between 2010 and 2014 while Saturday and Sunday rose by at least 2% and Monday
and Friday barely changed, rather than all weekdays falling alike?

## Answer

Decision branch (a). The final verdict is **as expected: weekday redistribution
toward weekends**. The three conditions `shape_expected`,
`ci_separated_day_level` and `strict_band_guard` are all true. All 37 hard
checks pass with 0 failures across 46 total checks (one informational figure
check is non-hard).

## Data and sample

The analysis harmonizes two public FiveThirtyEight tables of daily U.S. birth
counts into one series. CDC/NCHS covers 1994 to 2003 (3,652 rows, 64,494
bytes) and SSA covers 2000 to 2014 (5,479 rows, 96,748 bytes). The harmonized
series keeps CDC rows for 1994 through 1999 (2,191 dates) and SSA rows for 2000
through 2014 (5,479 dates), giving 7,670 frozen daily dates. Both the 2010 and
2014 endpoints come from SSA.

The CDC/SSA overlap for 2000 through 2003 (1,461 dates) is used only for
calibration. Per-year gap differences between SSA and CDC range from 0.161 to
0.280 percentage points. No overlap rows enter the harmonized analysis series.

All calendar dates are used. There is one fold (k = 1), no subset selection, and
no train/test split. The sample fingerprint is the SHA-256 hex digest of the
sorted date identifiers (YYYY-MM-DD) joined by newlines:

```
98d31343d688f9440c1407e486ed79f1879c4ceb7edd703124b79cfa30b24b5b
```

Raw table files:

- `data/US_births_1994-2003_CDC_NCHS.csv` (64,494 bytes, 3,652 rows)
- `data/US_births_2000-2014_SSA.csv` (96,748 bytes, 5,479 rows)

## Method

For each weekday d (Monday = 1 through Sunday = 7), compute the per-date mean
births in 2010 and in 2014. The percent change p_d is
100 * (mean_2014 - mean_2010) / mean_2010.

Groups combine weekdays as follows:

| Group   | Days included        |
|---------|----------------------|
| TTh     | Tue, Wed, Thu        |
| WTh     | Wed, Thu             |
| weekend | Sat, Sun             |
| MonFri  | Mon, Fri             |
| weekday | Mon through Fri      |

Two bootstrap resampling designs run with seed 12345 and B = 2000 draws (not
reduced). Each design draws a fresh RNG.

**Day-level (primary).** Resample date rows with replacement, stratified by
(year, day-of-week). Each weekday's date count (52 or 53) is preserved.

**Seven-day-block (confirmation).** For each of the two 365-day years 2010 and
2014, form 52 consecutive seven-day blocks and one fixed Dec 31 leftover day.
Resample the 52 blocks with replacement.

All intervals are 95% percentile intervals at the [2.5%, 97.5%] quantiles
(asymmetric).

## Verdict thresholds

The thresholds are pre-registered and unchanged.

| Criterion | Threshold |
|-----------|-----------|
| Tue/Wed/Thu point change | each at most -2% |
| Sat/Sun point change | each at least +2% |
| Mon/Fri absolute point change | each at most 0.5% |
| Day-level TTh interval high | below 0 |
| Day-level weekend interval low | above 0 |
| Strict band guard: Tue/Wed/Thu day CI high | at most -0.5% |
| Strict band guard: Sat/Sun day CI low | at least 0% |
| Block TTh interval high | below 0 |
| Block weekend interval low | above 0 |

The verdict branch rule requires `shape_expected`, `ci_separated_day_level` and
`strict_band_guard` all true.

## Main results table

| Weekday   | Point %  | Day-level 95% CI         | Block-level 95% CI        |
|-----------|----------|--------------------------|---------------------------|
| Monday    | +0.4383  | [-2.6493, +3.8208]       | [-2.536, +3.875]          |
| Tuesday   | -2.3727  | [-3.6396, -1.0496]       | [-3.735, -1.100]          |
| Wednesday | -4.6883  | [-6.7823, -2.7703]       | [-6.907, -2.693]          |
| Thursday  | -3.8537  | [-7.0447, -0.7949]       | [-6.945, -0.836]          |
| Friday    | -0.1039  | [-3.0978, +3.3119]       | [-3.041, +3.276]          |
| Saturday  | +3.3551  | [+1.638, +5.237]         | [+1.641, +5.291]          |
| Sunday    | +2.9611  | [+1.330, +4.578]         | [+1.341, +4.623]          |

Monday and Friday day-level intervals hold zero (hollow markers in the figure).
Tuesday through Thursday and both weekend days exclude zero.

| Group   | Point %  | Day-level 95% CI       | Block-level 95% CI      |
|---------|----------|------------------------|--------------------------|
| TTh     | -3.6380  | [-4.994, -2.323]       | [-4.954, -2.371]         |
| WTh     | -4.2716  | [-6.171, -2.377]       | [-6.128, -2.409]         |
| weekend | +3.1698  | [+1.986, +4.416]       | [+2.001, +4.417]         |
| MonFri  | +0.1516  | [-2.056, +2.591]       | [-1.984, +2.489]         |
| weekday | -2.1652  | [-3.342, -0.949]       | [-3.360, -0.936]         |

## Baseline gap and decomposition

The pooled weekday-vs-weekend gap is G = 100 * (W - E) / W, where W and E are
the per-date means for weekday and weekend dates in a given year.

| Year | G (%)    | Per-date weekday W | Per-date weekend E | W/E ratio  |
|------|----------|--------------------|--------------------|------------|
| 1994 | 26.6320  | 11,728.0           | 8,604.6            | 1.363      |
| 2010 | 38.8810  | 12,496.7           | 7,637.9            | 1.636      |
| 2014 | 35.5481  | 12,226.1           | 7,879.9            | 1.552      |

The gap fell 3.3329 points from 2010 to 2014. The day-level 95% CI on the gap
fall is [2.2896, 4.3626] points and the block-level 95% CI is [2.2745, 4.3675]
points. The descriptive 1994-to-2010 gap rise was 12.2490 points.

Decomposing the 2010-to-2014 gap fall into weekday-only and weekend-only
contributions: the weekday-only portion is 1.3527 points (about 40.6% of the
fall) and the weekend-only portion is 1.9802 points (about 59.4%). The
weekday-only share of 0.4059 is below 0.9, so the decline is not attributable
to weekday shifts alone. The counterfactual gap G_cf, holding weekend means at
their 2010 values, is 37.5283% and the counterfactual gap fall is 1.3527 points.

Total births fell from 4,055,975 in 2010 to 4,010,532 in 2014 (-1.1204%).
Pooled weekday volume fell -2.1652% and weekend volume rose +3.1698%. The
weekday share of total births moved from 80.42% to 79.57% and the weekend share
from 19.58% to 20.43%.

The gap-fall birth equivalent at the 2010 weekday basis is about 417 births per
weekday date.

## Noise scale (2010)

Using ddof = 0 (population SD, matching quoted targets): weekday daily SD
968.1, SE 59.9, weekend daily SD 586.0, SE 57.5, SE of weekday-weekend
difference 83.0. Using ddof = 1 (sample SD): weekday SD 970.0, SE 60.04,
weekend SD 588.9, SE 57.74, SE of difference 83.30.

## Descriptive sensitivity: holiday-excluded table

Excluding Sunday-to-Monday observed federal holiday substitutes (2010: 11
holiday dates of which 9 are weekday, 2 weekend. 2014: 10 holiday dates, all
weekday), the descriptive holiday-excluded point changes are:

| Weekday   | Excluded point % |
|-----------|------------------|
| Monday    | -0.0540          |
| Tuesday   | -2.3831          |
| Wednesday | -4.0562          |
| Thursday  | -3.0606          |
| Friday    | -0.3180          |
| Saturday  | +2.8733          |
| Sunday    | +2.9878          |

The TTh combined change is about -3.18%, the weekend combined change is about
+2.93%, and the MonFri combined change is about -0.20%. The holiday-excluded gap
fall is 3.0966 points. This table is descriptive only and does not drive the
verdict. The shared-protocol 3.02-point quote is not asserted.

## Contrast: 1994 to 2010

All five weekday per-date means rose from 1994 to 2010: Mon +8.09%, Tue +7.44%,
Wed +7.83%, Thu +6.96%, Fri +2.59%. Both weekend per-date means fell: Sat
-9.66%, Sun -12.87%. The 1994-to-2010 pattern is the reverse of the 2010-to-2014
pattern and is reported as descriptive context only.

## Interpretive limits

The aggregate national daily tables contain no delivery method, place of birth
or clinical indication. The weekday pattern is an association, not causal proof.
Weekday and weekend births are counted but not explained. The turning-point
peak-in-2009-or-2010 probability and post-2010 slope interval belong to a
separate piece and are not computed here. No dependencies are staged. No
delivery-method or place-of-birth causal claim is made.

## Figure

The file `results/fig_weekday_changes.png` (also as PDF at
`results/fig_weekday_changes.pdf`) shows one row per weekday, Monday through
Sunday. Each row has a blue solid bar for the point percent change and a primary
day-level 95% percentile interval. An amber dashed thinner bar shows the
confirmation block-level interval. A filled blue dot marks weekdays whose
day-level interval excludes zero, and a hollow grey dot marks weekdays whose
interval holds zero (Monday and Friday). A vertical zero line separates gains
from losses. Right-side labels give the value and day-level interval in the
format "Monday 0.44% [-2.65, 3.82]". The title is "Birth-count percent change
by weekday date, 2010 to 2014". The figure specification is at
`results/fig_weekday_changes_spec.json`.

A separate card figure at `card/figure.png` (about 74 KB) is a slide-style
horizontal bar chart rendered by the aii-fig-gen chart generator in card mode
from `card/figure_spec.json`. It shows percent-change bars for each weekday
sorted by value, with amber bars for decreases and green for increases. This
figure is not the paper figure.

## How to run

**Prerequisites.** Install [uv](https://github.com/astral-sh/uv). Python 3.12
or newer is required. Pinned dependencies are numpy 2.6.0 and loguru 0.8.0,
locked in `pyproject.toml` and `uv.lock`.

**Mini diagnostic run.** Runs a small schema-shaped test with 25 bootstrap
draws and writes `scratch/mini_test_out.json` (78,744 bytes) and
`scratch/mini_sizing_report.json` (1,156 bytes), 79,900 bytes in total
(about 80 KB):

```
uv run method.py --mini
```

**Full run.** Writes all files in `results/`, the log at `logs/run.log`, and
the single output file `full_method_out.json`:

```
uv run method.py
```

The output file `full_method_out.json` follows the `exp_gen_sol_out` schema,
with top-level keys `metadata` and `datasets`. The single dataset contains 53
examples. The examples are 7 weekday change rows, 5 grouped change rows, 1 pooled
baseline and gap row, 1 verdict row, 21 annual weekday-versus-weekend gap rows
for 1994 through 2014, 4 overlap calibration rows for 2000 through 2003, 7
descriptive weekday contrast rows for 1994 through 2010, and 7 descriptive
holiday-excluded weekday rows for 2010 through 2014. Every example input and
output value is taken from actual computed results rows; none is placeholder,
copied, or estimated. The mini sizing estimate was about 362 KB (band about 290
to 435 KB) and was checked against the actual 309 KB after the full write (ratio
0.8535, within the band).

**Figure regeneration (optional).** The figure is not needed to reproduce the
JSON outputs. To regenerate it, set the environment variable
`AII_FIG_GEN_CHARTS_SCRIPTS` to the charts/scripts directory of the installed
aii-fig-gen skill and run:

```
python3 src/render_figure.py \
  --results-dir results \
  --spec-out results/fig_weekday_changes_spec.json \
  --out-stem results/fig_weekday_changes
```

The render script is hand-written matplotlib because the chart_gen
forest/bar templates do not carry asymmetric percentile intervals. The
environment's python3 needs matplotlib, numpy, pandas and scipy installed.

**Card figure regeneration (optional).** To regenerate `card/figure.png`, run
the installed aii-fig-gen chart generator in card mode on `card/figure_spec.json`.

## Reproduction and independent re-derivation

Full step-by-step Ubuntu instructions are in `reproducibility.md`.

The independent audit script `results/independent_recheck.py` reads the two
raw CSV tables directly, imports no code from `src/`, and recomputes every
headline weekday point change, group change, gap value, decomposition, baseline,
and both bootstrap summary sets by separate logic. It compares its results to
the produced CSV rows and JSON values. The maximum absolute difference across
all 7 weekday rows and 26 bootstrap-statistic rows is 0.0. Verdict booleans
match exactly. Placebo variants (constant births by weekday, uniform weekday
fall with no weekend rise, and five shuffled-birth trials) all fail the
expected-branch test. Results are recorded in `results/independent_recheck.json`.

## Repository layout

```
method.py                  Entry point; dispatches mini or full run
pyproject.toml             Project metadata and pinned dependencies
uv.lock                    Locked dependency versions

src/
  __init__.py
  config.py                Constants, thresholds, file paths
  data_io.py               Fetch/verify raw CSV tables, build harmonized series
  prepare.py               Compute per-weekday and per-group means, gap table
  bootstrap.py             Day-level and seven-day-block bootstrap functions
  run_inference.py         Run both bootstrap designs, collect intervals
  verdict.py               Apply pre-registered thresholds, choose branch
  reference.py             55 hard reference checks against plan values
  output.py                Write CSV, JSON and verdict.txt results
  payload.py               Build exp_gen_sol_out schema output
  run_analysis.py          Top-level orchestrator called by method.py
  render_figure.py         Optional matplotlib figure generation
  metadata_description.txt Plain prose summary of what the artifact did

data/
  US_births_1994-2003_CDC_NCHS.csv
  US_births_2000-2014_SSA.csv

results/
  results.json             Full structured output (about 171 KB)
  verdict.txt              Human-readable verdict record
  weekday_changes_2010_2014.csv
  gap_series_1994_2014.csv
  bootstrap_stats.csv
  reference_checks.csv
  holiday_excluded_weekday_changes.csv
  fig_weekday_changes.png  Figure (about 138 KB)
  fig_weekday_changes.pdf  Figure (about 18 KB)
  fig_weekday_changes_spec.json
  independent_recheck.py   Independent audit script
  independent_recheck.json Audit results (max abs diff 0.0)

logs/
  run.log                  Loguru-formatted run log

scratch/                   Working probes, mini-test output, sizing report,
                           figure crops; not deliverables, excluded from
                           publication

card/
  figure.png               Card figure (about 74 KB)
  figure_spec.json         Card figure specification

full_method_out.json       Single exp_gen_sol_out output (309,318 bytes)
mini_method_out.json       Mini output (240,253 bytes, 3 examples)
preview_method_out.json    Preview output (175,121 bytes, 3 examples, truncated)
reproducibility.md         Step-by-step reproduction instructions
README.md                  This file
```

## Restoring removed files

The `.aii/manifest.yaml` file has `entries: []`. No heavy or deleted entry
exists and nothing was removed by the manifest. All tables, results, figures,
code and logs remain in the repository.

If the raw CSV tables in `data/` are ever missing, re-fetch them from the fixed
FiveThirtyEight GitHub URLs:

- CDC: https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv
  (expected: 64,494 bytes, 3,652 rows)
- SSA: https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv
  (expected: 96,748 bytes, 5,479 rows)

Place both files in `data/` and run `uv run method.py`, which re-checks SHA-256
hashes on load. The `.venv` directory (about 62 MB) is a tool cache recreated
automatically by `uv run`. Files in `scratch/` are transient and regenerable.
