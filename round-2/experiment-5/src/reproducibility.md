# Reproduction instructions

These steps reproduce the full 2009-anchor weekday-weekend birth-gap analysis on
Ubuntu Linux CPU-only hardware. Every path is relative to this artifact folder
(the directory containing `method.py`, `pyproject.toml`, `data/`, `src/`, and
`results/`), except the explicitly allowed full skill-path commands for the
`aii-json` scripts, which are given as instructed.

## 1. Getting the artifact

Clone the public GitHub repository and `cd` into the artifact folder published
for this experiment. The folder contains `method.py`, `src/birthgap_core_2009.py`,
`src/birthgap_data_2009.py`, `data/`, `results/`, `prose.json`, `README.md`,
`pyproject.toml`, and `reproducibility.md`. The two declared dependency artifacts
are published as sibling folders `round-1/experiment-2` and `round-1/experiment-3`;
the raw daily tables and the staged 2010-anchor reference fixture needed here are
already vendored in this artifact's `data/` directory, so no sibling path is
needed at run time.

## 2. System, Python, virtual environment, and exact libraries

Production environment: Ubuntu Linux, CPU-only, compute profile `cpu_basic`
(2 vCPUs, 16 GB RAM, 100 GB disk), no GPU and no VRAM. CPython 3.12.14 was
provided by uv 0.6.14. No apt/system packages were installed by the method;
`git` is only needed to clone the repository, and `uv` plus a Python 3.12
interpreter must already be available on Ubuntu.

The environment was created and populated with uv (not pip):

```
uv venv .venv --python=3.12
uv pip install numpy==2.6.0 pandas==3.1.2 requests==2.34.2 loguru==0.8.0
uv pip freeze --python .venv/bin/python
```

The freeze listed the following ten exact versions, all pinned in `pyproject.toml`
 under project `birthgap-weekday-only-2009`, version `1.0.0`, with
`requires-python = ">=3.12,<3.13"`:

```
certifi==2026.11.20
charset-normalizer==3.5.3
idna==3.22
loguru==0.8.0
numpy==2.6.0
pandas==3.1.2
python-dateutil==4.0.0
requests==2.34.2
tzdata==2026.6
urllib3==2.8.1
```

To recreate that exact frozen set without relying on resolver drift, install all
ten pins directly:

```
uv pip install certifi==2026.11.20 charset-normalizer==3.5.3 idna==3.22 \
  loguru==0.8.0 numpy==2.6.0 pandas==3.1.2 python-dateutil==4.0.0 \
  requests==2.34.2 tzdata==2026.6 urllib3==2.8.1
```

`pyproject.toml` was checked against the freeze: the ten pinned names and
versions match the ten installed packages exactly. There is no `uv.lock`.

## 3. Data, downloads, environment variables, API keys, and models

Two small FiveThirtyEight-republished daily tables are used and are already
committed under `data/`:

| File | Rows | Bytes | SHA-256 |
|---|---:|---:|---|
| `data/US_births_1994-2003_CDC_NCHS.csv` | 3,652 | 64,494 | `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011` |
| `data/US_births_2000-2014_SSA.csv` | 5,479 | 96,748 | `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910` |

The primary public URLs are
`https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv`
and
`https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv`.
If either vendored file is absent, `method.py` tries primary/refs-heads/GitHub-raw/
jsDelivr routes, then curl/wget with retries, then the GitHub contents API, and
verifies bytes and SHA-256 before use. Network access is optional and needed only
for that missing-file fallback; the recorded production provenance route was
`local_staged_copy_in_data_dir` for both files. If all acquisition routes fail,
the run fails closed as blocked/data unavailable with verdict `cannot_tell`; it
never fabricates rows.

`data/dependency_reference/annual_gap_series.csv`, `decomposition.csv`, and
`verdict.json` are staged copies of the 2010-anchor reference outputs from
published folder `round-1/experiment-3`; they are vendored here for comparison
and for the 2010-anchor bootstrap intervals, so no sibling read is required.
The 2010 point values themselves are re-derived from raw SSA rows.

There are no model weights, checkpoints, LLM calls, API keys, secrets, or required
environment variables. No user-uploaded private data is used. Shared Hugging Face
and uv cache variables from the host were not overridden and are not inputs to
the computation. A reader supplies only the repository files above.

## 4. Commands, in the order they were run

All commands run from the artifact folder. The fixed configuration is seed
`12345`, primary bootstrap `B=2000` (smoke `B=20`), base year 2009, comparison
year 2014, anchor contrast 2010; literal thresholds 1.0 percentage point, 0.5
percentage point minimum contribution magnitude, and 0.80 recovery, with no tuning.
Bootstrap intervals are NumPy linear 2.5th/97.5th percentiles; day-level strata
use 261 weekday and 104 weekend dates per year, and seven-day-block strata use
52 blocks of seven consecutive dates from the first 364 dates per year (December
31 dropped; 260 weekday and 104 weekend dates per resample).

### 1. Smoke run

```
.venv/bin/python method.py --smoke
```

B=20, seed 12345, two strata, writes the smoke-only outputs under `smoke/`
including `smoke/full_method_out.json` (744,476 bytes, 124 examples). The final
recorded smoke run reported 1.3053 seconds inside the method; checks totaled 563
with 558 PASS, 0 WARN, 0 FAIL, and 5 intentional SKIP records. Smoke outputs are
excluded from publication by the upload-ignore regexes and are not the scientific
result.

### 2. Compute-only full calculation

```
.venv/bin/python method.py --compute-only
```

B=2,000, seed 12345, writes standalone files under `results/` and deliberately
does not write `full_method_out.json`. The final recorded compute-only run
reported 1.5840 seconds inside the method; checks totaled 615 with 610 PASS,
0 WARN, 0 FAIL, and 5 intentional SKIP records. Running this after a full run
overwrites `results/checks.json` with the 615-record compute-only version, so the
full command below must be rerun to restore the final 643-record payload.

### 3. Definitive full run

```
.venv/bin/python method.py
```

Requires `prose.json` beside `method.py`; the repository includes the writer-supplied
verbatim title, summary, and interpretation. B=2,000, seed 12345, writes results
and one root `full_method_out.json`. The final recorded full run reported 1.6039
seconds inside the method, produced 814,187 bytes and 124 computed worked examples,
and recorded 643 checks: 638 PASS, 0 WARN, 0 FAIL, and 5 intentional SKIP records
(four companion clauses plus the omitted optional waterfall figure). `metadata.checks`
in the final payload equals the 643 records in `results/checks.json`.

### 4. Compact output variants and size check

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py \
  --input full_method_out.json
ls -lh full_method_out.json mini_method_out.json preview_method_out.json
```

This writes `mini_method_out.json` (649,520 bytes; first three examples) and
`preview_method_out.json` (287,320 bytes; first three with strings truncated)
beside the unchanged full output. The three files are far below the 100 MB
single-file limit, so no splitting is needed.

### 5. Schema validation

```
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py \
  --format exp_gen_sol_out --file full_method_out.json
```

Expected result: `Validation PASSED`, exit 0. The same validator also passes on
`mini_method_out.json` and `preview_method_out.json`.

### 6. Independent recheck

```
.venv/bin/python results/independent_recheck.py 2>&1 \
  | tee results/independent_recheck_stdout.txt
```

Wall time measured 1.256 seconds on the final check. The script imports none of
`method.py` or `src/`, reads the raw CSV rows with stdlib `csv` and `datetime.date`,
recomputes the year means/gaps/decomposition/baselines/literal verdict by separate
logic, regenerates all B=2,000 day and block resample means from raw rows with a
fresh NumPy RNG at seed 12345, compares them and all 14 per-draw statistics with
the stored arrays in `results/bootstrap_draws.npz`, computes quantiles with a
hand-written linear interpolation, and rechecks every headline claim and range/all
wording in `prose.json` and `README.md`. It writes `results/independent_recheck.json`
and the captured stdout above. Expected headline booleans are all true:
`overall_pass` true, `all_numeric_claims_true` true, `all_phrase_checks_true` true,
`max_abs_regenerated_mean_diff` 0.0, `max_abs_recomputed_stat_diff` 0.0,
`verdict.day_code`, `verdict.block_code`, and `verdict.effective_code` all
`one_side`, `verdict.anchor_2010_code` `both_sides_expected`,
`verdict.verdict_anchor_dependent` true, and
`placebo_all_fail_observed_one_side` true. The maximum absolute difference between
its independently computed headline values and `results/reporting_values.json` is
4.62e-11 (at most numerical interpolation rounding), below 1e-9.

Two zero-signal placebo/control inputs are run through the same literal rule:
(1) a uniform-date constant baseline in each year yields both gaps zero and delta
zero, hence `no_material_difference`; (2) scaling every 2009 date by
K=total2014/total2009 yields the uniform proportional-decline null with delta zero
by algebra, also `no_material_difference`. Both fail the observed weekday-only
`one_side` result, so the rule is not vacuous on null data. (The recheck does not
claim a multi-seed shuffled-birth null; some random permutations can land in the
literal `one_side` branch because the rule has no sign clause, which is a known
literal-rule limitation, while the constant and proportional nulls deterministically
fail the observed outcome.)

### 7. Check final files

```
ls -lh full_method_out.json mini_method_out.json preview_method_out.json
ls -lh results/ pyproject.toml reproducibility.md README.md
```

`full_method_out.json` is 814,187 bytes; `results/bootstrap_draws.npz` is
583,752 bytes and holds 48 float64 arrays of length 2,000 (24 keys per stratum:
14 core statistics, 5 uniform-baseline diagnostics, 4 resampled means, and one
interaction-algebra array). All sizes are below the 10 MB auto-keep floor and 100 MB
limit. `.venv/`, `smoke/`, `scratch/`, `__pycache__/`, and `.repl_agent.ptylog`
are excluded from publication by `upload_ignore_regexes`; `.aii/manifest.yaml`
has `entries: []` and no removed-file restoration commands are needed. The
`.venv` directory is regenerable with the setup commands above.

## 5. Expected outputs and headline numbers

Key files produced by the full run:

- `full_method_out.json` -- schema-conforming payload with 124 examples and headline values in `metadata.results`, `metadata.summary`, `metadata.interpretation`, and `metadata.verdict`-related subobjects; no figure is saved (`metadata.figure_saved=false`, `metadata.figure_caption=null`).
- `results/year_means.csv` -- three SSA year rows (2009, 2010, 2014) with totals, per-date means, SD/SE conventions, weekday date counts, and G.
- `results/decomposition_2009_anchor.csv` -- 14 statistics with point values, day-level and seven-day-block medians/bounds, B=2000 and seed 12345.
- `results/anchor_comparison.csv` -- two anchor rows (2009 and 2010), direct formulas, interval display, verdict codes, and source notes.
- `results/bootstrap_summary.json` -- protocol/strata summaries, quantile rule, trimmed/holiday diagnostics, baseline diagnostics, and smoke summaries.
- `results/bootstrap_draws.npz` -- raw 2,000-draw arrays; finite and no ratio NaN on the real data.
- `results/verdict.json` -- full rule text, thresholds, booleans, clause flags, strata confirmation, effective verdict, anchor comparison, and scope.
- `results/reporting_values.json`, `results/secondary_checks.json`, `results/data_provenance.json`, `results/harmonized_annual_gap_series_1994_2014.csv` (21 annual rows), `results/weekday_profile_2009_2014.csv` (21 descriptive rows), `results/checks.json` (643 records), and `results/independent_recheck.py`/`.json`/`_stdout.txt`.
- `prose.json`, `README.md`, `pyproject.toml`, `reproducibility.md`, and the root structured descriptor `.terminal_claude_agent_struct_out.json`.

Principal numbers, with definitions, from the full run and recheck:

| Quantity | Raw value | Display |
|---|---:|---:|
| 2009 weekday mean W (births/weekday date, 261 dates) | 12,912.5249042146 | 12,912.5 |
| 2009 weekend mean E (births/weekend date, 104 dates) | 7,892.5192307692 | 7,892.5 |
| G_2009 = 100*(1-E/W) percent | 38.8770260711 | 38.88 |
| 2014 weekday mean W | 12,226.1149425287 | 12,226.1 |
| 2014 weekend mean E | 7,879.9615384615 | 7,880.0 |
| G_2014 percent | 35.5481150349 | 35.55 |
| delta = G_2014 - G_2009 percentage points | -3.3289110362 | -3.33 |
| G_E = 100*(1-E_2014/W_2009) percent (weekday held at 2009) | 38.9742780989 | 38.97 |
| C_E = G_E - G_2009 pp (weekend-only contribution) | +0.0972520278 | +0.10 |
| G_W = 100*(1-E_2009/W_2014) percent (weekend held at 2009) | 35.4454029929 | 35.45 |
| C_W = G_W - G_2009 pp (weekday-only contribution) | -3.4316230781 | -3.43 |
| sum_C = C_E+C_W pp; interaction = delta-sum_C pp | -3.3343710503; +0.0054600142 | -3.33; +0.01 |
| share_E = C_E/delta; share_W = C_W/delta; recovery = sum_C/delta | -0.0292143667; 1.0308545470; 1.0016401803 | -0.029; 1.031; 1.002 |
| One-side margin |C_W|-|delta| pp | +0.1027120419 | +0.1027 |
| Day-level 95% intervals C_E, C_W, delta | [-1.1089174,+1.2860955]; [-4.3035612,-2.5995532]; [-4.8727494,-1.7998311] | [-1.11,+1.29]; [-4.30,-2.60]; [-4.87,-1.80] |
| Seven-day-block 95% intervals C_E, C_W, delta | [-0.7510785,+0.9556452]; [-4.5301911,-2.4023605]; [-4.1930107,-2.5796636] | [-0.75,+0.96]; [-4.53,-2.40]; [-4.19,-2.58] |
| 2009 totals (weekday/weekend/all) | 3,370,169 / 820,822 / 4,190,991 | integers |
| 2014 totals (weekday/weekend/all) | 3,191,016 / 819,516 / 4,010,532 | integers |
| 2010 totals (weekday/weekend/all) | 3,261,638 / 794,337 / 4,055,975 | integers |
| 2010->2014 weekday mean, weekend mean | 12,496.6973180077; 7,637.8557692308 | 12,496.7; 7,637.9 |
| 2009->2014 weekday mean change; weekend mean change | -686.4099616858 (-5.315846%); -12.5576923077 (-0.159109%) | -686.4 (-5.32%); -12.6 (-0.16%) |
| 2010->2014 weekday mean change; weekend mean change | -270.5823754791 (-2.165%); +242.1057692308 (+3.168%) | -270.6 (-2.17%); +242.1 (+3.17%) |
| Total 2009->2014 percent change; 2010->2014 percent change | -4.3058790%; -1.1203965% | -4.31%; -1.12% |
| Uniform proportional-decline baseline K=total2014/total2009; W_prop; E_prop; G_prop; delta_prop | 0.9569412103; 12,356.5272102; 7,552.6769052; 38.8770260711; 0.0 | 0.956941; 12,356.5; 7,552.7; 38.88; 0.00 |
| 2009-2010 gap near-tie raw difference | 0.0039792468 pp | below 0.01 points |
| 2010-anchor direct delta, C_E, C_W, recovery | -3.3328902830; -1.9373580320; -1.3526555938; 0.9871352929 | -3.33; -1.94; -1.35; 0.987 |
| 2010-anchor fixture intervals C_E, C_W | [-3.1632996,-0.6711484]; [-2.1720452,-0.5511848] | exclude zero |
| Holiday-excluded secondary point delta (own six-holiday definition, non-verdict-driving) | -3.30 | -3.30 |
| Trimmed 364-day diagnostic max absolute shift | 0.0226678996 pp | 0.02 points (<0.05, no warning) |

Verdict: literal day-level `one_side` and seven-day-block `one_side` with the same
zero-exclusion pattern (C_E interval includes zero; C_W and delta exclude zero),
so the effective verdict is `one_side`: "one side alone accounts for the whole fall
(weekday-only)." The fixed 2009 anchor therefore gives weekday-only; the 2010-anchor
contrast re-derived directly from raw SSA rows gives `both_sides_expected`, with
both contributions negative, each magnitude at least 0.5 points, both fixture
intervals excluding zero, recovery 0.987135 >= 0.80, and neither alone reaching
the full fall. `verdict_anchor_dependent=true`. The 2010 weekend-only value used
here is the direct what-if C_E=-1.937358; the dependency residual figure 1.98 points
/share 0.59 from a different formula is excluded and not mixed in. Four companion
clauses (weekday-specific Tuesday-Thursday threshold pattern, anchor-selected
ensemble, volume-standardized rerun, turning-point fit) are out of scope and marked
SKIP; the optional waterfall figure was also omitted and marked SKIP, with no
figure file or caption fabricated. These contributions are arithmetic what-if
bookkeeping, not causal effects; the tables lack delivery method, gestational
age/indication, state, hospital, place, and hour fields.
