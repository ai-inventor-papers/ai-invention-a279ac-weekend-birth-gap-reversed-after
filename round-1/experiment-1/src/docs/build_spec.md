# Build specification: weekday–weekend US birth gap turning-point experiment

Workspace root (also CWD): the directory that contains `method.py` (all paths below are relative to it).

Everything you write MUST stay inside that directory. Never write outside it.
Use `.venv/bin/python` (Python 3.12; numpy 2.6.0, loguru, matplotlib already installed).
Do NOT reinstall packages in `.venv`; if you need a package, `uv pip install --python .venv/bin/python <pkg>`.

## What already exists (verified, do not redo blindly)
- `data/US_births_1994-2003_CDC_NCHS.csv` (64,494 bytes; sha256 `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011`; 3652 data rows, header `year,month,date_of_month,day_of_week,births`)
- `data/US_births_2000-2014_SSA.csv` (96,748 bytes; sha256 `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910`; 5479 data rows)
- Primary URLs (must be in code as primary, with fallbacks):
  - CDC: `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv`
  - SSA: `https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv`
  - fallback 1: `https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/<filename>`
  - fallback 2: GitHub contents API `https://api.github.com/repos/fivethirtyeight/data/contents/births/<filename>?ref=master` (base64 decode `content`), then `git clone --depth 1 https://github.com/fivethirtyeight/data` into `scratch/data_repo` and copy `births/<filename>`.
- `scripts/explore.py`: independently verified parsing, calendar check, harmonized series, annual gaps, straight/quadratic/broken/post-2010 fits. Use its numbers as targets.
- `scratch/proto_day.py`: prototype of the day bootstrap (same RNG loop) giving the expected summary shape.
- `.venv/bin/python` has numpy 2.6.0.

Verified anchor values (independent run, use to validate):
- CDC rows 3652, SSA rows 5479, overlap 2000–2003 = 1461, harmonized H = CDC 1994–1999 (2191) + SSA 2000–2014 (5479) = 7670; calendar mismatches 0, duplicates 0, missing dates 0.
- 1994: n_w=260, n_e=105, W=11728.0115, E=8604.6095, G=26.631983 (→26.63%), sd_w ddof1 725.844, sd_e ddof1 496.336.
- 2009: G=38.877026; 2010: n_w=261, n_e=104, W=12496.6973, E=7637.8558, G=38.881005 (→38.88%), total 4,055,975; 2014: W=12226.1149, E=7879.9615, G=35.548115 (→35.55%), total 4,010,532.
- 2010 SDs: ddof=1 → sd_w 969.964, sd_e 588.884, se_diff 83.302; ddof=0 (population) → 968.1045, 586.0457, 83.0259. The plan's quoted reference SDs 968.1/586.0/83.0 are the ddof=0 population values; the plan's formula is ddof=1. Report both; flag the SD discrepancy as a deviation (do NOT switch the formula to ddof=0; keep ddof=1 primary per plan, add `sd_weekday_pop`, `sd_weekend_pop`, `se_diff_pop` columns).
- Calibration (CDC vs SSA, same year 2000–2003): |ΔG| = 0.160984, 0.208417, 0.279989, 0.273964 pp (range 0.1610–0.2800; all within [0.16, 0.28]).
- straight OLS over 21 years (u=t−2002.5): slope 0.59417033 pp/yr, intercept_u 33.372603, SSE 82.711069, R2 0.766716.
- quadratic (u=t−2002.5): intercept_u 35.249796, linear_b 0.75779978, q −0.05454315, vertex = 2002.5 − b/(2q) = 2009.446791, concave True, fitted at vertex 37.881934, SSE 15.974886, R2 0.954943.
- best continuous one-break broken line: c=2007, level 39.199635, slope_before 1.009986, slope_after −0.419379, SSE 6.089222; c=2008 SSE 6.40851, c=2006 7.19551, c=2009 7.81237, etc.
- post-2010 slope on 2010..2014: −0.866811 pp/yr, SSE 0.092758.
- endpoints: d(1994→2010)=+12.249023; d(2009→2010)=+0.003979; d(2010→2014)=−3.332890 (fall=+3.332890); d(1994→2014)=+8.916132; d(1994→2009)=+12.245043; d(2009→2014)=−3.328911.
- context: weekend per-date mean 7637.8558→7879.9615 (+3.1698%); total births 4,055,975→4,010,532 (−1.1204%); weekday per-date mean changes by weekday (Mon +0.44%, Tue −2.37%, Wed −4.69%, Thu −3.85%, Fri −0.10%, Sat +3.36%, Sun +2.96%) — descriptive context ONLY, the weekday-specific verdict clause is NOT evaluated here.
- prototype day bootstrap (seed 12345, B=2000, RNG loop given below): P(peak in {2009,2010})=0.716 (2009 0.3465, 2010 0.3695, 2011 0.101, 2008 0.056, 2006 0.051, 2007 0.048), concave fraction 1.0, vertex median 2009.484, CI [2008.682, 2010.352], slope median −0.865, CI [−1.211, −0.522], fall median 3.322, CI [1.880, 4.827], P_b2neg 1.0, breakpoint frequencies ~2007 0.33, 2008 0.23, 2006 0.22, 2009 0.20, 2005 0.01. Use these as sanity targets (small differences from RNG order are acceptable; never adjust rules/definitions to match).

## Deliverables (repository layout)
```
pyproject.toml                 # [project] requires-python >=3.12, deps numpy, loguru, matplotlib; [tool.uv] package = false
method.py                      # entry point, runs the whole pipeline
birthgap/__init__.py
birthgap/config.py
birthgap/data.py
birthgap/models.py
birthgap/bootstrap.py
birthgap/verdict.py
birthgap/report.py
birthgap/figure.py             # writes results/gap_series_spec.json (optional figure spec, deterministic)
tests/test_verdict.py          # synthetic verdict unit tests (unittest)
tests/test_pipeline.py         # invariants: parse/calendar/anchors, block-once reproduction, smoke B=50, summary sums
scripts/explore.py             # already exists
docs/build_spec.md             # this file
docs/result_text.json          # may not exist yet; method.py reads optional writer texts if present:
                               #   {"summary": "...", "answer": "...", "report_preface": "...", "report_notes": "..."}
                               # When absent use a factual auto-summary string built from numbers (final run will use writer text).
logs/run.log                   # loguru logging (stdout + file)
```

## Module APIs and exact math

### config.py
Paths derived from `Path(__file__).resolve().parents[1]` (the workspace root). Constants:
`YEARS = list(range(1994, 2015))`, `T = np.asarray(YEARS, float)` (import numpy only in modules that need it; fine), `U_CENTER = 2002.5`, `BREAK_CANDIDATES = list(range(1996, 2014))` (18), `SEED = 12345`, `B = 2000`, `POST_2010_YEARS = [2010, 2011, 2012, 2013, 2014]`, `TIE_RTOL = 1e-9`, `TIE_ATOL = 1e-9`, `QUESTION = "Did the weekday–weekend birth gap peak in 2009–2010 and fall by 2014, rather than keep rising?"`.
Expected file sizes/hashes as above. `RAM_BUDGET_BYTES = 1_000_000_000` (~1 GB).

### data.py
- `fetch_with_fallbacks(filename, url) -> (bytes, source_used, attempts)`:
  try each source in order, each with timeout 60 s and 3 retries (urllib.request; sleep 2 s between retries only). Write received bytes verbatim to `data/<filename>` only after row-count/header sanity (parse bytes via csv). GitHub API JSON: decode `content` base64; if lacks content use `download_url`. git clone fallback with subprocess timeout 120. If every source fails: raise RuntimeError with attempts list; never fabricate.
- `ensure_data(force=False) -> provenance`: if a data file exists and sha256 equals expected, keep it (source_used = "existing local file (sha256 matches)"); otherwise fetch. After loading, check header exactly `["year","month","date_of_month","day_of_week","births"]`, parse ints (raise on non-int), row counts equal 3652/5479. Write `data/provenance.json` (deterministic keys: filename, url_requested, mirror_used, attempts list, bytes, sha256, sha256_matches_expected, header, data_rows; no timestamps).
- `parse_csv(path_or_bytes)` via csv.DictReader → list of dicts with int fields year, month, date_of_month, day_of_week, births.
- `validate_table(rows, lo, hi, tag)` → dict: rows, expected_calendar_dates, calendar_mismatches (datetime.date(y,m,d).isoweekday() != day_of_week), duplicate_dates, missing_calendar_dates (build set of all calendar dates lo..hi minus seen), negative_births, first_date, last_date. Also return `mismatch_dates` list (first up to 20) and `calendar_dow` per row optional.
  Fallback rule: if mismatches > 0, rebuild dow from calendar (`calendar_dow`) and use that for primary annual gaps, record both series as sensitivity; in our data mismatches = 0 so primary dow = column.
- `harmonize(cdc, ssa) -> H` sorted by (year, month, date_of_month): CDC years 1994–1999 plus SSA years 2000–2014. Validate len 7670, 2191 CDC part, 5479 SSA part, 21 years, every date 1994-01-01..2014-12-31 exactly once, no duplicate dates. Compute overlap CDC/SSA on 2000–2003: 1461 dates.
- `annual_series(H, dow_key="day_of_week") -> list[dict]` for each year in YEARS:
  weekday dates dow in {1,2,3,4,5}; weekend {6,7}.
  n_weekday=len(wd), n_weekend=len(wk); total_births=sum(all); weekday_total, weekend_total sums;
  W = weekday_total/n_weekday (float); E = weekend_total/n_weekend; G = 100.0*(W−E)/W.
  sd_weekday = std(ddof=1), sd_weekend=std(ddof=1); se_diff = sqrt(sd_weekday^2/n_weekday + sd_weekend^2/n_weekend).
  Add sd_weekday_pop=std(ddof=0), sd_weekend_pop=std(ddof=0), se_diff_pop=sqrt(sd_weekday_pop^2/n_weekday+sd_weekend_pop^2/n_weekend).
  Return list sorted 1994..2014. Write `results/annual_series.csv` with header exactly:
  `year,n_dates,n_weekday,n_weekend,total_births,weekday_total,weekend_total,W,E,G,sd_weekday,sd_weekend,se_diff,sd_weekday_pop,sd_weekend_pop,se_diff_pop`; floats full precision (repr), lineterminator "\n".
- `overlap_calibration(cdc, ssa) -> list[dict]` year 2000..2003, compute G from CDC rows of the year and from SSA rows of the year using the same formula; abs_diff = abs(G_cdc−G_ssa). Write `results/calibration_overlap.csv` header `year,G_cdc,G_ssa,abs_diff`.
- `weekday_context(H) -> dict`: for dow 1..7, mean births per date in 2010 and 2014, pct_change; weekend per-date mean change (2010→2014); total births 2010/2014 and pct_change; weekday total per-date change by weekday names. Descriptive only.
- `prepare_bootstrap_inputs(H)`:
  - day: for each year: `wd` np.array births on dow≤5 (in CSV order), `wk` np.array births on dow≥6.
  - block7: rows of each year sorted chronologically by (month, date_of_month); split into consecutive blocks of 7 rows (blocks[j:j+7] for j=0,7,8,...); each block dict {"births": array, "dow": array}. K_y = ceil(n_dates/7) = 53 for every year; assert len 53; full blocks 52 each; partial block len 1 (365-day years) or 2 (leap years). Every full block must contain all 7 weekdays once (assert dow sorted == [1..7]).
  - block_alt: complete Monday–Sunday weeks wholly inside each year: sort dates; first Monday index = first date whose isoweekday==1 (scan dates, dow from calendar to be safe, assert equals column); include weeks [i:i+7] while the 7 dates stay inside the year (i+6 < len(dates)); assert every block has dow values covering 1..7 each once (5 weekdays,2 weekends); m_y = len(blocks) (~51–52); record.
- `block_once_reproduce(prepared, annual) -> dict`: concatenate all blocks of a year once; compute W/E and G exactly like the bootstrap draw; compare to annual G (max abs diff). Same for block_alt. Return max_abs_diff, pass bool (<=1e-9). Also structure: blocks_per_year, full_blocks_per_year, partial_block_days per year.

### models.py
Tie helper `is_tied(values, target)` = np.isclose(values, target, rtol=TIE_RTOL, atol=TIE_ATOL).
`ols(X, y)` → dict {"beta": np.ndarray or None, "sse": float or None, "r2": float or None} using np.linalg.lstsq(X, y, rcond=None) with try/except np.linalg.LinAlgError (return None fields); r2 = 1 − sse/sum((y−ymean)^2) if sum > 1e-12 else None.
`aicc(n, k, sse)` = n*ln(sse/n) + 2k + 2k(k+1)/(n−k−1) if sse>0 and n−k−1>0 else None.
Designs (t float array 1994..2014, u=t−U_CENTER):
- straight: X=[1, u]; output slope = beta[1] (pp/yr), intercept_u = beta[0].
- quadratic: X=[1, u, u^2]; beta=[a,b,q]; concave = (q is finite and q<0); vertex_year = U_CENTER − b/(2q) when concave else None; fitted_at_vertex = a + b*u_v + q*u_v^2 with u_v=vertex−U_CENTER (when concave; else None).
- broken line, for c in BREAK_CANDIDATES: v=t−c; X=[1, v*I(t<=c), v*I(t>c)] using float indicators; beta=[level, slope_before, slope_after]; SSE each; choose min SSE among finite; ties = all candidates with np.isclose(sse, min, rtol=TIE_RTOL, atol=TIE_ATOL) (keep ascending order); best_c = ties[0]; `slope_after` for the chosen smallest tied c; also record `tied_c`. If all candidates fail: record skipped and None. Return all candidate rows `[{c, level, slope_before, slope_after, SSE, R2}]` for the point-fit JSON, plus skipped_c.
- post-2010: t5=[2010..2014], X=[1, t−2012]; slope=beta[1]; intercept_at_2012=beta[0]; sse; r2; n=5.
- `compute_point_fits(annual, weekday_context, calibration, provenance)` returns the JSON dict for results/point_fits.json:
```
{
 "measure": {"formula":"G = 100*(W-E)/W with per-date means", "definition":"...", "units":"percentage points"},
 "years": {"n":21,"first":1994,"last":2014},
 "coordinate": {"t":"calendar year","u":"t - 2002.5"},
 "straight_line": {"k":2,"model":"no-turning-point baseline","intercept_u_pp":...,"slope_pp_per_year":...,"SSE":...,"R2":...,"AICc":...},
 "quadratic": {"k":3,"intercept_u_pp":...,"linear_b":...,"quadratic_q":...,"curvature_q":...,"vertex_year":...,"concave":...,"fitted_at_vertex_pp":...,"SSE":...,"R2":...,"AICc":...},
 "broken_line": {"k":4,"candidate_years":[1996..2013],"best_c":...,"tied_c":[...],"level_at_break_pp":...,"slope_before_pp_per_year":...,"slope_after_pp_per_year":...,"SSE":...,"R2":...,"AICc":...,"candidate_fits":[...],"skipped_c":[]},
 "post_2010_slope": {"n":5,"k":2,"intercept_at_2012_pp":...,"slope_pp_per_year":...,"SSE":...,"R2":...},
 "endpoint_differences": {"d_1994_to_2009":..., "d_1994_to_2010":..., "d_2009_to_2010":..., "d_2009_to_2014":..., "d_2010_to_2014":..., "d_1994_to_2014":..., "fall_2010_to_2014_pp":...}
   # signed d(a->b)=G_b - G_a; fall = G_2010 - G_2014 = -d_2010_to_2014
 "peak_point": {"point_peak_year":2010,"max_2009_2010_pp":...,"g2009":...,"g2010":...,"g2014":...,"g2014_minus_max_2009_2010":...},
 "point_quantities_for_verdict": {"g1994":...,"g2009":...,"g2010":...,"g2014":...,"Fp":G2010-G2014,"b2_point":slope_after_pp_per_year,"peak_point_window_max":max(G2009,G2010)},
 "context": {"weekday_context_2010_2014": ..., "totals":..., "weekend_mean":..., "weekday_clause_note":"not evaluated"},
 "anchors_check": { ... per anchor: {"name","reference","computed","diff","tolerance","pass","note"} ... }
}
```
Point quantities also needed by verdict module; verdict module reads from this dict.

### bootstrap.py
Draw row fields (exact column names for CSV):
`draw, peak_year, vertex_year, concave, q_c, breakpoint_year, slope_before, slope_after, post2010_slope, fall, harmonic_2010, harmonic_2014, g1994, g2009, sse_line, sse_quad, sse_broken, peak_ties, peak_tie_years, breakpoint_ties, breakpoint_tie_years, slope_after_negative_mass, sse_post`
plus aliases `g2010, g2014` (equal to harmonic_2010, harmonic_2014). Define in docs/README.
- `fit_draw(g)` (g np.array len21 in year order 1994..2014) computes:
  - peak: gmax=max(g); tied_idx = flatnonzero(is_tied(g,gmax)); peak_year=YEARS[tied_idx[0]]; peak_ties=len; peak_tie_years=";".join(str years ascending). (fractional mass handled in summary.)
  - straight fit → sse_line.
  - quadratic → b,q; concave = finite q and q<0 (store 1/0); vertex_year (float or nan); q_c; sse_quad.
  - broken fit over 18 candidates (lstsq each; catch exceptions; skipped list per draw? record count); best ties; breakpoint_year=smallest tied; breakpoint_ties; breakpoint_tie_years; slope_before, slope_after = beta of smallest tied candidate; saw=slope_after; slope_after_negative_mass = mean over tied candidates of 1.0 if that candidate's slope_after<0 else 0.0; sse_broken; if no finite candidates -> all nan, breakpoint_year=-1? use nan; skipped_c count.
  - post2010 slope fit g[16:21] (2010..2014) → post2010_slope, sse_post.
  - fall = g[2010idx]−g[2014idx]; harmonic_2010=g[2010idx], harmonic_2014=g[2014idx], g2010=g[2010idx], g2014=g[2014idx]; g1994=g[0], g2009=g[15].
- `run_day_bootstrap(prepared, B, seed) -> rows`:
  rng=np.random.default_rng(seed); for b in range(B): g=np.empty(21); for i,y in enumerate(YEARS): wi=rng.integers(0, len(wd[y]), len(wd[y])); ki=rng.integers(0, len(wk[y]), len(wk[y])); W=wd[y][wi].mean(); E=wk[y][ki].mean(); g[i]=100*(W−E)/W; then row=fit_draw(g) with draw=b. This RNG order matches the protocol pseudocode and prototype.
- `run_block_bootstrap(prepared_blocks, B, seed)`: fresh rng seed 12345. For b: for i,y: idx=rng.integers(0, K_y, K_y); concatenate block births/dow in sampled order; ws=dow<=5; nw=ws.sum(), ne=~ws.sum(); W=vals[ws].sum()/nw; E=vals[~ws].sum()/ne; G=100*(W−E)/W; fit_draw. K_y=53 each year.
- `run_block_alt_bootstrap(prepared_alt, B, seed)`: fresh rng seed 12345; for b: for i,y: idx=rng.integers(0, m_y, m_y); concat; W/E by weekday/weekend sums/counts (each block has 5/2 so counts 5m,2m); g.
- `summarize_draws(rows, years, scheme) -> dict` (JSON-safe, deterministic, allow_nan=False): 
  - p_peak_by_year: sum fractional masses: for each row, tie years list from `peak_tie_years`, k=len, add 1/k to each year; divide by B. Sum must be 1.0.
  - p_peak_2009_2010 = p[2009]+p[2010]; p_peak_2009; p_peak_2010.
  - peak tie draws count; modal peak year & prob; peak_elsewhere_diagnostic = max prob among years not in {2009,2010} with its year.
  - concave_fraction = mean(concave==1); concave_draws; convex draws; vertex: finite values only for concave draws (`q` finite and concave); stat dict {n, median, ci_2.5, ci_97.5} using np.percentile(values,[2.5,97.5], method="linear") and np.median; if n==0 nulls.
  - breakpoint frequency: for each row use breakpoint_tie_years, add 1/k to each c; divide B; dict keys years 1996..2013 string; sum 1.0; quantile_2.5_year = first c (ascending) whose cumulative mass >= 0.025−1e-12; quantile_97.5_year first whose cumulative >= 0.975−1e-12; median year first cumulative >=0.5; mean_year weighted mean; modal year/prob.
  - p_b2_negative = mean(slope_after_negative_mass); also fraction rows where recorded slope_after<0 (informational).
  - stats dicts for slope_post2010, slope_before, slope_after, q_c, fall_2010_2014, harmonic_2010/g2010, harmonic_2014/g2014, g1994, g2009, sse_line, sse_quad, sse_broken, sse_post: each {"n":finite_n,"median":...,"ci_2.5":...,"ci_97.5":...}.
  - per_year_g_ci: for each year 1994..2014, collect g_b value if stored (run functions may return G matrix separately; simplest have run_* return (rows, G_matrix)); summarize gives {"year":{"median":...,"ci_2.5":...,"ci_97.5":...}} using finite values.
  - nan_counts: count non-finite per numeric field: vertex_year, q_c, slope_before, slope_after, post2010_slope, fall, harmonic_2010, harmonic_2014, g1994, g2009, sse_line, sse_quad, sse_broken, sse_post, breakpoint_year? (not numeric nan; track skipped draws separately). Also `draws_with_skipped_candidates`, `skipped_candidate_total`.
  - tie_draws: {"peak_tie_draws":..., "breakpoint_tie_draws":...}.
  - metadata: scheme, draws B, seed, numpy_version, years, rng_order description.
- `write_draws_csv(path, rows, columns)` full precision; NaN as `nan`; booleans ints. Write both day, block, block_alt CSVs: `results/bootstrap_draws_day.csv`, `results/bootstrap_draws_block.csv`, `results/bootstrap_draws_block_alt.csv`.
- `make_pert_year...` not needed.

### verdict.py
`verdict_rule(point, boot) -> dict` where point has keys g2009,g2010,g2014,b2_point (and optional others); boot is a per-scheme summary dict (or minimal dict with keys used). Exact formulas:
```
Fp = g2010 - g2014
p_peak = boot["p_peak_2009_2010"]
vertex_ci_lo, hi = boot["vertex"]["ci_2.5"], boot["vertex"]["ci_97.5"]
concave_fraction = boot["concave_fraction"]
slope_lo, slope_hi = boot["slope_post2010"]["ci_2.5"], boot["slope_post2010"]["ci_97.5"]
fall_lo, fall_hi = boot["fall_2010_2014"]["ci_2.5"], boot["fall_2010_2014"]["ci_97.5"]
p_b2neg = boot["p_b2_negative"]

A = p_peak >= 0.5
B = (vertex_ci_lo is not None and vertex_ci_hi is not None) and (vertex_ci_lo <= 2010.0 and vertex_ci_hi >= 2009.0) and concave_fraction >= 0.5
C = slope_hi is not None and slope_hi < 0.0
D = (Fp >= 1.0) and (fall_lo is not None and fall_lo > 0.0)
E = (b2_point < 0.0) and (p_b2neg >= 0.5)

X1 = g2014 >= max(g2009, g2010)
X2 = slope_lo is not None and slope_lo >= 0.0
X3 = b2_point >= 0.0
X4 = fall_hi is not None and fall_hi <= 0.0

verdict:
  if any(X1..X4): "contradicted"
  elif A and B and C and D and E: "reversal_supported"
  elif Fp < 1.0: "no_material_difference"
  else: "cannot_tell"
```
Return flags dict with A..E,X1..X4 booleans, verdict string, and booleans `all_support_flags`, `any_contradiction_flag`, `Fp`, `p_peak`.
Ambiguity rule kept: a crossing slope CI with negative point slope is cannot_tell (C false, X2 false).
`combine_schemes(point, day_summary, block_summary, block_alt_summary) -> dict`:
  day_r = verdict_rule(point, day); block_r = verdict_rule(point, block); alt_r = verdict_rule(point, block_alt)
  final rules (exact):
  - if day verdict reversal_supported: if block flags A..E all True → final reversal_supported, disagreement=False; else final cannot_tell, block_sensitivity_disagreement=True, downgrade_reason="day-level reversal_supported downgraded: block-level failed flag(s) ..."
  - elif day verdict contradicted: if block verdict == contradicted → final contradicted, disagreement=False; else block_sensitivity_disagreement=True; final = contradicted if (X1_point or X3_point) else cannot_tell with downgrade reason.
  - elif day verdict no_material_difference: if block verdict == day → final day else final cannot_tell, disagreement=True.
  - else day cannot_tell: final cannot_tell; disagreement = block verdict != day verdict (recorded; conservative final regardless).
  block_alt: only diagnostic; record verdict and flags, `block_alt_agrees_with_day = (alt verdict == day verdict)` and `block_alt_all_support_flags`; do NOT change final verdict (prescribed primary block is robustness input; alt is extra sensitivity).
  Output for verdict.json includes:
```
{
 "verdict": final,
 "verdict_day_level": day_r.verdict,
 "verdict_block_level": block_r.verdict,
 "verdict_block_alt_level": alt_r.verdict,
 "block_sensitivity_disagreement": bool,
 "block_alt_disagreement": bool,
 "downgrade_reason": str|null,
 "decision_priority": ["X1-X4 present -> contradicted", "all A-E -> reversal_supported", "Fp < 1.0 -> no_material_difference", "else -> cannot_tell"],
 "flags_day": {A..E,X1..X4},
 "flags_block": {...},
 "flags_block_alt": {...},
 "point_quantities": {g1994,g2009,g2010,g2014,Fp,peak_point_window_max,peak_point_year,b2_point},
 "probabilities": {"p_peak_2009_2010_day":..., "p_peak_2009_2010_block":..., "p_peak_2009_day":, "p_peak_2010_day":, "p_b2_negative_day":,..., "concave_fraction_day":...},
 "evidence": {"day": {...p_peak, vertex ci/median, slope ci/median, fall ci/median, p_b2neg, b2_point...}, "block": {...}, "block_alt": {...}},
 "thresholds": {"p_peak_min":0.5,"concave_fraction_min":0.5,"vertex_window":[2009,2010],"slope_hi_max":0.0,"Fp_min":1.0,"fall_lo_min":0.0,"p_b2neg_min":0.5},
 "diagnostics": {"peak_elsewhere": {... each scheme}, "tie_draws": {...}, "nan_counts": {...}},
 "weekday_specific_clause": {"evaluated": false, "belongs_to":"separate weekday-specific analysis", "conditions_not_evaluated":[ "Tue-Thu weekday per-date means each fall >=2% with combined Tue-Thu interval below 0", "Sat and Sun rise >=2% with combined weekend interval above 0", "Mon and Fri point changes within +/-0.5% of their 2010 per-date means"]},
 "context_weekday_means_note":"descriptive context only; verdict clause not evaluated"
}
```
`verdict.json` must be deterministic: no runtime fields.

### report.py
- `write_report_tables(results_dicts)`: produces `results/report_tables.md` with markdown tables and rounding per plan:
  pp/vertex 0.01; slopes 0.001 pp/yr; probabilities 0.01; totals ints; W/E 1 decimal; SD/SE 1 decimal; SSE 2 or 3 decimals (state precision); full precision stays in JSON. Sections:
  1. Preface (docs/result_text.json report_preface if present).
  2. Annual series table (year,n_dates,n_weekday,n_weekend,total_births,weekday_total,weekend_total,W,E,G%,sd_weekday,se_diff; maybe sd_pop footnote).
  3. Five-description model-fit table (model, k, coefficients/turning point, SSE, R2, AICc); broken candidates table all 18 c with SSE/slope_before/slope_after.
  4. Endpoint differences table.
  5. Bootstrap summary table (quantity × day/block/block_alt median, 2.5,97.5), peak probability by year table (day/block/block_alt), breakpoint frequency table, concave fraction, P_b2neg, NaN counts.
  6. Verdict flags table (A-E, X1-X4 for day/block/alt) and decision line.
  7. Context table (totals, weekend mean, weekday means by dow with pct changes; note descriptive only).
  8. Notes (report_notes if present).
  Do not include any prose beyond writer-provided preface/notes and table labels. All numbers pulled from full-precision structures, rounded at display.
- `build_full_method_out(...) -> dict`:
```
{
 "metadata": {
   "method_name":"weekend_birth_gap_turning_point_bootstrap",
   "question": QUESTION,
   "user_request_question":"Are fewer babies born on weekends than on weekdays in the United States, and has that gap grown since 1994?",
   "summary": summary_text_from_docs_or_auto,
   "verdict": final_verdict,
   "verdict_definition": {... thresholds ...},
   "anchors": {...1994,2009,2010,2014...},
   "point_fits": <full point_fits.json object>,
   "bootstrap_summary": <full bootstrap_summary.json object>,
   "verdict_details": <full verdict.json object>,
   "calibration_overlap": {...},
   "weekday_specific_clause": {"evaluated": false, "note": ...},
   "checks": [ {"name": ..., "value": ..., "limit": ..., "status": "pass|fail|informational|discrepancy", "detail": ...}, ... ],
   "deviations": [ one-line strings ... ],
   "provenance": {...},
   "sample_fingerprint": "<sha256>",
   "sample_fingerprint_format": "sorted newline-joined 'year,month,date_of_month' ids of all 7670 harmonized daily rows",
   "numpy_version": "...", "python_version": "...", "runtime_seconds": {...}, "hardware": {...},
   "paths": {"results": [...relative paths...], "method":"method.py", "report":"results/report_tables.md", "figure":"results/gap_series.png", "figure_pdf":"results/gap_series.pdf"},
   "upload_ignore_regexes": ["(^|/)\\.venv/", "(^|/)scratch/", "(^|/)__pycache__/", "^logs/"],
   "results_mirror": {"annual_series":..., "point_fits":..., "verdict":..., "bootstrap_summaries":...} # optional compact mirror
 },
 "datasets": [ {"dataset":"FiveThirtyEight CDC/NCHS US births by date 1994-2003 + SSA US births by date 2000-2014 (harmonized national daily series 1994-2014, 7670 dates)",
   "examples":[{"input": QUESTION, "output": answer_text_from_docs_or_auto,
     "predict_verdict": final_verdict,
     "predict_verdict_day_level": ...,
     "predict_verdict_block_level": ...,
     "predict_peak_window":"2009-2010",
     "predict_fall_2010_2014_pp":"3.33",
     "predict_post2010_slope_pp_per_year":"-0.867",
     "predict_p_peak_2009_2010":"0.72",
     "metadata_year_range":"1994-2014",
     "metadata_n_harmonized_rows":"7670",
     "metadata_weekday_specific_clause":"not evaluated (separate weekday-specific analysis)"}]} ]
}
```
Schema requires ONLY metadata and datasets at root (additionalProperties false). All numbers JSON-safe (float/int/bool/None; no numpy scalars; allow_nan=False). Validate at end with the workspace's schema validator script:
`schema_validator.py --format exp_gen_sol_out --file full_method_out.json`.
predict_* fields must be non-empty strings. Input/output strings nonempty.

`metadata.sample_fingerprint`: sha256 of `"\n".join(f"{y},{m},{d}")` over all 7670 harmonized rows sorted by (y,m,d) (protocol item id date triple). Also add sample_fingerprint_iso sha256 of ISO lines as informational.

### checks list required (one entry per check, value/limit/status)
Implement and record at least these:
- T0 rows CDC=3652 (==3652), SSA=5479, header exact, calendar mismatches=0, duplicate=0, missing=0; harmonized=7670; cdc94_99=2191; ssa00_14=5479; overlap=1461; years 21.
- T1 anchors: all listed anchors with diff and pass (tolerances: G/pp .02, slope .005 pp/yr, SSE .1 pp², vertex .05 yr, SE .5 birth, mean .5 birth? plan says mean/total >1 birth/500 births: use 1 birth for means, 500 for totals). Record SD discrepancy: ddof1 SD vs reference 968.1/586.0 fails; ddof0 matches; status "discrepancy" and deviation note. Do NOT fail run.
- T2 calibration: four |Δ| values each 0.16–0.28; list values; status pass.
- T3 synthetic verdict unit tests: run tests/test_verdict.py via unittest inside method? Better run externally; method.py may import and execute? Simpler method.py includes a quick call to a self-test function `run_synthetic_verdict_tests()` returning pass count and record `T3_unit_tests`: {"value":"6/6 passed","limit":"all pass","status":"pass"} if 6 cases. Also tests file can run standalone. To avoid duplicating test definitions, verdict.py can hold `synthetic_cases()` and tests/test_verdict.py asserts same; method.py calls it. Include 7 cases incl priority ordering.
- T4 smoke bootstrap B=50: 50 rows, probability mass sum≈1, runtime<10 s, no exception; peak mass in 2009/2010 >= 0.5 qualitatively; record value/limit/status. Use fresh seed 12345.
- T5 block bootstrap B=2000: 2000 rows; all-blocks-once reproduces point G within 1e-9 (max diff record); median G anchors within bootstrap noise; block structure K=53/year, partial counts; status pass.
- T6 forecast sanity: actual vs direction forecast listed; status "informational" with near-match note (minor resampling-order differences, no definition change). Include numbers.
- T7 determinism: rerun same-seed bootstrap computation twice in-process (fresh rng each), compare canonical JSON of bootstrap_summary + verdict bytes identical; record pass + maybe hash. (External file rerun also done by the orchestrator later; README mentions.) To avoid doubling too costly, acceptable: repeat day+block+alt 2000 draws (≈ total 2× runtime, still maybe ~20 s). Could instead repeat only summary using stored draws? Determinism of resampling is main; re-run day and block (maybe block_alt too) and compare summary canonical json. Do it; runtime budget fine. Add flag `--skip-determinism-recheck` optional CLI for smoke; default full recheck on. The final run should use default.
- T8 final review: all required outputs exist and parse; verdict flags table logic verified; weekday clause false; report tables generated; schema validation performed externally (record result from orchestrator later; method.py can also validate if jsonschema absent? skip). method.py can check files exist; check status pass.
- Bootstrap invariants: peak mass per scheme sums to 1 (±1e-12); no NaN in required summary stats except vertex for convex draws (concave_fraction recorded); nan counts documented; ties handled.

### Sample fingerprint / ids
H sorted rows; compute.

### Outputs to write (final)
- `data/provenance.json`
- `results/annual_series.csv`
- `results/calibration_overlap.csv`
- `results/point_fits.json`
- `results/anchor_checks.json` (list)
- `results/bootstrap_draws_day.csv`, `..._block.csv`, `..._block_alt.csv`
- `results/bootstrap_summary.json`
- `results/verdict.json`
- `results/report_tables.md`
- `results/gap_series_spec.json` (figure spec for aii-fig-gen line chart; deterministic)
- `full_method_out.json` (root; written once)
- logs/run.log

### Figure spec (birthgap/figure.py)
Write `results/gap_series_spec.json`:
```
{"type":"line","title":"US weekday-weekend birth gap, 1994-2014","xlabel":"Year","ylabel":"Weekday-weekend gap G (%)","aspect":"2.1:1","end_labels":true,
 "error_label":"Shaded band: per-year 2.5-97.5 percentile of day-level bootstrap G",
 "series":[
   {"label":"Observed gap G","x":[1994..2014],"values":[point G...]},
   {"label":"Bootstrap median G","x":[...],"values":[per-year bootstrap median], "band":[per-point half-width (ci_hi - ci_lo)/2]},
   {"label":"Straight line (no turn)","x":[...],"values":[straight fitted at years]},
   {"label":"Quadratic","x":[...],"values":[quad fitted at years]},
   {"label":"Broken line (c=2007)","x":[...],"values":[broken fitted at years]}
 ]}
```
Maybe 5 series; later rendered by `chart_gen.py --spec results/gap_series_spec.json --out results/gap_series` (the chart generator available in the workspace; system python has matplotlib). Check chart_gen accepts 5 series; if not, adjust later (my task).
Ensure deterministic values.

### docs/result_text.json
Optional; if absent auto:
- summary: machine factual one-liner built from numbers (e.g. `f"verdict={final}; peak...";`) — interim only; final run should have writer text.
- answer: factual verdict + numbers.
- report_preface / report_notes "" if absent.
Method.py should record in `metadata.text_source`: "docs/result_text.json" or "auto-fallback".

### style/logging/runtime
- Use loguru: `logger.remove(); logger.add(sys.stdout, level="INFO", format=...); logger.add("logs/run.log", level="DEBUG")` (create logs dir).
- Read cgroup memory limit `/sys/fs/cgroup/memory.max` (16 GiB), cpu quota `/sys/fs/cgroup/cpu.max` (200000 100000 => 2 CPUs). RAM budget 1 GB assert < limit; resource.setrlimit(RLIMIT_AS,(3*RAM_BUDGET,3*RAM_BUDGET)) if permitted; handle ValueError. Set OMP_NUM_THREADS/OPENBLAS_NUM_THREADS/MKL_NUM_THREADS=1 BEFORE importing numpy. Log actual memory use maybe reading /sys/fs/cgroup/memory.current at end (optional).
- All operations inside workspace; temp files only in scratch/.
- Runtime per stage recorded; expected total under ~1 min (prototype day 2.8 s; three schemes + fits maybe ~10–15 s).
- `pyproject.toml` as described so `uv run --offline method.py` works? Test `uv run method.py` after creation; if uv tries network, note `.venv/bin/python method.py` is the documented command. Do NOT override HF/UV caches.

### CLI/testing
- `method.py` accepts optional `--skip-determinism-recheck` and `--quick` (quick: B=50, hmm must not write full outputs? avoid). Simpler: no quick flag; tests/test_pipeline.py runs smoke B=50 separately without touching results/.
- Full run command: `.venv/bin/python method.py` (cwd=workspace root).
- `tests/test_verdict.py` run: `.venv/bin/python -m unittest tests.test_verdict -v` (add tests/__init__.py).
- `tests/test_pipeline.py`: test T0/T1/T2 anchors, block once reproduction, B=50 smoke runtime/sum, tie splitting function. Use unittest; read data files; runtime under maybe 5 s.
- After implementation: run full method.py, run unittest, validate schema; verify anchors; then report.

## Expected verdict from prototype (sanity only)
Day-level flags: A true (P_peak≈0.716), B true (vertex CI 2008.68–2010.35, concave 1.0), C true (slope CI hi≈−0.52), D true (Fp 3.3329, fall CI lo 1.88>0), E true (b2_point −0.419<0, P_b2neg 1.0); no X flags. → reversal_supported likely final; block should also support. Do NOT hardcode the verdict; compute from data.

## Finish
Report back compactly: files created, commands run, test results, key numbers (verdict, flags, P_peak, vertex CI, slope CI, fall CI, P_b2neg, breakpoint quantiles, runtime), schema validation result, and any deviations. Do not dump full logs or full JSON.
