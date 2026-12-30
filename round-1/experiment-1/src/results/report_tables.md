# Weekday-weekend birth gap turning-point results

## 1. Preface
This report presents turning-point results for the weekday-weekend US birth gap, G = 100*(W-E)/W percent, over 1994-2014. The harmonized dataset combines CDC/NCHS daily births (1994-1999) with SSA daily births (2000-2014), covering 7,670 dates. Four models fit the 21-year annual gap series: a straight line, a quadratic, a continuous broken line, and a post-2010 linear fit. Three bootstrap schemes (day-level, 7-day block, complete-week diagnostic; B = 2,000, seed 12345) provide percentile intervals. The tables below report the annual series, model fits, endpoint differences, bootstrap summaries, and the verdict.

## 2. Annual series (1994–2014)
| Year | n_dates | n_weekday | n_weekend | total_births | weekday_total | weekend_total | W | E | G (%) | sd_weekday | se_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1994 | 365 | 260 | 105 | 3,952,767 | 3,049,283 | 903,484 | 11728.0 | 8604.6 | 26.63 | 725.8 | 66.1 |
| 1995 | 365 | 260 | 105 | 3,899,589 | 3,014,219 | 885,370 | 11593.1 | 8432.1 | 27.27 | 837.8 | 73.9 |
| 1996 | 366 | 262 | 104 | 3,891,494 | 3,021,897 | 869,597 | 11534.0 | 8361.5 | 27.51 | 861.3 | 73.2 |
| 1997 | 365 | 261 | 104 | 3,880,894 | 3,025,576 | 855,318 | 11592.2 | 8224.2 | 29.05 | 845.6 | 72.9 |
| 1998 | 365 | 261 | 104 | 3,941,553 | 3,080,648 | 860,905 | 11803.2 | 8277.9 | 29.87 | 888.8 | 76.0 |
| 1999 | 365 | 261 | 104 | 3,959,417 | 3,107,441 | 851,976 | 11905.9 | 8192.1 | 31.19 | 917.0 | 83.0 |
| 2000 | 366 | 260 | 106 | 4,149,598 | 3,245,192 | 904,406 | 12481.5 | 8532.1 | 31.64 | 909.2 | 82.1 |
| 2001 | 365 | 261 | 104 | 4,110,963 | 3,244,066 | 866,897 | 12429.4 | 8335.5 | 32.94 | 1031.4 | 90.2 |
| 2002 | 365 | 261 | 104 | 4,099,313 | 3,248,888 | 850,425 | 12447.8 | 8177.2 | 34.31 | 1032.4 | 88.0 |
| 2003 | 365 | 261 | 104 | 4,163,060 | 3,310,158 | 852,902 | 12682.6 | 8201.0 | 35.34 | 1068.4 | 90.0 |
| 2004 | 366 | 262 | 104 | 4,186,863 | 3,342,438 | 844,425 | 12757.4 | 8119.5 | 36.35 | 986.1 | 86.0 |
| 2005 | 365 | 260 | 105 | 4,211,941 | 3,368,575 | 843,366 | 12956.1 | 8032.1 | 38.01 | 1036.5 | 91.9 |
| 2006 | 365 | 260 | 105 | 4,335,154 | 3,467,554 | 867,600 | 13336.7 | 8262.9 | 38.04 | 1183.7 | 101.8 |
| 2007 | 365 | 261 | 104 | 4,380,784 | 3,513,064 | 867,720 | 13460.0 | 8343.5 | 38.01 | 1215.8 | 101.9 |
| 2008 | 366 | 262 | 104 | 4,310,737 | 3,461,374 | 849,363 | 13211.4 | 8167.0 | 38.18 | 1119.9 | 93.2 |
| 2009 | 365 | 261 | 104 | 4,190,991 | 3,370,169 | 820,822 | 12912.5 | 7892.5 | 38.88 | 1102.8 | 90.2 |
| 2010 | 365 | 261 | 104 | 4,055,975 | 3,261,638 | 794,337 | 12496.7 | 7637.9 | 38.88 | 970.0 | 83.3 |
| 2011 | 365 | 260 | 105 | 4,006,908 | 3,208,475 | 798,433 | 12340.3 | 7604.1 | 38.38 | 978.2 | 86.1 |
| 2012 | 366 | 261 | 105 | 4,000,868 | 3,193,278 | 807,590 | 12234.8 | 7691.3 | 37.14 | 1044.4 | 90.3 |
| 2013 | 365 | 261 | 104 | 3,973,337 | 3,169,755 | 803,582 | 12144.7 | 7726.8 | 36.38 | 962.7 | 84.4 |
| 2014 | 365 | 261 | 104 | 4,010,532 | 3,191,016 | 819,516 | 12226.1 | 7880.0 | 35.55 | 928.6 | 80.7 |

_Display precision: G to 0.01 pp; W/E to 1 decimal; sd_weekday and se_diff (ddof=1 primary) to 1 decimal; totals as integers. Full precision is in results/annual_series.csv; sd_weekend and the ddof=0 population columns (sd_weekday_pop, sd_weekend_pop, se_diff_pop) are also in that CSV._

_ddof footnote: the primary formula uses ddof=1 (2010: sd_weekday 969.964, sd_weekend 588.884, se_diff 83.302). The plan-quoted reference SDs 968.1/586.0/83.0 are ddof=0 population values (968.1045/586.0457/83.0259); both are reported, ddof=1 remains primary, see checks/deviations._

## 3. Model fits

### 3a. Model descriptions
| Model | k | Coefficients / turning point | SSE | R2 | AICc |
| --- | --- | --- | --- | --- | --- |
| Straight line (no turning point) | k=2 | intercept_u 33.37 pp; slope 0.594 pp/yr | 82.711 | 0.767 | 33.45 |
| Quadratic | k=3 | a 35.25 pp; b 0.758; q -0.055; concave True; vertex 2009.45 yr; fitted at vertex 37.88 pp | 15.975 | 0.955 | 1.67 |
| Broken line (best c=2007) | k=4 | level at break 39.20 pp; slope before 1.010 pp/yr; slope after -0.419 pp/yr | 6.089 | 0.983 | -15.50 |
| Post-2010 linear (2010–2014) | n=5, k=2 | intercept at 2012 37.26 pp; slope -0.867 pp/yr | 0.093 | 0.988 | — |

_Display precision: SSE to 3 decimals; slopes to 0.001 pp/yr; pp/vertex to 0.01; R2 to 3 decimals; AICc to 2 decimals. Post-2010 AICc is not recorded in point_fits; full precision is in results/point_fits.json._

### 3b. Broken-line candidates (all 18 c, 1996–2013)
| c | level at break (pp) | slope_before (pp/yr) | slope_after (pp/yr) | SSE | R2 |
| --- | --- | --- | --- | --- | --- |
| 1996 | 30.15 | 1.985 | 0.540 | 75.439 | 0.787 |
| 1997 | 31.11 | 1.766 | 0.502 | 69.604 | 0.804 |
| 1998 | 32.04 | 1.600 | 0.461 | 63.602 | 0.821 |
| 1999 | 32.97 | 1.487 | 0.413 | 56.929 | 0.839 |
| 2000 | 33.87 | 1.395 | 0.359 | 50.249 | 0.858 |
| 2001 | 34.77 | 1.330 | 0.292 | 42.368 | 0.881 |
| 2002 | 35.66 | 1.275 | 0.214 | 33.876 | 0.904 |
| 2003 | 36.50 | 1.223 | 0.122 | 25.578 | 0.928 |
| 2004 | 37.30 | 1.173 | 0.015 | 17.722 | 0.950 |
| 2005 | 38.03 | 1.124 | -0.112 | 10.760 | 0.970 |
| 2006 | 38.66 | 1.067 | -0.253 | 7.196 | 0.980 |
| 2007 | 39.20 | 1.010 | -0.419 | 6.089 | 0.983 |
| 2008 | 39.67 | 0.955 | -0.634 | 6.409 | 0.982 |
| 2009 | 40.09 | 0.903 | -0.928 | 7.812 | 0.978 |
| 2010 | 40.40 | 0.849 | -1.334 | 12.535 | 0.965 |
| 2011 | 40.58 | 0.792 | -1.926 | 22.042 | 0.938 |
| 2012 | 40.62 | 0.730 | -2.877 | 37.449 | 0.894 |
| 2013 | 40.54 | 0.668 | -4.995 | 56.338 | 0.841 |

_Best c = 2007; tied_c = [2007]; skipped_c = []. SSE shown to 3 decimals._

## 4. Endpoint differences
| Difference | Value (pp) |
| --- | --- |
| d(1994→2009) = G2009 − G1994 | 12.25 |
| d(1994→2010) = G2010 − G1994 | 12.25 |
| d(2009→2010) = G2010 − G2009 | 0.00 |
| d(2009→2014) = G2014 − G2009 | -3.33 |
| d(2010→2014) = G2014 − G2010 | -3.33 |
| d(1994→2014) = G2014 − G1994 | 8.92 |
| fall(2010→2014) = G2010 − G2014 | 3.33 |

_Signed d(a→b) = G_b − G_a; fall = −d(2010→2014). Values shown to 0.01 pp._

## 5. Bootstrap summaries (B=2000, seed=12345)

### 5a. Parameter percentile summaries by scheme (median, 2.5%, 97.5%)
| Quantity | day median | day 2.5% | day 97.5% | block median | block 2.5% | block 97.5% | block_alt median | block_alt 2.5% | block_alt 97.5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vertex_year | 2009.48 | 2008.68 | 2010.35 | 2009.45 | 2009.00 | 2009.96 | 2009.42 | 2008.94 | 2009.95 |
| slope_post2010 | -0.865 | -1.211 | -0.522 | -0.864 | -1.075 | -0.668 | -0.844 | -1.042 | -0.670 |
| slope_before | 0.994 | 0.870 | 1.123 | 1.003 | 0.895 | 1.084 | 1.002 | 0.895 | 1.086 |
| slope_after | -0.494 | -1.101 | -0.170 | -0.451 | -0.947 | -0.219 | -0.462 | -0.934 | -0.225 |
| q_c | -0.054 | -0.062 | -0.048 | -0.055 | -0.059 | -0.050 | -0.055 | -0.059 | -0.050 |
| fall_2010_2014 | 3.32 | 1.88 | 4.83 | 3.32 | 2.52 | 4.21 | 3.28 | 2.49 | 4.17 |
| harmonic_2010 (=g2010) | 38.90 | 37.80 | 39.95 | 38.88 | 38.35 | 39.36 | 38.88 | 38.31 | 39.41 |
| harmonic_2014 (=g2014) | 35.58 | 34.46 | 36.61 | 35.57 | 34.80 | 36.15 | 35.61 | 34.86 | 36.15 |
| g1994 | 26.63 | 25.65 | 27.57 | 26.63 | 26.17 | 27.13 | 26.58 | 26.09 | 27.16 |
| g2009 | 38.86 | 37.76 | 39.95 | 38.87 | 38.41 | 39.30 | 38.97 | 38.48 | 39.38 |
| sse_line | 87.998 | 70.244 | 111.254 | 84.411 | 73.058 | 97.026 | 84.602 | 73.491 | 98.752 |
| sse_quad | 21.712 | 13.460 | 31.796 | 17.685 | 13.051 | 23.080 | 17.065 | 12.533 | 22.411 |
| sse_broken | 10.648 | 5.533 | 17.137 | 7.373 | 4.560 | 11.197 | 7.262 | 4.254 | 11.086 |
| sse_post | 0.868 | 0.080 | 3.284 | 0.313 | 0.031 | 1.279 | 0.346 | 0.030 | 1.554 |

_Display precision: vertex/pp quantities to 0.01; slopes (including q_c) to 0.001 pp/yr; SSE to 3 decimals. Percentiles use np.percentile(..., method='linear'); vertex stats use concave draws only. Full precision is in results/bootstrap_summary.json._

### 5b. Peak probability by year (fractional tie mass, P by year)
| Year | day | block | block_alt |
| --- | --- | --- | --- |
| 1994 | 0.00 | 0.00 | 0.00 |
| 1995 | 0.00 | 0.00 | 0.00 |
| 1996 | 0.00 | 0.00 | 0.00 |
| 1997 | 0.00 | 0.00 | 0.00 |
| 1998 | 0.00 | 0.00 | 0.00 |
| 1999 | 0.00 | 0.00 | 0.00 |
| 2000 | 0.00 | 0.00 | 0.00 |
| 2001 | 0.00 | 0.00 | 0.00 |
| 2002 | 0.00 | 0.00 | 0.00 |
| 2003 | 0.00 | 0.00 | 0.00 |
| 2004 | 0.00 | 0.00 | 0.00 |
| 2005 | 0.03 | 0.00 | 0.00 |
| 2006 | 0.05 | 0.00 | 0.00 |
| 2007 | 0.05 | 0.01 | 0.01 |
| 2008 | 0.06 | 0.01 | 0.01 |
| 2009 | 0.35 | 0.47 | 0.55 |
| 2010 | 0.37 | 0.47 | 0.39 |
| 2011 | 0.10 | 0.04 | 0.04 |
| 2012 | 0.00 | 0.00 | 0.00 |
| 2013 | 0.00 | 0.00 | 0.00 |
| 2014 | 0.00 | 0.00 | 0.00 |

_P(peak in {2009,2010}): day 0.72 (2009 0.35, 2010 0.37); block 0.94 (2009 0.47, 2010 0.47); block_alt 0.93 (2009 0.55, 2010 0.39)_

Modal peak year and probability: day 2010 (0.37); block 2010 (0.47); block_alt 2009 (0.55). Peak probabilities shown to 0.01.

### 5c. Breakpoint frequencies by candidate year (fractional tie mass)
| c | day | block | block_alt |
| --- | --- | --- | --- |
| 1996 | 0.00 | 0.00 | 0.00 |
| 1997 | 0.00 | 0.00 | 0.00 |
| 1998 | 0.00 | 0.00 | 0.00 |
| 1999 | 0.00 | 0.00 | 0.00 |
| 2000 | 0.00 | 0.00 | 0.00 |
| 2001 | 0.00 | 0.00 | 0.00 |
| 2002 | 0.00 | 0.00 | 0.00 |
| 2003 | 0.00 | 0.00 | 0.00 |
| 2004 | 0.00 | 0.00 | 0.00 |
| 2005 | 0.01 | 0.00 | 0.00 |
| 2006 | 0.22 | 0.14 | 0.11 |
| 2007 | 0.33 | 0.49 | 0.49 |
| 2008 | 0.23 | 0.31 | 0.34 |
| 2009 | 0.20 | 0.07 | 0.06 |
| 2010 | 0.01 | 0.00 | 0.00 |
| 2011 | 0.00 | 0.00 | 0.00 |
| 2012 | 0.00 | 0.00 | 0.00 |
| 2013 | 0.00 | 0.00 | 0.00 |

- _Breakpoint quantiles [day]: 2.5% = 2006, median = 2007, 97.5% = 2009, mean = 2007.42 yr, modal = 2007 (0.33); mass sum = 1.000000._
- _Breakpoint quantiles [block]: 2.5% = 2006, median = 2007, 97.5% = 2009, mean = 2007.30 yr, modal = 2007 (0.49); mass sum = 1.000000._
- _Breakpoint quantiles [block_alt]: 2.5% = 2006, median = 2007, 97.5% = 2009, mean = 2007.35 yr, modal = 2007 (0.49); mass sum = 1.000000._

_Breakpoint frequencies shown to 0.01; quantiles from cumulative fractional tie mass._

### 5d. Concavity, slope-after negativity, ties and skipped candidates
| Quantity | day | block | block_alt |
| --- | --- | --- | --- |
| concave_fraction | 1.00 | 1.00 | 1.00 |
| concave_draws | 2,000 | 2,000 | 2,000 |
| convex_draws | 0 | 0 | 0 |
| p_b2_negative (mean of tie-split negative mass) | 1.00 | 1.00 | 1.00 |
| fraction_rows_slope_after_negative | 1.00 | 1.00 | 1.00 |
| peak_tie_draws | 0 | 0 | 0 |
| breakpoint_tie_draws | — | — | — |
| draws_with_skipped_candidates | 0 | 0 | 0 |
| skipped_candidate_total | 0 | 0 | 0 |
| peak_mass_sum | 1.000000 | 1.000000 | 1.000000 |
| breakpoint_frequency_mass_sum | 1.000000 | 1.000000 | 1.000000 |

_Probability-like quantities shown to 0.01 (mass sums to 6 decimals); counts are integers._

### 5e. Non-finite draw counts (nan_counts)
| Field | day | block | block_alt |
| --- | --- | --- | --- |
| vertex_year | 0 | 0 | 0 |
| q_c | 0 | 0 | 0 |
| slope_before | 0 | 0 | 0 |
| slope_after | 0 | 0 | 0 |
| post2010_slope | 0 | 0 | 0 |
| fall | 0 | 0 | 0 |
| harmonic_2010 | 0 | 0 | 0 |
| harmonic_2014 | 0 | 0 | 0 |
| g1994 | 0 | 0 | 0 |
| g2009 | 0 | 0 | 0 |
| sse_line | 0 | 0 | 0 |
| sse_quad | 0 | 0 | 0 |
| sse_broken | 0 | 0 | 0 |
| sse_post | 0 | 0 | 0 |

_Counts are integers (number of draws whose stored value is non-finite)._

## 6. Verdict flags and decision
| Flag | day | block7 | block_alt |
| --- | --- | --- | --- |
| A | True | True | True |
| B | True | True | True |
| C | True | True | True |
| D | True | True | True |
| E | True | True | True |
| X1 | False | False | False |
| X2 | False | False | False |
| X3 | False | False | False |
| X4 | False | False | False |

**Decision (final verdict): `reversal_supported`** — day-level: `reversal_supported`; block-level: `reversal_supported`; block_alt (diagnostic only): `reversal_supported`; block_sensitivity_disagreement: False; block_alt_disagreement: False; downgrade_reason: none.

_Point quantities (pp, 0.01): g1994 26.63, g2009 38.88, g2010 38.88, g2014 35.55, Fp 3.33, b2_point -0.419; peak_point_year 2010; peak_point_window_max 38.88. Thresholds: {"Fp_min": 1.0, "concave_fraction_min": 0.5, "fall_lo_min": 0.0, "p_b2neg_min": 0.5, "p_peak_min": 0.5, "slope_hi_max": 0.0, "vertex_window": [2009, 2010]}._

## 7. Context (2010 vs 2014; descriptive only)
| Metric | 2010 | 2014 | change (%) |
| --- | --- | --- | --- |
| Total births | 4,055,975 | 4,010,532 | -1.12 |
| Weekend per-date mean | 7637.9 | 7880.0 | 3.17 |
| Monday per-date mean | 11820.8 | 11872.6 | 0.44 |
| Tuesday per-date mean | 13033.8 | 12724.6 | -2.37 |
| Wednesday per-date mean | 12840.3 | 12238.3 | -4.69 |
| Thursday per-date mean | 12669.7 | 12181.5 | -3.85 |
| Friday per-date mean | 12126.0 | 12113.4 | -0.10 |
| Saturday per-date mean | 8091.6 | 8363.1 | 3.36 |
| Sunday per-date mean | 7184.1 | 7396.8 | 2.96 |

_Descriptive context only: the weekday-specific verdict clause (Tue-Thu fall, Sat/Sun rise, Mon/Fri +/-0.5%) is NOT evaluated here; it belongs to a separate weekday-specific analysis. Means shown to 1 decimal; percent changes to 2 decimals._

## 8. Notes
Data end at 2014. No statement applies to years after 2014. The analysis describes weekday/weekend differences and turning points but does not test holidays, policy, or other mechanisms. Any timing coincidence with external events is descriptive co-timing, not causation.

CDC and SSA overlap for 2000-2003. The absolute gap difference |G_CDC - G_SSA| ranges from 0.16 to 0.28 pp across those years, all inside the planned calibration band. The harmonized series uses SSA for the overlap period. Both source files matched their expected SHA-256 checksums and row counts.

Three documented anchor discrepancies involve the 2010 standard-deviation columns. Plan-quoted values (968.1, 586.0, 83.0) are population (ddof=0) estimates; the plan formula uses sample ddof=1, giving 969.964, 588.884, 83.302. Both sets are reported and ddof=1 is primary. No rule was adjusted.

Bootstrap percentile intervals depend on the harmonized annual G and seeded resampling (seed 12345, B = 2,000). The complete-week scheme (block_alt) drops 1-9 boundary dates per year by design and differs from the full-year G by up to 0.12 pp. Weekday-specific per-day changes (Tuesday-Thursday decline, Saturday-Sunday rise) are descriptive context only; the weekday-specific verdict clause belongs to a separate weekday-specific analysis and is not evaluated here.
