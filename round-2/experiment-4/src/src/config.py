"""Static pre-registered configuration for the 2009-anchored weekday/weekend birth-gap test.

Every threshold, seed, sample size, verdict label and reference value below is fixed by
the artifact plan and the shared protocol. Nothing here is tuned from the observed data.
"""

from __future__ import annotations

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = WORKSPACE_ROOT / "data"
RESULTS_DIR = WORKSPACE_ROOT / "results"
SRC_DIR = WORKSPACE_ROOT / "src"
LOGS_DIR = WORKSPACE_ROOT / "logs"
SCRATCH_DIR = WORKSPACE_ROOT / "scratch"

CDC_FILENAME = "US_births_1994-2003_CDC_NCHS.csv"
SSA_FILENAME = "US_births_2000-2014_SSA.csv"
CDC_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv"
SSA_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv"
EXPECTED_HEADER = ["year", "month", "date_of_month", "day_of_week", "births"]

# Byte sizes, row counts and SHA-256 digests recorded when the fixed public tables were staged
# (same files were copied from the two declared dependency workspaces and re-checked here).
EXPECTED_CDC_BYTES = 64494
EXPECTED_SSA_BYTES = 96748
EXPECTED_CDC_ROWS = 3652
EXPECTED_SSA_ROWS = 5479
RECORDED_CDC_SHA256 = "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011"
RECORDED_SSA_SHA256 = "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910"

CDC_YEAR_MIN = 1994
CDC_YEAR_MAX = 2003
SSA_YEAR_MIN = 2000
SSA_YEAR_MAX = 2014
CDC_HARMONIZED_MAX_YEAR = 1999          # harmonized series uses CDC rows only through 1999
EXPECTED_HARMONIZED_CDC_ROWS = 2191      # CDC rows with year <= 1999
EXPECTED_HARMONIZED_SSA_ROWS = 5479      # SSA rows with year >= 2000
EXPECTED_HARMONIZED_ROWS = 7670          # 1994-01-01 .. 2014-12-31, one row per calendar date
HARMONIZED_FINGERPRINT = "98d31343d688f9440c1407e486ed79f1879c4ceb7edd703124b79cfa30b24b5b"
EXPECTED_OVERLAP_ROWS = 1461             # 2000-01-01 .. 2003-12-31 shared CDC/SSA dates (calibration only)
HARMONIZED_YEARS = list(range(1994, 2015))
OVERLAP_YEARS = [2000, 2001, 2002, 2003]
OVERLAP_CALIBRATION_DIFF_WINDOW_PP = (0.16, 0.28)
OVERLAP_CALIBRATION_DIFF_TOL_PP = 0.01

# Anchor years for this piece and the comparison baseline (2010 anchor from the declared dependencies).
BASE_YEAR = 2009
END_YEAR = 2014
COMPARISON_BASE_YEAR = 2010
COMPARISON_END_YEAR = 2014
COMPARISON_YEARS = (COMPARISON_BASE_YEAR, COMPARISON_END_YEAR)

SEED = 12345
B = 2000                       # pre-registered bootstrap draws; never reduced
B_TOY = 20                      # small synthetic unit-test draw count
PRIMARY_METHOD = "day_level"
BLOCK_PRIMARY_METHOD = "seven_day_block_whole_shared_trimmed"
BLOCK_DIAGNOSTIC_LEFT_OVER_SHARED = "block_left_over_shared_with_leftover"
BLOCK_DIAGNOSTIC_DEP1_STYLE = "block_independent_columns_with_leftover_dep1_style"
DAY_DIAGNOSTIC_POOLED_261 = "day_pooled_261_weekday_104_weekend"
TOY_B_BOOTSTRAP = B_TOY

DOW_NAMES: dict[int, str] = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday",
}
DOWS_ALL = [1, 2, 3, 4, 5, 6, 7]
WEEKDAYS = [1, 2, 3, 4, 5]
WEEKEND = [6, 7]

# Ordered combined groups; group per-date means are date-count weighted means of weekday means.
GROUP_DOWS: dict[str, list[int]] = {
    "TTh": [2, 3, 4],
    "WTh": [3, 4],
    "weekend": [6, 7],
    "MonFri": [1, 5],
    "weekday": [1, 2, 3, 4, 5],
}
GROUP_DESCRIPTIONS: dict[str, str] = {
    "TTh": "Tuesday-Thursday combined",
    "WTh": "Wednesday-Thursday combined (supplementary)",
    "weekend": "Saturday-Sunday combined",
    "MonFri": "Monday and Friday combined",
    "weekday": "Monday-Friday pooled",
}

# Pre-registered verdict thresholds (unchanged from the declared 2010-anchor dependency).
THRESHOLDS: dict[str, float] = {
    "tue_wed_thu_max_pct_change": -2.0,
    "sat_sun_min_pct_change": 2.0,
    "mon_fri_abs_max_pct_change": 0.5,
    "tth_monfri_min_separation_points": 1.0,
    "no_material_weekend_abs_max_pct": 1.0,
    "expected_tth_ci_high_max": 0.0,
    "expected_weekend_ci_low_min": 0.0,
    "diagnostic_strict_band_ci_high_max": -0.5,
    "diagnostic_strict_band_ci_low_min": 0.0,
    "gap_fall_min_pts": 1.0,
    "weekday_only_share_min": 0.90,
}

VERDICT_RULE_TEXT = (
    "expected_weekday_redistribution if all bands and combined intervals hold; "
    "weekday_only_fall if all five weekday point changes are negative and no weekend point "
    "change reaches +2% with the combined weekend interval holding zero or below, and "
    "Tuesday-Thursday is separated from Monday-Friday by at least 1.0 point; "
    "uniform_weekday_fall if the 95% interval of the Tuesday-Thursday-versus-Monday-Friday "
    "difference includes zero; no_material_difference if combined weekend change lies within "
    "+/-1.0%; cannot_tell otherwise."
)
THRESHOLD_TEXT = (
    "Thresholds unchanged: Tue/Wed/Thu point changes each at most -2%; Sat/Sun each at least +2%; "
    "Mon/Fri |point| <= 0.5% of the 2009 mean; expected pattern needs day-level TTh combined "
    "interval high < 0 and weekend combined interval low > 0."
)
PRECEDENCE_TEXT = (
    "Precedence: expected_weekday_redistribution first; else weekday_only_fall; else "
    "uniform_weekday_fall; else no_material_difference; else cannot_tell. "
    "no_material_difference literally also holds at -0.16% combined weekend change; "
    "weekday_only_fall wins by the listed order."
)
VERDICT_LABELS = [
    "expected_weekday_redistribution", "weekday_only_fall", "uniform_weekday_fall",
    "no_material_difference", "cannot_tell",
]

# Holiday-exclusion conventions (secondary, descriptive only; no verdict effect).
HOLIDAY_RULES_TEXT = (
    "New Year's Day Jan 1; Martin Luther King Jr. Day 3rd Monday of January; "
    "Washington's Birthday 3rd Monday of February; Memorial Day last Monday of May; "
    "Independence Day Jul 4 plus Monday substitute if Jul 4 is Sunday; Labor Day 1st "
    "Monday of September; Columbus Day 2nd Monday of October; Veterans Day Nov 11 "
    "plus Monday substitute if Nov 11 is Sunday; Thanksgiving 4th Thursday of November; "
    "Christmas Day Dec 25. Only Sunday-to-Monday observed substitutes are included."
)

# ---------------------------------------------------------------------------
# Reference checkpoints quoted in the artifact plan.  Tolerance +/-0.1 pp unless noted.
# The listed 2009 per-weekday means in the plan carry small transcription noise relative to
# the raw SSA rows; the raw-row recomputation is authoritative and that reference check is
# reported separately (see checks.py).
# ---------------------------------------------------------------------------
REFERENCE_POINTS_GRID_QUOTED_2009_MEANS: dict[int, float] = {
    1: 12257.4, 2: 13558.6, 3: 13253.0, 4: 12946.6, 5: 12545.3, 6: 8404.3, 7: 7380.6,
}
REFERENCE_2014_MEANS_FROM_DEP2_PROFILE: dict[int, float] = {
    1: 11872.596, 2: 12724.558, 3: 12238.283, 4: 12181.462,
    5: 12113.442, 6: 8363.096, 7: 7396.827,
}
REFERENCE_MEANS_2009_W_E: dict[str, float] = {
    "W": 12912.5249, "E": 7892.5192, "total_2009": 4190991.0,
    "W_2014": 12226.1149, "E_2014": 7879.9615, "total_2014": 4010532.0,
}
REFERENCE_PERCENT_CHANGES_PP: dict[str, float] = {
    "p1_Monday": -3.14, "p2_Tuesday": -6.15, "p3_Wednesday": -7.66,
    "p4_Thursday": -5.91, "p5_Friday": -3.44, "p6_Saturday": -0.49,
    "p7_Sunday": 0.22, "p_TTh": -6.57, "p_weekend": -0.16,
    "p_weekday": -5.32, "p_MonFri": -3.28, "D_point": -3.29,
    "p_total": -4.31, "p_weekend_total": -0.16, "p_weekday_mean": -5.32,
}
REFERENCE_GAPS_PP: dict[str, float] = {
    "G2009": 38.87702607, "G2010": 38.88100532, "G2014": 35.54811503,
    "delta_2009": -3.32891107, "delta_2010": -3.33289028,
    "gap_fall_2009": 3.32891107, "gap_tie_2009_2010": 0.00397925,
}
REFERENCE_DECOMPOSITION_PP: dict[str, float] = {
    "G_E": 38.974278, "G_W": 35.445403, "C_E": 0.10, "C_W": -3.43,
    "sum_C": -3.33, "interaction": 0.005, "share_E": -0.029, "share_W": 1.03,
    "recovery": 1.00, "G_prop": 38.87702607, "delta_prop": 0.0,
    "K": 0.956941, "total_birth_change_count": -180459,
    "weekend_total_2009": 820822, "weekend_total_2014": 819516,
}
REFERENCE_BOOLEANS: dict[str, object] = {
    "bands_expected": False,
    "expected_intervals": False,
    "all_five_weekday_negative": True,
    "weekend_points_under_plus2": True,
    "weekend_ci_holds_zero_or_below": True,
    "alt_entirely_below": False,
    "alt_strict_includes_zero": True,
    "tth_monfri_separated": True,
    "abs_D_ge_1": True,
    "weekday_only_fall": True,
    "uniform_weekday_fall": False,
    "weekend_change_within_1pct": True,
    "weekend_change_strictly_within_1pct": True,
    "no_material_difference": True,
    "verdict_day_level": "weekday_only_fall",
    "verdict_block": "weekday_only_fall",
    "block_confirms": True,
    "block_sign_level_confirms": True,
    "effective_verdict": "weekday_only_fall",
    "strict_band_guard": False,
    "verdict_sensitivity_dependent": False,
    "block_disagreement": False,
}

# Quoted headline of the declared 2010-anchor dependency (comparison baseline to re-derive
# side by side in this pipeline).  Tolerance +/-0.1 pp.
REFERENCE_BASELINE_2010: dict[str, float] = {
    "p1_Monday": 0.44, "p2_Tuesday": -2.37, "p3_Wednesday": -4.69,
    "p4_Thursday": -3.85, "p5_Friday": -0.10, "p6_Saturday": 3.36,
    "p7_Sunday": 2.96, "p_TTh": -3.64, "p_weekend": 3.17, "p_weekday": -2.17,
    "G2010": 38.88, "G2014": 35.55, "delta_2010": -3.33,
    "C_E": -1.94, "C_W": -1.35, "interaction": -0.04,
    "share_E": 0.58, "share_W": 0.41, "recovery": 0.987,
}
REFERENCE_BASELINE_VERDICT = "expected_weekday_redistribution"
REFERENCE_BASELINE_DEP1_DAY_LEVEL_INTERVALS: dict[str, tuple[float, float]] = {
    # Quoted soft sanity targets from the declared dependency summary (day-level, seed 12345).
    "Tuesday": (-3.6396, -1.0496), "Wednesday": (-6.7823, -2.7703),
    "Thursday": (-7.0447, -0.7949), "Saturday": (1.6383, 5.2368),
    "Sunday": (1.3304, 4.5778),
}
REFERENCE_BASELINE_DEP1_BLOCK_STYLE_INTERVALS: dict[str, tuple[float, float]] = {
    # Seven-day-block statistics from the declared dependency (independent per-weekday block
    # columns with the Dec 31 leftover folded into the trailing weekday); reproduced by the
    # diagnostic variant B on the 2010-anchor pair.
    "Tuesday": (-3.7350, -1.1001), "Wednesday": (-6.9069, -2.6928),
    "Thursday": (-6.9449, -0.8358), "Saturday": (1.6409, 5.2905),
    "Sunday": (1.3411, 4.6229),
}

# Out-of-hospital context quoted from the literature/dependency (no place variable in the tables).
OUT_OF_HOSPITAL_CONTEXT_2009 = 32596
OUT_OF_HOSPITAL_CONTEXT_2014 = 58743
OUT_OF_HOSPITAL_PCT_CHANGE = 80.2

REPORTING_PRECISION = {
    "per_date_means": 1,
    "percent_changes": 2,
    "gap_points": 2,
    "shares_fractions": 3,
    "bootstrap_intervals": 2,
    "totals_integer": True,
}

REPRODUCTION_COMMAND = "uv run method.py"
PYTHON_VERSION_REQUIRED = "3.12"

# The report needs these caveats; facts only, wording is owned by the writer step.
LIMIT_FACTS = [
    "The aggregate daily tables carry no delivery method, gestational age, place of birth, or clinical indication, so the weekday/weekend pattern and the 39-week-policy-period timing reading is association only, not causal identification.",
    "Out-of-hospital U.S. births rose from 32,596 in 2009 to 58,743 in 2014 (about +80.2%) per the cited literature; the tables have no place variable, so this is competing-explanation context only.",
    "The 2009 and 2010 pooled gaps tie within 0.004 percentage points (38.877 vs 38.881); the 2009 anchor was chosen as the tied peak-year start per the direction.",
    "At 52 dates per weekday in each year, Monday, Friday, Saturday and Sunday day-level intervals can include or nearly touch zero; Thursday is wide. The headline separation and combined intervals remain statistically clear at both strata.",
    "Equal-proportion scaling of the total birth decline leaves the gap unchanged exactly (delta_prop = 0); the observed fall separates weekday-specific redistribution from a uniform volume decline in the arithmetic decomposition.",
    "Bootstrap percentile intervals describe resampling variability of the stated date/block design, not causal confidence statements.",
]

SCOPE_CAVEATS = [
    "Only 2009 and 2014 annual slices of the SSA table are used for the weekday test (730 dates, 52-53 dates per weekday stratum); 1994-2014 annual gap rows and the 2000-2003 CDC-SSA overlap rows are descriptive context/calibration.",
    "Seven-day-block primary intervals resample whole blocks with shared block indices and drop December 31 (52 blocks x 7 dates = 364 dates per year; 260 weekday and 104 weekend dates per draw); the leftover-included and independent-block-column variants are diagnostics only.",
    "Day-level pooled weekday/weekend draws compose the same per-weekday draws weighted by actual 52/53 counts; the single pooled 261-date weekday stratum variant is a diagnostic only.",
    "Holiday exclusion removes observed federal holiday dates (10 dates in 2009, including Saturday July 4; 10 weekday dates in 2014) and is descriptive only with no bootstrap verdict effect.",
    "Tuesday-Thursday separation is signed (p_TTh - p_MonFri <= -1.0); an unsigned absolute separation >= 1.0 is recorded as a diagnostic.",
    "Verdict precedence puts weekday_only_fall before no_material_difference because the combined weekend change is -0.16% (within +/-1.0%), so no_material_difference literally also holds; all booleans are recorded so overlap is visible.",
]

DATA_PROVENANCE_NOTE = (
    "Both raw tables were copied from the declared dependency workspaces into data/ and re-verified "
    "by SHA-256, byte size, row count, header, calendar weekday match and date coverage; the fixed "
    "public URLs are recorded for restoration."
)
