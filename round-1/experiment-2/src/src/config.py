"""Static, pre-registered configuration for the weekday-specific 2010->2014 test.

Every threshold, seed, sample size and reference value below is fixed by the
artifact plan / shared protocol. Nothing here is tuned from the observed data.
"""

from __future__ import annotations

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = WORKSPACE_ROOT / "data"
RESULTS_DIR = WORKSPACE_ROOT / "results"
SRC_DIR = WORKSPACE_ROOT / "src"
LOGS_DIR = WORKSPACE_ROOT / "logs"
SCRATCH_DIR = WORKSPACE_ROOT / "scratch"

CDC_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv"
SSA_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv"
CDC_MIRROR_URLS = [
    "https://raw.githubusercontent.com/fivethirtyeight/data/refs/heads/master/births/US_births_1994-2003_CDC_NCHS.csv",
    "https://github.com/fivethirtyeight/data/raw/master/births/US_births_1994-2003_CDC_NCHS.csv",
]
SSA_MIRROR_URLS = [
    "https://raw.githubusercontent.com/fivethirtyeight/data/refs/heads/master/births/US_births_2000-2014_SSA.csv",
    "https://github.com/fivethirtyeight/data/raw/master/births/US_births_2000-2014_SSA.csv",
]
CDC_FILENAME = "US_births_1994-2003_CDC_NCHS.csv"
SSA_FILENAME = "US_births_2000-2014_SSA.csv"

EXPECTED_HEADER = ["year", "month", "date_of_month", "day_of_week", "births"]
EXPECTED_CDC_BYTES = 64494
EXPECTED_SSA_BYTES = 96748
EXPECTED_CDC_ROWS = 3652
EXPECTED_SSA_ROWS = 5479
EXPECTED_HARMONIZED_CDC_ROWS = 2191          # CDC rows with year <= 1999
EXPECTED_HARMONIZED_SSA_ROWS = 5479          # SSA rows with year >= 2000
EXPECTED_HARMONIZED_ROWS = 7670
EXPECTED_OVERLAP_ROWS = 1461                # 2000-2003 dates, calibration only
HARMONIZED_YEARS = list(range(1994, 2015))
LEAP_YEARS = [1996, 2000, 2004, 2008, 2012]

# SHA-256 digests recorded when the fixed GitHub tables were fetched for this run.
RECORDED_CDC_SHA256 = "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011"
RECORDED_SSA_SHA256 = "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910"

SEED = 12345
B = 2000                      # pre-registered bootstrap draws; never reduced
PRIMARY_METHOD = "day-level"
SENSITIVITY_METHOD = "seven-day-block"

DOW_NAMES: dict[int, str] = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday",
}
DOWS_ALL = [1, 2, 3, 4, 5, 6, 7]
WEEKDAYS = [1, 2, 3, 4, 5]
WEEKEND = [6, 7]

# Combined groups used in the plan (weights are date counts, per-date means).
GROUP_DOWS: dict[str, list[int]] = {
    "TTh": [2, 3, 4],          # Tuesday-Thursday
    "WTh": [3, 4],             # Wednesday-Thursday (supplementary / shared protocol)
    "weekend": [6, 7],         # Saturday-Sunday
    "MonFri": [1, 5],          # Monday and Friday dates only
    "weekday": [1, 2, 3, 4, 5],  # Monday-Friday pooled
}

# Pre-registered verdict thresholds (never changed).
THRESHOLDS = {
    "tue_wed_thu_max_pct_change": -2.0,
    "sat_sun_min_pct_change": 2.0,
    "mon_fri_abs_max_pct_change": 0.5,
    "strict_band_ci_high_max": -0.5,
    "strict_band_ci_low_min": 0.0,
    "gap_fall_min_pts": 1.0,
    "gap_fall_ci_excludes_zero": 0.0,
    "weekday_only_share_min": 0.90,
    "no_material_weekend_abs_max_pct": 1.0,
}

# Rule text from the direction, kept verbatim for results/verdict.txt.
VERDICT_RULE_TEXT = (
    "as expected if Tuesday, Wednesday and Thursday point changes are each at most -2%, "
    "their combined percent-change interval is below 0, Saturday and Sunday point changes are "
    "each at least +2% with a combined interval above 0, and Monday and Friday point changes "
    "lie within +/-0.5%; the other way if all five weekday point changes are negative with "
    "magnitudes not separated from Monday and Friday, or no weekend mean rises; no material "
    "difference if the pooled weekday decline alone reproduces the gap fall while weekend "
    "means stay at 2010 values; cannot tell if the bootstrap intervals overlap these bands."
)

# Shared-protocol supplementary wording for the weekday-specific pattern.
SHARED_PROTOCOL_WORDING = (
    "Tuesday–Thursday and Wednesday–Thursday weekday per-date means each fall at least 2% "
    "with the combined Tuesday–Thursday interval below 0, Saturday and Sunday rise at least "
    "2% with the combined weekend interval above 0, and Monday and Friday point changes lie "
    "within ±0.5% of their 2010 per-date means"
)

# 1994->2010 descriptive contrast reference expectations (tolerance +/-0.02 points).
CONTRAST_1994_2010_EXPECTED = {
    "Tuesday_gain_min": 6.96,
    "Tuesday_gain_max": 7.83,   # all three Tue/Wed/Thu gains lie in 6.96..7.83
    "Thursday_gain_min": 6.96,
    "Friday_gain": 2.59,
    "Saturday_gain": -9.66,
    "Sunday_gain": -12.87,
    "gap_rise_points": 12.25,
}

# Reference point values quoted in the plan / shared protocol.
REFERENCE_TOTALS = {"2010": 4055975, "2014": 4010532}
REFERENCE_GAP_PCT = {"1994": 26.63, "2010": 38.88, "2014": 35.55}
REFERENCE_W_1994 = 11728.0
REFERENCE_E_1994 = 8604.6
REFERENCE_E_2010 = 7637.9
REFERENCE_E_2014 = 7880.0
REFERENCE_E_PCT_CHANGE = 3.17
REFERENCE_TUE_2010 = 13033.8
REFERENCE_TUE_2014 = 12724.6
REFERENCE_TUE_PCT = -2.37
REFERENCE_WEEKDAY_PCT = {
    1: 0.44, 2: -2.37, 3: -4.69, 4: -3.85, 5: -0.10, 6: 3.36, 7: 2.96,
}
REFERENCE_POOLED_WEEKDAY_PCT = -2.16   # -2.17 also accepted within 0.02
REFERENCE_TOTAL_PCT = -1.12
REFERENCE_SD_SE_DDOF0 = {
    "weekday_sd_2010": 968.1,
    "weekday_se_2010": 59.9,
    "weekend_sd_2010": 586.0,
    "weekend_se_2010": 57.5,
    "se_diff_2010": 83.0,
}
REFERENCE_GAP_DECOMPOSITION = {
    "gap_fall_points": 3.33,
    "gcf_pct": 37.52,
    "weekday_only_share": 0.41,
    "weekend_share": 0.59,
}
REFERENCE_NOISE_EFFECT = {
    "gap_fall_birth_equiv_2010_basis": 417.0,
    "gap_fall_in_se_multiples": 5.0,
}
OVERLAP_CALIBRATION_DIFF_WINDOW = (0.16, 0.28)   # SSA minus CDC gap, points per year
OVERLAP_CALIBRATION_DIFF_TOL = 0.01

# Quoted approximate day-level bootstrap intervals (sanity targets only; the
# RNG order in the quoted source may differ, so deviations up to 0.5 points are
# accepted and the actual seed-12345 intervals are reported).
QUOTED_DAYLEVEL_APPROX_INTERVALS = {
    "Tuesday": (-3.69, -1.08),
    "Wednesday": (-6.93, -2.84),
    "Thursday": (-7.00, -0.80),
    "Saturday": (1.49, 5.28),
    "Sunday": (1.29, 4.48),
}
QUOTED_SOFT_TOL = 0.5

# Hard-coded US federal holiday dates for 2010 and 2014, with documented
# observed-date rules. Observation convention used here: actual holiday date,
# plus a Monday substitute when the holiday falls on Sunday (the rule named in
# the plan). Saturday holidays (Christmas 2010-12-25) remain on their actual
# date; no Friday substitute is added.
HOLIDAY_RULES = (
    "New Year's Day Jan 1; Martin Luther King Jr. Day 3rd Monday of January; "
    "Washington's Birthday 3rd Monday of February; Memorial Day last Monday of May; "
    "Independence Day Jul 4 plus Monday substitute if Jul 4 is Sunday; Labor Day 1st "
    "Monday of September; Columbus Day 2nd Monday of October; Veterans Day Nov 11 "
    "plus Monday substitute if Nov 11 is Sunday; Thanksgiving 4th Thursday of November; "
    "Christmas Day Dec 25. Only Sunday-to-Monday observed substitutes are included."
)
HARD_CODED_HOLIDAYS: dict[int, list[tuple[str, tuple[int, int, int]]]] = {
    2010: [
        ("New Year's Day (actual)", (2010, 1, 1)),
        ("Martin Luther King Jr. Day (actual, 3rd Mon Jan)", (2010, 1, 18)),
        ("Washington's Birthday (actual, 3rd Mon Feb)", (2010, 2, 15)),
        ("Memorial Day (actual, last Mon May)", (2010, 5, 31)),
        ("Independence Day (actual, Jul 4 Sunday)", (2010, 7, 4)),
        ("Independence Day observed Monday (Jul 4 Sunday -> Jul 5)", (2010, 7, 5)),
        ("Labor Day (actual, 1st Mon Sep)", (2010, 9, 6)),
        ("Columbus Day (actual, 2nd Mon Oct)", (2010, 10, 11)),
        ("Veterans Day (actual, Nov 11 Thursday)", (2010, 11, 11)),
        ("Thanksgiving (actual, 4th Thu Nov)", (2010, 11, 25)),
        ("Christmas Day (actual, Dec 25 Saturday)", (2010, 12, 25)),
    ],
    2014: [
        ("New Year's Day (actual)", (2014, 1, 1)),
        ("Martin Luther King Jr. Day (actual, 3rd Mon Jan)", (2014, 1, 20)),
        ("Washington's Birthday (actual, 3rd Mon Feb)", (2014, 2, 17)),
        ("Memorial Day (actual, last Mon May)", (2014, 5, 26)),
        ("Independence Day (actual, Jul 4 Friday)", (2014, 7, 4)),
        ("Labor Day (actual, 1st Mon Sep)", (2014, 9, 1)),
        ("Columbus Day (actual, 2nd Mon Oct)", (2014, 10, 13)),
        ("Veterans Day (actual, Nov 11 Tuesday)", (2014, 11, 11)),
        ("Thanksgiving (actual, 4th Thu Nov)", (2014, 11, 27)),
        ("Christmas Day (actual, Dec 25 Thursday)", (2014, 12, 25)),
    ],
}

REPRODUCTION_COMMAND = "uv run method.py"
PYTHON_VERSION = "3.12"
N_JOBS = 1          # all computations are scalar/numpy vector operations; no parallel processes needed
RAM_BUDGET_MB = 2048  # soft working budget; actual data and arrays are << 1 MB


def relative_to_workspace(path: Path) -> str:
    """Return a workspace-relative POSIX path string (never an absolute server path)."""
    try:
        return str(path.resolve().relative_to(WORKSPACE_ROOT.resolve()))
    except ValueError:
        return str(path)
