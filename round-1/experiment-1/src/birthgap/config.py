"""Configuration constants and paths for the weekday-weekend birth-gap experiment.

Paths are derived from ``Path(__file__).resolve().parents[1]`` (the workspace root).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
SCRATCH_DIR = ROOT / "scratch"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = ROOT / "figures"

# ---------------------------------------------------------------------------
# Years / designs
# ---------------------------------------------------------------------------
YEARS = list(range(1994, 2015))              # 21 years, 1994..2014
T = np.asarray(YEARS, dtype=float)
U_CENTER = 2002.5                             # u = t - 2002.5
POST_2010_YEARS = [2010, 2011, 2012, 2013, 2014]
POST_T = np.asarray(POST_2010_YEARS, dtype=float)
U_POST_CENTER = 2012.0                        # post-2010 design: t - 2012
BREAK_CANDIDATES = list(range(1996, 2014))    # 18 candidates: 1996..2013

SEED = 12345
B = 2000

TIE_RTOL = 1e-9
TIE_ATOL = 1e-9

RAM_BUDGET_BYTES = 1_000_000_000              # ~1 GB

QUESTION = (
    "Did the weekday\u2013weekend birth gap peak in 2009\u20132010 and fall by "
    "2014, rather than keep rising?"
)
USER_REQUEST_QUESTION = (
    "Are fewer babies born on weekends than on weekdays in the United States, "
    "and has that gap grown since 1994?"
)

# ---------------------------------------------------------------------------
# Data files / provenance expectations
# ---------------------------------------------------------------------------
HEADER = ["year", "month", "date_of_month", "day_of_week", "births"]

CDC_FILENAME = "US_births_1994-2003_CDC_NCHS.csv"
SSA_FILENAME = "US_births_2000-2014_SSA.csv"

CDC_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/"
    "US_births_1994-2003_CDC_NCHS.csv"
)
SSA_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/"
    "US_births_2000-2014_SSA.csv"
)
CDN_BASE = "https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/"
GITHUB_API_URL = (
    "https://api.github.com/repos/fivethirtyeight/data/contents/births/"
    "{filename}?ref=master"
)
GIT_CLONE_URL = "https://github.com/fivethirtyeight/data"

EXPECTED = {
    CDC_FILENAME: {
        "bytes": 64494,
        "sha256": "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011",
        "rows": 3652,
        "header": list(HEADER),
        "lo": 1994,
        "hi": 2003,
    },
    SSA_FILENAME: {
        "bytes": 96748,
        "sha256": "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910",
        "rows": 5479,
        "header": list(HEADER),
        "lo": 2000,
        "hi": 2014,
    },
}

HARMONIZED = {
    "lo": 1994,
    "hi": 2014,
    "rows": 7670,
    "cdc_part_rows": 2191,   # CDC 1994-1999
    "ssa_part_rows": 5479,   # SSA 2000-2014
    "overlap_rows": 1461,    # CDC & SSA overlap 2000-2003
    "years": 21,
}

WEEKDAY_DOWS = (1, 2, 3, 4, 5)
WEEKEND_DOWS = (6, 7)
WEEKDAY_NAMES = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}

# ---------------------------------------------------------------------------
# Output file names (relative to the workspace root)
# ---------------------------------------------------------------------------
ANNUAL_SERIES_CSV = "results/annual_series.csv"
CALIBRATION_CSV = "results/calibration_overlap.csv"
POINT_FITS_JSON = "results/point_fits.json"
ANCHOR_CHECKS_JSON = "results/anchor_checks.json"
BOOTSTRAP_DRAWS_DAY_CSV = "results/bootstrap_draws_day.csv"
BOOTSTRAP_DRAWS_BLOCK_CSV = "results/bootstrap_draws_block.csv"
BOOTSTRAP_DRAWS_BLOCK_ALT_CSV = "results/bootstrap_draws_block_alt.csv"
BOOTSTRAP_SUMMARY_JSON = "results/bootstrap_summary.json"
VERDICT_JSON = "results/verdict.json"
REPORT_TABLES_MD = "results/report_tables.md"
GAP_SERIES_SPEC_JSON = "results/gap_series_spec.json"
FULL_METHOD_OUT_JSON = "full_method_out.json"
PROVENANCE_JSON = "data/provenance.json"
RUN_LOG = "logs/run.log"

ANNUAL_CSV_HEADER = [
    "year",
    "n_dates",
    "n_weekday",
    "n_weekend",
    "total_births",
    "weekday_total",
    "weekend_total",
    "W",
    "E",
    "G",
    "sd_weekday",
    "sd_weekend",
    "se_diff",
    "sd_weekday_pop",
    "sd_weekend_pop",
    "se_diff_pop",
]

CALIBRATION_CSV_HEADER = ["year", "G_cdc", "G_ssa", "abs_diff"]

# Exact draw-row columns written to results/bootstrap_draws_*.csv.
# g2010 and g2014 are aliases of harmonic_2010 and harmonic_2014.
DRAW_COLUMNS = [
    "draw",
    "peak_year",
    "vertex_year",
    "concave",
    "q_c",
    "breakpoint_year",
    "slope_before",
    "slope_after",
    "post2010_slope",
    "fall",
    "harmonic_2010",
    "harmonic_2014",
    "g1994",
    "g2009",
    "sse_line",
    "sse_quad",
    "sse_broken",
    "peak_ties",
    "peak_tie_years",
    "breakpoint_ties",
    "breakpoint_tie_years",
    "slope_after_negative_mass",
    "sse_post",
    "g2010",
    "g2014",
]

DRAW_FLOAT_COLUMNS = [
    "vertex_year",
    "q_c",
    "slope_before",
    "slope_after",
    "post2010_slope",
    "fall",
    "harmonic_2010",
    "harmonic_2014",
    "g1994",
    "g2009",
    "sse_line",
    "sse_quad",
    "sse_broken",
    "slope_after_negative_mass",
    "sse_post",
    "g2010",
    "g2014",
]

OUTPUT_FILES = [
    ANNUAL_SERIES_CSV,
    CALIBRATION_CSV,
    POINT_FITS_JSON,
    ANCHOR_CHECKS_JSON,
    BOOTSTRAP_DRAWS_DAY_CSV,
    BOOTSTRAP_DRAWS_BLOCK_CSV,
    BOOTSTRAP_DRAWS_BLOCK_ALT_CSV,
    BOOTSTRAP_SUMMARY_JSON,
    VERDICT_JSON,
    REPORT_TABLES_MD,
    GAP_SERIES_SPEC_JSON,
    PROVENANCE_JSON,
    FULL_METHOD_OUT_JSON,
]

UPLOAD_IGNORE_REGEXES = [
    "(^|/)\\.venv/",
    "(^|/)scratch/",
    "(^|/)__pycache__/",
    "^logs/",
]
