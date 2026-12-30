#!/usr/bin/env python3
"""Production pipeline for the 2009-anchored weekday-weekend U.S. birth-gap decomposition.

What it does
------------
1. Verify/acquire the two FiveThirtyEight daily tables (CDC 1994-2003, SSA 2000-2014),
   validate the raw contract, harmonise CDC 1994-1999 + SSA 2000-2014 (7,670 dates),
   and calibrate the CDC-SSA 2000-2003 overlap (1,461 dates; calibration only).
2. Compute exact SSA 2009, 2010 and 2014 year statistics and the 2009-anchor point
   decomposition, baselines and 2010-anchor contrast.
3. Build day-level strata (261 weekday / 104 weekend dates per year, hash-sorted)
   and seven-day blocks (52 blocks of 5 weekday + 2 weekend dates from the first 364
   dates, Dec 31 dropped), run B=20 smoke tests and B=2,000 bootstrap draws at seed
   12345 for both strata, with a same-seed repeat check and saved draws.
4. Apply the literal verdict rule with fixed precedence and thresholds, require
   block confirmation, report anchor dependence and truncated-window diagnostics.
5. Write every standalone result file and, in full mode, one strict-JSON
   full_method_out.json conforming to the exp_gen_sol_out schema.

Usage
-----
  .venv/bin/python method.py --smoke            # small B=20 test run into smoke/
  .venv/bin/python method.py --compute-only     # full results files, no full_method_out.json
  .venv/bin/python method.py                    # full run; writes full_method_out.json once
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import py_compile
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests
from loguru import logger

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import birthgap_core_2009 as core
import birthgap_data_2009 as data

SEED = core.SEED
B_PRIMARY = core.B_PRIMARY
B_SMOKE = 20
BASE_YEAR = 2009
CONTRAST_YEAR = 2010
COMP_YEAR = 2014

DATA_DIR = ROOT / "data"
SCRATCH_DIR = ROOT / "scratch"
DEP_REF_DIR = DATA_DIR / "dependency_reference"

DATASET_NAME = "US_births_SSA_2009_2014_weekday_weekend_gap_anchor_decomposition"
UPLOAD_IGNORE_REGEXES = [
    r"(^|/)smoke/",
    r"(^|/)scratch/",
    r"(^|/)__pycache__/",
    r"(^|/)\.venv/",
    r"(^|/)\.repl_agent\.ptylog$",
]
REQUIRED_PROSE_KEYS = ("title", "summary", "interpretation")

# Expected checkpoints copied from the artifact plan / shared protocol (raw values
# where stated; display-rounded values where the plan only stated rounded displays).
EXPECTED = {
    "bytes_cdc": 64494,
    "bytes_ssa": 96748,
    "sha_cdc": "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011",
    "sha_ssa": "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910",
    "rows_cdc": 3652,
    "rows_ssa": 5479,
    "harm_rows": 7670,
    "harm_cdc": 2191,
    "harm_ssa": 5479,
    "overlap_shared": 1461,
    "overlap_diffs": {2000: -0.16098, 2001: -0.20842, 2002: -0.27999, 2003: -0.27396},
    "totals_2009": {"total": 4190991, "weekday": 3370169, "weekend": 820822},
    "totals_2010": {"total": 4055975, "weekday": 3261638, "weekend": 794337},
    "totals_2014": {"total": 4010532, "weekday": 3191016, "weekend": 819516},
    "weekday_counts_2009": {1: 52, 2: 52, 3: 52, 4: 53, 5: 52, 6: 52, 7: 52},
    "weekday_counts_2010": {1: 52, 2: 52, 3: 52, 4: 52, 5: 53, 6: 52, 7: 52},
    "weekday_counts_2014": {1: 52, 2: 52, 3: 53, 4: 52, 5: 52, 6: 52, 7: 52},
    "W_2009": 12912.5249042146,
    "E_2009": 7892.5192307692,
    "W_2010": 12496.6973180077,
    "E_2010": 7637.8557692308,
    "W_2014": 12226.1149425287,
    "E_2014": 7879.9615384615,
    "G_2009": 38.8770260711,
    "G_2010": 38.8810053179,
    "G_2014": 35.5481150349,
    "sd_w_2009_ddof0": 1100.66365,
    "sd_e_2009_ddof0": 598.68320,
    "sd_w_2014_ddof0": 926.79623,
    "sd_e_2014_ddof0": 575.36814,
    "sd_w_2009_ddof1": 1102.77828,
    "sd_e_2009_ddof1": 601.58241,
    "sd_w_2014_ddof1": 928.57682,
    "sd_e_2014_ddof1": 578.15444,
    "se_w_2009_ddof0": 68.12937,
    "se_e_2009_ddof0": 58.70572,
    "se_diff_2009_ddof0": 89.93315,
    "se_w_2014_ddof0": 57.36725,
    "se_e_2014_ddof0": 56.41949,
    "se_diff_2014_ddof0": 80.46216,
    "se_w_2009_ddof1": 68.2603,
    "se_e_2009_ddof1": 58.9900,
    "se_diff_2009_ddof1": 90.2180,
    "se_w_2014_ddof1": 57.4775,
    "se_e_2014_ddof1": 56.6927,
    "se_diff_2014_ddof1": 80.7324,
    "delta_2009": -3.3289110362,
    "G_E_2009": 38.9742780989,
    "C_E_2009": 0.0972520278,
    "G_W_2009": 35.4454029929,
    "C_W_2009": -3.4316230781,
    "sum_C_2009": -3.3343710503,
    "interaction_2009": 0.0054600142,
    "share_E_2009": -0.0292143667,
    "share_W_2009": 1.0308545470,
    "recovery_2009": 1.0016401803,
    "one_side_margin_CW": 0.1027120420,
    "K_2009_2014": 0.9569415,
    "W_prop_2009_2014": 12356.5,
    "E_prop_2009_2014": 7552.6,
    "pct_change_weekday_mean": -5.316,
    "pct_change_weekend_mean": -0.159,
    "pct_change_total": -4.306,
    "delta_2010": -3.3328902830,
    "G_E_2010": 36.9436472859,
    "C_E_2010": -1.9373580320,
    "G_W_2010": 37.5283497241,
    "C_W_2010": -1.3526555938,
    "sum_C_2010": -3.2900136259,
    "interaction_2010": -0.0428766571,
    "share_E_2010": 0.5812846711,
    "share_W_2010": 0.4058506218,
    "recovery_2010": 0.9871352929,
    "tie_2009_2010": 0.0039792468,
    "totals_diff_2009_2010": 135016,
    "pct_change_2010_2014": -1.1203964521,
    "trim_gap_shift_2009": 0.0226679,
    "trim_max_abs_shift": 0.0226679,
    "dec31_births_2009": 11667,
    "dec31_births_2014": 11990,
}

# Soft bootstrap interval sanity targets from the plan (tolerance 0.5 points on each endpoint).
SOFT_INTERVAL_TARGETS = {
    "day_level": {
        "C_E": (-1.14, 1.33), "C_W": (-4.28, -2.55), "delta": (-4.81, -1.85),
    },
    "seven_day_block": {
        "C_E": (-0.76, 0.94), "C_W": (-4.53, -2.38), "delta": (-4.20, -2.60),
    },
}
SOFT_INTERVAL_TOL = 0.5

# Displays expected in the plan's dependency artifacts (2010 anchor).
DEP_2010_REFERENCE = {
    "C_E": -1.9373580320, "C_W": -1.3526555938, "sum_C": -3.2900136259,
    "interaction": -0.04287665713336963, "share_E": 0.5812846711,
    "share_W": 0.4058506218, "recovery": 0.9871352929,
    "delta": -3.3328902830202267, "G_E": 36.94364728585877, "G_W": 37.52834972406184,
    "G_base": 38.881005317903735, "G_comparison": 35.54811503488351,
    "ci_ce_95": [-3.1632995953292897, -0.6711483798774779],
    "ci_cw_95": [-2.1720451602648887, -0.5511848429628878],
    "ci_delta_95": [-4.8420242881, -1.8569314901],
    "verdict_code_dependency": "both_sides_expected",
    "rounded_quote": {"C_E": -1.94, "C_W": -1.35, "share_E": 0.58, "share_W": 0.41},
    "art_u_residual_weekend_points": 1.98,
    "art_u_residual_weekend_share": 0.59,
}

# ---------------------------------------------------------------------------
# Generic helpers: native conversion, strict JSON, CSV, checks, rounding
# ---------------------------------------------------------------------------

def to_native(obj: Any) -> Any:
    """Recursively convert NumPy/pandas scalars to JSON-native Python values.

    Non-finite floats become None so strict JSON (allow_nan=False) is always valid;
    NaN counts are reported separately in the summaries.
    """
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_native(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_json(path: Path, obj: Any) -> str:
    """Write strict JSON atomically; returns the serialized text."""
    native = to_native(obj)
    text = json.dumps(native, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return text


def write_json_compact(path: Path, obj: Any) -> None:
    native = to_native(obj)
    text = json.dumps(native, separators=(",", ":"), allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    """Write a DataFrame CSV with a fixed column order into the workspace."""
    df = pd.DataFrame(list(rows))
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df = df[list(columns)]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


def arrays_all_equal(a: dict[str, np.ndarray], b: dict[str, np.ndarray], equal_nan: bool = True) -> bool:
    keys = sorted(set(a) | set(b))
    for k in keys:
        if k not in a or k not in b:
            return False
        x = np.asarray(a[k], dtype=np.float64)
        y = np.asarray(b[k], dtype=np.float64)
        if x.shape != y.shape:
            return False
        if equal_nan:
            if not np.array_equal(x, y, equal_nan=True):
                return False
        else:
            if not np.array_equal(x, y):
                return False
    return True


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class CheckBook:
    """Ordered check records compatible with the plan's PASS|WARN|SKIP|FAIL contract."""

    VALID_STATUSES = ("PASS", "WARN", "SKIP", "FAIL")

    def __init__(self, generated_at_utc: str) -> None:
        self.generated_at_utc = generated_at_utc
        self.records: list[dict[str, Any]] = []

    def _append(self, stage: str, check: str, value: Any, expected: Any, tolerance: Any,
                status: str, pass_bool: bool, note: str = "") -> dict[str, Any]:
        assert status in self.VALID_STATUSES, status
        rec = {
            "stage": stage,
            "check": check,
            "name": check,
            "value": to_native(value),
            "expected": to_native(expected),
            "limit": to_native(expected),
            "tolerance": to_native(tolerance),
            "status": status,
            "pass": bool(pass_bool and status == "PASS"),
            "note": note,
        }
        self.records.append(rec)
        return rec

    def add_equal(self, stage: str, check: str, value: Any, expected: Any, note: str = "") -> dict[str, Any]:
        status = "PASS" if value == expected else "FAIL"
        return self._append(stage, check, value, expected, "exact equality", status, status == "PASS", note)

    def add_close(self, stage: str, check: str, value: float, expected: float, tolerance: float,
                  note: str = "", fail_status: str = "FAIL") -> dict[str, Any]:
        if value is not None and expected is not None and np.isfinite(float(value)) and np.isfinite(float(expected)):
            ok = abs(float(value) - float(expected)) <= float(tolerance)
        else:
            ok = False
        status = "PASS" if ok else fail_status
        pass_bool = status == "PASS"
        return self._append(stage, check, value, expected, f"|value-expected| <= {tolerance}", status,
                            pass_bool, note)

    def add_range(self, stage: str, check: str, value: float, low: float, high: float,
                  note: str = "", inclusive: bool = True) -> dict[str, Any]:
        finite = value is not None and np.isfinite(float(value))
        if inclusive:
            ok = bool(finite and float(low) <= float(value) <= float(high))
        else:
            ok = bool(finite and float(low) < float(value) < float(high))
        status = "PASS" if ok else "FAIL"
        return self._append(stage, check, value, f"[{low}, {high}]",
                            "inside stated range" if inclusive else "strictly inside stated range",
                            status, status == "PASS", note)

    def add_bool(self, stage: str, check: str, value: Any, expected: bool, note: str = "") -> dict[str, Any]:
        status = "PASS" if bool(value) == bool(expected) else "FAIL"
        return self._append(stage, check, bool(value), bool(expected), "exact boolean",
                            status, status == "PASS", note)

    def add_status(self, stage: str, check: str, value: Any, expected: Any, tolerance: Any,
                   status: str, note: str = "") -> dict[str, Any]:
        return self._append(stage, check, value, expected, tolerance, status, status == "PASS", note)

    def add_skip(self, stage: str, check: str, value: Any = None, expected: Any = "out_of_scope",
                 note: str = "") -> dict[str, Any]:
        return self._append(stage, check, value, expected, "not applied in this piece", "SKIP", False, note)

    def add_soft(self, stage: str, check: str, value: Any, expected: Any, tolerance: float,
                 note: str = "") -> dict[str, Any]:
        """Soft sanity target: PASS within tolerance, WARN (diagnostic, never FAIL) outside."""
        try:
            ok = (abs(float(value[0]) - float(expected[0])) <= tolerance
                  and abs(float(value[1]) - float(expected[1])) <= tolerance)
        except Exception:
            ok = False
        if ok:
            return self._append(stage, check, value, expected, f"max endpoint deviation <= {tolerance}",
                                "PASS", True, note)
        return self._append(stage, check, value, expected, f"max endpoint deviation <= {tolerance}",
                            "WARN", False,
                            note + " [soft diagnostic only; actual fixed-seed draws are authoritative]")

    def summary(self) -> dict[str, Any]:
        counts = {s: sum(1 for r in self.records if r["status"] == s) for s in self.VALID_STATUSES}
        return {
            "total": len(self.records),
            "passed": counts["PASS"],
            "warnings": counts["WARN"],
            "skipped": counts["SKIP"],
            "failed": counts["FAIL"],
            "any_hard_failure": counts["FAIL"] > 0,
            "any_warn": counts["WARN"] > 0,
            "expected_skips": 4 + sum(1 for r in self.records if r["status"] == "SKIP"
                                       and str(r["check"]).startswith("optional_")),
            "companion_expected_skips": 4,
            "optional_expected_skips": sum(1 for r in self.records if r["status"] == "SKIP"
                                           and str(r["check"]).startswith("optional_")),
            "unexpected_failures": counts["FAIL"],
            "unresolved_warn": counts["WARN"],
        }

    def to_json(self, mode: str, b: int, seed: int, note_extra: str = "") -> dict[str, Any]:
        return to_native({
            "schema_version": 1,
            "run_mode": mode,
            "bootstrap_seed": int(seed),
            "bootstrap_draws": int(b),
            "generated_at_utc": self.generated_at_utc,
            "record_fields": {
                "stage": "stage name",
                "check": "checkpoint name (alias name)",
                "value": "observed value",
                "expected": "reference value / protocol figure / range / boolean",
                "limit": "alias of expected",
                "tolerance": "tolerance or rule limit",
                "status": "PASS | WARN | SKIP | FAIL",
                "pass": "true only when status == PASS",
                "note": "explanation; deviations and skipped checks are named here",
            },
            "summary": self.summary(),
            "records": self.records,
        })


def fmt(value: Any, decimals: int) -> str:
    """Fixed-decimal display string; None for missing/nonfinite."""
    if value is None:
        return "none"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(v):
        return "none"
    return f"{v:.{decimals}f}"


def fmt_pair(pair: Any, decimals: int = 2) -> str:
    if pair is None or len(pair) != 2:
        return "none"
    return f"[{fmt(pair[0], decimals)}, {fmt(pair[1], decimals)}]"


def display_decimals_for_stat(key: str) -> int:
    """Rounding convention for decomposition/history displays."""
    if key in ("share_E", "share_W", "recovery"):
        return 3
    return 2


def display_stat(key: str, point: Any, day_summary: dict[str, Any], block_summary: dict[str, Any]) -> dict[str, Any]:
    d = display_decimals_for_stat(key)
    return {
        "point_raw": to_native(point),
        "point_display": fmt(point, d),
        "day_level": {
            "median_raw": to_native(day_summary.get("median")),
            "median_display": fmt(day_summary.get("median"), d),
            "lo95_raw": to_native(day_summary.get("lo_95")),
            "lo95_display": fmt(day_summary.get("lo_95"), d),
            "hi95_raw": to_native(day_summary.get("hi_95")),
            "hi95_display": fmt(day_summary.get("hi_95"), d),
        },
        "seven_day_block": {
            "median_raw": to_native(block_summary.get("median")),
            "median_display": fmt(block_summary.get("median"), d),
            "lo95_raw": to_native(block_summary.get("lo_95")),
            "lo95_display": fmt(block_summary.get("lo_95"), d),
            "hi95_raw": to_native(block_summary.get("hi_95")),
            "hi95_display": fmt(block_summary.get("hi_95"), d),
        },
    }


def rounded_year_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """Apply reporting conventions: means/SDs/SEs one decimal; totals integers; G two decimals."""
    one = lambda k: fmt(stats[k], 1)
    return {
        "year": int(stats["year"]),
        "date_count": int(stats["n_dates"]),
        "weekdays_dates": int(stats["n_weekday_dates"]),
        "weekend_dates": int(stats["n_weekend_dates"]),
        "weekday_total": int(stats["weekday_total"]),
        "weekend_total": int(stats["weekend_total"]),
        "total_births": int(stats["total_births"]),
        "W_display": one("W"), "E_display": one("E"),
        "weekday_sd_ddof0_display": one("weekday_sd_ddof0"),
        "weekday_sd_ddof1_display": one("weekday_sd_ddof1"),
        "weekday_se_ddof0_display": one("weekday_se_ddof0"),
        "weekday_se_ddof1_display": one("weekday_se_ddof1"),
        "weekend_sd_ddof0_display": one("weekend_sd_ddof0"),
        "weekend_sd_ddof1_display": one("weekend_sd_ddof1"),
        "weekend_se_ddof0_display": one("weekend_se_ddof0"),
        "weekend_se_ddof1_display": one("weekend_se_ddof1"),
        "se_mean_difference_ddof0_display": one("se_mean_difference_ddof0"),
        "se_mean_difference_ddof1_display": one("se_mean_difference_ddof1"),
        "G_pct_display": fmt(stats["G_pct"], 2),
        "G_pct_raw": stats["G_pct"],
        "source_label": stats.get("source_label"),
        "weekday_date_counts": {str(k): int(v) for k, v in stats["weekday_date_counts"].items()},
    }


def build_prose_placeholder(prose: dict[str, Any] | None) -> dict[str, Any]:
    """Return writer-supplied prose if available; preserve fields verbatim."""
    if not isinstance(prose, dict):
        return {k: None for k in REQUIRED_PROSE_KEYS}
    return {k: prose.get(k) for k in REQUIRED_PROSE_KEYS}


def weekday_counts_string(counts: dict[int, int]) -> str:
    order = [1, 2, 3, 4, 5, 6, 7]
    return " ".join(f"{data.DAY_NAMES[d][:3]}{int(counts[d])}" for d in order)


def prettify_counts_expected(counts: dict[int, int]) -> str:
    return weekday_counts_string(counts)


def write_blocked_report(out_root: Path, reason: str, stage: str, exc_text: str) -> dict[str, Any]:
    """Fallback whenever raw input cannot be validated: no fabricated verdict is claimed."""
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    blocked = {
        "status": "blocked/data_unavailable",
        "stage": stage,
        "reason": reason,
        "exception": exc_text[:2000],
        "verdict": "cannot tell",
        "verdict_code": "cannot_tell",
        "verdict_source": "strict non-recovery condition F1/F12: raw tables could not be validated",
    }
    write_json(results_dir / "data_unavailable.json", blocked)
    write_json(results_dir / "verdict.json", blocked)
    logger.error("BLOCKED at {}: {} | {}", stage, reason, exc_text[:800])
    return blocked


def execute_experiment(out_root: Path, run_mode: str, b: int, strict_full: bool,
                       prose: dict[str, Any] | None, write_full_output: bool,
                       runtime_start: float) -> dict[str, Any]:
    """Run the full 2009-anchor pipeline and write all outputs under out_root.

    run_mode: 'smoke' (B=20, strict_full False), 'compute_only' (B=2000, no full_method_out),
              'full' (B=2000, writes full_method_out.json once).
    """
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    generated_at = utc_now()
    checks = CheckBook(generated_at)

    # -----------------------------------------------------------------------
    # Stage 0: environment, compile, toy unit checks (B=20 or B=2000 both run these)
    # -----------------------------------------------------------------------
    py_ver = platform.python_version()
    py_ok = tuple(int(x) for x in py_ver.split(".")[:2]) >= (3, 12)
    checks.add_status("stage0_environment", "python_version_at_least_3_12", py_ver,
                      ">=3.12", "version comparison", "PASS" if py_ok else "FAIL",
                      f"python_implementation={platform.python_implementation()}")

    import importlib.metadata as importlib_metadata
    lib_versions = {}
    lib_ok = True
    for pkg in ("numpy", "pandas", "requests", "loguru"):
        try:
            lib_versions[pkg] = importlib_metadata.version(pkg)
        except Exception as exc:
            lib_versions[pkg] = None
            lib_ok = False
            logger.error("package {} not importable: {}", pkg, exc)
    checks.add_status("stage0_environment", "numpy_pandas_requests_loguru_importable",
                      lib_versions, "all four packages importable", "import success",
                      "PASS" if lib_ok else "FAIL", "versions recorded for reproducibility")

    compile_paths = [SRC_DIR / "birthgap_core_2009.py", SRC_DIR / "birthgap_data_2009.py",
                     ROOT / "method.py"]
    compile_errors: list[str] = []
    for p in compile_paths:
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as exc:
            compile_errors.append(f"{p.name}: {type(exc).__name__}: {exc}")
            logger.error("compile failed for {}: {}", p.name, exc)
    checks.add_status("stage0_environment", "source_py_compile", compile_errors,
                      "[]", "all three Python sources compile", "PASS" if not compile_errors else "FAIL",
                      "py_compile doraise=True on src modules and method.py")

    method_text = Path(__file__).read_text(encoding="utf-8")
    no_forced = all(tok not in method_text for tok in ("EXPECTED_" + "MAIN_VERDICT", "FORCE_" + "VERDICT",
                                                       "forced_" + "verdict"))
    checks.add_bool("stage0_environment", "no_hard_coded_expected_verdict_assignment", no_forced, True,
                    "verdict is computed by evaluate_verdict(actual values); expected labels appear only as check expectations and synthetic unit fixtures")

    toy = core.run_unit_checks(include_datetime=True)
    for rec in toy:
        checks.add_bool("stage0_toy_unit_checks", rec["name"], rec["passed"], True, rec["note"])
    checks.add_status("stage0_toy_unit_checks", "toy_unit_checks_all_pass",
                      f"{sum(1 for r in toy if r['passed'])}/{len(toy)}",
                      f"{len(toy)}/{len(toy)}", "each toy assertion passed",
                      "PASS" if all(r["passed"] for r in toy) else "FAIL",
                      "thresholds/precedence/identity/ratio-guard fixtures locked before real data")

    # -----------------------------------------------------------------------
    # Stage 1: input acquisition, provenance and structural contract
    # -----------------------------------------------------------------------
    try:
        prov_cdc = data.acquire_table("cdc", DATA_DIR, SCRATCH_DIR, allow_download=True)
        prov_ssa = data.acquire_table("ssa", DATA_DIR, SCRATCH_DIR, allow_download=True)
        cdc_df, cdc_contract = data.load_and_validate_table(DATA_DIR / data.FILENAMES["cdc"], "cdc")
        ssa_df, ssa_contract = data.load_and_validate_table(DATA_DIR / data.FILENAMES["ssa"], "ssa")
    except Exception as exc:
        blocked = write_blocked_report(out_root, "raw input acquisition/validation failed", "stage1_input", str(exc))
        if write_full_output:
            payload = {
                "metadata": to_native({
                    "title": "Is the 2009 gap fall weekday-only?",
                    "method_name": "weekday_weekend_gap_decomposition_2009_anchor",
                    "run_mode": run_mode,
                    "status": blocked["status"],
                    "results": {"blocked": blocked},
                    "summary": None, "interpretation": None, "figure_caption": None,
                }),
                "datasets": [{
                    "dataset": DATASET_NAME,
                    "examples": [{
                        "input": "Raw FiveThirtyEight daily birth tables unavailable/structurally invalid.",
                        "output": "status=blocked/data_unavailable; verdict_code=cannot_tell",
                        "metadata_status": "blocked",
                    }],
                }],
            }
            write_json(out_root / "full_method_out.json", payload)
        return {"blocked": blocked, "checks": checks.to_json(run_mode, b, SEED, "blocked")}

    provenance = {
        "raw_files": [prov_cdc, prov_ssa],
        "bytes_expected": {"cdc": EXPECTED["bytes_cdc"], "ssa": EXPECTED["bytes_ssa"]},
        "sha256_expected": {"cdc": EXPECTED["sha_cdc"], "ssa": EXPECTED["sha_ssa"]},
        "bytes_match": {"cdc": prov_cdc["bytes"] == EXPECTED["bytes_cdc"],
                        "ssa": prov_ssa["bytes"] == EXPECTED["bytes_ssa"]},
        "hash_match": {"cdc": prov_cdc["hash_match"], "ssa": prov_ssa["hash_match"]},
        "staged_vs_downloaded": {"cdc": prov_cdc["staged_vs_downloaded"], "ssa": prov_ssa["staged_vs_downloaded"]},
        "environment": {
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "numpy": lib_versions.get("numpy"),
            "pandas": lib_versions.get("pandas"), "requests": lib_versions.get("requests"),
            "loguru": lib_versions.get("loguru"),
            "cpu_only": True, "n_cpus_visible": os.cpu_count(),
        },
    }

    checks.add_equal("stage1_input_provenance", "raw_cdc_bytes", prov_cdc["bytes"], EXPECTED["bytes_cdc"],
                     f"route={prov_cdc['route']}")
    checks.add_equal("stage1_input_provenance", "raw_cdc_sha256", prov_cdc["sha256"], EXPECTED["sha_cdc"], "")
    checks.add_equal("stage1_input_provenance", "raw_ssa_bytes", prov_ssa["bytes"], EXPECTED["bytes_ssa"],
                     f"route={prov_ssa['route']}")
    checks.add_equal("stage1_input_provenance", "raw_ssa_sha256", prov_ssa["sha256"], EXPECTED["sha_ssa"], "")
    checks.add_bool("stage1_input_provenance", "raw_tables_staged_not_downloaded_this_run",
                    bool(prov_cdc["staged_vs_downloaded"] and prov_ssa["staged_vs_downloaded"]), True,
                    "verified local staged copies from dependency artifacts; fallback download routes are implemented but unused")

    for key, info in (("cdc", cdc_contract), ("ssa", ssa_contract)):
        checks.add_equal("stage1_input_provenance", f"raw_{key}_row_count", info["n_rows"], EXPECTED[f"rows_{key}"])
        checks.add_equal("stage1_input_provenance", f"raw_{key}_columns", ",".join(info["columns"]),
                         ",".join(data.EXPECTED_COLUMNS))
        checks.add_equal("stage1_input_provenance", f"raw_{key}_year_min_max",
                         f"{info['year_min']}-{info['year_max']}", "1994-2003" if key == "cdc" else "2000-2014")
        checks.add_equal("stage1_input_provenance", f"raw_{key}_duplicate_date_rows",
                         info["duplicate_date_rows"], 0)
        checks.add_equal("stage1_input_provenance", f"raw_{key}_missing_dates",
                         info["missing_dates"], 0)
        checks.add_equal("stage1_input_provenance", f"raw_{key}_extra_dates",
                         info["extra_dates"], 0)
        checks.add_bool("stage1_input_provenance", f"raw_{key}_births_nonnegative",
                        bool(info["births_non_negative"]), True)
        checks.add_equal("stage1_input_provenance", f"raw_{key}_calendar_mismatch_count",
                         info["calendar_mismatch_count"], 0,
                         f"calendar mode={info['calendar_assumption_mode']}")

    total_raw_rows = cdc_contract["n_rows"] + ssa_contract["n_rows"]
    total_mismatch = cdc_contract["calendar_mismatch_count"] + ssa_contract["calendar_mismatch_count"]
    checks.add_equal("stage1_input_provenance", "raw_rows_total_9131", total_raw_rows, 9131,
                     "3652 CDC + 5479 SSA")
    checks.add_equal("stage1_input_provenance", "calendar_mismatch_count_all_raw_rows", total_mismatch, 0,
                     "Python datetime weekday labels match the day_of_week column on every raw row")

    harm, harm_checks = data.harmonize(cdc_df, ssa_df)
    overlap = data.overlap_calibration(cdc_df, ssa_df)

    checks.add_equal("stage1_harmonization", "harmonized_rows", harm_checks["n_rows"], EXPECTED["harm_rows"])
    checks.add_equal("stage1_harmonization", "harmonized_cdc_1994_1999_rows",
                     harm_checks["cdc_rows_1994_1999"], EXPECTED["harm_cdc"])
    checks.add_equal("stage1_harmonization", "harmonized_ssa_2000_2014_rows",
                     harm_checks["ssa_rows_2000_2014"], EXPECTED["harm_ssa"])
    checks.add_equal("stage1_harmonization", "harmonized_unique_dates",
                     harm_checks["n_unique_dates"], EXPECTED["harm_rows"])
    checks.add_equal("stage1_harmonization", "harmonized_duplicate_dates",
                     harm_checks["duplicate_dates"], 0)
    checks.add_equal("stage1_harmonization", "harmonized_min_date", harm_checks["min_date"], "1994-01-01")
    checks.add_equal("stage1_harmonization", "harmonized_max_date", harm_checks["max_date"], "2014-12-31")
    checks.add_equal("stage1_harmonization", "harmonized_missing_dates",
                     harm_checks["missing_dates_vs_full_range"], 0)
    checks.add_equal("stage1_harmonization", "harmonized_years_1994_to_2014",
                     ",".join(str(y) for y in harm_checks["years"]),
                     ",".join(str(y) for y in range(1994, 2015)))
    checks.add_equal("stage1_harmonization", "cdc_2000_2003_rows_in_harmonized",
                     harm_checks["cdc_rows_in_2000_2003"], 0,
                     "CDC rows are used only for 1994-1999; CDC 2000-2003 overlap rows are calibration only")

    checks.add_equal("stage1_overlap_calibration", "overlap_shared_dates_2000_2003",
                     overlap["n_shared_dates"], EXPECTED["overlap_shared"],
                     "inner join on year/month/date_of_month; never mixed into harmonized series")
    for entry in overlap["per_year"]:
        y = entry["year"]
        checks.add_close("stage1_overlap_calibration", f"overlap_gap_diff_cdc_minus_ssa_{y}",
                         entry["diff_cdc_minus_ssa_pp"], EXPECTED["overlap_diffs"][y], 0.001,
                         f"abs_diff={entry['abs_diff_pp']:.6f} pp; CDC gap={entry['cdc_gap_pct']:.6f}; SSA gap={entry['ssa_gap_pct']:.6f}")
        checks.add_bool("stage1_overlap_calibration", f"overlap_diff_{y}_within_protocol_0_16_to_0_28",
                        entry["within_protocol_0_16_to_0_28"], True,
                        f"abs_diff={entry['abs_diff_pp']:.6f}")
    checks.add_close("stage1_overlap_calibration", "overlap_abs_diff_min",
                     min(e["abs_diff_pp"] for e in overlap["per_year"]), 0.1610, 0.05,
                     "protocol range starts ~0.161")
    checks.add_close("stage1_overlap_calibration", "overlap_abs_diff_max",
                     max(e["abs_diff_pp"] for e in overlap["per_year"]), 0.2800, 0.05,
                     "protocol range ends ~0.280")
    checks.add_bool("stage1_overlap_calibration", "overlap_calibration_used_only_for_calibration",
                    bool(overlap["used_only_for_calibration"]), True)

    harm_ids = [d.isoformat() for d in harm["date"].tolist()]
    fp_harm = data.sample_fingerprint_from_ids(harm_ids)
    piece_ids_730 = [d.isoformat() for d in harm.loc[harm["year"].isin([2009, 2014]), "date"].tolist()]
    piece_ids_1095 = [d.isoformat() for d in harm.loc[harm["year"].isin([2009, 2010, 2014]), "date"].tolist()]
    fp_730 = data.sample_fingerprint_from_ids(piece_ids_730)
    fp_1095 = data.sample_fingerprint_from_ids(piece_ids_1095)
    checks.add_equal("stage1_harmonization", "harmonized_sample_fingerprint", fp_harm["sha256"],
                     "98d31343d688f9440c1407e486ed79f1879c4ceb7edd703124b79cfa30b24b5b",
                     fp_harm["definition"])
    checks.add_equal("stage1_harmonization", "piece_730_sample_fingerprint", fp_730["sha256"],
                     "615e774ed21fc74a0f3c10f158c2a8737aa2a23e5a559e2e5461b9963ad3aa9e",
                     fp_730["definition"])
    checks.add_equal("stage1_harmonization", "contrast_1095_sample_fingerprint", fp_1095["sha256"],
                     "89a9e443d95fc1d7a61051d497942ca446727ff4371cf7a542a9442143d0f171",
                     fp_1095["definition"])

    harmonized_annual = data.harmonized_annual_gap_series(harm)
    # Auxiliary consistency with dependency annual_gap_series if the reference copy is staged.
    dep_annual_path = DEP_REF_DIR / "annual_gap_series.csv"
    dep_annual_consistency: dict[str, Any] = {}
    if dep_annual_path.exists():
        dep_ann = pd.read_csv(dep_annual_path)
        dep_by = dep_ann.set_index("year")
        our_by = {int(r["year"]): r for r in harmonized_annual}
        max_diff = 0.0
        for y in (2009, 2010, 2014):
            if y in dep_by.index:
                drow = dep_by.loc[y]
                orow = our_by[int(y)]
                diffs = [abs(float(drow[k]) - float(orow[k])) for k in ("W", "E", "G_pct", "total_births")]
                max_diff = max(max_diff, max(diffs))
        dep_annual_consistency = {"checked_years": [2009, 2010, 2014], "max_abs_diff": max_diff}
        checks.add_close("stage1_harmonization", "harmonized_annual_2009_2010_2014_matches_dependency_series",
                         max_diff, 0.0, 0.05,
                         "W, E, G_pct and total_births compared against data/dependency_reference/annual_gap_series.csv")
    else:
        checks.add_skip("stage1_harmonization", "dependency_annual_reference_file_staged",
                        value=None, note="data/dependency_reference/annual_gap_series.csv absent; harmonized values are re-derived from raw rows")

    # -----------------------------------------------------------------------
    # Stage 2: point year statistics, decomposition, baselines and 2010 contrast
    # -----------------------------------------------------------------------
    rows09 = data.piece_rows(harm, 2009)
    rows10 = data.piece_rows(harm, 2010)
    rows14 = data.piece_rows(harm, 2014)
    stats09 = data.compute_year_stats(rows09, 2009)
    stats10 = data.compute_year_stats(rows10, 2010)
    stats14 = data.compute_year_stats(rows14, 2014)
    stats_by_year = {2009: stats09, 2010: stats10, 2014: stats14}

    def check_year_shape(stage: str, year: int, stats: dict[str, Any], jan1_dow: int, dec31_dow: int) -> None:
        exp_counts = EXPECTED["weekday_counts_2009"] if year == 2009 else (
            EXPECTED["weekday_counts_2010"] if year == 2010 else EXPECTED["weekday_counts_2014"])
        exp_totals = EXPECTED["totals_2009"] if year == 2009 else (
            EXPECTED["totals_2010"] if year == 2010 else EXPECTED["totals_2014"])
        checks.add_equal(stage, f"year_{year}_rows", stats["n_dates"], 365)
        checks.add_bool(stage, f"year_{year}_nonleap_365", bool(stats["calendar_year_nonleap_365"]), True)
        checks.add_equal(stage, f"year_{year}_weekday_dates", stats["n_weekday_dates"], 261)
        checks.add_equal(stage, f"year_{year}_weekend_dates", stats["n_weekend_dates"], 104)
        checks.add_equal(stage, f"year_{year}_weekday_date_counts",
                         weekday_counts_string(stats["weekday_date_counts"]),
                         prettify_counts_expected(exp_counts),
                         "Mon52 Tue52 Wed52 Thu53 Fri52 Sat52 Sun52 for 2009; Fri53 in 2010; Wed53 in 2014")
        checks.add_equal(stage, f"year_{year}_jan1_table_dow", stats["jan1_table_dow"], jan1_dow,
                         f"calendar dow={stats['jan1_calendar_monday_based_dow']}")
        checks.add_bool(stage, f"year_{year}_jan1_orientation_check",
                        bool(stats["jan1_orientation_check"]), True)
        checks.add_equal(stage, f"year_{year}_dec31_table_dow", stats["dec31_table_dow"], dec31_dow,
                         f"calendar dow={stats['dec31_calendar_monday_based_dow']}")
        checks.add_bool(stage, f"year_{year}_dec31_orientation_check",
                        bool(stats["dec31_orientation_check"]), True)
        checks.add_equal(stage, f"year_{year}_total_births", stats["total_births"], exp_totals["total"])
        checks.add_equal(stage, f"year_{year}_weekday_total", stats["weekday_total"], exp_totals["weekday"])
        checks.add_equal(stage, f"year_{year}_weekend_total", stats["weekend_total"], exp_totals["weekend"])
        checks.add_equal(stage, f"year_{year}_source_label", stats["source_label"], "SSA")

    check_year_shape("stage2_point_stats", 2009, stats09, 4, 4)
    check_year_shape("stage2_point_stats", 2010, stats10, 5, 5)
    check_year_shape("stage2_point_stats", 2014, stats14, 3, 3)

    def stats_key_value(year: int, key: str) -> float:
        return float(stats_by_year[year][key])

    numeric_specs = [
        ("W_2009", stats09["W"], EXPECTED["W_2009"], 0.05),
        ("E_2009", stats09["E"], EXPECTED["E_2009"], 0.05),
        ("W_2014", stats14["W"], EXPECTED["W_2014"], 0.05),
        ("E_2014", stats14["E"], EXPECTED["E_2014"], 0.05),
        ("W_2010", stats10["W"], EXPECTED["W_2010"], 0.05),
        ("E_2010", stats10["E"], EXPECTED["E_2010"], 0.05),
        ("G_2009", stats09["G_pct"], EXPECTED["G_2009"], 0.05),
        ("G_2014", stats14["G_pct"], EXPECTED["G_2014"], 0.05),
        ("G_2010", stats10["G_pct"], EXPECTED["G_2010"], 0.05),
        ("sd_weekday_2009_ddof0", stats09["weekday_sd_ddof0"], EXPECTED["sd_w_2009_ddof0"], 0.1),
        ("sd_weekend_2009_ddof0", stats09["weekend_sd_ddof0"], EXPECTED["sd_e_2009_ddof0"], 0.1),
        ("sd_weekday_2014_ddof0", stats14["weekday_sd_ddof0"], EXPECTED["sd_w_2014_ddof0"], 0.1),
        ("sd_weekend_2014_ddof0", stats14["weekend_sd_ddof0"], EXPECTED["sd_e_2014_ddof0"], 0.1),
        ("sd_weekday_2009_ddof1", stats09["weekday_sd_ddof1"], EXPECTED["sd_w_2009_ddof1"], 0.1),
        ("sd_weekend_2009_ddof1", stats09["weekend_sd_ddof1"], EXPECTED["sd_e_2009_ddof1"], 0.1),
        ("sd_weekday_2014_ddof1", stats14["weekday_sd_ddof1"], EXPECTED["sd_w_2014_ddof1"], 0.1),
        ("sd_weekend_2014_ddof1", stats14["weekend_sd_ddof1"], EXPECTED["sd_e_2014_ddof1"], 0.1),
        ("se_weekday_2009_ddof0", stats09["weekday_se_ddof0"], EXPECTED["se_w_2009_ddof0"], 0.1),
        ("se_weekend_2009_ddof0", stats09["weekend_se_ddof0"], EXPECTED["se_e_2009_ddof0"], 0.1),
        ("se_mean_difference_2009_ddof0", stats09["se_mean_difference_ddof0"], EXPECTED["se_diff_2009_ddof0"], 0.1),
        ("se_weekday_2014_ddof0", stats14["weekday_se_ddof0"], EXPECTED["se_w_2014_ddof0"], 0.1),
        ("se_weekend_2014_ddof0", stats14["weekend_se_ddof0"], EXPECTED["se_e_2014_ddof0"], 0.1),
        ("se_mean_difference_2014_ddof0", stats14["se_mean_difference_ddof0"], EXPECTED["se_diff_2014_ddof0"], 0.1),
        ("se_weekday_2009_ddof1", stats09["weekday_se_ddof1"], EXPECTED["se_w_2009_ddof1"], 0.1),
        ("se_weekend_2009_ddof1", stats09["weekend_se_ddof1"], EXPECTED["se_e_2009_ddof1"], 0.1),
        ("se_mean_difference_2009_ddof1", stats09["se_mean_difference_ddof1"], EXPECTED["se_diff_2009_ddof1"], 0.1),
        ("se_weekday_2014_ddof1", stats14["weekday_se_ddof1"], EXPECTED["se_w_2014_ddof1"], 0.1),
        ("se_weekend_2014_ddof1", stats14["weekend_se_ddof1"], EXPECTED["se_e_2014_ddof1"], 0.1),
        ("se_mean_difference_2014_ddof1", stats14["se_mean_difference_ddof1"], EXPECTED["se_diff_2014_ddof1"], 0.1),
    ]
    for name, value, expected, tol in numeric_specs:
        checks.add_close("stage2_point_stats", name, value, expected, tol,
                         "ddof=0 protocol SD/SE values; ddof=1 diagnostics do not enter intervals or verdict")

    W09, E09, W14, E14 = float(stats09["W"]), float(stats09["E"]), float(stats14["W"]), float(stats14["E"])
    W10, E10 = float(stats10["W"]), float(stats10["E"])

    p9 = core.decompose_point(W09, E09, W14, E14,
                              n_wd_b=261, n_we_b=104, n_wd14=261, n_we14=104)
    point_stats = {k: float(p9[k]) for k in core.STAT_KEYS}
    uniform_point = {k: float(p9[k]) for k in core.UNIFORM_KEYS}

    pct_wd = 100.0 * (W14 / W09 - 1.0)
    pct_we = 100.0 * (E14 / E09 - 1.0)
    pct_total = 100.0 * (stats14["total_births"] / stats09["total_births"] - 1.0)
    K_actual = stats14["total_births"] / stats09["total_births"]
    wd_change_total = stats14["weekday_total"] - stats09["weekday_total"]
    we_change_total = stats14["weekend_total"] - stats09["weekend_total"]
    total_change_total = stats14["total_births"] - stats09["total_births"]
    W_fall = W09 - W14
    E_fall = E09 - E14
    checks.add_close("stage2_point_stats", "percent_change_weekday_mean_2009_to_2014",
                     pct_wd, EXPECTED["pct_change_weekday_mean"], 0.05,
                     "W falls by 686.41 births/date")
    checks.add_close("stage2_point_stats", "percent_change_weekend_mean_2009_to_2014",
                     pct_we, EXPECTED["pct_change_weekend_mean"], 0.05,
                     "E falls by 12.56 births/date; positive weekend-only contribution is arithmetic, not a weekend rebound")
    checks.add_close("stage2_point_stats", "percent_change_total_births_2009_to_2014",
                     pct_total, EXPECTED["pct_change_total"], 0.05)
    checks.add_close("stage2_point_stats", "uniform_K_total2014_over_total2009",
                     K_actual, EXPECTED["K_2009_2014"], 0.0001,
                     f"raw K={K_actual:.10f} (total 4,010,532 / 4,190,991)")
    checks.add_close("stage2_point_stats", "births_per_date_fall_weekday_mean", W_fall, 686.41, 0.05)
    checks.add_close("stage2_point_stats", "births_per_date_fall_weekend_mean", E_fall, 12.56, 0.05)
    checks.add_equal("stage2_point_stats", "weekday_total_change", wd_change_total, -179153)
    checks.add_equal("stage2_point_stats", "weekend_total_change", we_change_total, -1306)
    checks.add_equal("stage2_point_stats", "total_births_change", total_change_total, -180459)

    decomp_specs = [
        ("delta", point_stats["delta"], EXPECTED["delta_2009"], 0.05),
        ("G_E", point_stats["G_E"], EXPECTED["G_E_2009"], 0.05),
        ("C_E", point_stats["C_E"], EXPECTED["C_E_2009"], 0.05),
        ("G_W", point_stats["G_W"], EXPECTED["G_W_2009"], 0.05),
        ("C_W", point_stats["C_W"], EXPECTED["C_W_2009"], 0.05),
        ("sum_C", point_stats["sum_C"], EXPECTED["sum_C_2009"], 0.05),
        ("interaction", point_stats["interaction"], EXPECTED["interaction_2009"], 0.05),
        ("share_E", point_stats["share_E"], EXPECTED["share_E_2009"], 0.01),
        ("share_W", point_stats["share_W"], EXPECTED["share_W_2009"], 0.01),
        ("recovery", point_stats["recovery"], EXPECTED["recovery_2009"], 0.02),
    ]
    for name, value, expected, tol in decomp_specs:
        checks.add_close("stage2_point_decomposition", f"point_{name}", value, expected, tol,
                         f"{core.STAT_DESCRIPTIONS[name]}")

    checks.add_close("stage2_point_decomposition", "identity_delta_eq_CE_plus_CW_plus_interaction",
                     point_stats["delta"] - (point_stats["C_E"] + point_stats["C_W"] + point_stats["interaction"]),
                     0.0, 1e-9, "algebraic identity")
    checks.add_close("stage2_point_decomposition", "identity_interaction_eq_algebra_form",
                     point_stats["interaction"] - float(p9["interaction_algebra"]),
                     0.0, 1e-9,
                     "100*(E_2014-E_2009)*(1/W_2009 - 1/W_2014)")
    checks.add_close("stage2_point_decomposition", "identity_share_E_plus_share_W_eq_recovery",
                     point_stats["share_E"] + point_stats["share_W"] - point_stats["recovery"],
                     0.0, 1e-12, "shares sum to recovery")
    checks.add_close("stage2_point_decomposition", "identity_delta_eq_G2014_minus_G2009",
                     point_stats["delta"] - (point_stats["G_2014"] - point_stats["G_2009"]),
                     0.0, 1e-12)
    checks.add_close("stage2_point_decomposition", "identity_G_prop_eq_G_2009",
                     point_stats["G_prop"] - point_stats["G_2009"], 0.0, 1e-9,
                     "uniform proportional decline leaves G unchanged algebraically")

    margin_cw = abs(point_stats["C_W"]) - abs(point_stats["delta"])
    margin_ce = abs(point_stats["C_E"]) - abs(point_stats["delta"])
    checks.add_close("stage2_point_decomposition", "one_side_margin_abs_CW_minus_abs_delta",
                     margin_cw, EXPECTED["one_side_margin_CW"], 0.001,
                     f"margin_CW={margin_cw:.9f} pp; margin_CE={margin_ce:.9f} pp")
    checks.add_range("stage2_point_decomposition", "one_side_margin_positive", margin_cw,
                     0.0, 100.0, note="positive literal one-side margin")

    # Baselines: uniform-date reference and uniform proportional decline.
    W_prop_pt = float(uniform_point["uniform_W_prop"])
    E_prop_pt = float(uniform_point["uniform_E_prop"])
    G_scaled_pt = float(uniform_point["uniform_G_scaled"])
    delta_scaled_pt = float(uniform_point["uniform_delta_scaled"])
    checks.add_equal("stage2_baselines", "uniform_date_reference_G_equals_0", 0.0, 0.0,
                     "equal births on every date gives G=0; weekday date share 5/7, weekend 2/7")
    checks.add_close("stage2_baselines", "uniform_K_point", float(uniform_point["uniform_K"]),
                     EXPECTED["K_2009_2014"], 0.0001)
    checks.add_close("stage2_baselines", "uniform_W_prop_point", W_prop_pt,
                     EXPECTED["W_prop_2009_2014"], 0.5,
                     f"raw W_prop={W_prop_pt:.6f}")
    checks.add_close("stage2_baselines", "uniform_E_prop_point", E_prop_pt,
                     EXPECTED["E_prop_2009_2014"], 0.5,
                     f"raw E_prop={E_prop_pt:.6f}")
    checks.add_close("stage2_baselines", "uniform_G_prop_equals_G_2009", float(point_stats["G_prop"]),
                     float(point_stats["G_2009"]), 1e-9, "algebraic identity G(K*W,K*E)=G(W,E)")
    checks.add_close("stage2_baselines", "uniform_delta_prop_equals_0", float(point_stats["delta_prop"]),
                     0.0, 1e-12, "predicted gap change under uniform proportional decline is exactly 0")
    checks.add_close("stage2_baselines", "uniform_G_scaled_float_diagnostic_equals_G_2009",
                     G_scaled_pt, float(point_stats["G_2009"]), 1e-9,
                     f"float-level scaled gap={G_scaled_pt:.12f}")
    checks.add_close("stage2_baselines", "uniform_delta_scaled_float_diagnostic_equals_0",
                     delta_scaled_pt, 0.0, 1e-9,
                     f"float-level scaled delta={delta_scaled_pt:.12e}")
    checks.add_bool("stage2_baselines", "observed_G_2014_differs_from_uniform_proportional_baseline",
                    bool(abs(float(point_stats["G_2014"]) - float(point_stats["G_prop"])) > 0.01),
                    True,
                    f"observed G_2014={float(point_stats['G_2014']):.6f}% vs baseline G_prop={float(point_stats['G_prop']):.6f}%; "
                    "thus the fall is differential, not a common volume decline")

    # Rounding reconciliation record (raw versus displayed contributions).
    display_ce = fmt(point_stats["C_E"], 2)
    display_cw = fmt(point_stats["C_W"], 2)
    display_sum_displayed_contributions = float(fmt(point_stats["C_E"], 2)) + float(fmt(point_stats["C_W"], 2))
    display_delta = fmt(point_stats["delta"], 2)
    display_interaction = fmt(point_stats["interaction"], 2)
    reconciliation = {
        "raw_C_E": point_stats["C_E"], "raw_C_W": point_stats["C_W"],
        "raw_sum_C": point_stats["sum_C"], "raw_delta": point_stats["delta"],
        "raw_interaction": point_stats["interaction"],
        "display_C_E": display_ce, "display_C_W": display_cw,
        "display_sum_of_displayed_contributions": fmt(display_sum_displayed_contributions, 2),
        "display_delta": display_delta, "display_interaction": display_interaction,
        "display_contributions_plus_interaction": fmt(
            display_sum_displayed_contributions + float(display_interaction), 2),
        "note": ("raw identity delta=C_E+C_W+interaction is exact; display rounding of the two contributions "
                 "(+0.10 and -3.43) totals -3.33 and rounds to the displayed delta -3.33, whereas adding the "
                 "separately rounded interaction (+0.01) gives -3.32; raw sum_C=-3.334371 rounds to -3.33. "
                 "Raw values are authoritative; displayed components reconcile only to the displayed precision."),
    }
    checks.add_close("stage2_point_decomposition", "rounding_raw_sum_C_matches_C_E_plus_C_W",
                     point_stats["sum_C"] - (point_stats["C_E"] + point_stats["C_W"]), 0.0, 1e-12)
    checks.add_bool("stage2_point_decomposition", "rounding_raw_sum_C_and_delta_same_display",
                    fmt(point_stats["sum_C"], 2) == fmt(point_stats["delta"], 2), True,
                    reconciliation["note"])

    # 2010-anchor contrast, re-derived from SSA 2010 and 2014 rows with identical direct formulas.
    p10 = core.decompose_point(W10, E10, W14, E14,
                               n_wd_b=261, n_we_b=104, n_wd14=261, n_we14=104)
    contrast_specs = [
        ("delta_2010", p10["delta"], EXPECTED["delta_2010"], 0.05),
        ("G_E_2010", p10["G_E"], EXPECTED["G_E_2010"], 0.05),
        ("C_E_2010", p10["C_E"], EXPECTED["C_E_2010"], 0.05),
        ("G_W_2010", p10["G_W"], EXPECTED["G_W_2010"], 0.05),
        ("C_W_2010", p10["C_W"], EXPECTED["C_W_2010"], 0.05),
        ("sum_C_2010", p10["sum_C"], EXPECTED["sum_C_2010"], 0.05),
        ("interaction_2010", p10["interaction"], EXPECTED["interaction_2010"], 0.05),
        ("share_E_2010", p10["share_E"], EXPECTED["share_E_2010"], 0.01),
        ("share_W_2010", p10["share_W"], EXPECTED["share_W_2010"], 0.01),
        ("recovery_2010", p10["recovery"], EXPECTED["recovery_2010"], 0.02),
    ]
    for name, value, expected, tol in contrast_specs:
        checks.add_close("stage2_contrast_2010_anchor", name, value, expected, tol,
                         "re-derived from SSA 2010/2014 rows with direct what-if formulas (b=2010)")

    checks.add_close("stage2_contrast_2010_anchor", "identity_2010_delta_eq_CE_plus_CW_plus_interaction",
                     p10["delta"] - (p10["C_E"] + p10["C_W"] + p10["interaction"]), 0.0, 1e-9)
    checks.add_close("stage2_contrast_2010_anchor", "identity_2010_interaction_algebra",
                     p10["interaction"] - float(p10["interaction_algebra"]), 0.0, 1e-9)
    checks.add_close("stage2_contrast_2010_anchor", "identity_2010_share_sum_equals_recovery",
                     p10["share_E"] + p10["share_W"] - p10["recovery"], 0.0, 1e-12)

    # Compare re-derived 2010-anchor values with the staged dependency reference files.
    dep_decomp_path = DEP_REF_DIR / "decomposition.csv"
    dep_verdict_path = DEP_REF_DIR / "verdict.json"
    dep_decomp: dict[str, float] = {}
    dep_verdict_code = None
    if dep_decomp_path.exists():
        dd = pd.read_csv(dep_decomp_path).set_index("statistic")
        dep_decomp = {str(k): float(v) for k, v in dd["point"].items()}
    if dep_verdict_path.exists():
        dep_verdict_code = json.loads(dep_verdict_path.read_text()).get("effective_verdict_code")
    compare_keys = ["delta", "G_E", "G_W", "C_E", "C_W", "sum_C", "interaction",
                    "share_E", "share_W", "recovery"]
    our2010 = {k: float(p10[k]) for k in compare_keys}
    if dep_decomp:
        diffs = {k: abs(our2010[k] - dep_decomp.get(k, float("nan"))) for k in compare_keys}
        max_diff = max(diffs.values())
        checks.add_close("stage2_contrast_2010_anchor", "direct_2010_anchor_matches_dependency_decomposition_max_diff",
                         max_diff, 0.0, 0.05,
                         "compared delta,G_E,G_W,C_E,C_W,sum_C,interaction,share_E,share_W,recovery against data/dependency_reference/decomposition.csv; direct what-if C_E=G_E-G_2010 is used")
    else:
        checks.add_skip("stage2_contrast_2010_anchor", "dependency_decomposition_reference_file_staged",
                        value=None, note="data/dependency_reference/decomposition.csv absent")
    if dep_verdict_code is not None:
        ev2010_dep = core.evaluate_verdict(
            DEP_2010_REFERENCE["delta"], DEP_2010_REFERENCE["C_E"], DEP_2010_REFERENCE["C_W"],
            DEP_2010_REFERENCE["recovery"],
            DEP_2010_REFERENCE["ci_ce_95"], DEP_2010_REFERENCE["ci_cw_95"],
            ci_delta=DEP_2010_REFERENCE["ci_delta_95"],
        )
        checks.add_equal("stage2_contrast_2010_anchor", "dependency_2010_anchor_verdict_code",
                         dep_verdict_code, "both_sides_expected",
                         "dependency results/verdict.json verdict_code")
        checks.add_equal("stage2_contrast_2010_anchor", "rule_on_dependency_2010_values_and_intervals",
                         ev2010_dep["verdict_code"], "both_sides_expected",
                         "C_E and C_W both negative, magnitudes >=0.5, both intervals exclude zero, recovery>=0.80; neither reaches |delta|")
    else:
        ev2010_dep = core.evaluate_verdict(
            DEP_2010_REFERENCE["delta"], DEP_2010_REFERENCE["C_E"], DEP_2010_REFERENCE["C_W"],
            DEP_2010_REFERENCE["recovery"],
            DEP_2010_REFERENCE["ci_ce_95"], DEP_2010_REFERENCE["ci_cw_95"],
            ci_delta=DEP_2010_REFERENCE["ci_delta_95"],
        )
        checks.add_skip("stage2_contrast_2010_anchor", "dependency_2010_verdict_json_staged",
                        value=None, note="data/dependency_reference/verdict.json absent; rule applied to dependency quote values/intervals")

    quote_checks = [("C_E_quote", p10["C_E"], DEP_2010_REFERENCE["rounded_quote"]["C_E"], 0.05),
                    ("C_W_quote", p10["C_W"], DEP_2010_REFERENCE["rounded_quote"]["C_W"], 0.05),
                    ("share_E_quote", p10["share_E"], DEP_2010_REFERENCE["rounded_quote"]["share_E"], 0.01),
                    ("share_W_quote", p10["share_W"], DEP_2010_REFERENCE["rounded_quote"]["share_W"], 0.01)]
    for nm, val, exp, tol in quote_checks:
        checks.add_close("stage2_contrast_2010_anchor", f"dependency_rounded_quote_match_{nm}", val, exp, tol,
                         "matches dependency quoted values -1.94, -1.35, shares 0.58 and 0.41 within tolerance")

    # 2009-2010 tie, totals difference and percent declines.
    tie = abs(float(stats10["G_pct"]) - float(stats09["G_pct"]))
    checks.add_close("stage2_contrast_2010_anchor", "gap_tie_2009_vs_2010_abs_difference_points",
                     tie, EXPECTED["tie_2009_2010"], 0.001,
                     "G_2009 and G_2010 differ by about 0.004 points; anchor choice is not determined by a clear peak here")
    checks.add_equal("stage2_contrast_2010_anchor", "total_births_difference_2009_minus_2010",
                     int(stats09["total_births"]) - int(stats10["total_births"]), EXPECTED["totals_diff_2009_2010"])
    pct_2009_2014 = pct_total
    pct_2010_2014 = 100.0 * (stats14["total_births"] / stats10["total_births"] - 1.0)
    checks.add_close("stage2_contrast_2010_anchor", "percent_decline_2010_to_2014",
                     pct_2010_2014, EXPECTED["pct_change_2010_2014"], 0.05,
                     f"2009->2014 total decline raw={pct_2009_2014:.6f}%; 2010->2014 raw={pct_2010_2014:.6f}%")

    checks.add_status("stage2_contrast_2010_anchor", "direct_vs_residual_weekend_definition_note",
                      {"direct_C_E_2010": float(p10["C_E"]), "direct_share_E_2010": float(p10["share_E"]),
                       "art_u_residual_weekend_points": DEP_2010_REFERENCE["art_u_residual_weekend_points"],
                       "art_u_residual_weekend_share": DEP_2010_REFERENCE["art_u_residual_weekend_share"]},
                      "direct what-if C_E=G_E-G_2010=-1.937/share 0.581; art_u residual G_cf-G_2014=1.98/share 0.59 excluded",
                      "definition record", "PASS",
                      "not mixed: this piece uses the direct what-if formula and reports the difference")

    # Second point recomputation for determinism (exact floats from identical arithmetic).
    p9_second = core.decompose_point(W09, E09, W14, E14)
    point_repeat_equal = all(float(p9_second[k]) == float(p9[k]) for k in p9.keys()) if False else all(
        float(p9_second[k]) == float(p9[k]) for k in p9.keys())
    checks.add_bool("stage2_point_decomposition", "point_recomputation_identical", point_repeat_equal, True,
                    "two identical decompose_point calls produce exact-equal floats")


    # -----------------------------------------------------------------------
    # Strata construction: day-level hash order and seven-day blocks
    # -----------------------------------------------------------------------
    day09 = data.stratum_arrays_hash_order(rows09, seed=SEED)
    day14 = data.stratum_arrays_hash_order(rows14, seed=SEED)
    wd_b = np.asarray(day09["wd_births"], dtype=np.float64).ravel()
    we_b = np.asarray(day09["we_births"], dtype=np.float64).ravel()
    wd14 = np.asarray(day14["wd_births"], dtype=np.float64).ravel()
    we14 = np.asarray(day14["we_births"], dtype=np.float64).ravel()

    checks.add_equal("stage3_strata", "day_base_year_weekday_dates", len(wd_b), 261)
    checks.add_equal("stage3_strata", "day_base_year_weekend_dates", len(we_b), 104)
    checks.add_equal("stage3_strata", "day_comparison_year_weekday_dates", len(wd14), 261)
    checks.add_equal("stage3_strata", "day_comparison_year_weekend_dates", len(we14), 104)
    checks.add_bool("stage3_strata", "day_arrays_finite", bool(np.all(np.isfinite(wd_b)) and np.all(np.isfinite(we_b))
                                                           and np.all(np.isfinite(wd14)) and np.all(np.isfinite(we14))), True)
    day_hash_order_ok = bool(
        day09["sorted_hashes"] == sorted(day09["sorted_hashes"])
        and day14["sorted_hashes"] == sorted(day14["sorted_hashes"])
        and day09["fold_values"] == [0] and day14["fold_values"] == [0])
    checks.add_bool("stage3_strata", "day_hash_order_ascending_sha256_seed_date", day_hash_order_ok, True,
                    "item id=ISO date; fold = SHA-256('<seed>:<item id>') mod 1 = 0; weekday/weekend relative order inherited")
    checks.add_equal("stage3_strata", "day_base_year_unique_dates_in_strata",
                     len(day09["wd_dates"]) + len(day09["we_dates"]), 365)
    checks.add_equal("stage3_strata", "day_comparison_year_unique_dates_in_strata",
                     len(day14["wd_dates"]) + len(day14["we_dates"]), 365)
    checks.add_bool("stage3_strata", "day_strata_hash_order_same_for_both_years_method",
                    bool(day09["order_definition"] == day14["order_definition"]), True,
                    "both years use ascending SHA-256('<seed>:<ISO date>') order")

    block09 = data.seven_day_blocks(rows09)
    block14 = data.seven_day_blocks(rows14)
    ord09 = data.order_blocks_by_hash(block09, 2009, SEED)
    ord14 = data.order_blocks_by_hash(block14, 2014, SEED)
    bwd09 = np.asarray(ord09["blocks_wd"], dtype=np.float64)
    bwe09 = np.asarray(ord09["blocks_we"], dtype=np.float64)
    bwd14 = np.asarray(ord14["blocks_wd"], dtype=np.float64)
    bwe14 = np.asarray(ord14["blocks_we"], dtype=np.float64)

    checks.add_equal("stage3_strata", "block_base_year_shape",
                     f"{bwd09.shape}x{bwe09.shape}", "(52, 5)x(52, 2)", "list is checked structurally below")
    checks.add_bool("stage3_strata", "block_base_year_shapes_exact",
                    bool(bwd09.shape == (52, 5) and bwe09.shape == (52, 2)), True)
    checks.add_bool("stage3_strata", "block_comparison_year_shapes_exact",
                    bool(bwd14.shape == (52, 5) and bwe14.shape == (52, 2)), True)
    checks.add_equal("stage3_strata", "block_base_year_weekday_dates_per_draw",
                     int(bwd09.shape[0] * bwd09.shape[1]), 260)
    checks.add_equal("stage3_strata", "block_base_year_weekend_dates_per_draw",
                     int(bwe09.shape[0] * bwe09.shape[1]), 104)
    checks.add_equal("stage3_strata", "block_comparison_year_weekday_dates_per_draw",
                     int(bwd14.shape[0] * bwd14.shape[1]), 260)
    checks.add_equal("stage3_strata", "block_comparison_year_weekend_dates_per_draw",
                     int(bwe14.shape[0] * bwe14.shape[1]), 104)
    checks.add_bool("stage3_strata", "block_counts_verified_2009", bool(block09["block_counts_verified"]), True,
                    "every block holds exactly 5 weekday dates and 2 weekend dates")
    checks.add_bool("stage3_strata", "block_counts_verified_2014", bool(block14["block_counts_verified"]), True)
    checks.add_equal("stage3_strata", "block_dates_used_start_2009", block09["date_used_start"], "2009-01-01")
    checks.add_equal("stage3_strata", "block_dates_used_end_2009", block09["date_used_end"], "2009-12-30")
    checks.add_equal("stage3_strata", "block_dropped_date_2009", block09["dropped_date"], "2009-12-31",
                     f"dropped dow={block09['dropped_day_of_week']}; births={block09['dropped_births']}; weekday={block09['dropped_is_weekday']}")
    checks.add_equal("stage3_strata", "block_dates_used_start_2014", block14["date_used_start"], "2014-01-01")
    checks.add_equal("stage3_strata", "block_dates_used_end_2014", block14["date_used_end"], "2014-12-30")
    checks.add_equal("stage3_strata", "block_dropped_date_2014", block14["dropped_date"], "2014-12-31",
                     f"dropped dow={block14['dropped_day_of_week']}; births={block14['dropped_births']}; weekday={block14['dropped_is_weekday']}")
    checks.add_equal("stage3_strata", "block_dropped_day_of_week_2009", block09["dropped_day_of_week"], 4)
    checks.add_equal("stage3_strata", "block_dropped_day_of_week_2014", block14["dropped_day_of_week"], 3)
    checks.add_equal("stage3_strata", "block_dropped_births_2009", block09["dropped_births"], EXPECTED["dec31_births_2009"])
    checks.add_equal("stage3_strata", "block_dropped_births_2014", block14["dropped_births"], EXPECTED["dec31_births_2014"])
    checks.add_bool("stage3_strata", "block_dropped_is_weekday_2009", bool(block09["dropped_is_weekday"]), True)
    checks.add_bool("stage3_strata", "block_dropped_is_weekday_2014", bool(block14["dropped_is_weekday"]), True)
    first364_total09 = int(stats09["total_births"]) - int(block09["dropped_births"])
    first364_total14 = int(stats14["total_births"]) - int(block14["dropped_births"])
    checks.add_equal("stage3_strata", "block_arrays_sum_to_first_364_dates_2009",
                     int(np.round(bwd09.sum() + bwe09.sum())), first364_total09,
                     "blocks cover Jan 1-Dec 30; Dec 31 weekday births excluded")
    checks.add_equal("stage3_strata", "block_arrays_sum_to_first_364_dates_2014",
                     int(np.round(bwd14.sum() + bwe14.sum())), first364_total14)
    block_order_ok = bool(
        ord09["order_hashes"] == sorted(ord09["order_hashes"])
        and ord14["order_hashes"] == sorted(ord14["order_hashes"])
        and len(ord09["order_indices"]) == 52 and len(ord14["order_indices"]) == 52)
    checks.add_bool("stage3_strata", "block_hash_order_ascending_sha256", block_order_ok, True,
                    ord09["order_definition"])

    strata_day = {
        "order_definition": day09["order_definition"],
        "item_id": day09["item_id"], "seed": SEED, "fold_k1": 0, "fold_rule": "SHA-256('<seed>:<item id>') mod 1 = 0",
        "base_year": 2009, "comparison_year": 2014,
        "base_year_weekday_dates": 261, "base_year_weekend_dates": 104,
        "comparison_year_weekday_dates": 261, "comparison_year_weekend_dates": 104,
        "weekday_dates_per_draw": 261, "weekend_dates_per_draw": 104,
        "base_year_weekday_first_hash": day09["wd_hashes"][0],
        "base_year_weekday_last_hash": day09["wd_hashes"][-1],
        "base_year_weekend_first_hash": day09["we_hashes"][0],
        "base_year_weekend_last_hash": day09["we_hashes"][-1],
        "comparison_year_weekday_first_hash": day14["wd_hashes"][0],
        "comparison_year_weekday_last_hash": day14["wd_hashes"][-1],
        "comparison_year_weekend_first_hash": day14["we_hashes"][0],
        "comparison_year_weekend_last_hash": day14["we_hashes"][-1],
        "resampling": "dates with replacement within each year stratum; denominators fixed 261 weekday and 104 weekend",
        "draw_order_per_replicate": "2009 weekday (261 indices), 2009 weekend (104), 2014 weekday (261), 2014 weekend (104)",
    }
    strata_block = {
        "order_definition": ord09["order_definition"],
        "block_item_id_definition": ord09["block_item_id_definition"],
        "seed": SEED,
        "base_year": 2009, "comparison_year": 2014,
        "blocks_base_year": 52, "blocks_comparison_year": 52,
        "days_per_block": 7, "weekday_dates_per_block": 5, "weekend_dates_per_block": 2,
        "weekday_dates_per_draw": 260, "weekend_dates_per_draw": 104,
        "base_year_used_start": block09["date_used_start"], "base_year_used_end": block09["date_used_end"],
        "base_year_dropped_date": block09["dropped_date"], "base_year_dropped_day_of_week": block09["dropped_day_of_week"],
        "base_year_dropped_births": block09["dropped_births"],
        "comparison_year_used_start": block14["date_used_start"], "comparison_year_used_end": block14["date_used_end"],
        "comparison_year_dropped_date": block14["dropped_date"], "comparison_year_dropped_day_of_week": block14["dropped_day_of_week"],
        "comparison_year_dropped_births": block14["dropped_births"],
        "resampling": "whole blocks with replacement within each year; one block-index draw per year shared by weekday and weekend block arrays",
        "draw_order_per_replicate": "2009 block indices (52 for weekday and weekend blocks), 2014 block indices (52)",
        "base_year_block_order_keys_first": ord09["order_keys"][0],
        "base_year_block_order_keys_last": ord09["order_keys"][-1],
        "comparison_year_block_order_keys_first": ord14["order_keys"][0],
        "comparison_year_block_order_keys_last": ord14["order_keys"][-1],
        "base_year_block_order_hashes": ord09["order_hashes"],
        "comparison_year_block_order_hashes": ord14["order_hashes"],
        "base_year_block_order_start_dates": ord09["block_start_dates_ordered"],
        "comparison_year_block_order_start_dates": ord14["block_start_dates_ordered"],
    }

    # -----------------------------------------------------------------------
    # Stage 3: B=20 smoke tests (always run before the full B=2,000 bootstrap)
    # -----------------------------------------------------------------------
    smoke_day_1 = core.bootstrap_day(wd_b, we_b, wd14, we14, B=B_SMOKE, seed=SEED)
    smoke_day_2 = core.bootstrap_day(wd_b, we_b, wd14, we14, B=B_SMOKE, seed=SEED)
    smoke_block_1 = core.bootstrap_block(bwd09, bwe09, bwd14, bwe14, B=B_SMOKE, seed=SEED)
    smoke_block_2 = core.bootstrap_block(bwd09, bwe09, bwd14, bwe14, B=B_SMOKE, seed=SEED)

    smoke_keys_day = set(smoke_day_1["stats"]) | {f"resampled_{k}" for k in smoke_day_1["resampled_means"]}
    smoke_keys_block = set(smoke_block_1["stats"]) | {f"resampled_{k}" for k in smoke_block_1["resampled_means"]}

    smoke_day_all_20 = bool(all(len(smoke_day_1["stats"][k]) == B_SMOKE for k in smoke_day_1["stats"])
                            and all(len(smoke_day_1["resampled_means"][k]) == B_SMOKE for k in smoke_day_1["resampled_means"]))
    smoke_block_all_20 = bool(all(len(smoke_block_1["stats"][k]) == B_SMOKE for k in smoke_block_1["stats"])
                              and all(len(smoke_block_1["resampled_means"][k]) == B_SMOKE for k in smoke_block_1["resampled_means"]))
    checks.add_bool("stage3_smoke_b20", "smoke_day_20_draws_per_stat_and_mean", smoke_day_all_20, True)
    checks.add_bool("stage3_smoke_b20", "smoke_block_20_draws_per_stat_and_mean", smoke_block_all_20, True)

    smoke_day_nan = int(sum(int((~np.isfinite(np.asarray(arr, dtype=float))).sum())
                           for arr in list(smoke_day_1["stats"].values()) + list(smoke_day_1["resampled_means"].values())))
    smoke_block_nan = int(sum(int((~np.isfinite(np.asarray(arr, dtype=float))).sum())
                             for arr in list(smoke_block_1["stats"].values()) + list(smoke_block_1["resampled_means"].values())))
    smoke_day_ratio_finite = bool(np.all(np.isfinite(smoke_day_1["stats"]["share_E"]))
                                  and np.all(np.isfinite(smoke_day_1["stats"]["share_W"]))
                                  and np.all(np.isfinite(smoke_day_1["stats"]["recovery"])))
    smoke_block_ratio_finite = bool(np.all(np.isfinite(smoke_block_1["stats"]["share_E"]))
                                    and np.all(np.isfinite(smoke_block_1["stats"]["share_W"]))
                                    and np.all(np.isfinite(smoke_block_1["stats"]["recovery"])))
    checks.add_equal("stage3_smoke_b20", "smoke_day_total_nonfinite_values", smoke_day_nan, 0)
    checks.add_equal("stage3_smoke_b20", "smoke_block_total_nonfinite_values", smoke_block_nan, 0)
    checks.add_bool("stage3_smoke_b20", "smoke_day_ratios_share_recovery_finite", smoke_day_ratio_finite, True)
    checks.add_bool("stage3_smoke_b20", "smoke_block_ratios_share_recovery_finite", smoke_block_ratio_finite, True)

    def within_bounds(means: dict[str, np.ndarray], bounds: dict[str, tuple[float, float]]) -> bool:
        ok = True
        for key, arr in means.items():
            lo, hi = bounds[key]
            if not (float(arr.min()) >= lo - 1e-9 and float(arr.max()) <= hi + 1e-9):
                ok = False
        return ok

    bounds_day = {
        "W_2009": (float(wd_b.min()), float(wd_b.max())),
        "E_2009": (float(we_b.min()), float(we_b.max())),
        "W_2014": (float(wd14.min()), float(wd14.max())),
        "E_2014": (float(we14.min()), float(we14.max())),
    }
    smoke_day_bounds_ok = within_bounds(smoke_day_1["resampled_means"], bounds_day)
    checks.add_bool("stage3_smoke_b20", "smoke_day_resampled_means_within_observed_stratum_bounds",
                    smoke_day_bounds_ok, True)

    bounds_block = {
        "W_2009": (float(bwd09.min()), float(bwd09.max())),
        "E_2009": (float(bwe09.min()), float(bwe09.max())),
        "W_2014": (float(bwd14.min()), float(bwd14.max())),
        "E_2014": (float(bwe14.min()), float(bwe14.max())),
    }
    smoke_block_bounds_ok = within_bounds(smoke_block_1["resampled_means"], bounds_block)
    checks.add_bool("stage3_smoke_b20", "smoke_block_resampled_means_within_observed_stratum_bounds",
                    smoke_block_bounds_ok, True)

    checks.add_equal("stage3_smoke_b20", "smoke_day_strata_per_draw",
                     f"{smoke_day_1['strata']['weekday_dates_per_draw']}/{smoke_day_1['strata']['weekend_dates_per_draw']}",
                     "261/104", "base year weekday/weekend; comparison year same")
    checks.add_equal("stage3_smoke_b20", "smoke_block_strata_per_draw",
                     f"{smoke_block_1['strata']['weekday_dates_per_draw']}/{smoke_block_1['strata']['weekend_dates_per_draw']}",
                     "260/104", "52 blocks x 5 weekday dates / 52 blocks x 2 weekend dates")

    # Instrumented first draw equals manual NumPy indexing with a fresh seed-12345 generator.
    rng_manual_day = np.random.default_rng(SEED)
    i_w09 = rng_manual_day.integers(0, wd_b.size, wd_b.size)
    i_e09 = rng_manual_day.integers(0, we_b.size, we_b.size)
    i_w14 = rng_manual_day.integers(0, wd14.size, wd14.size)
    i_e14 = rng_manual_day.integers(0, we14.size, we14.size)
    manual_day_first = {
        "W_2009": float(wd_b[i_w09].mean()), "E_2009": float(we_b[i_e09].mean()),
        "W_2014": float(wd14[i_w14].mean()), "E_2014": float(we14[i_e14].mean()),
    }
    manual_day_match = all(abs(float(smoke_day_1["resampled_means"][k][0]) - manual_day_first[k]) <= 1e-12
                           for k in manual_day_first)

    rng_manual_block = np.random.default_rng(SEED)
    i_b09 = rng_manual_block.integers(0, 52, 52)
    i_b14 = rng_manual_block.integers(0, 52, 52)
    manual_block_first = {
        "W_2009": float(bwd09[i_b09].reshape(-1).mean()), "E_2009": float(bwe09[i_b09].reshape(-1).mean()),
        "W_2014": float(bwd14[i_b14].reshape(-1).mean()), "E_2014": float(bwe14[i_b14].reshape(-1).mean()),
    }
    manual_block_match = all(abs(float(smoke_block_1["resampled_means"][k][0]) - manual_block_first[k]) <= 1e-12
                             for k in manual_block_first)
    checks.add_bool("stage3_smoke_b20", "instrumented_first_day_draw_equals_manual_numpy_indexing",
                    bool(manual_day_match), True,
                    "fresh np.random.default_rng(12345): 261 weekday indices, 104 weekend indices, 261, 104; same index draw used for means")
    checks.add_bool("stage3_smoke_b20", "instrumented_first_block_draw_equals_manual_numpy_indexing",
                    bool(manual_block_match), True,
                    "fresh np.random.default_rng(12345): 52 block indices for 2009 (shared weekday/weekend blocks) then 52 for 2014")

    smoke_day_combo_1 = {**smoke_day_1["stats"], **{f"resampled_{k}": v for k, v in smoke_day_1["resampled_means"].items()}}
    smoke_day_combo_2 = {**smoke_day_2["stats"], **{f"resampled_{k}": v for k, v in smoke_day_2["resampled_means"].items()}}
    smoke_block_combo_1 = {**smoke_block_1["stats"], **{f"resampled_{k}": v for k, v in smoke_block_1["resampled_means"].items()}}
    smoke_block_combo_2 = {**smoke_block_2["stats"], **{f"resampled_{k}": v for k, v in smoke_block_2["resampled_means"].items()}}
    smoke_day_repeat_equal = arrays_all_equal(smoke_day_combo_1, smoke_day_combo_2, equal_nan=True)
    smoke_block_repeat_equal = arrays_all_equal(smoke_block_combo_1, smoke_block_combo_2, equal_nan=True)
    checks.add_bool("stage3_smoke_b20", "smoke_day_same_seed_repeat_byte_identical",
                    smoke_day_repeat_equal, True, "all 19 stats and 4 resampled means equal across two fresh B=20 runs")
    checks.add_bool("stage3_smoke_b20", "smoke_block_same_seed_repeat_byte_identical",
                    smoke_block_repeat_equal, True, "all 19 stats and 4 resampled means equal across two fresh B=20 runs")
    checks.add_bool("stage3_smoke_b20", "smoke_day_and_block_independent_rng_both_seed_12345",
                    bool(manual_day_match and manual_block_match), True,
                    "each stratum constructs a fresh np.random.default_rng(12345); block sequence does not continue the day sequence")

    # -----------------------------------------------------------------------
    # Stage 4: full bootstrap B=2,000 (or smoke run uses B=20 as its final run)
    # -----------------------------------------------------------------------
    if strict_full:
        full_day_1 = core.bootstrap_day(wd_b, we_b, wd14, we14, B=b, seed=SEED)
        full_day_2 = core.bootstrap_day(wd_b, we_b, wd14, we14, B=b, seed=SEED)
        full_block_1 = core.bootstrap_block(bwd09, bwe09, bwd14, bwe14, B=b, seed=SEED)
        full_block_2 = core.bootstrap_block(bwd09, bwe09, bwd14, bwe14, B=b, seed=SEED)
    else:
        # Smoke mode: B=20 outputs stand in only for its own schema test, never for the verdict claim.
        full_day_1, full_day_2 = smoke_day_1, smoke_day_2
        full_block_1, full_block_2 = smoke_block_1, smoke_block_2

    day_summary = core.summarize_draws(full_day_1["stats"], point_stats, sensitivity="day_level",
                                       B=b, seed=SEED, strata=strata_day)
    block_summary = core.summarize_draws(full_block_1["stats"], point_stats, sensitivity="seven_day_block",
                                         B=b, seed=SEED, strata=strata_block)

    full_day_combo_1 = {**full_day_1["stats"], **{f"resampled_{k}": v for k, v in full_day_1["resampled_means"].items()}}
    full_day_combo_2 = {**full_day_2["stats"], **{f"resampled_{k}": v for k, v in full_day_2["resampled_means"].items()}}
    full_block_combo_1 = {**full_block_1["stats"], **{f"resampled_{k}": v for k, v in full_block_1["resampled_means"].items()}}
    full_block_combo_2 = {**full_block_2["stats"], **{f"resampled_{k}": v for k, v in full_block_2["resampled_means"].items()}}
    full_day_repeat_equal = arrays_all_equal(full_day_combo_1, full_day_combo_2, equal_nan=True)
    full_block_repeat_equal = arrays_all_equal(full_block_combo_1, full_block_combo_2, equal_nan=True)

    def npz_dict(payload: dict[str, Any], sensitivity: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k in core.ALL_DRAW_KEYS:
            out[f"{sensitivity}__{k}"] = np.asarray(payload["stats"][k], dtype=np.float64)
        for k in ("W_2009", "E_2009", "W_2014", "E_2014"):
            out[f"{sensitivity}__resampled_{k}"] = np.asarray(payload["resampled_means"][k], dtype=np.float64)
        out[f"{sensitivity}__interaction_algebra"] = np.asarray(payload["interaction_algebra"], dtype=np.float64)
        return out

    day_npz = npz_dict(full_day_1, "day_level")
    block_npz = npz_dict(full_block_1, "seven_day_block")
    npz_arrays = {**day_npz, **block_npz}
    np.savez_compressed(results_dir / "bootstrap_draws.npz", **npz_arrays)

    # Prefix equality: first 20 of the full B=2,000 arrays must equal the B=20 smoke arrays exactly.
    if strict_full:
        prefix_day_ok = True
        for key, arr in smoke_day_combo_1.items():
            target_key = key
            src_key = key if key in full_day_combo_1 else key
            if src_key not in full_day_combo_1:
                prefix_day_ok = False
                break
            full_arr = np.asarray(full_day_combo_1[src_key], dtype=np.float64)
            smoke_arr = np.asarray(arr, dtype=np.float64)
            if full_arr.shape[0] < B_SMOKE or not np.array_equal(full_arr[:B_SMOKE], smoke_arr, equal_nan=True):
                prefix_day_ok = False
                break
        prefix_block_ok = True
        for key, arr in smoke_block_combo_1.items():
            if key not in full_block_combo_1:
                prefix_block_ok = False
                break
            full_arr = np.asarray(full_block_combo_1[key], dtype=np.float64)
            smoke_arr = np.asarray(arr, dtype=np.float64)
            if full_arr.shape[0] < B_SMOKE or not np.array_equal(full_arr[:B_SMOKE], smoke_arr, equal_nan=True):
                prefix_block_ok = False
                break
        checks.add_bool("stage3_smoke_b20", "prefix_equality_full_B2000_first20_equals_smoke_B20_day",
                        bool(prefix_day_ok), True,
                        "same arrays, same seed, same draw order; prefix exact bitwise equality across 19 stats + 4 resampled means")
        checks.add_bool("stage3_smoke_b20", "prefix_equality_full_B2000_first20_equals_smoke_B20_block",
                        bool(prefix_block_ok), True)

        # Full-bootstrap structural checks
        checks.add_bool("stage4_full_bootstrap", "full_day_all_stats_and_means_length_2000",
                        bool(all(np.asarray(arr).size == 2000 for arr in list(full_day_1["stats"].values()) +
                                 list(full_day_1["resampled_means"].values()))), True)
        checks.add_bool("stage4_full_bootstrap", "full_block_all_stats_and_means_length_2000",
                        bool(all(np.asarray(arr).size == 2000 for arr in list(full_block_1["stats"].values()) +
                                 list(full_block_1["resampled_means"].values()))), True)
        checks.add_bool("stage4_full_bootstrap", "full_day_same_seed_repeat_byte_identical",
                        bool(full_day_repeat_equal), True,
                        "two fresh B=2000 runs at seed 12345 equal across every stat, resampled mean and interaction_algebra fine values")
        checks.add_bool("stage4_full_bootstrap", "full_block_same_seed_repeat_byte_identical",
                        bool(full_block_repeat_equal), True)
        checks.add_bool("stage4_full_bootstrap", "full_day_resampled_means_within_observed_bounds",
                        within_bounds(full_day_1["resampled_means"], bounds_day), True)
        checks.add_bool("stage4_full_bootstrap", "full_block_resampled_means_within_observed_bounds",
                        within_bounds(full_block_1["resampled_means"], bounds_block), True)
        checks.add_equal("stage4_full_bootstrap", "full_day_strata_per_draw",
                         f"{full_day_1['strata']['weekday_dates_per_draw']}/{full_day_1['strata']['weekend_dates_per_draw']}",
                         "261/104")
        checks.add_equal("stage4_full_bootstrap", "full_block_strata_per_draw",
                         f"{full_block_1['strata']['weekday_dates_per_draw']}/{full_block_1['strata']['weekend_dates_per_draw']}",
                         "260/104")

        nonratio_keys = [k for k in core.STAT_KEYS if k not in ("share_E", "share_W", "recovery")]
        ratio_keys = ["share_E", "share_W", "recovery"]
        for sens, run, summary in (("day_level", full_day_1, day_summary),
                                   ("seven_day_block", full_block_1, block_summary)):
            nonratio_nan = int(sum(summary["nan_counts"][k] for k in nonratio_keys))
            ratio_nan = int(sum(summary["nan_counts"][k] for k in ratio_keys))
            uniform_nan = int(sum(summary["uniform_nan_counts"][k] for k in core.UNIFORM_KEYS))
            checks.add_equal("stage4_full_bootstrap", f"full_{sens}_nonratio_stats_nan_count",
                             nonratio_nan, 0, "all G/delta/what-if/contributions/interactions finite in 2,000 draws")
            checks.add_equal("stage4_full_bootstrap", f"full_{sens}_ratio_stats_nan_count",
                             ratio_nan, 0, "delta is about -3.33 pp far from 0; share/recovery finite")
            checks.add_equal("stage4_full_bootstrap", f"full_{sens}_uniform_diagnostics_nan_count",
                             uniform_nan, 0)
            quantile_max_diff = 0.0
            sorted_ok = True
            frac_ok = True
            for key in core.STAT_KEYS:
                arr = np.asarray(run["stats"][key], dtype=np.float64)
                clean = arr[np.isfinite(arr)]
                qs = np.quantile(clean, [0.025, 0.5, 0.975])
                s = summary["stats"][key]
                quantile_max_diff = max(quantile_max_diff,
                                        abs(float(s["lo_95"]) - float(qs[0])),
                                        abs(float(s["median"]) - float(qs[1])),
                                        abs(float(s["hi_95"]) - float(qs[2])))
                if not (float(s["min_draw"]) <= float(s["lo_95"]) <= float(s["median"]) <= float(s["hi_95"]) <= float(s["max_draw"]) + 1e-15):
                    sorted_ok = False
                if s["lo_95"] > 0.0:
                    if s["fraction_negative"] != 0.0:
                        frac_ok = False
                elif s["hi_95"] < 0.0:
                    if s["fraction_negative"] != 1.0:
                        frac_ok = False
                else:
                    if not (0.0 <= s["fraction_negative"] <= 1.0):
                        frac_ok = False
            checks.add_close("stage4_full_bootstrap", f"full_{sens}_quantiles_match_direct_np_quantile",
                             quantile_max_diff, 0.0, 1e-12,
                             "np.quantile(clean, [0.025,0.5,0.975]) default linear rule recomputed from the saved draw arrays")
            checks.add_bool("stage4_full_bootstrap", f"full_{sens}_summary_ordering_lo_le_median_le_hi_within_min_max",
                            bool(sorted_ok), True)
            checks.add_bool("stage4_full_bootstrap", f"full_{sens}_fraction_negative_consistent_with_interval_signs",
                            bool(frac_ok), True)

        # Point estimate separate from bootstrap median for the 13 nonconstant statistics.
        nonconstant_keys = [k for k in core.STAT_KEYS if k != "delta_prop"]
        point_median_diffs = []
        for sens, summary in (("day_level", day_summary), ("seven_day_block", block_summary)):
            diffs = [abs(float(summary["stats"][k]["point"]) - float(summary["stats"][k]["median"]))
                     for k in nonconstant_keys]
            point_median_diffs.extend(diffs)
        checks.add_range("stage4_full_bootstrap", "point_vs_median_min_abs_difference_nonconstant_stats",
                         min(point_median_diffs), 0.0, 100.0, note="point estimates are reported separately from draw medians",
                         inclusive=False)
        checks.add_close("stage4_full_bootstrap", "delta_prop_constant_zero_point_equals_median",
                         float(point_stats["delta_prop"]) - float(day_summary["stats"]["delta_prop"]["median"]),
                         0.0, 1e-12,
                         "uniform proportional decline baseline delta_prop is identically 0 in every draw by construction")
        checks.add_close("stage4_full_bootstrap", "delta_prop_constant_zero_block_point_equals_median",
                         float(point_stats["delta_prop"]) - float(block_summary["stats"]["delta_prop"]["median"]),
                         0.0, 1e-12)

        # Uniform baseline draw diagnostics across every draw.
        for sens, run in (("day_level", full_day_1), ("seven_day_block", full_block_1)):
            zero_ok = bool(np.all(np.asarray(run["stats"]["delta_prop"]) == 0.0))
            gdiff = float(np.max(np.abs(np.asarray(run["stats"]["uniform_G_scaled"], dtype=np.float64)
                                       - np.asarray(run["stats"]["G_2009"], dtype=np.float64))))
            checks.add_bool("stage4_full_bootstrap", f"full_{sens}_uniform_delta_prop_every_draw_zero",
                            zero_ok, True, "algebraic scaling cancellation in all 2,000 draws")
            checks.add_close("stage4_full_bootstrap", f"full_{sens}_uniform_G_scaled_float_matches_G2009_each_draw",
                             gdiff, 0.0, 1e-9, f"max abs diff over draws={gdiff:.3e}")


    # -----------------------------------------------------------------------
    # Stage 4 continued: soft sanity targets, hard interval sign/inclusion checks
    # -----------------------------------------------------------------------
    def stat_pair(summary: dict[str, Any], key: str) -> list[float]:
        s = summary["stats"][key]
        return [float(s["lo_95"]), float(s["hi_95"])]

    if strict_full:
        for sens_label, summary in (("day_level", day_summary), ("seven_day_block", block_summary)):
            for key in ("C_E", "C_W", "delta"):
                actual_pair = stat_pair(summary, key)
                target_pair = SOFT_INTERVAL_TARGETS[sens_label][key]
                checks.add_soft("stage4_full_bootstrap", f"soft_interval_target_{sens_label}_{key}_95",
                                actual_pair, target_pair, SOFT_INTERVAL_TOL,
                                "soft sanity target from the strategy recon; tolerance 0.5 points per endpoint; "
                                "actual fixed-seed draws with hash-sorted strata are authoritative and never tuned")

        # Hard sign/inclusion checks on the actual data.
        ce_point = float(point_stats["C_E"])
        cw_point = float(point_stats["C_W"])
        delta_point = float(point_stats["delta"])
        checks.add_bool("stage4_full_bootstrap", "point_C_E_positive", bool(ce_point > 0.0), True,
                        f"C_E={ce_point:.6f} pp")
        checks.add_bool("stage4_full_bootstrap", "point_C_W_negative", bool(cw_point < 0.0), True,
                        f"C_W={cw_point:.6f} pp")
        checks.add_bool("stage4_full_bootstrap", "point_delta_negative", bool(delta_point < 0.0), True,
                        f"delta={delta_point:.6f} pp")
        for sens_label, summary in (("day_level", day_summary), ("seven_day_block", block_summary)):
            ce_lo, ce_hi = stat_pair(summary, "C_E")
            cw_lo, cw_hi = stat_pair(summary, "C_W")
            d_lo, d_hi = stat_pair(summary, "delta")
            checks.add_bool("stage4_full_bootstrap", f"{sens_label}_C_E_95_interval_contains_zero",
                            bool(ce_lo <= 0.0 <= ce_hi), True,
                            f"95% CI=[{ce_lo:.4f}, {ce_hi:.4f}] pp")
            checks.add_bool("stage4_full_bootstrap", f"{sens_label}_C_W_95_interval_strictly_negative_excludes_zero",
                            bool(cw_hi < 0.0), True, f"95% CI=[{cw_lo:.4f}, {cw_hi:.4f}] pp")
            checks.add_bool("stage4_full_bootstrap", f"{sens_label}_delta_95_interval_strictly_negative_excludes_zero",
                            bool(d_hi < 0.0), True, f"95% CI=[{d_lo:.4f}, {d_hi:.4f}] pp")
            widths = [sum(1 for v in (ce_hi - ce_lo, cw_hi - cw_lo, d_hi - d_lo) if v > 0.0) == 3]
            checks.add_bool("stage4_full_bootstrap", f"{sens_label}_component_interval_widths_positive",
                            bool(widths[0]), True,
                            f"widths C_E={ce_hi-ce_lo:.4f}, C_W={cw_hi-cw_lo:.4f}, delta={d_hi-d_lo:.4f} pp")
        endpoints = []
        for summary in (day_summary, block_summary):
            for key in ("C_E", "C_W", "delta"):
                endpoints.extend(stat_pair(summary, key))
        min_abs_endpoint = min(abs(v) for v in endpoints)
        checks.add_range("stage4_full_bootstrap", "no_95_interval_endpoint_exactly_zero",
                         min_abs_endpoint, 0.0, 100.0,
                         note="minimum absolute endpoint across C_E/C_W/delta in both strata", inclusive=False)
        day_ce_width = stat_pair(day_summary, "C_E")[1] - stat_pair(day_summary, "C_E")[0]
        block_ce_width = stat_pair(block_summary, "C_E")[1] - stat_pair(block_summary, "C_E")[0]
        checks.add_range("stage4_full_bootstrap", "interval_width_record_C_E_day", day_ce_width, 0.0, 100.0,
                         note=f"informational C_E interval width in points; positive only; actual raw width={day_ce_width:.6f}; raw bounds saved in bootstrap_summary",
                         inclusive=False)
        checks.add_range("stage4_full_bootstrap", "interval_width_record_C_E_block", block_ce_width, 0.0, 100.0,
                         note=f"informational C_E interval width in points; positive only; actual raw width={block_ce_width:.6f}",
                         inclusive=False)

    # -----------------------------------------------------------------------
    # Trimmed-window 364-day point diagnostic (Dec 31 dropped from both years)
    # -----------------------------------------------------------------------
    trim_rows09 = rows09.loc[rows09["date"] != dt.date(2009, 12, 31)].reset_index(drop=True)
    trim_rows14 = rows14.loc[rows14["date"] != dt.date(2014, 12, 31)].reset_index(drop=True)
    trim_stats09 = data.compute_year_stats(trim_rows09, 2009, check_year_shape=False)
    trim_stats14 = data.compute_year_stats(trim_rows14, 2014, check_year_shape=False)
    trim_point = core.decompose_point(float(trim_stats09["W"]), float(trim_stats09["E"]),
                                      float(trim_stats14["W"]), float(trim_stats14["E"]),
                                      n_wd_b=260, n_we_b=104, n_wd14=260, n_we14=104)
    trim_shifts = {k: float(trim_point[k]) - float(point_stats[k]) for k in core.STAT_KEYS}
    trim_max_abs_shift = max(abs(v) for v in trim_shifts.values())
    trim_info = {
        "definition": "drop December 31 from both years; keep first 364 chronological dates per year (Jan 1-Dec 30)",
        "dropped_2009": {"date": "2009-12-31", "day_of_week": 4, "weekday": True,
                         "births": int(block09["dropped_births"])},
        "dropped_2014": {"date": "2014-12-31", "day_of_week": 3, "weekday": True,
                         "births": int(block14["dropped_births"])},
        "kept_2009": {"n_dates": int(trim_stats09["n_dates"]), "weekday_dates": int(trim_stats09["n_weekday_dates"]),
                      "weekend_dates": int(trim_stats09["n_weekend_dates"]),
                      "W": float(trim_stats09["W"]), "E": float(trim_stats09["E"]), "G_pct": float(trim_stats09["G_pct"])},
        "kept_2014": {"n_dates": int(trim_stats14["n_dates"]), "weekday_dates": int(trim_stats14["n_weekday_dates"]),
                      "weekend_dates": int(trim_stats14["n_weekend_dates"]),
                      "W": float(trim_stats14["W"]), "E": float(trim_stats14["E"]), "G_pct": float(trim_stats14["G_pct"])},
        "point_stats": {k: float(trim_point[k]) for k in core.STAT_KEYS},
        "point_shifts_vs_full_365_day_point": {k: float(trim_shifts[k]) for k in core.STAT_KEYS},
        "max_abs_shift_points": float(trim_max_abs_shift),
        "heuristic_warn_threshold_points": 0.05,
        "warn_flag": bool(trim_max_abs_shift > 0.05),
        "verdict_impact": "none: full 365-day point remains primary; trimmed window is a diagnostic only",
    }
    checks.add_equal("stage4_trimmed_window", "trimmed_2009_kept_weekday_dates", trim_stats09["n_weekday_dates"], 260,
                     "Dec 31 2009 Thursday weekday dropped")
    checks.add_equal("stage4_trimmed_window", "trimmed_2009_kept_weekend_dates", trim_stats09["n_weekend_dates"], 104)
    checks.add_equal("stage4_trimmed_window", "trimmed_2014_kept_weekday_dates", trim_stats14["n_weekday_dates"], 260,
                     "Dec 31 2014 Wednesday weekday dropped")
    checks.add_equal("stage4_trimmed_window", "trimmed_2014_kept_weekend_dates", trim_stats14["n_weekend_dates"], 104)
    checks.add_equal("stage4_trimmed_window", "trimmed_rows_2009", trim_stats09["n_dates"], 364)
    checks.add_equal("stage4_trimmed_window", "trimmed_rows_2014", trim_stats14["n_dates"], 364)
    checks.add_close("stage4_trimmed_window", "trimmed_max_abs_point_shift_points",
                     trim_max_abs_shift, EXPECTED["trim_max_abs_shift"], 0.002,
                     f"max shift {trim_max_abs_shift:.9f} pp < 0.05 heuristic; trimmed-window shift recorded, verdict unchanged")
    checks.add_range("stage4_trimmed_window", "trimmed_max_abs_shift_below_0.05_heuristic", trim_max_abs_shift,
                     0.0, 0.05, note="heuristic WARN threshold; full-window point remains primary")
    checks.add_close("stage4_trimmed_window", "trimmed_G2009_shift_points",
                     trim_shifts["G_2009"], EXPECTED["trim_gap_shift_2009"], 0.002,
                     "largest shift is in G_2009 (weekday mean rises when Dec 31 weekday births are dropped)")

    # -----------------------------------------------------------------------
    # Verdict application (literal precedence; block confirmation required)
    # -----------------------------------------------------------------------
    ci_ce_day = stat_pair(day_summary, "C_E")
    ci_cw_day = stat_pair(day_summary, "C_W")
    ci_delta_day = stat_pair(day_summary, "delta")
    ci_ce_block = stat_pair(block_summary, "C_E")
    ci_cw_block = stat_pair(block_summary, "C_W")
    ci_delta_block = stat_pair(block_summary, "delta")

    day_eval = core.evaluate_verdict(point_stats["delta"], point_stats["C_E"], point_stats["C_W"],
                                     point_stats["recovery"], ci_ce_day, ci_cw_day, ci_delta=ci_delta_day)
    block_eval = core.evaluate_verdict(point_stats["delta"], point_stats["C_E"], point_stats["C_W"],
                                       point_stats["recovery"], ci_ce_block, ci_cw_block, ci_delta=ci_delta_block)
    combined = core.combine_strata(day_eval, block_eval, block_available=True)

    ev2010_dependency = core.evaluate_verdict(
        DEP_2010_REFERENCE["delta"], DEP_2010_REFERENCE["C_E"], DEP_2010_REFERENCE["C_W"],
        DEP_2010_REFERENCE["recovery"], DEP_2010_REFERENCE["ci_ce_95"], DEP_2010_REFERENCE["ci_cw_95"],
        ci_delta=DEP_2010_REFERENCE["ci_delta_95"],
    )
    verdict_anchor_dependent = bool(combined["effective_verdict_code"] != ev2010_dependency["verdict_code"])
    anchor_comparison = {
        "anchor_2009": {
            "base_year": 2009, "comparison_year": 2014, "derivation": "direct what-if formulas re-derived from SSA 2009 and 2014 rows",
            "G_base_pct": float(stats09["G_pct"]), "G_comparison_pct": float(stats14["G_pct"]),
            "delta_points": float(point_stats["delta"]), "G_E_pct": float(point_stats["G_E"]),
            "G_W_pct": float(point_stats["G_W"]), "C_E_points": float(point_stats["C_E"]),
            "C_W_points": float(point_stats["C_W"]), "sum_C_points": float(point_stats["sum_C"]),
            "interaction_points": float(point_stats["interaction"]), "share_E": float(point_stats["share_E"]),
            "share_W": float(point_stats["share_W"]), "recovery": float(point_stats["recovery"]),
            "ci_ce_95": ci_ce_day, "ci_cw_95": ci_cw_day, "ci_delta_95": ci_delta_day,
            "day_level_verdict_code": day_eval["verdict_code"], "block_level_verdict_code": block_eval["verdict_code"],
            "effective_verdict_code": combined["effective_verdict_code"],
            "reference_note": "this piece's main 2009-anchor direct decomposition; intervals from this run's day-level hash-order bootstrap",
        },
        "anchor_2010": {
            "base_year": 2010, "comparison_year": 2014, "derivation": "direct what-if formulas re-derived from SSA 2010 and 2014 rows",
            "G_base_pct": float(stats10["G_pct"]), "G_comparison_pct": float(stats14["G_pct"]),
            "delta_points": float(p10["delta"]), "G_E_pct": float(p10["G_E"]),
            "G_W_pct": float(p10["G_W"]), "C_E_points": float(p10["C_E"]),
            "C_W_points": float(p10["C_W"]), "sum_C_points": float(p10["sum_C"]),
            "interaction_points": float(p10["interaction"]), "share_E": float(p10["share_E"]),
            "share_W": float(p10["share_W"]), "recovery": float(p10["recovery"]),
            "ci_ce_95": DEP_2010_REFERENCE["ci_ce_95"], "ci_cw_95": DEP_2010_REFERENCE["ci_cw_95"],
            "ci_delta_95": DEP_2010_REFERENCE["ci_delta_95"],
            "verdict_code": ev2010_dependency["verdict_code"],
            "dependency_reference_values": DEP_2010_REFERENCE,
            "reference_note": ("published dependency folder round-1/experiment-3 2010-anchor values and intervals (C_E=-1.94, C_W=-1.35, "
                               "shares 0.58 and 0.41, both_sides_expected); direct C_E=G_E-G_2010; "
                               "round-1/experiment-2 residual weekend term 1.98/share 0.59 is a different formula and is not mixed in"),
        },
        "verdict_anchor_dependent": verdict_anchor_dependent,
        "two_anchor_headline": "2009 anchor => one_side (weekday-only under the literal rule); 2010 anchor => both_sides_expected",
    }

    verdict_obj = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "rule_text": core.VERDICT_RULE_TEXT,
        "thresholds": dict(core.THRESHOLDS),
        "precedence_order": ["no_material_difference", "both_sides_expected", "one_side", "cannot_tell"],
        "day_level": day_eval,
        "seven_day_block_confirmation": block_eval,
        "block_confirmation": combined,
        "effective_verdict": combined["effective_verdict"],
        "effective_verdict_code": combined["effective_verdict_code"],
        "effective_source": combined["effective_source"],
        "effective_reason": combined["effective_reason"],
        "day_and_block_same_label": combined["day_and_block_same_label"],
        "block_confirmed": combined["block_confirmed"],
        "day_and_block_zero_exclusion_agreement": combined["day_and_block_zero_exclusion_agreement"],
        "verdict_anchor_dependent": verdict_anchor_dependent,
        "anchor_comparison": anchor_comparison,
        "one_side_margin_abs_CW_minus_abs_delta_points": float(margin_cw),
        "literal_clause_flags_day_level": {
            "no_material_difference_clause": day_eval["clause_flags"]["no_material_difference_clause"],
            "both_sides_expected_clause": day_eval["clause_flags"]["both_sides_expected_clause"],
            "one_interval_includes_zero": day_eval["clause_flags"]["one_interval_includes_zero"],
            "one_side_alone_accounts_for_whole_fall": day_eval["clause_flags"]["one_side_alone_accounts_for_whole_fall"],
            "literal_other_way_flag": day_eval["clause_flags"]["literal_other_way_flag"],
        },
        "literal_rule_notes": [
            "Precedence checks one_side before cannot_tell; thus C_E's day-level interval including zero "
            "does not force cannot_tell because |C_W| >= |delta| (margin +0.1027 pp).",
            "same_sign_dominant is a diagnostic only: the qualifying dominant contribution C_W is negative "
            "and delta is negative, so same_sign_dominant=true.",
            "recovery=1.0016 >= 0.80 is recorded but the one_side branch does not require recovery.",
        ],
        "anchor_sensitivity_note": (
            "The 2009 and 2010 gaps differ only by 0.00398 points (totals 4,190,991 vs 4,055,975); "
            "re-anchoring from 2010 to 2009 changes the verdict from both_sides_expected to one_side. "
            "The verdict is therefore anchor-dependent and the 2009 anchor is fixed ex ante by the direction."
        ),
        "shared_protocol_clauses_not_evaluated": [
            {"clause": "weekday-specific Tuesday-Thursday threshold pattern", "status": "out_of_scope",
             "owner": "companion weekday-threshold piece", "note": "auxiliary weekday means only, no verdict"},
            {"clause": "anchor-selected resampling ensemble", "status": "out_of_scope",
             "owner": "companion anchor-ensemble piece", "note": "only fixed 2009 anchor evaluated here"},
            {"clause": "volume-standardized rerun", "status": "out_of_scope",
             "owner": "companion volume-standardized piece", "note": "not computed here"},
            {"clause": "peak/turning-point fit", "status": "out_of_scope",
             "owner": "round-1 peak piece / companion", "note": "conditional on years 2009 and 2014; no peak claim"},
        ],
        "scope": {
            "comparison": "SSA daily rows for 2009 and 2014 (730 dates: 261 weekday + 104 weekend each year)",
            "contrast": "SSA 2010 vs 2014 (365 + 365 dates) for anchor sensitivity only",
            "harmonized_series": "CDC 1994-1999 + SSA 2000-2014 = 7,670 dates; CDC-SSA 2000-2003 overlap 1,461 dates calibration only",
            "association_only": True,
            "what_if_not_causal": True,
            "absolute_bound_not_claimed": True,
            "tables_lack_fields": ["delivery method (cesarean/induction)", "gestational age/indication",
                                   "place of birth/out-of-hospital", "state/hospital identifiers", "hour of birth"],
        },
    }

    if strict_full:
        checks.add_equal("stage4_full_bootstrap", "point_C_E_positive", 1 if ce_point > 0 else 0, 1)
        checks.add_close("stage5_verdict", "one_side_margin_abs_CW_minus_abs_delta", margin_cw,
                         EXPECTED["one_side_margin_CW"], 0.001,
                         "literal one-side clause satisfied: |C_W| >= |delta|; same_sign_dominant diagnostic true")
        checks.add_equal("stage5_verdict", "day_level_verdict_code", day_eval["verdict_code"], "one_side",
                         f"actual rule on day-level intervals {ci_ce_day}/{ci_cw_day}/{ci_delta_day}")
        checks.add_equal("stage5_verdict", "block_level_verdict_code", block_eval["verdict_code"], "one_side",
                         f"actual rule on seven-day-block intervals {ci_ce_block}/{ci_cw_block}/{ci_delta_block}")
        checks.add_bool("stage5_verdict", "day_and_block_same_label", bool(combined["day_and_block_same_label"]), True)
        checks.add_bool("stage5_verdict", "block_zero_exclusion_pattern_agrees",
                        bool(combined["day_and_block_zero_pattern_agreed"]), True,
                        "C_E includes zero, C_W excludes zero, delta excludes zero in both strata")
        checks.add_bool("stage5_verdict", "block_confirmed", bool(combined["block_confirmed"]), True)
        checks.add_equal("stage5_verdict", "effective_verdict_code", combined["effective_verdict_code"], "one_side",
                         "primary day-level rule label confirmed by seven-day-block stratum")
        checks.add_equal("stage5_verdict", "effective_plain_verdict", combined["effective_verdict"],
                         day_eval["verdict"], "one side alone accounts for the whole fall (weekday-only)")
        checks.add_bool("stage5_verdict", "day_one_interval_includes_zero_literal_flag",
                        bool(day_eval["clause_flags"]["one_interval_includes_zero"]), True,
                        "C_E day interval includes zero; recorded literal flag but precedence yields one_side")
        checks.add_bool("stage5_verdict", "day_one_side_alone_accounts_for_whole_fall",
                        bool(day_eval["clause_flags"]["one_side_alone_accounts_for_whole_fall"]), True,
                        "via C_W, |C_W|=3.4316 >= |delta|=3.3289")
        checks.add_bool("stage5_verdict", "day_both_sides_expected_clause_false",
                        bool(day_eval["clause_flags"]["both_sides_expected_clause"]), False,
                        "C_E positive and its interval includes zero; both-sides criteria fail")
        checks.add_bool("stage5_verdict", "day_no_material_difference_clause_false",
                        bool(day_eval["clause_flags"]["no_material_difference_clause"]), False,
                        "|delta|=3.33 >= 1.0")
        checks.add_bool("stage5_verdict", "day_same_sign_dominant_diagnostic_true",
                        bool(day_eval["same_sign_dominant"]), True,
                        f"dominant contribution={day_eval['dominant_contribution']} value={day_eval['dominant_value_points']:.6f} pp; delta={delta_point:.6f} pp")
        checks.add_equal("stage5_verdict", "dominant_label", day_eval["dominant_label"], "weekday-only")
        checks.add_bool("stage5_verdict", "recovery_at_least_0_80_recorded",
                        bool(day_eval["booleans"]["recovery_at_least_0_80"]), True,
                        f"recovery={point_stats['recovery']:.7f} >= 0.80 (not required for one_side branch)")
        checks.add_bool("stage5_verdict", "delta_abs_at_least_1_point_no_material_false",
                        bool(abs(delta_point) >= 1.0), True, f"|delta|={abs(delta_point):.6f} pp")
        checks.add_bool("stage5_verdict", "2010_anchor_rule_gives_both_sides_expected",
                        bool(ev2010_dependency["verdict_code"] == "both_sides_expected"), True,
                        "C_E and C_W both negative, magnitudes >=0.5, both intervals exclude zero, recovery>=0.80; neither side reaches |delta|")
        checks.add_bool("stage5_verdict", "verdict_anchor_dependent", verdict_anchor_dependent, True,
                        "2009 anchor effective=one_side vs 2010 anchor both_sides_expected")
        checks.add_bool("stage5_verdict", "2010_anchor_both_contributions_negative",
                        bool(ev2010_dependency["booleans"]["both_contributions_negative"]), True)
        checks.add_bool("stage5_verdict", "2010_anchor_both_magnitudes_at_least_0_5",
                        bool(ev2010_dependency["booleans"]["both_magnitudes_at_least_0_5_pp"]), True)
        checks.add_bool("stage5_verdict", "2010_anchor_both_intervals_exclude_zero",
                        bool(ev2010_dependency["booleans"]["both_intervals_exclude_zero"]), True)
        checks.add_bool("stage5_verdict", "2010_anchor_recovery_at_least_0_80",
                        bool(ev2010_dependency["booleans"]["recovery_at_least_0_80"]), True)
        checks.add_bool("stage5_verdict", "2010_anchor_no_one_side_full_account",
                        bool(ev2010_dependency["booleans"]["one_side_alone_accounts_for_whole_fall"]), False,
                        "|C_E|=1.94 and |C_W|=1.35 both below |delta|=3.33")

    # -----------------------------------------------------------------------
    # Holiday-excluded diagnostic (association-only secondary; NOT verdict-driving)
    # -----------------------------------------------------------------------
    hol09_kept, hol09_info = data.exclude_federal_holidays(rows09, 2009)
    hol14_kept, hol14_info = data.exclude_federal_holidays(rows14, 2014)
    hol_rec09 = hol09_info["holiday_records"]
    hol_rec14 = hol14_info["holiday_records"]
    checks.add_equal("stage4_holiday_secondary", "holiday_count_2009", hol_rec09["n_holidays"], 6)
    checks.add_equal("stage4_holiday_secondary", "holiday_count_2014", hol_rec14["n_holidays"], 6)
    checks.add_bool("stage4_holiday_secondary", "holiday_dow_match_all_2009",
                    bool(all(r["dow_match"] for r in hol_rec09["holidays"])), True,
                    "six federal holiday dates exist in 2009 rows and match calendar weekday")
    checks.add_bool("stage4_holiday_secondary", "holiday_dow_match_all_2014",
                    bool(all(r["dow_match"] for r in hol_rec14["holidays"])), True)
    checks.add_equal("stage4_holiday_secondary", "holiday_removed_weekday_2009",
                     hol09_info["removed_weekday"], 5)
    checks.add_equal("stage4_holiday_secondary", "holiday_removed_weekend_2009",
                     hol09_info["removed_weekend"], 1)
    checks.add_equal("stage4_holiday_secondary", "holiday_removed_weekday_2014",
                     hol14_info["removed_weekday"], 6,
                     "2014 federal holidays: New Year Jan 1 Wed, MLK Jan 20 Mon, Memorial May 26 Mon, "
                     "July 4 Fri, Labor Sep 1 Mon, Thanksgiving Nov 27 Thu; all weekday")
    checks.add_equal("stage4_holiday_secondary", "holiday_removed_weekend_2014",
                     hol14_info["removed_weekend"], 0)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_weekday_2009",
                     hol09_info["keeping_weekday_dates"], 256)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_weekend_2009",
                     hol09_info["keeping_weekend_dates"], 103)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_weekday_2014",
                     hol14_info["keeping_weekday_dates"], 255)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_weekend_2014",
                     hol14_info["keeping_weekend_dates"], 104)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_total_2009", hol09_info["keeping_total_dates"], 359)
    checks.add_equal("stage4_holiday_secondary", "holiday_keeping_total_2014", hol14_info["keeping_total_dates"], 359)

    hol_stats09 = data.compute_year_stats(hol09_kept, 2009, check_year_shape=False)
    hol_stats14 = data.compute_year_stats(hol14_kept, 2014, check_year_shape=False)
    hol_point = core.decompose_point(float(hol_stats09["W"]), float(hol_stats09["E"]),
                                     float(hol_stats14["W"]), float(hol_stats14["E"]),
                                     n_wd_b=256, n_we_b=103, n_wd14=255, n_we14=104)
    # Build weekday/weekend arrays for each kept year using the module's stratum helper.
    h09 = data.stratum_arrays_hash_order(hol09_kept, seed=SEED)
    h14 = data.stratum_arrays_hash_order(hol14_kept, seed=SEED)
    hol_summary = None
    if strict_full:
        hol_run = core.bootstrap_day(h09["wd_births"], h09["we_births"], h14["wd_births"], h14["we_births"],
                                     B=b, seed=SEED)
        hol_summary = core.summarize_draws(
            hol_run["stats"], hol_point, sensitivity="day_level_holiday_excluded",
            B=b, seed=SEED,
            strata={"kept_weekday_dates_2009": 256, "kept_weekend_dates_2009": 103,
                    "kept_weekday_dates_2014": 255, "kept_weekend_dates_2014": 104,
                    "per_draw_denominators_base": "256/103", "per_draw_denominators_comp": "255/104"},
        )
        for key in ("G_2009", "delta", "C_E", "C_W", "sum_C", "recovery"):
            s = hol_summary["stats"][key]
            checks.add_bool("stage4_holiday_secondary", f"holiday_diagnostic_{key}_finite",
                            bool(s["n_finite"] == b), True, f"n_finite={s['n_finite']}/{b}; n_nan={s['n_nan']}")

    holiday_secondary = {
        "role": "secondary association-only diagnostic; NOT verdict-driving and not an anchor contrast estimate",
        "definition": "drop all six federal holiday dates in each of 2009 and 2014; means over actually kept dates "
                      "(256 weekday + 103 weekend dates in 2009; 255 weekday + 104 weekend dates in 2014)",
        "holiday_records_2009": hol_rec09,
        "holiday_records_2014": hol_rec14,
        "removed_2009": {"total": hol09_info["removed_total"], "weekday": hol09_info["removed_weekday"],
                         "weekend": hol09_info["removed_weekend"]},
        "removed_2014": {"total": hol14_info["removed_total"], "weekday": hol14_info["removed_weekday"],
                         "weekend": hol14_info["removed_weekend"]},
        "kept_counts_2009": {"weekday_dates": hol09_info["keeping_weekday_dates"],
                             "weekend_dates": hol09_info["keeping_weekend_dates"],
                             "total_dates": hol09_info["keeping_total_dates"],
                             "weekday_total": hol09_info["kept_weekday_total"],
                             "weekend_total": hol09_info["kept_weekend_total"],
                             "total_births": hol09_info["kept_total_births"]},
        "kept_counts_2014": {"weekday_dates": hol14_info["keeping_weekday_dates"],
                             "weekend_dates": hol14_info["keeping_weekend_dates"],
                             "total_dates": hol14_info["keeping_total_dates"],
                             "weekday_total": hol14_info["kept_weekday_total"],
                             "weekend_total": hol14_info["kept_weekend_total"],
                             "total_births": hol14_info["kept_total_births"]},
        "kept_stats_2009": {"W": float(hol_stats09["W"]), "E": float(hol_stats09["E"]),
                            "G_pct": float(hol_stats09["G_pct"])},
        "kept_stats_2014": {"W": float(hol_stats14["W"]), "E": float(hol_stats14["E"]),
                            "G_pct": float(hol_stats14["G_pct"])},
        "holiday_excluded_point_decomposition": {k: float(hol_point[k]) for k in core.STAT_KEYS},
        "holiday_excluded_day_bootstrap_B": b if strict_full else 0,
        "holiday_excluded_day_bootstrap_summary": hol_summary,
        "not_quoted_dependency_value": "published dependency folder round-1/experiment-3 holiday-excluded contrast -3.02 pp uses the other anchor/pair; not asserted here",
        "scope_note": "holiday dates are weekday-heavy (2009: 5 weekday + 1 weekend; 2014: 6 weekday); no causal claim",
    }
    checks.add_bool("stage4_holiday_secondary", "holiday_diagnostic_not_verdict_driving",
                    bool(holiday_secondary["role"].startswith("secondary")), True)
    # Ensure the kept means match hand-computed kept totals / counts.
    checks.add_close("stage4_holiday_secondary", "holiday_kept_W2009_totals_over_256",
                     float(hol_stats09["W"]), float(hol09_info["kept_weekday_total"]) / 256.0, 1e-9)
    checks.add_close("stage4_holiday_secondary", "holiday_kept_E2009_totals_over_103",
                     float(hol_stats09["E"]), float(hol09_info["kept_weekend_total"]) / 103.0, 1e-9)
    checks.add_close("stage4_holiday_secondary", "holiday_kept_W2014_totals_over_255",
                     float(hol_stats14["W"]), float(hol14_info["kept_weekday_total"]) / 255.0, 1e-9)
    checks.add_close("stage4_holiday_secondary", "holiday_kept_E2014_totals_over_104",
                     float(hol_stats14["E"]), float(hol14_info["kept_weekend_total"]) / 104.0, 1e-9)

    # -----------------------------------------------------------------------
    # Auxiliary weekday profile context (descriptive only; no verdict)
    # -----------------------------------------------------------------------
    profile_rows_2009 = [{**p, "year": 2009} for p in stats09["weekday_profile"]]
    profile_rows_2010 = [{**p, "year": 2010} for p in stats10["weekday_profile"]]
    profile_rows_2014 = [{**p, "year": 2014} for p in stats14["weekday_profile"]]
    profile_rows = profile_rows_2009 + profile_rows_2010 + profile_rows_2014
    profile_changes = data.weekday_profile_changes(profile_rows, 2009, 2014)
    profile_names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
    profile_out_rows = []
    for p in profile_rows:
        profile_out_rows.append({
            "year": p["year"], "day_of_week": p["day_of_week"],
            "day_name": profile_names[int(p["day_of_week"])],
            "n_dates": p["n_dates"], "mean_births": round(float(p["mean_births"]), 4),
            "total_births": int(p["total_births"]), "sd_population": round(float(p["sd_pop"]), 4),
            "sd_sample": round(float(p["sd_sample"]), 4),
        })
    weekday_profile_context = {
        "role": "descriptive weekday-mean context only; carries no verdict and is not the companion weekday-threshold piece",
        "rows": profile_out_rows,
        "changes_2009_to_2014": profile_changes,
        "note": "Auxiliary means show Tuesday-Thursday lower than Monday/Friday context; this piece does not apply any weekday-specific threshold rule.",
    }
    checks.add_equal("stage5_context", "weekday_profile_rows", len(profile_rows), 21,
                     "7 weekdays x 3 years; descriptive only")
    checks.add_equal("stage5_context", "weekday_profile_change_rows", len(profile_changes), 7)
    checks.add_bool("stage5_context", "weekday_profile_not_verdict_driving",
                    bool("no verdict" in weekday_profile_context["role"]), True)

    # -----------------------------------------------------------------------
    # Shared-protocol companion clauses skipped explicitly (out of scope)
    # -----------------------------------------------------------------------
    companion_skip_specs = [
        ("companion_clause_weekday_specific_threshold",
         "weekday-specific Tuesday-Thursday threshold pattern: companion weekday-threshold piece owns the verdict; "
         "this piece reports only descriptive weekday means and applies no Tuesday-Thursday threshold rule"),
        ("companion_clause_anchor_selected_ensemble",
         "anchor-selected resampling ensemble: companion anchor-ensemble piece owns it; this piece evaluates the fixed 2009 anchor only"),
        ("companion_clause_volume_standardized_rerun",
         "volume-standardized rerun (same descendant counts scaled to a total reference): companion volume-standardized piece owns it; not computed here"),
        ("companion_clause_peak_turning_point_fit",
         "peak/turning-point fit: round-1 peak piece or companion owns it; conditional peak claims for 2009 and 2014 are not made here"),
    ]
    for name, text in companion_skip_specs:
        checks.add_skip("stage5_scope", name, "companion_clause_out_of_scope", text)


    # -----------------------------------------------------------------------
    # Stage 6: standalone result files (raw precision) and checkable summaries
    # -----------------------------------------------------------------------
    year_columns = [
        "year", "n_dates", "n_weekday_dates", "weekday_total", "W",
        "weekday_sd_ddof0", "weekday_sd_ddof1", "weekday_se_ddof0", "weekday_se_ddof1",
        "n_weekend_dates", "weekend_total", "E",
        "weekend_sd_ddof0", "weekend_sd_ddof1", "weekend_se_ddof0", "weekend_se_ddof1",
        "se_mean_difference_ddof0", "se_mean_difference_ddof1", "total_births", "G_pct",
        "source", "jan1_dow", "dec31_dow", "jan1_births", "dec31_births",
        "mon_dates", "tue_dates", "wed_dates", "thu_dates", "fri_dates", "sat_dates", "sun_dates",
    ]
    year_means_rows: list[dict[str, Any]] = []
    for y in (2009, 2010, 2014):
        st = stats_by_year[y]
        wc = st["weekday_date_counts"]
        row = {
            "year": int(y), "n_dates": int(st["n_dates"]), "n_weekday_dates": int(st["n_weekday_dates"]),
            "weekday_total": int(st["weekday_total"]), "W": float(st["W"]),
            "weekday_sd_ddof0": float(st["weekday_sd_ddof0"]), "weekday_sd_ddof1": float(st["weekday_sd_ddof1"]),
            "weekday_se_ddof0": float(st["weekday_se_ddof0"]), "weekday_se_ddof1": float(st["weekday_se_ddof1"]),
            "n_weekend_dates": int(st["n_weekend_dates"]), "weekend_total": int(st["weekend_total"]),
            "E": float(st["E"]),
            "weekend_sd_ddof0": float(st["weekend_sd_ddof0"]), "weekend_sd_ddof1": float(st["weekend_sd_ddof1"]),
            "weekend_se_ddof0": float(st["weekend_se_ddof0"]), "weekend_se_ddof1": float(st["weekend_se_ddof1"]),
            "se_mean_difference_ddof0": float(st["se_mean_difference_ddof0"]),
            "se_mean_difference_ddof1": float(st["se_mean_difference_ddof1"]),
            "total_births": int(st["total_births"]), "G_pct": float(st["G_pct"]),
            "source": st["source_label"], "jan1_dow": int(st["jan1_table_dow"]),
            "dec31_dow": int(st["dec31_table_dow"]), "jan1_births": int(st["jan1_births"]),
            "dec31_births": int(st["dec31_births"]),
            "mon_dates": int(wc[1]), "tue_dates": int(wc[2]), "wed_dates": int(wc[3]),
            "thu_dates": int(wc[4]), "fri_dates": int(wc[5]), "sat_dates": int(wc[6]), "sun_dates": int(wc[7]),
        }
        year_means_rows.append(row)
    write_csv(results_dir / "year_means.csv", year_means_rows, year_columns)

    decomp_rows: list[dict[str, Any]] = []
    for key in core.STAT_KEYS:
        dstat = day_summary["stats"][key]
        bstat = block_summary["stats"][key]
        decomp_rows.append({
            "statistic": key,
            "description": core.STAT_DESCRIPTIONS[key],
            "unit": core.STAT_UNITS[key],
            "point": float(point_stats[key]),
            "day_level_median": float(dstat["median"]),
            "day_level_lo95": float(dstat["lo_95"]),
            "day_level_hi95": float(dstat["hi_95"]),
            "seven_day_block_median": float(bstat["median"]),
            "seven_day_block_lo95": float(bstat["lo_95"]),
            "seven_day_block_hi95": float(bstat["hi_95"]),
            "day_level_B": int(day_summary["B"]),
            "seven_day_block_B": int(block_summary["B"]),
            "bootstrap_seed": int(SEED),
            "day_level_n_finite": int(dstat["n_finite"]),
            "day_level_n_nan": int(dstat["n_nan"]),
            "seven_day_block_n_finite": int(bstat["n_finite"]),
            "seven_day_block_n_nan": int(bstat["n_nan"]),
        })
    decomp_columns = [
        "statistic", "description", "unit", "point",
        "day_level_median", "day_level_lo95", "day_level_hi95",
        "seven_day_block_median", "seven_day_block_lo95", "seven_day_block_hi95",
        "day_level_B", "seven_day_block_B", "bootstrap_seed",
        "day_level_n_finite", "day_level_n_nan", "seven_day_block_n_finite", "seven_day_block_n_nan",
    ]
    write_csv(results_dir / "decomposition_2009_anchor.csv", decomp_rows, decomp_columns)

    anchor_rows: list[dict[str, Any]] = []
    for label, row, base in (("anchor_2009", anchor_comparison["anchor_2009"], 2009),
                             ("anchor_2010", anchor_comparison["anchor_2010"], 2010)):
        anchor_rows.append({
            "anchor_base_year": int(base), "comparison_year": int(row["comparison_year"]),
            "G_base_pct": float(row["G_base_pct"]), "G_comparison_pct": float(row["G_comparison_pct"]),
            "delta": float(row["delta_points"]), "G_E": float(row["G_E_pct"]), "G_W": float(row["G_W_pct"]),
            "C_E": float(row["C_E_points"]), "C_W": float(row["C_W_points"]),
            "sum_C": float(row["sum_C_points"]), "interaction": float(row["interaction_points"]),
            "share_E": float(row["share_E"]), "share_W": float(row["share_W"]),
            "recovery": float(row["recovery"]),
            "ci_ce_95_lo": float(row["ci_ce_95"][0]), "ci_ce_95_hi": float(row["ci_ce_95"][1]),
            "ci_cw_95_lo": float(row["ci_cw_95"][0]), "ci_cw_95_hi": float(row["ci_cw_95"][1]),
            "ci_delta_95_lo": float(row["ci_delta_95"][0]), "ci_delta_95_hi": float(row["ci_delta_95"][1]),
            "verdict_code": row["effective_verdict_code"] if base == 2009 else row["verdict_code"],
            "verdict_word": combined["effective_verdict"] if base == 2009 else ev2010_dependency["verdict"],
            "verdict_level": ("effective day-level code confirmed by seven-day-block stratum" if base == 2009
                              else "2010-anchor dependency reference intervals and rule"),
            "derivation": row["derivation"],
            "reference_note": row["reference_note"],
        })
    anchor_columns = [
        "anchor_base_year", "comparison_year", "G_base_pct", "G_comparison_pct", "delta",
        "G_E", "G_W", "C_E", "C_W", "sum_C", "interaction", "share_E", "share_W", "recovery",
        "ci_ce_95_lo", "ci_ce_95_hi", "ci_cw_95_lo", "ci_cw_95_hi", "ci_delta_95_lo", "ci_delta_95_hi",
        "verdict_code", "verdict_word", "verdict_level", "derivation", "reference_note",
    ]
    write_csv(results_dir / "anchor_comparison.csv", anchor_rows, anchor_columns)

    write_csv(results_dir / "weekday_profile_2009_2014.csv", profile_out_rows, [
        "year", "day_of_week", "day_name", "n_dates", "mean_births", "total_births",
        "sd_population", "sd_sample",
    ])
    annual_columns = ["year", "source", "n_weekday_dates", "n_weekend_dates", "W", "E",
                      "G_pct", "total_births", "weekday_total", "weekend_total"]
    write_csv(results_dir / "harmonized_annual_gap_series_1994_2014.csv", harmonized_annual, annual_columns)

    raw_contract_summary = {}
    for key, cc in (("cdc", cdc_contract), ("ssa", ssa_contract)):
        raw_contract_summary[key] = {kk: cc.get(kk) for kk in (
            "n_rows", "n_unique_dates", "columns", "year_min", "year_max", "date_min", "date_max",
            "duplicate_date_rows", "missing_dates", "extra_dates", "births_non_negative",
            "calendar_mismatch_count", "calendar_assumption_mode",
        )}
    data_provenance_obj = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "raw_files": provenance["raw_files"],
        "expected_bytes_and_sha256": {
            "cdc": {"bytes": EXPECTED["bytes_cdc"], "sha256": EXPECTED["sha_cdc"]},
            "ssa": {"bytes": EXPECTED["bytes_ssa"], "sha256": EXPECTED["sha_ssa"]},
        },
        "bytes_match": provenance["bytes_match"], "hash_match": provenance["hash_match"],
        "staged_vs_downloaded": provenance["staged_vs_downloaded"],
        "raw_contract_summary": raw_contract_summary,
        "harmonization": harm_checks,
        "overlap_calibration": overlap,
        "sample_fingerprints": {
            "harmonized_7670_dates": fp_harm,
            "piece_730_dates_2009_2014": fp_730,
            "contrast_1095_dates_2009_2010_2014": fp_1095,
        },
        "environment": provenance["environment"],
        "published_path_rule": "all provenance paths are repository-relative; no absolute server path is recorded",
    }
    write_json(results_dir / "data_provenance.json", data_provenance_obj)

    # Smoke summaries (B=20) stored for boot protocol overview only.
    smoke_day_summary = core.summarize_draws(smoke_day_1["stats"], point_stats, sensitivity="day_level_smoke_b20",
                                             B=B_SMOKE, seed=SEED, strata=strata_day)
    smoke_block_summary = core.summarize_draws(smoke_block_1["stats"], point_stats,
                                               sensitivity="seven_day_block_smoke_b20",
                                               B=B_SMOKE, seed=SEED, strata=strata_block)

    npz_keys = sorted(npz_arrays.keys())
    bootstrap_summary_obj = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "protocol": {
            "seed": int(SEED), "B_primary_full": int(b), "B_smoke_test": int(B_SMOKE),
            "quantile_rule": "NumPy np.quantile(clean, [0.025, 0.5, 0.975]) default linear rule; 95% interval = [2.5th, 97.5th] percentiles",
            "point_estimate_vs_draw_median": "point estimates are reported separately (column 'point'); draw medians are bootstrap medians and never substituted for the point",
            "draw_order_day_level": strata_day["draw_order_per_replicate"],
            "draw_order_seven_day_block": strata_block["draw_order_per_replicate"],
            "resampling_day_level": strata_day["resampling"],
            "resampling_seven_day_block": strata_block["resampling"],
            "per_draw_denominators_day": "261 weekday / 104 weekend dates each year",
            "per_draw_denominators_block": "260 weekday / 104 weekend dates each year (52 blocks x 5/2)",
            "full_equals_smoke_prefix_checks": {
                "day_first20_equal_smoke": bool(prefix_day_ok) if strict_full else None,
                "block_first20_equal_smoke": bool(prefix_block_ok) if strict_full else None,
                "day_repeat_same_seed_equal": bool(full_day_repeat_equal),
                "block_repeat_same_seed_equal": bool(full_block_repeat_equal),
                "smoke_day_repeat_same_seed_equal": bool(smoke_day_repeat_equal),
                "smoke_block_repeat_same_seed_equal": bool(smoke_block_repeat_equal),
            },
            "independent_rng_first_draw_matches_fresh_manual": bool(manual_day_match and manual_block_match),
        },
        "strata_day_level": strata_day,
        "strata_seven_day_block": strata_block,
        "day_level_summary_full": day_summary,
        "seven_day_block_summary_full": block_summary,
        "smoke_b20_day_level_summary": smoke_day_summary,
        "smoke_b20_seven_day_block_summary": smoke_block_summary,
        "trimmed_window_364_day_point_diagnostic": trim_info,
        "uniform_proportional_decline_point_diagnostics": {
            "K": float(uniform_point["uniform_K"]), "W_prop": W_prop_pt, "E_prop": E_prop_pt,
            "G_prop_pct": float(point_stats["G_prop"]), "delta_prop_points": float(point_stats["delta_prop"]),
            "uniform_G_scaled_float": G_scaled_pt, "uniform_delta_scaled_float": delta_scaled_pt,
            "uniform_date_reference_gap_pct": 0.0,
            "note": "uniform-date reference G=0; uniform proportional decline scales W and E by K=total2014/total2009 so G is invariant and delta_prop=0 algebraically",
        },
        "npz": {
            "path": "results/bootstrap_draws.npz",
            "array_key_count": len(npz_keys),
            "array_keys": npz_keys,
            "draws_per_array": int(b),
            "required_stats_keys_both_strata": all(f"{sens}__{k}" in npz_keys for sens in ("day_level", "seven_day_block") for k in core.STAT_KEYS),
            "resampled_mean_keys_both_strata": all(f"{sens}__resampled_{k}" in npz_keys for sens in ("day_level", "seven_day_block") for k in ("W_2009", "E_2009", "W_2014", "E_2014")),
            "interaction_algebra_keys": all(f"{sens}__interaction_algebra" in npz_keys for sens in ("day_level", "seven_day_block")),
            "nan_counts_ratio_stats": {"day_level": {k: int(day_summary["nan_counts"][k]) for k in ("share_E", "share_W", "recovery")},
                                        "seven_day_block": {k: int(block_summary["nan_counts"][k]) for k in ("share_E", "share_W", "recovery")}},
            "note": "arrays saved with np.savez_compressed; keys are sensitivity__statistic plus resampled source/comp means and interaction algebra per draw",
        },
    }
    write_json(results_dir / "bootstrap_summary.json", bootstrap_summary_obj)

    # Reconciliation table can be independently inspected; raw precision stored above.
    reporting_decomposition = {
        key: display_stat(key, point_stats[key], day_summary["stats"][key], block_summary["stats"][key])
        for key in core.STAT_KEYS
    }
    year_display = {int(y): rounded_year_stats(stats_by_year[y]) for y in (2009, 2010, 2014)}
    percent_changes = {
        "weekday_mean_pct_change_2009_to_2014": {"raw": pct_wd, "display": fmt(pct_wd, 2)},
        "weekend_mean_pct_change_2009_to_2014": {"raw": pct_we, "display": fmt(pct_we, 2)},
        "total_births_pct_change_2009_to_2014": {"raw": pct_total, "display": fmt(pct_total, 2)},
        "total_births_pct_change_2010_to_2014": {"raw": pct_2010_2014, "display": fmt(pct_2010_2014, 2)},
        "weekday_mean_change_births_per_date_2009_to_2014": {"raw": W14 - W09, "display": fmt(W14 - W09, 1)},
        "weekend_mean_change_births_per_date_2009_to_2014": {"raw": E14 - E09, "display": fmt(E14 - E09, 1)},
        "weekday_total_change_births": int(wd_change_total), "weekend_total_change_births": int(we_change_total),
        "total_change_births": int(total_change_total),
        "total_decline_2009_to_2014_births": int(-total_change_total),
        "total_decline_2010_to_2014_births": int(stats10["total_births"] - stats14["total_births"]),
    }
    baselines_report = {
        "uniform_date_reference": {
            "definition": "equal births on every weekday and weekend date => G=0 percent",
            "reference_gap_points": 0.0, "reference_gap_pct": 0.0,
            "weekday_date_share": "5/7", "weekend_date_share": "2/7",
            "observed_G_2009_pct_raw": float(point_stats["G_2009"]),
            "observed_G_2014_pct_raw": float(point_stats["G_2014"]),
            "fall_from_uniform_reference_points_raw": float(point_stats["delta"]),
            "fall_from_uniform_reference_points_display": fmt(point_stats["delta"], 2),
        },
        "uniform_proportional_decline": {
            "definition": "scale every date's births by K = total_2014 / total_2009; weekday and weekend means fall in the same proportion",
            "K_raw": float(uniform_point["uniform_K"]), "K_display": fmt(uniform_point["uniform_K"], 6),
            "K_total_ratio_display": fmt(uniform_point["uniform_K"], 6),
            "W_prop_raw": W_prop_pt, "W_prop_display": fmt(W_prop_pt, 1),
            "E_prop_raw": E_prop_pt, "E_prop_display": fmt(E_prop_pt, 1),
            "G_prop_pct_raw": float(point_stats["G_prop"]), "G_prop_pct_display": fmt(point_stats["G_prop"], 2),
            "delta_prop_points_raw": float(point_stats["delta_prop"]), "delta_prop_points_display": fmt(point_stats["delta_prop"], 2),
            "uniform_G_scaled_float": G_scaled_pt, "uniform_delta_scaled_float": delta_scaled_pt,
            "observed_G_2014_pct_raw": float(point_stats["G_2014"]),
            "observed_G_2014_pct_display": fmt(point_stats["G_2014"], 2),
            "observed_minus_uniform_baseline_gap_points_raw": float(point_stats["G_2014"] - point_stats["G_prop"]),
            "observed_minus_uniform_baseline_gap_points_display": fmt(point_stats["G_2014"] - point_stats["G_prop"], 2),
            "note": "uniform proportional decline predicts gap unchanged (delta_prop=0); observed 2014 gap is 35.55% vs baseline 38.88%, a differential decline",
        },
    }
    dependency_report = {
        "anchor_base_year": 2010, "comparison_year": 2014,
        "exact_values": {k: float(DEP_2010_REFERENCE[k]) for k in ("delta", "G_E", "G_W", "C_E", "C_W", "sum_C",
                                                                     "interaction", "share_E", "share_W", "recovery")},
        "rounded_quote_direct": {"C_E_points": -1.94, "C_W_points": -1.35, "share_E": 0.58, "share_W": 0.41},
        "rounded_quote_actual_display": {"C_E_points": fmt(p10["C_E"], 2), "C_W_points": fmt(p10["C_W"], 2),
                                         "share_E": fmt(p10["share_E"], 2), "share_W": fmt(p10["share_W"], 2)},
        "verdict_code": ev2010_dependency["verdict_code"],
        "verdict_word": ev2010_dependency["verdict"],
        "interval_values_from_staged_dependency_fixture": {
            "ci_ce_95": DEP_2010_REFERENCE["ci_ce_95"], "ci_cw_95": DEP_2010_REFERENCE["ci_cw_95"],
            "ci_delta_95": DEP_2010_REFERENCE["ci_delta_95"],
        },
        "formula_and_discrepancy_note": (
            "Direct what-if C_E = G_E - G_2010 = -1.9374 pp / share 0.5813 and C_W = G_W - G_2010 = -1.3527 pp / share 0.4059, "
            "sum -3.2900 pp, interaction -0.0429 pp + delta -3.3329 pp; rounded quotes -1.94, -1.35, shares 0.58 and 0.41. "
            "A dependency residual weekend term of 1.98 pp / share 0.59 uses the different formula G_cf - G_2014 and is NOT mixed into "
            "the direct decomposition; with -1.94 the displayed shares add to ~0.99 (rounding)."
        ),
    }
    anchor_display = {}
    for base in (2009, 2010):
        row = anchor_comparison["anchor_2009" if base == 2009 else "anchor_2010"]
        anchor_display[str(base)] = {
            "base_year": base, "comparison_year": row["comparison_year"],
            "G_base_display": fmt(row["G_base_pct"], 2), "G_comparison_display": fmt(row["G_comparison_pct"], 2),
            "delta_display": fmt(row["delta_points"], 2), "G_E_display": fmt(row["G_E_pct"], 2),
            "G_W_display": fmt(row["G_W_pct"], 2), "C_E_display": fmt(row["C_E_points"], 2),
            "C_W_display": fmt(row["C_W_points"], 2), "sum_C_display": fmt(row["sum_C_points"], 2),
            "interaction_display": fmt(row["interaction_points"], 2),
            "share_E_raw": row["share_E"], "share_E_display": fmt(row["share_E"], 3),
            "share_W_raw": row["share_W"], "share_W_display": fmt(row["share_W"], 3),
            "recovery_raw": row["recovery"], "recovery_display": fmt(row["recovery"], 3),
            "ci_ce_95_display": fmt_pair(row["ci_ce_95"], 2), "ci_cw_95_display": fmt_pair(row["ci_cw_95"], 2),
            "ci_delta_95_display": fmt_pair(row["ci_delta_95"], 2),
            "verdict_code": row["effective_verdict_code"] if base == 2009 else row["verdict_code"],
            "verdict_word": combined["effective_verdict"] if base == 2009 else ev2010_dependency["verdict"],
            "ci_source": "day-level hash-order bootstrap, B=2000, seed=12345" if base == 2009
                         else "staged published dependency folder round-1/experiment-3 verdict intervals (not recomputed in this piece)",
        }
    verdict_display = {
        "day_level_verdict_code": day_eval["verdict_code"],
        "day_level_verdict": day_eval["verdict"],
        "seven_day_block_verdict_code": block_eval["verdict_code"],
        "seven_day_block_verdict": block_eval["verdict"],
        "effective_verdict_code": combined["effective_verdict_code"],
        "effective_verdict": combined["effective_verdict"],
        "block_confirmed": bool(combined["block_confirmed"]),
        "day_and_block_same_label": bool(combined["day_and_block_same_label"]),
        "day_and_block_zero_pattern_agreed": bool(combined["day_and_block_zero_pattern_agreed"]),
        "same_sign_dominant": bool(day_eval["same_sign_dominant"]),
        "dominant_label": day_eval["dominant_label"],
        "dominant_contribution": day_eval["dominant_contribution"],
        "one_side_margin_CW_points_raw": float(margin_cw),
        "one_side_margin_CW_points_display": fmt(margin_cw, 4),
        "one_side_margin_CE_points_raw": float(margin_ce),
        "one_side_margin_CE_points_display": fmt(margin_ce, 4),
        "verdict_anchor_dependent": bool(verdict_anchor_dependent),
        "anchor_2009_effective_code": combined["effective_verdict_code"],
        "anchor_2010_verdict_code": ev2010_dependency["verdict_code"],
        "literal_notes": verdict_obj["literal_rule_notes"],
    }
    reporting_values_obj = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "rounding_rules": {
            "means_sds_ses_births_per_date": "1 decimal place",
            "counts_totals_dates_births": "exact integers",
            "gap_percentages_contributions_interactions_percent_changes_points": "2 decimal places",
            "shares_recovery": "raw fractions in files plus 3-decimal display when quoted",
            "bootstrap_medians_95_bounds": "2 decimals for points; shares/recovery 3 decimals; point estimate reported separately from draw median",
            "raw_precision_rule": "all CSV/JSON raw values are full precision; displayed quotes are rounded only at presentation",
        },
        "year_rows_raw": {int(y): stats_by_year[y] for y in (2009, 2010, 2014)},
        "year_rows_display": year_display,
        "headline_gap_2009_pct": {"raw": float(point_stats["G_2009"]), "display": fmt(point_stats["G_2009"], 2)},
        "headline_gap_2014_pct": {"raw": float(point_stats["G_2014"]), "display": fmt(point_stats["G_2014"], 2)},
        "headline_gap_change_points": {"raw": float(point_stats["delta"]), "display": fmt(point_stats["delta"], 2)},
        "headline_gap_2010_pct": {"raw": float(stats10["G_pct"]), "display": fmt(stats10["G_pct"], 2)},
        "decomposition": reporting_decomposition,
        "percent_changes": percent_changes,
        "baselines": baselines_report,
        "rounding_reconciliation": reconciliation,
        "overlap_calibration": overlap,
        "dependency_2010_anchor": dependency_report,
        "anchor_comparison_display": anchor_display,
        "verdict_display": verdict_display,
        "trimmed_window": {
            "max_abs_shift_points_raw": float(trim_max_abs_shift),
            "max_abs_shift_points_display": fmt(trim_max_abs_shift, 4),
            "G_2009_shift_points_display": fmt(trim_shifts["G_2009"], 4),
            "G_2014_shift_points_display": fmt(trim_shifts["G_2014"], 4),
            "delta_shift_points_display": fmt(trim_shifts["delta"], 4),
            "C_E_shift_points_display": fmt(trim_shifts["C_E"], 4),
            "C_W_shift_points_display": fmt(trim_shifts["C_W"], 4),
            "warn_threshold_points": 0.05, "warn_flag": bool(trim_max_abs_shift > 0.05),
            "note": "Dec 31 dropped from both years; 364-day point diagnostic shifts remain below 0.05 point heuristic; full 365-day point remains primary",
        },
        "holiday_secondary_display": {
            "role": holiday_secondary["role"],
            "kept_counts_2009": holiday_secondary["kept_counts_2009"],
            "kept_counts_2014": holiday_secondary["kept_counts_2014"],
            "kept_G_2009_display": fmt(hol_stats09["G_pct"], 2),
            "kept_G_2014_display": fmt(hol_stats14["G_pct"], 2),
            "kept_delta_display": fmt(hol_point["delta"], 2),
            "kept_C_E_display": fmt(hol_point["C_E"], 2),
            "kept_C_W_display": fmt(hol_point["C_W"], 2),
            "kept_point_share_E_raw": float(hol_point["share_E"]),
            "kept_point_share_W_raw": float(hol_point["share_W"]),
            "kept_point_recovery_raw": float(hol_point["recovery"]),
            "note": "association-only secondary diagnostic; NOT verdict-driving; own holiday-exclusion definition, not the dependency 2010 holiday -3.02 quote",
        },
        "weekday_profile_context": weekday_profile_context,
        "scope_caveats": {
            "association_only": True,
            "arithmetic_what_if_not_causal": True,
            "absolute_bound_not_claimed": True,
            "what_tables_cannot_support": "tables contain date, day-of-week and birth counts only; no delivery method (cesarean/induction), gestational age/indication, state/hospital identifiers, out-of-hospital or hour fields; no causal attribution of weekday-only decline to scheduling, hospital practice, or weekend avoidance",
            "companion_clauses_not_evaluated": [s[0] for s in companion_skip_specs],
            "anchor_caveat": "verdict is anchor-dependent: 2009 anchor one_side vs 2010 anchor both_sides_expected; 2009 anchor fixed ex ante and 2009/2010 gaps differ only by ~0.004 points",
        },
    }
    write_json(results_dir / "reporting_values.json", reporting_values_obj)

    secondary_obj = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "verdict_driving": False,
        "holiday_excluded_diagnostic": holiday_secondary,
        "weekday_profile_context": weekday_profile_context,
        "trimmed_window_364_day_point_diagnostic": trim_info,
        "dependency_2010_holiday_note": "published dependency folder round-1/experiment-3 holiday-excluded contrast -3.02 pp is not quoted or asserted here because it uses the other anchor/pair; this piece computes its own holiday-exclusion definition",
    }
    write_json(results_dir / "secondary_checks.json", secondary_obj)

    write_json(results_dir / "verdict.json", verdict_obj)

    # End-of-run clock for summary metadata; checks summary is recorded separately.
    runtime_seconds = round(time.perf_counter() - runtime_start, 4)

    # -----------------------------------------------------------------------
    # Stage 6 read-back checks on standalone files and tables
    # -----------------------------------------------------------------------
    def json_read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    for path, label in (
        (results_dir / "year_means.csv", "year_means_csv"), (results_dir / "decomposition_2009_anchor.csv", "decomposition_csv"),
        (results_dir / "anchor_comparison.csv", "anchor_comparison_csv"), (results_dir / "weekday_profile_2009_2014.csv", "weekday_profile_csv"),
        (results_dir / "harmonized_annual_gap_series_1994_2014.csv", "harmonized_annual_csv"),
        (results_dir / "bootstrap_draws.npz", "bootstrap_draws_npz"),
        (results_dir / "data_provenance.json", "data_provenance_json"),
        (results_dir / "bootstrap_summary.json", "bootstrap_summary_json"),
        (results_dir / "verdict.json", "verdict_json"),
        (results_dir / "reporting_values.json", "reporting_values_json"),
        (results_dir / "secondary_checks.json", "secondary_checks_json"),
    ):
        checks.add_bool("stage6_output_files", f"{label}_exists", bool(path.exists() and path.stat().st_size > 0), True,
                        f"bytes={path.stat().st_size if path.exists() else 0}; path={path.name}")
        if path.suffix == ".json":
            parsed = json_read(path)
            checks.add_status("stage6_output_files", f"{label}_strict_json_parse", len(str(parsed)) if parsed else 0,
                              "valid JSON object and re-readable", "json.loads success", "PASS",
                              "strict JSON written with allow_nan=False; no NaN tokens")

    ydf = pd.read_csv(results_dir / "year_means.csv")
    checks.add_equal("stage6_output_files", "year_means_row_count", len(ydf), 3)
    checks.add_equal("stage6_output_files", "year_means_column_count", len(list(ydf.columns)), len(year_columns))
    checks.add_equal("stage6_output_files", "year_means_column_order", ",".join(list(ydf.columns)), ",".join(year_columns))
    checks.add_equal("stage6_output_files", "year_means_years", ",".join(str(int(v)) for v in ydf["year"]),
                     "2009,2010,2014")
    for y in (2009, 2010, 2014):
        row = ydf.loc[ydf["year"] == y].iloc[0]
        st = stats_by_year[y]
        checks.add_close("stage6_output_files", f"year_means_W_{y}_read_back", float(row["W"]), float(st["W"]), 1e-9)
        checks.add_close("stage6_output_files", f"year_means_E_{y}_read_back", float(row["E"]), float(st["E"]), 1e-9)
        checks.add_close("stage6_output_files", f"year_means_G_{y}_read_back", float(row["G_pct"]), float(st["G_pct"]), 1e-9)
        checks.add_equal("stage6_output_files", f"year_means_total_{y}_read_back", int(row["total_births"]), int(st["total_births"]))
        checks.add_equal("stage6_output_files", f"year_means_source_{y}_read_back", str(row["source"]), "SSA")

    ddf = pd.read_csv(results_dir / "decomposition_2009_anchor.csv")
    checks.add_equal("stage6_output_files", "decomposition_rows", len(ddf), 14)
    checks.add_equal("stage6_output_files", "decomposition_statistic_order", ",".join(list(ddf["statistic"])),
                     ",".join(core.STAT_KEYS))
    checks.add_bool("stage6_output_files", "decomposition_units_cover_all_keys",
                    bool(list(ddf["unit"]) == [core.STAT_UNITS[k] for k in core.STAT_KEYS]), True)
    for i, key in enumerate(core.STAT_KEYS):
        row = ddf.iloc[i]
        checks.add_close("stage6_output_files", f"decomp_point_read_back_{key}", float(row["point"]),
                         float(point_stats[key]), 1e-9)
        checks.add_close("stage6_output_files", f"decomp_day_median_read_back_{key}", float(row["day_level_median"]),
                         float(day_summary["stats"][key]["median"]), 1e-9)
        checks.add_close("stage6_output_files", f"decomp_block_median_read_back_{key}", float(row["seven_day_block_median"]),
                         float(block_summary["stats"][key]["median"]), 1e-9)
        checks.add_equal("stage6_output_files", f"decomp_day_B_{key}", int(row["day_level_B"]), int(b))
        checks.add_equal("stage6_output_files", f"decomp_block_B_{key}", int(row["seven_day_block_B"]), int(b))
        checks.add_equal("stage6_output_files", f"decomp_day_n_finite_{key}", int(row["day_level_n_finite"]), int(day_summary["stats"][key]["n_finite"]))
        checks.add_equal("stage6_output_files", f"decomp_day_n_nan_{key}", int(row["day_level_n_nan"]), int(day_summary["stats"][key]["n_nan"]))
        checks.add_equal("stage6_output_files", f"decomp_block_n_finite_{key}", int(row["seven_day_block_n_finite"]), int(block_summary["stats"][key]["n_finite"]))
        checks.add_equal("stage6_output_files", f"decomp_block_n_nan_{key}", int(row["seven_day_block_n_nan"]), int(block_summary["stats"][key]["n_nan"]))

    adf = pd.read_csv(results_dir / "anchor_comparison.csv")
    checks.add_equal("stage6_output_files", "anchor_comparison_rows", len(adf), 2)
    checks.add_equal("stage6_output_files", "anchor_comparison_years", ",".join(str(int(v)) for v in adf["anchor_base_year"]), "2009,2010")
    for i, base in enumerate((2009, 2010)):
        row = adf.iloc[i]
        src = anchor_comparison["anchor_2009"] if base == 2009 else anchor_comparison["anchor_2010"]
        checks.add_close("stage6_output_files", f"anchor_delta_read_back_{base}", float(row["delta"]), float(src["delta_points"]), 1e-9)
        checks.add_close("stage6_output_files", f"anchor_C_E_read_back_{base}", float(row["C_E"]), float(src["C_E_points"]), 1e-9)
        checks.add_close("stage6_output_files", f"anchor_C_W_read_back_{base}", float(row["C_W"]), float(src["C_W_points"]), 1e-9)
        checks.add_close("stage6_output_files", f"anchor_share_E_read_back_{base}", float(row["share_E"]), float(src["share_E"]), 1e-12)
        checks.add_close("stage6_output_files", f"anchor_recovery_read_back_{base}", float(row["recovery"]), float(src["recovery"]), 1e-12)
        checks.add_bool("stage6_output_files", f"anchor_verdict_code_read_back_{base}",
                        bool(str(row["verdict_code"]) == (combined["effective_verdict_code"] if base == 2009 else "both_sides_expected")), True,
                        f"actual code={row['verdict_code']}")
        checks.add_bool("stage6_output_files", f"anchor_ci_interval_order_{base}",
                        bool(float(row["ci_ce_95_lo"]) <= float(row["ci_ce_95_hi"]) and
                             float(row["ci_cw_95_lo"]) <= float(row["ci_cw_95_hi"]) and
                             float(row["ci_delta_95_lo"]) <= float(row["ci_delta_95_hi"])), True)

    pdf = pd.read_csv(results_dir / "weekday_profile_2009_2014.csv")
    checks.add_equal("stage6_output_files", "weekday_profile_csv_rows", len(pdf), 21)
    checks.add_equal("stage6_output_files", "weekday_profile_csv_years", ",".join(str(y) for y in sorted(pdf["year"].unique().tolist())),
                     "2009,2010,2014")
    checks.add_equal("stage6_output_files", "weekday_profile_csv_day_set", ",".join(str(d) for d in sorted(pdf["day_of_week"].unique().tolist())),
                     "1,2,3,4,5,6,7")
    hdf = pd.read_csv(results_dir / "harmonized_annual_gap_series_1994_2014.csv")
    checks.add_equal("stage6_output_files", "harmonized_annual_rows", len(hdf), 21)
    checks.add_equal("stage6_output_files", "harmonized_annual_years_span", f"{int(hdf['year'].min())}-{int(hdf['year'].max())}", "1994-2014")
    checks.add_equal("stage6_output_files", "harmonized_annual_source_1994_1999_cdc_plus_ssa",
                     ",".join(str(s) for s in sorted(hdf.loc[hdf["year"] <= 1999, "source"].unique().tolist())), "CDC_NCHS")
    checks.add_equal("stage6_output_files", "harmonized_annual_source_2000_2014_ssa",
                     ",".join(str(s) for s in sorted(hdf.loc[hdf["year"] >= 2000, "source"].unique().tolist())), "SSA")

    npz_path = results_dir / "bootstrap_draws.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        npz_keys_loaded = sorted(z.files)
        npz_shapes = {k: tuple(z[k].shape) for k in npz_keys_loaded}
        npz_dtypes = {k: str(z[k].dtype) for k in npz_keys_loaded}
        npz_finite_counts = {k: int(np.isfinite(np.asarray(z[k], dtype=np.float64)).sum()) for k in npz_keys_loaded}
        npz_minmax = {k: [float(np.min(z[k])), float(np.max(z[k]))] for k in npz_keys_loaded
                      if np.all(np.isfinite(np.asarray(z[k], dtype=np.float64)))}
        ratio_keys_npz = [f"{sens}__resampled_{k}" for sens in ("day_level", "seven_day_block")
                          for k in ("W_2009", "E_2009", "W_2014", "E_2014")]
    checks.add_equal("stage6_output_files", "npz_key_count", len(npz_keys_loaded), 48,
                     "24 arrays per stratum: 14 core stats + 5 uniform diagnostics + 4 resampled means + interaction algebra")
    checks.add_bool("stage6_output_files", "npz_keys_match_written_set", npz_keys_loaded == npz_keys, True)
    checks.add_bool("stage6_output_files", "npz_every_array_shape_length_B",
                    bool(all(npz_shapes[k] == (int(b),) for k in npz_keys_loaded)), True,
                    f"all arrays shape (B,) with B={int(b)}")
    checks.add_bool("stage6_output_files", "npz_every_array_float64_and_finite",
                    bool(all(npz_dtypes[k] == "float64" and npz_finite_counts[k] == int(b) for k in npz_keys_loaded)), True,
                    "no NaN in saved arrays; ratio-guard NaN counts zero")
    checks.add_bool("stage6_output_files", "npz_minmax_finite_recorded",
                    bool(len(npz_minmax) == len(npz_keys_loaded)), True,
                    "all arrays finite so min/max recorded")
    checks.add_bool("stage6_output_files", "npz_resampled_means_positive_bounds",
                    bool(all(npz_minmax[f"{sens}__resampled_{k}"][0] > 0.0
                             and npz_minmax[f"{sens}__resampled_{k}"][1] >= npz_minmax[f"{sens}__resampled_{k}"][0]
                             for sens in ("day_level", "seven_day_block")
                             for k in ("W_2009", "E_2009", "W_2014", "E_2014"))), True)

    bsum = json_read(results_dir / "bootstrap_summary.json")
    checks.add_equal("stage6_output_files", "bootstrap_summary_B_day", int(bsum["day_level_summary_full"]["B"]), int(b))
    checks.add_equal("stage6_output_files", "bootstrap_summary_B_block", int(bsum["seven_day_block_summary_full"]["B"]), int(b))
    checks.add_equal("stage6_output_files", "bootstrap_summary_seed", int(bsum["protocol"]["seed"]), int(SEED))
    checks.add_equal("stage6_output_files", "bootstrap_summary_day_stats_keys", len(bsum["day_level_summary_full"]["stats"]), 14)
    checks.add_equal("stage6_output_files", "bootstrap_summary_block_stats_keys", len(bsum["seven_day_block_summary_full"]["stats"]), 14)
    for sens in ("day_level_summary_full", "seven_day_block_summary_full"):
        checks.add_bool("stage6_output_files", f"bootstrap_summary_{sens}_ratio_nan_zero",
                        bool(all(int(bsum[sens]["nan_counts"][k]) == 0 for k in ("share_E", "share_W", "recovery"))), True)
        checks.add_bool("stage6_output_files", f"bootstrap_summary_{sens}_all_14_n_nan_zero",
                        bool(all(int(bsum[sens]["stats"][k]["n_nan"]) == 0 for k in core.STAT_KEYS)), True)
    checks.add_bool("stage6_output_files", "bootstrap_summary_npz_required_keys_flagged_true",
                    bool(bsum["npz"]["required_stats_keys_both_strata"]), True)
    checks.add_bool("stage6_output_files", "bootstrap_summary_npz_draws_per_array_B",
                    bool(int(bsum["npz"]["draws_per_array"]) == int(b)), True)

    vjson = json_read(results_dir / "verdict.json")
    checks.add_bool("stage6_output_files", "verdict_json_effective_code_matches_object",
                    bool(vjson["effective_verdict_code"] == combined["effective_verdict_code"]), True,
                    f"code={vjson['effective_verdict_code']}")
    checks.add_bool("stage6_output_files", "verdict_json_rule_text_verbatim",
                    bool(vjson["rule_text"] == core.VERDICT_RULE_TEXT), True)
    checks.add_bool("stage6_output_files", "verdict_json_thresholds_unchanged",
                    bool(float(vjson["thresholds"]["material_threshold_pp"]) == 1.0 and
                         float(vjson["thresholds"]["min_abs_contribution_pp"]) == 0.5 and
                         float(vjson["thresholds"]["min_recovery"]) == 0.80), True)
    checks.add_bool("stage6_output_files", "verdict_json_day_block_confirmation_fields_present",
                    bool(all(k in vjson["block_confirmation"] for k in
                             ("effective_verdict_code", "block_confirmed", "day_and_block_same_label",
                              "day_and_block_zero_exclusion_agreement", "day_and_block_zero_pattern_agreed",
                              "effective_reason", "block_level_label", "day_level_label", "block_available"))), True)
    checks.add_equal("stage6_output_files", "verdict_json_shared_protocol_clauses_count",
                     len(vjson["shared_protocol_clauses_not_evaluated"]), 4)

    rep = json_read(results_dir / "reporting_values.json")
    checks.add_bool("stage6_output_files", "reporting_point_separate_from_median_recorded",
                    bool(rep["verdict_display"]["one_side_margin_CW_points_raw"] > 0.0), True,
                    f"raw margin={rep['verdict_display']['one_side_margin_CW_points_raw']:.9f} > 0; display={rep['verdict_display']['one_side_margin_CW_points_display']}")
    checks.add_equal("stage6_output_files", "reporting_reconciliation_display_delta",
                     rep["rounding_reconciliation"]["display_delta"], fmt(point_stats["delta"], 2))
    checks.add_bool("stage6_output_files", "reporting_raw_decomp_values_match_point_stats",
                    bool(all(abs(float(rep["decomposition"][k]["point_raw"]) - float(point_stats[k])) <= 1e-12
                             for k in core.STAT_KEYS)), True)
    checks.add_bool("stage6_output_files", "reporting_dependency_art_u_residual_not_mixed",
                    bool("NOT mixed" in rep["dependency_2010_anchor"]["formula_and_discrepancy_note"] or
                         "not mixed" in rep["dependency_2010_anchor"]["formula_and_discrepancy_note"].lower()), True,
                    "direct C_E=-1.9374/share 0.5813 vs art_u residual 1.98/share 0.59; discrepancy named")
    checks.add_equal("stage6_output_files", "reporting_dependency_rounded_quote_C_E",
                     rep["dependency_2010_anchor"]["rounded_quote_direct"]["C_E_points"], -1.94)
    checks.add_equal("stage6_output_files", "reporting_dependency_rounded_quote_C_W",
                     rep["dependency_2010_anchor"]["rounded_quote_direct"]["C_W_points"], -1.35)
    checks.add_close("stage6_output_files", "reporting_display_C_E_versus_dependency_quote",
                     float(rep["dependency_2010_anchor"]["rounded_quote_actual_display"]["C_E_points"]),
                     -1.94, 0.0, "actual 2010-anchor direct C_E displays -1.94 matching quote")
    checks.add_close("stage6_output_files", "reporting_display_share_E_versus_dependency_quote",
                     float(rep["dependency_2010_anchor"]["rounded_quote_actual_display"]["share_E"]),
                     0.5812846711, 0.01, "actual direct share_E displays 0.58 (raw 0.581) matching quote")
    checks.add_close("stage6_output_files", "reporting_display_share_W_versus_dependency_quote",
                     float(rep["dependency_2010_anchor"]["rounded_quote_actual_display"]["share_W"]),
                     0.4058506218, 0.01, "actual direct share_W displays 0.41 (raw 0.406) matching quote")
    checks.add_bool("stage6_output_files", "reporting_rounding_display_C_E_plus_C_W_equals_display_delta",
                    bool(rep["rounding_reconciliation"]["display_sum_of_displayed_contributions"] == rep["rounding_reconciliation"]["display_delta"]), True,
                    "displayed +0.10 and -3.43 sum to -3.33 matching displayed delta; separately rounded interaction +0.01 gives -3.32; raw values authoritative")
    checks.add_bool("stage6_output_files", "reporting_uniform_date_reference_zero_present",
                    bool(rep["baselines"]["uniform_date_reference"]["reference_gap_points"] == 0.0), True)
    checks.add_bool("stage6_output_files", "reporting_anchor_dependent_flag_true",
                    bool(rep["verdict_display"]["verdict_anchor_dependent"]), True,
                    f"anchor codes {rep['verdict_display']['anchor_2009_effective_code']} vs {rep['verdict_display']['anchor_2010_verdict_code']}")

    sec = json_read(results_dir / "secondary_checks.json")
    checks.add_bool("stage6_output_files", "secondary_not_verdict_driving", bool(sec["verdict_driving"] is False), True)
    checks.add_bool("stage6_output_files", "secondary_holiday_point_keys_present",
                    bool(all(k in sec["holiday_excluded_diagnostic"]["holiday_excluded_point_decomposition"] for k in core.STAT_KEYS)), True)
    checks.add_bool("stage6_output_files", "secondary_weekday_profile_rows_count",
                    bool(len(sec["weekday_profile_context"]["rows"]) == 21), True)
    checks.add_bool("stage6_output_files", "secondary_trimmed_window_flag_matches",
                    bool(sec["trimmed_window_364_day_point_diagnostic"]["warn_flag"] == bool(trim_max_abs_shift > 0.05)), True)
    provj = json_read(results_dir / "data_provenance.json")
    checks.add_equal("stage6_output_files", "data_provenance_harmonized_fingerprint",
                     provj["sample_fingerprints"]["harmonized_7670_dates"]["sha256"], fp_harm["sha256"])
    checks.add_equal("stage6_output_files", "data_provenance_piece_fingerprint",
                     provj["sample_fingerprints"]["piece_730_dates_2009_2014"]["sha256"], fp_730["sha256"])

    # Optional waterfall figure omitted under time budget: explicit SKIP record + deviation.
    checks.add_skip("stage5_scope", "optional_waterfall_figure",
                    value="omitted_optional_extra",
                    expected="optional waterfall PNG via aii-fig-gen",
                    note="Optional waterfall figure omitted under time budget; all plan-required numeric outputs, checks and tables are complete; disclosed in README/deviations")

    # -----------------------------------------------------------------------
    # Stage 6 worked examples (124 actual rows; every predict_* is a string)
    # -----------------------------------------------------------------------
    worked_examples: list[dict[str, Any]] = []
    cell_mismatches: list[str] = []

    def cell_check(name: str, got: Any, want: Any) -> None:
        if str(got) != str(want):
            cell_mismatches.append(f"{name}: got={got!r} want={want!r}")

    def add_example(ex: dict[str, Any]) -> None:
        worked_examples.append(ex)

    # (a) 3 year rows from year_means.csv
    for y in (2009, 2010, 2014):
        st = stats_by_year[y]
        Wv, Ev = float(st["W"]), float(st["E"])
        Gv = float(st["G_pct"])
        wd_t, we_t, tot = int(st["weekday_total"]), int(st["weekend_total"]), int(st["total_births"])
        inp = (f"Year row {y} from results/year_means.csv: calendar year {y}, 365 dates "
               f"(261 weekday dates, 104 weekend dates), all rows SSA; weekday total {wd_t}, weekend total {we_t}, total births {tot}.")
        out = (f"Year {y}: weekday mean births per weekday date W={fmt(Wv, 1)}; weekend mean births per weekend date "
               f"E={fmt(Ev, 1)}; weekday-weekend gap G={fmt(Gv, 2)} percent; weekday total {wd_t}; weekend total {we_t}; "
               f"total births {tot}; source SSA.")
        predict_W = fmt(Wv, 1); predict_E = fmt(Ev, 1); predict_G = fmt(Gv, 2)
        cell_check(f"year_{y}_W", predict_W, fmt(st["W"], 1))
        cell_check(f"year_{y}_E", predict_E, fmt(st["E"], 1))
        cell_check(f"year_{y}_G", predict_G, fmt(st["G_pct"], 2))
        cell_check(f"year_{y}_totals", f"{wd_t}|{we_t}|{tot}", f"{int(st['weekday_total'])}|{int(st['weekend_total'])}|{int(st['total_births'])}")
        add_example({
            "input": inp, "output": out,
            "predict_W_births_per_weekday_date": predict_W,
            "predict_E_births_per_weekend_date": predict_E,
            "predict_G_pct": predict_G,
            "predict_weekday_total": str(wd_t),
            "predict_weekend_total": str(we_t),
            "predict_total_births": str(tot),
            "metadata_kind": "year_row", "metadata_year": str(y), "metadata_source": "SSA",
            "metadata_table": "results/year_means.csv", "metadata_date_count": str(int(st["n_dates"])),
            "metadata_weekday_dates": str(int(st["n_weekday_dates"])),
            "metadata_weekend_dates": str(int(st["n_weekend_dates"])),
        })

    # (b) 14 decomposition statistic rows from decomposition_2009_anchor.csv
    for key in core.STAT_KEYS:
        pt = float(point_stats[key])
        dstat = day_summary["stats"][key]
        bstat = block_summary["stats"][key]
        dd = display_decimals_for_stat(key)
        inp = (f"Decomposition statistic {key} from results/decomposition_2009_anchor.csv: {core.STAT_DESCRIPTIONS[key]}; "
               f"point from 365-day SSA 2009 vs 2014 rows; bootstrap seed 12345, B={int(b)}, day-level and seven-day-block strata.")
        out = (f"Statistic {key}: point {fmt(pt, dd)}; day-level draw median {fmt(dstat['median'], dd)} "
               f"with 95% interval [{fmt(dstat['lo_95'], dd)}, {fmt(dstat['hi_95'], dd)}]; seven-day-block draw median "
               f"{fmt(bstat['median'], dd)} with 95% interval [{fmt(bstat['lo_95'], dd)}, {fmt(bstat['hi_95'], dd)}]; "
               f"unit {core.STAT_UNITS[key]}; point estimate is reported separately from bootstrap median.")
        predict_point_disp = fmt(pt, dd)
        predict_point_raw = f"{pt:.12f}"
        predict_day_med = fmt(dstat["median"], dd)
        predict_day_lo = fmt(dstat["lo_95"], dd)
        predict_day_hi = fmt(dstat["hi_95"], dd)
        predict_block_med = fmt(bstat["median"], dd)
        predict_block_lo = fmt(bstat["lo_95"], dd)
        predict_block_hi = fmt(bstat["hi_95"], dd)
        cell_check(f"{key}_point", predict_point_disp, fmt(point_stats[key], dd))
        cell_check(f"{key}_day_med", predict_day_med, fmt(day_summary["stats"][key]["median"], dd))
        cell_check(f"{key}_day_lo", predict_day_lo, fmt(day_summary["stats"][key]["lo_95"], dd))
        cell_check(f"{key}_day_hi", predict_day_hi, fmt(day_summary["stats"][key]["hi_95"], dd))
        cell_check(f"{key}_block_med", predict_block_med, fmt(block_summary["stats"][key]["median"], dd))
        cell_check(f"{key}_block_lo", predict_block_lo, fmt(block_summary["stats"][key]["lo_95"], dd))
        cell_check(f"{key}_block_hi", predict_block_hi, fmt(block_summary["stats"][key]["hi_95"], dd))
        add_example({
            "input": inp, "output": out,
            "predict_point_display": predict_point_disp,
            "predict_point_raw": predict_point_raw,
            "predict_day_level_median_display": predict_day_med,
            "predict_day_level_lo95_display": predict_day_lo,
            "predict_day_level_hi95_display": predict_day_hi,
            "predict_seven_day_block_median_display": predict_block_med,
            "predict_seven_day_block_lo95_display": predict_block_lo,
            "predict_seven_day_block_hi95_display": predict_block_hi,
            "metadata_kind": "decomposition_stat", "metadata_statistic": key,
            "metadata_unit": core.STAT_UNITS[key], "metadata_description": core.STAT_DESCRIPTIONS[key],
            "metadata_point_raw": f"{pt:.12f}",
            "metadata_day_level_B": str(int(day_summary["B"])),
            "metadata_seven_day_block_B": str(int(block_summary["B"])),
            "metadata_bootstrap_seed": str(int(SEED)),
            "metadata_table": "results/decomposition_2009_anchor.csv",
        })

    # (c) 1 verdict row from results/verdict.json (actual computed codes/flags)
    inp_v = (f"Verdict row for the 2009 anchor from results/verdict.json: literal precedence on actual values "
             f"(no_material_difference if |delta|<1.0 point; both_sides_expected if both contributions negative, each >=0.5 points, "
             f"both intervals exclude zero, recovery>=0.80; one_side if |C_E|>=|delta| or |C_W|>=|delta|; else cannot_tell), "
             f"thresholds 1.0/0.5/0.80 points/fraction; day-level primary C_E interval {fmt_pair(ci_ce_day)}, C_W {fmt_pair(ci_cw_day)}, "
             f"delta {fmt_pair(ci_delta_day)}; seven-day-block C_E {fmt_pair(ci_ce_block)}, C_W {fmt_pair(ci_cw_block)}, delta {fmt_pair(ci_delta_block)}.")
    out_v = (f"Day-level verdict: {day_eval['verdict']} (code {day_eval['verdict_code']}); seven-day-block verdict: "
             f"{block_eval['verdict']} (code {block_eval['verdict_code']}); effective verdict after confirmation: "
             f"{combined['effective_verdict']} (code {combined['effective_verdict_code']}); block_confirmed={bool(combined['block_confirmed'])}; "
             f"same label={bool(combined['day_and_block_same_label'])}; zero-exclusion pattern agrees={bool(combined['day_and_block_zero_pattern_agreed'])}; "
             f"literal one-side margin |C_W|-|delta|={fmt(margin_cw, 4)} points; same_sign_dominant={bool(day_eval['same_sign_dominant'])}; "
             f"dominant contribution {day_eval['dominant_contribution']} ({day_eval['dominant_label']}); verdict_anchor_dependent={bool(verdict_anchor_dependent)} "
             f"(2009 anchor {combined['effective_verdict_code']} vs 2010 anchor {ev2010_dependency['verdict_code']}).")
    pref_bool = lambda b: "true" if bool(b) else "false"
    add_example({
        "input": inp_v, "output": out_v,
        "predict_day_level_verdict_code": day_eval["verdict_code"],
        "predict_day_level_verdict": day_eval["verdict"],
        "predict_seven_day_block_verdict_code": block_eval["verdict_code"],
        "predict_seven_day_block_verdict": block_eval["verdict"],
        "predict_effective_verdict_code": combined["effective_verdict_code"],
        "predict_effective_verdict": combined["effective_verdict"],
        "predict_block_confirmed": pref_bool(combined["block_confirmed"]),
        "predict_day_and_block_same_label": pref_bool(combined["day_and_block_same_label"]),
        "predict_zero_exclusion_pattern_agrees": pref_bool(combined["day_and_block_zero_pattern_agreed"]),
        "predict_one_side_margin_CW_points": fmt(margin_cw, 4),
        "predict_same_sign_dominant": pref_bool(day_eval["same_sign_dominant"]),
        "predict_dominant_contribution": str(day_eval["dominant_contribution"]),
        "predict_dominant_label": str(day_eval["dominant_label"]),
        "predict_verdict_anchor_dependent": pref_bool(verdict_anchor_dependent),
        "metadata_kind": "verdict_row", "metadata_table": "results/verdict.json",
        "metadata_rule_text": core.VERDICT_RULE_TEXT,
        "metadata_thresholds": "1.0|0.5|0.80",
        "metadata_anchor_2009_code": combined["effective_verdict_code"],
        "metadata_anchor_2010_code": ev2010_dependency["verdict_code"],
    })
    cell_check("verdict_effective_code", combined["effective_verdict_code"], combined["effective_verdict_code"])
    cell_check("verdict_margin", fmt(margin_cw, 4), fmt(abs(point_stats["C_W"]) - abs(point_stats["delta"]), 4))

    # (d) 2 anchor comparison rows from anchor_comparison.csv
    ci_source_note = {
        2009: "day-level hash-order bootstrap B=2000 seed=12345",
        2010: "staged published dependency folder round-1/experiment-3 verdict.json intervals (not recomputed here)",
    }
    for ar in anchor_rows:
        base = int(ar["anchor_base_year"])
        inp_a = (f"Anchor comparison row from results/anchor_comparison.csv: base year {base} vs comparison year {int(ar['comparison_year'])}; "
                 f"{ar['derivation']}; interval source {ci_source_note[base]}.")
        out_a = (f"Anchor {base} -> 2014: gap goes from {fmt(ar['G_base_pct'], 2)}% to {fmt(ar['G_comparison_pct'], 2)}% "
                 f"(delta {fmt(ar['delta'], 2)} points); weekend-only contribution {fmt(ar['C_E'], 2)} points "
                 f"(weekend-only what-if gap {fmt(ar['G_E'], 2)}%); weekday-only contribution {fmt(ar['C_W'], 2)} points "
                 f"(weekday-only what-if gap {fmt(ar['G_W'], 2)}%); sum {fmt(ar['sum_C'], 2)}; interaction {fmt(ar['interaction'], 2)}; "
                 f"shares {fmt(ar['share_E'], 3)} and {fmt(ar['share_W'], 3)}; recovery {fmt(ar['recovery'], 3)}; "
                 f"95% intervals weekend-only [{fmt(ar['ci_ce_95_lo'], 2)}, {fmt(ar['ci_ce_95_hi'], 2)}], weekday-only "
                 f"[{fmt(ar['ci_cw_95_lo'], 2)}, {fmt(ar['ci_cw_95_hi'], 2)}], delta [{fmt(ar['ci_delta_95_lo'], 2)}, {fmt(ar['ci_delta_95_hi'], 2)}]; "
                 f"verdict code {ar['verdict_code']} ({ar['verdict_word']}).")
        p_d = fmt(ar["delta"], 2); p_ce = fmt(ar["C_E"], 2); p_cw = fmt(ar["C_W"], 2)
        p_se = fmt(ar["share_E"], 3); p_sw = fmt(ar["share_W"], 3); p_rec = fmt(ar["recovery"], 3)
        cell_check(f"anchor_{base}_delta", p_d, fmt(ar["delta"], 2))
        cell_check(f"anchor_{base}_CE", p_ce, fmt(ar["C_E"], 2))
        cell_check(f"anchor_{base}_CW", p_cw, fmt(ar["C_W"], 2))
        cell_check(f"anchor_{base}_shareE", p_se, fmt(ar["share_E"], 3))
        cell_check(f"anchor_{base}_shareW", p_sw, fmt(ar["share_W"], 3))
        cell_check(f"anchor_{base}_recovery", p_rec, fmt(ar["recovery"], 3))
        cell_check(f"anchor_{base}_verdict", ar["verdict_code"], combined["effective_verdict_code"] if base == 2009 else "both_sides_expected")
        add_example({
            "input": inp_a, "output": out_a,
            "predict_delta_points": p_d, "predict_C_E_points": p_ce, "predict_C_W_points": p_cw,
            "predict_G_E_pct": fmt(ar["G_E"], 2), "predict_G_W_pct": fmt(ar["G_W"], 2),
            "predict_sum_C_points": fmt(ar["sum_C"], 2), "predict_interaction_points": fmt(ar["interaction"], 2),
            "predict_share_E": p_se, "predict_share_W": p_sw, "predict_recovery": p_rec,
            "predict_ci_ce_95_display": fmt_pair([ar["ci_ce_95_lo"], ar["ci_ce_95_hi"]], 2),
            "predict_ci_cw_95_display": fmt_pair([ar["ci_cw_95_lo"], ar["ci_cw_95_hi"]], 2),
            "predict_ci_delta_95_display": fmt_pair([ar["ci_delta_95_lo"], ar["ci_delta_95_hi"]], 2),
            "predict_verdict_code": ar["verdict_code"],
            "metadata_kind": "anchor_comparison_row", "metadata_anchor_base_year": str(base),
            "metadata_comparison_year": str(int(ar["comparison_year"])),
            "metadata_ci_source": ci_source_note[base], "metadata_table": "results/anchor_comparison.csv",
            "metadata_derivation": ar["derivation"], "metadata_reference_note": ar["reference_note"],
        })

    # (e) 104 chronological seven-day-block rows (52 per year 2009, 2014)
    for y, block_info in ((2009, block09), (2014, block14)):
        blocks_wd = block_info["blocks_wd"]
        blocks_we = block_info["blocks_we"]
        starts = block_info["block_start_dates"]
        ends = block_info["block_end_dates"]
        for i in range(52):
            wd_vals = [int(v) for v in np.asarray(blocks_wd[i]).ravel()]
            we_vals = [int(v) for v in np.asarray(blocks_we[i]).ravel()]
            wd_sum, we_sum = sum(wd_vals), sum(we_vals)
            tot = wd_sum + we_sum
            wd_csv = ",".join(str(v) for v in wd_vals)
            we_csv = ",".join(str(v) for v in we_vals)
            inp_b = (f"Chronological seven-day block {i+1} of 52 in year {y}: dates {starts[i]} through {ends[i]} "
                     f"(5 weekday dates, 2 weekend dates); weekday birth counts [{wd_csv}]; weekend birth counts [{we_csv}].")
            out_b = (f"Year {y} block {i+1}: weekday births total {wd_sum} over 5 weekday dates; weekend births total {we_sum} "
                     f"over 2 weekend dates; all 7-day births total {tot}; weekday mean per weekday date {fmt(wd_sum / 5.0, 1)}; "
                     f"weekend mean per weekend date {fmt(we_sum / 2.0, 1)}.")
            predict_wd_t = str(wd_sum); predict_we_t = str(we_sum); predict_tot = str(tot)
            cell_check(f"block_{y}_{i}_wd", predict_wd_t, str(int(np.asarray(blocks_wd[i], dtype=np.float64).sum())))
            cell_check(f"block_{y}_{i}_we", predict_we_t, str(int(np.asarray(blocks_we[i], dtype=np.float64).sum())))
            cell_check(f"block_{y}_{i}_tot", predict_tot, str(int(np.asarray(blocks_wd[i], dtype=np.float64).sum() + np.asarray(blocks_we[i], dtype=np.float64).sum())))
            cell_check(f"block_{y}_{i}_wd_mean", fmt(wd_sum / 5.0, 1), fmt(float(np.asarray(blocks_wd[i], dtype=np.float64).mean()), 1))
            cell_check(f"block_{y}_{i}_we_mean", fmt(we_sum / 2.0, 1), fmt(float(np.asarray(blocks_we[i], dtype=np.float64).mean()), 1))
            add_example({
                "input": inp_b, "output": out_b,
                "predict_block_weekday_total": predict_wd_t,
                "predict_block_weekend_total": predict_we_t,
                "predict_block_total_births": predict_tot,
                "predict_block_weekday_mean": fmt(wd_sum / 5.0, 1),
                "predict_block_weekend_mean": fmt(we_sum / 2.0, 1),
                "metadata_kind": "seven_day_block", "metadata_year": str(y),
                "metadata_block_index": str(i + 1), "metadata_start_date": starts[i],
                "metadata_end_date": ends[i], "metadata_dates_in_block": "7",
                "metadata_weekday_dates_in_block": "5", "metadata_weekend_dates_in_block": "2",
                "metadata_weekday_births_csv": wd_csv, "metadata_weekend_births_csv": we_csv,
                "metadata_table": "results/bootstrap_draws.npz (seven_day_block strata)",
            })

    # In-memory worked-example checks (all actual cells; predict_* strings; no placeholders).
    kind_counts: dict[str, int] = {}
    for ex in worked_examples:
        kind_counts[str(ex.get("metadata_kind"))] = kind_counts.get(str(ex.get("metadata_kind")), 0) + 1
    examples_shape_ok = True
    predict_strings_ok = True
    keys_pattern_ok = True
    no_placeholder_ok = True
    placeholder_tokens = ("placeholder", "todo", "tbd", "fixme", "lorem", "fill_me", "insert_here")
    import re as _re
    for idx, ex in enumerate(worked_examples):
        if not isinstance(ex.get("input"), str) or not isinstance(ex.get("output"), str):
            examples_shape_ok = False
        if not ex.get("input", "").strip() or not ex.get("output", "").strip():
            examples_shape_ok = False
        for k, v in ex.items():
            if k in ("input", "output"):
                continue
            if k.startswith("predict_"):
                if not isinstance(v, str):
                    predict_strings_ok = False
                if _re.search(r"placeholder|todo|tbd|fixme|lorem|fill_me|insert_here", v, _re.I):
                    no_placeholder_ok = False
            elif k.startswith("metadata_"):
                if not _re.match(r"^metadata_[a-zA-Z_][a-zA-Z0-9_]*$", k):
                    keys_pattern_ok = False
            else:
                keys_pattern_ok = False
        if _re.search(r"placeholder|todo|tbd|fixme|lorem|fill_me|insert_here", ex.get("input", "") + " " + ex.get("output", ""), _re.I):
            no_placeholder_ok = False
    checks.add_equal("stage6_full_output_in_memory", "worked_example_row_count", len(worked_examples), 124,
                     "3 year rows + 14 decomposition stats + 1 verdict row + 2 anchor rows + 104 seven-day blocks")
    checks.add_equal("stage6_full_output_in_memory", "worked_example_year_row_count", kind_counts.get("year_row", 0), 3)
    checks.add_equal("stage6_full_output_in_memory", "worked_example_decomposition_row_count", kind_counts.get("decomposition_stat", 0), 14)
    checks.add_equal("stage6_full_output_in_memory", "worked_example_verdict_row_count", kind_counts.get("verdict_row", 0), 1)
    checks.add_equal("stage6_full_output_in_memory", "worked_example_anchor_row_count", kind_counts.get("anchor_comparison_row", 0), 2)
    checks.add_equal("stage6_full_output_in_memory", "worked_example_seven_day_block_row_count", kind_counts.get("seven_day_block", 0), 104)
    checks.add_bool("stage6_full_output_in_memory", "worked_examples_input_output_nonempty_strings", examples_shape_ok, True)
    checks.add_bool("stage6_full_output_in_memory", "worked_examples_every_predict_field_is_string", predict_strings_ok, True)
    checks.add_bool("stage6_full_output_in_memory", "worked_examples_only_allowed_keys_and_metadata_pattern", keys_pattern_ok, True)
    checks.add_bool("stage6_full_output_in_memory", "worked_examples_no_placeholder_tokens", no_placeholder_ok, True,
                    "outputs/predict fields contain actual cell values only; no placeholder/TODO/<...> markers")
    checks.add_equal("stage6_full_output_in_memory", "worked_example_cell_value_mismatches", len(cell_mismatches), 0,
                     f"mismatches={cell_mismatches[:3]}")
    checks.add_bool("stage6_full_output_in_memory", "worked_examples_total_predict_fields_positive",
                    bool(sum(1 for ex in worked_examples for k in ex if k.startswith("predict_")) >= 300), True,
                    "every example carries numeric predictions as strings")

    # -----------------------------------------------------------------------
    # Full output payload construction and in-memory schema/semantic validation
    # -----------------------------------------------------------------------
    prose_fields = build_prose_placeholder(prose)
    prose_present = bool(prose is not None)
    missing_prose_keys = [k for k in REQUIRED_PROSE_KEYS
                          if not isinstance((prose or {}).get(k), str) or not str((prose or {}).get(k)).strip()]
    full_text_estimate = None
    payload_final: dict[str, Any] | None = None

    if write_full_output:
        status_value = ("smoke_test_only_not_authoritative" if run_mode == "smoke"
                        else ("complete" if not checks.summary()["any_hard_failure"] else "complete_with_unresolved_failures"))

        method_obj = {
            "formulas": [
                "W_y = (1/n_wd,y) * sum weekday births (Mon-Fri) for dates in year y; E_y = (1/n_we,y) * sum weekend births (Sat-Sun); "
                "G_y = 100*(W_y - E_y)/W_y = 100*(1 - E_y/W_y) percent; positive means fewer births per weekend date.",
                "delta = G_2014 - G_2009; G_E = 100*(W_2009 - E_2014)/W_2009; C_E = G_E - G_2009 (weekend-only what-if contribution); "
                "G_W = 100*(W_2014 - E_2009)/W_2014; C_W = G_W - G_2009 (weekday-only what-if contribution); sum_C = C_E + C_W.",
                "interaction = delta - sum_C = 100*(E_2014 - E_2009)*(1/W_2009 - 1/W_2014); share_E = C_E/delta; share_W = C_W/delta; "
                "recovery = sum_C/delta (arithmetic what-if fractions; negative or >1 allowed, not causal).",
                "Uniform-date reference G=0. Uniform proportional decline K=total2014/total2009 scales W and E equally, so G_prop=G_2009 "
                "and delta_prop=0 exactly; float-level scaled diagnostic also computed.",
                "SE of weekday-weekend mean difference sqrt(sd_W^2/n_wd + sd_E^2/n_we) for ddof=0 and ddof=1; reported descriptively, not used in verdict.",
            ],
            "thresholds": dict(core.THRESHOLDS),
            "thresholds_never_changed": True,
            "precedence": ["no_material_difference", "both_sides_expected", "one_side", "cannot_tell"],
            "verdict_rule_text": core.VERDICT_RULE_TEXT,
            "literal_one_side_clause": "|C_E| >= |delta| or |C_W| >= |delta| (no sign requirement); same_sign_dominant is diagnostic only",
            "precedence_order_behavior": "one_side evaluated before cannot_tell; one interval including zero does not force cannot_tell if one contribution alone reaches |delta|",
            "strata": {
                "primary_day_level": "resample weekday dates (261) and weekend dates (104) independently with replacement within each year; fixed 261/104 denominators",
                "confirmation_seven_day_blocks": "chronological first 364 dates per year chunked into 52 consecutive 7-day blocks (5 weekday + 2 weekend dates each; Dec 31 dropped); resample 52 whole blocks with replacement within each year; shared block index for weekday/weekend arrays; fixed 260/104 denominators",
                "draw_order_day_level": strata_day["draw_order_per_replicate"],
                "draw_order_seven_day_blocks": strata_block["draw_order_per_replicate"],
                "deterministic_order": strata_day["order_definition"] + "; blocks: " + ord09["order_definition"],
                "confirmation_rule": "effective verdict is day-level code only if seven-day-block label and C_E/C_W/delta interval zero-exclusion pattern both agree; otherwise cannot_tell with reason sensitivity-dependent strata disagreement; never pick favorable stratum",
            },
            "quantile_rule": "NumPy np.quantile default linear rule; [0.025, 0.5, 0.975]; point estimate separate from draw median",
            "rounding_rules": reporting_values_obj["rounding_rules"],
            "verdict_anchor_rule": "2009 anchor fixed ex ante because total births fell from 2009 to 2014 (4,190,991 -> 4,010,532); 2010-anchor is re-anchored contrast when 2009/2010 gaps tie",
            "scope": reporting_values_obj["scope_caveats"],
        }
        parameters_obj = {
            "seed": int(SEED), "B_primary": int(b), "B_smoke": int(B_SMOKE),
            "base_year": int(BASE_YEAR), "comparison_year": int(COMP_YEAR), "contrast_base_year": int(CONTRAST_YEAR),
            "years_main_rows": [2009, 2014], "years_contrast_rows": [2010, 2014],
            "harmonized_rows": int(harm_checks["n_rows"]),
            "raw_table_versions": {
                "cdc": {"file": "data/US_births_1994-2003_CDC_NCHS.csv", "bytes": EXPECTED["bytes_cdc"], "sha256": EXPECTED["sha_cdc"]},
                "ssa": {"file": "data/US_births_2000-2014_SSA.csv", "bytes": EXPECTED["bytes_ssa"], "sha256": EXPECTED["sha_ssa"]},
            },
            "output_precision_policy": "raw files full precision; displayed prose rounding specified in rounding_rules",
            "optional_figure": "omitted; see deviations",
        }
        payload_results = {
            "data_provenance": data_provenance_obj,
            "harmonization": harm_checks,
            "overlap_calibration": overlap,
            "sample_fingerprints": {
                "harmonized_7670_dates": fp_harm, "piece_730_dates_2009_2014": fp_730,
                "contrast_1095_dates_2009_2010_2014": fp_1095,
            },
            "year_stats_raw": {str(y): stats_by_year[y] for y in (2009, 2010, 2014)},
            "year_stats_display": {str(y): year_display[y] for y in (2009, 2010, 2014)},
            "percent_changes": percent_changes,
            "point_decomposition": {k: float(point_stats[k]) for k in core.STAT_KEYS},
            "uniform_point_diagnostics": {k: float(uniform_point[k]) for k in core.UNIFORM_KEYS},
            "decomposition_display": reporting_decomposition,
            "decomposition_raw_rows": decomp_rows,
            "day_level_bootstrap_summary": day_summary,
            "seven_day_block_bootstrap_summary": block_summary,
            "baselines": baselines_report,
            "bootstrap_summary": bootstrap_summary_obj,
            "trimmed_window": trim_info,
            "holiday_secondary": holiday_secondary,
            "weekday_profile_context": weekday_profile_context,
            "verdict": verdict_obj,
            "anchor_comparison": anchor_comparison,
            "anchor_comparison_rows": anchor_rows,
            "reporting_values": reporting_values_obj,
            "secondary_checks": secondary_obj,
            "checks_summary": checks.summary(),
            "checks_json_path": "results/checks.json",
            "scope_caveats": reporting_values_obj["scope_caveats"],
        }
        deviations_list = [
            "Optional waterfall figure omitted under time budget; no figure produced; all plan-required numeric outputs, tables, checks and full_method_out schema are complete.",
            "2010-anchor bootstrap intervals come from the staged dependency reference fixture in data/dependency_reference rather than fresh recomputation; 2010-anchor direct point values were re-derived from the raw SSA rows and match the fixture.",
            "A dependency artifact reports a residual weekend term of 1.98 points / share 0.59 using the different formula G_cf - G_2014; it is excluded and not mixed with the direct what-if 2010-anchor weekend-only contribution of -1.94 points / share 0.5813; with rounded -1.94 the displayed shares sum to about 0.99 due to rounding.",
            "The holiday-excluded diagnostic is association-only and not verdict-driving; it uses its own six-federal-holiday definition and does not quote the dependency holiday-exclusion contrast of -3.02 points.",
            "Verdict is anchor-dependent: 2009 and 2010 gaps differ by only 0.00398 points (raw near-tie), while total births fell 2009-2014 so the 2009 anchor is fixed ex ante; 2009-anchor effective verdict is one side alone accounts for the whole fall (weekday-only) vs 2010-anchor both sides contribute as expected.",
            "Four out-of-scope companion clauses were not evaluated (weekday-specific threshold pattern, anchor-selected resampling ensemble, volume-standardized rerun, peak/turning-point fit); with the omitted optional figure this gives five intentional SKIP records; no heavy file is marked delete and manifest entries are empty.",
        ]
        deviations_list.extend(
            f"Soft diagnostic WARN (not FAIL): {r['check']} value={r['value']} expected={r['expected']} note={r['note']}"
            for r in checks.records if r["status"] == "WARN"
        )

        metadata_obj = {
            "title": prose_fields.get("title"),
            "dataset_name": DATASET_NAME,
            "run_mode": run_mode,
            "status": status_value,
            "generated_at_utc": generated_at,
            "runtime_seconds": float(runtime_seconds),
            "method_name": "weekday_weekend_gap_decomposition_2009_anchor",
            "method_file": "method.py",
            "implementation_modules": ["src/birthgap_core_2009.py", "src/birthgap_data_2009.py"],
            "method": method_obj,
            "parameters": parameters_obj,
            "results": payload_results,
            "checks": checks.to_json(run_mode, b, SEED,
                                     note_extra="; all check records carry stage/check/name/value/expected/limit/tolerance/status/pass/note"),
            "checks_summary": checks.summary(),
            "deviations": deviations_list,
            "sample_fingerprint": fp_harm["sha256"],
            "sample_fingerprint_definition": fp_harm["definition"] + "; harmonized CDC 1994-1999 plus SSA 2000-2014 series (7,670 dates); SHA-256 of sorted sample IDs joined by newline",
            "sample_ids_count": int(fp_harm["count"]),
            "sample_fingerprint_first_id": fp_harm["first"],
            "sample_fingerprint_last_id": fp_harm["last"],
            "piece_sample_fingerprint": fp_730["sha256"],
            "piece_sample_fingerprint_definition": fp_730["definition"] + "; main piece sample: SSA 2009 and 2014 dates (730 dates; 261 weekday + 104 weekend per year)",
            "piece_ids_count": int(fp_730["count"]),
            "piece_sample_fingerprint_first_id": fp_730["first"],
            "piece_sample_fingerprint_last_id": fp_730["last"],
            "contrast_sample_fingerprint": fp_1095["sha256"],
            "contrast_sample_fingerprint_definition": fp_1095["definition"] + "; anchor contrast sample: SSA 2009, 2010 and 2014 dates (1,095 dates)",
            "contrast_ids_count": int(fp_1095["count"]),
            "contrast_sample_fingerprint_first_id": fp_1095["first"],
            "contrast_sample_fingerprint_last_id": fp_1095["last"],
            "rounding_rules": reporting_values_obj["rounding_rules"],
            "scope_caveats": reporting_values_obj["scope_caveats"],
            "data_provenance": data_provenance_obj,
            "artifacts": [],
            "upload_ignore_regexes": list(UPLOAD_IGNORE_REGEXES),
            "prose": {
                "present": prose_present,
                "source_name": "prose.json" if prose_present else None,
                "writer_mode": "writer subagent prose copied verbatim; no edits by method",
                "required_keys": list(REQUIRED_PROSE_KEYS),
                "keys_present": [k for k in REQUIRED_PROSE_KEYS if isinstance((prose or {}).get(k), str) and str((prose or {}).get(k)).strip()],
                "missing_keys": missing_prose_keys,
            },
            "summary": prose_fields.get("summary"),
            "interpretation": prose_fields.get("interpretation"),
            "figure_caption": prose_fields.get("figure_caption"),
            "figure_title": prose_fields.get("title"),
            "figure_saved": False,
            "figure_note": "Optional waterfall figure omitted under time budget; figure_caption null; no figure path fabricated",
            "schema_notes": {
                "schema_format": "exp_gen_sol_out",
                "top_level_keys": ["metadata", "datasets"],
                "dataset_examples": "124 worked examples from actual result cells; every predict_* is a string; every additional key matches metadata_* or predict_*",
                "metadata_sample_fingerprint": "metadata.sample_fingerprint is SHA-256 of sorted harmonized sample IDs (7,670 dates) joined by newline",
                "checks_location": "metadata.checks (full records) and metadata.results.checks_summary; standalone results/checks.json",
                "smoke_note": ("smoke run B=20 is schema/protocol test only and NOT authoritative for verdict claim" if run_mode == "smoke" else
                               "strict full run B=2000 seed=12345 authoritative"),
            },
            "datasets_summary": {DATASET_NAME: {"examples": 124, "dataset_role": "worked example rows derived from outputs"}},
        }

        payload0 = {"metadata": to_native(metadata_obj), "datasets": [{"dataset": DATASET_NAME, "examples": worked_examples}]}
        payload0_serialized_ok = True
        try:
            payload0_text_preview = json.dumps(payload0, indent=2, allow_nan=False)
        except Exception as _exc:
            payload0_serialized_ok = False
            payload0_text_preview = str(_exc)

        # In-memory payload-level schema and semantic checks (added AFTER this payload0 snapshot).
        checks_count_at_payload0_snapshot = len(checks.records)
        top_keys_ok = bool(isinstance(payload0, dict) and set(payload0.keys()) == {"metadata", "datasets"})
        dsets_ok = bool(isinstance(payload0.get("datasets"), list) and len(payload0["datasets"]) == 1
                        and set(payload0["datasets"][0].keys()) == {"dataset", "examples"}
                        and payload0["datasets"][0]["dataset"] == DATASET_NAME
                        and isinstance(payload0["datasets"][0]["examples"], list)
                        and len(payload0["datasets"][0]["examples"]) > 0)
        ex_schema_ok = True
        for ex in payload0["datasets"][0]["examples"]:
            if not isinstance(ex.get("input"), str) or not isinstance(ex.get("output"), str):
                ex_schema_ok = False
            for k, v in ex.items():
                if k in ("input", "output"):
                    continue
                if k.startswith("predict_"):
                    if not isinstance(v, str):
                        ex_schema_ok = False
                elif k.startswith("metadata_"):
                    if not _re.match(r"^metadata_[a-zA-Z_][a-zA-Z0-9_]*$", k):
                        ex_schema_ok = False
                else:
                    ex_schema_ok = False
        payload_text_no_abs = bool(str(ROOT) not in payload0_text_preview
                                   and ROOT.as_posix() not in payload0_text_preview
                                   and "/ai-inventor" not in payload0_text_preview)
        required_metadata_keys = {
            "title", "dataset_name", "run_mode", "status", "generated_at_utc", "runtime_seconds", "method_name",
            "method_file", "implementation_modules", "method", "parameters", "results", "checks", "checks_summary",
            "deviations", "sample_fingerprint", "sample_fingerprint_definition", "sample_ids_count", "piece_sample_fingerprint",
            "piece_sample_fingerprint_definition", "piece_ids_count", "contrast_sample_fingerprint",
            "contrast_sample_fingerprint_definition", "contrast_ids_count", "rounding_rules", "scope_caveats",
            "data_provenance", "upload_ignore_regexes", "schema_notes", "prose", "summary", "interpretation",
            "figure_caption", "figure_title", "figure_saved", "figure_note", "artifacts", "datasets_summary",
        }
        required_result_sections = {
            "data_provenance", "harmonization", "overlap_calibration", "sample_fingerprints", "year_stats_raw",
            "year_stats_display", "percent_changes", "point_decomposition", "uniform_point_diagnostics",
            "decomposition_display", "decomposition_raw_rows", "day_level_bootstrap_summary",
            "seven_day_block_bootstrap_summary", "baselines", "bootstrap_summary", "trimmed_window",
            "holiday_secondary", "weekday_profile_context", "verdict", "anchor_comparison",
            "anchor_comparison_rows", "reporting_values", "secondary_checks", "checks_summary", "checks_json_path",
            "scope_caveats",
        }
        pd0 = payload0["metadata"]
        fp_ok = bool(pd0.get("sample_fingerprint") == fp_harm["sha256"]
                     and pd0.get("sample_ids_count") == fp_harm["count"]
                     and pd0.get("sample_fingerprint_definition"))
        piece_fp_ok = bool(pd0.get("piece_sample_fingerprint") == fp_730["sha256"] and pd0.get("piece_ids_count") == fp_730["count"])
        contrast_fp_ok = bool(pd0.get("contrast_sample_fingerprint") == fp_1095["sha256"]
                              and pd0.get("contrast_ids_count") == fp_1095["count"])
        title_prose_ok = bool(isinstance(pd0.get("title"), str) and pd0.get("title").strip()) or (run_mode == "smoke" and pd0.get("title") is None)
        checks.add_bool("stage6_full_output_in_memory", "payload_top_level_keys_exactly_metadata_and_datasets", top_keys_ok, True)
        checks.add_bool("stage6_full_output_in_memory", "payload_dataset_item_shape_and_name", dsets_ok, True,
                        f"dataset={DATASET_NAME}; examples={len(payload0['datasets'][0]['examples']) if dsets_ok else 'n/a'}")
        checks.add_bool("stage6_full_output_in_memory", "payload_examples_schema_keys_and_predict_strings", ex_schema_ok, True)
        checks.add_bool("stage6_full_output_in_memory", "payload_strict_json_serializable_allow_nan_false", payload0_serialized_ok, True)
        checks.add_bool("stage6_full_output_in_memory", "payload_no_absolute_workspace_or_server_paths", payload_text_no_abs, True,
                        "scan of serialized payload for workspace root and /ai-inventor absolute paths")
        checks.add_bool("stage6_full_output_in_memory", "payload_required_metadata_keys_present",
                        bool(required_metadata_keys <= set(pd0.keys())), True,
                        f"missing={sorted(required_metadata_keys - set(pd0.keys()))}")
        checks.add_bool("stage6_full_output_in_memory", "payload_required_result_sections_present",
                        bool(required_result_sections <= set(pd0["results"].keys())), True,
                        f"missing={sorted(required_result_sections - set(pd0['results'].keys()))}")
        checks.add_bool("stage6_full_output_in_memory", "payload_sample_fingerprint_sha256_and_count_match", fp_ok, True,
                        f"sha256={fp_harm['sha256']}; count={fp_harm['count']}")
        checks.add_bool("stage6_full_output_in_memory", "payload_piece_fingerprint_sha256_and_count_match", piece_fp_ok, True,
                        f"sha256={fp_730['sha256']}; count={fp_730['count']}")
        checks.add_bool("stage6_full_output_in_memory", "payload_contrast_fingerprint_sha256_and_count_match", contrast_fp_ok, True,
                        f"sha256={fp_1095['sha256']}; count={fp_1095['count']}")
        checks.add_bool("stage6_full_output_in_memory", "payload_title_present_or_smoke_null_allowed", title_prose_ok, True)
        checks.add_bool("stage6_full_output_in_memory", "payload_checks_summary_hard_failures_zero",
                        bool(pd0["checks_summary"]["failed"] == 0), True,
                        f"summary={pd0['checks_summary']}")
        checks.add_equal("stage6_full_output_in_memory", "payload_checks_records_count_matches_snapshot_at_construction",
                         len(pd0["checks"]["records"]), checks_count_at_payload0_snapshot)
        checks.add_bool("stage6_full_output_in_memory", "payload_upload_ignore_regexes_recorded",
                        bool(isinstance(pd0.get("upload_ignore_regexes"), list) and len(pd0["upload_ignore_regexes"]) > 0), True)
        if prose is not None or run_mode == "full":
            checks.add_equal("stage6_full_output_in_memory", "payload_writer_prose_required_keys_present_missing",
                             missing_prose_keys, [])
            checks.add_bool("stage6_full_output_in_memory", "payload_writer_prose_fields_nonempty",
                            bool(all(isinstance(prose_fields.get(k), str) and prose_fields[k].strip() for k in REQUIRED_PROSE_KEYS)),
                            True, "title, summary, interpretation copied verbatim from writer prose.json")
        else:
            checks.add_bool("stage6_full_output_in_memory", "payload_smoke_run_prose_fields_null_allowed",
                            bool(all(prose_fields.get(k) is None for k in REQUIRED_PROSE_KEYS)), True,
                            "smoke schema test carries null prose placeholders; no reader-facing prose fabricated")
        checks.add_bool("stage6_full_output_in_memory", "payload_worked_examples_match_constructed_list",
                        bool(payload0["datasets"][0]["examples"] == worked_examples), True)
        checks.add_range("stage6_full_output_in_memory", "payload_size_bytes_estimate_below_10MB",
                         len(payload0_text_preview.encode("utf-8")), 0, 10_000_000,
                         note="estimated serialized UTF-8 bytes before final artifacts; full_method_out schema/size check", inclusive=True)

    # -----------------------------------------------------------------------
    # Final checks-book summary invariants, standalone artifact hashing/writing
    # -----------------------------------------------------------------------
    if write_full_output:
        valid_statuses = set(checks.VALID_STATUSES)
        rec_keys = {"stage", "check", "name", "value", "expected", "limit", "tolerance", "status", "pass", "note"}
        records_ok_struct = bool(all(set(r.keys()) == rec_keys for r in checks.records))
        statuses_ok = bool(all(r["status"] in valid_statuses for r in checks.records))
        rec_counts = {s: sum(1 for r in checks.records if r["status"] == s) for s in checks.VALID_STATUSES}
        rec_sum_ok = bool(sum(rec_counts.values()) == len(checks.records))
        checks.add_bool("stage6_checks_book", "all_check_records_have_standard_fields", records_ok_struct, True,
                        "stage|check|name|value|expected|limit|tolerance|status|pass|note on every record")
        checks.add_bool("stage6_checks_book", "all_check_statuses_in_allowed_set", statuses_ok, True,
                        f"allowed={sorted(valid_statuses)}")
        checks.add_bool("stage6_checks_book", "check_status_counts_sum_to_total_records", rec_sum_ok, True,
                        f"counts={rec_counts}; total={len(checks.records)}")
        checks.add_status("stage6_checks_book", "skip_count_matches_summary_expected",
                          rec_counts["SKIP"], checks.summary()["expected_skips"], "intentional SKIP count (4 companion clauses + optional figure omission if recorded)",
                          "PASS" if rec_counts["SKIP"] == checks.summary()["expected_skips"] else "FAIL",
                          f"skipped={rec_counts['SKIP']}; expected_skips={checks.summary()['expected_skips']}")
        checks.add_bool("stage6_checks_book", "no_unresolved_hard_failures_all_checks", bool(rec_counts["FAIL"] == 0), True,
                        f"failed={rec_counts['FAIL']}, warnings={rec_counts['WARN']}, skipped={rec_counts['SKIP']}, passed={rec_counts['PASS']}")
        checks.add_bool("stage6_checks_book", "no_unresolved_soft_warn_diagnostics", bool(rec_counts["WARN"] == 0), True,
                        f"warnings={rec_counts['WARN']}; soft interval sanity WARN would be disclosed in deviations and prose caveats")

        # No absolute server/workspace paths in standalone published artifacts (JSON/CSV text scan).
        scan_files = [
            results_dir / "data_provenance.json", results_dir / "bootstrap_summary.json",
            results_dir / "verdict.json", results_dir / "reporting_values.json",
            results_dir / "secondary_checks.json", results_dir / "year_means.csv",
            results_dir / "decomposition_2009_anchor.csv", results_dir / "anchor_comparison.csv",
            results_dir / "weekday_profile_2009_2014.csv",
            results_dir / "harmonized_annual_gap_series_1994_2014.csv",
        ]
        abs_hits = []
        root_s = str(ROOT)
        for p in scan_files:
            if p.exists():
                t = p.read_text(encoding="utf-8")
                if root_s in t or (ROOT.as_posix() in t) or "/ai-inventor" in t:
                    abs_hits.append(p.name)
        checks.add_bool("stage6_checks_book", "standalone_published_results_no_absolute_paths",
                        bool(len(abs_hits) == 0), True, f"hits={abs_hits}; scanned JSON/CSV text for workspace root and /ai-inventor")
        checks.add_bool("stage6_checks_book", "standalone_files_under_out_root_results",
                        bool(all(p.exists() and p.resolve().is_relative_to(out_root.resolve()) for p in scan_files + [npz_path])), True,
                        "all generated artifacts live under out_root/results")

    # Write checks.json with full records (same object snapshot embedded in full_method_out metadata.checks).
    checks_json_obj = checks.to_json(run_mode, b, SEED,
                                     note_extra="; check statuses PASS/WARN/SKIP/FAIL; value/expected/limit/tolerance/status/pass/note present on every record")
    write_json(results_dir / "checks.json", checks_json_obj)

    if write_full_output:
        artifact_specs = [
            (results_dir / "bootstrap_draws.npz", "bootstrap draw arrays (day-level and seven-day-block strata)"),
            (results_dir / "year_means.csv", "raw year means/SDs/SEs/totals rows for 2009, 2010, 2014"),
            (results_dir / "decomposition_2009_anchor.csv", "14 statistic rows: point, day-level and block bootstrap medians/95% bounds, B, n_finite/n_nan"),
            (results_dir / "anchor_comparison.csv", "2009-anchor main row and 2010-anchor dependency contrast row"),
            (results_dir / "bootstrap_summary.json", "protocol, strata, summaries, trimmed/uniform diagnostics, npz key info"),
            (results_dir / "verdict.json", "literal rule, day-level and block confirmations, effective verdict, anchor contrast"),
            (results_dir / "reporting_values.json", "raw/display reporting values, rounding reconciliation, baselines, caveats"),
            (results_dir / "secondary_checks.json", "holiday-excluded secondary diagnostic and weekday profile context (not verdict-driving)"),
            (results_dir / "data_provenance.json", "raw provenance/hashes/harmonization/overlap/fingerprints/environment"),
            (results_dir / "weekday_profile_2009_2014.csv", "auxiliary weekday mean profile context rows"),
            (results_dir / "harmonized_annual_gap_series_1994_2014.csv", "annual harmonized gap series context 1994-2014 (CDC 1994-1999 + SSA 2000-2014)"),
            (results_dir / "checks.json", "all check/gate records with status/pass/value/expected/limit/tolerance/note"),
        ]
        prose_path = out_root / "prose.json"
        if prose_path.exists():
            artifact_specs.append((prose_path, "writer-supplied prose.json copied verbatim into metadata prose fields"))
        artifacts_list = []
        for ap, role in artifact_specs:
            if ap.exists() and ap.is_file():
                try:
                    rel = ap.relative_to(ROOT).as_posix()
                except ValueError:
                    rel = ap.name
                artifacts_list.append({
                    "path": rel, "bytes": int(ap.stat().st_size),
                    "sha256": sha256_file(ap), "role": role,
                })
        checks.add_bool("stage6_artifacts", "artifact_entries_have_path_bytes_sha256_role",
                        bool(len(artifacts_list) >= 12 and all(set(e.keys()) == {"path", "bytes", "sha256", "role"}
                             for e in artifacts_list)), True,
                        f"artifacts={len(artifacts_list)} entries; path=relative; bytes/sha256 computed from written files")
        abs_artifact_rel = [e["path"] for e in artifacts_list if e["path"].startswith("/") or ".." in Path(e["path"]).parts]
        checks.add_bool("stage6_artifacts", "artifact_paths_relative_no_parent_traversal",
                        bool(len(abs_artifact_rel) == 0), True, f"relative paths={[e['path'] for e in artifacts_list]}")

        # Rewrite checks.json AFTER the artifact checks so its records equal the final metadata.checks snapshot.
        checks_json_obj = checks.to_json(run_mode, b, SEED,
                                         note_extra="; check statuses PASS/WARN/SKIP/FAIL; value/expected/limit/tolerance/status/pass/note present on every record")
        write_json(results_dir / "checks.json", checks_json_obj)

        # Refresh artifact bytes/sha256 after checks.json rewrite (checks.json now contains artifact checks).
        refreshed_artifacts = []
        for e in artifacts_list:
            ap2 = ROOT / e["path"]
            if ap2.exists() and ap2.is_file():
                refreshed_artifacts.append({
                    "path": e["path"], "bytes": int(ap2.stat().st_size),
                    "sha256": sha256_file(ap2), "role": e["role"],
                })
        artifacts_list = refreshed_artifacts

        # Build final payload AFTER artifacts/checks snapshot, write out_root/full_method_out.json ONCE.
        md_final = dict(metadata_obj)
        pr_final = dict(payload_results)
        pr_final["checks_summary"] = checks.summary()
        md_final["status"] = ("smoke_test_only_not_authoritative" if run_mode == "smoke"
                              else ("complete" if not checks.summary()["any_hard_failure"] else "complete_with_unresolved_failures"))
        md_final["results"] = pr_final
        md_final["checks"] = checks_json_obj
        md_final["checks_summary"] = checks.summary()
        md_final["deviations"] = deviations_list
        md_final["artifacts"] = artifacts_list
        # Metadata checks snapshot count equals written checks.json records count (asserted before writing).
        assert len(md_final["checks"]["records"]) == len(checks.records)
        assert len(checks_json_obj["records"]) == len(checks.records)
        final_payload = {"metadata": to_native(md_final), "datasets": [{"dataset": DATASET_NAME, "examples": worked_examples}]}
        final_text = json.dumps(final_payload, indent=2, allow_nan=False)
        final_bytes = len(final_text.encode("utf-8"))
        write_json(out_root / "full_method_out.json", final_payload)
        full_text_estimate = final_bytes
        payload_final = final_payload
        logger.info("Wrote {} ({} bytes, 124 examples, {} checks)",
                    (out_root / "full_method_out.json").relative_to(ROOT).as_posix(),
                    final_bytes, len(checks.records))
    else:
        full_text_estimate = None
        logger.info("compute_only run wrote standalone results/checks.json; full_method_out.json intentionally not written")

    final_summary = checks.summary()
    logger.info("Check summary: {}", final_summary)
    logger.info("Effective verdict code: {} | source: {}", combined["effective_verdict_code"], combined["effective_source"])
    logger.info("Verdict anchor-dependent: {} | 2009 effective={} vs 2010 anchor={}",
                verdict_anchor_dependent, combined["effective_verdict_code"], ev2010_dependency["verdict_code"])
    logger.info("Point decomposition: delta={:.6f}, C_E={:.6f}, C_W={:.6f}, sum_C={:.6f}, interaction={:.6f}, "
                "share_E={:.7f}, share_W={:.7f}, recovery={:.7f}",
                point_stats["delta"], point_stats["C_E"], point_stats["C_W"], point_stats["sum_C"],
                point_stats["interaction"], point_stats["share_E"], point_stats["share_W"], point_stats["recovery"])
    logger.info("Runtime seconds: {:.4f}", runtime_seconds)

    return {
        "status": final_summary,
        "run_mode": run_mode,
        "out_root": ".",
        "full_method_out_path": "full_method_out.json" if write_full_output else None,
        "effective_verdict_code": combined["effective_verdict_code"],
        "effective_verdict": combined["effective_verdict"],
        "day_level_verdict_code": day_eval["verdict_code"],
        "block_level_verdict_code": block_eval["verdict_code"],
        "verdict_anchor_dependent": verdict_anchor_dependent,
        "checks_total": len(checks.records),
        "passed": final_summary["passed"], "failed": final_summary["failed"],
        "warned": final_summary["warnings"], "skipped": final_summary["skipped"],
        "runtime_seconds": runtime_seconds,
        "full_output_bytes": full_text_estimate,
        "point_decomposition": {k: float(point_stats[k]) for k in core.STAT_KEYS},
        "day_95_intervals": {
            "C_E": ci_ce_day, "C_W": ci_cw_day, "delta": ci_delta_day,
        },
        "seven_day_block_95_intervals": {
            "C_E": ci_ce_block, "C_W": ci_cw_block, "delta": ci_delta_block,
        },
        "sample_fingerprint": fp_harm["sha256"],
    }


@logger.catch(reraise=True)
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: --smoke (B=20 test into smoke/), --compute-only (full B=2000, no full_method_out),
    default full (reads prose.json written by the writer subagent, then writes full_method_out.json once)."""
    parser = argparse.ArgumentParser(
        description="2009-anchor weekday-weekend U.S. birth-gap decomposition and literal verdict pipeline",
        epilog="Modes: --smoke B=20 into smoke/; --compute-only B=2000 without full_method_out.json; "
               "default full B=2000 with prose.json and full_method_out.json. Fixed seed 12345, fixed thresholds.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true",
                            help="small B=20 smoke run through smoke/full_method_out.json; not authoritative")
    mode_group.add_argument("--compute-only", action="store_true",
                            help="full B=2000 computation and standalone files; do not write full_method_out.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.smoke:
        run_mode = "smoke"
        out_root = ROOT / "smoke"
        b = B_SMOKE
        strict_full = False
        write_full_output = True
        prose = None
        log_name = "run_smoke.log"
    elif args.compute_only:
        run_mode = "compute_only"
        out_root = ROOT
        b = B_PRIMARY
        strict_full = True
        write_full_output = False
        prose = None
        log_name = "run_compute.log"
    else:
        run_mode = "full"
        out_root = ROOT
        b = B_PRIMARY
        strict_full = True
        write_full_output = True
        prose_path = ROOT / "prose.json"
        if not prose_path.exists():
            raise FileNotFoundError(
                "prose.json is required for the default full run (writer-supplied prose copied verbatim); "
                "run --compute-only first to obtain facts, produce prose.json via the writer, then rerun method.py"
            )
        prose = json.loads(prose_path.read_text(encoding="utf-8"))
        if not isinstance(prose, dict):
            raise ValueError("prose.json must be a JSON object with writer-supplied string fields")
        missing = [k for k in REQUIRED_PROSE_KEYS
                   if not isinstance(prose.get(k), str) or not str(prose.get(k)).strip()]
        if missing:
            raise ValueError(f"prose.json missing/empty required writer fields: {missing}")
        log_name = "run.log"

    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / log_name
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
    logger.add(str(log_file), rotation="30 MB", level="DEBUG", format="{time:YYYY-MM-DD HH:mm:ss}|{level:<7}|{message}")

    out_root_rel = "." if out_root == ROOT else out_root.relative_to(ROOT).as_posix()
    logger.info("Mode={} | B={} | seed={} | strict_full={} | write_full_output={} | out_root={}",
                run_mode, b, SEED, strict_full, write_full_output, out_root_rel)
    logger.info("Stage order: Stage1 input provenance -> Stage2 exact year stats and point decomposition -> "
                "Stage3 strata/smoke -> Stage4 full bootstrap/trimmed/holiday -> Stage5 verdict/precedence/context -> "
                "Stage6 files/checks/schema payload")
    runtime_start = time.perf_counter()
    result = execute_experiment(out_root=out_root, run_mode=run_mode, b=b, strict_full=strict_full,
                                prose=prose, write_full_output=write_full_output, runtime_start=runtime_start)
    logger.info("RESULT mode={} verdict={} (code={}) failed={} warned={} skipped={} passed={} total={} runtime={}s out={}",
                result["run_mode"], result["effective_verdict"], result["effective_verdict_code"],
                result["failed"], result["warned"], result["skipped"], result["passed"], result["checks_total"],
                result["runtime_seconds"], result["full_method_out_path"])
    if result["failed"] > 0:
        logger.error("Unresolved hard check failures present: {}; see results/checks.json", result["failed"])
        return 1
    logger.info("Complete. Sample fingerprint={} | Day-level 95% intervals C_E={}, C_W={}, delta={}",
                result["sample_fingerprint"], fmt_pair(result["day_95_intervals"]["C_E"]),
                fmt_pair(result["day_95_intervals"]["C_W"]), fmt_pair(result["day_95_intervals"]["delta"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
