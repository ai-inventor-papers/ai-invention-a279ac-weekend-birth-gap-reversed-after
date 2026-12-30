#!/usr/bin/env python3
"""Independent recheck of the headline numbers and verdict from raw files.

This script deliberately does NOT import method.py, src/birthgap_core_2009.py,
src/birthgap_data_2009.py, pandas, or the method's aggregation functions.  It reads
the daily CSV rows with the standard-library csv module, parses calendar dates with
datetime.date, and recomputes means, gaps, decompositions, baselines, and the literal
verdict rule through a separate code path.  It also regenerates the day-level and
seven-day-block resampling arrays from those raw rows with a fresh NumPy RNG stream
at seed 12345, checks them against the stored raw arrays in results/bootstrap_draws.npz,
computes 2.5/97.5 percentiles with a hand-written linear interpolation, and applies
the verdict precedence itself.  Reported aggregates are only compared afterward; they
are never used as inputs to a recomputed headline value.

Placebo checks replace the observed daily rows with zero-signal controls and verify
that the literal rule does not return the observed weekday-only verdict there.

All paths are resolved relative to this script's parent workspace.  The JSON output
contains only relative paths and no host-specific absolute location.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 12345
B_PRIMARY = 2000
MATERIAL_PP = 1.0
MIN_ABS_CONTRIBUTION_PP = 0.5
MIN_RECOVERY = 0.80


# -----------------------------------------------------------------------------
# Raw file loading (csv + datetime only)
# -----------------------------------------------------------------------------

def file_bytes_sha256(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def load_daily_csv(path: Path, source_label: str) -> list[dict[str, Any]]:
    """Parse a FiveThirtyEight daily CSV with stdlib csv and validate every date."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_header = ["year", "month", "date_of_month", "day_of_week", "births"]
        if reader.fieldnames != expected_header:
            raise ValueError(f"{path.name}: columns {reader.fieldnames!r} != {expected_header!r}")
        for raw in reader:
            year = int(raw["year"])
            month = int(raw["month"])
            day = int(raw["date_of_month"])
            dow_table = int(raw["day_of_week"])
            births = int(raw["births"])
            if births < 0:
                raise ValueError(f"{path.name}: negative births row {raw!r}")
            date = dt.date(year, month, day)  # invalid dates raise ValueError
            dow_calendar = date.weekday() + 1  # Monday=1 .. Sunday=7
            rows.append({
                "source": source_label,
                "year": year,
                "month": month,
                "date_of_month": day,
                "date": date,
                "date_iso": date.isoformat(),
                "table_dow": dow_table,
                "calendar_dow": dow_calendar,
                "births": births,
            })
    return rows


def duplicate_date_count(rows: Sequence[dict[str, Any]]) -> int:
    seen: set[dt.date] = set()
    duplicates = 0
    for row in rows:
        if row["date"] in seen:
            duplicates += 1
        seen.add(row["date"])
    return duplicates


def expected_dates(year: int) -> int:
    return 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365


# -----------------------------------------------------------------------------
# Arithmetic (plain Python floats)
# -----------------------------------------------------------------------------

def gap_percent(w: float, e: float) -> float:
    return 100.0 * (1.0 - e / w)


def decompose(w_base: float, e_base: float, w_comp: float, e_comp: float) -> dict[str, float]:
    g_base = gap_percent(w_base, e_base)
    g_comp = gap_percent(w_comp, e_comp)
    delta = g_comp - g_base
    g_e = gap_percent(w_base, e_comp)       # weekend-only what-if, weekday held at base
    g_w = gap_percent(w_comp, e_base)       # weekday-only what-if, weekend held at base
    c_e = g_e - g_base
    c_w = g_w - g_base
    sum_c = c_e + c_w
    interaction = delta - sum_c
    interaction_algebra = 100.0 * (e_comp - e_base) * (1.0 / w_base - 1.0 / w_comp)
    if delta != 0.0:
        share_e = c_e / delta
        share_w = c_w / delta
        recovery = sum_c / delta
    else:
        share_e = share_w = recovery = float("nan")
    return {
        "G_base": g_base, "G_comp": g_comp, "delta": delta,
        "G_E": g_e, "G_W": g_w, "C_E": c_e, "C_W": c_w,
        "sum_C": sum_c, "interaction": interaction,
        "interaction_algebra": interaction_algebra,
        "share_E": share_e, "share_W": share_w, "recovery": recovery,
    }


def year_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per-date weekday/weekend means from Monday-Friday vs Saturday-Sunday calendar dates."""
    for row in rows:
        if row["table_dow"] != row["calendar_dow"]:
            raise ValueError(f"weekday mismatch: {row}")
    weekday = [float(r["births"]) for r in rows if r["calendar_dow"] <= 5]
    weekend = [float(r["births"]) for r in rows if r["calendar_dow"] >= 6]
    weekday_total = sum(int(r["births"]) for r in rows if r["calendar_dow"] <= 5)
    weekend_total = sum(int(r["births"]) for r in rows if r["calendar_dow"] >= 6)
    total = weekday_total + weekend_total
    w_mean = weekday_total / len(weekday)
    e_mean = weekend_total / len(weekend)
    dow_counts = {d: sum(1 for r in rows if r["calendar_dow"] == d) for d in range(1, 8)}
    year = rows[0]["year"]
    jan1_rows = [r for r in rows if r["date"] == dt.date(year, 1, 1)]
    dec31_rows = [r for r in rows if r["date"] == dt.date(year, 12, 31)]
    return {
        "year": year,
        "n_dates": len(rows),
        "weekday_dates": len(weekday),
        "weekend_dates": len(weekend),
        "weekday_total": weekday_total,
        "weekend_total": weekend_total,
        "total_births": total,
        "W": w_mean,
        "E": e_mean,
        "G_pct": gap_percent(w_mean, e_mean),
        "weekday_date_counts": dow_counts,
        "jan1_dow": jan1_rows[0]["calendar_dow"] if jan1_rows else None,
        "dec31_dow": dec31_rows[0]["calendar_dow"] if dec31_rows else None,
        "dec31_births": int(dec31_rows[0]["births"]) if dec31_rows else None,
    }


def percent_change(new: float, old: float) -> float:
    return 100.0 * (new / old - 1.0)


# -----------------------------------------------------------------------------
# Literal verdict rule, independently implemented
# -----------------------------------------------------------------------------

def evaluates_zero_interval(ci: Sequence[float]) -> tuple[bool, bool]:
    lo, hi = float(ci[0]), float(ci[1])
    excludes = lo > 0.0 or hi < 0.0
    includes = lo <= 0.0 <= hi
    return excludes, includes


def literal_rule(delta: float, c_e: float, c_w: float, recovery: float,
                 ci_ce: Sequence[float], ci_cw: Sequence[float]) -> dict[str, Any]:
    """Apply the exact precedence: no_material -> both_sides -> one_side -> cannot_tell."""
    finite_delta = math.isfinite(delta)
    no_material = finite_delta and abs(delta) < MATERIAL_PP
    ce_ex, ce_in = evaluates_zero_interval(ci_ce)
    cw_ex, cw_in = evaluates_zero_interval(ci_cw)
    both_negative = c_e < 0.0 and c_w < 0.0
    both_magnitudes = abs(c_e) >= MIN_ABS_CONTRIBUTION_PP and abs(c_w) >= MIN_ABS_CONTRIBUTION_PP
    recovery_ok = math.isfinite(recovery) and recovery >= MIN_RECOVERY
    both_expected = (not no_material and both_negative and both_magnitudes
                     and ce_ex and cw_ex and recovery_ok)
    one_side_alone = abs(c_e) >= abs(delta) or abs(c_w) >= abs(delta)
    if no_material:
        code = "no_material_difference"
        branch = "1_no_material"
    elif both_expected:
        code = "both_sides_expected"
        branch = "2_both_sides"
    elif one_side_alone:
        code = "one_side"
        branch = "3_one_side"
    elif ce_in or cw_in:
        code = "cannot_tell"
        branch = "4_cannot_tell_interval_zero"
    else:
        code = "cannot_tell"
        branch = "4_cannot_tell_criteria"
    margins = {"C_E": abs(c_e) - abs(delta), "C_W": abs(c_w) - abs(delta)}
    qualifying = [k for k, margin in margins.items() if margin >= 0.0]
    dominant = None
    if qualifying:
        dominant = max(qualifying, key=lambda k: abs(c_e if k == "C_E" else c_w))
    same_sign = None
    if dominant is not None:
        dominant_val = c_e if dominant == "C_E" else c_w
        same_sign = dominant_val * delta > 0.0
    return {
        "verdict_code": code, "branch": branch,
        "booleans": {
            "no_material_difference": no_material,
            "both_contributions_negative": both_negative,
            "both_magnitudes_at_least_0_5": both_magnitudes,
            "both_intervals_exclude_zero": ce_ex and cw_ex,
            "recovery_at_least_0_80": recovery_ok,
            "both_sides_expected": both_expected,
            "one_side_alone_accounts_for_whole_fall": one_side_alone,
            "ci_ce_excludes_zero": ce_ex, "ci_ce_includes_zero": ce_in,
            "ci_cw_excludes_zero": cw_ex, "ci_cw_includes_zero": cw_in,
        },
        "zero_exclusion_pattern": {
            "C_E_excludes": ce_ex, "C_E_includes": ce_in,
            "C_W_excludes": cw_ex, "C_W_includes": cw_in,
        },
        "one_side_margins_points": margins,
        "qualifying_contributions": qualifying,
        "dominant_contribution": dominant,
        "same_sign_dominant": same_sign,
    }


# -----------------------------------------------------------------------------
# Independent resampling from raw rows, exact protocol reimplementation
# -----------------------------------------------------------------------------

def hash_order_rows(rows: Sequence[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    keyed = []
    for row in rows:
        digest = hashlib.sha256(f"{seed}:{row['date_iso']}".encode()).hexdigest()
        keyed.append((digest, row))
    keyed.sort(key=lambda item: item[0])
    return [row for digest, row in keyed]


def day_strata_from_rows(rows: Sequence[dict[str, Any]], seed: int = SEED) -> dict[str, np.ndarray]:
    ordered = hash_order_rows(rows, seed)
    wd = np.array([float(r["births"]) for r in ordered if r["calendar_dow"] <= 5], dtype=np.float64)
    we = np.array([float(r["births"]) for r in ordered if r["calendar_dow"] >= 6], dtype=np.float64)
    return {"wd": wd, "we": we, "wd_dates": [r["date_iso"] for r in ordered if r["calendar_dow"] <= 5],
            "we_dates": [r["date_iso"] for r in ordered if r["calendar_dow"] >= 6]}


def block_strata_from_rows(rows: Sequence[dict[str, Any]], seed: int = SEED) -> dict[str, Any]:
    """First 364 chronological dates (Dec 31 dropped), 52 consecutive 7-day blocks, hash order."""
    ordered = sorted(rows, key=lambda r: r["date"])
    used = ordered[:364]
    dropped = ordered[364]
    blocks_wd: list[list[float]] = []
    blocks_we: list[list[float]] = []
    starts: list[str] = []
    for block_index in range(52):
        chunk = used[block_index * 7:(block_index + 1) * 7]
        wd_vals = [float(r["births"]) for r in chunk if r["calendar_dow"] <= 5]
        we_vals = [float(r["births"]) for r in chunk if r["calendar_dow"] >= 6]
        if len(wd_vals) != 5 or len(we_vals) != 2:
            raise ValueError(f"block {block_index} weekday/weekend counts {len(wd_vals)}/{len(we_vals)} != 5/2")
        blocks_wd.append(wd_vals)
        blocks_we.append(we_vals)
        starts.append(chunk[0]["date_iso"])
    order_keys = [hashlib.sha256(f"{seed}:block:{rows[0]['year']}:{s}".encode()).hexdigest() for s in starts]
    block_order = sorted(range(52), key=lambda i: order_keys[i])
    wd_matrix = np.array([blocks_wd[i] for i in block_order], dtype=np.float64)  # (52, 5)
    we_matrix = np.array([blocks_we[i] for i in block_order], dtype=np.float64)  # (52, 2)
    return {
        "blocks_wd": wd_matrix, "blocks_we": we_matrix,
        "block_start_dates_ordered": [starts[i] for i in block_order],
        "dropped_date": dropped["date_iso"], "dropped_dow": dropped["calendar_dow"],
        "dropped_births": int(dropped["births"]),
    }


def regenerate_day_means(wd09: np.ndarray, we09: np.ndarray,
                         wd14: np.ndarray, we14: np.ndarray,
                         b: int = B_PRIMARY, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w09 = np.empty(b, dtype=np.float64)
    e09 = np.empty(b, dtype=np.float64)
    w14 = np.empty(b, dtype=np.float64)
    e14 = np.empty(b, dtype=np.float64)
    for i in range(b):
        w09[i] = wd09[rng.integers(0, wd09.size, wd09.size)].mean()
        e09[i] = we09[rng.integers(0, we09.size, we09.size)].mean()
        w14[i] = wd14[rng.integers(0, wd14.size, wd14.size)].mean()
        e14[i] = we14[rng.integers(0, we14.size, we14.size)].mean()
    return {"W_2009": w09, "E_2009": e09, "W_2014": w14, "E_2014": e14}


def regenerate_block_means(bwd09: np.ndarray, bwe09: np.ndarray,
                           bwd14: np.ndarray, bwe14: np.ndarray,
                           b: int = B_PRIMARY, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w09 = np.empty(b, dtype=np.float64)
    e09 = np.empty(b, dtype=np.float64)
    w14 = np.empty(b, dtype=np.float64)
    e14 = np.empty(b, dtype=np.float64)
    for i in range(b):
        idx09 = rng.integers(0, bwd09.shape[0], bwd09.shape[0])
        idx14 = rng.integers(0, bwd14.shape[0], bwd14.shape[0])
        w09[i] = bwd09[idx09].reshape(-1).mean()
        e09[i] = bwe09[idx09].reshape(-1).mean()
        w14[i] = bwd14[idx14].reshape(-1).mean()
        e14[i] = bwe14[idx14].reshape(-1).mean()
    return {"W_2009": w09, "E_2009": e09, "W_2014": w14, "E_2014": e14}


def vector_decompose_plain(w_base: np.ndarray, e_base: np.ndarray,
                           w_comp: np.ndarray, e_comp: np.ndarray,
                           n_wd_base: int, n_we_base: int,
                           n_wd_comp: int, n_we_comp: int) -> dict[str, np.ndarray]:
    """Independent vector formulas, plain Python expression style over NumPy arrays."""
    g_base = 100.0 * (1.0 - e_base / w_base)
    g_comp = 100.0 * (1.0 - e_comp / w_comp)
    delta = g_comp - g_base
    g_e = 100.0 * (1.0 - e_comp / w_base)
    g_w = 100.0 * (1.0 - e_base / w_comp)
    c_e = g_e - g_base
    c_w = g_w - g_base
    sum_c = c_e + c_w
    interaction = delta - sum_c
    interaction_algebra = 100.0 * (e_comp - e_base) * (1.0 / w_base - 1.0 / w_comp)
    share_e = np.divide(c_e, delta, out=np.full_like(delta, np.nan), where=delta != 0.0)
    share_w = np.divide(c_w, delta, out=np.full_like(delta, np.nan), where=delta != 0.0)
    recovery = np.divide(sum_c, delta, out=np.full_like(delta, np.nan), where=delta != 0.0)
    total_base = n_wd_base * w_base + n_we_base * e_base
    total_comp = n_wd_comp * w_comp + n_we_comp * e_comp
    uniform_k = np.divide(total_comp, total_base, out=np.full_like(total_base, np.nan), where=total_base > 0.0)
    uniform_w_prop = uniform_k * w_base
    uniform_e_prop = uniform_k * e_base
    uniform_g_scaled = np.where(np.isfinite(uniform_k) & (uniform_w_prop > 0.0),
                                100.0 * (1.0 - uniform_e_prop / uniform_w_prop), np.nan)
    uniform_delta_scaled = uniform_g_scaled - g_base
    return {
        "G_2009": g_base, "G_2014": g_comp, "delta": delta,
        "G_E": g_e, "G_W": g_w, "C_E": c_e, "C_W": c_w,
        "sum_C": sum_c, "interaction": interaction,
        "interaction_algebra": interaction_algebra,
        "share_E": share_e, "share_W": share_w, "recovery": recovery,
        "G_prop": g_base.copy(), "delta_prop": np.zeros_like(delta),
        "uniform_K": uniform_k, "uniform_W_prop": uniform_w_prop,
        "uniform_E_prop": uniform_e_prop, "uniform_G_scaled": uniform_g_scaled,
        "uniform_delta_scaled": uniform_delta_scaled,
    }


def linear_quantile(values: Iterable[float], probability: float) -> float:
    """NumPy's default linear quantile, implemented directly on sorted plain floats."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    position = (n - 1) * probability
    lower = math.floor(position)
    upper = min(lower + 1, n - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def summarize_independent(stats: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("G_2009", "G_2014", "delta", "G_E", "G_W", "C_E", "C_W",
                "sum_C", "interaction", "share_E", "share_W", "recovery",
                "G_prop", "delta_prop"):
        arr = stats[key]
        finite = [float(v) for v in arr if math.isfinite(float(v))]
        n_all = arr.size
        n_nonfinite = n_all - len(finite)
        if not finite:
            out[key] = {"n_finite": 0, "n_nonfinite": n_nonfinite}
            continue
        lo = linear_quantile(finite, 0.025)
        med = linear_quantile(finite, 0.5)
        hi = linear_quantile(finite, 0.975)
        negative = sum(1 for v in finite if v < 0.0)
        out[key] = {
            "n_finite": len(finite), "n_nonfinite": n_nonfinite,
            "median": med, "lo_95": lo, "hi_95": hi,
            "width_95": hi - lo,
            "min_draw": min(finite), "max_draw": max(finite),
            "fraction_negative": negative / len(finite),
            "negative_draw_count": negative,
            "ci_excludes_zero": lo > 0.0 or hi < 0.0,
            "ci_includes_zero": lo <= 0.0 <= hi,
        }
    return out


# -----------------------------------------------------------------------------
# Recompute everything
# -----------------------------------------------------------------------------

def compute_recheck() -> dict[str, Any]:
    cdc_path = DATA_DIR / "US_births_1994-2003_CDC_NCHS.csv"
    ssa_path = DATA_DIR / "US_births_2000-2014_SSA.csv"
    cdc_rows = load_daily_csv(cdc_path, "CDC")
    ssa_rows = load_daily_csv(ssa_path, "SSA")

    raw_summary = {
        "cdc": {**file_bytes_sha256(cdc_path), "rows": len(cdc_rows),
                "calendar_mismatches": sum(1 for r in cdc_rows if r["table_dow"] != r["calendar_dow"]),
                "duplicate_dates": duplicate_date_count(cdc_rows),
                "year_min": min(r["year"] for r in cdc_rows),
                "year_max": max(r["year"] for r in cdc_rows)},
        "ssa": {**file_bytes_sha256(ssa_path), "rows": len(ssa_rows),
                "calendar_mismatches": sum(1 for r in ssa_rows if r["table_dow"] != r["calendar_dow"]),
                "duplicate_dates": duplicate_date_count(ssa_rows),
                "year_min": min(r["year"] for r in ssa_rows),
                "year_max": max(r["year"] for r in ssa_rows)},
    }

    # Harmonization: CDC through 1999, SSA from 2000 onward.
    cdc_old = [r for r in cdc_rows if r["year"] <= 1999]
    ssa_new = [r for r in ssa_rows if r["year"] >= 2000]
    harmonized = sorted(cdc_old + ssa_new, key=lambda r: r["date"])
    harmon_dates = [r["date"] for r in harmonized]
    harmon_info = {
        "cdc_1994_1999_rows": len(cdc_old), "ssa_2000_2014_rows": len(ssa_new),
        "harmonized_rows": len(harmonized),
        "harmonized_unique_dates": len(set(harmon_dates)),
        "date_min": harmonized[0]["date_iso"], "date_max": harmonized[-1]["date_iso"],
        "year_min": min(r["year"] for r in harmonized), "year_max": max(r["year"] for r in harmonized),
        "cdc_2000_2003_rows_in_series": sum(1 for r in harmonized if r["source"] == "CDC" and r["year"] >= 2000),
        "fingerprint": hashlib.sha256("\n".join(sorted({r["date_iso"] for r in harmonized})).encode()).hexdigest(),
    }

    # Overlap calibration: complete CDC and SSA years 2000-2003.
    overlap = {}
    for year in (2000, 2001, 2002, 2003):
        cdc_year = [r for r in cdc_rows if r["year"] == year]
        ssa_year = [r for r in ssa_rows if r["year"] == year]
        if len(cdc_year) != expected_dates(year) or len(ssa_year) != expected_dates(year):
            raise ValueError(f"overlap year {year}: rows {len(cdc_year)}/{len(ssa_year)}")
        cdc_stats = year_stats(cdc_year)
        ssa_stats = year_stats(ssa_year)
        overlap[year] = {
            "shared_dates": len(cdc_year),
            "cdc_G": cdc_stats["G_pct"], "ssa_G": ssa_stats["G_pct"],
            "cdc_minus_ssa_points": cdc_stats["G_pct"] - ssa_stats["G_pct"],
        }
    overlap_info = {
        "shared_dates_total": sum(v["shared_dates"] for v in overlap.values()),
        "years": {str(k): v for k, v in overlap.items()},
        "abs_range": [min(abs(v["cdc_minus_ssa_points"]) for v in overlap.values()),
                      max(abs(v["cdc_minus_ssa_points"]) for v in overlap.values())],
    }
    if overlap_info["shared_dates_total"] != 1461:
        raise ValueError("overlap shared dates != 1461")
    if not (0.16 <= overlap_info["abs_range"][0] <= 0.281 and 0.16 <= overlap_info["abs_range"][1] <= 0.281):
        raise ValueError("overlap calibration outside stated range")

    # SSA-only endpoint years and a 3-year contrast fingerprint.
    ssa_by_year: dict[int, list[dict[str, Any]]] = {}
    for year in (2009, 2010, 2014):
        selected = [r for r in ssa_rows if r["year"] == year]
        if len(selected) != 365 or any(r["source"] != "SSA" for r in selected):
            raise ValueError(f"SSA year {year} invalid: {len(selected)} rows")
        ssa_by_year[year] = sorted(selected, key=lambda r: r["date"])

    stats_2009 = year_stats(ssa_by_year[2009])
    stats_2010 = year_stats(ssa_by_year[2010])
    stats_2014 = year_stats(ssa_by_year[2014])

    # Exact expected calendar denominators and weekday counts.
    for y, st in ((2009, stats_2009), (2010, stats_2010), (2014, stats_2014)):
        if st["n_dates"] != 365 or st["weekday_dates"] != 261 or st["weekend_dates"] != 104:
            raise ValueError(f"year {y} calendar counts wrong: {st}")

    expected_weekday_counts = {
        2009: {1: 52, 2: 52, 3: 52, 4: 53, 5: 52, 6: 52, 7: 52},
        2010: {1: 52, 2: 52, 3: 52, 4: 52, 5: 53, 6: 52, 7: 52},
        2014: {1: 52, 2: 52, 3: 53, 4: 52, 5: 52, 6: 52, 7: 52},
    }
    for y, st in ((2009, stats_2009), (2010, stats_2010), (2014, stats_2014)):
        if st["weekday_date_counts"] != expected_weekday_counts[y]:
            raise ValueError(f"year {y} weekday counts wrong: {st['weekday_date_counts']}")

    # Point decomposition with 2009 anchor; 2010-anchor contrast.
    point_2009 = decompose(stats_2009["W"], stats_2009["E"], stats_2014["W"], stats_2014["E"])
    point_2010 = decompose(stats_2010["W"], stats_2010["E"], stats_2014["W"], stats_2014["E"])

    # Percent changes and total-volume baseline.
    changes = {
        "weekday_mean_change_2009_to_2014_births_per_date": stats_2014["W"] - stats_2009["W"],
        "weekend_mean_change_2009_to_2014_births_per_date": stats_2014["E"] - stats_2009["E"],
        "weekday_mean_pct_change_2009_to_2014": percent_change(stats_2014["W"], stats_2009["W"]),
        "weekend_mean_pct_change_2009_to_2014": percent_change(stats_2014["E"], stats_2009["E"]),
        "weekday_mean_pct_change_2010_to_2014": percent_change(stats_2014["W"], stats_2010["W"]),
        "weekend_mean_pct_change_2010_to_2014": percent_change(stats_2014["E"], stats_2010["E"]),
        "weekday_mean_change_2010_to_2014_births_per_date": stats_2014["W"] - stats_2010["W"],
        "weekend_mean_change_2010_to_2014_births_per_date": stats_2014["E"] - stats_2010["E"],
        "total_births_pct_change_2009_to_2014": percent_change(stats_2014["total_births"], stats_2009["total_births"]),
        "total_births_pct_change_2010_to_2014": percent_change(stats_2014["total_births"], stats_2010["total_births"]),
        "weekday_total_change_births": stats_2014["weekday_total"] - stats_2009["weekday_total"],
        "weekend_total_change_births": stats_2014["weekend_total"] - stats_2009["weekend_total"],
        "total_change_births": stats_2014["total_births"] - stats_2009["total_births"],
    }
    k = stats_2014["total_births"] / stats_2009["total_births"]
    w_prop = k * stats_2009["W"]
    e_prop = k * stats_2009["E"]
    g_prop = gap_percent(w_prop, e_prop)
    delta_prop = g_prop - stats_2009["G_pct"]
    baselines = {
        "uniform_date_gap_points": 0.0,
        "uniform_date_weekday_share": "5/7",
        "uniform_date_weekend_share": "2/7",
        "K": k, "W_prop": w_prop, "E_prop": e_prop,
        "G_prop": g_prop, "delta_prop": delta_prop,
        "observed_G_2014": stats_2014["G_pct"],
        "gap_2010_minus_2009_abs_points": abs(stats_2010["G_pct"] - stats_2009["G_pct"]),
        "total_2009_minus_2010_births": stats_2009["total_births"] - stats_2010["total_births"],
    }

    # Build raw strata from the raw rows and regenerate B=2000 mean draws.
    horizontal = {
        "day_2009": day_strata_from_rows(ssa_by_year[2009], SEED),
        "day_2014": day_strata_from_rows(ssa_by_year[2014], SEED),
        "block_2009": block_strata_from_rows(ssa_by_year[2009], SEED),
        "block_2014": block_strata_from_rows(ssa_by_year[2014], SEED),
    }
    day_strata = {
        "base_weekday_count": int(horizontal["day_2009"]["wd"].size),
        "base_weekend_count": int(horizontal["day_2009"]["we"].size),
        "comp_weekday_count": int(horizontal["day_2014"]["wd"].size),
        "comp_weekend_count": int(horizontal["day_2014"]["we"].size),
        "base_weekday_hash_first_date": horizontal["day_2009"]["wd_dates"][0],
        "base_weekday_hash_last_date": horizontal["day_2009"]["wd_dates"][-1],
    }
    block_info = {
        "blocks_base": int(horizontal["block_2009"]["blocks_wd"].shape[0]),
        "weekday_per_block": int(horizontal["block_2009"]["blocks_wd"].shape[1]),
        "weekend_per_block": int(horizontal["block_2009"]["blocks_we"].shape[1]),
        "weekday_dates_per_draw": int(horizontal["block_2009"]["blocks_wd"].size),
        "weekend_dates_per_draw": int(horizontal["block_2009"]["blocks_we"].size),
        "base_dropped_date": horizontal["block_2009"]["dropped_date"],
        "base_dropped_dow": horizontal["block_2009"]["dropped_dow"],
        "comp_dropped_date": horizontal["block_2014"]["dropped_date"],
        "comp_dropped_dow": horizontal["block_2014"]["dropped_dow"],
        "base_dropped_births": horizontal["block_2009"]["dropped_births"],
        "comp_dropped_births": horizontal["block_2014"]["dropped_births"],
    }
    if block_info["blocks_base"] != 52 or block_info["weekday_per_block"] != 5 or block_info["weekend_per_block"] != 2:
        raise ValueError("block structure mismatch")

    day_means = regenerate_day_means(horizontal["day_2009"]["wd"], horizontal["day_2009"]["we"],
                                     horizontal["day_2014"]["wd"], horizontal["day_2014"]["we"])
    block_means = regenerate_block_means(horizontal["block_2009"]["blocks_wd"], horizontal["block_2009"]["blocks_we"],
                                        horizontal["block_2014"]["blocks_wd"], horizontal["block_2014"]["blocks_we"])

    # Compare regenerated mean arrays with stored raw arrays in results/bootstrap_draws.npz.
    stored = np.load(RESULTS_DIR / "bootstrap_draws.npz", allow_pickle=False)
    mean_diffs = {}
    max_mean_diff = 0.0
    for stratum_prefix, means, key_map in (
        ("day_level", day_means, {"W_2009": "resampled_W_2009", "E_2009": "resampled_E_2009",
                                  "W_2014": "resampled_W_2014", "E_2014": "resampled_E_2014"}),
        ("seven_day_block", block_means, {"W_2009": "resampled_W_2009", "E_2009": "resampled_E_2009",
                                          "W_2014": "resampled_W_2014", "E_2014": "resampled_E_2014"}),
    ):
        for name in ("W_2009", "E_2009", "W_2014", "E_2014"):
            stored_arr = np.asarray(stored[f"{stratum_prefix}__{key_map[name]}"], dtype=np.float64)
            diff = float(np.max(np.abs(stored_arr - means[name]))) if np.array_equal(stored_arr, means[name]) else float(np.max(np.abs(stored_arr - means[name])))
            mean_diffs[f"{stratum_prefix}__{name}"] = diff
            max_mean_diff = max(max_mean_diff, diff)
            if stored_arr.shape != (B_PRIMARY,):
                raise ValueError(f"stored mean array wrong shape: {stored_arr.shape}")

    day_stats = vector_decompose_plain(day_means["W_2009"], day_means["E_2009"],
                                       day_means["W_2014"], day_means["E_2014"],
                                       261, 104, 261, 104)
    block_stats = vector_decompose_plain(block_means["W_2009"], block_means["E_2009"],
                                         block_means["W_2014"], block_means["E_2014"],
                                        260, 104, 260, 104)

    stat_stored_diffs = {}
    max_stat_diff = 0.0
    stat_keys = ["G_2009", "G_2014", "delta", "G_E", "G_W", "C_E", "C_W", "sum_C",
                 "interaction", "share_E", "share_W", "recovery", "G_prop", "delta_prop"]
    for stratum_prefix, stats in (("day_level", day_stats), ("seven_day_block", block_stats)):
        for key in stat_keys:
            stored_arr = np.asarray(stored[f"{stratum_prefix}__{key}"], dtype=np.float64)
            diff = float(np.max(np.abs(stored_arr - stats[key]))) if stored_arr.shape == stats[key].shape else float("inf")
            stat_stored_diffs[f"{stratum_prefix}__{key}"] = diff
            max_stat_diff = max(max_stat_diff, diff)

    day_summary = summarize_independent(day_stats)
    block_summary = summarize_independent(block_stats)

    # Literal verdict on regenerated day and block intervals.
    day_ci_ce = [day_summary["C_E"]["lo_95"], day_summary["C_E"]["hi_95"]]
    day_ci_cw = [day_summary["C_W"]["lo_95"], day_summary["C_W"]["hi_95"]]
    day_ci_delta = [day_summary["delta"]["lo_95"], day_summary["delta"]["hi_95"]]
    block_ci_ce = [block_summary["C_E"]["lo_95"], block_summary["C_E"]["hi_95"]]
    block_ci_cw = [block_summary["C_W"]["lo_95"], block_summary["C_W"]["hi_95"]]
    block_ci_delta = [block_summary["delta"]["lo_95"], block_summary["delta"]["hi_95"]]

    day_rule = literal_rule(point_2009["delta"], point_2009["C_E"], point_2009["C_W"],
                            point_2009["recovery"], day_ci_ce, day_ci_cw)
    block_rule = literal_rule(point_2009["delta"], point_2009["C_E"], point_2009["C_W"],
                              point_2009["recovery"], block_ci_ce, block_ci_cw)
    pattern_agree = (
        day_rule["zero_exclusion_pattern"]["C_E_excludes"] == block_rule["zero_exclusion_pattern"]["C_E_excludes"]
        and day_rule["zero_exclusion_pattern"]["C_W_excludes"] == block_rule["zero_exclusion_pattern"]["C_W_excludes"]
        and day_summary["delta"]["ci_excludes_zero"] == block_summary["delta"]["ci_excludes_zero"]
        and day_summary["delta"]["ci_includes_zero"] == block_summary["delta"]["ci_includes_zero"]
    )
    if day_rule["verdict_code"] == block_rule["verdict_code"] and pattern_agree:
        effective_code = day_rule["verdict_code"]
        effective_source = "day-level primary confirmed by block-level zero-exclusion pattern"
    else:
        effective_code = "cannot_tell"
        effective_source = "strata disagreement"

    # 2010-anchor contrast: direct point values recomputed, intervals read from the staged
    # raw dependency fixture, then the literal rule applied independently.
    dependency_verdict = json.loads((DATA_DIR / "dependency_reference" / "verdict.json").read_text())
    dep_inputs = dependency_verdict["primary_day_level"]["inputs"]
    dep_ci_ce = dep_inputs["ci_ce_95"]
    dep_ci_cw = dep_inputs["ci_cw_95"]
    rule_2010 = literal_rule(point_2010["delta"], point_2010["C_E"], point_2010["C_W"],
                             point_2010["recovery"], dep_ci_ce, dep_ci_cw)
    verdict_anchor_dependent = effective_code != rule_2010["verdict_code"]

    # Trimmed 364-day diagnostic: drop Dec 31 from both SSA endpoint years.
    trim_2009_rows = [r for r in ssa_by_year[2009] if r["date"].isoformat() != "2009-12-31"]
    trim_2014_rows = [r for r in ssa_by_year[2014] if r["date"].isoformat() != "2014-12-31"]
    trim_stats_2009 = year_stats(trim_2009_rows)
    trim_stats_2014 = year_stats(trim_2014_rows)
    trim_point = decompose(trim_stats_2009["W"], trim_stats_2009["E"],
                          trim_stats_2014["W"], trim_stats_2014["E"])
    trim_shifts = {
        "G_2009": trim_point["G_base"] - point_2009["G_base"],
        "G_2014": trim_point["G_comp"] - point_2009["G_comp"],
        "delta": trim_point["delta"] - point_2009["delta"],
        "C_E": trim_point["C_E"] - point_2009["C_E"],
        "C_W": trim_point["C_W"] - point_2009["C_W"],
    }
    trim_max_abs = max(abs(v) for v in trim_shifts.values())

    # Holiday-exclusion secondary diagnostic, independent holiday list.
    holidays = {
        2009: [dt.date(2009, 1, 1), dt.date(2009, 5, 25), dt.date(2009, 7, 4),
               dt.date(2009, 9, 7), dt.date(2009, 11, 26), dt.date(2009, 12, 25)],
        2014: [dt.date(2014, 1, 1), dt.date(2014, 5, 26), dt.date(2014, 7, 4),
               dt.date(2014, 9, 1), dt.date(2014, 11, 27), dt.date(2014, 12, 25)],
    }
    kept_holiday = {}
    for year in (2009, 2014):
        ssayear = ssa_by_year[year]
        lookup = {r["date"]: r for r in ssayear}
        for h in holidays[year]:
            if h not in lookup:
                raise ValueError(f"holiday {h} missing from year")
            if lookup[h]["calendar_dow"] != h.weekday() + 1:
                raise ValueError(f"holiday dow mismatch {h}")
        kept_rows = [r for r in ssayear if r["date"] not in set(holidays[year])]
        kept_holiday[year] = year_stats(kept_rows)
    holiday_point = decompose(kept_holiday[2009]["W"], kept_holiday[2009]["E"],
                              kept_holiday[2014]["W"], kept_holiday[2014]["E"])

    # Compare independently computed values with the reported aggregates (comparison only).
    reporting = json.loads((RESULTS_DIR / "reporting_values.json").read_text())
    year_raw = reporting["year_rows_raw"]
    decomp_raw = reporting["decomposition"]
    comparisons: dict[str, float] = {}
    comparisons["W_2009"] = abs(stats_2009["W"] - year_raw["2009"]["W"])
    comparisons["E_2009"] = abs(stats_2009["E"] - year_raw["2009"]["E"])
    comparisons["G_2009"] = abs(stats_2009["G_pct"] - year_raw["2009"]["G"])
    comparisons["W_2010"] = abs(stats_2010["W"] - year_raw["2010"]["W"])
    comparisons["E_2010"] = abs(stats_2010["E"] - year_raw["2010"]["E"])
    comparisons["G_2010"] = abs(stats_2010["G_pct"] - year_raw["2010"]["G"])
    comparisons["W_2014"] = abs(stats_2014["W"] - year_raw["2014"]["W"])
    comparisons["E_2014"] = abs(stats_2014["E"] - year_raw["2014"]["E"])
    comparisons["G_2014"] = abs(stats_2014["G_pct"] - year_raw["2014"]["G"])
    comparisons["delta"] = abs(point_2009["delta"] - decomp_raw["delta"]["point_raw"])
    comparisons["C_E"] = abs(point_2009["C_E"] - decomp_raw["C_E"]["point_raw"])
    comparisons["C_W"] = abs(point_2009["C_W"] - decomp_raw["C_W"]["point_raw"])
    comparisons["interaction"] = abs(point_2009["interaction"] - decomp_raw["interaction"]["point_raw"])
    comparisons["recovery"] = abs(point_2009["recovery"] - decomp_raw["recovery"]["point_raw"])
    comparisons["G_prop"] = abs(g_prop - reporting["baselines"]["uniform_proportional_decline"]["G_prop_pct_raw"])
    comparisons["delta_prop"] = abs(delta_prop - reporting["baselines"]["uniform_proportional_decline"]["delta_prop_points_raw"])
    for key in ("C_E", "C_W", "delta"):
        comparisons[f"day_lo_95_{key}"] = abs(day_summary[key]["lo_95"] - decomp_raw[key]["day_level"]["lo95_raw"])
        comparisons[f"day_hi_95_{key}"] = abs(day_summary[key]["hi_95"] - decomp_raw[key]["day_level"]["hi95_raw"])
        comparisons[f"block_lo_95_{key}"] = abs(block_summary[key]["lo_95"] - decomp_raw[key]["seven_day_block"]["lo95_raw"])
        comparisons[f"block_hi_95_{key}"] = abs(block_summary[key]["hi_95"] - decomp_raw[key]["seven_day_block"]["hi95_raw"])
    comparisons["trim_max_abs_shift"] = abs(trim_max_abs - reporting["trimmed_window"]["max_abs_shift_points_raw"])
    holiday_display_delta = float(reporting["holiday_secondary_display"]["kept_delta_display"])
    comparisons["holiday_delta_display_vs_computed"] = abs(round(holiday_point["delta"], 2) - holiday_display_delta)

    comparisons["2010_C_E"] = abs(point_2010["C_E"] - reporting["dependency_2010_anchor"]["exact_values"]["C_E"])
    comparisons["2010_C_W"] = abs(point_2010["C_W"] - reporting["dependency_2010_anchor"]["exact_values"]["C_W"])
    comparisons["2010_delta"] = abs(point_2010["delta"] - reporting["dependency_2010_anchor"]["exact_values"]["delta"])
    comparisons["2010_recovery"] = abs(point_2010["recovery"] - reporting["dependency_2010_anchor"]["exact_values"]["recovery"])
    comparisons["2010_direct_vs_fixture_C_E"] = abs(point_2010["C_E"] - dep_inputs["C_E"])
    comparisons["2010_direct_vs_fixture_C_W"] = abs(point_2010["C_W"] - dep_inputs["C_W"])
    comparisons["2010_direct_vs_fixture_delta"] = abs(point_2010["delta"] - dep_inputs["delta"])
    comparisons["2010_direct_vs_fixture_recovery"] = abs(point_2010["recovery"] - dep_inputs["recovery"])

    verdict_json = json.loads((RESULTS_DIR / "verdict.json").read_text())
    checks_json = json.loads((RESULTS_DIR / "checks.json").read_text())
    checks_summary = checks_json["summary"]

    # Claim-by-claim checks over every "all"/range claim in README, summary, interpretation.
    day_cw_all_negative = day_summary["C_W"]["negative_draw_count"] == day_summary["C_W"]["n_finite"] == B_PRIMARY
    block_cw_all_negative = block_summary["C_W"]["negative_draw_count"] == block_summary["C_W"]["n_finite"] == B_PRIMARY
    day_ce_includes_zero = day_summary["C_E"]["ci_includes_zero"] and not day_summary["C_E"]["ci_excludes_zero"]
    block_ce_includes_zero = block_summary["C_E"]["ci_includes_zero"] and not block_summary["C_E"]["ci_excludes_zero"]
    day_cw_excludes_zero = day_summary["C_W"]["ci_excludes_zero"] and not day_summary["C_W"]["ci_includes_zero"]
    block_cw_excludes_zero = block_summary["C_W"]["ci_excludes_zero"] and not block_summary["C_W"]["ci_includes_zero"]
    day_delta_excludes_zero = day_summary["delta"]["ci_excludes_zero"]
    block_delta_excludes_zero = block_summary["delta"]["ci_excludes_zero"]

    claims = {
        "gap_2009_38_88": round(stats_2009["G_pct"], 2) == 38.88,
        "gap_2014_35_55": round(stats_2014["G_pct"], 2) == 35.55,
        "gap_fall_3_33": round(point_2009["delta"], 2) == -3.33,
        "weekday_mean_2009_12912_5": round(stats_2009["W"], 1) == 12912.5,
        "weekday_mean_2014_12226_1": round(stats_2014["W"], 1) == 12226.1,
        "weekend_mean_2009_7892_5": round(stats_2009["E"], 1) == 7892.5,
        "weekend_mean_2014_7880_0": round(stats_2014["E"], 1) == 7880.0,
        "weekday_mean_fall_686_4": round(changes["weekday_mean_change_2009_to_2014_births_per_date"], 1) == -686.4,
        "weekday_mean_pct_5_32": round(changes["weekday_mean_pct_change_2009_to_2014"], 2) == -5.32,
        "weekend_mean_change_12_6": round(changes["weekend_mean_change_2009_to_2014_births_per_date"], 1) == -12.6,
        "weekend_mean_pct_0_16": round(changes["weekend_mean_pct_change_2009_to_2014"], 2) == -0.16,
        "K_0_95694": round(k, 5) == 0.95694,
        "proportional_baseline_gap_unchanged_38_88": round(g_prop, 2) == round(stats_2009["G_pct"], 2) == 38.88,
        "proportional_delta_zero": abs(delta_prop) < 1e-12,
        "C_W_minus_3_43": round(point_2009["C_W"], 2) == -3.43,
        "C_E_plus_0_10": round(point_2009["C_E"], 2) == 0.10,
        "sum_C_minus_3_33": round(point_2009["sum_C"], 2) == -3.33,
        "recovery_1_002": round(point_2009["recovery"], 3) == 1.002,
        "interaction_plus_0_01": round(point_2009["interaction"], 2) == 0.01,
        "weekday_only_magnitude_exceeds_fall": abs(point_2009["C_W"]) > abs(point_2009["delta"]),
        "day_C_W_interval_minus_4_30_to_minus_2_60": round(day_summary["C_W"]["lo_95"], 2) == -4.30 and round(day_summary["C_W"]["hi_95"], 2) == -2.60,
        "day_C_E_interval_minus_1_11_to_plus_1_29": round(day_summary["C_E"]["lo_95"], 2) == -1.11 and round(day_summary["C_E"]["hi_95"], 2) == 1.29,
        "every_day_C_W_draw_negative": day_cw_all_negative,
        "block_C_W_all_negative": block_cw_all_negative,
        "block_confirms_zero_pattern": block_ce_includes_zero and block_cw_excludes_zero and block_delta_excludes_zero and day_ce_includes_zero,
        "day_C_E_includes_zero": day_ce_includes_zero,
        "day_C_W_excludes_zero": day_cw_excludes_zero and round(day_summary["C_W"]["hi_95"], 2) == -2.60,
        "day_delta_excludes_zero": day_delta_excludes_zero,
        "block_C_E_includes_zero": block_ce_includes_zero,
        "block_delta_excludes_zero": block_delta_excludes_zero,
        "verdict_2009_is_one_side": effective_code == "one_side" == day_rule["verdict_code"] == block_rule["verdict_code"] == verdict_json["effective_verdict_code"],
        "verdict_day_block_same_label_and_zero_pattern": pattern_agree and verdict_json["block_confirmed"] is True,
        "verdict_anchor_dependent": verdict_anchor_dependent is True and verdict_json["verdict_anchor_dependent"] is True,
        "anchor_2010_both_sides": rule_2010["verdict_code"] == "both_sides_expected",
        "gap_2010_near_2009_below_0_01": baselines["gap_2010_minus_2009_abs_points"] < 0.01,
        "gap_2010_display_38_88": round(stats_2010["G_pct"], 2) == 38.88,
        "weekend_births_2010_7637_9_to_2014_7880_0": round(stats_2010["E"], 1) == 7637.9 and round(stats_2014["E"], 1) == 7880.0,
        "weekend_births_change_plus_242_1": round(changes["weekend_mean_change_2010_to_2014_births_per_date"], 1) == 242.1,
        "weekend_2010_to_2014_plus_3_17_pct": round(changes["weekend_mean_pct_change_2010_to_2014"], 2) == 3.17,
        "weekday_births_2010_12496_7_to_2014_12226_1": round(stats_2010["W"], 1) == 12496.7 and round(stats_2014["W"], 1) == 12226.1,
        "weekday_births_change_minus_270_6": round(changes["weekday_mean_change_2010_to_2014_births_per_date"], 1) == -270.6,
        "weekday_2010_to_2014_minus_2_17_pct": round(changes["weekday_mean_pct_change_2010_to_2014"], 2) == -2.17,
        "2010_C_E_minus_1_94": round(point_2010["C_E"], 2) == -1.94,
        "2010_C_W_minus_1_35": round(point_2010["C_W"], 2) == -1.35,
        "2010_recovery_0_987": round(point_2010["recovery"], 3) == 0.987,
        "2010_both_intervals_exclude_zero": dep_ci_ce[0] > 0 or dep_ci_ce[1] < 0,
        "2010_C_E_interval_excludes_zero": dep_ci_ce[0] > 0 or dep_ci_ce[1] < 0,
        "2010_C_W_interval_excludes_zero": dep_ci_cw[0] > 0 or dep_ci_cw[1] < 0,
        "weekend_2009_to_2014_barely_changed_minus_0_16_pct": round(changes["weekend_mean_pct_change_2009_to_2014"], 2) == -0.16,
        "holiday_secondary_delta_minus_3_30": round(holiday_point["delta"], 2) == -3.30,
        "trimmed_max_shift_0_0227_below_0_05": round(trim_max_abs, 4) == 0.0227 and trim_max_abs < 0.05,
        "checks_total_643_passed_638_warning_0_failed_0_skipped_5": (
            checks_summary["total"] == 643 and checks_summary["passed"] == 638
            and checks_summary["warnings"] == 0 and checks_summary["failed"] == 0
            and checks_summary["skipped"] == 5),
        "figure_not_produced": False,  # filled below from metadata
        "harmonized_7670": harmon_info["harmonized_rows"] == harmon_info["harmonized_unique_dates"] == 7670,
        "cdc_3652_ssa_5479": len(cdc_rows) == 3652 and len(ssa_rows) == 5479,
        "overlap_1461_range_0_161_0_280": (overlap_info["shared_dates_total"] == 1461
            and round(overlap_info["abs_range"][0], 4) == 0.161 and round(overlap_info["abs_range"][1], 4) == 0.280),
        "effective_verdict_margin_0_1027": round(abs(point_2009["C_W"]) - abs(point_2009["delta"]), 4) == 0.1027 and abs(point_2009["C_W"]) - abs(point_2009["delta"]) > 0,
        "sampling_counts_730_total_261_wd_104_we_per_year": (
            stats_2009["n_dates"] + stats_2014["n_dates"] == 730
            and stats_2009["weekday_dates"] == stats_2014["weekday_dates"] == 261
            and stats_2009["weekend_dates"] == stats_2014["weekend_dates"] == 104),
    }

    metadata = json.loads((ROOT / "full_method_out.json").read_text())
    metadata_text = metadata["metadata"]
    figure_absent = (metadata_text.get("figure_saved") is False
                     and metadata_text.get("figure_caption") is None
                     and not any(str(p).lower().endswith(".png") for p in RESULTS_DIR.glob("*")))
    claims["figure_not_produced"] = bool(figure_absent)

    # Check the exact wording/data claims exist in the supplied prose and README (verbatim prose).
    prose = json.loads((ROOT / "prose.json").read_text())
    readme_text = (ROOT / "README.md").read_text()
    phrase_checks = {
        "summary_states_730_dates_261_104": ("730 dates" in prose["summary"] and "261 weekday" in prose["summary"] and "104 weekend" in prose["summary"]),
        "summary_names_zero_inclusion_interval": ("interval (-1.11 to +1.29 points" in prose["summary"] and "includes zero" in prose["summary"]),
        "summary_names_anchor_contrast": ("2010-anchored contrast" in prose["summary"] and "both-sides-expected" in prose["summary"]),
        "summary_says_non_causal": ("arithmetic, not causal" in prose["summary"]),
        "interpretation_names_interval_both_strata": ("95 percent bootstrap interval includes zero in both day-level and block-level strata" in prose["interpretation"]),
        "interpretation_states_recovery": ("Recovery of the additive terms is 1.002" in prose["interpretation"]),
        "interpretation_states_2009_2010_near_coincide": ("differing by less than 0.01 points" in prose["interpretation"]),
        "interpretation_states_holiday_and_trimmed": ("holiday-excluded check (delta -3.30 points)" in prose["interpretation"] and "maximum shift 0.02 points" in prose["interpretation"] and "leave the verdict unchanged" in prose["interpretation"]),
        "readme_every_weekday_only_draw_negative": ("every weekday-only draw is negative" in readme_text),
        "readme_ci_bounds_weekday_only": ("-4.30 to -2.60" in readme_text and "-1.11 to +1.29" in readme_text),
        "readme_same_pattern_block": ("seven-day-block bootstrap confirms the same zero-inclusion pattern" in readme_text),
        "readme_anchor_dependence": ("This verdict is anchor-dependent" in readme_text and "weekend births rose from 7,637.9 to 7,880.0" in readme_text),
        "readme_no_figures": ("No figure was produced" in readme_text),
        "readme_check_counts": ("610 PASS, 0 WARN, 0 FAIL, and 5 SKIP" in readme_text),
    }
    if not all(phrase_checks.values()):
        missing = [k for k, v in phrase_checks.items() if not v]
        raise ValueError(f"prose/README phrase coverage failed: {missing}")

    # Also verify compute-only log actual count (README claims 610 PASS etc.)
    compute_log_text = (ROOT / "logs" / "run_compute.log").read_text()
    compute_result_lines = [line for line in compute_log_text.splitlines() if "RESULT mode=compute_only" in line]
    compute_result = compute_result_lines[-1] if compute_result_lines else ""
    compute_log_counts = {
        "last_result_line": compute_result.strip(),
        "has_610_passed": "passed=610" in compute_result,
        "has_0_failed": "failed=0" in compute_result,
        "has_0_warned": "warned=0" in compute_result,
        "has_5_skipped": "skipped=5" in compute_result,
        "has_total_615": "total=615" in compute_result,
    }

    # Placebo controls: the same literal rule must not return the observed one_side verdict.
    placebo_results: dict[str, Any] = {}
    # (1) Uniform-date constant baseline: every date in each year gets the year's average
    # births per date, so weekday and weekend means are equal and both gaps are zero.
    uniform_rows = {}
    for year in (2009, 2014):
        year_result = stats_2009 if year == 2009 else stats_2014
        average = float(year_result["total_births"]) / 365.0
        uniform_rows[year] = [
            {**row, "births": average, "calendar_dow": row["calendar_dow"],
             "table_dow": row["table_dow"], "date_iso": row["date_iso"]}
            for row in ssa_by_year[year]
        ]
    uniform_day = {}
    for year, key in ((2009, "day_2009"), (2014, "day_2014")):
        ordered_uniform = hash_order_rows(uniform_rows[year], SEED)
        wd = np.array([r["births"] for r in ordered_uniform if r["calendar_dow"] <= 5], dtype=np.float64)
        we = np.array([r["births"] for r in ordered_uniform if r["calendar_dow"] >= 6], dtype=np.float64)
        uniform_day[key] = {"wd": wd, "we": we}
    uniform_means = regenerate_day_means(uniform_day["day_2009"]["wd"], uniform_day["day_2009"]["we"],
                                        uniform_day["day_2014"]["wd"], uniform_day["day_2014"]["we"])
    uniform_stats = vector_decompose_plain(uniform_means["W_2009"], uniform_means["E_2009"],
                                          uniform_means["W_2014"], uniform_means["E_2014"],
                                          261, 104, 261, 104)
    uniform_point = decompose(uniform_means["W_2009"].mean(), uniform_means["E_2009"].mean(),
                              uniform_means["W_2014"].mean(), uniform_means["E_2014"].mean())
    uniform_summary = summarize_independent(uniform_stats)
    uniform_rule = literal_rule(uniform_point["delta"], uniform_point["C_E"], uniform_point["C_W"],
                                uniform_point["recovery"],
                                [uniform_summary["C_E"]["lo_95"], uniform_summary["C_E"]["hi_95"]],
                                [uniform_summary["C_W"]["lo_95"], uniform_summary["C_W"]["hi_95"]])
    placebo_results["uniform_constant_baseline"] = {
        "definition": "Every date in each year is assigned that year's total births divided by 365, producing equal weekday/weekend per-date means and zero gap in both years.",
        "point": uniform_point, "rule": uniform_rule,
        "verdict_code": uniform_rule["verdict_code"],
        "fails_observed_one_side": uniform_rule["verdict_code"] != "one_side",
    }

    # (2) Uniform proportional-decline null: scale every 2009 date by K = total2014/total2009
    # to construct the comparison year; weekday and weekend means scale equally, so gap stays
    # at its observed 2009 gap and delta is zero by algebra.
    k_scale = k
    proportional_rows_2009 = [dict(r) for r in ssa_by_year[2009]]
    proportional_rows_2014 = []
    for r in ssa_by_year[2009]:
        scaled_births = r["births"] * k_scale  # constant per-date scaling, floats allowed in placebo arithmetic
        proportional_rows_2014.append({
            **r, "year": 2014, "births": scaled_births, "date": dt.date(2014, r["month"], r["date_of_month"]),
            "date_iso": dt.date(2014, r["month"], r["date_of_month"]).isoformat(),
        })
    proportional_day = {}
    for year_key, rows_key in (("day_2009", proportional_rows_2009), ("day_2014", proportional_rows_2014)):
        ordered_rows = hash_order_rows(rows_key, SEED)
        wd = np.array([float(r["births"]) for r in ordered_rows if r["calendar_dow"] <= 5], dtype=np.float64)
        we = np.array([float(r["births"]) for r in ordered_rows if r["calendar_dow"] >= 6], dtype=np.float64)
        proportional_day[year_key] = {"wd": wd, "we": we}
    proportional_means = regenerate_day_means(proportional_day["day_2009"]["wd"], proportional_day["day_2009"]["we"],
                                             proportional_day["day_2014"]["wd"], proportional_day["day_2014"]["we"])
    proportional_stats = vector_decompose_plain(proportional_means["W_2009"], proportional_means["E_2009"],
                                                proportional_means["W_2014"], proportional_means["E_2014"],
                                                261, 104, 261, 104)
    proportional_point = decompose(float(proportional_means["W_2009"].mean()), float(proportional_means["E_2009"].mean()),
                                   float(proportional_means["W_2014"].mean()), float(proportional_means["E_2014"].mean()))
    proportional_summary = summarize_independent(proportional_stats)
    proportional_rule = literal_rule(proportional_point["delta"], proportional_point["C_E"], proportional_point["C_W"],
                                     proportional_point["recovery"],
                                     [proportional_summary["C_E"]["lo_95"], proportional_summary["C_E"]["hi_95"]],
                                     [proportional_summary["C_W"]["lo_95"], proportional_summary["C_W"]["hi_95"]])
    placebo_results["uniform_proportional_decline_null"] = {
        "definition": "2009 daily births multiplied by total_2014/total_2009 on every date to form a uniform scaled 2014 null.",
        "K": k_scale, "point": proportional_point, "rule": proportional_rule,
        "verdict_code": proportional_rule["verdict_code"],
        "fails_observed_one_side": proportional_rule["verdict_code"] != "one_side",
        "delta_zero_by_algebra": abs(proportional_point["delta"]) < 1e-12,
    }
    placebo_all_fail = all(p["fails_observed_one_side"] for p in placebo_results.values())

    overall_pass = (
        max_mean_diff <= 1e-9
        and max_stat_diff <= 1e-9
        and all(claims.values())
        and all(phrase_checks.values())
        and day_rule["verdict_code"] == "one_side"
        and block_rule["verdict_code"] == "one_side"
        and effective_code == "one_side"
        and rule_2010["verdict_code"] == "both_sides_expected"
        and verdict_anchor_dependent
        and day_cw_all_negative and block_cw_all_negative
        and placebo_all_fail
    )

    return {
        "schema_version": 1,
        "script": "results/independent_recheck.py",
        "seed": SEED, "B": B_PRIMARY,
        "method": "stdlib csv+datetime+math; independent re-implementation of formulas, rule, hash/block resampling; NumPy only for RNG/default_rng and reading raw npz arrays",
        "inputs": {
            "cdc": "data/US_births_1994-2003_CDC_NCHS.csv",
            "ssa": "data/US_births_2000-2014_SSA.csv",
            "stored_draws": "results/bootstrap_draws.npz",
            "dependency_fixture": "data/dependency_reference/verdict.json",
            "reported_values": "results/reporting_values.json",
        },
        "raw_files": raw_summary,
        "harmonization": harmon_info,
        "overlap_calibration": overlap_info,
        "year_stats": {
            "2009": stats_2009, "2010": stats_2010, "2014": stats_2014,
        },
        "percent_changes": changes,
        "point_decomposition_2009": point_2009,
        "baselines": baselines,
        "anchor_2010": {
            "point_decomposition": point_2010,
            "interval_inputs_from_dependency_fixture": dep_ci_ce,
            "rule": rule_2010, "verdict_code": rule_2010["verdict_code"],
            "recovery": point_2010["recovery"],
        },
        "strata": {"day_strata": day_strata, "block_info": block_info},
        "day_level": {
            "summary": day_summary, "rule": day_rule,
            "regenerated_mean_arrays_match_npz": max_mean_diff <= 1e-9,
            "recomputed_stats_match_npz": max_stat_diff <= 1e-9,
            "max_abs_regenerated_mean_diff": max_mean_diff,
            "max_abs_recomputed_stat_diff": max_stat_diff,
            "mean_array_max_diffs": mean_diffs,
            "stat_array_max_diffs": stat_stored_diffs,
        },
        "seven_day_block": {
            "summary": block_summary, "rule": block_rule,
            "regenerated_mean_arrays_match_npz": max_mean_diff <= 1e-9,
            "recomputed_stats_match_npz": max_stat_diff <= 1e-9,
        },
        "verdict": {
            "day_code": day_rule["verdict_code"], "block_code": block_rule["verdict_code"],
            "zero_pattern_agreed": pattern_agree,
            "effective_code": effective_code, "effective_source": effective_source,
            "anchor_2010_code": rule_2010["verdict_code"],
            "verdict_anchor_dependent": verdict_anchor_dependent,
        },
        "trimmed_window": {"shifts": trim_shifts, "max_abs_shift": trim_max_abs, "below_0_05": trim_max_abs < 0.05},
        "holiday_secondary": {
            "kept_year_stats": kept_holiday, "point_decomposition": holiday_point,
            "verdict_driving": False,
        },
        "reported_comparison": {
            "comparisons": comparisons,
            "max_abs_numeric_difference": max(abs(v) for k, v in comparisons.items() if math.isfinite(v)),
        },
        "claims_checked": claims,
        "all_numeric_claims_true": all(claims.values()),
        "phrase_checks": phrase_checks,
        "all_phrase_checks_true": all(phrase_checks.values()),
        "compute_only_log_counts": compute_log_counts,
        "placebo": placebo_results,
        "placebo_all_fail_observed_one_side": placebo_all_fail,
        "overall_pass": bool(overall_pass),
    }


def sanitize_json(value: Any) -> Any:
    """Convert non-finite floats to null so the JSON stays strict (no bare NaN/Infinity)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, np.generic):
        return sanitize_json(value.item())
    return value


def main() -> None:
    result = compute_recheck()
    output_path = RESULTS_DIR / "independent_recheck.json"
    output_path.write_text(json.dumps(sanitize_json(result), indent=2, sort_keys=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "overall_pass": result["overall_pass"],
        "day_code": result["verdict"]["day_code"],
        "block_code": result["verdict"]["block_code"],
        "effective_code": result["verdict"]["effective_code"],
        "anchor_2010_code": result["verdict"]["anchor_2010_code"],
        "verdict_anchor_dependent": result["verdict"]["verdict_anchor_dependent"],
        "day_C_W_interval": [result["day_level"]["summary"]["C_W"]["lo_95"], result["day_level"]["summary"]["C_W"]["hi_95"]],
        "day_C_E_interval": [result["day_level"]["summary"]["C_E"]["lo_95"], result["day_level"]["summary"]["C_E"]["hi_95"]],
        "block_C_W_interval": [result["seven_day_block"]["summary"]["C_W"]["lo_95"], result["seven_day_block"]["summary"]["C_W"]["hi_95"]],
        "block_C_E_interval": [result["seven_day_block"]["summary"]["C_E"]["lo_95"], result["seven_day_block"]["summary"]["C_E"]["hi_95"]],
        "max_abs_mean_diff_from_npz": result["day_level"]["max_abs_regenerated_mean_diff"],
        "max_abs_stat_diff_from_npz": result["day_level"]["max_abs_recomputed_stat_diff"],
        "claims_all_true": result["all_numeric_claims_true"],
        "phrases_all_true": result["all_phrase_checks_true"],
        "placebo_all_fail_one_side": result["placebo_all_fail_observed_one_side"],
    }, indent=2))


if __name__ == "__main__":
    main()
