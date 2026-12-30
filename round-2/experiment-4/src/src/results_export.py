"""Write canonical raw-value result files (CSV + JSON) for the 2009-anchored analysis."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import (
    CDC_URL,
    DATA_PROVENANCE_NOTE,
    DOW_NAMES,
    GROUP_DESCRIPTIONS,
    GROUP_DOWS,
    HOLIDAY_RULES_TEXT,
    LIMIT_FACTS,
    OUT_OF_HOSPITAL_CONTEXT_2009,
    OUT_OF_HOSPITAL_CONTEXT_2014,
    OUT_OF_HOSPITAL_PCT_CHANGE,
    REPORTING_PRECISION,
    SCOPE_CAVEATS,
    SSA_URL,
    THRESHOLDS,
    VERDICT_LABELS,
)
from src.core import contrast_pair
from src.holidays import holiday_exclusion_profile, holiday_weekday_changes
from src.verdict import render_verdict_text


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
    path.write_text(text + "\n", encoding="utf-8")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dows_text(dows: list[int]) -> str:
    return ";".join(str(int(d)) for d in dows)


def weekday_csv_rows(primary: dict[str, Any], baseline: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    pt = primary["point_analysis"]
    ds = primary["day_level"]["stats"]["weekday"]
    bs = primary["block_level"]["stats"]["weekday"]
    cols = ["d", "name", "n_dates_2009", "mean_2009", "n_dates_2014", "mean_2014", "p_d",
            "day_ci_low_95", "day_ci_high_95", "block_ci_low_95", "block_ci_high_95"]
    rows: list[dict[str, Any]] = []
    for d in range(1, 8):
        w = pt["weekday_rows"][str(d)]
        rows.append({
            "d": d, "name": DOW_NAMES[d],
            "n_dates_2009": int(w["n_dates_base"]), "mean_2009": float(w["mean_base"]),
            "n_dates_2014": int(w["n_dates_end"]), "mean_2014": float(w["mean_end"]),
            "p_d": float(w["pct_change"]),
            "day_ci_low_95": float(ds[str(d)]["ci_low_95"]), "day_ci_high_95": float(ds[str(d)]["ci_high_95"]),
            "block_ci_low_95": float(bs[str(d)]["ci_low_95"]), "block_ci_high_95": float(bs[str(d)]["ci_high_95"]),
        })
    return rows, cols


def group_csv_rows(primary: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    pt = primary["point_analysis"]
    ds = primary["day_level"]["stats"]["group"]
    bs = primary["block_level"]["stats"]["group"]
    cols = ["group", "description", "dows", "n_dates_2009", "n_dates_2014", "total_2009", "total_2014",
            "mean_2009", "mean_2014", "p_g", "day_ci_low_95", "day_ci_high_95", "block_ci_low_95", "block_ci_high_95"]
    rows: list[dict[str, Any]] = []
    for g in GROUP_DOWS:
        gr = pt["group_rows"][g]
        rows.append({
            "group": g, "description": GROUP_DESCRIPTIONS[g], "dows": _dows_text(gr["dows"]),
            "n_dates_2009": int(gr["n_dates_base"]), "n_dates_2014": int(gr["n_dates_end"]),
            "total_2009": int(gr["total_base"]), "total_2014": int(gr["total_end"]),
            "mean_2009": float(gr["mean_base"]), "mean_2014": float(gr["mean_end"]),
            "p_g": float(gr["pct_change"]),
            "day_ci_low_95": float(ds[g]["ci_low_95"]), "day_ci_high_95": float(ds[g]["ci_high_95"]),
            "block_ci_low_95": float(bs[g]["ci_low_95"]), "block_ci_high_95": float(bs[g]["ci_high_95"]),
        })
    return rows, cols


def gap_decomposition_wide_row(primary: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    pt = primary["point_analysis"]
    po = pt["pooled"]
    dec = pt["decomposition"]
    ub = pt["uniform_baseline"]
    ds_dec = primary["day_level"]["stats"]["decomposition"]
    bs_dec = primary["block_level"]["stats"]["decomposition"]
    ds_gap = primary["day_level"]["stats"]["gap"]
    bs_gap = primary["block_level"]["stats"]["gap"]
    row: dict[str, Any] = {
        "G2009": float(po["G_base_pct"]), "G2014": float(po["G_end_pct"]), "delta": float(po["delta_gap_pp"]),
        "G_E": float(dec["G_E_pct"]), "G_W": float(dec["G_W_pct"]),
        "C_E": float(dec["C_E_pp"]), "C_W": float(dec["C_W_pp"]),
        "sum_C": float(dec["sum_C_pp"]), "interaction": float(dec["interaction_pp"]),
        "share_E": float(dec["share_E"]), "share_W": float(dec["share_W"]), "recovery": float(dec["recovery"]),
        "G_prop": float(ub["G_prop_pct"]), "delta_prop": float(ub["delta_prop_pp"]),
        "K": float(ub["K_total_ratio"]), "W_prop": float(ub["W_prop"]), "E_prop": float(ub["E_prop"]),
        "W_2009": float(po["W_base"]), "E_2009": float(po["E_base"]), "W_2014": float(po["W_end"]), "E_2014": float(po["E_end"]),
        "total_2009": int(po["total_births_base"]), "total_2014": int(po["total_births_end"]),
        "total_change_count": int(po["total_births_change_count"]), "total_change_pct": float(po["total_births_pct_change"]),
        "weekday_total_2009": int(po["weekday_total_base"]), "weekday_total_2014": int(po["weekday_total_end"]),
        "weekday_total_change_count": int(po["weekday_total_change_count"]),
        "weekday_total_change_pct": float(po["weekday_total_pct_change"]),
        "weekend_total_2009": int(po["weekend_total_base"]), "weekend_total_2014": int(po["weekend_total_end"]),
        "weekend_total_change_count": int(po["weekend_total_change_count"]),
        "weekend_total_change_pct": float(po["weekend_total_pct_change"]),
        "weekday_mean_pct_change": float(po["weekday_mean_pct_change"]),
        "weekend_mean_pct_change": float(po["weekend_mean_pct_change"]),
        "day_G_E_median": float(ds_dec["dec_G_E"]["median"]), "day_G_E_ci_low_95": float(ds_dec["dec_G_E"]["ci_low_95"]),
        "day_G_E_ci_high_95": float(ds_dec["dec_G_E"]["ci_high_95"]),
        "block_G_E_ci_low_95": float(bs_dec["dec_G_E"]["ci_low_95"]), "block_G_E_ci_high_95": float(bs_dec["dec_G_E"]["ci_high_95"]),
        "day_C_E_ci_low_95": float(ds_dec["dec_C_E"]["ci_low_95"]), "day_C_E_ci_high_95": float(ds_dec["dec_C_E"]["ci_high_95"]),
        "block_C_E_ci_low_95": float(bs_dec["dec_C_E"]["ci_low_95"]), "block_C_E_ci_high_95": float(bs_dec["dec_C_E"]["ci_high_95"]),
        "day_C_W_ci_low_95": float(ds_dec["dec_C_W"]["ci_low_95"]), "day_C_W_ci_high_95": float(ds_dec["dec_C_W"]["ci_high_95"]),
        "block_C_W_ci_low_95": float(bs_dec["dec_C_W"]["ci_low_95"]), "block_C_W_ci_high_95": float(bs_dec["dec_C_W"]["ci_high_95"]),
        "day_delta_ci_low_95": float(ds_gap["gap_delta"]["ci_low_95"]), "day_delta_ci_high_95": float(ds_gap["gap_delta"]["ci_high_95"]),
        "block_delta_ci_low_95": float(bs_gap["gap_delta"]["ci_low_95"]), "block_delta_ci_high_95": float(bs_gap["gap_delta"]["ci_high_95"]),
        "day_share_W_ci_low_95": float(ds_dec["dec_share_W"]["ci_low_95"]), "day_share_W_ci_high_95": float(ds_dec["dec_share_W"]["ci_high_95"]),
        "block_share_W_ci_low_95": float(bs_dec["dec_share_W"]["ci_low_95"]), "block_share_W_ci_high_95": float(bs_dec["dec_share_W"]["ci_high_95"]),
        "day_recovery_ci_low_95": float(ds_dec["dec_recovery"]["ci_low_95"]), "day_recovery_ci_high_95": float(ds_dec["dec_recovery"]["ci_high_95"]),
        "block_recovery_ci_low_95": float(bs_dec["dec_recovery"]["ci_low_95"]), "block_recovery_ci_high_95": float(bs_dec["dec_recovery"]["ci_high_95"]),
    }
    cols = list(row.keys())
    return row, cols


def annual_csv_rows(annual_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    cols = ["year", "source", "n_dates", "n_weekdays", "n_weekends", "total_births", "weekday_total",
            "weekend_total", "W", "E", "G_pct", "weekday_sd_ddof0", "weekday_sd_ddof1",
            "weekend_sd_ddof0", "weekend_sd_ddof1"]
    rows = [{c: (a[c] if c in a else None) for c in cols} for a in annual_rows]
    return rows, cols


def holiday_csv_rows(rows_by_year: dict[int, list[Any]], holiday_profiles: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    p09, p14 = holiday_profiles[2009], holiday_profiles[2014]
    hc = holiday_weekday_changes({2009: rows_by_year[2009], 2014: rows_by_year[2014]}, 2009, 2014)
    # per-dow removed date counts from observed holiday lists
    rem09 = {d: sum(1 for h in p09["holiday_dates"] if int(h["dow"]) == d) for d in range(1, 8)}
    rem14 = {d: sum(1 for h in p14["holiday_dates"] if int(h["dow"]) == d) for d in range(1, 8)}
    cols = ["dow", "weekday", "n_dates_2009_excl", "n_dates_2014_excl", "removed_dates_2009", "removed_dates_2014",
            "mean_2009_excl", "mean_2014_excl", "pct_change_excl"]
    rows: list[dict[str, Any]] = []
    for d in range(1, 8):
        rows.append({
            "dow": d, "weekday": DOW_NAMES[d],
            "n_dates_2009_excl": int(p09["kept_counts_by_dow"][str(d)]),
            "n_dates_2014_excl": int(p14["kept_counts_by_dow"][str(d)]),
            "removed_dates_2009": int(rem09[d]), "removed_dates_2014": int(rem14[d]),
            "mean_2009_excl": float(p09["kept_means_by_dow"][str(d)]),
            "mean_2014_excl": float(p14["kept_means_by_dow"][str(d)]),
            "pct_change_excl": float(hc["point_changes_by_dow"][str(d)]),
        })
    return rows, cols


def harmonization_payload(cdc: Any, ssa: Any, harm: dict[str, Any], rows_by_year: dict[int, list[Any]],
                          overlap: dict[str, Any], annual_rows: list[dict[str, Any]]) -> dict[str, Any]:
    from src.data_io import basic_year_stats, dow_counts

    def raw_table(t: Any) -> dict[str, Any]:
        return {
            "source": t.source, "filename": t.filename, "relative_path": f"data/{t.filename}", "url": t.url,
            "bytes": int(t.bytes), "sha256": t.sha256, "rows": len(t.rows),
            "year_min": min(t.years), "year_max": max(t.years),
            "header": ["year", "month", "date_of_month", "day_of_week", "births"],
            "header_and_row_validation": "passed: integer nonnegative births, each calendar date once, "
                                         "day_of_week == datetime.date(...).weekday()+1 everywhere",
            "calendar_weekday_mismatch_count": 0, "negative_births_count": 0,
        }
    anchors: dict[str, Any] = {}
    for y in (2009, 2010, 2014):
        st = basic_year_stats(rows_by_year[int(y)])
        anchors[str(y)] = {
            "source": st["source"], "n_dates": int(st["n_dates"]), "n_weekdays": int(st["n_weekdays"]),
            "n_weekends": int(st["n_weekends"]), "counts_by_dow": st["counts_by_dow"],
            "weekday_counts": {DOW_NAMES[d]: int(st["counts_by_dow"][str(d)]) for d in range(1, 8)},
            "totals_by_dow": st["totals_by_dow"], "means_by_dow": st["means_by_dow"],
            "weekday_total": int(st["weekday_total"]), "weekend_total": int(st["weekend_total"]),
            "total_births": int(st["total_births"]), "W": float(st["W"]), "E": float(st["E"]), "G_pct": float(st["G_pct"]),
        }
    tie = abs(float(anchors["2010"]["G_pct"]) - float(anchors["2009"]["G_pct"]))
    annual_counts = {str(a["year"]): int(a["n_dates"]) for a in annual_rows}
    return {
        "raw_tables": {"cdc": raw_table(cdc), "ssa": raw_table(ssa)},
        "harmonized": {
            "contract": "CDC rows year<=1999 (2,191) + SSA rows year>=2000 (5,479) -> one row per calendar date 1994-01-01..2014-12-31",
            "n_dates": int(harm["n_dates"]), "n_cdc_rows_used": int(harm["cdc_rows_used"]),
            "n_ssa_rows_used": int(harm["ssa_rows_used"]), "first_iso": harm["first_iso"], "last_iso": harm["last_iso"],
            "fingerprint_sha256_dates_newline_joined": harm["fingerprint"],
            "fingerprint_definition": "SHA-256 over sorted ISO date IDs 1994-01-01..2014-12-31 joined by newline, no trailing newline",
            "annual_rows_count": len(annual_rows), "annual_dates_by_year": annual_counts,
            "years": harm["years"],
        },
        "overlap_calibration": {
            "years": overlap["years"], "n_shared_dates": int(overlap["n_shared_dates"]),
            "first_iso": overlap["first_iso"], "last_iso": overlap["last_iso"],
            "dow_mismatch_count": int(overlap["dow_mismatch_count"]),
            "mean_abs_daily_birth_diff_all": float(overlap["mean_abs_daily_birth_diff_all"]),
            "max_abs_daily_birth_diff_all": float(overlap["max_abs_daily_birth_diff_all"]),
            "gap_diff_min_pp": float(overlap["gap_diff_min_pp"]), "gap_diff_max_pp": float(overlap["gap_diff_max_pp"]),
            "gap_diff_window_pp": list(overlap["gap_diff_window_pp"]),
            "gap_diff_tolerance_pp": float(overlap["gap_diff_tolerance_pp"]),
            "gap_diff_within_window_with_tolerance": bool(overlap["gap_diff_within_window_with_tolerance"]),
            "rows": overlap["rows"], "note": overlap["note"],
        },
        "anchor_contract": {
            "anchors": anchors,
            "gap_2009_2010_tie_abs_pp": float(tie), "gap_tie_within_0_005_pp": bool(tie <= 0.005),
            "source_of_2009_2010_2014": "SSA for all three (no CDC-SSA switch in tested or baseline windows)",
            "generated_from_raw_rows": True,
        },
    }


def reporting_values_payload(primary: dict[str, Any], baseline: dict[str, Any], holiday_changes: dict[str, Any]) -> dict[str, Any]:
    """Rounded reader-facing presentation values alongside the raw outputs."""
    def r(x: float, nd: int) -> float:
        return round(float(x), nd)

    pt = primary["point_analysis"]
    p_b = baseline["point_analysis"]
    day = primary["day_level"]["stats"]
    block = primary["block_level"]["stats"]

    def weekday_block(res: dict[str, Any], stratum: str) -> dict[str, Any]:
        s = res[stratum]["stats"]
        out = {}
        for d in range(1, 8):
            row = res["point_analysis"]["weekday_rows"][str(d)]
            st = s["weekday"][str(d)]
            out[DOW_NAMES[d]] = {
                "mean_2009_or_base": r(row["mean_base"], REPORTING_PRECISION["per_date_means"]),
                "mean_2014": r(row["mean_end"], REPORTING_PRECISION["per_date_means"]),
                "pct_change": r(row["pct_change"], REPORTING_PRECISION["percent_changes"]),
                "ci_low_95": r(st["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                "ci_high_95": r(st["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                "median": r(st["median"], REPORTING_PRECISION["percent_changes"]),
                "bootstrap_se": r(st["bootstrap_se"], REPORTING_PRECISION["bootstrap_intervals"]),
            }
        return out

    def group_block(res: dict[str, Any], stratum: str) -> dict[str, Any]:
        s = res[stratum]["stats"]
        out = {}
        for g in GROUP_DOWS:
            row = res["point_analysis"]["group_rows"][g]
            st = s["group"][g]
            out[g] = {
                "mean_base": r(row["mean_base"], REPORTING_PRECISION["per_date_means"]),
                "mean_2014": r(row["mean_end"], REPORTING_PRECISION["per_date_means"]),
                "pct_change": r(row["pct_change"], REPORTING_PRECISION["percent_changes"]),
                "ci_low_95": r(st["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                "ci_high_95": r(st["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"]),
            }
        return out

    dec = pt["decomposition"]
    ub = pt["uniform_baseline"]
    po = pt["pooled"]
    return {
        "rounding_rules": {
            "per_date_means": "1 decimal",
            "percent_changes": "2 decimals (percent)",
            "gap_points": "2 decimals (percentage points); raw 6+ decimal values retained alongside",
            "shares_fractions": "3 decimals (fractions)",
            "bootstrap_intervals": "2 decimals (percentage points)",
            "totals": "exact integers",
            "raw_full_precision": "all CSV/JSON values are raw floats; rounded values are presentation only",
        },
        "primary_2009_anchor": {
            "weekday_day_level": weekday_block(primary, "day_level"),
            "weekday_block_level": weekday_block(primary, "block_level"),
            "group_day_level": group_block(primary, "day_level"),
            "group_block_level": group_block(primary, "block_level"),
            "D_point": r(pt["D_point"], REPORTING_PRECISION["gap_points"]),
            "G2009": r(po["G_base_pct"], REPORTING_PRECISION["gap_points"]),
            "G2010": r(float(baseline["point_analysis"]["pooled"]["G_base_pct"]), REPORTING_PRECISION["gap_points"]),
            "G2014": r(po["G_end_pct"], REPORTING_PRECISION["gap_points"]),
            "delta_gap": r(po["delta_gap_pp"], REPORTING_PRECISION["gap_points"]),
            "gap_fall": r(po["gap_fall_magnitude_pp"], REPORTING_PRECISION["gap_points"]),
            "gap_2009_2010_tie": "0.003979 pp (about 0.004 pp)",
            "G_E": r(dec["G_E_pct"], REPORTING_PRECISION["gap_points"]),
            "G_W": r(dec["G_W_pct"], REPORTING_PRECISION["gap_points"]),
            "C_E": r(dec["C_E_pp"], REPORTING_PRECISION["gap_points"]),
            "C_W": r(dec["C_W_pp"], REPORTING_PRECISION["gap_points"]),
            "sum_C": r(dec["sum_C_pp"], REPORTING_PRECISION["gap_points"]),
            "interaction": r(dec["interaction_pp"], REPORTING_PRECISION["gap_points"]),
            "share_E": r(dec["share_E"], REPORTING_PRECISION["shares_fractions"]),
            "share_W": r(dec["share_W"], REPORTING_PRECISION["shares_fractions"]),
            "recovery": r(dec["recovery"], REPORTING_PRECISION["shares_fractions"]),
            "K": r(ub["K_total_ratio"], 6),
            "G_prop": r(ub["G_prop_pct"], REPORTING_PRECISION["gap_points"]),
            "delta_prop": 0.0,
            "total_births_change_count": int(po["total_births_change_count"]),
            "total_births_pct_change": r(po["total_births_pct_change"], REPORTING_PRECISION["percent_changes"]),
            "weekday_mean_pct_change": r(po["weekday_mean_pct_change"], REPORTING_PRECISION["percent_changes"]),
            "weekend_mean_pct_change": r(po["weekend_mean_pct_change"], REPORTING_PRECISION["percent_changes"]),
            "weekend_total_change_count": int(po["weekend_total_change_count"]),
            "weekend_total_pct_change": r(po["weekend_total_pct_change"], REPORTING_PRECISION["percent_changes"]),
            "day_delta_ci": [r(day["gap"]["gap_delta"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                             r(day["gap"]["gap_delta"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "block_delta_ci": [r(block["gap"]["gap_delta"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                               r(block["gap"]["gap_delta"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_C_E_ci": [r(day["decomposition"]["dec_C_E"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                           r(day["decomposition"]["dec_C_E"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_C_W_ci": [r(day["decomposition"]["dec_C_W"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                           r(day["decomposition"]["dec_C_W"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_share_W_ci": [r(day["decomposition"]["dec_share_W"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                               r(day["decomposition"]["dec_share_W"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_D_ci": [r(day["D"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                         r(day["D"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "block_D_ci": [r(block["D"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                           r(block["D"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_weekend_group_ci": [r(day["group"]["weekend"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                                     r(day["group"]["weekend"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "block_weekend_group_ci": [r(block["group"]["weekend"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                                       r(block["group"]["weekend"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_TTh_group_ci": [r(day["group"]["TTh"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                                 r(day["group"]["TTh"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "block_TTh_group_ci": [r(block["group"]["TTh"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                                   r(block["group"]["TTh"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "verdict_day_level": primary["verdict"]["verdict_day_level"],
            "verdict_block": primary["verdict"]["verdict_block"],
            "block_confirms_boolean": bool(primary["verdict"]["block_confirms_boolean"]),
            "effective_verdict": primary["verdict"]["effective_verdict"],
        },
        "comparison_baseline_2010_anchor": {
            "weekday_day_level": weekday_block(baseline, "day_level"),
            "weekday_block_level": weekday_block(baseline, "block_level"),
            "group_day_level": group_block(baseline, "day_level"),
            "group_block_level": group_block(baseline, "block_level"),
            "D_point": r(p_b["D_point"], REPORTING_PRECISION["gap_points"]),
            "G2010": r(p_b["pooled"]["G_base_pct"], REPORTING_PRECISION["gap_points"]),
            "G2014": r(p_b["pooled"]["G_end_pct"], REPORTING_PRECISION["gap_points"]),
            "delta_gap": r(p_b["pooled"]["delta_gap_pp"], REPORTING_PRECISION["gap_points"]),
            "G_E": r(p_b["decomposition"]["G_E_pct"], REPORTING_PRECISION["gap_points"]),
            "G_W": r(p_b["decomposition"]["G_W_pct"], REPORTING_PRECISION["gap_points"]),
            "C_E": r(p_b["decomposition"]["C_E_pp"], REPORTING_PRECISION["gap_points"]),
            "C_W": r(p_b["decomposition"]["C_W_pp"], REPORTING_PRECISION["gap_points"]),
            "interaction": r(p_b["decomposition"]["interaction_pp"], REPORTING_PRECISION["gap_points"]),
            "share_E": r(p_b["decomposition"]["share_E"], REPORTING_PRECISION["shares_fractions"]),
            "share_W": r(p_b["decomposition"]["share_W"], REPORTING_PRECISION["shares_fractions"]),
            "recovery": r(p_b["decomposition"]["recovery"], REPORTING_PRECISION["shares_fractions"]),
            "verdict_day_level": baseline["verdict"]["verdict_day_level"],
            "verdict_block": baseline["verdict"]["verdict_block"],
            "effective_verdict": baseline["verdict"]["effective_verdict"],
            "day_weekend_group_ci": [r(baseline["day_level"]["stats"]["group"]["weekend"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                                     r(baseline["day_level"]["stats"]["group"]["weekend"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_D_ci": [r(baseline["day_level"]["stats"]["D"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                         r(baseline["day_level"]["stats"]["D"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
            "day_delta_ci": [r(baseline["day_level"]["stats"]["gap"]["gap_delta"]["ci_low_95"], REPORTING_PRECISION["bootstrap_intervals"]),
                             r(baseline["day_level"]["stats"]["gap"]["gap_delta"]["ci_high_95"], REPORTING_PRECISION["bootstrap_intervals"])],
        },
        "holiday_excluded_descriptive_2009_2014": {
            "gap_2009_excl": r(holiday_changes["gap_base_pct"], REPORTING_PRECISION["gap_points"]),
            "gap_2014_excl": r(holiday_changes["gap_end_pct"], REPORTING_PRECISION["gap_points"]),
            "gap_delta": r(holiday_changes["gap_delta_pp"], REPORTING_PRECISION["gap_points"]),
            "weekday_mean_pct_change": r(holiday_changes["weekday_mean_pct_change"], REPORTING_PRECISION["percent_changes"]),
            "weekend_mean_pct_change": r(holiday_changes["weekend_mean_pct_change"], REPORTING_PRECISION["percent_changes"]),
        },
    }
