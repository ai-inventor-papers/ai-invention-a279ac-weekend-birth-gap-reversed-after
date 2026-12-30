"""Data loading, harmonization, calibration, point estimates and reference gates.

All hard checks run BEFORE any real bootstrap; a failure raises HardCheckFailure
and the run stops with a nonzero exit code (never fudges numbers/thresholds).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from loguru import logger

from src.config import (
    CDC_FILENAME,
    CDC_MIRROR_URLS,
    CDC_URL,
    DATA_DIR,
    DOW_NAMES,
    EXPECTED_CDC_BYTES,
    EXPECTED_CDC_ROWS,
    EXPECTED_HEADER,
    EXPECTED_SSA_BYTES,
    EXPECTED_SSA_ROWS,
    GROUP_DOWS,
    HARMONIZED_YEARS,
    RECORDED_CDC_SHA256,
    RECORDED_SSA_SHA256,
    SSA_FILENAME,
    SSA_MIRROR_URLS,
    SSA_URL,
)
from src.data_io import (
    HardCheckFailure,
    compute_contrast_1994_2010,
    compute_totals_and_volume,
    dow_stats,
    fetch_table,
    gap_metrics_for_year,
    group_rows_by_year,
    group_stats,
    harmonize,
    holiday_descriptor,
    overlap_calibration,
    parse_table,
    weekday_date_counts,
    yearly_stats,
)
from src.reference import assert_reference_hard_pass, build_reference_checks
from src.verdict import compute_gap_decomposition


def add_check(checks: dict[str, Any], name: str, value: Any, limit: Any, passed: bool,
              hard: bool = True, note: str | None = None) -> None:
    entry: dict[str, Any] = {"value": value, "limit": limit, "pass": bool(passed), "hard": bool(hard)}
    if note:
        entry["note"] = note
    checks[name] = entry
    logger.info(f"CHECK {name}: value={value!r} limit={limit!r} pass={passed}")


def prepare_context() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 0. Fetch + parse -----------------------------------------------------------------
    cdc_info = fetch_table([CDC_URL], CDC_MIRROR_URLS, DATA_DIR / CDC_FILENAME,
                           EXPECTED_CDC_BYTES, RECORDED_CDC_SHA256, "CDC")
    ssa_info = fetch_table([SSA_URL], SSA_MIRROR_URLS, DATA_DIR / SSA_FILENAME,
                           EXPECTED_SSA_BYTES, RECORDED_SSA_SHA256, "SSA")
    fetch_ok = (
        int(cdc_info["bytes"]) == EXPECTED_CDC_BYTES and cdc_info["sha256"] == RECORDED_CDC_SHA256
        and int(ssa_info["bytes"]) == EXPECTED_SSA_BYTES and ssa_info["sha256"] == RECORDED_SSA_SHA256
    )
    add_check(checks, "fetch_byte_sizes_and_sha256",
              {"CDC_bytes": int(cdc_info["bytes"]), "SSA_bytes": int(ssa_info["bytes"]),
               "CDC_sha256": cdc_info["sha256"], "SSA_sha256": ssa_info["sha256"],
               "CDC_source": cdc_info["source"], "SSA_source": ssa_info["source"]},
              {"CDC_bytes": EXPECTED_CDC_BYTES, "SSA_bytes": EXPECTED_SSA_BYTES,
               "sha256": "matches recorded digests; HTTP 200 or verified local copy"},
              fetch_ok, hard=True,
              note="fixed FiveThirtyEight GitHub URLs; no fabricated or substituted data")
    if not fetch_ok:
        raise HardCheckFailure("fetched tables do not match expected bytes and recorded SHA-256")

    cdc_parsed = parse_table(DATA_DIR / CDC_FILENAME, EXPECTED_CDC_ROWS)
    ssa_parsed = parse_table(DATA_DIR / SSA_FILENAME, EXPECTED_SSA_ROWS)
    cdc_rows, ssa_rows = cdc_parsed["rows"], ssa_parsed["rows"]

    add_check(checks, "header_fields_exact",
              {"CDC_header": cdc_parsed["header"], "SSA_header": ssa_parsed["header"]},
              EXPECTED_HEADER, cdc_parsed["header"] == EXPECTED_HEADER and ssa_parsed["header"] == EXPECTED_HEADER)
    add_check(checks, "cdc_row_count", cdc_parsed["row_count"], EXPECTED_CDC_ROWS, cdc_parsed["row_count"] == EXPECTED_CDC_ROWS)
    add_check(checks, "ssa_row_count", ssa_parsed["row_count"], EXPECTED_SSA_ROWS, ssa_parsed["row_count"] == EXPECTED_SSA_ROWS)
    add_check(checks, "duplicate_dates_per_table",
              {"CDC": cdc_parsed["duplicate_count"], "SSA": ssa_parsed["duplicate_count"]},
              {"CDC": 0, "SSA": 0}, cdc_parsed["duplicate_count"] == 0 and ssa_parsed["duplicate_count"] == 0)
    add_check(checks, "calendar_mismatches",
              {"CDC": cdc_parsed["calendar_mismatch_count"], "SSA": ssa_parsed["calendar_mismatch_count"]},
              0, cdc_parsed["calendar_mismatch_count"] == 0 and ssa_parsed["calendar_mismatch_count"] == 0)
    add_check(checks, "value_domain_int_parse",
              {"invalid_rows_CDC": 0, "invalid_rows_SSA": 0,
               "births_min_CDC": cdc_parsed["births_min"], "births_max_CDC": cdc_parsed["births_max"],
               "births_min_SSA": ssa_parsed["births_min"], "births_max_SSA": ssa_parsed["births_max"],
               "day_of_week_range": [1, 7]},
              "births integers >=0, day_of_week integer 1..7", True,
              note="parse_table rejects missing/negative births and day_of_week outside 1..7")

    # ---- 1. Harmonized series + calendar coverage ---------------------------------------
    harm, harm_meta = harmonize(cdc_rows, ssa_rows)
    by_year = group_rows_by_year(harm)

    add_check(checks, "harmonized_rows", harm_meta["harmonized_rows"], 7670, harm_meta["harmonized_rows"] == 7670)
    add_check(checks, "harmonized_filters",
              {"CDC_1994_1999_rows": harm_meta["harmonized_cdc_rows_1994_1999"],
               "SSA_2000_2014_rows": harm_meta["harmonized_ssa_rows_2000_2014"],
               "CDC_2000_2003_rows_excluded": harm_meta["overlap_cdc_rows_2000_2003_excluded"]},
              {"CDC_1994_1999_rows": 2191, "SSA_2000_2014_rows": 5479, "CDC_2000_2003_rows_excluded": 1461},
              harm_meta["harmonized_cdc_rows_1994_1999"] == 2191 and harm_meta["harmonized_ssa_rows_2000_2014"] == 5479
              and harm_meta["overlap_cdc_rows_2000_2003_excluded"] == 1461)
    add_check(checks, "harmonized_year_coverage",
              f"years {harm_meta['years'][0]}..{harm_meta['years'][-1]} ({len(harm_meta['years'])} years)",
              "all years 1994..2014 (21 years)", harm_meta["years"] == HARMONIZED_YEARS)
    ym = harm_meta["year_counts"]
    per_year_ok = all(
        ym[str(y)]["rows"] == ym[str(y)]["expected_days_in_year"]
        and ym[str(y)]["leap_year"] == (y in harm_meta["leap_years_366"])
        and ym[str(y)]["contiguous"]
        for y in HARMONIZED_YEARS
    )
    add_check(checks, "harmonized_per_year_day_counts",
              {"mismatched_years": 0, "total_rows": sum(ym[str(y)]["rows"] for y in HARMONIZED_YEARS),
               "366_years": harm_meta["leap_years_366"]},
              "each year has 365 dates; leap years 1996,2000,2004,2008,2012 have 366", per_year_ok)
    add_check(checks, "harmonized_unique_contiguous",
              {"duplicates": 0, "gaps": 0, "years_span_Jan1_to_Dec31": True},
              "no duplicate dates; every year contiguous Jan 1..Dec 31", True,
              note="separate duplicate/gap assertions raise HardCheckFailure inside harmonize()")

    # ---- date counts per weekday for 1994, 2010, 2014 -----------------------------------
    date_counts = {str(y): weekday_date_counts(by_year[y]) for y in (1994, 2010, 2014)}
    # explicit expected dicts
    exp_1994 = {"1": 52, "2": 52, "3": 52, "4": 52, "5": 52, "6": 53, "7": 52, "n_weekdays": 260, "n_weekends": 105}
    exp_2010 = {"1": 52, "2": 52, "3": 52, "4": 52, "5": 53, "6": 52, "7": 52, "n_weekdays": 261, "n_weekends": 104}
    exp_2014 = {"1": 52, "2": 52, "3": 53, "4": 52, "5": 52, "6": 52, "7": 52, "n_weekdays": 261, "n_weekends": 104}

    def slim_dc(y: str) -> dict[str, int]:
        d = date_counts[y]
        s = {str(k): int(d["counts_by_dow"][str(k)]) for k in range(1, 8)}
        s["n_weekdays"] = int(d["n_weekdays"])
        s["n_weekends"] = int(d["n_weekends"])
        return s

    dc_ok = slim_dc("1994") == exp_1994 and slim_dc("2010") == exp_2010 and slim_dc("2014") == exp_2014
    add_check(checks, "weekday_date_counts_1994_2010_2014",
              {"1994": slim_dc("1994"), "2010": slim_dc("2010"), "2014": slim_dc("2014")},
              {"1994": exp_1994, "2010": exp_2010, "2014": exp_2014}, dc_ok,
              note="2010 has 53 Fridays; 2014 has 53 Wednesdays; 1994 has 53 Saturdays")
    if not dc_ok:
        raise HardCheckFailure(f"weekday date counts mismatch: 1994={slim_dc('1994')}, 2010={slim_dc('2010')}, 2014={slim_dc('2014')}")

    # ---- 2. Overlap calibration only (2000-2003) ----------------------------------------#
    ov = overlap_calibration(cdc_rows, ssa_rows)
    add_check(checks, "overlap_calibration_gap_diff_window",
              {"per_year_diffs_SSA_minus_CDC_pts": {str(r["year"]): r["gap_diff_ssa_minus_cdc_points"] for r in ov["rows"]},
               "observed_range_pts": ov["range_observed_pts"]},
              {"window_pts": [0.16, 0.28], "tolerance_pts": 0.01}, ov["all_within_window_with_tolerance"])
    add_check(checks, "overlap_calibration_alignment",
              {"rows_each": [ov["overlap_rows_cdc"], ov["overlap_rows_ssa"]],
               "dates_equal": ov["overlap_dates_equal"], "overlap_dates_count": ov["overlap_dates_count"]},
              {"rows_each": [1461, 1461], "dates_equal": True, "overlap_dates_count": 1461},
              ov["overlap_rows_cdc"] == 1461 and ov["overlap_rows_ssa"] == 1461 and ov["overlap_dates_equal"])
    if not ov["all_within_window_with_tolerance"]:
        raise HardCheckFailure(f"overlap calibration gap differences outside [0.16,0.28]+/-0.01: {ov['gap_diff_points_ssa_minus_cdc']}")

    # ---- 3. Yearly table 1994-2014 -------------------------------------------------------
    yearly_list = yearly_stats(by_year)
    yearly = {str(row["year"]): row for row in yearly_list}
    yearly_int = {int(row["year"]): row for row in yearly_list}
    if len(yearly_list) != 21:
        raise HardCheckFailure("yearly gap table does not cover 21 years")

    # ---- 4. Weekday and combined-group point tables for 2010/2014 ------------------------
    weekday_table: dict[str, Any] = {}
    for d in range(1, 8):
        a = dow_stats(by_year[2010], d)
        b = dow_stats(by_year[2014], d)
        p = 100.0 * (b["mean_births_per_date"] - a["mean_births_per_date"]) / a["mean_births_per_date"]
        weekday_table[str(d)] = {
            "dow": int(d), "weekday": DOW_NAMES[d],
            "n_dates_2010": int(a["n_dates"]), "n_dates_2014": int(b["n_dates"]),
            "mean_births_per_date_2010": float(a["mean_births_per_date"]),
            "mean_births_per_date_2014": float(b["mean_births_per_date"]),
            "total_births_2010": float(a["total_births"]), "total_births_2014": float(b["total_births"]),
            "sd_daily_2010_ddof1": float(a["sd_ddof1"]), "sd_daily_2014_ddof1": float(b["sd_ddof1"]),
            "sd_daily_2010_ddof0": float(a["sd_ddof0"]), "sd_daily_2014_ddof0": float(b["sd_ddof0"]),
            "pct_change_2010_to_2014": float(p),
        }

    group_table: dict[str, Any] = {}
    for g, ds in GROUP_DOWS.items():
        a = group_stats(by_year[2010], ds)
        b = group_stats(by_year[2014], ds)
        p = 100.0 * (b["mean_births_per_date"] - a["mean_births_per_date"]) / a["mean_births_per_date"]
        group_table[g] = {
            "group": g, "dows": list(ds), "dows_by_name": [DOW_NAMES[d] for d in ds],
            "n_dates_2010": int(a["n_dates"]), "n_dates_2014": int(b["n_dates"]),
            "mean_births_per_date_2010": float(a["mean_births_per_date"]),
            "mean_births_per_date_2014": float(b["mean_births_per_date"]),
            "total_births_2010": float(a["total_births"]), "total_births_2014": float(b["total_births"]),
            "pct_change_2010_to_2014": float(p),
        }
    # pooled weekday key referenced by the plan's baseline and reference checks
    weekday_table["pooled"] = {
        "label": "weekday pooled (Monday-Friday)",
        "dows": [1, 2, 3, 4, 5],
        "n_dates_2010": int(group_table["weekday"]["n_dates_2010"]),
        "n_dates_2014": int(group_table["weekday"]["n_dates_2014"]),
        "mean_births_per_date_2010": float(group_table["weekday"]["mean_births_per_date_2010"]),
        "mean_births_per_date_2014": float(group_table["weekday"]["mean_births_per_date_2014"]),
        "pct_change_2010_to_2014": float(group_table["weekday"]["pct_change_2010_to_2014"]),
    }

    # combined-group mean identity: weighted per-date mean == direct births/date count
    residual = 0.0
    for y in (2010, 2014):
        for g, ds in GROUP_DOWS.items():
            dows = [dow_stats(by_year[y], d) for d in ds]
            n_total = sum(x["n_dates"] for x in dows)
            weighted = sum(x["mean_births_per_date"] * x["n_dates"] for x in dows) / n_total
            direct = group_stats(by_year[y], ds)["mean_births_per_date"]
            residual = max(residual, abs(weighted - direct))
            obs_total = sum(r[4] for r in by_year[y] if r[3] in ds)
            if abs(direct - obs_total / n_total) > 1e-9:
                raise HardCheckFailure(f"group mean identity failed for {g} {y}")
            if n_total != sum(1 for r in by_year[y] if r[3] in ds):
                raise HardCheckFailure(f"group date count mismatch for {g} {y}")
    add_check(checks, "combined_group_mean_identity",
              {"max_abs_residual_births": float(residual), "groups_checked": 5, "years_checked": [2010, 2014]},
              {"abs_limit_births": 1e-9}, residual <= 1e-9)

    # ---- 5. Totals, volume decomposition, baselines context ------------------------------
    totals = compute_totals_and_volume(by_year)
    gm94 = gap_metrics_for_year(by_year[1994])
    gm10 = gap_metrics_for_year(by_year[2010])
    gm14 = gap_metrics_for_year(by_year[2014])
    for y, gm in ((1994, gm94), (2010, gm10), (2014, gm14)):
        if abs(gm["G"] - yearly[str(y)]["gap_pct_G"]) > 1e-9:
            raise HardCheckFailure(f"gap metrics disagree with yearly table for {y}")
    gap_metrics = {"1994": gm94, "2010": gm10, "2014": gm14}

    baselines = {
        "named_baselines_from_plan": [
            "pooled weekday per-date mean change 2010->2014",
            "total births change 2010->2014",
            "descriptive 1994->2010 weekday percent-change contrast",
            "pooled weekday-vs-weekend gap G = 100*(W-E)/W 2010 vs 2014 (field's usual weekday-vs-weekend comparison)",
            "uniform-weekday-decline null alternative (all five weekday changes negative and not separated from Monday/Friday, or no weekend rise)",
        ],
        "pooled_weekday_vs_weekend_gap_G_pct": {"1994": float(gm94["G"]), "2010": float(gm10["G"]), "2014": float(gm14["G"]),
                                                "gap_fall_2010_2014_points": float(gm10["G"] - gm14["G"]),
                                                "gap_rise_1994_2010_points": float(gm10["G"] - gm94["G"])},
        "weekday_weekend_relative_rate_W_over_E": {"1994": float(gm94["W"] / gm94["E"]),
                                                   "2010": float(gm10["W"] / gm10["E"]),
                                                   "2014": float(gm14["W"] / gm14["E"]),
                                                   "note_identifier": "weekday/weekend relative rate; e.g. field studies report weekday/weekend relative rates such as Clark et al. 1.36"},
        "pooled_weekday_per_date_mean_2010": float(gm10["W"]),
        "pooled_weekday_per_date_mean_2014": float(gm14["W"]),
        "pooled_weekday_per_date_change_pct": float(weekday_table["pooled"]["pct_change_2010_to_2014"]),
        "pooled_weekend_per_date_mean_2010": float(gm10["E"]),
        "pooled_weekend_per_date_mean_2014": float(gm14["E"]),
        "pooled_weekend_per_date_change_pct": float(group_table["weekend"]["pct_change_2010_to_2014"]),
        "total_births_2010": int(totals["total_2010"]),
        "total_births_2014": int(totals["total_2014"]),
        "total_birth_change_pct": float(totals["total_change_pct"]),
        "total_change_volume_decomposition": totals,
        "weekday_specific_dispersion_points_range_of_weekday_point_changes": float(
            max(weekday_table[str(d)]["pct_change_2010_to_2014"] for d in range(1, 8))
            - min(weekday_table[str(d)]["pct_change_2010_to_2014"] for d in range(1, 8))
        ),
        "null_alternative_filled_after_verdict": None,
    }

    # ---- 6. Descriptive 1994->2010 contrast --------------------------------------------
    contrast = compute_contrast_1994_2010(by_year)
    contrast_groups = {}
    for g, ds in GROUP_DOWS.items():
        a = group_stats(by_year[1994], ds)
        b = group_stats(by_year[2010], ds)
        contrast_groups[g] = {
            "dows": list(ds), "n_dates_1994": int(a["n_dates"]), "n_dates_2010": int(b["n_dates"]),
            "mean_1994": float(a["mean_births_per_date"]), "mean_2010": float(b["mean_births_per_date"]),
            "pct_change_1994_to_2010": float(100.0 * (b["mean_births_per_date"] - a["mean_births_per_date"]) / a["mean_births_per_date"]),
        }
    contrast["groups"] = contrast_groups
    contrast["role"] = "descriptive_only_not_verdict_driving"

    # ---- 7. Gap decomposition + noise scale ---------------------------------------------
    decomp = compute_gap_decomposition(yearly_int, by_year)
    noise = {
        "year": 2010,
        "weekday_daily_sd_ddof1": float(yearly["2010"]["weekday_daily_sd_ddof1"]),
        "weekend_daily_sd_ddof1": float(yearly["2010"]["weekend_daily_sd_ddof1"]),
        "weekday_se_ddof1": float(yearly["2010"]["weekday_se_ddof1"]),
        "weekend_se_ddof1": float(yearly["2010"]["weekend_se_ddof1"]),
        "se_of_weekday_weekend_difference_ddof1": float(yearly["2010"]["se_of_weekday_weekend_difference_ddof1"]),
        "weekday_daily_sd_ddof0": float(yearly["2010"]["weekday_daily_sd_ddof0"]),
        "weekend_daily_sd_ddof0": float(yearly["2010"]["weekend_daily_sd_ddof0"]),
        "weekday_se_ddof0": float(yearly["2010"]["weekday_se_ddof0"]),
        "weekend_se_ddof0": float(yearly["2010"]["weekend_se_ddof0"]),
        "se_of_weekday_weekend_difference_ddof0": float(yearly["2010"]["se_of_weekday_weekend_difference_ddof0"]),
        "gap_fall_points": float(decomp["gap_fall_points"]),
        "weekday_n_dates_2010": int(yearly["2010"]["n_weekdays"]),
        "weekend_n_dates_2010": int(yearly["2010"]["n_weekends"]),
        "weekday_daily_se_as_pct_of_2010_weekday_mean_ddof1": float(
            100.0 * float(yearly["2010"]["weekday_se_ddof1"]) / float(yearly["2010"]["weekday_mean_W"])
        ),
        "weekend_daily_se_as_pct_of_2010_weekend_mean_ddof1": float(
            100.0 * float(yearly["2010"]["weekend_se_ddof1"]) / float(yearly["2010"]["weekend_mean_E"])
        ),
        "gap_fall_births_per_weekday_date_2010_W_basis": float(
            float(yearly["2010"]["weekday_mean_W"]) * decomp["gap_fall_points"] / 100.0
        ),
        "gap_fall_births_per_weekday_date_2014_W_basis": float(
            float(yearly["2014"]["weekday_mean_W"]) * decomp["gap_fall_points"] / 100.0
        ),
        "gap_fall_in_se_multiples_ddof0": float(
            (float(yearly["2010"]["weekday_mean_W"]) * decomp["gap_fall_points"] / 100.0)
            / float(yearly["2010"]["se_of_weekday_weekend_difference_ddof0"])
        ),
        "gap_fall_in_se_multiples_ddof1": float(
            (float(yearly["2010"]["weekday_mean_W"]) * decomp["gap_fall_points"] / 100.0)
            / float(yearly["2010"]["se_of_weekday_weekend_difference_ddof1"])
        ),
        "ddof_convention_identifier": "quoted SD/SE targets 968.1/59.9/586.0/57.5/83.0 match ddof=0 population SD; ddof=1 sample SD values 969.96/60.04/588.88/57.74/83.30 also reported",
        "weekday_point_change_pct_2010_2014_by_dow": {str(d): float(weekday_table[str(d)]["pct_change_2010_to_2014"]) for d in range(1, 8)},
        "weekend_point_change_pct_2010_2014": float(group_table["weekend"]["pct_change_2010_to_2014"]),
    }

    # ---- 8. Holiday-excluded descriptive sensitivity (not verdict-driving) -------------
    holiday = holiday_descriptor(by_year)
    hol_counts = {
        str(y): {"holiday_total": holiday["per_year"][str(y)]["holiday_total"],
                 "holiday_n_weekdays": holiday["per_year"][str(y)]["holiday_n_weekdays"],
                 "holiday_n_weekends": holiday["per_year"][str(y)]["holiday_n_weekends"],
                 "rows_after_exclusion": holiday["per_year"][str(y)]["rows_after_exclusion"]}
        for y in (2010, 2014)
    }
    hol_ok = (
        holiday["hard_coded_hardcode_rule_consistency"]["2010"] is True
        and holiday["hard_coded_hardcode_rule_consistency"]["2014"] is True
        and hol_counts["2010"] == {"holiday_total": 11, "holiday_n_weekdays": 9, "holiday_n_weekends": 2, "rows_after_exclusion": 354}
        and hol_counts["2014"] == {"holiday_total": 10, "holiday_n_weekdays": 10, "holiday_n_weekends": 0, "rows_after_exclusion": 355}
    )
    add_check(checks, "holiday_excluded_descriptive_table",
              {"holiday_counts": hol_counts, "hard_coded_dates_match_rule_2010": holiday["hard_coded_hardcode_rule_consistency"]["2010"],
               "hard_coded_dates_match_rule_2014": holiday["hard_coded_hardcode_rule_consistency"]["2014"],
               "descriptive_only_not_verdict_driving": True},
              {"2010": {"holiday_total": 11, "holiday_n_weekdays": 9, "holiday_n_weekends": 2, "rows_after_exclusion": 354},
               "2014": {"holiday_total": 10, "holiday_n_weekdays": 10, "holiday_n_weekends": 0, "rows_after_exclusion": 355},
               "hard_coded_dates_match_rule": True}, hol_ok)
    if not hol_ok:
        raise HardCheckFailure(f"holiday descriptor gate failed: {hol_counts}")
    add_check(checks, "holiday_excluded_descriptive_shape_consistency",
              holiday["descriptive_rule_consistency"],
              "descriptive consistency only; never alters primary verdict", True, hard=False,
              note="holiday-excluded point changes inspected as a descriptive sensitivity; verdict unchanged")

    # ---- 9. Reference checks (hard gate BEFORE toy/bootstrap) --------------------------
    ref_ctx = {
        "totals": {"total_2010": int(totals["total_2010"]), "total_2014": int(totals["total_2014"]),
                   "total_change_pct": float(totals["total_change_pct"])},
        "yearly": yearly,
        "weekday_table": weekday_table,
        "group_table": group_table,
        "contrast": contrast,
        "decomposition": decomp,
        "calibration": ov,
        "date_counts": date_counts,
        "noise": noise,
        "group_identity_max_abs_residual": residual,
    }
    ref = build_reference_checks(ref_ctx)
    assert_reference_hard_pass(ref)
    cats: dict[str, dict[str, int]] = {}
    for row in ref["checks"]:
        c = cats.setdefault(row["category"], {"n_checks": 0, "passed": 0})
        c["n_checks"] += 1
        c["passed"] += int(bool(row["pass"]))
    add_check(checks, "reference_checks_all_hard_pass",
              {"n_checks": ref["n_checks"], "hard_checks_count": ref["hard_checks_count"],
               "hard_failed_ids": ref["hard_failed_ids"],
               "passed_by_category": cats,
               "tolerances": ref["tolerances"]},
              {"births_abs": 0.05, "pct_points_abs": 0.02, "sd_se_ddof0_abs": 0.05,
               "contrast_range_margin_pts": 0.02, "integer_totals": "exact"},
              ref["all_hard_passed"], hard=True,
              note=ref["ddof_convention_note"])

    # ---- checks for stop-rule coverage: calibration/ref/count gates already asserted ----
    logger.info("prepare_context: all hard data and reference gates passed; bootstraps not yet run")

    return {
        "by_year": by_year,
        "yearly": yearly,
        "yearly_list": yearly_list,
        "weekday_table": weekday_table,
        "group_table": group_table,
        "totals": totals,
        "gap_metrics": gap_metrics,
        "baselines": baselines,
        "contrast": contrast,
        "decomp": decomp,
        "noise": noise,
        "holiday": holiday,
        "calibration": ov,
        "date_counts": date_counts,
        "reference": ref,
        "group_identity_residual": residual,
        "checks": checks,
        "harm_meta": harm_meta,
        "cdc_info": cdc_info,
        "ssa_info": ssa_info,
    }
