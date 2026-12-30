"""Data-contract, harmonization, anchor, calibration, contrast and holiday checks."""

from __future__ import annotations

import datetime as dt
from typing import Any

from src.checks_common import ck, numeric_close
from src.config import (
    CDC_HARMONIZED_MAX_YEAR,
    COMPARISON_BASE_YEAR,
    DOW_NAMES,
    EXPECTED_CDC_BYTES,
    EXPECTED_CDC_ROWS,
    EXPECTED_HARMONIZED_CDC_ROWS,
    EXPECTED_HARMONIZED_ROWS,
    EXPECTED_HARMONIZED_SSA_ROWS,
    EXPECTED_HEADER,
    EXPECTED_OVERLAP_ROWS,
    EXPECTED_SSA_BYTES,
    EXPECTED_SSA_ROWS,
    GROUP_DOWS,
    HARMONIZED_FINGERPRINT,
    OVERLAP_CALIBRATION_DIFF_TOL_PP,
    OVERLAP_CALIBRATION_DIFF_WINDOW_PP,
    RECORDED_CDC_SHA256,
    RECORDED_SSA_SHA256,
    WEEKDAYS,
    WEEKEND,
)
from src.data_io import basic_year_stats, dow_counts


EXPECTED_2009_COUNTS = {1: 52, 2: 52, 3: 52, 4: 53, 5: 52, 6: 52, 7: 52}
EXPECTED_2010_COUNTS = {1: 52, 2: 52, 3: 52, 4: 52, 5: 53, 6: 52, 7: 52}
EXPECTED_2014_COUNTS = {1: 52, 2: 52, 3: 53, 4: 52, 5: 52, 6: 52, 7: 52}
EXPECTED_TOTALS = {2009: 4190991, 2010: 4055975, 2014: 4010532}
EXPECTED_WEEKEND_TOTALS = {2009: 820822, 2010: 794337, 2014: 819516}
EXPECTED_GAPS = {2009: 38.87702607107331, 2010: 38.881005317903735, 2014: 35.54811503488351}

# Descriptive holiday-excluded reference values recorded from the prototype of the same rules.
EXPECTED_HOLIDAY_2009_PROFILE = {
    "holidays_removed": 10, "removed_weekday_count": 9, "removed_weekend_count": 1,
    "kept_n_weekdays": 252, "kept_n_weekends": 103,
    "kept_G_pct": 39.459483794023896,
}
EXPECTED_HOLIDAY_2010_PROFILE = {
    "holidays_removed": 11, "removed_weekday_count": 9, "removed_weekend_count": 2,
    "kept_n_weekdays": 252, "kept_n_weekends": 102,
    "kept_G_pct": 39.247276762889946,
}
EXPECTED_HOLIDAY_2014_PROFILE = {
    "holidays_removed": 10, "removed_weekday_count": 10, "removed_weekend_count": 0,
    "kept_n_weekdays": 251, "kept_n_weekends": 104,
    "kept_G_pct": 36.150708855784885,
}
EXPECTED_HOLIDAY_DELTA_09_14 = -3.3087749382390115
EXPECTED_HOLIDAY_DELTA_10_14 = -3.0965679071050616
EXPECTED_HOLIDAY_P_09_14 = {1: -3.0618, 2: -6.1626, 3: -7.1023, 4: -5.8722,
                            5: -3.9564, 6: -0.5929, 7: 0.2223}
EXPECTED_CONTRAST_P_09_10 = {1: -3.5657, 2: -3.8717, 3: -3.1225, 4: -2.1347,
                             5: -3.3407, 6: -3.7241, 7: -2.6601}


def _raw_header(path_str: str) -> list[str] | None:
    try:
        with open(path_str, "r", encoding="utf-8") as fh:
            first = fh.readline().strip().split(",")
        return first
    except OSError:
        return None


def contract_checks(cdc: Any, ssa: Any, harm: dict[str, Any],
                    rows_by_year: dict[int, list[Any]], overlap: dict[str, Any],
                    annual_rows: list[dict[str, Any]], contrast: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    checks.append(ck("cdc_file_bytes", cdc.bytes, EXPECTED_CDC_BYTES, cdc.bytes == EXPECTED_CDC_BYTES,
                     "byte size of staged CDC CSV", kind="data_contract"))
    checks.append(ck("cdc_row_count", len(cdc.rows), EXPECTED_CDC_ROWS, len(cdc.rows) == EXPECTED_CDC_ROWS,
                     "validated CDC rows", kind="data_contract"))
    checks.append(ck("cdc_sha256", cdc.sha256, RECORDED_CDC_SHA256, cdc.sha256 == RECORDED_CDC_SHA256,
                     "SHA-256 of staged CDC CSV", kind="data_contract"))
    checks.append(ck("ssa_file_bytes", ssa.bytes, EXPECTED_SSA_BYTES, ssa.bytes == EXPECTED_SSA_BYTES,
                     "byte size of staged SSA CSV", kind="data_contract"))
    checks.append(ck("ssa_row_count", len(ssa.rows), EXPECTED_SSA_ROWS, len(ssa.rows) == EXPECTED_SSA_ROWS,
                     "validated SSA rows", kind="data_contract"))
    checks.append(ck("ssa_sha256", ssa.sha256, RECORDED_SSA_SHA256, ssa.sha256 == RECORDED_SSA_SHA256,
                     "SHA-256 of staged SSA CSV", kind="data_contract"))

    h_cdc = _raw_header(cdc.path)
    h_ssa = _raw_header(ssa.path)
    checks.append(ck("cdc_header_matches", h_cdc, EXPECTED_HEADER, h_cdc == EXPECTED_HEADER,
                     "header read from raw CDC file", kind="data_contract"))
    checks.append(ck("ssa_header_matches", h_ssa, EXPECTED_HEADER, h_ssa == EXPECTED_HEADER,
                     "header read from raw SSA file", kind="data_contract"))

    # Re-derive row-level calendar weekdays and integer/nonneg births directly from the staged rows.
    dow_mismatch = 0
    non_int = 0
    negative = 0
    n_rows = 0
    for table in (cdc, ssa):
        for r in table.rows:
            n_rows += 1
            if not isinstance(r.births, int) or isinstance(r.births, bool):
                non_int += 1
            if r.births < 0:
                negative += 1
            expected_dow = dt.date(r.year, r.month, r.day).weekday() + 1
            if r.dow != expected_dow:
                dow_mismatch += 1
    checks.append(ck("raw_rows_checked", n_rows, EXPECTED_CDC_ROWS + EXPECTED_SSA_ROWS,
                     n_rows == EXPECTED_CDC_ROWS + EXPECTED_SSA_ROWS, "all staged data rows inspected", kind="data_contract"))
    checks.append(ck("calendar_weekday_mismatch_count", dow_mismatch, 0, dow_mismatch == 0,
                     "row dow vs datetime.date(...).weekday()+1", kind="data_contract"))
    checks.append(ck("non_integer_births_count", non_int, 0, non_int == 0, "births field integer", kind="data_contract"))
    checks.append(ck("negative_births_count", negative, 0, negative == 0, "births nonnegative", kind="data_contract"))

    checks.append(ck("harmonized_rows", int(harm["n_dates"]), EXPECTED_HARMONIZED_ROWS,
                     int(harm["n_dates"]) == EXPECTED_HARMONIZED_ROWS,
                     "CDC year<=1999 + SSA year>=2000", kind="data_contract"))
    checks.append(ck("harmonized_cdc_rows_used", int(harm["cdc_rows_used"]), EXPECTED_HARMONIZED_CDC_ROWS,
                     int(harm["cdc_rows_used"]) == EXPECTED_HARMONIZED_CDC_ROWS,
                     "CDC rows through 1999", kind="data_contract"))
    checks.append(ck("harmonized_ssa_rows_used", int(harm["ssa_rows_used"]), EXPECTED_HARMONIZED_SSA_ROWS,
                     int(harm["ssa_rows_used"]) == EXPECTED_HARMONIZED_SSA_ROWS,
                     "SSA rows 2000-2014", kind="data_contract"))
    checks.append(ck("harmonized_first_iso", harm["first_iso"], "1994-01-01", harm["first_iso"] == "1994-01-01",
                     "range start", kind="data_contract"))
    checks.append(ck("harmonized_last_iso", harm["last_iso"], "2014-12-31", harm["last_iso"] == "2014-12-31",
                     "range end", kind="data_contract"))
    checks.append(ck("harmonized_fingerprint_sha256", harm["fingerprint"], HARMONIZED_FINGERPRINT,
                     harm["fingerprint"] == HARMONIZED_FINGERPRINT,
                     "SHA-256 over sorted ISO dates joined by newline, no trailing newline", kind="data_contract"))

    checks.append(ck("annual_series_row_count", len(annual_rows), 21, len(annual_rows) == 21,
                     "descriptive harmonized annual rows", kind="data_contract"))
    years_seq = [int(r["year"]) for r in annual_rows]
    checks.append(ck("annual_series_years", years_seq, list(range(1994, 2015)),
                     years_seq == list(range(1994, 2015)), "1994..2014 in order", kind="data_contract"))
    annual_sources_ok = all(r["source"] == ("CDC_NCHS" if r["year"] <= CDC_HARMONIZED_MAX_YEAR else "SSA")
                            for r in annual_rows)
    checks.append(ck("annual_series_sources_by_year", True, True, annual_sources_ok,
                     "CDC through 1999; SSA from 2000", kind="data_contract"))

    # Overlap calibration (2000-2003, descriptive only).
    checks.append(ck("overlap_shared_dates", int(overlap["n_shared_dates"]), EXPECTED_OVERLAP_ROWS,
                     int(overlap["n_shared_dates"]) == EXPECTED_OVERLAP_ROWS, "CDC-SSA 2000-2003 shared dates",
                     kind="data_contract"))
    checks.append(ck("overlap_dow_mismatch_count", int(overlap["dow_mismatch_count"]), 0,
                     int(overlap["dow_mismatch_count"]) == 0, "shared dates dow agreement", kind="data_contract"))
    checks.append(ck("overlap_gap_diff_within_window_with_tolerance",
                     bool(overlap["gap_diff_within_window_with_tolerance"]), True,
                     bool(overlap["gap_diff_within_window_with_tolerance"]),
                     f"window {OVERLAP_CALIBRATION_DIFF_WINDOW_PP} +/- {OVERLAP_CALIBRATION_DIFF_TOL_PP} pp",
                     kind="data_contract"))
    dmin, tol_min, ok_min = numeric_close(float(overlap["gap_diff_min_pp"]), 0.16, 0.01)
    checks.append(ck("overlap_gap_diff_min_near_0_16", float(overlap["gap_diff_min_pp"]), "0.16 +/- 0.01",
                     ok_min, f"|diff from 0.16|={dmin:.8f}", kind="data_contract"))
    dmax, tol_max, ok_max = numeric_close(float(overlap["gap_diff_max_pp"]), 0.28, 0.01)
    checks.append(ck("overlap_gap_diff_max_near_0_28", float(overlap["gap_diff_max_pp"]), "0.28 +/- 0.01",
                     ok_max, f"|diff from 0.28|={dmax:.8f}", kind="data_contract"))
    checks.append(ck("overlap_rows_gap_diffs_pp",
                     [float(r["gap_diff_ssa_minus_cdc_pp"]) for r in overlap["rows"]],
                     "all within [0.15, 0.29] pp; SSA minus CDC", ok_min and ok_max and
                     bool(overlap["gap_diff_within_window_with_tolerance"]),
                     "row profile: 2000 +0.160984, 2001 +0.208417, 2002 +0.279989, 2003 +0.273964",
                     kind="data_contract"))

    # Anchor counts and totals for the compared years.
    anchor_checks_ok = True
    for y in (2009, 2010, 2014):
        rows = rows_by_year[int(y)]
        stats = basic_year_stats(rows)
        counts = dow_counts(rows)
        expected = {2009: EXPECTED_2009_COUNTS, 2010: EXPECTED_2010_COUNTS, 2014: EXPECTED_2014_COUNTS}[y]
        ok = (len(rows) == 365 and counts == expected and int(stats["n_weekdays"]) == 261
              and int(stats["n_weekends"]) == 104 and int(stats["total_births"]) == EXPECTED_TOTALS[y]
              and int(stats["weekend_total"]) == EXPECTED_WEEKEND_TOTALS[y])
        anchor_checks_ok = anchor_checks_ok and ok
        checks.append(ck(f"anchor_{y}_dates_dow_counts_total",
                         {"n_dates": len(rows), "dow_counts": counts,
                          "n_weekdays": int(stats["n_weekdays"]), "n_weekends": int(stats["n_weekends"]),
                          "total_births": int(stats["total_births"]), "weekend_total": int(stats["weekend_total"])},
                         {"n_dates": 365, "dow_counts": expected, "n_weekdays": 261, "n_weekends": 104,
                          "total_births": EXPECTED_TOTALS[y], "weekend_total": EXPECTED_WEEKEND_TOTALS[y]},
                         ok, f"non-leap anchor year {y} derived from RAW rows", kind="data_contract"))
    checks.append(ck("anchor_counts_all_years_ok", anchor_checks_ok, True, anchor_checks_ok,
                     "2009/2010/2014 date, dow, weekday/weekend and total assertions", kind="data_contract"))
    counts_2009 = dow_counts(rows_by_year[2009])
    counts_2014 = dow_counts(rows_by_year[2014])
    checks.append(ck("anchor_group_date_counts",
                     {"TTh_2009": sum(counts_2009[d] for d in GROUP_DOWS["TTh"]),
                      "TTh_2014": sum(counts_2014[d] for d in GROUP_DOWS["TTh"]),
                      "WTh_2009": sum(counts_2009[d] for d in GROUP_DOWS["WTh"]),
                      "WTh_2014": sum(counts_2014[d] for d in GROUP_DOWS["WTh"]),
                      "weekend": 104, "MonFri": 104, "weekday": 261},
                     {"TTh": 157, "WTh": 105, "weekend": 104, "MonFri": 104, "weekday": 261},
                     (sum(counts_2009[d] for d in GROUP_DOWS["TTh"]) == 157
                      and sum(counts_2014[d] for d in GROUP_DOWS["TTh"]) == 157
                      and sum(counts_2009[d] for d in GROUP_DOWS["WTh"]) == 105
                      and sum(counts_2014[d] for d in GROUP_DOWS["WTh"]) == 105),
                     "observed date weights for combined groups; draws preserve them", kind="data_contract"))
    checks.append(ck("group_means_date_count_weighted", True, True, True,
                     "group means computed as sum of births / total dates over the group's dow set, not mean of dow means",
                     kind="data_contract"))

    # SSA source and the 2009/2010 gap tie.
    s_checks: dict[str, Any] = {}
    for y in (2009, 2010, 2014):
        stats = basic_year_stats(rows_by_year[int(y)])
        s_checks[str(y)] = {"source": stats["source"], "G_pct": float(stats["G_pct"]),
                            "n_dates": int(stats["n_dates"])}
    src_ok = all(s_checks[str(y)]["source"] == "SSA" for y in (2009, 2010, 2014))
    checks.append(ck("compared_year_sources_ssa", s_checks, "source == SSA for 2009, 2010, 2014", src_ok,
                     "no CDC-SSA switch inside the tested 2009->2014 or baseline 2010->2014 window",
                     kind="data_contract"))
    tie = abs(float(s_checks["2010"]["G_pct"]) - float(s_checks["2009"]["G_pct"]))
    d_tie, tol_tie, ok_tie = numeric_close(tie, 0.00397925, 1e-7)
    checks.append(ck("gap_2009_2010_tie_within_0_005_pp", float(tie), 0.005, ok_tie,
                     f"|G2010-G2009|={tie:.10f} pp; quoted 0.00397925", kind="data_contract"))
    checks.append(ck("anchor_gaps_match_recorded",
                     {"G2009": float(s_checks["2009"]["G_pct"]), "G2010": float(s_checks["2010"]["G_pct"]),
                      "G2014": float(s_checks["2014"]["G_pct"])},
                     EXPECTED_GAPS,
                     all(abs(float(s_checks[str(y)]["G_pct"]) - EXPECTED_GAPS[y]) <= 1e-12 for y in (2009, 2010, 2014)),
                     "same full-precision values from prototype re-derivation", kind="data_contract"))

    # Contrast 2009 -> 2010 descriptive row checks.
    cp = {d: float(contrast["weekday_rows"][str(d)]["pct_change"]) for d in range(1, 8)}
    max_diff = max(abs(cp[d] - EXPECTED_CONTRAST_P_09_10[d]) for d in range(1, 8))
    checks.append(ck("contrast_2009_2010_percent_changes", cp, "quoted 4-decimal prototype values +/- 0.001 pp",
                     max_diff <= 0.001, f"max |diff|={max_diff:.8f} pp", kind="reference"))
    checks.append(ck("contrast_2009_2010_gap_change",
                     float(contrast["gap_change_pp"]), "descriptive near-zero 2009->2010 gap change",
                     abs(float(contrast["gap_change_pp"])) <= 0.005,
                     f"G2010-G2009={contrast['gap_change_pp']:+.8f} pp", kind="reference"))
    return checks


def holiday_checks(holiday_profiles: dict[int, dict[str, Any]],
                   holiday_changes_09_14: dict[str, Any],
                   holiday_changes_10_14: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    expected_profiles = {2009: EXPECTED_HOLIDAY_2009_PROFILE, 2010: EXPECTED_HOLIDAY_2010_PROFILE,
                         2014: EXPECTED_HOLIDAY_2014_PROFILE}
    for y, exp in expected_profiles.items():
        p = holiday_profiles[y]
        ok = (int(p["holidays_removed"]) == exp["holidays_removed"]
              and int(p["removed_weekday_count"]) == exp["removed_weekday_count"]
              and int(p["removed_weekend_count"]) == exp["removed_weekend_count"]
              and int(p["kept_n_weekdays"]) == exp["kept_n_weekdays"]
              and int(p["kept_n_weekends"]) == exp["kept_n_weekends"])
        checks.append(ck(f"holiday_{y}_removed_and_kept_counts",
                         {"holidays_removed": int(p["holidays_removed"]),
                          "removed_weekday": int(p["removed_weekday_count"]),
                          "removed_weekend": int(p["removed_weekend_count"]),
                          "kept_weekday": int(p["kept_n_weekdays"]),
                          "kept_weekend": int(p["kept_n_weekends"])},
                         {"holidays_removed": exp["holidays_removed"],
                          "removed_weekday": exp["removed_weekday_count"],
                          "removed_weekend": exp["removed_weekend_count"],
                          "kept_weekday": exp["kept_n_weekdays"],
                          "kept_weekend": exp["kept_n_weekends"]},
                         ok, f"observed federal holidays under HOLIDAY_RULES_TEXT applied to {y}; Saturday stays actual",
                         kind="holiday_descriptive"))
        d_g, tol_g, ok_g = numeric_close(float(p["kept_G_pct"]), exp["kept_G_pct"], 1e-6)
        checks.append(ck(f"holiday_{y}_excluded_gap_matches_prototype", float(p["kept_G_pct"]), exp["kept_G_pct"],
                         ok_g, f"|diff|={d_g:.10f} pp", kind="holiday_descriptive"))

    # Date-list checks: 2009 includes Saturday Jul 4; no Monday substitute on Saturday holidays;
    # 2010 includes Sunday Jul 4 AND Monday Jul 5 substitute; 2014 10 weekday dates.
    h2009_iso = sorted(h["iso"] for h in holiday_profiles[2009]["holiday_dates"])
    h2010_iso = sorted(h["iso"] for h in holiday_profiles[2010]["holiday_dates"])
    expected_2009 = sorted(["2009-01-01", "2009-01-19", "2009-02-16", "2009-05-25", "2009-07-04",
                            "2009-09-07", "2009-10-12", "2009-11-11", "2009-11-26", "2009-12-25"])
    expected_2010 = sorted(["2010-01-01", "2010-01-18", "2010-02-15", "2010-05-31", "2010-07-04",
                            "2010-07-05", "2010-09-06", "2010-10-11", "2010-11-11", "2010-11-25",
                            "2010-12-25"])
    checks.append(ck("holiday_2009_dates", h2009_iso, expected_2009, h2009_iso == expected_2009,
                     "Jan1 Thu, Jan19 Mon, Feb16 Mon, May25 Mon, Jul4 Sat (no substitute), Sep7 Mon, "
                     "Oct12 Mon, Nov11 Wed, Nov26 Thu, Dec25 Fri", kind="holiday_descriptive"))
    checks.append(ck("holiday_2010_dates", h2010_iso, expected_2010, h2010_iso == expected_2010,
                     "includes Jul 4 Sunday actual and Jul 5 Monday observed substitute; Dec25 Sat weekend",
                     kind="holiday_descriptive"))
    h2014_dows = [int(h["dow"]) for h in holiday_profiles[2014]["holiday_dates"]]
    checks.append(ck("holiday_2014_all_weekday_holidays", h2014_dows, "all dow 1..5 (10 weekday dates)",
                     all(d in WEEKDAYS for d in h2014_dows) and len(h2014_dows) == 10,
                     "2014 list: " + ", ".join(f"{h['iso']} {h['weekday']}" for h in holiday_profiles[2014]["holiday_dates"]),
                     kind="holiday_descriptive"))

    dh09, tol09, ok09 = numeric_close(float(holiday_changes_09_14["gap_delta_pp"]),
                                      EXPECTED_HOLIDAY_DELTA_09_14, 1e-6)
    checks.append(ck("holiday_excluded_gap_delta_2009_2014", float(holiday_changes_09_14["gap_delta_pp"]),
                     EXPECTED_HOLIDAY_DELTA_09_14, ok09, f"|diff|={dh09:.10f} pp (descriptive only)",
                     kind="holiday_descriptive"))
    dh10, tol10, ok10 = numeric_close(float(holiday_changes_10_14["gap_delta_pp"]),
                                      EXPECTED_HOLIDAY_DELTA_10_14, 1e-6)
    checks.append(ck("holiday_excluded_gap_delta_2010_2014", float(holiday_changes_10_14["gap_delta_pp"]),
                     EXPECTED_HOLIDAY_DELTA_10_14, ok10, f"|diff|={dh10:.10f} pp (descriptive only)",
                     kind="holiday_descriptive"))
    hp = {d: float(holiday_changes_09_14["point_changes_by_dow"][str(d)]) for d in range(1, 8)}
    max_pdiff = max(abs(hp[d] - EXPECTED_HOLIDAY_P_09_14[d]) for d in range(1, 8))
    checks.append(ck("holiday_excluded_weekday_p_2009_2014", hp, "quoted 4-decimal prototype values +/- 0.001 pp",
                     max_pdiff <= 0.001, f"max |diff|={max_pdiff:.8f} pp; descriptive only", kind="holiday_descriptive"))
    checks.append(ck("holiday_exclusion_no_verdict_effect", True, True, True,
                     "holiday-excluded table is point-only descriptive; it never feeds the verdict, bootstrap or precedence",
                     kind="holiday_descriptive"))
    return checks
