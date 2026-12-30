"""Worked examples: annual descriptive series, overlap calibration, holidays, year contrast."""

from __future__ import annotations

from typing import Any

from src.config import DOW_NAMES
from src.example_formats import mean1, pct, gap2, gap_raw, verdict_phrase
from src.examples_core import _ex
from src.holidays import HOLIDAY_RULES_TEXT


def _bw(x: Any) -> str:
    return "true" if bool(x) else "false"


def build_annual_examples(annual_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    roles = {
        2009: "anchor year of the primary 2009->2014 verdict comparison",
        2010: "start year of the 2010-anchor comparison baseline and gap-tie year",
        2014: "end year of both comparisons",
    }
    for a in annual_rows:
        y = int(a["year"])
        role = roles.get(y, "descriptive annual context only; not an anchor start or verdict input")
        src = str(a["source"])
        task = (
            f"From the harmonized CDC/SSA daily U.S. birth-series row for calendar year {y}, compute the pooled "
            "weekday per-date mean W, pooled weekend per-date mean E, and pooled birth gap G=100*(W-E)/W percent, "
            "and report the row's role in the 2009-anchor comparison and the 2010-anchor baseline."
        )
        inputs = (
            f"Year {y} harmonized row (source={src}); calendar dates={int(a['n_dates'])} "
            f"(weekday dates={int(a['n_weekdays'])}, weekend dates={int(a['n_weekends'])}); "
            f"weekday birth total={int(a['weekday_total'])}, weekend birth total={int(a['weekend_total'])}, "
            f"annual total births={int(a['total_births'])}. "
            "Harmonization rule: CDC_NCHS rows for years <=1999 and SSA rows for years >=2000."
        )
        output = (
            f"{y} ({src}): W={mean1(a['W'])} births per weekday date, E={mean1(a['E'])} births per weekend date, "
            f"G={gap2(a['G_pct'])} (raw {gap_raw(a['G_pct'])}); weekday total={int(a['weekday_total'])}, "
            f"weekend total={int(a['weekend_total'])}, total births={int(a['total_births'])}. "
            f"Role: {role}. This annual row is descriptive context for the 1994-2014 series; the anchor years' values "
            "enter the gap comparisons, and the row belongs to the annual descriptive series."
        )
        pred_our = (
            f"{y} harmonized annual row: source={src}, dates={int(a['n_dates'])}, total births={int(a['total_births'])}, "
            f"W={mean1(a['W'])}, E={mean1(a['E'])}, G={gap2(a['G_pct'])} (raw {gap_raw(a['G_pct'])}); role={role}."
        )
        pred_base = (
            f"Annual row {y} carries no separate 2010-anchor baseline calculation; its role in that comparison is: "
            f"{role}. The comparison baseline compares 2010 to 2014, not 2009 to 2010."
        )
        examples.append(_ex(
            "annual_descriptive_series_row", task, inputs, output, pred_our, pred_base,
            {"year": y, "source": src, "role": role, "annual_series_years": [1994, 2014]},
        ))
    return examples


def build_calibration_examples(overlap: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    window_lo = float(overlap["gap_diff_window_pp"][0])
    window_hi = float(overlap["gap_diff_window_pp"][1])
    tol = float(overlap["gap_diff_tolerance_pp"])
    allowed_lo = window_lo - tol
    allowed_hi = window_hi + tol
    for row in overlap["rows"]:
        y = int(row["year"])
        diff = float(row["gap_diff_ssa_minus_cdc_pp"])
        inside = bool(allowed_lo <= diff <= allowed_hi)
        task = (
            f"For overlap-calibration year {y} of the CDC and SSA daily U.S. birth tables, compute CDC pooled gap "
            f"G_cdc and SSA pooled gap G_ssa on the shared dates, their difference G_ssa-G_cdc in percentage points, "
            f"and state whether it lies in the declared 2000-2003 difference window {window_lo:.2f}-{window_hi:.2f} pp "
            f"with +/-{tol:.2f} pp tolerance. This is calibration only and never harmonized-series input."
        )
        inputs = (
            f"{y} shared dates={int(row['n_shared_dates'])} (weekday={int(row['n_weekday_dates'])}, "
            f"weekend={int(row['n_weekend_dates'])}); CDC weekday mean={float(row['cdc_weekday_mean']):.6f}, "
            f"weekend mean={float(row['cdc_weekend_mean']):.6f}, gap={float(row['cdc_gap_pct']):.6f}%; "
            f"SSA weekday mean={float(row['ssa_weekday_mean']):.6f}, weekend mean={float(row['ssa_weekend_mean']):.6f}, "
            f"gap={float(row['ssa_gap_pct']):.6f}%. Calibration window={window_lo:.2f}-{window_hi:.2f} pp, "
            f"tolerance=+/-{tol:.2f} pp (accepted bounds {allowed_lo:.2f}-{allowed_hi:.2f} pp). "
            "Harmonized series uses CDC<=1999 + SSA>=2000, never CDC overlap rows."
        )
        output = (
            f"Overlap {y}: CDC gap={float(row['cdc_gap_pct']):.4f}%, SSA gap={float(row['ssa_gap_pct']):.4f}%; "
            f"SSA minus CDC={diff:+.6f} pp; accepted bounds {allowed_lo:.2f}-{allowed_hi:.2f} pp; "
            f"inside calibrated window={_bw(inside)}. Calibration check only: the row does not enter the harmonized "
            "1994-2014 series and has no verdict or comparison-baseline role."
        )
        pred_our = (
            f"Overlap {y}: SSA-CDC gap difference={diff:+.6f} pp; inside window {window_lo}-{window_hi} pp "
            f"with tolerance {tol}={_bw(inside)}; calibration only, not harmonized-series data."
        )
        pred_base = (
            f"Overlap row {y} is calibration-only and does not alter the 2010-anchor comparison baseline; "
            "the baseline remains the SSA 2010->2014 weekend/weekday comparison."
        )
        examples.append(_ex(
            "overlap_harmonization_calibration_row", task, inputs, output, pred_our, pred_base,
            {"year": y, "calibration_only": True, "window_pp": [window_lo, window_hi],
             "tolerance_pp": tol, "accepted_pp": [allowed_lo, allowed_hi]},
        ))
    return examples


def build_holiday_examples(holiday_profiles: dict[int, dict[str, Any]],
                           holiday_changes: dict[str, Any],
                           baseline: dict[str, Any]) -> list[dict[str, Any]]:
    p09 = holiday_profiles[2009]
    p14 = holiday_profiles[2014]
    rem09 = {d: sum(1 for h in p09["holiday_dates"] if int(h["dow"]) == d) for d in range(1, 8)}
    rem14 = {d: sum(1 for h in p14["holiday_dates"] if int(h["dow"]) == d) for d in range(1, 8)}
    hc = holiday_changes["2009_2014"]
    base_eff = str(baseline["verdict"]["effective_verdict"])
    examples: list[dict[str, Any]] = []
    for d in range(1, 8):
        ds = str(d)
        name = DOW_NAMES[d]
        ch = float(hc["point_changes_by_dow"][ds])
        task = (
            f"In the holiday-exclusion descriptive sensitivity table for the 2009->2014 weekday/weekend U.S. birth "
            "comparison, remove observed federal holiday dates for each year (Sunday-falling Independence Day and "
            "Veterans Day add Monday substitutes; Saturday holidays remain on their actual date), then compute the "
            f"holiday-excluded {name} per-date mean percent change, kept counts by weekday, and holiday dates removed "
            f"on {name}. This is point-only descriptive context, with no bootstrap interval or verdict."
        )
        inputs = (
            f"Holiday rules: {HOLIDAY_RULES_TEXT} "
            f"2009: holidays removed={int(p09['holidays_removed'])} (weekday={int(p09['removed_weekday_count'])}, "
            f"weekend={int(p09['removed_weekend_count'])}); kept dates={int(p09['kept_n_dates'])} "
            f"(weekday={int(p09['kept_n_weekdays'])}, weekend={int(p09['kept_n_weekends'])}); "
            f"{name} kept dates={int(p09['kept_counts_by_dow'][ds])}, holiday dates on {name}={rem09[d]}, "
            f"kept mean={float(p09['kept_means_by_dow'][ds]):.6f}. "
            f"2014: holidays removed={int(p14['holidays_removed'])} (weekday={int(p14['removed_weekday_count'])}, "
            f"weekend={int(p14['removed_weekend_count'])}); kept dates={int(p14['kept_n_dates'])} "
            f"(weekday={int(p14['kept_n_weekdays'])}, weekend={int(p14['kept_n_weekends'])}); "
            f"{name} kept dates={int(p14['kept_counts_by_dow'][ds])}, holiday dates on {name}={rem14[d]}, "
            f"kept mean={float(p14['kept_means_by_dow'][ds]):.6f}."
        )
        gap_ctx = (
            f"Kept 2009 weekday mean={mean1(p09['kept_W'])}, weekend mean={mean1(p09['kept_E'])}, "
            f"gap={gap2(p09['kept_G_pct'])} (raw {gap_raw(p09['kept_G_pct'])}); kept 2014 weekday mean="
            f"{mean1(p14['kept_W'])}, weekend mean={mean1(p14['kept_E'])}, gap={gap2(p14['kept_G_pct'])} "
            f"(raw {gap_raw(p14['kept_G_pct'])}); holiday-excluded gap change={float(hc['gap_delta_pp']):+.2f} pp "
            f"(fall magnitude {abs(float(hc['gap_delta_pp'])):.2f} pp); holiday-excluded weekday mean change="
            f"{pct(hc['weekday_mean_pct_change'])}; weekend mean change={pct(hc['weekend_mean_pct_change'])}."
        )
        output = (
            f"Holiday-excluded {name}: 2009 kept dates={int(p09['kept_counts_by_dow'][ds])} "
            f"(holiday dates on {name}={rem09[d]}), kept mean={mean1(p09['kept_means_by_dow'][ds])}; "
            f"2014 kept dates={int(p14['kept_counts_by_dow'][ds])} (holiday dates on {name}={rem14[d]}), "
            f"kept mean={mean1(p14['kept_means_by_dow'][ds])}; holiday-excluded percent change={pct(ch)}. "
            f"{gap_ctx} Descriptive only: no bootstrap interval, no verdict substitution; the unfiltered primary "
            f"comparison verdict and the 2010-anchor baseline effective verdict ({base_eff}) remain governed by "
            "the unfiltered rule evaluation."
        )
        pred_our = (
            f"Holiday-excluded {name}: 2009 kept dates={int(p09['kept_counts_by_dow'][ds])}, kept mean="
            f"{mean1(p09['kept_means_by_dow'][ds])}; 2014 kept dates={int(p14['kept_counts_by_dow'][ds])}, kept mean="
            f"{mean1(p14['kept_means_by_dow'][ds])}; percent change={pct(ch)}; holiday-excluded gap context "
            f"2009 {gap2(p09['kept_G_pct'])} -> 2014 {gap2(p14['kept_G_pct'])}, change "
            f"{float(hc['gap_delta_pp']):+.2f} pp; descriptive point-only table."
        )
        pred_base = (
            f"Holiday-exclusion sensitivity defines no 2010-anchor baseline endpoint and changes no verdict; "
            f"the 2010-anchor comparison-baseline verdict remains {verdict_phrase(base_eff)} on unfiltered data; "
            f"this holiday-excluded descriptive gap change is {float(hc['gap_delta_pp']):+.2f} pp."
        )
        examples.append(_ex(
            "holiday_excluded_descriptive_weekday_row", task, inputs, output, pred_our, pred_base,
            {"weekday": name, "dow": int(d), "holiday_removed_2009": rem09[d],
             "holiday_removed_2014": rem14[d], "kept_dates_2009": int(p09["kept_counts_by_dow"][ds]),
             "kept_dates_2014": int(p14["kept_counts_by_dow"][ds]),
             "sensitivity_status": "descriptive point-only; no bootstrap; no verdict effect"},
        ))
    return examples


def build_contrast_examples(contrast: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    tie = float(contrast["gap_tie_abs_pp"])
    base_eff = str(baseline["verdict"]["effective_verdict"])
    for d in range(1, 8):
        ds = str(d)
        name = DOW_NAMES[d]
        row = contrast["weekday_rows"][ds]
        task = (
            f"Compute the descriptive per-weekday percent change in harmonized SSA U.S. birth counts between anchor "
            f"years 2009 and 2010 for {name}, as the named 2009-to-2010 gap-tie contrast. Report date counts, totals, "
            "per-date means, percent change, and state that this contrast is descriptive only, not a verdict comparison."
        )
        inputs = (
            f"2009 {name}: dates={int(row['n_dates_base'])}, births={int(row['total_base'])}, "
            f"per-date mean={float(row['mean_base']):.6f}; 2010 {name}: dates={int(row['n_dates_end'])}, "
            f"births={int(row['total_end'])}, per-date mean={float(row['mean_end']):.6f}. "
            f"Overall anchor gaps: G2009={float(contrast['year0_G_pct']):.6f}%, G2010={float(contrast['year1_G_pct']):.6f}%, "
            f"gap tie magnitude={tie:.6f} pp."
        )
        output = (
            f"{name} 2009->2010 descriptive contrast: 2009 mean={mean1(row['mean_base'])} -> 2010 "
            f"mean={mean1(row['mean_end'])} births per {name} date, change={pct(row['pct_change'])}. "
            f"Gap contrast context: G2009={gap2(contrast['year0_G_pct'])} (raw {gap_raw(contrast['year0_G_pct'])}), "
            f"G2010={gap2(contrast['year1_G_pct'])} (raw {gap_raw(contrast['year1_G_pct'])}), "
            f"gap change={float(contrast['gap_change_pp']):+.2f} pp, tie magnitude={tie:.6f} pp. "
            "Descriptive contrast only: this is the gap-tie anchor-year contrast, not a verdict comparison; the "
            f"comparison baseline is instead 2010->2014 with effective verdict {verdict_phrase(base_eff)}, "
            "and the primary verdict remains the 2009-anchor comparison against 2014."
        )
        pred_our = (
            f"{name} 2009->2010 descriptive contrast change={pct(row['pct_change'])}; 2009 mean="
            f"{mean1(row['mean_base'])}, 2010 mean={mean1(row['mean_end'])}; anchor gap tie={tie:.6f} pp; "
            "descriptive only, not a verdict."
        )
        pred_base = (
            f"The 2009->2010 contrast for {name} ({pct(row['pct_change'])}) is not the 2010-anchor comparison "
            f"baseline; the baseline is 2010->2014 and its verdict remains {verdict_phrase(base_eff)}."
        )
        examples.append(_ex(
            "year_contrast_gap_tie_2009_to_2010_row", task, inputs, output, pred_our, pred_base,
            {"weekday": name, "dow": int(d), "contrast_years": [2009, 2010],
             "gap_tie_pp": tie, "descriptive_only": True},
        ))
    return examples
