"""Reference/sanity checks against the plan's quoted values (hard gates before bootstrapping).

Integer totals are exact; rounded births/G/p targets carry the plan's tolerances
(+/-0.05 births, +/-0.02 percentage points); the quoted 2010 SD/SE targets
(968.1, 59.9, 586.0, 57.5, 83.0) match the ddof=0 population-SD convention and
are checked with rounding tolerance +/-0.05 births. The ddof=1 sample-SD values
required by the plan line are reported separately in the yearly table/noise block.
"""

from __future__ import annotations

from typing import Any

from src.config import (
    CONTRAST_1994_2010_EXPECTED,
    DOW_NAMES,
    OVERLAP_CALIBRATION_DIFF_TOL,
    OVERLAP_CALIBRATION_DIFF_WINDOW,
    REFERENCE_E_1994,
    REFERENCE_E_2010,
    REFERENCE_E_2014,
    REFERENCE_E_PCT_CHANGE,
    REFERENCE_GAP_DECOMPOSITION,
    REFERENCE_GAP_PCT,
    REFERENCE_NOISE_EFFECT,
    REFERENCE_POOLED_WEEKDAY_PCT,
    REFERENCE_SD_SE_DDOF0,
    REFERENCE_TOTALS,
    REFERENCE_TOTAL_PCT,
    REFERENCE_TUE_2010,
    REFERENCE_TUE_2014,
    REFERENCE_TUE_PCT,
    REFERENCE_W_1994,
    REFERENCE_WEEKDAY_PCT,
)

BIRTH_TOL = 0.05
PCT_TOL = 0.02
SD_TOL = 0.05
RANGE_TOL = 0.02


def _row(check_id: str, category: str, quantity: str, expected: Any, actual: Any, tolerance: Any,
         passed: bool, note: str, hard: bool = True) -> dict[str, Any]:
    return {
        "check_id": check_id, "category": category, "quantity": quantity,
        "expected": expected, "actual": actual, "tolerance": tolerance,
        "hard": bool(hard), "pass": bool(passed), "note": note,
    }


def build_reference_checks(ctx: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all reference checks quoted in the artifact plan."""
    rows: list[dict[str, Any]] = []
    yearly = ctx["yearly"]
    wtab = ctx["weekday_table"]
    gtab = ctx["group_table"]
    totals = ctx["totals"]
    contrast = ctx["contrast"]
    decomp = ctx["decomposition"]
    calib = ctx["calibration"]
    dc = ctx["date_counts"]
    noise = ctx["noise"]
    identity_resid = float(ctx["group_identity_max_abs_residual"])

    def add_num(check_id: str, category: str, quantity: str, expected: float, actual: float, tol: float,
                unit: str = "", hard: bool = True, note: str = "") -> None:
        passed = abs(actual - expected) <= tol + 1e-12
        rows.append(_row(check_id, category, quantity, expected, actual, {"abs": tol, "unit": unit},
                         passed, note, hard))

    # ---- integer totals (hard, exact) ----
    for y in ("2010", "2014"):
        exp = REFERENCE_TOTALS[y]
        act = totals[f"total_{y}"]
        rows.append(_row(f"total_{y}", "integer_total", f"total births {y}", int(exp), int(act), {"exact": 0},
                         int(act) == int(exp), "integer totals hard", hard=True))

    # ---- pooled weekday / total percent changes ----
    actual_pooled = wtab["pooled"]["pct_change_2010_to_2014"]
    passed = abs(actual_pooled - REFERENCE_POOLED_WEEKDAY_PCT) <= PCT_TOL or abs(actual_pooled - (-2.17)) <= PCT_TOL
    rows.append(_row("pooled_weekday_pct_change", "rounded_percent_change", "pooled weekday per-date mean change 2010->2014",
                     "-2.16 (or -2.17 within 0.02)", actual_pooled, {"abs": PCT_TOL, "unit": "percentage points"},
                     passed, "plan accepts -2.17 within 0.02 of -2.16", hard=True))
    add_num("total_change_pct", "rounded_percent_change", "total births change 2010->2014",
            REFERENCE_TOTAL_PCT, totals["total_change_pct"], PCT_TOL, "percentage points", True, "")

    # ---- 1994, 2010, 2014 gap G ----
    add_num("G_1994", "rounded_gap_pct", "weekday-weekend gap G 1994", REFERENCE_GAP_PCT["1994"],
            yearly["1994"]["gap_pct_G"], PCT_TOL, "percentage points", True, "")
    add_num("G_2010", "rounded_gap_pct", "weekday-weekend gap G 2010", REFERENCE_GAP_PCT["2010"],
            yearly["2010"]["gap_pct_G"], PCT_TOL, "percentage points", True, "")
    add_num("G_2014", "rounded_gap_pct", "weekday-weekend gap G 2014", REFERENCE_GAP_PCT["2014"],
            yearly["2014"]["gap_pct_G"], PCT_TOL, "percentage points", True, "")

    # ---- 1994 W/E and 2010/2014 E means, E change ----
    add_num("W_1994", "rounded_mean_births", "weekday per-date mean W 1994", REFERENCE_W_1994,
            yearly["1994"]["weekday_mean_W"], BIRTH_TOL, "births per date", True, "")
    add_num("E_1994", "rounded_mean_births", "weekend per-date mean E 1994", REFERENCE_E_1994,
            yearly["1994"]["weekend_mean_E"], BIRTH_TOL, "births per date", True, "")
    add_num("E_2010", "rounded_mean_births", "weekend per-date mean E 2010", REFERENCE_E_2010,
            yearly["2010"]["weekend_mean_E"], BIRTH_TOL, "births per date", True, "")
    add_num("E_2014", "rounded_mean_births", "weekend per-date mean E 2014", REFERENCE_E_2014,
            yearly["2014"]["weekend_mean_E"], BIRTH_TOL, "births per date", True, "")
    e_change = 100.0 * (yearly["2014"]["weekend_mean_E"] - yearly["2010"]["weekend_mean_E"]) / yearly["2010"]["weekend_mean_E"]
    add_num("E_weekend_pct_change_2010_2014", "rounded_percent_change", "weekend per-date mean change 2010->2014",
            REFERENCE_E_PCT_CHANGE, e_change, PCT_TOL, "percentage points", True, "")

    # ---- Tuesday means and percent change ----
    t2010 = wtab["2"]["mean_births_per_date_2010"]
    t2014 = wtab["2"]["mean_births_per_date_2014"]
    tpct = wtab["2"]["pct_change_2010_to_2014"]
    add_num("Tue_mean_2010", "rounded_mean_births", "Tuesday per-date mean births 2010", REFERENCE_TUE_2010,
            t2010, BIRTH_TOL, "births per date", True, "")
    add_num("Tue_mean_2014", "rounded_mean_births", "Tuesday per-date mean births 2014", REFERENCE_TUE_2014,
            t2014, BIRTH_TOL, "births per date", True, "")
    add_num("Tue_pct_change", "rounded_percent_change", "Tuesday per-date percent change 2010->2014",
            REFERENCE_TUE_PCT, tpct, PCT_TOL, "percentage points", True, "")

    # ---- seven weekday percent changes ----
    for d in range(1, 8):
        add_num(f"weekday_pct_dow{d}_{DOW_NAMES[d]}", "rounded_percent_change",
                f"{DOW_NAMES[d]} per-date percent change 2010->2014", float(REFERENCE_WEEKDAY_PCT[d]),
                wtab[str(d)]["pct_change_2010_to_2014"], PCT_TOL, "percentage points", True, "")

    # ---- 2010 SD/SE noise scale (quoted targets match ddof=0 population SD) ----
    sd_map = {
        "weekday_sd_2010": noise["weekday_daily_sd_ddof0"],
        "weekday_se_2010": noise["weekday_se_ddof0"],
        "weekend_sd_2010": noise["weekend_daily_sd_ddof0"],
        "weekend_se_2010": noise["weekend_se_ddof0"],
        "se_diff_2010": noise["se_of_weekday_weekend_difference_ddof0"],
    }
    for key, expected in REFERENCE_SD_SE_DDOF0.items():
        add_num(key, "sd_se_ddof0_population_convention", f"{key} (ddof=0)",
                float(expected), float(sd_map[key]), SD_TOL, "births", True,
                "quoted SD/SE targets match ddof=0 population SD; ddof=1 sample SD also reported separately")

    # ---- 1994->2010 descriptive contrast ----
    ce = CONTRAST_1994_2010_EXPECTED
    for d, name in ((2, "Tuesday"), (3, "Wednesday"), (4, "Thursday")):
        grade = contrast[str(d)]["pct_change_1994_to_2010"]
        lo, hi = ce["Tuesday_gain_min"], ce["Tuesday_gain_max"]
        passed = (lo - RANGE_TOL) <= grade <= (hi + RANGE_TOL)
        rows.append(_row(f"contrast_1994_2010_{name}_gain", "range_percent_change",
                         f"{name} 1994->2010 percent change", f"[{lo}, {hi}] +/- {RANGE_TOL}",
                         grade, {"range": [lo, hi], "abs_margin": RANGE_TOL}, passed,
                         "Tuesday-Thursday gains expected between 6.96 and 7.83", True))
    add_num("contrast_1994_2010_Friday_gain", "rounded_percent_change", "Friday 1994->2010 percent change",
            ce["Friday_gain"], contrast["5"]["pct_change_1994_to_2010"], PCT_TOL, "percentage points", True, "")
    add_num("contrast_1994_2010_Saturday_gain", "rounded_percent_change", "Saturday 1994->2010 percent change",
            ce["Saturday_gain"], contrast["6"]["pct_change_1994_to_2010"], PCT_TOL, "percentage points", True, "")
    add_num("contrast_1994_2010_Sunday_gain", "rounded_percent_change", "Sunday 1994->2010 percent change",
            ce["Sunday_gain"], contrast["7"]["pct_change_1994_to_2010"], PCT_TOL, "percentage points", True, "")
    add_num("contrast_1994_2010_gap_rise", "rounded_gap_rise", "gap rise 1994->2010 (26.63->38.88)",
            ce["gap_rise_points"], contrast["gap"]["gap_rise_1994_to_2010_points"], PCT_TOL, "percentage points", True, "")

    # ---- gap decomposition reference targets ----
    gd = REFERENCE_GAP_DECOMPOSITION
    add_num("gap_fall_2010_2014", "gap_decomposition", "gap fall G(2010)-G(2014)", gd["gap_fall_points"],
            decomp["gap_fall_points"], PCT_TOL, "percentage points", True, "")
    add_num("gap_counterfactual_Gcf", "gap_decomposition", "counterfactual gap with weekend held at 2010 value",
            gd["gcf_pct"], decomp["Gcf_weekend_held_at_2010_pct"], PCT_TOL, "percentage points", True, "")
    add_num("weekday_only_share", "gap_decomposition", "weekday-only share of gap fall", gd["weekday_only_share"],
            decomp["weekday_only_share"], PCT_TOL, "share (0-1)", True, "")
    add_num("weekend_only_share", "gap_decomposition", "weekend-only share of gap fall", gd["weekend_share"],
            decomp["weekend_only_share"], PCT_TOL, "share (0-1)", True, "")

    # ---- noise / effect-size references ----
    ne = REFERENCE_NOISE_EFFECT
    add_num("gap_fall_births_equiv_417", "noise_effect_size", "gap fall in births per weekday date (2010 W basis, ~417)",
            float(ne["gap_fall_birth_equiv_2010_basis"]), float(noise["gap_fall_births_per_weekday_date_2010_W_basis"]),
            2.0, "births per weekday date", True, "")
    add_num("gap_fall_in_se_multiples_5", "noise_effect_size", "gap fall / SE of weekday-weekend difference (~5 SEs)",
            float(ne["gap_fall_in_se_multiples"]), float(noise["gap_fall_in_se_multiples_ddof0"]),
            0.2, "SE multiples", True, "uses ddof=0 quoted SE of difference 83.0; ddof=1 gives 4.9999 as well")

    # ---- overlap calibration 2000-2003 ----
    lo, hi = OVERLAP_CALIBRATION_DIFF_WINDOW
    tol = OVERLAP_CALIBRATION_DIFF_TOL
    for yr in calib["rows"]:
        diff = yr["gap_diff_ssa_minus_cdc_points"]
        passed = (lo - tol) <= diff <= (hi + tol)
        rows.append(_row(f"overlap_calibration_gap_diff_{yr['year']}", "overlap_calibration",
                         f"SSA minus CDC gap difference {yr['year']}", f"[{lo}, {hi}] +/- {tol}",
                         diff, {"range": [lo, hi], "abs_margin": tol}, passed,
                         "calibration only; CDC 2000-2003 not in harmonized series", True))
    rows.append(_row("overlap_calibration_rows", "overlap_calibration",
                     "overlap rows each table 2000-2003 (1,461 dates)", [1461, 1461],
                     [calib["overlap_rows_cdc"], calib["overlap_rows_ssa"]], {"exact": 0},
                     calib["overlap_rows_cdc"] == 1461 and calib["overlap_rows_ssa"] == 1461,
                     "calibration only", True))
    rows.append(_row("overlap_calibration_dates_equal", "overlap_calibration",
                     "2000-2003 date sets equal between CDC and SSA", True,
                     bool(calib["overlap_dates_equal"]), {"exact": 0}, bool(calib["overlap_dates_equal"]),
                     "calibration only", True))

    # ---- weekday date counts (52/53 pattern) ----
    expected_counts = {
        "1994": {"1": 52, "2": 52, "3": 52, "4": 52, "5": 52, "6": 53, "7": 52, "n_weekdays": 260, "n_weekends": 105},
        "2010": {"1": 52, "2": 52, "3": 52, "4": 52, "5": 53, "6": 52, "7": 52, "n_weekdays": 261, "n_weekends": 104},
        "2014": {"1": 52, "2": 52, "3": 53, "4": 52, "5": 52, "6": 52, "7": 52, "n_weekdays": 261, "n_weekends": 104},
    }
    for yr, exp in expected_counts.items():
        act = dc[yr]
        act_slim = {str(d): int(act["counts_by_dow"][str(d)]) for d in range(1, 8)}
        act_slim["n_weekdays"] = int(act["n_weekdays"])
        act_slim["n_weekends"] = int(act["n_weekends"])
        rows.append(_row(f"weekday_date_counts_{yr}", "date_counts", f"weekday date counts {yr}",
                         exp, act_slim, {"exact": 0}, exp == act_slim,
                         "2010 has 53 Fridays; 2014 has 53 Wednesdays; 1994 has 53 Saturdays", True))

    # ---- combined-group date counts and mean identity ----
    exp_group_counts = {
        "TTh": {"2010": 156, "2014": 157},
        "WTh": {"2010": 104, "2014": 105},
        "weekend": {"2010": 104, "2014": 104},
        "MonFri": {"2010": 105, "2014": 104},
        "weekday": {"2010": 261, "2014": 261},
    }
    for g, exp in exp_group_counts.items():
        act = {"2010": int(gtab[g]["n_dates_2010"]), "2014": int(gtab[g]["n_dates_2014"])}
        rows.append(_row(f"group_date_counts_{g}", "group_date_counts", f"date counts {g}",
                         exp, act, {"exact": 0}, exp == act, "combined group date counts", True))
    rows.append(_row("combined_group_mean_identity", "group_identity",
                     "group mean == total births on group dates / group date count == weighted per-date mean (all 5 groups, 2010 & 2014)",
                     "max abs residual <= 1e-9", identity_resid, {"abs": 1e-9, "unit": "births"},
                     identity_resid <= 1e-9, "combined-group mean identity exact to floating residual", True))

    hard_failed = [r["check_id"] for r in rows if r["hard"] and not r["pass"]]
    soft_failed = [r["check_id"] for r in rows if (not r["hard"]) and not r["pass"]]
    return {
        "checks": rows,
        "n_checks": len(rows),
        "hard_checks_count": sum(1 for r in rows if r["hard"]),
        "all_hard_passed": len(hard_failed) == 0,
        "hard_failed_ids": hard_failed,
        "soft_checks_count": sum(1 for r in rows if not r["hard"]),
        "soft_failed_ids": soft_failed,
        "tolerances": {"births_abs": BIRTH_TOL, "pct_points_abs": PCT_TOL, "sd_se_abs": SD_TOL,
                       "contrast_range_margin": RANGE_TOL, "integer_total": "exact"},
        "ddof_convention_note": (
            "The quoted SD/SE targets 968.1, 59.9, 586.0, 57.5, 83.0 match population SD (ddof=0); "
            "the plan line names ddof=1 sample SD, whose values 969.96, 60.04, 588.88, 57.74, 83.30 are also "
            "reported in the yearly table/noise block; this convention difference does not change the verdict."
        ),
    }


def assert_reference_hard_pass(ref: dict[str, Any]) -> None:
    """Stop before bootstrapping if any hard reference check fails (never fudge numbers)."""
    if not ref["all_hard_passed"]:
        raise RuntimeError(f"Hard reference checks failed: {ref['hard_failed_ids']}; refusing to bootstrap")
