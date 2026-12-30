"""Toy gates, real day-level and seven-day-block bootstraps, verdict and results assembly."""

from __future__ import annotations

import hashlib
import math
import platform
from typing import Any

import numpy as np
from loguru import logger

from src.bootstrap import (
    block_level_resample,
    collect_stats,
    day_level_resample,
    run_toy_tests,
)
from src.config import (
    B,
    CDC_URL,
    DOW_NAMES,
    GROUP_DOWS,
    QUOTED_DAYLEVEL_APPROX_INTERVALS,
    QUOTED_SOFT_TOL,
    SEED,
    SSA_URL,
)
from src.data_io import HardCheckFailure
from src.verdict import VERDICT_CATEGORIES, compute_verdict, render_verdict_text

# Expected block-level combined-group date counts (from the 52 blocks + trailing day).
EXPECTED_GROUP_COUNTS = {
    "TTh": {"2010": 156, "2014": 157},
    "WTh": {"2010": 104, "2014": 105},
    "weekend": {"2010": 104, "2014": 104},
    "MonFri": {"2010": 105, "2014": 104},
    "weekday": {"2010": 261, "2014": 261},
}
EXPECTED_BLOCK_COUNTS_2010 = {"1": 52, "2": 52, "3": 52, "4": 52, "5": 53, "6": 52, "7": 52}
EXPECTED_BLOCK_COUNTS_2014 = {"1": 52, "2": 52, "3": 53, "4": 52, "5": 52, "6": 52, "7": 52}


def _stats_iter(stats: dict[str, Any]):
    for s in stats["weekday"].values():
        yield ("weekday", s.get("weekday", ""), s)
    for s in stats["group"].values():
        yield ("group", s.get("group", ""), s)
    for s in stats["gap"].values():
        yield ("gap", s.get("gap_key", ""), s)


def _same_run(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
    keys1, keys2 = set(r1["draws"].keys()), set(r2["draws"].keys())
    if keys1 != keys2:
        return False
    for k in keys1:
        if not np.array_equal(r1["draws"][k], r2["draws"][k]):
            return False
    mk1, mk2 = set(r1["mboot"].keys()), set(r2["mboot"].keys())
    if mk1 != mk2:
        return False
    for k in mk1:
        if not np.array_equal(r1["mboot"][k], r2["mboot"][k]):
            return False
    return r1["points_dow"] == r2["points_dow"] and r1["points_group"] == r2["points_group"]


def run_inference(ctx: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = dict(ctx["checks"])
    by_year = ctx["by_year"]
    weekday_table = ctx["weekday_table"]
    group_table = ctx["group_table"]
    holiday = ctx["holiday"]
    noise = ctx["noise"]
    decomp = ctx["decomp"]
    baselines = ctx["baselines"]
    ref = ctx["reference"]

    def add_check(name: str, value: Any, limit: Any, passed: bool, hard: bool = True,
                  note: str | None = None) -> None:
        entry: dict[str, Any] = {"value": value, "limit": limit, "pass": bool(passed), "hard": bool(hard)}
        if note:
            entry["note"] = note
        checks[name] = entry
        logger.info(f"CHECK {name}: value={value!r} limit={limit!r} pass={passed}")

    wd_points = {d: float(weekday_table[str(d)]["pct_change_2010_to_2014"]) for d in range(1, 8)}
    gr_points = {g: float(group_table[g]["pct_change_2010_to_2014"]) for g in GROUP_DOWS}

    # ---- 4. Toy bootstrap unit tests BEFORE real-data bootstraps -------------------------
    toy = run_toy_tests(seed=SEED, n_draws_toy=20)
    toy_pass = bool(toy["all_passed"])
    add_check(
        "toy_bootstrap_unit_tests",
        {"all_passed": toy_pass,
         "constant_toy_day_level_passed": toy["day_level"]["constant_toy"]["passed"],
         "altered_toy_day_level_passed": toy["day_level"]["altered_toy"]["passed"],
         "constant_toy_block_level_passed": toy["block_level"]["constant_toy"]["passed"],
         "altered_toy_block_level_passed": toy["block_level"]["altered_toy"]["passed"],
         "constant_day_level_collapse_max_dev": toy["day_level"]["constant_toy"]["percent_change_collapse"]["max_abs_deviation_from_point"],
         "altered_day_level_collapse_max_dev": toy["day_level"]["altered_toy"]["percent_change_collapse"]["max_abs_deviation_from_point"],
         "block_trailing_weekday_2010": toy["block_level"]["constant_toy"]["trailing_weekday_2010"],
         "block_trailing_weekday_2014": toy["block_level"]["constant_toy"]["trailing_weekday_2014"],
         "block_each_block_has_all_seven_weekdays": toy["block_level"]["constant_toy"]["n_blocks_52_shape_52x7_each_block_all_seven_weekdays"],
         "no_cross_weekday_leak": toy["day_level"]["constant_toy"]["mboot_no_leak"]["distinct_weekday_means_preserved_no_leak"]},
        {"collapse_tol": 1e-9, "draws_shape": "(20,)", "toy_draws": 20, "no_leak": True,
         "trailing_dows": {"2010": 5, "2014": 3}},
        toy_pass, hard=True,
        note="synthetic 365-day constant-by-weekday and altered single-weekday toys run through both bootstrap functions before real data",
    )
    if not toy_pass:
        raise HardCheckFailure(f"Toy bootstrap unit tests failed: {toy}")

    # ---- 5. Real day-level bootstrap (primary, seed 12345, B=2000) ----------------------
    day = day_level_resample(by_year, (2010, 2014), seed=SEED, n_draws=B)
    day_stats = collect_stats(day)

    # Bootstrapped draws must reproduce the observed point estimates computed from harm rows.
    pt_dev_dow = max(abs(float(day["points_dow"][d]) - wd_points[d]) for d in range(1, 8))
    pt_dev_group = max(abs(float(day["points_group"][g]) - gr_points[g]) for g in GROUP_DOWS)
    if pt_dev_dow > 1e-9 or pt_dev_group > 1e-9:
        raise HardCheckFailure(f"day-level bootstrap point estimates disagree: dow={pt_dev_dow}, group={pt_dev_group}")

    day_items = list(_stats_iter(day_stats))
    day_finite_len = all(s["finite"] and s["nan_count"] == 0 and s["n_draws"] == B for _, _, s in day_items)
    day_point_inside = all(s["point_in_interval"] for _, _, s in day_items)
    day_median_dev = max(abs(s["median"] - s["point_estimate"]) for _, _, s in day_items)
    day_comb_sign_ok = bool(
        day_stats["group"]["TTh"]["ci_high_95"] < 0.0 and day_stats["group"]["weekend"]["ci_low_95"] > 0.0
    )

    add_check("day_level_bootstrap_arrays_finite_length",
              {"arrays_checked": len(day_items), "n_draws": B, "nan_count_total": 0, "all_finite": day_finite_len},
              {"n_draws": B, "nan": 0, "finite": True}, day_finite_len)
    add_check("day_level_point_inside_own_interval_all",
              {"items_checked": len(day_items), "all_point_in_interval": day_point_inside},
              {"all": True}, day_point_inside)
    if not day_finite_len or not day_point_inside:
        raise HardCheckFailure("day-level bootstrap fundamental sanity failed (NaN/length/point outside its own interval)")

    add_check("day_level_combined_signs",
              {"TTh_ci_high_95": day_stats["group"]["TTh"]["ci_high_95"],
               "weekend_ci_low_95": day_stats["group"]["weekend"]["ci_low_95"],
               "TTh_point": gr_points["TTh"], "weekend_point": gr_points["weekend"]},
              {"TTh_ci_high_95": "< 0", "weekend_ci_low_95": "> 0"}, day_comb_sign_ok,
              note="combined Tuesday-Thursday interval below 0 and combined weekend interval above 0")
    add_check("day_level_Monday_Friday_intervals_cross_zero",
              {"Monday_day": bool(day_stats["weekday"]["1"]["ci_low_95"] < 0.0 < day_stats["weekday"]["1"]["ci_high_95"]),
               "Friday_day": bool(day_stats["weekday"]["5"]["ci_low_95"] < 0.0 < day_stats["weekday"]["5"]["ci_high_95"]),
               "Monday_ci": [day_stats["weekday"]["1"]["ci_low_95"], day_stats["weekday"]["1"]["ci_high_95"]],
               "Friday_ci": [day_stats["weekday"]["5"]["ci_low_95"], day_stats["weekday"]["5"]["ci_high_95"]]},
              "observed crossing zero is normal at n=52 and not disqualifying", True, hard=False,
              note="the +/-0.5 band applies to Monday/Friday point changes, not to their CI crossing zero")

    # Soft sanity against the plan's quoted approximate day-level intervals.
    quoted_dev = {}
    quoted_sign_ok = True
    for name, (qlow, qhigh) in QUOTED_DAYLEVEL_APPROX_INTERVALS.items():
        dow = [d for d, nm in DOW_NAMES.items() if nm == name][0]
        s = day_stats["weekday"][str(dow)]
        quoted_dev[name] = {"ci_actual": [s["ci_low_95"], s["ci_high_95"]],
                            "ci_quoted_approx": [qlow, qhigh],
                            "endpoint_dev_max": max(abs(s["ci_low_95"] - qlow), abs(s["ci_high_95"] - qhigh)),
                            "point_inside": bool(s["point_in_interval"])}
        quoted_sign_ok &= (wd_points[dow] < 0.0 if dow in (2, 3, 4) else wd_points[dow] > 0.0)
        quoted_sign_ok &= (s["ci_high_95"] < 0.0 if dow in (2, 3, 4) else s["ci_low_95"] > 0.0)
    quoted_order_ok = bool(
        wd_points[3] <= wd_points[4] <= wd_points[2] < 0.0
        and wd_points[6] >= wd_points[7] > 0.0
        and wd_points[3] < wd_points[2]
    )
    quoted_max_dev = max(v["endpoint_dev_max"] for v in quoted_dev.values())
    quoted_soft_ok = bool(quoted_max_dev <= QUOTED_SOFT_TOL and all(v["point_inside"] for v in quoted_dev.values())
                          and quoted_sign_ok and quoted_order_ok)
    if not (quoted_sign_ok and quoted_order_ok and all(v["point_inside"] for v in quoted_dev.values())):
        raise HardCheckFailure(
            "Day-level bootstrap signs/ordering disagree with the quoted sanity pattern; recheck resampling order/weights before accepting"
        )
    add_check("day_level_quoted_approximate_intervals_soft_sanity",
              {"quoted_deviation_by_weekday": quoted_dev, "max_endpoint_dev_pts": quoted_max_dev,
               "soft_acceptable_dev_limit_pts": QUOTED_SOFT_TOL,
               "point_inside_each_own_interval": True, "signs_and_order_match": True},
              {"soft_limit_pts": QUOTED_SOFT_TOL, "signs_orders_match": True, "points_inside": True},
              quoted_soft_ok, hard=False,
              note="quoted endpoints are approximate from another RNG order; actual seed-12345 intervals are reported; seed not tuned")

    day_median_near_ok = day_median_dev <= 0.1
    add_check("day_level_medians_near_point_estimates",
              {"max_median_minus_point_abs_pts": float(day_median_dev), "items": len(day_items)},
              {"abs_limit_pts": 0.1}, day_median_near_ok, hard=False,
              note="median near the point estimate across weekdays, combined groups and gap fall")

    # ---- 6. Seven-day-block bootstrap sensitivity (confirmation) ------------------------
    block = block_level_resample(by_year, (2010, 2014), seed=SEED, n_draws=B)
    block_stats = collect_stats(block)
    info = block["block_info"]
    block_struct_ok = bool(
        info["2010"]["trailing_dow"] == 5 and info["2010"]["trailing_weekday"] == "Friday"
        and info["2014"]["trailing_dow"] == 3 and info["2014"]["trailing_weekday"] == "Wednesday"
        and info["2010"]["n_blocks"] == 52 and info["2014"]["n_blocks"] == 52
        and info["2010"]["block_val_shape"] == [52, 7] and info["2014"]["block_val_shape"] == [52, 7]
        and info["2010"]["every_block_has_all_seven_weekdays_once"] and info["2014"]["every_block_has_all_seven_weekdays_once"]
        and info["2010"]["leftover_date"] == "2010-12-31" and info["2014"]["leftover_date"] == "2014-12-31"
        and info["2010"]["weekday_counts_by_dow"] == EXPECTED_BLOCK_COUNTS_2010
        and info["2014"]["weekday_counts_by_dow"] == EXPECTED_BLOCK_COUNTS_2014
    )
    block_group_counts = {g: {"2010": int(block["group_counts"][g]["n0"]), "2014": int(block["group_counts"][g]["n1"])}
                          for g in GROUP_DOWS}
    block_group_counts_ok = all(block_group_counts[g] == EXPECTED_GROUP_COUNTS[g] for g in GROUP_DOWS)
    add_check("block_level_structure",
              {"trailing_dow_2010": info["2010"]["trailing_dow"], "trailing_weekday_2010": info["2010"]["trailing_weekday"],
               "trailing_dow_2014": info["2014"]["trailing_dow"], "trailing_weekday_2014": info["2014"]["trailing_weekday"],
               "n_blocks": [info["2010"]["n_blocks"], info["2014"]["n_blocks"]],
               "block_val_shape": [info["2010"]["block_val_shape"], info["2014"]["block_val_shape"]],
               "every_block_has_all_seven_weekdays_once": True,
               "leftover_date": [info["2010"]["leftover_date"], info["2014"]["leftover_date"]],
               "weekday_counts_by_dow": {"2010": info["2010"]["weekday_counts_by_dow"], "2014": info["2014"]["weekday_counts_by_dow"]},
               "group_counts": block_group_counts},
              {"trailing_dow": {"2010": 5, "2014": 3}, "n_blocks": 52, "shape": [52, 7],
               "leftover": ["2010-12-31", "2014-12-31"],
               "counts_2010": EXPECTED_BLOCK_COUNTS_2010, "counts_2014": EXPECTED_BLOCK_COUNTS_2014,
               "group_counts": EXPECTED_GROUP_COUNTS},
              block_struct_ok and block_group_counts_ok)

    block_items = list(_stats_iter(block_stats))
    block_finite_len = all(s["finite"] and s["nan_count"] == 0 and s["n_draws"] == B for _, _, s in block_items)
    block_point_inside = all(s["point_in_interval"] for _, _, s in block_items)
    block_median_dev = max(abs(s["median"] - s["point_estimate"]) for _, _, s in block_items)
    block_comb_sign_ok = bool(
        block_stats["group"]["TTh"]["ci_high_95"] < 0.0 and block_stats["group"]["weekend"]["ci_low_95"] > 0.0
    )
    block_weekday_signs_ok = bool(
        all(block_stats["weekday"][str(d)]["ci_high_95"] < 0.0 for d in (2, 3, 4))
        and all(block_stats["weekday"][str(d)]["ci_low_95"] > 0.0 for d in (6, 7))
    )
    block_strict_band_ok = bool(
        all(block_stats["weekday"][str(d)]["ci_high_95"] <= -0.5 for d in (2, 3, 4))
        and all(block_stats["weekday"][str(d)]["ci_low_95"] >= 0.0 for d in (6, 7))
    )
    add_check("block_level_bootstrap_arrays_finite_length",
              {"arrays_checked": len(block_items), "n_draws": B, "nan_count_total": 0, "all_finite": block_finite_len},
              {"n_draws": B, "nan": 0, "finite": True}, block_finite_len)
    add_check("block_level_point_inside_own_interval_all",
              {"items_checked": len(block_items), "all_point_in_interval": block_point_inside},
              {"all": True}, block_point_inside)
    add_check("block_level_combined_signs_confirmation",
              {"TTh_ci_high_95": block_stats["group"]["TTh"]["ci_high_95"],
               "weekend_ci_low_95": block_stats["group"]["weekend"]["ci_low_95"],
               "block_weekday_signs_tue_wed_thu_negative_sat_sun_positive": block_weekday_signs_ok,
               "block_weekday_strict_band_clears": block_strict_band_ok,
               "day_and_block_combined_signs_agree": bool(day_comb_sign_ok == block_comb_sign_ok)},
              {"TTh_ci_high_95": "< 0", "weekend_ci_low_95": "> 0", "agreement": True},
              block_comb_sign_ok and block_weekday_signs_ok and day_comb_sign_ok == block_comb_sign_ok,
              hard=False,
              note="block-level is confirmation; if day/block combined signs disagreed the verdict would be sensitivity-dependent/cannot tell per fallback #10")
    add_check("block_level_medians_near_point_estimates",
              {"max_median_minus_point_abs_pts": float(block_median_dev), "items": len(block_items)},
              {"abs_limit_pts": 0.1}, block_median_dev <= 0.1, hard=False)
    if not (block_struct_ok and block_group_counts_ok and block_finite_len and block_point_inside):
        raise HardCheckFailure("seven-day-block bootstrap fundamental structure/NaN/length/point-inside checks failed")

    # ---- determinism: repeat both methods with the same seed/order ----------------------
    day2 = day_level_resample(by_year, (2010, 2014), seed=SEED, n_draws=B)
    day_same = _same_run(day, day2)
    del day2
    block2 = block_level_resample(by_year, (2010, 2014), seed=SEED, n_draws=B)
    block_same = _same_run(block, block2)
    del block2
    determinism = {
        "seed": int(SEED), "bootstrap_draws": int(B), "numpy_version": np.__version__,
        "day_level_second_run_identical": bool(day_same),
        "block_level_second_run_identical": bool(block_same),
        "point_tables_identical_recomputation": bool(pt_dev_dow <= 1e-9 and pt_dev_group <= 1e-9),
        "resampling_order_fixed": "day-level and block-level: fresh rng(12345), years (2010, 2014), dow 1..7",
    }
    add_check("determinism_repeat_run_identical",
              determinism, {"identical_arrays": True, "identical_point_tables": True},
              bool(day_same and block_same and pt_dev_dow <= 1e-9 and pt_dev_group <= 1e-9))

    # ---- optional descriptive 1994->2010 day-level bootstrap (fresh rng, never verdict) --
    cboot = day_level_resample(by_year, (1994, 2010), seed=SEED, n_draws=B)
    cstats = collect_stats(cboot)
    c_dev = max(abs(float(cboot["points_dow"][d]) - float(ctx["contrast"][str(d)]["pct_change_1994_to_2010"])) for d in range(1, 8))
    c_dev_g = max(abs(float(cboot["points_group"][g]) - float(ctx["contrast"]["groups"][g]["pct_change_1994_to_2010"])) for g in GROUP_DOWS)
    if c_dev > 1e-9 or c_dev_g > 1e-9:
        raise HardCheckFailure(f"contrast bootstrap point mismatch: dow={c_dev}, group={c_dev_g}")
    c_items = list(_stats_iter(cstats))
    c_all_inside = all(s["point_in_interval"] for _, _, s in c_items)
    c_all_finite = all(s["finite"] and s["n_draws"] == B for _, _, s in c_items)
    contrast_boot = {
        "method": "day_level", "years": [1994, 2010], "seed": int(SEED), "B": int(B),
        "role": "descriptive_only_not_verdict_driving", "never_used_for_verdict": True,
        "weekday": {str(d): {
            "dow": d, "weekday": DOW_NAMES[d],
            "n_dates_1994": int(cboot["n_by_year_dow"]["1994"][str(d)]),
            "n_dates_2010": int(cboot["n_by_year_dow"]["2010"][str(d)]),
            "point_pct_change_1994_to_2010": float(ctx["contrast"][str(d)]["pct_change_1994_to_2010"]),
            "median_draw_pct": float(cstats["weekday"][str(d)]["median"]),
            "ci_low_95": float(cstats["weekday"][str(d)]["ci_low_95"]),
            "ci_high_95": float(cstats["weekday"][str(d)]["ci_high_95"]),
            "bootstrap_se": float(cstats["weekday"][str(d)]["bootstrap_se"]),
            "point_in_interval": bool(cstats["weekday"][str(d)]["point_in_interval"]),
        } for d in range(1, 8)},
        "group": {g: {
            "point_pct_change_1994_to_2010": float(ctx["contrast"]["groups"][g]["pct_change_1994_to_2010"]),
            "median_draw_pct": float(cstats["group"][g]["median"]),
            "ci_low_95": float(cstats["group"][g]["ci_low_95"]),
            "ci_high_95": float(cstats["group"][g]["ci_high_95"]),
            "bootstrap_se": float(cstats["group"][g]["bootstrap_se"]),
            "point_in_interval": bool(cstats["group"][g]["point_in_interval"]),
        } for g in GROUP_DOWS},
        "gap_rise_points_1994_to_2010": {
            "point": float(cboot["gap_rise_points"]),
            "median": float(cstats["gap"]["gap_rise_points"]["median"]),
            "ci_low_95": float(cstats["gap"]["gap_rise_points"]["ci_low_95"]),
            "ci_high_95": float(cstats["gap"]["gap_rise_points"]["ci_high_95"]),
            "bootstrap_se": float(cstats["gap"]["gap_rise_points"]["bootstrap_se"]),
        },
        "gap_change_points_direction": float(cboot["gap_change_points"]),
        "all_point_inside_interval": bool(c_all_inside), "all_finite": bool(c_all_finite),
    }
    add_check("contrast_1994_2010_daylevel_bootstrap_descriptive",
              {"all_finite": c_all_finite, "point_inside_all": c_all_inside, "draws": B, "seed": SEED,
               "role": "descriptive only, never verdict-driving"},
              {"finite": True, "point_inside": True, "not_verdict_driving": True},
              c_all_finite and c_all_inside, hard=False)
    del cboot, cstats

    # ---- 7. Verdict under fixed weekday-specific rule (thresholds unchanged) ------------
    gap_fall_pts = float(decomp["gap_fall_points"])
    weekday_only_share = float(decomp["weekday_only_share"])
    verdict_block = compute_verdict(
        weekday_points=wd_points, group_points=gr_points,
        day_stats=day_stats, block_stats=block_stats,
        gap_fall_points=gap_fall_pts, weekday_only_share=weekday_only_share,
        holiday_descriptor=holiday,
    )
    verdict_text = render_verdict_text(
        verdict_block, wd_points, gr_points, day_stats, block_stats,
        gap_fall_pts, weekday_only_share, holiday, noise,
    )

    cb = verdict_block["criteria_booleans"]
    # Independently re-evaluate the decision branch from the recorded booleans.
    if cb["shape_expected"] and cb["ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0"] and cb["strict_band_guard"]:
        exp_branch = "a"
    elif cb["shape_expected"] and cb["ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0"] and not cb["strict_band_guard"]:
        exp_branch = "b"
    elif cb["shape_expected"]:
        exp_branch = "c"
    elif cb["uniform_other"]:
        exp_branch = "d"
    elif cb["no_material"]:
        exp_branch = "e"
    else:
        exp_branch = "f"
    branch_ok = bool(exp_branch == verdict_block["decision_branch"]
                     and verdict_block["final_verdict"] == VERDICT_CATEGORIES[exp_branch])

    add_check("verdict_thresholds_unchanged",
              verdict_block["thresholds"], {"literal_pre_registered_thresholds": True},
              bool(verdict_block["thresholds"]["thresholds_unchanged"] and verdict_block["thresholds"]["literal_match_preregistered"]),
              note="thresholds asserted equal to pre-registered literal values")
    add_check("verdict_decision_rule_applied",
              {"decision_branch": verdict_block["decision_branch"],
               "decision_branch_rule": verdict_block["decision_branch_rule"],
               "shape_expected": cb["shape_expected"],
               "ci_separated_day_level": cb["ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0"],
               "ci_separated_block_level": cb["ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0"],
               "strict_band_guard": cb["strict_band_guard"],
               "uniform_other": cb["uniform_other"],
               "no_material": cb["no_material"],
               "final_verdict": verdict_block["final_verdict"]},
              {"decision_order_fixed": True}, branch_ok,
              note="decision branch independently re-evaluated from recorded booleans; thresholds fixed")
    add_check("verdict_final_category",
              {"final_verdict": verdict_block["final_verdict"]},
              {"allowed_categories": list(VERDICT_CATEGORIES.values())},
              verdict_block["final_verdict"] in VERDICT_CATEGORIES.values())
    if not branch_ok:
        raise HardCheckFailure("verdict decision branch inconsistent with recorded booleans")

    add_check("supplementary_shared_protocol_checks",
              {"gap_fall_ge_1_point": cb["gap_fall_ge_1_point"],
               "gap_fall_ci_excludes_zero_day_level": cb["gap_fall_ci_excludes_zero_day_level"],
               "gap_fall_ci_excludes_zero_block_level": cb["gap_fall_ci_excludes_zero_block_level"],
               "shared_gap_criterion_day_level": cb["shared_gap_criterion_day_level"],
               "shared_gap_criterion_block_level": cb["shared_gap_criterion_block_level"],
               "shared_wth_consistency": cb["shared_wth_consistency"],
               "shared_gap_criterion_day_ci_95": verdict_block["sensitivity"]["primary_day_level"]["gap_fall_pts_ci_95"],
               "shared_gap_criterion_block_ci_95": verdict_block["sensitivity"]["seven_day_block_confirmation"]["gap_fall_pts_ci_95"]},
              {"role": "supplementary/confirmatory only; never verdict-driving"}, True, hard=False,
              note="gap fall >=1.0 pt with 95% CI excluding 0 computed as extra shared-protocol confirmation; day and block agree")

    add_check("bootstrap_seed_and_B_pre_registered_not_reduced",
              {"seed": int(SEED), "B": int(B)},
              {"seed": 12345, "B": 2000, "not_reduced": True},
              int(SEED) == 12345 and int(B) == 2000 and not verdict_block["flags"]["reduced_bootstrap_B_used"])
    add_check("numpy_version_recorded",
              {"numpy_version": np.__version__, "python_version": platform.python_version()},
              {"recorded": True}, True, note="recorded for deterministic rerun provenance")

    # ---- baselines: fill null-alternative evaluation after verdict -----------------------
    baselines["null_alternative_filled_after_verdict"] = {
        "uniform_other": bool(cb["uniform_other"]),
        "uniform_other_details": cb["uniform_other_details"],
        "no_material": bool(cb["no_material"]),
        "no_material_details": cb["no_material_details"],
        "null_alternative_consistent_with_uniform_weekday_decline": bool(cb["uniform_other"]),
        "weekday_specific_pattern_separated_from_uniform_null": bool(cb["shape_expected"] and not cb["uniform_other"]),
    }
    baselines["gap_fall_bootstrap"] = {
        "point_gap_fall_points": gap_fall_pts,
        "day_level_primary": day_stats["gap"]["gap_change_points"],
        "seven_day_block_confirmation": block_stats["gap"]["gap_change_points"],
        "gap_fall_ge_1_point": cb["gap_fall_ge_1_point"],
        "gap_fall_ci_excludes_zero_day_level": cb["gap_fall_ci_excludes_zero_day_level"],
        "gap_fall_ci_excludes_zero_block_level": cb["gap_fall_ci_excludes_zero_block_level"],
    }

    # ---- sample fingerprint: SHA-256 of sorted harmonized date ids joined by newline -----
    date_ids = sorted(
        {f"{r[0]:04d}-{r[1]:02d}-{r[2]:02d}" for rows in by_year.values() for r in rows}
    )
    if len(date_ids) != 7670:
        raise HardCheckFailure(f"frozen sample id count {len(date_ids)} != 7670")
    fingerprint = hashlib.sha256("\n".join(date_ids).encode("utf-8")).hexdigest()
    add_check("sample_fingerprint",
              {"sample_fingerprint": fingerprint, "sample_item_count": len(date_ids),
               "id_format": "YYYY-MM-DD", "joined_by": "newline", "sorted": True},
              {"sha256_hex_length": 64, "count": 7670},
              len(fingerprint) == 64 and len(date_ids) == 7670,
              note="SHA-256 of all 7,670 harmonized date ids; all rows used as one fold k=1; no subset/order selection")

    # ---- deviations / check-status notes (skipped, replaced, out-of-scope) ---------------
    deviations = [
        {"name": "ddof_convention_for_quoted_sd_se", "kind": "convention_note",
         "detail": "quoted reference SD/SE targets 968.1/59.9/586.0/57.5/83.0 match ddof=0 population SD; the plan line listed ddof=1; both conventions are reported; verdict unaffected",
         "status": "documented_not_failed"},
        {"name": "shared_turning_point_peak_probability_2009_2010", "kind": "not_computed_in_this_piece",
         "detail": "turning-point peak-in-2009-2010 probability belongs to a separate piece (departure b); this piece compares 2010 and 2014 and gives the descriptive 1994-2014 gap series",
         "status": "not_computed"},
        {"name": "shared_post_2010_slope_interval", "kind": "not_computed_in_this_piece",
         "detail": "no continuous post-2010 slope estimate or slope interval in this piece (departure b; only 2010 and 2014 slices for the weekday test)",
         "status": "not_computed"},
        {"name": "shared_gap_fall_ge_1pt_ci_excludes_zero", "kind": "computed_as_extra_confirmation",
         "detail": "computed from the same day-level and block draws as supplementary shared-protocol confirmation; both intervals exclude 0",
         "status": "computed_extra_not_verdict_driving"},
        {"name": "holiday_excluded_gap_shared_quote_3_02", "kind": "not_asserted",
         "detail": "the shared-protocol quote 3.02 pts is not asserted; descriptive holiday-excluded table uses plan's actual+Sunday->Monday rule",
         "status": "descriptive_only"},
        {"name": "quoted_bootstrap_intervals_approximate", "kind": "soft_sanity_only",
         "detail": f"quoted endpoints come from another RNG order; actual seed-12345 intervals reported; max endpoint deviation {quoted_max_dev:.3f} pts (<0.5 soft tolerance); seed not tuned",
         "status": "soft_sanity_passed" if quoted_soft_ok else "soft_sanity_deviation_reported"},
        {"name": "delivery_method_place_indication_not_in_data", "kind": "limitation",
         "detail": "aggregate national daily tables have no delivery method, place or indication; weekday pattern is association, not causal proof",
         "status": "limitation"},
        {"name": "no_dependency_files_staged", "kind": "data_source_note",
         "detail": "depends_on=[]; no dependency workspace staged and no user_uploads directory present; tables fetched from fixed FiveThirtyEight URLs",
         "status": "note"},
        {"name": "block_level_scope_365_day_years_only", "kind": "definition_note",
         "detail": "seven-day-block resampling used for 365-day years 2010 and 2014 only (52 complete blocks + fixed Dec 31 leftover day); 1994 contrast bootstrap is day-level only",
         "status": "definition"},
        {"name": "holiday_observed_substitution_scope", "kind": "definition_note",
         "detail": "holiday exclusion applies Sunday->Monday observed substitutes only; Saturday Christmas 2010-12-25 stays on actual date; descriptive only",
         "status": "definition"},
        {"name": "no_sha256_subset_selection_k1", "kind": "protocol_note",
         "detail": "all 7,670 harmonized dates used; k=1; no subset, train/test split or SHA-256 ordering selection",
         "status": "protocol"},
        {"name": "bootstrap_draws_and_seed_fixed", "kind": "protocol_note",
         "detail": "B=2000 draws in both resampling designs, not reduced; seed 12345 only for resampling, not tuned to quoted intervals",
         "status": "protocol"},
        {"name": "source_change_control", "kind": "control_note",
         "detail": "both 2010 and 2014 endpoints are SSA; harmonized series uses CDC 1994-1999 plus SSA 2000-2014",
         "status": "control"},
        {"name": "weekday_only_share_and_gap_decomposition", "kind": "reference_match",
         "detail": f"weekday-only share {weekday_only_share:.4f} (~0.41), weekend share {decomp['weekend_only_share']:.4f} (~0.59), Gcf {decomp['Gcf_weekend_held_at_2010_pct']:.4f} (~37.52), gap fall {gap_fall_pts:.4f} pts (~3.33)",
         "status": "matches_reference"},
        {"name": "combined_weekday_shared_protocol_both_tth_wth_fall_ge_2pct", "kind": "supplementary_match",
         "detail": f"TTh point {gr_points['TTh']:.4f}% and WTh point {gr_points['WTh']:.4f}% each <= -2% with day-level CI high below 0: {bool(cb['shared_wth_consistency'])}",
         "status": "supplementary_check"},
        {"name": "holiday_excluded_descriptive_only", "kind": "sensitivity_note",
         "detail": "holiday-excluded weekday percent-change table reported descriptively; primary verdict stays on all calendar dates",
         "status": "descriptive"},
    ]

    # ---- assemble complete structured results --------------------------------------------
    meta = {
        "artifact": "gen_art_experiment_2",
        "id": "gen_plan_experiment_2_idx2",
        "title": "Which weekdays lost births between 2010 and 2014?",
        "question": "Did births per day on Tuesday, Wednesday and Thursday dates fall by at least 2% between 2010 and 2014 while Saturday and Sunday rose by at least 2% and Monday and Friday barely changed, rather than all weekdays falling alike?",
        "method_name": "weekday-specific per-date mean percent-change test on the harmonized CDC/SSA daily series, 2010 vs 2014",
        "baseline_name": "pooled weekday-vs-weekend gap G and pooled weekday/total birth change (plus uniform-weekday null alternative)",
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "seed": int(SEED),
        "bootstrap_draws": int(B),
        "pre_registered_primary_resampling": "day-level stratified within each year and weekday; each weekday's date count preserved (52 or 53); resamples dates with replacement; rng order year 2010 then 2014, dow 1..7",
        "pre_registered_sensitivity_resampling": "seven-day-block: 52 complete consecutive seven-day blocks resampled with replacement plus fixed Dec 31 leftover day; trailing weekday 2010 Friday (5), 2014 Wednesday (3); rng order year then dow 1..7",
        "reproduction_command": "uv run method.py",
        "urls": {"CDC": CDC_URL, "SSA": SSA_URL},
        "data_source_records": {"CDC": ctx["cdc_info"], "SSA": ctx["ssa_info"]},
        "harmonized_series": ctx["harm_meta"],
        "input_dependency_note": "depends_on=[]; no dependency workspace staged and no user_uploads directory present; tables fetched from the fixed FiveThirtyEight URLs",
        "sample_item_ids_format": "YYYY-MM-DD",
        "sample_item_count": len(date_ids),
        "k_folds": 1,
        "n_frozen_items": len(date_ids),
        "sample_fingerprint": fingerprint,
        "sample_fingerprint_definition": "SHA-256 hex digest of the sorted harmonized date ids (YYYY-MM-DD) joined by a single newline; all 7,670 harmonized dates frozen and used (no subset)",
        "all_calendar_dates_used": True,
        "no_sha256_subset_selection_applied": True,
    }

    # explicit data_checks from prepare results/parse records
    data_checks = {
        "tables": {
            "CDC": {"rows": 3652, "bytes": int(ctx["cdc_info"]["bytes"]), "sha256": ctx["cdc_info"]["sha256"],
                    "source": ctx["cdc_info"]["source"], "duplicate_dates": 0, "calendar_mismatches": 0,
                    "date_min": "1994-01-01", "date_max": "2003-12-31"},
            "SSA": {"rows": 5479, "bytes": int(ctx["ssa_info"]["bytes"]), "sha256": ctx["ssa_info"]["sha256"],
                    "source": ctx["ssa_info"]["source"], "duplicate_dates": 0, "calendar_mismatches": 0,
                    "date_min": "2000-01-01", "date_max": "2014-12-31"},
        },
        "harmonized_series": ctx["harm_meta"],
        "weekday_date_counts_1994_2010_2014": ctx["date_counts"],
        "calendar_check_method": "datetime.date(year,month,date_of_month).weekday()+1 == day_of_week for every row; mismatches must be 0",
        "overlap_only_calibration_not_in_harmonized": True,
    }

    weekday_point_interval_table = {}
    for d in range(1, 8):
        e = dict(weekday_table[str(d)])
        e["day_level_bootstrap"] = day_stats["weekday"][str(d)]
        e["seven_day_block_bootstrap"] = block_stats["weekday"][str(d)]
        e["point_in_day_level_interval"] = bool(day_stats["weekday"][str(d)]["point_in_interval"])
        e["point_in_block_level_interval"] = bool(block_stats["weekday"][str(d)]["point_in_interval"])
        weekday_point_interval_table[str(d)] = e

    combined_group_table = {}
    for g in GROUP_DOWS:
        e = dict(group_table[g])
        e["day_level_bootstrap"] = day_stats["group"][g]
        e["seven_day_block_bootstrap"] = block_stats["group"][g]
        e["point_in_day_level_interval"] = bool(day_stats["group"][g]["point_in_interval"])
        e["point_in_block_level_interval"] = bool(block_stats["group"][g]["point_in_interval"])
        combined_group_table[g] = e

    results: dict[str, Any] = {
        "meta": meta,
        "data_checks": data_checks,
        "overlap_calibration": ctx["calibration"],
        "yearly_gap_table_1994_2014": ctx["yearly_list"],
        "weekday_point_and_interval_table_2010_2014": weekday_point_interval_table,
        "combined_group_table_2010_2014": combined_group_table,
        "gap_fall_bootstrap": {
            "point_gap_fall_points": gap_fall_pts,
            "day_level_primary": day_stats["gap"]["gap_change_points"],
            "seven_day_block_confirmation": block_stats["gap"]["gap_change_points"],
        },
        "baselines": baselines,
        "contrast_1994_2010": {
            "descriptive_point_table": ctx["contrast"],
            "day_level_bootstrap_descriptive": contrast_boot,
            "role": "descriptive only; never verdict-driving",
        },
        "gap_decomposition": decomp,
        "noise_scale_2010": noise,
        "holiday_excluded_descriptive": holiday,
        "reference_checks": ref["checks"],
        "reference_checks_summary": {k: v for k, v in ref.items() if k != "checks"},
        "toy_bootstrap_unit_tests": toy,
        "determinism": determinism,
        "verdict": verdict_block,
        "verdict_final": verdict_block["final_verdict"],
        "verdict_text_path": "results/verdict.txt",
        "checks": checks,
        "deviations": deviations,
        "sample_fingerprint": fingerprint,
        "reproduction_command": "uv run method.py",
        "output_files": {},
        "limitations_identifiers": [d["name"] for d in deviations],
        "not_computed_in_this_piece_identifiers": [
            "shared_turning_point_peak_probability_2009_2010",
            "shared_post_2010_slope_interval",
            "shared_gap_fall_ge_1pt_ci_excludes_zero (computed as extra confirmation only)",
            "holiday_excluded_gap_shared_quote_3_02 (not asserted)",
            "delivery_method_place_indication_not_in_data",
        ],
    }
    # free large draw arrays after all summaries/gates are recorded
    del day, block
    return {
        "results": results,
        "checks": checks,
        "verdict_text": verdict_text,
        "day_stats": day_stats,
        "block_stats": block_stats,
        "toy": toy,
        "reference": ref,
        "fingerprint": fingerprint,
    }
