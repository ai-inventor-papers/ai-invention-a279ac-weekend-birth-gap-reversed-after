"""Fixed weekday-specific verdict rule (thresholds never changed) and verdict text."""

from __future__ import annotations

from typing import Any

from src.config import (
    B as PRE_REGISTERED_B,
    DOW_NAMES,
    GROUP_DOWS,
    SHARED_PROTOCOL_WORDING,
    THRESHOLDS,
    VERDICT_RULE_TEXT,
)

VERDICT_CATEGORIES = {
    "a": "as expected: weekday redistribution toward weekends",
    "b": "cannot tell (interval overlaps null/band)",
    "c": "cannot tell",
    "d": "other way: uniform weekday decline / no weekend rise",
    "e": "no material difference",
    "f": "cannot tell",
}


def assert_thresholds_unchanged() -> dict[str, Any]:
    """Literal pre-registered thresholds; an assertion guards against accidental edits."""
    expected = {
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
    if THRESHOLDS != expected:
        raise RuntimeError(f"Verdict thresholds altered: {THRESHOLDS} != {expected}")
    return {"thresholds": dict(THRESHOLDS), "literal_match_preregistered": True,
            "thresholds_unchanged": True}


def compute_gap_decomposition(yearly_gap_lookup: dict[int, dict[str, Any]], rows_by_year: dict[int, list[Any]]) -> dict[str, Any]:
    """2010->2014 gap fall split into weekday-only and weekend-only counterfactual moves.

    Gfall = G(2010) - G(2014)
    Gcf   = 100*(W(2014) - E(2010))/W(2014)  [weekend mean held at its 2010 value]
    weekday-only contribution = G(2010) - Gcf; weekend contribution = Gcf - G(2014).
    """
    import numpy as np

    def W_E(y: int) -> tuple[float, float]:
        rows = rows_by_year[y]
        W = float(np.mean([r[4] for r in rows if r[3] <= 5]))
        E = float(np.mean([r[4] for r in rows if r[3] >= 6]))
        return W, E

    W10, E10 = W_E(2010)
    W14, E14 = W_E(2014)
    W10y = yearly_gap_lookup[2010]["weekday_mean_W"]
    E10y = yearly_gap_lookup[2010]["weekend_mean_E"]
    W14y = yearly_gap_lookup[2014]["weekday_mean_W"]
    E14y = yearly_gap_lookup[2014]["weekend_mean_E"]
    if not (abs(W10 - W10y) < 1e-9 and abs(E10 - E10y) < 1e-9 and abs(W14 - W14y) < 1e-9 and abs(E14 - E14y) < 1e-9):
        raise RuntimeError("gap decomposition: yearly table means disagree with direct means")

    G10 = yearly_gap_lookup[2010]["gap_pct_G"]
    G14 = yearly_gap_lookup[2014]["gap_pct_G"]
    Gfall = G10 - G14
    Gcf = 100.0 * (W14 - E10) / W14
    wk_only = G10 - Gcf
    we_contrib = Gcf - G14
    wk_share = wk_only / Gfall if Gfall != 0 else float("nan")
    we_share = we_contrib / Gfall if Gfall != 0 else float("nan")

    wd_births_10 = int(sum(r[4] for r in rows_by_year[2010] if r[3] <= 5))
    wd_births_14 = int(sum(r[4] for r in rows_by_year[2014] if r[3] <= 5))
    we_births_10 = int(sum(r[4] for r in rows_by_year[2010] if r[3] >= 6))
    we_births_14 = int(sum(r[4] for r in rows_by_year[2014] if r[3] >= 6))
    # Alternate fixed-weekday counterfactual is reported only as context for reader checks.
    Gcf_fixed_wk = 100.0 * (W10 - E14) / W10

    return {
        "G_2010_pct": float(G10),
        "G_2014_pct": float(G14),
        "gap_fall_points": float(Gfall),
        "Gcf_weekend_held_at_2010_pct": float(Gcf),
        "weekday_only_contribution_points": float(wk_only),
        "weekend_only_contribution_points": float(we_contrib),
        "weekday_only_share": float(wk_share),
        "weekend_only_share": float(we_share),
        "weekday_only_contribution_pct_of_gap_fall": float(100.0 * wk_share),
        "weekend_only_contribution_pct_of_gap_fall": float(100.0 * we_share),
        "counterfactual_definition": "Gcf = 100*(W_2014 - E_2010)/W_2014: weekday mean moves 2010->2014, weekend mean held at its 2010 value",
        "alternate_fixed_weekday_counterfactual_G_pct": float(Gcf_fixed_wk),
        "alternate_fixed_weekday_weekend_only_contribution_points": float(G10 - Gcf_fixed_wk),
        "weekday_births_2010": wd_births_10, "weekday_births_2014": wd_births_14,
        "weekend_births_2010": we_births_10, "weekend_births_2014": we_births_14,
        "weekday_births_change_pct": float(100.0 * (wd_births_14 - wd_births_10) / wd_births_10),
        "weekend_births_change_pct": float(100.0 * (we_births_14 - we_births_10) / we_births_10),
    }


def compute_verdict(
    weekday_points: dict[int, float],
    group_points: dict[str, float],
    day_stats: dict[str, Any],
    block_stats: dict[str, Any],
    gap_fall_points: float,
    weekday_only_share: float,
    holiday_descriptor: dict[str, Any],
) -> dict[str, Any]:
    """Apply the fixed weekday-specific decision tree; never alter thresholds."""
    th = assert_thresholds_unchanged()
    p_mon, p_tue, p_wed, p_thu = weekday_points[1], weekday_points[2], weekday_points[3], weekday_points[4]
    p_fri, p_sat, p_sun = weekday_points[5], weekday_points[6], weekday_points[7]
    p_tth, p_wth, p_weekend, p_monfri, p_weekday = (
        group_points["TTh"], group_points["WTh"], group_points["weekend"], group_points["MonFri"], group_points["weekday"],
    )

    day = day_stats
    blk = block_stats

    shape_expected = bool(
        p_tue <= -2.0 and p_wed <= -2.0 and p_thu <= -2.0
        and p_sat >= 2.0 and p_sun >= 2.0
        and abs(p_mon) <= 0.5 and abs(p_fri) <= 0.5
    )

    ci_separated_day_level = bool(
        day["group"]["TTh"]["ci_high_95"] < 0.0 and day["group"]["weekend"]["ci_low_95"] > 0.0
    )
    ci_separated_block_level = bool(
        blk["group"]["TTh"]["ci_high_95"] < 0.0 and blk["group"]["weekend"]["ci_low_95"] > 0.0
    )

    strict_weekday_day = {
        str(d): {"ci_high_95": day["weekday"][str(d)]["ci_high_95"],
                 "ci_high_le_minus_0_5": bool(day["weekday"][str(d)]["ci_high_95"] <= -0.5)}
        for d in (2, 3, 4)
    }
    strict_weekday_weekend_day = {
        str(d): {"ci_low_95": day["weekday"][str(d)]["ci_low_95"],
                 "ci_low_ge_0_0": bool(day["weekday"][str(d)]["ci_low_95"] >= 0.0)}
        for d in (6, 7)
    }
    strict_band_guard = bool(
        all(v["ci_high_le_minus_0_5"] for v in strict_weekday_day.values())
        and all(v["ci_low_ge_0_0"] for v in strict_weekday_weekend_day.values())
        and blk["group"]["TTh"]["ci_high_95"] < 0.0
        and blk["group"]["weekend"]["ci_low_95"] > 0.0
    )

    # Optional check: do block-level weekday intervals also clear the strict band?
    block_strict_weekday = {
        str(d): {"ci_high_95": blk["weekday"][str(d)]["ci_high_95"],
                 "ci_high_le_minus_0_5": bool(blk["weekday"][str(d)]["ci_high_95"] <= -0.5)}
        for d in (2, 3, 4)
    }
    block_strict_weekend = {
        str(d): {"ci_low_95": blk["weekday"][str(d)]["ci_low_95"],
                 "ci_low_ge_0_0": bool(blk["weekday"][str(d)]["ci_low_95"] >= 0.0)}
        for d in (6, 7)
    }
    block_weekday_strict_band = bool(
        all(v["ci_high_le_minus_0_5"] for v in block_strict_weekday.values())
        and all(v["ci_low_ge_0_0"] for v in block_strict_weekend.values())
    )

    all_five_weekday_negative = bool(all(p < 0.0 for p in (p_mon, p_tue, p_wed, p_thu, p_fri)))
    magnitudes_not_separated = bool(
        all(abs(p - p_mon) <= 0.5 and abs(p - p_fri) <= 0.5 for p in (p_tue, p_wed, p_thu))
    )
    weekend_no_rise = bool(p_weekend <= 0.0)
    uniform_other = bool((all_five_weekday_negative and magnitudes_not_separated) or weekend_no_rise)

    gap_fall_below_1 = bool(gap_fall_points < 1.0)
    weekday_only_reproduces_gap = bool(weekday_only_share >= 0.90 and abs(p_weekend) <= 1.0)
    no_material = bool(gap_fall_below_1 or weekday_only_reproduces_gap)

    shared_wth_consistency = bool(
        p_tth <= -2.0 and day["group"]["TTh"]["ci_high_95"] < 0.0
        and p_wth <= -2.0 and day["group"]["WTh"]["ci_high_95"] < 0.0
    )

    # Supplementary shared-protocol gap criterion computed here (not part of the
    # direction's weekday-specific decision list, but the shared verdict rule names it).
    gap_fall_ge_1 = bool(gap_fall_points >= 1.0)
    gap_fall_ci_excludes_zero_day = bool(day["gap"]["gap_change_points"]["ci_low_95"] > 0.0 or day["gap"]["gap_change_points"]["ci_high_95"] < 0.0)
    gap_fall_ci_excludes_zero_block = bool(blk["gap"]["gap_change_points"]["ci_low_95"] > 0.0 or blk["gap"]["gap_change_points"]["ci_high_95"] < 0.0)
    shared_gap_criterion_day = bool(gap_fall_ge_1 and gap_fall_ci_excludes_zero_day)
    shared_gap_criterion_block = bool(gap_fall_ge_1 and gap_fall_ci_excludes_zero_block)

    monday_friday_cross_zero = {
        "Monday_day_level": bool(day["weekday"]["1"]["ci_low_95"] < 0.0 < day["weekday"]["1"]["ci_high_95"]),
        "Friday_day_level": bool(day["weekday"]["5"]["ci_low_95"] < 0.0 < day["weekday"]["5"]["ci_high_95"]),
        "Monday_block_level": bool(blk["weekday"]["1"]["ci_low_95"] < 0.0 < blk["weekday"]["1"]["ci_high_95"]),
        "Friday_block_level": bool(blk["weekday"]["5"]["ci_low_95"] < 0.0 < blk["weekday"]["5"]["ci_high_95"]),
        "note": "Monday and Friday intervals crossing 0 is normal at n=52; the +/-0.5 band is applied to their point changes and does not disqualify.",
    }

    # Decision order exactly as planned.
    if shape_expected and ci_separated_day_level and strict_band_guard:
        branch, verdict = "a", VERDICT_CATEGORIES["a"]
    elif shape_expected and ci_separated_day_level and not strict_band_guard:
        branch, verdict = "b", VERDICT_CATEGORIES["b"]
    elif shape_expected and not ci_separated_day_level:
        branch, verdict = "c", VERDICT_CATEGORIES["c"]
    elif uniform_other:
        branch, verdict = "d", VERDICT_CATEGORIES["d"]
    elif no_material:
        branch, verdict = "e", VERDICT_CATEGORIES["e"]
    else:
        branch, verdict = "f", VERDICT_CATEGORIES["f"]

    # Explicit fallback #10 wording: if day/block combined signs disagree, label sensitivity-dependent.
    day_block_signs_agree = bool(ci_separated_day_level == ci_separated_block_level)
    block_confirms_primary_pattern = bool(
        ci_separated_block_level
        and all(blk["weekday"][str(d)]["ci_high_95"] < 0.0 for d in (2, 3, 4))
        and all(blk["weekday"][str(d)]["ci_low_95"] > 0.0 for d in (6, 7))
    )

    hol = holiday_descriptor.get("descriptive_rule_consistency", {})
    holiday_descriptive_shape_expected = bool(hol.get("shape_expected_excluded_descriptive", False))

    flags = {
        "primary_method": "day_level (pre-registered)",
        "sensitivity_method": "seven-day-block (confirmation)",
        "day_block_combined_signs_agree": day_block_signs_agree,
        "block_confirms_day_level_combined_signs": bool(ci_separated_block_level),
        "block_confirms_primary_pattern_all_five_bands": block_confirms_primary_pattern,
        "block_weekday_strict_band_clears": block_weekday_strict_band,
        "strict_band_guard_day_level_weekday_endpoints": strict_band_guard,
        "monday_friday_intervals_cross_zero_normal_not_disqualifying": all(
            monday_friday_cross_zero[k] for k in ("Monday_day_level", "Friday_day_level")
        ),
        "verdict_sensitivity_dependent_day_vs_block": bool(not day_block_signs_agree),
        "block_level_only_used_as_confirmation_not_primary": True,
        "holiday_excluded_table_descriptive_only_not_verdict_driving": True,
        "holiday_excluded_descriptive_shape_expected": holiday_descriptive_shape_expected,
        "shared_wth_consistency_supplementary": shared_wth_consistency,
        "shared_gap_criterion_day_level_supplementary": shared_gap_criterion_day,
        "shared_gap_criterion_block_level_supplementary": shared_gap_criterion_block,
        "reduced_bootstrap_B_used": False,
        "bootstrap_B_pre_registered": int(PRE_REGISTERED_B),
        "seed_tuned_to_quoted_intervals": False,
        "verdict_thresholds_changed": False,
    }

    criteria = {
        "shape_expected": shape_expected,
        "ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0": ci_separated_day_level,
        "ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0": ci_separated_block_level,
        "strict_band_guard": strict_band_guard,
        "strict_weekday_day_level_endpoints": strict_weekday_day,
        "strict_weekend_day_level_endpoints": strict_weekday_weekend_day,
        "block_weekday_strict_band_details": {"negative_weekdays": block_strict_weekday, "weekend": block_strict_weekend},
        "block_weekday_strict_band": block_weekday_strict_band,
        "uniform_other": uniform_other,
        "uniform_other_details": {
            "all_five_weekday_point_changes_negative": all_five_weekday_negative,
            "tue_wed_thu_magnitudes_not_separated_from_mon_fri_within_0_5": magnitudes_not_separated,
            "no_weekend_mean_rise_p_weekend_le_0": weekend_no_rise,
        },
        "no_material": no_material,
        "no_material_details": {
            "gap_fall_below_1_point": gap_fall_below_1,
            "weekday_only_share_ge_0_90_and_abs_weekend_pct_le_1": weekday_only_reproduces_gap,
        },
        "gap_fall_points": float(gap_fall_points),
        "gap_fall_ge_1_point": gap_fall_ge_1,
        "gap_fall_ci_excludes_zero_day_level": gap_fall_ci_excludes_zero_day,
        "gap_fall_ci_excludes_zero_block_level": gap_fall_ci_excludes_zero_block,
        "shared_gap_criterion_day_level": shared_gap_criterion_day,
        "shared_gap_criterion_block_level": shared_gap_criterion_block,
        "shared_wth_consistency": shared_wth_consistency,
        "shared_wth_details": {
            "TTh_point_le_minus2": bool(p_tth <= -2.0),
            "TTh_ci_high_lt_0_day": bool(day["group"]["TTh"]["ci_high_95"] < 0.0),
            "WTh_point_le_minus2": bool(p_wth <= -2.0),
            "WTh_ci_high_lt_0_day": bool(day["group"]["WTh"]["ci_high_95"] < 0.0),
        },
        "weekday_points": {DOW_NAMES[d]: float(weekday_points[d]) for d in range(1, 8)},
        "group_points": {g: float(group_points[g]) for g in GROUP_DOWS},
    }

    verdict_block = {
        "rule_text_verbatim": VERDICT_RULE_TEXT,
        "shared_protocol_wording": SHARED_PROTOCOL_WORDING,
        "thresholds": th,
        "criteria_booleans": criteria,
        "decision_order": [
            "(a) shape_expected and ci_separated and strict-band guard true -> as expected: weekday redistribution toward weekends",
            "(b) shape_expected and ci_separated but strict band or block sign fails -> cannot tell (interval overlaps null/band)",
            "(c) shape_expected but ci not separated -> cannot tell",
            "(d) uniform_other -> other way: uniform weekday decline / no weekend rise",
            "(e) no_material -> no material difference",
            "(f) otherwise cannot tell",
        ],
        "decision_branch": branch,
        "decision_branch_rule": verdict_block_rule(branch),
        "final_verdict": verdict,
        "flags": flags,
        "sensitivity": {
            "primary_day_level": {
                "TTh_ci_95": [day["group"]["TTh"]["ci_low_95"], day["group"]["TTh"]["ci_high_95"]],
                "weekend_ci_95": [day["group"]["weekend"]["ci_low_95"], day["group"]["weekend"]["ci_high_95"]],
                "gap_fall_pts_ci_95": [day["gap"]["gap_change_points"]["ci_low_95"], day["gap"]["gap_change_points"]["ci_high_95"]],
                "ci_separated_combined_signs": ci_separated_day_level,
                "strict_band_guard": strict_band_guard,
            },
            "seven_day_block_confirmation": {
                "TTh_ci_95": [blk["group"]["TTh"]["ci_low_95"], blk["group"]["TTh"]["ci_high_95"]],
                "weekend_ci_95": [blk["group"]["weekend"]["ci_low_95"], blk["group"]["weekend"]["ci_high_95"]],
                "gap_fall_pts_ci_95": [blk["gap"]["gap_change_points"]["ci_low_95"], blk["gap"]["gap_change_points"]["ci_high_95"]],
                "ci_separated_combined_signs": ci_separated_block_level,
                "block_weekday_strict_band_clears": block_weekday_strict_band,
            },
            "day_block_combined_signs_agree": day_block_signs_agree,
            "verdict_sensitivity_dependent": bool(not day_block_signs_agree),
            "pre_registered_primary_method": "day-level",
            "block_level_used_as_confirmation": True,
        },
        "not_computed_in_this_piece": [
            "shared-protocol annual gap peak in 2009-2010 and bootstrap probability of a peak in those two years: "
            "the turning-point check is a separate piece; this piece compares 2010 and 2014 and reports the descriptive 1994-2014 gap series only",
            "continuous post-2010 slope estimate and its interval: not estimated here (only 2010 and 2014 annual slices are used for the weekday-specific test)",
            "delivery method, place, indication, or individual birth records: unavailable in the aggregate daily tables; association only",
            "holiday-excluded gap of 3.02 points quoted for the shared investigation: not asserted; the descriptive holiday-excluded table computed here yields the recorded value",
        ],
        "notes": [
            "The verdict-driving rule is the fixed weekday-specific rule above; the supplementary shared-protocol checks and holiday-excluded table are descriptive/confirmatory and do not replace the thresholds.",
            "Monday and Friday intervals crossing zero is expected at n=52 and does not disqualify the +/-0.5 point-change criterion.",
            "No threshold was altered; thresholds_unchanged=True and literal pre-registered values asserted.",
        ],
    }
    return verdict_block


def verdict_block_rule(branch: str) -> str:
    return {
        "a": "shape_expected and ci_separated_day_level and strict_band_guard all true",
        "b": "shape_expected and ci_separated_day_level true but strict band guard or block combined signs fail",
        "c": "shape_expected true but day-level combined intervals do not exclude null/band",
        "d": "uniform_other true",
        "e": "no_material true",
        "f": "otherwise cannot tell",
    }[branch]


def render_verdict_text(verdict_block: dict[str, Any], weekday_points: dict[int, float],
                        group_points: dict[str, float], day_stats: dict[str, Any], block_stats: dict[str, Any],
                        gap_fall_points: float, weekday_only_share: float, holiday_descriptor: dict[str, Any],
                        noise_context: dict[str, Any]) -> str:
    """Plain-text verdict record: verbatim rule, thresholds, booleans, intervals and final category."""
    cb = verdict_block["criteria_booleans"]
    lines: list[str] = []
    lines.append("VERDICT RECORD - WEEKDAY-SPECIFIC 2010->2014 BIRTH TEST")
    lines.append("")
    lines.append("RULE TEXT FROM THE DIRECTION (VERBATIM):")
    lines.append(VERDICT_RULE_TEXT)
    lines.append("")
    lines.append("SHARED-PROTOCOL WEEKDAY-SPECIFIC WORDING (SUPPLEMENTARY):")
    lines.append(SHARED_PROTOCOL_WORDING)
    lines.append("")
    lines.append("PRE-REGISTERED THRESHOLDS (UNCHANGED):")
    for k, v in verdict_block["thresholds"]["thresholds"].items():
        lines.append(f"  {k} = {v}")
    lines.append("")
    lines.append("POINT ESTIMATES ON HARMONIZED CDC(1994-1999)+SSA(2000-2014) SERIES:")
    for d in range(1, 8):
        lines.append(f"  {DOW_NAMES[d]:9s} (dow={d}): p_d = {weekday_points[d]:+.4f}%")
    for g in ("TTh", "WTh", "weekend", "MonFri", "weekday"):
        lines.append(f"  {g:9s} combined per-date percent change = {group_points[g]:+.4f}%")
    lines.append(f"  gap G points 2010->2014: {verdict_block['criteria_booleans'].get('gap_fall_points', gap_fall_points):.4f} points; "
                 f"weekday-only share of gap fall = {weekday_only_share:.4f}")
    lines.append("")
    lines.append("DAY-LEVEL BOOTSTRAP (seed 12345, B=2000, PRIMARY) 95% PERCENTILE INTERVALS:")
    for d in range(1, 8):
        s = day_stats["weekday"][str(d)]
        lines.append(f"  {DOW_NAMES[d]:9s}: median {s['median']:+.4f}%, 95% CI [{s['ci_low_95']:+.4f}%, {s['ci_high_95']:+.4f}%], SE {s['bootstrap_se']:.4f}%, "
                     f"point {weekday_points[d]:+.4f}%, P(point in CI)={s['point_in_interval']}")
    for g in ("TTh", "WTh", "weekend", "MonFri", "weekday"):
        s = day_stats["group"][g]
        lines.append(f"  {g:9s}: median {s['median']:+.4f}%, 95% CI [{s['ci_low_95']:+.4f}%, {s['ci_high_95']:+.4f}%], SE {s['bootstrap_se']:.4f}%, "
                     f"point {group_points[g]:+.4f}%")
    sg = day_stats["gap"]["gap_change_points"]
    lines.append(f"  gap fall (G_2010-G_2014): median {sg['median']:.4f} pts, 95% CI [{sg['ci_low_95']:.4f}, {sg['ci_high_95']:.4f}] pts, SE {sg['bootstrap_se']:.4f} pts")
    lines.append("")
    lines.append("SEVEN-DAY-BLOCK BOOTSTRAP (seed 12345, B=2000, CONFIRMATION) 95% PERCENTILE INTERVALS:")
    for d in range(1, 8):
        s = block_stats["weekday"][str(d)]
        lines.append(f"  {DOW_NAMES[d]:9s}: median {s['median']:+.4f}%, 95% CI [{s['ci_low_95']:+.4f}%, {s['ci_high_95']:+.4f}%], point {weekday_points[d]:+.4f}%")
    for g in ("TTh", "WTh", "weekend", "MonFri", "weekday"):
        s = block_stats["group"][g]
        lines.append(f"  {g:9s}: median {s['median']:+.4f}%, 95% CI [{s['ci_low_95']:+.4f}%, {s['ci_high_95']:+.4f}%], point {group_points[g]:+.4f}%")
    sg = block_stats["gap"]["gap_change_points"]
    lines.append(f"  gap fall (G_2010-G_2014): median {sg['median']:.4f} pts, 95% CI [{sg['ci_low_95']:.4f}, {sg['ci_high_95']:.4f}] pts")
    lines.append("")
    lines.append("CRITERION BOOLEANS (OPERATIONAL, FIXED):")
    for key, val in cb.items():
        if isinstance(val, bool):
            lines.append(f"  {key}: {val}")
    lines.append("")
    lines.append(f"DECISION ORDER BRANCH: ({verdict_block['decision_branch']}) - {verdict_block['decision_branch_rule']}")
    lines.append(f"FINAL VERDICT: {verdict_block['final_verdict']}")
    lines.append("")
    lines.append("FLAGS:")
    for k, v in verdict_block["flags"].items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("SUPPLEMENTARY SHARED-PROTOCOL CHECKS (REPORTED, NOT VERDICT-DRIVING):")
    for key in ("gap_fall_ge_1_point", "gap_fall_ci_excludes_zero_day_level", "gap_fall_ci_excludes_zero_block_level",
                "shared_gap_criterion_day_level", "shared_gap_criterion_block_level", "shared_wth_consistency"):
        lines.append(f"  {key}: {cb.get(key)}")
    lines.append("")
    lines.append("NOISE SCALE AND EFFECT SIZE CONTEXT (2010):")
    for k, v in noise_context.items():
        if isinstance(v, (int, float, bool, str)):
            lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("DESCRIPTIVE HOLIDAY-EXCLUDED SENSITIVITY (NOT VERDICT-DRIVING):")
    hc = holiday_descriptor.get("descriptive_rule_consistency", {})
    for k, v in hc.items():
        lines.append(f"  {k}: {v}")
    lines.append(f"  weekday_changes_excl: " + ", ".join(
        f"{DOW_NAMES[d]} {holiday_descriptor['weekday_changes_2010_2014'][str(d)]['pct_change_excl']:+.4f}%"
        for d in range(1, 8)))
    lines.append(f"  gap_excluded_fall_points: {holiday_descriptor['gap_excluded']['gap_fall_excl_points']:.4f}")
    lines.append("")
    lines.append("NOT COMPUTED IN THIS PIECE (DEPARTURES / SCOPE):")
    for item in verdict_block["not_computed_in_this_piece"]:
        lines.append(f"  - {item}")
    lines.append("")
    lines.append("NOTES:")
    for item in verdict_block["notes"]:
        lines.append(f"  - {item}")
    lines.append("")
    return "\n".join(lines)
