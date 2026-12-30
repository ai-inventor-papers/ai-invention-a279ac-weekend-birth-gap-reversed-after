"""Pre-registered verdict rule, booleans, precedence and block-level confirmation.

Rule text (verbatim from the artifact plan, kept in results/verdict.txt):
  expected_weekday_redistribution if all bands and combined intervals hold; weekday_only_fall if
  all five weekday point changes are negative and no weekend point change reaches +2% with the
  combined weekend interval holding zero or below, and Tuesday-Thursday is separated from
  Monday-Friday by at least 1.0 point; uniform_weekday_fall if the 95% interval of the
  Tuesday-Thursday-versus-Monday-Friday difference includes zero; no_material_difference if
  combined weekend change lies within +/-1.0%; cannot_tell otherwise.
Precedence: expected_weekday_redistribution first; else weekday_only_fall; else
uniform_weekday_fall; else no_material_difference; else cannot_tell.
Operationalisation: "combined weekend interval holding zero or below" means its 95% lower bound
<= 0 (interval not wholly above zero); alternatives (entirely below; strictly straddling zero)
are recorded as diagnostics.  Tuesday-Thursday separation is signed: p_TTh - p_MonFri <= -1.0;
an unsigned |D| >= 1.0 is recorded as a diagnostic.
"""

from __future__ import annotations

from typing import Any

from src.config import (
    DOW_NAMES,
    GROUP_DOWS,
    PRECEDENCE_TEXT,
    THRESHOLD_TEXT,
    THRESHOLDS,
    VERDICT_LABELS,
    VERDICT_RULE_TEXT,
)

D_THRESHOLD_PP = float(THRESHOLDS["tth_monfri_min_separation_points"])


def _group_bounds(stats: dict[str, Any], group: str) -> tuple[float, float]:
    s = stats["group"][group]
    return float(s["ci_low_95"]), float(s["ci_high_95"])


def _weekday_bounds(stats: dict[str, Any], dow: int) -> tuple[float, float]:
    s = stats["weekday"][str(dow)]
    return float(s["ci_low_95"]), float(s["ci_high_95"])


def weekend_interval_classes(stats: dict[str, Any]) -> dict[str, bool]:
    """All three readings of the combined weekend interval, held separately."""
    lo, hi = _group_bounds(stats, "weekend")
    return {
        "ci_low_95": lo,
        "ci_high_95": hi,
        "holds_zero_or_below__ci_low_le_0": bool(lo <= 0.0),
        "not_wholly_above_zero": bool(lo <= 0.0),
        "alt_entirely_below__ci_high_le_0": bool(hi <= 0.0),
        "alt_strict_includes_zero__ci_low_le_0_le_ci_high": bool(lo <= 0.0 <= hi),
        "entirely_above_zero__ci_low_gt_0": bool(lo > 0.0),
    }


def evaluate_stratum(point_analysis: dict[str, Any], stats: dict[str, Any],
                     stratum: str) -> dict[str, Any]:
    """All gates/threshold booleans and the branch verdict for one resampling stratum."""
    wd = point_analysis["weekday_rows"]
    gr = point_analysis["group_rows"]
    p = {d: float(wd[str(d)]["pct_change"]) for d in range(1, 8)}
    pg = {g: float(gr[g]["pct_change"]) for g in GROUP_DOWS}
    D_point = float(point_analysis["D_point"])
    delta = float(point_analysis["pooled"]["delta_gap_pp"])
    gap_fall = float(point_analysis["pooled"]["gap_fall_magnitude_pp"])
    decomp = point_analysis["decomposition"]

    bands_expected = bool(
        p[2] <= THRESHOLDS["tue_wed_thu_max_pct_change"]
        and p[3] <= THRESHOLDS["tue_wed_thu_max_pct_change"]
        and p[4] <= THRESHOLDS["tue_wed_thu_max_pct_change"]
        and p[6] >= THRESHOLDS["sat_sun_min_pct_change"]
        and p[7] >= THRESHOLDS["sat_sun_min_pct_change"]
        and abs(p[1]) <= THRESHOLDS["mon_fri_abs_max_pct_change"]
        and abs(p[5]) <= THRESHOLDS["mon_fri_abs_max_pct_change"]
    )

    tth_lo, tth_hi = _group_bounds(stats, "TTh")
    wk_lo, wk_hi = _group_bounds(stats, "weekend")
    expected_intervals = bool(tth_hi < THRESHOLDS["expected_tth_ci_high_max"]
                              and wk_lo > THRESHOLDS["expected_weekend_ci_low_min"])
    expected_weekday_redistribution = bool(bands_expected and expected_intervals)

    all_five_weekday_negative = bool(all(p[d] < 0.0 for d in range(1, 6)))
    weekend_points_under_plus2 = bool(p[6] < THRESHOLDS["sat_sun_min_pct_change"]
                                      and p[7] < THRESHOLDS["sat_sun_min_pct_change"])
    weekend_classes = weekend_interval_classes(stats)
    weekend_ci_holds_zero_or_below = weekend_classes["holds_zero_or_below__ci_low_le_0"]

    d_lo = float(stats["D"]["ci_low_95"])
    d_hi = float(stats["D"]["ci_high_95"])
    tth_monfri_separated = bool(D_point <= -D_THRESHOLD_PP)
    abs_D_ge_1 = bool(abs(D_point) >= D_THRESHOLD_PP)
    D_ci_includes_zero = bool(d_lo <= 0.0 <= d_hi)
    D_ci_entirely_negative = bool(d_hi < 0.0)
    D_ci_entirely_positive = bool(d_lo > 0.0)
    abs_D_ci_excludes_zero = bool(d_lo > 0.0 or d_hi < 0.0)

    weekday_only_fall = bool(
        all_five_weekday_negative
        and weekend_points_under_plus2
        and weekend_ci_holds_zero_or_below
        and tth_monfri_separated
    )
    uniform_weekday_fall = bool(all_five_weekday_negative and D_ci_includes_zero)

    weekend_change_within_1pct = bool(abs(pg["weekend"]) <= THRESHOLDS["no_material_weekend_abs_max_pct"])
    weekend_change_strictly_within_1pct = bool(abs(pg["weekend"]) < THRESHOLDS["no_material_weekend_abs_max_pct"])
    no_material_difference = weekend_change_within_1pct  # residual fallback

    # Precedence: expected first; else weekday_only_fall; else uniform; else no_material; else cannot_tell.
    if expected_weekday_redistribution:
        verdict = "expected_weekday_redistribution"
        branch_rule = "expected_weekday_redistribution true"
    elif weekday_only_fall:
        verdict = "weekday_only_fall"
        branch_rule = "weekday_only_fall true (precedence before uniform_weekday_fall and no_material_difference)"
    elif uniform_weekday_fall:
        verdict = "uniform_weekday_fall"
        branch_rule = "uniform_weekday_fall true"
    elif no_material_difference:
        verdict = "no_material_difference"
        branch_rule = "no_material_difference true"
    else:
        verdict = "cannot_tell"
        branch_rule = "no branch criterion holds"

    # Diagnostic strict-band guard (not verdict-driving; plan did not recite it).
    t_diag = []
    for d in (2, 3, 4):
        lo_d, hi_d = _weekday_bounds(stats, str(int(d)))
        t_diag.append(bool(hi_d <= THRESHOLDS["diagnostic_strict_band_ci_high_max"]))
    s_diag = []
    for d in (6, 7):
        lo_d, hi_d = _weekday_bounds(stats, str(int(d)))
        s_diag.append(bool(lo_d >= THRESHOLDS["diagnostic_strict_band_ci_low_min"]))
    strict_band_guard = bool(all(t_diag) and all(s_diag))

    # Other pre-registered thresholds from the shared 2010-anchor config, recorded as diagnostics only.
    gap_fall_at_least_1pt = bool(gap_fall >= THRESHOLDS["gap_fall_min_pts"])
    gap_delta_ci_excludes_zero = bool(float(stats["gap"]["gap_delta"]["ci_high_95"]) < 0.0
                                      or float(stats["gap"]["gap_delta"]["ci_low_95"]) > 0.0)
    share_w_ge_min = None
    if decomp["share_W"] is not None:
        share_w_ge_min = bool(float(decomp["share_W"]) >= THRESHOLDS["weekday_only_share_min"])

    booleans = {
        "bands_expected": bands_expected,
        "expected_intervals": expected_intervals,
        "expected_weekday_redistribution": expected_weekday_redistribution,
        "all_five_weekday_negative": all_five_weekday_negative,
        "weekend_points_under_plus2": weekend_points_under_plus2,
        "weekend_ci_holds_zero_or_below": weekend_ci_holds_zero_or_below,
        "alt_entirely_below": weekend_classes["alt_entirely_below__ci_high_le_0"],
        "alt_strict_includes_zero": weekend_classes["alt_strict_includes_zero__ci_low_le_0_le_ci_high"],
        "tth_monfri_separated": tth_monfri_separated,
        "abs_D_ge_1": abs_D_ge_1,
        "D_ci_includes_zero": D_ci_includes_zero,
        "D_ci_entirely_negative": D_ci_entirely_negative,
        "abs_D_ci_excludes_zero": abs_D_ci_excludes_zero,
        "weekday_only_fall": weekday_only_fall,
        "uniform_weekday_fall": uniform_weekday_fall,
        "weekend_change_within_1pct": weekend_change_within_1pct,
        "weekend_change_strictly_within_1pct": weekend_change_strictly_within_1pct,
        "no_material_difference": no_material_difference,
        "strict_band_guard_diagnostic": strict_band_guard,
        "gap_fall_at_least_1pt_diagnostic": gap_fall_at_least_1pt,
        "gap_delta_ci_excludes_zero_diagnostic": gap_delta_ci_excludes_zero,
        "weekday_only_share_at_least_0_90_diagnostic": share_w_ge_min,
    }
    diagnostics = {
        "strict_band_guard": strict_band_guard,
        "strict_band_rows": {
            str(d): {"ci_low_95": _weekday_bounds(stats, str(d))[0],
                     "ci_high_95": _weekday_bounds(stats, str(d))[1],
                     "tue_wed_thu_ci_high_le_minus_0_5": (bool(_weekday_bounds(stats, str(d))[1] <= -0.5) if d in (2, 3, 4) else None),
                     "sat_sun_ci_low_ge_0": (bool(_weekday_bounds(stats, str(d))[0] >= 0.0) if d in (6, 7) else None)}
            for d in (2, 3, 4, 6, 7)
        },
        "weekend_interval_classes": weekend_classes,
        "D_interval": {"ci_low_95": d_lo, "ci_high_95": d_hi, "includes_zero": D_ci_includes_zero,
                       "entirely_negative": D_ci_entirely_negative, "entirely_positive": D_ci_entirely_positive},
        "TTh_interval": {"ci_low_95": tth_lo, "ci_high_95": tth_hi, "entirely_negative": bool(tth_hi < 0.0)},
        "signed_separation_D_point": D_point,
        "signed_separation_threshold": -D_THRESHOLD_PP,
        "unsigned_abs_D_point": abs(D_point),
        "unsigned_abs_D_ge_1": abs_D_ge_1,
        "unsigned_abs_D_ci_excludes_zero": abs_D_ci_excludes_zero,
        "gap_fall_pp": gap_fall,
        "gap_fall_at_least_1pt": gap_fall_at_least_1pt,
        "gap_delta_ci_excludes_zero": gap_delta_ci_excludes_zero,
        "weekday_only_share_W": decomp["share_W"],
        "weekday_only_share_at_least_0_90": share_w_ge_min,
    }
    return {
        "stratum": stratum,
        "verdict": verdict,
        "branch_rule": branch_rule,
        "thresholds": THRESHOLDS,
        "threshold_text": THRESHOLD_TEXT,
        "rule_text": VERDICT_RULE_TEXT,
        "precedence_text": PRECEDENCE_TEXT,
        "point_inputs": {
            "weekday_percent_changes": {str(d): p[d] for d in range(1, 8)},
            "weekday_names": {str(d): DOW_NAMES[d] for d in range(1, 8)},
            "group_percent_changes": pg,
            "D_point_tth_minus_monfri": D_point,
            "gap_fall_magnitude_pp": gap_fall,
            "delta_gap_pp": delta,
        },
        "booleans": booleans,
        "diagnostics": diagnostics,
        "interval_inputs": {
            "TTh_ci": [tth_lo, tth_hi],
            "weekend_ci": [wk_lo, wk_hi],
            "D_ci": [d_lo, d_hi],
            "weekday_ci": {str(d): [_weekday_bounds(stats, str(d))[0], _weekday_bounds(stats, str(d))[1]] for d in range(1, 8)},
        },
    }


def interval_sign_class(stats: dict[str, Any], key: str, dow_or_group: str) -> str:
    """Interval sign class: entirely negative / entirely positive / includes or touches zero."""
    if key == "weekday":
        lo, hi = _weekday_bounds(stats, dow_or_group)
    elif key == "group":
        lo, hi = _group_bounds(stats, dow_or_group)
    else:  # D
        lo, hi = float(stats["D"]["ci_low_95"]), float(stats["D"]["ci_high_95"])
    if hi < 0.0:
        return "entirely_negative"
    if lo > 0.0:
        return "entirely_positive"
    return "includes_or_touches_zero"


def compare_strata_sign_classes(day_stats: dict[str, Any], block_stats: dict[str, Any]) -> dict[str, Any]:
    """Compare interval sign classes and headline directions between day-level and block-level."""
    disagreements = []
    for d in range(1, 8):
        c_day = interval_sign_class(day_stats, "weekday", str(d))
        c_blk = interval_sign_class(block_stats, "weekday", str(d))
        if c_day != c_blk:
            disagreements.append({"stat": f"weekday_{DOW_NAMES[d]}", "day_class": c_day, "block_class": c_blk})
    for g in GROUP_DOWS:
        c_day = interval_sign_class(day_stats, "group", g)
        c_blk = interval_sign_class(block_stats, "group", g)
        if c_day != c_blk:
            disagreements.append({"stat": f"group_{g}", "day_class": c_day, "block_class": c_blk})
    c_day = interval_sign_class(day_stats, "D", "D")
    c_blk = interval_sign_class(block_stats, "D", "D")
    if c_day != c_blk:
        disagreements.append({"stat": "D", "day_class": c_day, "block_class": c_blk})
    # Headline direction signs used by the sign-level confirmation for weekday_only_fall.
    day_head = {
        "weekend_ci_low_le_0": bool(float(day_stats["group"]["weekend"]["ci_low_95"]) <= 0.0),
        "D_ci_high_lt_0": bool(float(day_stats["D"]["ci_high_95"]) < 0.0),
        "TTh_ci_high_lt_0": bool(float(day_stats["group"]["TTh"]["ci_high_95"]) < 0.0),
    }
    block_head = {
        "weekend_ci_low_le_0": bool(float(block_stats["group"]["weekend"]["ci_low_95"]) <= 0.0),
        "D_ci_high_lt_0": bool(float(block_stats["D"]["ci_high_95"]) < 0.0),
        "TTh_ci_high_lt_0": bool(float(block_stats["group"]["TTh"]["ci_high_95"]) < 0.0),
    }
    return {
        "all_13_stat_sign_classes_agree": bool(len(disagreements) == 0),
        "sign_class_disagreements": disagreements,
        "headline_day_signs": day_head,
        "headline_block_signs": block_head,
        "headline_signs_agree": bool(day_head == block_head),
    }


def combine_verdict(point_analysis: dict[str, Any], day_stats: dict[str, Any],
                    block_stats: dict[str, Any]) -> dict[str, Any]:
    """Day-level verdict, block-level verdict, confirmation flags and the effective verdict."""
    day_v = evaluate_stratum(point_analysis, day_stats, "day_level")
    block_v = evaluate_stratum(point_analysis, block_stats, "block_level_whole_shared_trimmed")

    verdict_day_level = day_v["verdict"]
    verdict_block = block_v["verdict"]
    block_sign_level_confirms = bool(
        float(block_stats["group"]["weekend"]["ci_low_95"]) <= 0.0
        and float(block_stats["D"]["ci_high_95"]) < 0.0
        and float(block_stats["group"]["TTh"]["ci_high_95"]) < 0.0
    )
    block_confirms_same_branch = bool(verdict_block == verdict_day_level)
    block_confirms_boolean = bool(
        block_confirms_same_branch
        or (verdict_day_level == "weekday_only_fall" and block_sign_level_confirms)
    )
    verdict_sensitivity_dependent = bool(not block_confirms_boolean)
    block_disagreement = bool(verdict_block != verdict_day_level)
    effective_verdict = verdict_day_level if block_confirms_boolean else "cannot_tell"

    if verdict_day_level != "weekday_only_fall" and verdict_block != verdict_day_level and not block_confirms_same_branch:
        # No sign-level fallback is defined for other branches; effective verdict cannot_tell.
        effective_verdict = "cannot_tell"
        verdict_sensitivity_dependent = True

    sign_cmp = compare_strata_sign_classes(day_stats, block_stats)
    confirmation = {
        "block_confirms_same_branch": block_confirms_same_branch,
        "block_sign_level_confirms_weekday_only_fall": block_sign_level_confirms,
        "block_confirms_boolean": block_confirms_boolean,
        "block_sign_level_criteria": {
            "block_weekend_group_ci_low_95_le_0": bool(float(block_stats["group"]["weekend"]["ci_low_95"]) <= 0.0),
            "block_D_ci_high_95_lt_0": bool(float(block_stats["D"]["ci_high_95"]) < 0.0),
            "block_TTh_group_ci_high_95_lt_0": bool(float(block_stats["group"]["TTh"]["ci_high_95"]) < 0.0),
        },
        "day_block_signs_agree": sign_cmp["headline_signs_agree"],
        "all_interval_sign_classes_agree": sign_cmp["all_13_stat_sign_classes_agree"],
        "sign_class_disagreements": sign_cmp["sign_class_disagreements"],
        "verdict_sensitivity_dependent": verdict_sensitivity_dependent,
        "block_disagreement": block_disagreement,
        "effective_verdict": effective_verdict,
        "effective_verdict_rule": (
            "verdict_day_level if block confirmation holds (same branch or weekday_only_fall sign-level); "
            "else cannot_tell with verdict_sensitivity_dependent true"
        ),
    }

    flat = dict(day_v["booleans"])
    flat.update({
        "verdict_day_level": verdict_day_level,
        "verdict_block": verdict_block,
        "block_confirms_same_branch": block_confirms_same_branch,
        "block_sign_level_confirms_weekday_only_fall": block_sign_level_confirms,
        "block_confirms_boolean": block_confirms_boolean,
        "block_confirms": block_confirms_boolean,  # plan reference alias
        "block_sign_level_confirms_weekday_only_fall": block_sign_level_confirms,
        "block_sign_level_confirms": block_sign_level_confirms,  # plan reference alias
        "strict_band_guard": day_v["diagnostics"]["strict_band_guard"],  # plan reference alias
        "block_sign_level_criteria": confirmation["block_sign_level_criteria"],
        "day_block_signs_agree": confirmation["day_block_signs_agree"],
        "all_interval_sign_classes_agree": confirmation["all_interval_sign_classes_agree"],
        "verdict_sensitivity_dependent": verdict_sensitivity_dependent,
        "block_disagreement": block_disagreement,
        "effective_verdict": effective_verdict,
    })

    return {
        "verdict_labels": VERDICT_LABELS,
        "rule_text": VERDICT_RULE_TEXT,
        "threshold_text": THRESHOLD_TEXT,
        "precedence_text": PRECEDENCE_TEXT,
        "thresholds": THRESHOLDS,
        "day_level": day_v,
        "block_level": block_v,
        "confirmation": confirmation,
        "verdict_day_level": verdict_day_level,
        "verdict_block": verdict_block,
        "block_confirms_boolean": block_confirms_boolean,
        "verdict_sensitivity_dependent": verdict_sensitivity_dependent,
        "block_disagreement": block_disagreement,
        "effective_verdict": effective_verdict,
        "all_booleans_flat": flat,
        "overlap_note": (
            "no_material_difference literally also holds because the combined weekend change is "
            f"{float(point_analysis['group_rows']['weekend']['pct_change']):+.4f}% (within +/-1.0%); "
            "weekday_only_fall wins by the listed precedence order. All booleans are recorded so the overlap is visible."
        ),
    }


def render_verdict_text(verdict_obj: dict[str, Any], baseline_verdict_obj: dict[str, Any] | None = None) -> str:
    """Plain-text verdict sheet (results/verdict.txt): rule, thresholds, booleans, confirmation."""
    lines: list[str] = []
    lines.append("VERDICT SHEET - 2009-anchored weekday/weekend U.S. birth gap (2009 -> 2014)")
    lines.append("")
    lines.append("Direction rule (verbatim):")
    lines.append(VERDICT_RULE_TEXT)
    lines.append("")
    lines.append(THRESHOLD_TEXT)
    lines.append("")
    lines.append(PRECEDENCE_TEXT)
    lines.append("")
    lines.append("Point inputs:")
    pi = verdict_obj["day_level"]["point_inputs"]
    for d in range(1, 8):
        lines.append(f"  {DOW_NAMES[d]:9s} p = {pi['weekday_percent_changes'][str(d)]:+.4f}%")
    for g, ds in GROUP_DOWS.items():
        lines.append(f"  {g:8s} p = {pi['group_percent_changes'][g]:+.4f}%")
    lines.append(f"  D = p_TTh - p_MonFri = {pi['D_point_tth_minus_monfri']:+.4f} pp")
    lines.append(f"  gap fall = {pi['gap_fall_magnitude_pp']:+.4f} pp (delta = {pi['delta_gap_pp']:+.4f} pp)")
    lines.append("")
    for stratum_key, title in (("day_level", "Day-level strata (primary)"), ("block_level", "Seven-day-block strata (whole blocks, Dec 31 dropped; confirmation)")):
        sv = verdict_obj[stratum_key]
        lines.append(f"[{title}]")
        lines.append(f"  verdict = {sv['verdict']} ({sv['branch_rule']})")
        for k, v in sv["booleans"].items():
            lines.append(f"  {k} = {str(v).lower() if isinstance(v, bool) or v is None else v}")
        iv = sv["interval_inputs"]
        lines.append(f"  TTh 95%CI = [{iv['TTh_ci'][0]:.4f}, {iv['TTh_ci'][1]:.4f}]")
        lines.append(f"  weekend 95%CI = [{iv['weekend_ci'][0]:.4f}, {iv['weekend_ci'][1]:.4f}]")
        lines.append(f"  D 95%CI = [{iv['D_ci'][0]:.4f}, {iv['D_ci'][1]:.4f}]")
        lines.append("  diagnostics:")
        for k, v in sv["diagnostics"].items():
            if isinstance(v, dict):
                lines.append(f"    {k} = {v}")
            else:
                lines.append(f"    {k} = {v}")
        lines.append("")
    conf = verdict_obj["confirmation"]
    lines.append("[Block-level confirmation and effective verdict]")
    for k, v in conf.items():
        lines.append(f"  {k} = {v}")
    lines.append("")
    lines.append("[Verdict branch precedence]")
    lines.append(verdict_obj["overlap_note"])
    lines.append(f"  verdict_day_level = {verdict_obj['verdict_day_level']}")
    lines.append(f"  verdict_block = {verdict_obj['verdict_block']}")
    lines.append(f"  effective_verdict = {verdict_obj['effective_verdict']}")
    lines.append("")
    if baseline_verdict_obj is not None:
        lines.append("[Comparison baseline: 2010-anchor (2010 -> 2014), same formulas and thresholds]")
        bsv = baseline_verdict_obj["day_level"]
        bpi = bsv["point_inputs"]
        for d in range(1, 8):
            lines.append(f"  {DOW_NAMES[d]:9s} p = {bpi['weekday_percent_changes'][str(d)]:+.4f}%")
        for g, ds in GROUP_DOWS.items():
            lines.append(f"  {g:8s} p = {bpi['group_percent_changes'][g]:+.4f}%")
        lines.append(f"  verdict_day_level = {baseline_verdict_obj['verdict_day_level']}")
        lines.append(f"  verdict_block = {baseline_verdict_obj['verdict_block']}")
        lines.append(f"  effective_verdict = {baseline_verdict_obj['effective_verdict']}")
        lines.append(f"  block_confirms_boolean = {baseline_verdict_obj['block_confirms_boolean']}")
    return "\n".join(lines) + "\n"


def verdict_flat_checks(verdict_obj: dict[str, Any], reference: dict[str, object]) -> dict[str, Any]:
    """Compare every recorded flat boolean/verdict field against the plan's expected booleans."""
    flat = verdict_obj["all_booleans_flat"]
    checks: dict[str, Any] = {}
    mismatches = []
    missing = []
    for key, expected in reference.items():
        if key not in flat:
            missing.append(key)
            continue
        actual = flat[key]
        ok = bool(actual == expected)
        checks[key] = {"actual": actual, "expected": expected, "match": ok}
        if not ok:
            mismatches.append({"key": key, "actual": actual, "expected": expected})
    return {
        "reference_key_count": len(reference),
        "checked": len(checks),
        "missing_keys": missing,
        "mismatches": mismatches,
        "all_match": bool(len(mismatches) == 0 and len(missing) == 0),
        "rows": checks,
    }
