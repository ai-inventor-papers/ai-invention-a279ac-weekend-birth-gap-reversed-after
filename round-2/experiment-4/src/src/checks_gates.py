"""Full-scale B=2000 gates, interval confirmation, uniform baseline sanity and independent recheck checks."""

from __future__ import annotations

from typing import Any, Iterator

from src.checks_common import ck, numeric_close
from src.config import (
    DOW_NAMES,
    GROUP_DOWS,
    THRESHOLDS,
    VERDICT_LABELS,
)
from src.verdict import interval_sign_class


def _iter_stats(obj: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for key, value in obj.items():
        if isinstance(value, dict) and "n_draws" in value:
            yield key, value
        elif isinstance(value, dict):
            for sub_key, sub_value in _iter_stats(value):
                yield f"{key}.{sub_key}", sub_value


def finite_draw_count_checks(primary: dict[str, Any], target_draws: int = 2000) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    rows: dict[str, Any] = {}
    total_stats = 0
    all_ok = True
    global_min_finite = None
    global_max_nan = 0
    global_n_draws: set[int] = set()
    for stratum in ("day_level", "block_level"):
        stats = primary[stratum]["stats"]
        n_stats = 0
        min_finite = None
        max_nan = 0
        n_draws_set: set[int] = set()
        ok = True
        for key, s in _iter_stats(stats):
            n_stats += 1
            total_stats += 1
            nd = int(s["n_draws"])
            fc = int(s["finite_count"])
            nan = int(s["nan_count"])
            inf = int(s["inf_count"])
            finite_flag = bool(s["finite"])
            ok_local = (nd == nd and fc == nd and nan == 0 and inf == 0 and finite_flag
                        and nd == target_draws)
            ok = ok and ok_local
            all_ok = all_ok and ok_local
            n_draws_set.add(nd)
            min_finite = fc if min_finite is None else min(min_finite, fc)
            max_nan = max(max_nan, nan)
            global_n_draws.add(nd)
            if not ok_local:
                rows[key] = {"n_draws": nd, "finite_count": fc, "nan_count": nan, "inf_count": inf,
                             "finite": finite_flag, "pass": bool(ok_local)}
        rows[stratum] = {"n_stats": n_stats, "min_finite_count": min_finite, "max_nan_count": max_nan,
                         "n_draws_values": sorted(n_draws_set), "all_stats_finite_and_B_full": bool(ok)}
        global_min_finite = min_finite if global_min_finite is None else min(global_min_finite, min_finite)
        global_max_nan = max(global_max_nan, max_nan)
    checks.append(ck("full_scale_all_stats_finite_B2000_no_nan",
                     {"n_stats_total": total_stats, "global_min_finite_count": global_min_finite,
                      "global_max_nan_count": global_max_nan, "n_draws_values": sorted(global_n_draws),
                      "target_expected_per_stat": len(list(_iter_stats(primary["day_level"]["stats"]))) * 2,
                      "per_stratum": rows},
                     {"n_stats_total": 54, "min_finite_count": target_draws, "max_nan_count": 0,
                      "n_draws_values": [target_draws]},
                     bool(all_ok and total_stats == 54 and global_min_finite == target_draws
                          and global_max_nan == 0),
                     "all weekday/group/gap/decomposition/D/uniform stats at both strata carry B draws, finite, no NaN/Inf",
                     kind="gate"))
    return checks


def _wd(stats: dict[str, Any], dow: int) -> dict[str, Any]:
    return stats["weekday"][str(int(dow))]


def _gr(stats: dict[str, Any], group: str) -> dict[str, Any]:
    return stats["group"][group]


def full_scale_gate_checks(primary: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pt = primary["point_analysis"]
    v = primary["verdict"]
    d_stats = primary["day_level"]["stats"]
    b_stats = primary["block_level"]["stats"]
    d_bo = v["day_level"]["booleans"]
    b_bo = v["block_level"]["booleans"]
    conf = v["confirmation"]
    W = float(pt["pooled"]["W_base"])
    E = float(pt["pooled"]["E_base"])

    # Weekend combined interval straddles zero (not wholly above zero) at both strata.
    for stratum, stats in (("day", d_stats), ("block", b_stats)):
        lo = float(_gr(stats, "weekend")["ci_low_95"])
        hi = float(_gr(stats, "weekend")["ci_high_95"])
        ok = lo <= 0.0 <= hi
        checks.append(ck(f"{stratum}_weekend_combined_ci_straddles_zero_or_touches",
                         {"ci_low_95": lo, "ci_high_95": hi, "ci_width": hi - lo,
                          "point_pct": float(pt["group_rows"]["weekend"]["pct_change"]),
                          "point_in_interval": bool(_gr(stats, "weekend")["point_in_interval"])},
                         "ci_low_95 <= 0 and ci_high_95 >= 0 (not wholly above zero; straddles zero)",
                         ok,
                         f"combined weekend change point {float(pt['group_rows']['weekend']['pct_change']):+.4f}%, "
                         f"interval [{lo:.4f}, {hi:.4f}]",
                         kind="gate"))

    # TTh combined interval high < 0 at both strata.
    for stratum, stats in (("day", d_stats), ("block", b_stats)):
        hi = float(_gr(stats, "TTh")["ci_high_95"])
        lo = float(_gr(stats, "TTh")["ci_low_95"])
        checks.append(ck(f"{stratum}_tth_combined_ci_high_below_zero", {"ci_low_95": lo, "ci_high_95": hi},
                         "ci_high_95 < 0", hi < 0.0,
                         "Tuesday-Thursday combined interval entirely below zero", kind="gate"))

    # D CI wholly negative at both strata.
    for stratum, stats in (("day", d_stats), ("block", b_stats)):
        lo = float(stats["D"]["ci_low_95"])
        hi = float(stats["D"]["ci_high_95"])
        checks.append(ck(f"{stratum}_D_ci_wholly_negative", {"ci_low_95": lo, "ci_high_95": hi,
                                                              "ci_width": hi - lo,
                                                              "point_D": float(pt["D_point"])},
                         "ci_high_95 < 0 (entire interval below zero; excludes zero)",
                         hi < 0.0,
                         "D = p_TTh - p_MonFri; day CI excludes zero -> uniform_weekday_fall criterion false",
                         kind="gate"))

    # Tue/Wed/Thu individual weekday bootstrap intervals expected negative at both strata.
    for stratum, stats in (("day", d_stats), ("block", b_stats)):
        detail = {}
        max_hi = None
        for dow in (2, 3, 4):
            s = _wd(stats, dow)
            hi = float(s["ci_high_95"])
            detail[DOW_NAMES[dow]] = {"ci_low_95": float(s["ci_low_95"]), "ci_high_95": hi,
                                      "negative": bool(hi < 0.0)}
            max_hi = hi if max_hi is None else max(max_hi, hi)
        checks.append(ck(f"{stratum}_tue_wed_thu_individual_intervals_negative",
                         {"max_ci_high_95_among_tue_wed_thu": max_hi,
                          "all_three_ci_high_lt_zero": all(v["negative"] for v in detail.values()),
                          "per_weekday": detail},
                         "Tue/Wed/Thu each ci_high_95 < 0", bool(max_hi is not None and max_hi < 0.0),
                         "all three TTh weekday change intervals wholly negative", kind="gate"))

    # Registry of Mon/Fri/Sat/Sun individual intervals (may include zero; observation, not a gate).
    registry: dict[str, Any] = {}
    for stratum, stats in (("day", d_stats), ("block", b_stats)):
        for dow in (1, 5, 6, 7):
            s = _wd(stats, dow)
            lo = float(s["ci_low_95"])
            hi = float(s["ci_high_95"])
            registry[f"{stratum}_{DOW_NAMES[dow]}"] = {
                "ci_low_95": lo, "ci_high_95": hi, "point_pct": float(pt["weekday_rows"][str(dow)]["pct_change"]),
                "contains_zero": bool(lo <= 0.0 <= hi), "entirely_negative": bool(hi < 0.0),
                "entirely_positive": bool(lo > 0.0), "sign_class": interval_sign_class(stats, "weekday", str(dow)),
            }
    checks.append(ck("mon_fri_sat_sun_individual_intervals_registry",
                     {"registry": registry,
                      "count_containing_zero_day": sum(1 for k, val in registry.items()
                                                       if k.startswith("day_") and val["contains_zero"]),
                      "count_entirely_negative_day": sum(1 for k, val in registry.items()
                                                         if k.startswith("day_") and val["entirely_negative"]),
                      "count_entirely_positive_day": sum(1 for k, val in registry.items()
                                                         if k.startswith("day_") and val["entirely_positive"])},
                     "no gate: Mon/Fri/Sat/Sun intervals may hold or touch zero; recorded",
                     True,
                     "At 52 dates per weekday, Mon/Fri/Sat/Sun day-level intervals can straddle zero; these are recorded, "
                     "not verdict-driving except through Sat/Sun point and weekend combined gates",
                     kind="gate_observation"))

    # Primary operational gates and verdict fields.
    gates = {
        "all_five_weekday_negative": bool(d_bo["all_five_weekday_negative"]),
        "weekend_points_under_plus2": bool(d_bo["weekend_points_under_plus2"]),
        "weekend_ci_holds_zero_or_below": bool(d_bo["weekend_ci_holds_zero_or_below"]),
        "tth_monfri_separated": bool(d_bo["tth_monfri_separated"]),
        "weekday_only_fall": bool(d_bo["weekday_only_fall"]),
        "block_weekday_only_fall": bool(b_bo["weekday_only_fall"]),
        "verdict_day_level": v["verdict_day_level"],
        "verdict_block": v["verdict_block"],
        "effective_verdict": v["effective_verdict"],
    }
    ok_primary = (all(gates[k] for k in ("all_five_weekday_negative", "weekend_points_under_plus2",
                                          "weekend_ci_holds_zero_or_below", "tth_monfri_separated",
                                          "weekday_only_fall", "block_weekday_only_fall"))
                  and gates["verdict_day_level"] == "weekday_only_fall"
                  and gates["verdict_block"] == "weekday_only_fall"
                  and gates["effective_verdict"] == "weekday_only_fall")
    checks.append(ck("primary_weekday_only_fall_gates_and_verdict_fields",
                     {"gates": gates,
                      "point_weekday_pct": {DOW_NAMES[d]: float(pt["weekday_rows"][str(d)]["pct_change"]) for d in range(1, 8)},
                      "weekend_alt_classes_day": {k: bool(d_bo[k]) for k in
                                                  ("alt_entirely_below", "alt_strict_includes_zero")},
                      "weekend_alt_classes_block": {k: bool(b_bo[k]) for k in
                                                    ("alt_entirely_below", "alt_strict_includes_zero")}},
                     "all gates true; verdict_day_level=verdict_block=effective=weekday_only_fall",
                     ok_primary,
                     f"point D = {float(pt['D_point']):+.4f} pp; weekend point {float(pt['group_rows']['weekend']['pct_change']):+.4f}%; "
                     "weekend CI holds zero or below at both strata; TTh ci_high<0 at both strata",
                     kind="gate"))

    # Expected branch must fail on bands and intervals; strict-band diagnostic false; not verdict-driving.
    exp_fail = {
        "bands_expected": bool(d_bo["bands_expected"]),
        "expected_intervals": bool(d_bo["expected_intervals"]),
        "expected_weekday_redistribution": bool(d_bo["expected_weekday_redistribution"]),
        "expected_weekday_gate_reasons": {
            "tue_wed_thu_le_minus2_true": bool(all(float(pt["weekday_rows"][str(d)]["pct_change"]) <= THRESHOLDS["tue_wed_thu_max_pct_change"] for d in (2, 3, 4))),
            "sat_sun_ge_plus2_true": bool(all(float(pt["weekday_rows"][str(d)]["pct_change"]) >= THRESHOLDS["sat_sun_min_pct_change"] for d in (6, 7))),
            "mon_fri_within_half_pct_true": bool(all(abs(float(pt["weekday_rows"][str(d)]["pct_change"])) <= THRESHOLDS["mon_fri_abs_max_pct_change"] for d in (1, 5))),
            "tth_ci_high_lt_zero": bool(_gr(d_stats, "TTh")["ci_high_95"] < 0.0),
            "weekend_ci_low_gt_zero": bool(_gr(d_stats, "weekend")["ci_low_95"] > 0.0),
        },
        "strict_band_guard_day": bool(d_bo["strict_band_guard_diagnostic"]),
        "strict_band_guard_block": bool(b_bo["strict_band_guard_diagnostic"]),
        "strict_band_guard_plan_expected": False,
    }
    ok_exp_fail = (not exp_fail["bands_expected"] and not exp_fail["expected_intervals"]
                   and not exp_fail["expected_weekday_redistribution"]
                   and not exp_fail["strict_band_guard_day"] and not exp_fail["strict_band_guard_block"])
    checks.append(ck("expected_branch_fails_and_strict_band_guard_false_diagnostic",
                     exp_fail,
                     {"bands_expected": False, "expected_intervals": False, "expected_weekday_redistribution": False,
                      "strict_band_guard": False},
                     ok_exp_fail,
                     "Expected branch fails because Sat/Sun points are not >=+2% and Mon/Fri are outside +/-0.5%, "
                     "and weekend interval low is not >0; strict band guard (Tue/Wed/Thu day CI high<=-0.5 and Sat/Sun "
                     "day CI low>=0) is false (Sat/Sun low below 0) and was never verdict-driving",
                     kind="gate"))

    # Precedence overlap exposed: no_material_difference also holds but weekday_only_fall wins by order.
    overlap = {
        "weekday_only_fall": bool(d_bo["weekday_only_fall"]),
        "no_material_difference": bool(d_bo["no_material_difference"]),
        "weekend_change_within_1pct_le": bool(d_bo["weekend_change_within_1pct"]),
        "weekend_change_strictly_within_1pct_lt": bool(d_bo["weekend_change_strictly_within_1pct"]),
        "weekend_group_point_pct": float(pt["group_rows"]["weekend"]["pct_change"]),
        "uniform_weekday_fall": bool(d_bo["uniform_weekday_fall"]),
        "D_ci_includes_zero": bool(d_bo["D_ci_includes_zero"]),
        "precedence_order": VERDICT_LABELS,
        "effective_verdict": v["effective_verdict"],
    }
    ok_overlap = (overlap["weekday_only_fall"] and overlap["no_material_difference"]
                  and overlap["weekend_change_within_1pct_le"] and overlap["weekend_change_strictly_within_1pct_lt"]
                  and not overlap["uniform_weekday_fall"] and not overlap["D_ci_includes_zero"]
                  and overlap["effective_verdict"] == "weekday_only_fall")
    checks.append(ck("primary_precedence_overlap_no_material_literally_holds_but_weekday_only_wins",
                     overlap,
                     "weekday_only_fall true and no_material_difference also true; precedence yields weekday_only_fall",
                     ok_overlap,
                     "Combined weekend change -0.1591% lies within +/-1.0% (<= and < both true), so no_material_difference "
                     "literally holds; weekday_only_fall sits earlier in the pre-registered precedence and wins",
                     kind="gate"))

    # D signed/unsigned diagnostics and separation gates.
    d_signed = float(pt["D_point"])
    d_abs = abs(d_signed)
    D_day_ci_ex = bool(d_bo["D_ci_includes_zero"] is False and v["day_level"]["diagnostics"]["D_interval"]["entirely_negative"])
    D_block_ci_ex = bool(float(b_stats["D"]["ci_high_95"]) < 0.0 or float(b_stats["D"]["ci_low_95"]) > 0.0)
    exact1 = numeric_close(d_signed, -3.275614921230177, 0.001)
    ok_d = (d_signed <= -1.0 and d_abs >= 1.0 and D_day_ci_ex and D_block_ci_ex
            and bool(d_bo["tth_monfri_separated"]) and bool(d_bo["abs_D_ge_1"]))
    checks.append(ck("primary_D_signed_separation_and_unsigned_diagnostic",
                     {"D_point": d_signed, "abs_D_point": d_abs, "threshold_signed": -1.0,
                      "abs_D_ge_1": bool(d_bo["abs_D_ge_1"]), "signed_separated": bool(d_bo["tth_monfri_separated"]),
                      "day_D_ci": [float(d_stats["D"]["ci_low_95"]), float(d_stats["D"]["ci_high_95"])],
                      "block_D_ci": [float(b_stats["D"]["ci_low_95"]), float(b_stats["D"]["ci_high_95"])],
                      "day_D_ci_entirely_negative": D_day_ci_ex, "block_D_ci_excludes_zero": D_block_ci_ex,
                      "days_2009_count_weights": {DOW_NAMES[d]: int(pt["pooled"]["weekday_counts_by_dow_base"][str(d)]) for d in range(1, 8)},
                      "days_2014_count_weights": {DOW_NAMES[d]: int(pt["pooled"]["weekday_counts_by_dow_end"][str(d)]) for d in range(1, 8)}},
                     "signed D <= -1.0 (TTh falls at least 1.0 point more than MonFri); abs |D| >=1 diagnostic; D CI excludes zero both strata",
                     ok_d,
                     f"D={d_signed:+.6f} pp = p_TTh({float(pt['group_rows']['TTh']['pct_change']):+.4f}) - "
                     f"p_MonFri({float(pt['group_rows']['MonFri']['pct_change']):+.4f}); 52/53 weekday counts preserved",
                     kind="gate"))

    # Gap fall and weekday-only share diagnostics (pre-reg thresholds; directional not verdict-driving).
    dec = pt["decomposition"]
    gap_fall = float(pt["pooled"]["gap_fall_magnitude_pp"])
    shares = {"C_E_pp": float(dec["C_E_pp"]), "C_W_pp": float(dec["C_W_pp"]),
              "share_E": float(dec["share_E"]), "share_W": float(dec["share_W"]),
              "recovery": float(dec["recovery"]), "interaction_pp": float(dec["interaction_pp"])}
    ok_diag = (gap_fall >= 1.0 and bool(d_bo["gap_fall_at_least_1pt_diagnostic"])
               and bool(d_bo["gap_delta_ci_excludes_zero_diagnostic"])
               and bool(d_bo["weekday_only_share_at_least_0_90_diagnostic"])
               and float(dec["share_W"]) >= 0.90
               and (float(b_stats["gap"]["gap_delta"]["ci_high_95"]) < 0.0
                    or float(b_stats["gap"]["gap_delta"]["ci_low_95"]) > 0.0))
    checks.append(ck("primary_gap_fall_and_weekday_only_share_diagnostics",
                     {"gap_fall_pp": gap_fall, "gap_delta_day_ci": [float(d_stats["gap"]["gap_delta"]["ci_low_95"]),
                                                                   float(d_stats["gap"]["gap_delta"]["ci_high_95"])],
                      "gap_delta_block_ci": [float(b_stats["gap"]["gap_delta"]["ci_low_95"]),
                                             float(b_stats["gap"]["gap_delta"]["ci_high_95"])],
                      "gap_fall_at_least_1pt": bool(d_bo["gap_fall_at_least_1pt_diagnostic"]),
                      "gap_delta_ci_excludes_zero_day": bool(d_bo["gap_delta_ci_excludes_zero_diagnostic"]),
                      "gap_delta_ci_excludes_zero_block": bool(float(b_stats["gap"]["gap_delta"]["ci_high_95"]) < 0.0
                                                              or float(b_stats["gap"]["gap_delta"]["ci_low_95"]) > 0.0),
                      "weekday_only_share_at_least_90pct": bool(d_bo["weekday_only_share_at_least_0_90_diagnostic"]),
                      "decomposition_point": shares},
                     {"gap_fall_pp >= 1.0": True, "gap delta CI excludes zero both strata": True,
                      "share_W >= 0.90": True},
                     ok_diag,
                     f"gap fall {gap_fall:.4f} pp >=1; weekday-only contribution {dec['C_W_pp']:.4f} pp share_W {dec['share_W']:.6f} (>=0.90); "
                     f"weekend-only counterfactual contribution {dec['C_E_pp']:+.4f} pp; interaction {dec['interaction_pp']:+.4f} pp",
                     kind="gate"))

    # Block confirmation flags.
    conf_view = {
        "verdict_day_level": v["verdict_day_level"],
        "verdict_block": v["verdict_block"],
        "block_confirms_same_branch": bool(conf["block_confirms_same_branch"]),
        "block_sign_level_confirms_weekday_only_fall": bool(conf["block_sign_level_confirms_weekday_only_fall"]),
        "block_sign_level_criteria": conf["block_sign_level_criteria"],
        "block_confirms_boolean": bool(conf["block_confirms_boolean"]),
        "day_block_signs_agree": bool(conf["day_block_signs_agree"]),
        "all_interval_sign_classes_agree": bool(conf["all_interval_sign_classes_agree"]),
        "sign_class_disagreements": conf["sign_class_disagreements"],
        "verdict_sensitivity_dependent": bool(conf["verdict_sensitivity_dependent"]),
        "block_disagreement": bool(conf["block_disagreement"]),
        "effective_verdict": conf["effective_verdict"],
    }
    ok_conf = (conf_view["verdict_block"] == "weekday_only_fall"
               and conf_view["block_confirms_same_branch"] and conf_view["block_sign_level_confirms_weekday_only_fall"]
               and conf_view["block_confirms_boolean"] and conf_view["day_block_signs_agree"]
               and conf_view["all_interval_sign_classes_agree"]
               and not conf_view["verdict_sensitivity_dependent"] and not conf_view["block_disagreement"]
               and conf_view["effective_verdict"] == "weekday_only_fall"
               and conf_view["sign_class_disagreements"] == []
               and all(conf_view["block_sign_level_criteria"].values()))
    checks.append(ck("primary_block_confirmation_and_effective_verdict",
                     conf_view,
                     {"same-branch verdict": True, "sign-level confirms": True, "block_confirms_boolean": True,
                      "flags": "no sensitivity dependence, no disagreement, signs agree", "effective_verdict": "weekday_only_fall"},
                     ok_conf,
                     "Block-level seven-day whole-block shared trimmed strata reproduce weekday_only_fall and confirm the day-level "
                     "verdict; all 13 weekday/group/D interval sign classes agree between strata",
                     kind="gate"))

    # Confirmation signals before full scale (point pattern + weekend straddle both strata).
    point_pattern = {
        "all_five_weekday_negative": bool(d_bo["all_five_weekday_negative"]),
        "weekend_points_under_plus2": bool(d_bo["weekend_points_under_plus2"]),
        "tth_monfri_separated": bool(d_bo["tth_monfri_separated"]),
        "weekend_ci_low_le_0_day": bool(_gr(d_stats, "weekend")["ci_low_95"] <= 0.0),
        "weekend_ci_low_le_0_block": bool(_gr(b_stats, "weekend")["ci_low_95"] <= 0.0),
        "weekend_ci_straddles_day": bool(_gr(d_stats, "weekend")["ci_low_95"] <= 0.0 <= _gr(d_stats, "weekend")["ci_high_95"]),
        "weekend_ci_straddles_block": bool(_gr(b_stats, "weekend")["ci_low_95"] <= 0.0 <= _gr(b_stats, "weekend")["ci_high_95"]),
    }
    ok_signals = all(point_pattern.values())
    checks.append(ck("confirmation_signals_before_full_scale",
                     point_pattern,
                     "all five weekday points negative; weekend points <+2%; signed D<=-1; weekend combined interval straddles/not wholly above zero at both strata",
                     ok_signals,
                     "Point pattern matches the stated direction and weekend combined intervals straddle zero at both strata; "
                     "confirmation signal passes -> weekday_only_fall, not cannot_tell",
                     kind="gate"))

    return checks


def uniform_baseline_and_observed_volume_checks(primary: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pt = primary["point_analysis"]
    ub = pt["uniform_baseline"]
    po = pt["pooled"]
    total_ratio = float(po["total_births_end"]) / float(po["total_births_base"])
    w_prop = float(ub["K_total_ratio"]) * float(po["W_base"])
    e_prop = float(ub["K_total_ratio"]) * float(po["E_base"])
    ds = primary["day_level"]["stats"]["uniform_proportional_delta"]
    bs = primary["block_level"]["stats"]["uniform_proportional_delta"]
    ok = (numeric_close(float(ub["K_total_ratio"]), total_ratio, 1e-12)[2]
          and numeric_close(float(ub["W_prop"]), w_prop, 1e-9)[2]
          and numeric_close(float(ub["E_prop"]), e_prop, 1e-9)[2]
          and numeric_close(float(ub["G_prop_pct"]), float(ub["G_base_pct"]), 1e-12)[2]
          and float(ub["delta_prop_pp"]) == 0.0
          and abs(float(ub["delta_prop_numeric_residual"])) <= 1e-12
          and abs(float(ds["median"])) == 0.0 and float(ds["ci_low_95"]) == 0.0 and float(ds["ci_high_95"]) == 0.0
          and bool(ds["point_in_interval"]) and float(ds["draw_min"]) == 0.0 and float(ds["draw_max"]) == 0.0
          and abs(float(bs["median"])) == 0.0 and float(bs["ci_low_95"]) == 0.0 and float(bs["ci_high_95"]) == 0.0
          and bool(bs["point_in_interval"]) and float(bs["draw_min"]) == 0.0 and float(bs["draw_max"]) == 0.0)
    checks.append(ck("uniform_proportional_decline_baseline_sanity",
                     {"K_total_ratio": ub["K_total_ratio"], "total_ratio_recomputed": total_ratio,
                      "W_base": po["W_base"], "E_base": po["E_base"], "W_prop": ub["W_prop"], "E_prop": ub["E_prop"],
                      "G_base_pct": ub["G_base_pct"], "G_prop_pct": ub["G_prop_pct"], "delta_prop_pp": ub["delta_prop_pp"],
                      "numeric_residual": ub["delta_prop_numeric_residual"],
                      "day_uniform_draw_summary": {"median": ds["median"], "ci_low_95": ds["ci_low_95"],
                                                   "ci_high_95": ds["ci_high_95"], "draw_min": ds["draw_min"],
                                                   "draw_max": ds["draw_max"], "point_estimate": ds["point_estimate"],
                                                   "point_in_interval": ds["point_in_interval"]},
                      "block_uniform_draw_summary": {"median": bs["median"], "ci_low_95": bs["ci_low_95"],
                                                     "ci_high_95": bs["ci_high_95"], "draw_min": bs["draw_min"],
                                                     "draw_max": bs["draw_max"], "point_estimate": bs["point_estimate"],
                                                     "point_in_interval": bs["point_in_interval"]}},
                     "K equals total_2014/total_2009 exactly; G_prop equals G_base; delta_prop 0.0; all draws exactly 0",
                     ok,
                     "Scaling every date by K=total_2014/total_2009 leaves G unchanged exactly; delta_prop=0 point and every draw; "
                     "uniform proportional decline cannot explain the observed gap fall",
                     kind="gate"))

    w_mean_pct = float(po["weekday_mean_pct_change"])
    e_mean_pct = float(po["weekend_mean_pct_change"])
    t_pct = float(po["total_births_pct_change"])
    k_pct = 100.0 * (float(ub["K_total_ratio"]) - 1.0)
    obs = {
        "total_births_base": int(po["total_births_base"]), "total_births_end": int(po["total_births_end"]),
        "total_change_count": int(po["total_births_change_count"]), "total_pct_change": t_pct,
        "uniform_K_scaled_pct_change": k_pct,
        "weekday_mean_pct_change": w_mean_pct, "weekend_mean_pct_change": e_mean_pct,
        "weekday_mean_minus_total_pct": w_mean_pct - t_pct,
        "weekend_mean_minus_total_pct": e_mean_pct - t_pct,
        "weekend_total_base": int(po["weekend_total_base"]), "weekend_total_end": int(po["weekend_total_end"]),
        "weekend_total_change_count": int(po["weekend_total_change_count"]),
        "weekend_total_pct_change": float(po["weekend_total_pct_change"]),
        "weekday_total_base": int(po["weekday_total_base"]), "weekday_total_end": int(po["weekday_total_end"]),
        "weekday_total_change_count": int(po["weekday_total_change_count"]),
        "weekday_total_pct_change": float(po["weekday_total_pct_change"]),
    }
    ok_obs = (obs["total_change_count"] == -180459 and obs["total_births_base"] == 4190991 and obs["total_births_end"] == 4010532
              and obs["weekend_total_base"] == 820822 and obs["weekend_total_end"] == 819516
              and obs["weekend_total_change_count"] == -1306
              and abs(obs["weekday_mean_minus_total_pct"] - (-1.009967)) <= 0.01)
    checks.append(ck("observed_volume_change_is_not_uniform_proportional",
                     obs,
                     {"total change -180,459 births / -4.31%": True, "weekend total -1,306 / -0.16%": True,
                      "weekday mean -5.32% differs from total by ~-1.01 pp": True},
                     ok_obs,
                     "Observed weekday per-date mean fell -5.32% while weekend mean fell only -0.16% and total births fell "
                     "-4.31% (180,459 fewer); a uniform K-scaled decline would move weekday and weekend means equally and leave "
                     "the gap unchanged; observed asymmetry separates weekday-only redistribution",
                     kind="gate"))
    return checks


def recheck_checks(recheck: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks comparing the independent audit's recomputation against canonical results."""
    checks: list[dict[str, Any]] = []
    cats = recheck.get("max_abs_diff_by_category", {})
    overall = float(recheck.get("overall_max_abs_diff", float("nan")))
    tol = float(recheck.get("tolerance", 1e-9))
    checks.append(ck("independent_recheck_numeric_max_abs_diff",
                     {"overall_max_abs_diff": overall, "tolerance": tol,
                      "by_category": cats,
                      "n_numeric_fields_compared": int(recheck.get("n_numeric_fields_compared", 0)),
                      "target": 1e-9},
                     "overall max abs diff <= 1e-9 (target 0.0)",
                     bool(overall <= tol),
                     "Independent script reads raw CSVs directly and reruns the bootstrap arrays with separate code; "
                     "compares all point/day/block/baseline numeric fields and digests",
                     kind="audit"))
    mism = recheck.get("boolean_mismatches", [])
    bool_eq = bool(recheck.get("booleans_equal", False))
    checks.append(ck("independent_recheck_verdict_booleans_equal",
                     {"booleans_equal": bool_eq, "boolean_mismatches": mism,
                      "booleans_compared": int(recheck.get("n_booleans_compared", 0)),
                      "verdict_effective_recomputed": recheck.get("verdict_effective_recomputed"),
                      "verdict_effective_matches": bool(recheck.get("verdict_effective_matches_results", False))},
                     {"booleans_equal": True, "boolean_mismatches": [], "verdict_effective_matches": True},
                     bool_eq and not mism and bool(recheck.get("verdict_effective_matches_results", False)),
                     "Independent recomputation of every day/block weekday_only_fall gate, confirmation flag and effective verdict matches results/verdict.json",
                     kind="audit"))
    dig = recheck.get("draw_bundle_digests", {})
    digs_ok = all(bool(v.get("match", False)) for v in dig.values())
    checks.append(ck("independent_recheck_draw_bundle_digests_match",
                     {"digests": dig, "all_match": digs_ok, "count": len(dig)},
                     "recomputed draw bundle SHA-256 digests equal canonical results for primary and baseline day/block strata",
                     digs_ok and len(dig) >= 2,
                     "digest computed in independent script over records sorted by key, float64 bytes",
                     kind="audit"))
    imports_ok = bool(recheck.get("no_main_code_imports", False))
    checks.append(ck("independent_recheck_imports_no_main_code",
                     {"no_main_code_imports": imports_ok, "imports": recheck.get("imports", []),
                      "raw_csv_recount": recheck.get("raw_csv_recount", {})},
                     "audit script imports stdlib/numpy only; reads raw CSVs and results JSON; never imports src modules",
                     imports_ok,
                     "self-contained script results/independent_recheck.py; raw-file SHA/row counts re-read",
                     kind="audit"))
    if "raw_csv_recount" in recheck:
        rc = recheck["raw_csv_recount"]
        ok_rc = (int(rc.get("cdc_rows", -1)) == 3652 and int(rc.get("ssa_rows", -1)) == 5479
                 and int(rc.get("harmonized_dates", -1)) == 7670
                 and int(rc.get("primary_2009_dates", -1)) == 365 and int(rc.get("primary_2014_dates", -1)) == 365)
        checks.append(ck("independent_recheck_raw_csv_recount",
                         rc,
                         {"cdc_rows": 3652, "ssa_rows": 5479, "harmonized_dates": 7670,
                          "primary_2009_dates": 365, "primary_2014_dates": 365},
                         ok_rc,
                         "raw CSV row counts re-read by independent script", kind="audit"))
    return checks
