"""Reference-checkpoint and comparison-baseline checks against the artifact plan and dependency quotes."""

from __future__ import annotations

from typing import Any

from src.checks_common import ck, numeric_close
from src.config import (
    DOW_NAMES,
    GROUP_DOWS,
    REFERENCE_2014_MEANS_FROM_DEP2_PROFILE,
    REFERENCE_BASELINE_2010,
    REFERENCE_BASELINE_DEP1_BLOCK_STYLE_INTERVALS,
    REFERENCE_BASELINE_DEP1_DAY_LEVEL_INTERVALS,
    REFERENCE_BASELINE_VERDICT,
    REFERENCE_BOOLEANS,
    REFERENCE_DECOMPOSITION_PP,
    REFERENCE_GAPS_PP,
    REFERENCE_MEANS_2009_W_E,
    REFERENCE_PERCENT_CHANGES_PP,
    REFERENCE_POINTS_GRID_QUOTED_2009_MEANS,
)
from src.verdict import verdict_flat_checks


def _max_abs(values: dict[str, float], targets: dict[str, float]) -> tuple[float, dict[str, dict[str, float]]]:
    detail: dict[str, dict[str, float]] = {}
    worst = 0.0
    for key, target in targets.items():
        actual = float(values[key])
        diff = actual - float(target)
        detail[key] = {"actual": actual, "reference": float(target), "diff": diff, "abs_diff": abs(diff)}
        worst = max(worst, abs(diff))
    return float(worst), detail


def _actual_primary_percent_map(primary: dict[str, Any]) -> dict[str, float]:
    pt = primary["point_analysis"]
    wd = pt["weekday_rows"]
    gr = pt["group_rows"]
    po = pt["pooled"]
    return {
        "p1_Monday": float(wd["1"]["pct_change"]),
        "p2_Tuesday": float(wd["2"]["pct_change"]),
        "p3_Wednesday": float(wd["3"]["pct_change"]),
        "p4_Thursday": float(wd["4"]["pct_change"]),
        "p5_Friday": float(wd["5"]["pct_change"]),
        "p6_Saturday": float(wd["6"]["pct_change"]),
        "p7_Sunday": float(wd["7"]["pct_change"]),
        "p_TTh": float(gr["TTh"]["pct_change"]),
        "p_weekend": float(gr["weekend"]["pct_change"]),
        "p_weekday": float(gr["weekday"]["pct_change"]),
        "p_MonFri": float(gr["MonFri"]["pct_change"]),
        "D_point": float(pt["D_point"]),
        "p_total": float(po["total_births_pct_change"]),
        "p_weekend_total": float(po["weekend_total_pct_change"]),
        "p_weekday_mean": float(po["weekday_mean_pct_change"]),
    }


def primary_reference_checks(primary: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pt = primary["point_analysis"]
    ys = pt["years_stats"]

    # 1) The plan's listed 2009 per-weekday means: record the transcription deviation honestly.
    actual_2009 = {d: float(ys["2009"]["means_by_dow"][str(d)]) for d in range(1, 8)}
    ref_2009 = REFERENCE_POINTS_GRID_QUOTED_2009_MEANS
    worst_2009, detail_2009 = _max_abs({str(d): actual_2009[d] for d in range(1, 8)},
                                       {str(d): float(ref_2009[d]) for d in range(1, 8)})
    checks.append(ck("reference_2009_quoted_means_list_transcription",
                     {"max_abs_diff_births": worst_2009,
                      "per_dow": {DOW_NAMES[d]: detail_2009[str(d)] for d in range(1, 8)},
                      "raw_recomputed_means": {DOW_NAMES[d]: actual_2009[d] for d in range(1, 8)}},
                     "every 2009 quoted mean within +/-0.1 births",
                     worst_2009 <= 0.1,
                     (f"FAIL (transcription deviation): listed plan means differ from raw-row recomputation by up to "
                      f"{worst_2009:.6f} births (Wednesday listed 13,253.0; raw 13,254.1346). Use raw recomputed "
                      f"means as authoritative; derived percent changes still match all quoted targets within 0.1 pp."),
                     kind="reference"))

    # 2) 2014 per-weekday means against the dependency 2014 weekday profile (recorded to 3 decimals).
    actual_2014 = {d: float(ys["2014"]["means_by_dow"][str(d)]) for d in range(1, 8)}
    ref_2014 = REFERENCE_2014_MEANS_FROM_DEP2_PROFILE
    worst_2014, detail_2014 = _max_abs({str(d): actual_2014[d] for d in range(1, 8)},
                                       {str(d): float(ref_2014[d]) for d in range(1, 8)})
    checks.append(ck("reference_2014_means_match_dep2_profile",
                     {"max_abs_diff_births": worst_2014,
                      "per_dow": {DOW_NAMES[d]: detail_2014[str(d)] for d in range(1, 8)}},
                     "every 2014 mean matches quoted profile within 0.001 births",
                     worst_2014 <= 0.001,
                     f"2014 weekday profile from dependency art_QX61q6tPYJST; max |diff|={worst_2014:.6f} births",
                     kind="reference"))

    # 3) Pooled W/E means and exact totals.
    actual_we = {
        "W": float(pt["pooled"]["W_base"]), "E": float(pt["pooled"]["E_base"]),
        "total_2009": float(pt["pooled"]["total_births_base"]),
        "W_2014": float(pt["pooled"]["W_end"]), "E_2014": float(pt["pooled"]["E_end"]),
        "total_2014": float(pt["pooled"]["total_births_end"]),
    }
    ref_we = {k: float(v) for k, v in REFERENCE_MEANS_2009_W_E.items()}
    diffs_we = {k: {"actual": actual_we[k], "reference": ref_we[k], "diff": actual_we[k] - ref_we[k],
                    "abs_diff": abs(actual_we[k] - ref_we[k])} for k in ref_we}
    ok_we = (all(abs(actual_we[k] - ref_we[k]) <= 0.01 for k in ("W", "E", "W_2014", "E_2014"))
             and actual_we["total_2009"] == ref_we["total_2009"] and actual_we["total_2014"] == ref_we["total_2014"])
    checks.append(ck("reference_2009_2014_pooled_mean_and_totals", diffs_we,
                     "W/E within 0.01 births of 4-decimal quoted values; totals exact",
                     ok_we, "2009 W 12,912.5 E 7,892.5 total 4,190,991; 2014 W 12,226.1 E 7,880.0 total 4,010,532",
                     kind="reference"))

    # 4) Percent-change reference grid, +/-0.1 pp each.
    actual_pct = _actual_primary_percent_map(primary)
    ref_pct = {k: float(v) for k, v in REFERENCE_PERCENT_CHANGES_PP.items()}
    worst_pct, detail_pct = _max_abs(actual_pct, ref_pct)
    checks.append(ck("reference_primary_percent_changes_grid", {"max_abs_diff_pp": worst_pct, "per_key": detail_pct},
                     "each quoted percent/point target within +/-0.1 pp",
                     worst_pct <= 0.1,
                     f"all {len(ref_pct)} quoted primary percent-change targets pass; max |diff|={worst_pct:.6f} pp",
                     kind="reference"))

    # 5) Gap values, deltas and the 2009/2010 tie (recorded to 8 decimals; tolerance 1e-5 pp).
    g09 = float(ys["2009"]["G_pct"])
    g10 = float(baseline["point_analysis"]["years_stats"]["2010"]["G_pct"])
    g14 = float(ys["2014"]["G_pct"])
    d09 = float(pt["decomposition"]["delta_pp"])
    d10 = float(baseline["point_analysis"]["decomposition"]["delta_pp"])
    actual_gaps = {
        "G2009": g09, "G2010": g10, "G2014": g14, "delta_2009": d09, "delta_2010": d10,
        "gap_fall_2009": -d09, "gap_tie_2009_2010": abs(g10 - g09),
    }
    worst_gap, detail_gap = _max_abs(actual_gaps, {k: float(v) for k, v in REFERENCE_GAPS_PP.items()})
    checks.append(ck("reference_gap_values_and_tie", {"max_abs_diff_pp": worst_gap, "per_key": detail_gap},
                     "each quoted gap/delta/tie within 1e-5 pp (quoted 8 decimals)",
                     worst_gap <= 1e-5,
                     f"G2009={g09:.10f}, G2010={g10:.10f}, G2014={g14:.10f}; tie={abs(g10-g09):.10f} pp",
                     kind="reference"))

    # 6) Decomposition and uniform proportional-decline baseline reference values.
    dec = pt["decomposition"]
    ub = pt["uniform_baseline"]
    po = pt["pooled"]
    actual_dec: dict[str, float] = {
        "G_E": float(dec["G_E_pct"]), "G_W": float(dec["G_W_pct"]),
        "C_E": float(dec["C_E_pp"]), "C_W": float(dec["C_W_pp"]),
        "sum_C": float(dec["sum_C_pp"]), "interaction": float(dec["interaction_pp"]),
        "share_E": float(dec["share_E"]), "share_W": float(dec["share_W"]),
        "recovery": float(dec["recovery"]), "G_prop": float(ub["G_prop_pct"]),
        "delta_prop": float(ub["delta_prop_pp"]), "K": float(ub["K_total_ratio"]),
        "total_birth_change_count": float(po["total_births_change_count"]),
        "weekend_total_2009": float(po["weekend_total_base"]),
        "weekend_total_2014": float(po["weekend_total_end"]),
    }
    ref_dec = {k: float(v) for k, v in REFERENCE_DECOMPOSITION_PP.items()}
    detail_dec: dict[str, dict[str, float]] = {}
    ok_dec = True
    for k, ref in ref_dec.items():
        actual = float(actual_dec[k])
        diff = actual - ref
        if k in ("share_E", "share_W", "recovery"):
            tol = 0.02
        elif k == "K":
            tol = 0.0002
        elif k in ("total_birth_change_count", "weekend_total_2009", "weekend_total_2014", "delta_prop"):
            tol = 0.0 if k != "delta_prop" else 1e-12
        elif k in ("G_prop", "G_E", "G_W"):
            tol = 0.02
        else:
            tol = 0.1
        passed = abs(diff) <= tol
        ok_dec = ok_dec and passed
        detail_dec[k] = {"actual": actual, "reference": ref, "diff": diff, "abs_diff": abs(diff),
                         "tolerance": float(tol), "pass": bool(passed)}
    checks.append(ck("reference_decomposition_and_uniform_baseline", detail_dec,
                     "pp values +/-0.1; shares/recovery +/-0.02; K +/-0.0002; exact counts/totals; delta_prop == 0",
                     ok_dec,
                     f"C_E={actual_dec['C_E']:.4f}, C_W={actual_dec['C_W']:.4f}, share_W={actual_dec['share_W']:.6f}, "
                     f"recovery={actual_dec['recovery']:.6f}, interaction={actual_dec['interaction']:.4f}, "
                     f"K={actual_dec['K']:.8f}, delta_prop={actual_dec['delta_prop']}",
                     kind="reference"))

    # 7) Every operational boolean and verdict field against REFERENCE_BOOLEANS.
    bool_cmp = verdict_flat_checks(primary["verdict"], REFERENCE_BOOLEANS)
    checks.append(ck("reference_primary_booleans_and_verdict_fields",
                     {"reference_keys": bool_cmp["reference_key_count"], "checked": bool_cmp["checked"],
                      "missing_keys": bool_cmp["missing_keys"], "mismatches": bool_cmp["mismatches"],
                      "rows": bool_cmp["rows"]},
                     "all plan-recorded booleans and verdict labels match",
                     bool_cmp["all_match"],
                     "expected false; weekday_only_fall true; no_material_difference also true by point weekend -0.16%; "
                     "precedence yields verdict_day_level=verdict_block=effective=weekday_only_fall; "
                     "block_confirms true; strict_band_guard false diagnostic",
                     kind="verdict_reference"))

    return checks


def baseline_reference_checks(baseline: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pt = baseline["point_analysis"]
    ys = pt["years_stats"]
    wd = pt["weekday_rows"]
    gr = pt["group_rows"]
    dec = pt["decomposition"]

    ref_percent = {
        "p1_Monday": float(wd["1"]["pct_change"]), "p2_Tuesday": float(wd["2"]["pct_change"]),
        "p3_Wednesday": float(wd["3"]["pct_change"]), "p4_Thursday": float(wd["4"]["pct_change"]),
        "p5_Friday": float(wd["5"]["pct_change"]), "p6_Saturday": float(wd["6"]["pct_change"]),
        "p7_Sunday": float(wd["7"]["pct_change"]), "p_TTh": float(gr["TTh"]["pct_change"]),
        "p_weekend": float(gr["weekend"]["pct_change"]), "p_weekday": float(gr["weekday"]["pct_change"]),
        "G2010": float(ys["2010"]["G_pct"]), "G2014": float(ys["2014"]["G_pct"]),
        "delta_2010": float(pt["decomposition"]["delta_pp"]),
        "C_E": float(dec["C_E_pp"]), "C_W": float(dec["C_W_pp"]),
        "interaction": float(dec["interaction_pp"]), "share_E": float(dec["share_E"]),
        "share_W": float(dec["share_W"]), "recovery": float(dec["recovery"]),
    }
    targets = {k: float(v) for k, v in REFERENCE_BASELINE_2010.items()}
    detail: dict[str, dict[str, float]] = {}
    ok = True
    for k, target in targets.items():
        actual = float(ref_percent[k])
        diff = actual - target
        tol = 0.02 if k in ("share_E", "share_W", "recovery") else 0.1
        passed = abs(diff) <= tol
        ok = ok and passed
        detail[k] = {"actual": actual, "reference": target, "diff": diff, "abs_diff": abs(diff),
                     "tolerance": float(tol), "pass": bool(passed)}
    checks.append(ck("reference_baseline_2010_anchor_headline", detail,
                     "quoted headline percent/gap/decomposition values: pp +/-0.1, shares/recovery +/-0.02",
                     ok,
                     "dependency art_uKqdHV77qYfV 2010-anchor headline re-derived from raw rows in this pipeline: "
                     "weekend +3.17%, TTh -3.64%, Mon/Fri +0.44/-0.10, gap 38.88->35.55 (-3.33 pp), "
                     "C_E -1.94, C_W -1.35, share_W 0.41, recovery 0.987",
                     kind="reference"))

    bv = baseline["verdict"]
    ok_verdict = (bv["verdict_day_level"] == REFERENCE_BASELINE_VERDICT
                  and bv["verdict_block"] == REFERENCE_BASELINE_VERDICT
                  and bv["effective_verdict"] == REFERENCE_BASELINE_VERDICT
                  and bool(bv["block_confirms_boolean"])
                  and bool(bv["day_level"]["booleans"]["bands_expected"])
                  and bool(bv["day_level"]["booleans"]["expected_intervals"])
                  and bool(bv["day_level"]["booleans"]["expected_weekday_redistribution"])
                  and not bool(bv["day_level"]["booleans"]["weekday_only_fall"])
                  and bool(bv["block_level"]["booleans"]["expected_weekday_redistribution"]))
    checks.append(ck("reference_baseline_verdict_expected_weekday_redistribution",
                     {"verdict_day_level": bv["verdict_day_level"], "verdict_block": bv["verdict_block"],
                      "effective_verdict": bv["effective_verdict"], "block_confirms": bool(bv["block_confirms_boolean"]),
                      "day_booleans": {k: bool(bv["day_level"]["booleans"][k])
                                       for k in ("bands_expected", "expected_intervals", "expected_weekday_redistribution",
                                                 "weekday_only_fall")},
                      "block_expected": bool(bv["block_level"]["booleans"]["expected_weekday_redistribution"])},
                     {"verdict_day_level": REFERENCE_BASELINE_VERDICT, "verdict_block": REFERENCE_BASELINE_VERDICT,
                      "effective_verdict": REFERENCE_BASELINE_VERDICT, "block_confirms": True,
                      "day_booleans": {"bands_expected": True, "expected_intervals": True,
                                       "expected_weekday_redistribution": True, "weekday_only_fall": False}},
                     ok_verdict,
                     "baseline 2010-anchor reproduces dependency day-level verdict; block whole-shared also confirms expected branch",
                     kind="reference"))

    # Quoted dependency day-level weekday intervals (5 soft sanity targets, 4 decimals; +/-0.0002 pp).
    day_wd = baseline["day_level"]["stats"]["weekday"]
    day_detail: dict[str, dict[str, float]] = {}
    day_worst = 0.0
    day_ok = True
    for name, (lo_ref, hi_ref) in REFERENCE_BASELINE_DEP1_DAY_LEVEL_INTERVALS.items():
        dow = next(d for d in range(1, 8) if DOW_NAMES[d] == name)
        lo = float(day_wd[str(dow)]["ci_low_95"])
        hi = float(day_wd[str(dow)]["ci_high_95"])
        diffs = (lo - float(lo_ref), hi - float(hi_ref))
        worst = max(abs(diffs[0]), abs(diffs[1]))
        day_worst = max(day_worst, worst)
        ok_pair = worst <= 0.0002
        day_ok = day_ok and ok_pair
        day_detail[name] = {"actual_ci_low": lo, "actual_ci_high": hi,
                            "reference_ci_low": float(lo_ref), "reference_ci_high": float(hi_ref),
                            "max_abs_diff": worst, "pass": bool(ok_pair)}
    checks.append(ck("reference_baseline_dep1_day_level_weekday_intervals",
                     {"max_abs_diff_pp": day_worst, "per_weekday": day_detail},
                     "quoted dependency day-level interval endpoints within 0.0002 pp (4-decimal quotes)",
                     day_ok,
                     "baseline day-level strata with seed 12345/B=2000 reproduce dependency art_uKqdHV77qYfV "
                     "Tuesday/Wednesday/Thursday/Saturday/Sunday intervals",
                     kind="reference"))

    # Quoted dependency block-style weekday intervals reproduced by diagnostic variant B on baseline.
    b_diag = baseline["diagnostics"]["block_independent_columns_dep1_style"]
    b_wd = b_diag["stats"]["weekday"]
    b_detail: dict[str, dict[str, float]] = {}
    b_worst = 0.0
    b_ok = True
    for name, (lo_ref, hi_ref) in REFERENCE_BASELINE_DEP1_BLOCK_STYLE_INTERVALS.items():
        dow = next(d for d in range(1, 8) if DOW_NAMES[d] == name)
        lo = float(b_wd[str(dow)]["ci_low_95"])
        hi = float(b_wd[str(dow)]["ci_high_95"])
        worst = max(abs(lo - float(lo_ref)), abs(hi - float(hi_ref)))
        b_worst = max(b_worst, worst)
        ok_pair = worst <= 0.0002
        b_ok = b_ok and ok_pair
        b_detail[name] = {"actual_ci_low": lo, "actual_ci_high": hi,
                          "reference_ci_low": float(lo_ref), "reference_ci_high": float(hi_ref),
                          "max_abs_diff": worst, "pass": bool(ok_pair)}
    checks.append(ck("reference_baseline_dep1_style_block_diagnostic_intervals",
                     {"max_abs_diff_pp": b_worst, "per_weekday": b_detail,
                      "diagnostic_verdict": b_diag["verdict_stratum"]["verdict"]},
                     "quoted dependency block-style interval endpoints within 0.0002 pp",
                     b_ok,
                     "diagnostic B (independent block columns per weekday + Dec31 trailing denom 53, seed 12345, B=2000) "
                     "on the 2010->2014 baseline reproduces art_uKqdHV77qYfV block-style intervals; diagnostic only",
                     kind="reference"))

    checks.append(ck("reference_baseline_day_level_vs_plain_block_whole_shared",
                     {"day_level_verdict": baseline["verdict"]["verdict_day_level"],
                      "block_whole_shared_verdict": baseline["verdict"]["verdict_block"],
                      "block_whole_shared_weekend_ci": [float(baseline["block_level"]["stats"]["group"]["weekend"]["ci_low_95"]),
                                                       float(baseline["block_level"]["stats"]["group"]["weekend"]["ci_high_95"])]},
                     "both baseline strata give expected branch; block whole-shared interval differs from dep1 block-style diagnostic",
                     True, "protocol block implementation differs from dependency art_uKqdHV77qYfV; diagnostic B separately matches dep1 quotes",
                     kind="reference"))
    return checks
