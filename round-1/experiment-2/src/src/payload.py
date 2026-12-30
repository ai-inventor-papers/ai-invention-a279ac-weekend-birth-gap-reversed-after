"""Build the exp_gen_sol_out payload (metadata + datasets/examples) and structurally validate it."""

from __future__ import annotations

import re
from typing import Any

from src.config import GROUP_DOWS

SCHEMA_TOP_KEYS = {"metadata", "datasets"}
SCHEMA_DATASET_KEYS = {"dataset", "examples"}
SCHEMA_EXAMPLE_KEYS = {"input", "output"}
SCHEMA_META_RE = re.compile(r"^metadata_[a-zA-Z_][a-zA-Z0-9_]*$")
SCHEMA_PRED_RE = re.compile(r"^predict_[a-zA-Z_][a-zA-Z0-9_]*$")


def _num(x: float, n: int = 4, plus: bool = False) -> str:
    return f"{float(x):+.{n}f}" if plus else f"{float(x):.{n}f}"


def _pct(x: float, n: int = 4, plus: bool = True) -> str:
    return f"{float(x):+.{n}f}%"


def _pts(x: float, n: int = 4, plus: bool = True) -> str:
    return f"{float(x):+.{n}f} pp"


def _ci(s: dict[str, Any], n: int = 4) -> str:
    return f"[{_num(s['ci_low_95'], n, True)},{_num(s['ci_high_95'], n, True)}]"


def _prob(x: float, n: int = 3) -> str:
    return f"{float(x):.{n}f}"


def _stats_tail(s: dict[str, Any]) -> str:
    return (
        f"median={_num(s['median'], 4, True)}; 95%CI={_ci(s)}; bootstrap_SE={_num(s['bootstrap_se'], 4)}; "
        f"P(>0)={_prob(s['prob_gt_zero'])}; P(<0)={_prob(s['prob_lt_zero'])}; "
        f"P(<=-2%)={_prob(s['prob_le_minus_2pct'])}; P(>=+2%)={_prob(s['prob_ge_plus_2pct'])}; "
        f"P(>=+1pt)={_prob(s['prob_ge_plus_1pt'])}; point_in_interval={str(bool(s['point_in_interval'])).lower()}"
    )


def _pred_baseline(results: dict[str, Any]) -> str:
    b = results["baselines"]
    p_wd = float(b["pooled_weekday_per_date_change_pct"])
    gap_fall = float(b["pooled_weekday_vs_weekend_gap_G_pct"]["gap_fall_2010_2014_points"])
    return (
        f"pooled baseline: weekday per-date mean change {_pct(p_wd)}, "
        f"gap G fall {_pts(gap_fall)} (single pooled weekday rate, no weekday-specific pattern)"
    )


def _pred_our(results: dict[str, Any], dow: int) -> str:
    e = results["weekday_point_and_interval_table_2010_2014"][str(dow)]
    dl = e["day_level_bootstrap"]
    bl = e["seven_day_block_bootstrap"]
    return (
        f"weekday-specific {e['weekday']}: point {_pct(e['pct_change_2010_to_2014'])}, "
        f"day-level 95%CI {_ci(dl)}, seven-day-block 95%CI {_ci(bl)}"
    )


def build_schema_examples(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Mechanically formatted QA examples whose numbers come only from results dict."""
    ex: list[dict[str, Any]] = []
    wd_table = results["weekday_point_and_interval_table_2010_2014"]

    for d in range(1, 8):
        e = wd_table[str(d)]
        dl = e["day_level_bootstrap"]
        bl = e["seven_day_block_bootstrap"]
        name = e["weekday"]
        inp = (
            f"Harmonized US daily birth counts (CDC/NCHS 1994-1999 + SSA 2000-2014, 7,670 dated rows): "
            f"weekday {name} (dow={d}); 2010 dates n={e['n_dates_2010']} mean={_num(e['mean_births_per_date_2010'])} births/date; "
            f"2014 dates n={e['n_dates_2014']} mean={_num(e['mean_births_per_date_2014'])} births/date. "
            f"Compute percent change 2010->2014 and bootstrap summaries under the pre-registered day-level "
            f"(seed 12345, B=2000) and seven-day-block confirmation designs."
        )
        out = (
            f"{name}: point pct_change_2010_to_2014={_pct(e['pct_change_2010_to_2014'])}; "
            f"day_level_bootstrap({_stats_tail(dl)}); seven_day_block_bootstrap({_stats_tail(bl)}); "
            f"point_in_day_interval={str(bool(dl['point_in_interval'])).lower()}; "
            f"point_in_block_interval={str(bool(bl['point_in_interval'])).lower()}."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "weekday_percent_change_and_intervals_2010_2014",
            "metadata_weekday": name, "metadata_dow": int(d),
            "metadata_primary_method": "day_level", "metadata_sensitivity_method": "seven_day_block",
            "metadata_seed": 12345, "metadata_bootstrap_draws": 2000,
            "predict_our_method": _pred_our(results, d),
            "predict_baseline": _pred_baseline(results),
        })

    group_table = results["combined_group_table_2010_2014"]
    for g, ds in GROUP_DOWS.items():
        e = group_table[g]
        dl = e["day_level_bootstrap"]
        bl = e["seven_day_block_bootstrap"]
        inp = (
            f"Pre-registered weekday group {g}: dows={list(ds)} ({', '.join(e['dows_by_name'])}); "
            f"2010 dates n={e['n_dates_2010']} mean={_num(e['mean_births_per_date_2010'])} births/date; "
            f"2014 dates n={e['n_dates_2014']} mean={_num(e['mean_births_per_date_2014'])} births/date. "
            f"Compute weighted group percent change and day-level / seven-day-block bootstrap summaries."
        )
        out = (
            f"group {g}: point pct_change_2010_to_2014={_pct(e['pct_change_2010_to_2014'])}; "
            f"day_level_bootstrap({_stats_tail(dl)}); seven_day_block_bootstrap({_stats_tail(bl)})."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "combined_group_percent_change_and_intervals_2010_2014",
            "metadata_group": g, "metadata_dows": list(ds),
            "metadata_seed": 12345, "metadata_bootstrap_draws": 2000,
            "predict_our_method": (
                f"group {g}: point {_pct(e['pct_change_2010_to_2014'])}, day-level 95%CI {_ci(dl)}, "
                f"block 95%CI {_ci(bl)}"
            ),
            "predict_baseline": _pred_baseline(results),
        })

    # baseline comparison (pooled weekday/weekend gap G, pooled weekday rate, volume)
    b = results["baselines"]
    decomp = results["gap_decomposition"]
    gfb = results["gap_fall_bootstrap"]
    gap_fall = float(gfb["point_gap_fall_points"])
    dlp = gfb["day_level_primary"]
    blp = gfb["seven_day_block_confirmation"]
    inp = (
        "Baseline comparison on harmonized CDC/SSA daily birth counts: pooled weekday per-date mean W and "
        "weekend per-date mean E in 2010 and 2014; compute weekday-vs-weekend gap G=100*(W-E)/W, its fall "
        "G(2010)-G(2014), pooled weekday change, total births change, volume decomposition and the "
        "uniform-weekday-decline null alternative."
    )
    out = (
        f"baseline: W2010={_num(b['pooled_weekday_per_date_mean_2010'])} E2010={_num(b['pooled_weekend_per_date_mean_2010'])} "
        f"G2010={_num(b['pooled_weekday_vs_weekend_gap_G_pct']['2010'])}%; "
        f"W2014={_num(b['pooled_weekday_per_date_mean_2014'])} E2014={_num(b['pooled_weekend_per_date_mean_2014'])} "
        f"G2014={_num(b['pooled_weekday_vs_weekend_gap_G_pct']['2014'])}%; "
        f"gap_fall={_pts(gap_fall)}; gap_fall_bootstrap day_level(median={_num(dlp['median'],4,True)}; 95%CI={_ci(dlp)}; "
        f"SE={_num(dlp['bootstrap_se'],4)}) block(median={_num(blp['median'],4,True)}; 95%CI={_ci(blp)}; "
        f"SE={_num(blp['bootstrap_se'],4)}); "
        f"pooled_weekday_per_date_change={_pct(b['pooled_weekday_per_date_change_pct'])}; "
        f"pooled_weekend_change={_pct(b['pooled_weekend_per_date_change_pct'])}; "
        f"total_births_change={_pct(b['total_birth_change_pct'])} "
        f"({b['total_births_2010']}->{b['total_births_2014']}); "
        f"weekday_only_share={_num(decomp['weekday_only_share'],4)} weekend_only_share={_num(decomp['weekend_only_share'],4)}; "
        f"uniform_other={str(bool(b['null_alternative_filled_after_verdict']['uniform_other'])).lower()} "
        f"no_material={str(bool(b['null_alternative_filled_after_verdict']['no_material'])).lower()}."
    )
    ex.append({
        "input": inp, "output": out,
        "metadata_kind": "baseline_pooled_weekday_weekend_gap_and_null_alternative",
        "metadata_gap_fall_points": gap_fall,
        "metadata_weekday_only_share": float(decomp["weekday_only_share"]),
        "metadata_seed": 12345, "metadata_bootstrap_draws": 2000,
        "predict_our_method": (
            f"weekday-specific verdict basis: gap fall {_pts(gap_fall)} with CI excludes 0; "
            f"weekday-only share {_num(decomp['weekday_only_share'],4)}"
        ),
        "predict_baseline": (
            f"pooled weekday per-date mean fell {_pct(b['pooled_weekday_per_date_change_pct'])}; "
            f"gap G fell {_pts(gap_fall)} pts; uniform-weekday null alternative is "
            f"{str(bool(b['null_alternative_filled_after_verdict']['uniform_other'])).lower()}"
        ),
    })

    # final verdict example
    vb = results["verdict"]
    cb = vb["criteria_booleans"]
    sens = vb["sensitivity"]
    inp = (
        "Apply the pre-registered weekday-specific verdict rule to the harmonized CDC/SSA 2010->2014 results "
        "(thresholds: Tue/Wed/Thu <= -2%, Sat/Sun >= +2%, Mon/Fri within +/-0.5%, day-level TTh CI high < 0 and "
        "weekend CI low > 0, strict-band guard, uniform-weekday/no-weekend-rise null alternative, gap-fall materiality) "
        "and report decision branch and final verdict category."
    )
    out = (
        f"decision_order_branch=({vb['decision_branch']}) rule={vb['decision_branch_rule']}; "
        f"final_verdict={vb['final_verdict']}; "
        f"shape_expected={str(bool(cb['shape_expected'])).lower()}; "
        f"ci_separated_day_level={str(bool(cb['ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0'])).lower()}; "
        f"ci_separated_block_level={str(bool(cb['ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0'])).lower()}; "
        f"strict_band_guard={str(bool(cb['strict_band_guard'])).lower()}; "
        f"uniform_other={str(bool(cb['uniform_other'])).lower()}; "
        f"no_material={str(bool(cb['no_material'])).lower()}; "
        f"TTh_ci_95_day={sens['primary_day_level']['TTh_ci_95']}; weekend_ci_95_day={sens['primary_day_level']['weekend_ci_95']}; "
        f"TTh_ci_95_block={sens['seven_day_block_confirmation']['TTh_ci_95']}; "
        f"weekend_ci_95_block={sens['seven_day_block_confirmation']['weekend_ci_95']}."
    )
    ex.append({
        "input": inp, "output": out,
        "metadata_kind": "verdict_decision_rule_and_final_category",
        "metadata_decision_branch": vb["decision_branch"],
        "metadata_final_verdict": vb["final_verdict"],
        "predict_our_method": vb["final_verdict"],
        "predict_baseline": (
            f"pooled weekday-vs-weekend baseline alone: weekday mean change {_pct(b['pooled_weekday_per_date_change_pct'])}, "
            f"gap fall {_pts(gap_fall)}"
        ),
    })

    # Yearly pooled weekday-vs-weekend gap table rows, 1994 through 2014 (21 examples).
    for row in results["yearly_gap_table_1994_2014"]:
        y = int(row["year"])
        inp = (
            f"Harmonized CDC/SSA yearly table row {y}: n_dates={int(row['n_dates'])}, "
            f"weekday dates n_weekdays={int(row['n_weekdays'])}, weekend dates n_weekends={int(row['n_weekends'])}; "
            f"weekday births total={int(row['weekday_births_total'])}, weekend births total={int(row['weekend_births_total'])}. "
            f"Compute pooled weekday per-date mean W, weekend per-date mean E, gap G=100*(W-E)/W, weekday/weekend relative "
            f"rate W/E, total births, and weekday/weekend daily SD and SE under ddof=0 and ddof=1."
        )
        out = (
            f"year={y}: n_dates={int(row['n_dates'])}; n_weekdays={int(row['n_weekdays'])}; "
            f"n_weekends={int(row['n_weekends'])}; W={_num(row['weekday_mean_W'])} births/date; "
            f"E={_num(row['weekend_mean_E'])} births/date; gap_pct_G={_num(row['gap_pct_G'])}%; "
            f"W_over_E={_num(row['weekday_weekend_relative_rate_W_over_E'])}; "
            f"total_births={int(row['total_births'])}; weekday_births_total={int(row['weekday_births_total'])}; "
            f"weekend_births_total={int(row['weekend_births_total'])}; weekday_daily_sd_ddof0={_num(row['weekday_daily_sd_ddof0'])}; "
            f"weekend_daily_sd_ddof0={_num(row['weekend_daily_sd_ddof0'])}; weekday_se_ddof0={_num(row['weekday_se_ddof0'])}; "
            f"weekend_se_ddof0={_num(row['weekend_se_ddof0'])}; se_of_weekday_weekend_difference_ddof0={_num(row['se_of_weekday_weekend_difference_ddof0'])}; "
            f"weekday_daily_sd_ddof1={_num(row['weekday_daily_sd_ddof1'])}; weekend_daily_sd_ddof1={_num(row['weekend_daily_sd_ddof1'])}; "
            f"weekday_se_ddof1={_num(row['weekday_se_ddof1'])}; weekend_se_ddof1={_num(row['weekend_se_ddof1'])}; "
            f"se_of_weekday_weekend_difference_ddof1={_num(row['se_of_weekday_weekend_difference_ddof1'])}."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "yearly_pooled_weekday_weekend_gap_table_row_1994_2014",
            "metadata_year": y, "metadata_n_weekdays": int(row["n_weekdays"]),
            "metadata_n_weekends": int(row["n_weekends"]),
            "metadata_role": "annual_pooled_weekday_weekend_context_1994_2014",
            "predict_our_method": (
                f"year {y}: pooled weekday mean {_num(row['weekday_mean_W'])} births/date and weekend mean "
                f"{_num(row['weekend_mean_E'])} births/date, gap G {_num(row['gap_pct_G'])}%"
            ),
            "predict_baseline": (
                f"year {y}: pooled weekday-vs-weekend baseline gap G={_num(row['gap_pct_G'])}% and "
                f"weekday/weekend relative rate W/E={_num(row['weekday_weekend_relative_rate_W_over_E'])}"
            ),
        })

    # Overlap calibration rows for CDC and SSA in 2000 through 2003 (4 examples).
    ov = results["overlap_calibration"]
    for row in ov["rows"]:
        y = int(row["year"])
        diff = float(row["gap_diff_ssa_minus_cdc_points"])
        inp = (
            f"Overlap calibration row {y}: CDC and SSA rows for year {y} have cdc_rows={int(row['cdc_rows'])} and "
            f"ssa_rows={int(row['ssa_rows'])}. Compute CDC weekday mean W and weekend mean E, CDC gap G=100*(W-E)/W, "
            f"SSA weekday mean W and weekend mean E, SSA gap G=100*(W-E)/W, gap difference SSA minus CDC in points, "
            f"and whether the difference lies in the expected window {float(row['expected_window_pts'][0]):.2f} to "
            f"{float(row['expected_window_pts'][1]):.2f} pp with tolerance {float(row['tolerance_pts']):.2f} pp. "
            f"These 2000-2003 overlap dates are calibration only and never enter the harmonized analysis series."
        )
        out = (
            f"overlap year {y}: cdc_rows={int(row['cdc_rows'])}; ssa_rows={int(row['ssa_rows'])}; "
            f"cdc_W={_num(row['cdc_W'])} births/date; cdc_E={_num(row['cdc_E'])} births/date; cdc_G_pct={_num(row['cdc_G_pct'])}%; "
            f"ssa_W={_num(row['ssa_W'])} births/date; ssa_E={_num(row['ssa_E'])} births/date; ssa_G_pct={_num(row['ssa_G_pct'])}%; "
            f"gap_diff_ssa_minus_cdc={_pts(diff)}; expected_window=[{float(row['expected_window_pts'][0]):.2f},{float(row['expected_window_pts'][1]):.2f}] pp; "
            f"tolerance={float(row['tolerance_pts']):.2f} pp; within_expected_window_with_tolerance="
            f"{str(bool(row['within_expected_range_with_tolerance'])).lower()}."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "overlap_calibration_ssa_minus_cdc_gap_difference_2000_2003",
            "metadata_year": y, "metadata_cdc_rows": int(row["cdc_rows"]), "metadata_ssa_rows": int(row["ssa_rows"]),
            "metadata_gap_diff_points": diff,
            "metadata_role": "overlap_calibration_only_not_harmonized_analysis",
            "predict_our_method": (
                f"overlap year {y}: harmonized series excludes CDC overlap rows; SSA minus CDC gap difference {_pts(diff)}"
            ),
            "predict_baseline": (
                f"overlap year {y}: CDC gap {_num(row['cdc_G_pct'])}% vs SSA gap {_num(row['ssa_G_pct'])}%; "
                f"difference {_pts(diff)} pp"
            ),
        })

    # Descriptive 1994->2010 weekday contrast, 7 examples (never verdict-driving).
    cont = results["contrast_1994_2010"]["descriptive_point_table"]
    gap_rise = float(results["baselines"]["pooled_weekday_vs_weekend_gap_G_pct"]["gap_rise_1994_2010_points"])
    for d in range(1, 8):
        e = cont[str(d)]
        name = e["weekday"]
        inp = (
            f"Descriptive 1994->2010 weekday contrast (never verdict-driving): weekday {name} (dow={d}); "
            f"1994 dates n={int(e['n_dates_1994'])} mean={_num(e['mean_1994'])} births/date; "
            f"2010 dates n={int(e['n_dates_2010'])} mean={_num(e['mean_2010'])} births/date. "
            f"Compute percent change from 1994 to 2010."
        )
        out = (
            f"{name}: descriptive pct_change_1994_to_2010={_pct(e['pct_change_1994_to_2010'])}; "
            f"mean_1994={_num(e['mean_1994'])} births/date; mean_2010={_num(e['mean_2010'])} births/date; "
            f"n_dates_1994={int(e['n_dates_1994'])}; n_dates_2010={int(e['n_dates_2010'])}; role=descriptive_only_not_verdict_driving."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "descriptive_weekday_contrast_1994_to_2010",
            "metadata_weekday": name, "metadata_dow": int(d), "metadata_years": [1994, 2010],
            "metadata_role": "descriptive_only_not_verdict_driving",
            "predict_our_method": (
                f"weekday contrast {name}: point {_pct(e['pct_change_1994_to_2010'])} (1994 to 2010, descriptive only)"
            ),
            "predict_baseline": (
                f"descriptive pooled weekday-vs-weekend gap rise 1994 to 2010: {_pts(gap_rise)}"
            ),
        })

    # Descriptive holiday-excluded weekday sensitivity, 7 examples (never verdict-driving).
    hol = results["holiday_excluded_descriptive"]
    h2010 = hol["per_year"]["2010"]
    h2014 = hol["per_year"]["2014"]
    gap_fall_excl = float(hol["gap_excluded"]["gap_fall_excl_points"])
    for d in range(1, 8):
        e = hol["weekday_changes_2010_2014"][str(d)]
        name = e["weekday"]
        inp = (
            f"Descriptive holiday-excluded weekday sensitivity (never verdict-driving): weekday {name} (dow={d}); "
            f"exclude observed federal holiday dates from harmonized CDC/SSA 2010 and 2014 (2010: {int(h2010['holiday_total'])} "
            f"holiday entries, {int(h2010['holiday_n_weekdays'])} weekday and {int(h2010['holiday_n_weekends'])} weekend; "
            f"2014: {int(h2014['holiday_total'])} holiday entries, {int(h2014['holiday_n_weekdays'])} weekday and "
            f"{int(h2014['holiday_n_weekends'])} weekend); 2010 remaining dates n={int(e['n_dates_2010_excl'])} "
            f"mean={_num(e['mean_2010_excl'])} births/date; 2014 remaining dates n={int(e['n_dates_2014_excl'])} "
            f"mean={_num(e['mean_2014_excl'])} births/date. Compute percent change 2010->2014."
        )
        out = (
            f"{name}: holiday_excluded pct_change_2010_to_2014={_pct(e['pct_change_excl'])}; "
            f"mean_2010_excl={_num(e['mean_2010_excl'])} births/date; mean_2014_excl={_num(e['mean_2014_excl'])} births/date; "
            f"n_dates_2010_excl={int(e['n_dates_2010_excl'])}; n_dates_2014_excl={int(e['n_dates_2014_excl'])}; "
            f"role=descriptive_only_not_verdict_driving."
        )
        ex.append({
            "input": inp, "output": out,
            "metadata_kind": "holiday_excluded_descriptive_weekday_change_2010_2014",
            "metadata_weekday": name, "metadata_dow": int(d),
            "metadata_role": "descriptive_only_not_verdict_driving",
            "predict_our_method": (
                f"holiday-excluded descriptive weekday {name}: point {_pct(e['pct_change_excl'])} (2010 to 2014)"
            ),
            "predict_baseline": (
                f"holiday-excluded pooled weekday-vs-weekend gap fall {_pts(gap_fall_excl)} points (descriptive only)"
            ),
        })

    return ex


def build_full_payload(results: dict[str, Any], description: str | None = None,
                       mini_info: dict[str, Any] | None = None,
                       figure_info: dict[str, Any] | None = None) -> dict[str, Any]:
    vb = results["verdict"]
    cb = vb["criteria_booleans"]
    sens = vb["sensitivity"]
    verdict_summary = {
        "final_verdict": vb["final_verdict"],
        "decision_branch": vb["decision_branch"],
        "decision_branch_rule": vb["decision_branch_rule"],
        "shape_expected": bool(cb["shape_expected"]),
        "ci_separated_day_level": bool(cb["ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0"]),
        "ci_separated_block_level": bool(cb["ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0"]),
        "strict_band_guard": bool(cb["strict_band_guard"]),
        "uniform_other": bool(cb["uniform_other"]),
        "no_material": bool(cb["no_material"]),
        "weekday_points_pct": cb["weekday_points"],
        "group_points_pct": cb["group_points"],
        "gap_fall_points": float(cb["gap_fall_points"]),
        "gap_fall_ci_95_day": list(sens["primary_day_level"]["gap_fall_pts_ci_95"]),
        "gap_fall_ci_95_block": list(sens["seven_day_block_confirmation"]["gap_fall_pts_ci_95"]),
        "TTh_ci_95_day": list(sens["primary_day_level"]["TTh_ci_95"]),
        "weekend_ci_95_day": list(sens["primary_day_level"]["weekend_ci_95"]),
        "TTh_ci_95_block": list(sens["seven_day_block_confirmation"]["TTh_ci_95"]),
        "weekend_ci_95_block": list(sens["seven_day_block_confirmation"]["weekend_ci_95"]),
        "shared_gap_criterion_day_level": bool(cb["shared_gap_criterion_day_level"]),
        "shared_gap_criterion_block_level": bool(cb["shared_gap_criterion_block_level"]),
        "shared_wth_consistency": bool(cb["shared_wth_consistency"]),
    }
    meta: dict[str, Any] = {
        "format": "exp_gen_sol_out",
        "artifact": "gen_art_experiment_2",
        "artifact_plan_id": "gen_plan_experiment_2_idx2",
        "method_name": results["meta"]["method_name"],
        "baseline_name": results["meta"]["baseline_name"],
        "title": results["meta"]["title"],
        "question": results["meta"]["question"],
        "sample_fingerprint": results["sample_fingerprint"],
        "sample_fingerprint_definition": results["meta"]["sample_fingerprint_definition"],
        "sample_item_count": int(results["meta"]["sample_item_count"]),
        "n_frozen_items": int(results["meta"]["n_frozen_items"]),
        "k_folds": int(results["meta"]["k_folds"]),
        "verdict_summary": verdict_summary,
        "verdict_final": results["verdict_final"],
        "checks": results["checks"],
        "deviations": results["deviations"],
        "reproduction_command": results["reproduction_command"],
        "data_urls": results["meta"]["urls"],
        "results": results,
        "mini_test": mini_info,
        "figure": figure_info,
    }
    if description:
        meta["description"] = description.strip()
    dataset = {
        "dataset": (
            "Harmonized CDC/NCHS 1994-1999 + SSA 2000-2014 United States daily birth-count tables "
            "(FiveThirtyEight republications): 7,670 dated rows, k=1, all calendar dates used; weekday/group "
            "percent-change 2010->2014 examples with 95% bootstrap intervals, yearly pooled weekday-vs-weekend "
            "gap rows 1994-2014, CDC/SSA overlap calibration rows 2000-2003, descriptive 1994->2010 weekday "
            "contrast rows, descriptive holiday-excluded weekday rows, and verdict"
        ),
        "examples": build_schema_examples(results),
    }
    return {"metadata": meta, "datasets": [dataset]}


def validate_schema_payload(payload: Any) -> dict[str, Any]:
    """Internal structural validation mirroring the exp_gen_sol_out JSON schema."""
    errors: list[str] = []

    def is_str(x: Any) -> bool:
        return isinstance(x, str)

    if not isinstance(payload, dict):
        return {"valid": False, "errors": ["top-level payload is not an object"]}

    extra_top = sorted(k for k in payload.keys() if k not in SCHEMA_TOP_KEYS)
    if extra_top:
        errors.append(f"top-level additional properties not allowed: {extra_top}")
    if "datasets" not in payload:
        errors.append("top-level required property 'datasets' missing")
    if "metadata" in payload and not isinstance(payload["metadata"], dict):
        errors.append("top-level 'metadata' present but not an object")

    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or len(datasets) < 1:
        errors.append("'datasets' must be an array with minItems 1")
    else:
        for i, ds in enumerate(datasets):
            if not isinstance(ds, dict):
                errors.append(f"datasets[{i}] is not an object")
                continue
            extra_ds = sorted(k for k in ds.keys() if k not in SCHEMA_DATASET_KEYS)
            if extra_ds:
                errors.append(f"datasets[{i}] additional properties not allowed: {extra_ds}")
            if "dataset" not in ds or not is_str(ds.get("dataset")):
                errors.append(f"datasets[{i}].dataset must be a string (required)")
            exs = ds.get("examples")
            if not isinstance(exs, list) or len(exs) < 1:
                errors.append(f"datasets[{i}].examples must be an array with minItems 1")
                continue
            for j, exm in enumerate(exs):
                where = f"datasets[{i}].examples[{j}]"
                if not isinstance(exm, dict):
                    errors.append(f"{where} is not an object")
                    continue
                for key in ("input", "output"):
                    if key not in exm:
                        errors.append(f"{where} missing required property '{key}'")
                    elif not is_str(exm[key]):
                        errors.append(f"{where}.{key} must be a string")
                for key, val in exm.items():
                    if key in SCHEMA_EXAMPLE_KEYS:
                        continue
                    if SCHEMA_META_RE.match(key):
                        continue
                    if SCHEMA_PRED_RE.match(key):
                        if not is_str(val):
                            errors.append(f"{where}.{key} must be a string (predict_* type)")
                        continue
                    errors.append(f"{where} additional property not allowed: {key}")

    n_examples = sum(len(ds.get("examples", [])) for ds in datasets if isinstance(ds, dict) and isinstance(ds.get("examples"), list))
    return {"valid": len(errors) == 0, "errors": errors[:50], "error_count": len(errors),
            "n_datasets": len(datasets) if isinstance(datasets, list) else 0,
            "n_examples": int(n_examples), "top_keys": sorted(payload.keys()) if isinstance(payload, dict) else []}
