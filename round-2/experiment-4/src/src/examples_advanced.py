"""Worked examples: gap decomposition and the full verdict decision sheet."""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    PRECEDENCE_TEXT, THRESHOLD_TEXT, THRESHOLDS, VERDICT_RULE_TEXT,
    GROUP_DOWS, DOW_NAMES,
)
from src.example_formats import (
    mean1, pct, pt as point_pt, plain_pt, ci, ci_signed, bool_word_plain, verdict_phrase,
)
from src.examples_core import _ex


def _dec_line_signed_clean(label: str, d: dict[str, Any]) -> str:
    # G_E and G_W are gap percentages, so display unsigned magnitude formatting to avoid implying a change sign.
    return (
        f"{label}: G_E={float(d['G_E_pct']):.2f}%, G_W={float(d['G_W_pct']):.2f}%, "
        f"C_E={float(d['C_E_pp']):+.2f} pp, C_W={float(d['C_W_pp']):+.2f} pp, "
        f"C_E+C_W={float(d['sum_C_pp']):+.2f} pp, interaction={float(d['interaction_pp']):+.5f} pp, "
        f"share_E={float(d['share_E']):.3f}, share_W={float(d['share_W']):.3f}, recovery={float(d['recovery']):.3f}"
    )


def build_decomposition_example(primary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    pt = primary["point_analysis"]
    dec = pt["decomposition"]
    bdec = baseline["point_analysis"]["decomposition"]
    day_dec = primary["day_level"]["stats"]["decomposition"]
    blk = primary["block_level"]["stats"]["decomposition"]
    bday = baseline["day_level"]["stats"]["decomposition"]
    bblk = baseline["block_level"]["stats"]["decomposition"]
    day_delta = primary["day_level"]["stats"]["gap"]["gap_delta"]
    block_delta = primary["block_level"]["stats"]["gap"]["gap_delta"]
    Wb = float(pt["pooled"]["W_base"]); Eb = float(pt["pooled"]["E_base"])
    We = float(pt["pooled"]["W_end"]); Ee = float(pt["pooled"]["E_end"])
    bpt = baseline["point_analysis"]["pooled"]
    task = (
        "Decompose the change in the pooled weekday/weekend birth gap G=100*(W-E)/W from base year to end year "
        "into an arithmetic weekend-only counterfactual contribution C_E (weekday mean held at base, weekend mean "
        "at end) and weekday-only counterfactual contribution C_W (weekday mean at end, weekend mean held at base), "
        "plus interaction and shares C/delta; report point values and bootstrap intervals for the weekday-only "
        "contribution and its share. Do this for the 2009-anchor comparison (2009->2014) and the 2010-anchor comparison baseline "
        "(2010->2014); the decomposition is accounting, not a causal counterfactual."
    )
    inputs = (
        f"Unrounded pooled means. 2009-anchor base (2009): W={Wb:.6f}, E={Eb:.6f}; end (2014): W={We:.6f}, E={Ee:.6f}, "
        f"delta=G2014-G2009={float(dec['delta_pp']):+.6f} pp. "
        f"2010-anchor comparison baseline base (2010): W={float(bpt['W_base']):.6f}, E={float(bpt['E_base']):.6f}; "
        f"end (2014): W={We:.6f}, E={Ee:.6f}, delta={float(bdec['delta_pp']):+.6f} pp. "
        "Formulas: G_E=100*(W_base-E_end)/W_base; G_W=100*(W_end-E_base)/W_end; C_E=G_E-G_base; "
        "C_W=G_W-G_base; interaction=delta-C_E-C_W; share=C/delta; recovery=(C_E+C_W)/delta. "
        "Bootstrap: seed=12345, B=2000, day-level stratified per-date weights, seven-day-block confirmation "
        "with whole blocks trimmed to Jan 1-Dec 30."
    )
    output = (
        f"2009->2014 ({verdict_phrase('weekday_only_fall')} side arithmetic accounting): "
        f"delta={point_pt(dec['delta_pp'])}, gap fall={plain_pt(-float(dec['delta_pp']))}. "
        f"{_dec_line_signed_clean('point decomposition', dec)}; identity check delta-(C_E+C_W+interaction)="
        f"{float(dec['delta_pp']) - float(dec['C_E_pp']) - float(dec['C_W_pp']) - float(dec['interaction_pp']):+.3e} pp. "
        f"Day-level 95% intervals: C_E {ci_signed(day_dec['dec_C_E']['ci_low_95'], day_dec['dec_C_E']['ci_high_95'])}, "
        f"C_W {ci_signed(day_dec['dec_C_W']['ci_low_95'], day_dec['dec_C_W']['ci_high_95'])}, "
        f"share_W [{float(day_dec['dec_share_W']['ci_low_95']):.3f}, {float(day_dec['dec_share_W']['ci_high_95']):.3f}], "
        f"delta {ci_signed(day_delta['ci_low_95'], day_delta['ci_high_95'])}. "
        f"Seven-day-block 95% intervals: C_E {ci_signed(blk['dec_C_E']['ci_low_95'], blk['dec_C_E']['ci_high_95'])}, "
        f"C_W {ci_signed(blk['dec_C_W']['ci_low_95'], blk['dec_C_W']['ci_high_95'])}, "
        f"share_W [{float(blk['dec_share_W']['ci_low_95']):.3f}, {float(blk['dec_share_W']['ci_high_95']):.3f}], "
        f"delta {ci_signed(block_delta['ci_low_95'], block_delta['ci_high_95'])}. "
        f"2010-anchor comparison baseline (2010->2014): delta={point_pt(bdec['delta_pp'])}. "
        f"{_dec_line_signed_clean('baseline point decomposition', bdec)}; "
        f"baseline day-level C_E {ci_signed(bday['dec_C_E']['ci_low_95'], bday['dec_C_E']['ci_high_95'])}, "
        f"C_W {ci_signed(bday['dec_C_W']['ci_low_95'], bday['dec_C_W']['ci_high_95'])}, "
        f"share_W [{float(bday['dec_share_W']['ci_low_95']):.3f}, {float(bday['dec_share_W']['ci_high_95']):.3f}]; "
        f"baseline block-level C_E {ci_signed(bblk['dec_C_E']['ci_low_95'], bblk['dec_C_E']['ci_high_95'])}, "
        f"C_W {ci_signed(bblk['dec_C_W']['ci_low_95'], bblk['dec_C_W']['ci_high_95'])}. "
        "Reading note: arithmetic shares sum to one plus the small interaction; they describe accounting, not "
        "a causal decomposition."
    )
    pred_our = (
        f"2009-anchor decomposition: G_E={float(dec['G_E_pct']):.2f}%, G_W={float(dec['G_W_pct']):.2f}%, "
        f"C_E={float(dec['C_E_pp']):+.2f} pp, C_W={float(dec['C_W_pp']):+.2f} pp, interaction={float(dec['interaction_pp']):+.5f} pp, "
        f"share_W={float(dec['share_W']):.3f}, recovery={float(dec['recovery']):.3f}; day-level C_E CI "
        f"{ci_signed(day_dec['dec_C_E']['ci_low_95'], day_dec['dec_C_E']['ci_high_95'])}, day-level C_W CI "
        f"{ci_signed(day_dec['dec_C_W']['ci_low_95'], day_dec['dec_C_W']['ci_high_95'])}, day-level share_W CI "
        f"[{float(day_dec['dec_share_W']['ci_low_95']):.3f}, {float(day_dec['dec_share_W']['ci_high_95']):.3f}]."
    )
    pred_base = (
        f"2010-anchor comparison-baseline decomposition: C_E={float(bdec['C_E_pp']):+.2f} pp, "
        f"C_W={float(bdec['C_W_pp']):+.2f} pp, interaction={float(bdec['interaction_pp']):+.5f} pp, "
        f"share_E={float(bdec['share_E']):.3f}, share_W={float(bdec['share_W']):.3f}, "
        f"recovery={float(bdec['recovery']):.3f}; baseline day-level C_W CI "
        f"{ci_signed(bday['dec_C_W']['ci_low_95'], bday['dec_C_W']['ci_high_95'])}."
    )
    return _ex(
        "gap_arithmetic_decomposition_base_to_end",
        task, inputs, output, pred_our, pred_base,
        {"years": [2009, 2014], "baseline_years": [2010, 2014],
         "terms": ["G_E", "G_W", "C_E", "C_W", "interaction", "share_E", "share_W", "recovery"],
         "interpretation_guard": "arithmetic accounting only; no causal claim"},
    )


def _flat_text(flat: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(flat.keys(), key=lambda x: str(x)):
        val = flat[key]
        if isinstance(val, bool):
            rendered = "true" if val else "false"
        elif val is None:
            rendered = "null"
        elif isinstance(val, dict):
            rendered = json.dumps(val, sort_keys=True)
        else:
            rendered = str(val)
        parts.append(f"{key}={rendered}")
    return "; ".join(parts)


def build_verdict_example(primary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    pv = primary["verdict"]
    bv = baseline["verdict"]
    day = primary["day_level"]["stats"]
    blk = primary["block_level"]["stats"]
    bday = baseline["day_level"]["stats"]
    bblk = baseline["block_level"]["stats"]
    pt = primary["point_analysis"]
    bpt = baseline["point_analysis"]
    task = (
        "Evaluate the pre-registered direction rule and precedence order for the 2009-anchored weekday/weekend "
        "U.S. birth-gap comparison (2009->2014), with seven-day-block confirmation, and side by side re-derive "
        "the 2010-anchor comparison baseline (2010->2014) with the same thresholds. Report every boolean and the "
        "effective verdict. Closest-nominal label and overlap reporting are fixed; verdict labels must be used verbatim."
    )
    lines = [
        "Rule (verbatim): " + VERDICT_RULE_TEXT,
        "Thresholds (verbatim): " + THRESHOLD_TEXT,
        "Precedence (verbatim): " + PRECEDENCE_TEXT,
        "Point inputs: weekday percent changes 2009->2014 "
        + ", ".join(f"{DOW_NAMES[d]} {float(pt['weekday_rows'][str(d)]['pct_change']):+.4f}%" for d in range(1, 8))
        + "; group percent changes " + ", ".join(f"{g} {float(pt['group_rows'][g]['pct_change']):+.4f}%" for g in GROUP_DOWS)
        + f"; D={float(pt['D_point']):+.4f} pp; gap delta={float(pt['pooled']['delta_gap_pp']):+.4f} pp (fall {float(pt['pooled']['gap_fall_magnitude_pp']):+.4f} pp); "
        + f"share_W={float(pt['decomposition']['share_W']):.4f}; share_E={float(pt['decomposition']['share_E']):.4f}; recovery={float(pt['decomposition']['recovery']):.4f}.",
        "Day-level intervals: TTh [" + f"{float(day['group']['TTh']['ci_low_95']):+.4f}, {float(day['group']['TTh']['ci_high_95']):+.4f}] pp; "
        + f"weekend [{float(day['group']['weekend']['ci_low_95']):+.4f}, {float(day['group']['weekend']['ci_high_95']):+.4f}] pp; "
        + f"D [{float(day['D']['ci_low_95']):+.4f}, {float(day['D']['ci_high_95']):+.4f}] pp; "
        + "Tue/Wed/Thu day CIs " + ", ".join(
            f"{DOW_NAMES[d]} [{float(day['weekday'][str(d)]['ci_low_95']):+.4f}, {float(day['weekday'][str(d)]['ci_high_95']):+.4f}]" for d in (2,3,4))
        + ", Mon/Fri day changes " + ", ".join(f"{DOW_NAMES[d]} {float(pt['weekday_rows'][str(d)]['pct_change']):+.4f}%" for d in (1,5))
        + ", Sat/Sun day changes " + ", ".join(f"{DOW_NAMES[d]} {float(pt['weekday_rows'][str(d)]['pct_change']):+.4f}%" for d in (6,7)) + ".",
        "Seven-day-block intervals: TTh [" + f"{float(blk['group']['TTh']['ci_low_95']):+.4f}, {float(blk['group']['TTh']['ci_high_95']):+.4f}] pp; "
        + f"weekend [{float(blk['group']['weekend']['ci_low_95']):+.4f}, {float(blk['group']['weekend']['ci_high_95']):+.4f}] pp; "
        + f"D [{float(blk['D']['ci_low_95']):+.4f}, {float(blk['D']['ci_high_95']):+.4f}] pp; block gap delta CI "
        + "[" + f"{float(blk['gap']['gap_delta']['ci_low_95']):+.4f}, {float(blk['gap']['gap_delta']['ci_high_95']):+.4f}] pp.",
        "Diagnostic A block_leftover_shared weekday changes/interval: weekday TTh etc are computed in the diagnostics "
        + "payload; its weekend and D intervals are the whole-shared block primary quantities; B "
        "block_independent_columns_dep1_style and C day_pooled_261_weekend_104 are separate labelled diagnostics, not the verdict basis.",
        "2010-anchor comparison baseline point inputs: weekday percent changes "
        + ", ".join(f"{DOW_NAMES[d]} {float(bpt['weekday_rows'][str(d)]['pct_change']):+.4f}%" for d in range(1, 8))
        + "; groups " + ", ".join(f"{g} {float(bpt['group_rows'][g]['pct_change']):+.4f}%" for g in GROUP_DOWS)
        + f"; D={float(bpt['D_point']):+.4f} pp; gap delta={float(bpt['pooled']['delta_gap_pp']):+.4f} pp; "
        + f"share_W={float(bpt['decomposition']['share_W']):.3f}; share_E={float(bpt['decomposition']['share_E']):.3f}.",
        "Baseline day-level intervals: TTh [" + f"{float(bday['group']['TTh']['ci_low_95']):+.4f}, {float(bday['group']['TTh']['ci_high_95']):+.4f}] pp; "
        + f"weekend [{float(bday['group']['weekend']['ci_low_95']):+.4f}, {float(bday['group']['weekend']['ci_high_95']):+.4f}] pp; "
        + f"D [{float(bday['D']['ci_low_95']):+.4f}, {float(bday['D']['ci_high_95']):+.4f}] pp; baseline block-level intervals "
        + f"weekend [{float(bblk['group']['weekend']['ci_low_95']):+.4f}, {float(bblk['group']['weekend']['ci_high_95']):+.4f}] pp, "
        + f"D [{float(bblk['D']['ci_low_95']):+.4f}, {float(bblk['D']['ci_high_95']):+.4f}] pp.",
    ]
    inputs = "\n".join(lines)
    output = (
        f"2009-anchor verdict: day-level={verdict_phrase(pv['verdict_day_level'])}, "
        f"block-level={verdict_phrase(pv['verdict_block'])}, block_confirms={bool_word_plain(pv['block_confirms_boolean'])}, "
        f"block_sign_level_confirms={bool_word_plain(pv['all_booleans_flat']['block_sign_level_confirms_weekday_only_fall'])}, "
        f"effective={verdict_phrase(pv['effective_verdict'])}, verdict_sensitivity_dependent={bool_word_plain(pv['verdict_sensitivity_dependent'])}. "
        f"Every recorded primary flat field: {_flat_text(pv['all_booleans_flat'])}. "
        f"Precedence overlap note: {pv['overlap_note']} "
        f"2010-anchor comparison-baseline verdict: day-level={verdict_phrase(bv['verdict_day_level'])}, "
        f"block-level={verdict_phrase(bv['verdict_block'])}, block_confirms={bool_word_plain(bv['block_confirms_boolean'])}, "
        f"effective={verdict_phrase(bv['effective_verdict'])}. "
        f"Every recorded baseline flat field: {_flat_text(bv['all_booleans_flat'])}."
    )
    pred_our = (
        f"2009-anchor: verdict_day_level={verdict_phrase(pv['verdict_day_level'])}, "
        f"verdict_block={verdict_phrase(pv['verdict_block'])}, block_confirms={bool_word_plain(pv['block_confirms_boolean'])}, "
        f"effective_verdict={verdict_phrase(pv['effective_verdict'])}; key booleans " + "; ".join(
            f"{k}={bool_word_plain(pv['all_booleans_flat'][k])}"
            for k in ["weekday_only_fall", "no_material_difference", "all_five_weekday_negative",
                      "weekend_points_under_plus2", "weekend_ci_holds_zero_or_below", "abs_D_ge_1",
                      "block_sign_level_confirms", "strict_band_guard", "verdict_sensitivity_dependent"]
        )
        + "."
    )
    pred_base = (
        f"2010-anchor comparison baseline: verdict_day_level={verdict_phrase(bv['verdict_day_level'])}, "
        f"verdict_block={verdict_phrase(bv['verdict_block'])}, effective_verdict={verdict_phrase(bv['effective_verdict'])}, "
        f"block_confirms={bool_word_plain(bv['block_confirms_boolean'])}; key booleans " + "; ".join(
            f"{k}={bool_word_plain(bv['all_booleans_flat'][k])}"
            for k in ["weekday_only_fall", "uniform_weekday_fall", "expected_weekday_redistribution",
                      "bands_expected", "expected_intervals", "weekend_points_under_plus2",
                      "weekend_ci_holds_zero_or_below", "tth_monfri_separated", "no_material_difference"]
        )
        + "."
    )
    return _ex(
        "verdict_decision_rule_booleans_and_effective_category",
        task, inputs, output, pred_our, pred_base,
        {"rule_text": VERDICT_RULE_TEXT, "thresholds": THRESHOLDS,
         "precedence_text": PRECEDENCE_TEXT, "verdict_labels": ["weekday_only_fall", "uniform_weekday_fall", "expected_weekday_redistribution", "no_material_difference", "cannot_tell"]},
    )
