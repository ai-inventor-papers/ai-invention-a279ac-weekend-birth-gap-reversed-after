"""Worked examples: weekday rows, group rows, and pooled gap/uniform baseline."""

from __future__ import annotations

from typing import Any

from src.config import DOW_NAMES, GROUP_DOWS, GROUP_DESCRIPTIONS
from src.example_formats import (
    mean1, pct, pt as point_pt, plain_pt, ci, ci_signed, interval_brief, gap_raw, gap2,
    bool_word, bool_word_plain, dows_text, verdict_phrase,
)

SEED = 12345
FULL_B = 2000


def _ex(kind: str, task: str, inputs: str, output: str, pred_our: str, pred_base: str,
        extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ex: dict[str, Any] = {
        "input": task + "\nInput facts: " + inputs,
        "output": output,
        "predict_our_method": pred_our,
        "predict_baseline_comparison": pred_base,
        "metadata_kind": kind,
        "metadata_method_seed": SEED,
        "metadata_bootstrap_draws_full": FULL_B,
    }
    if extra:
        for k, v in extra.items():
            ex[f"metadata_{k}"] = v
    return ex


def build_weekday_examples(primary: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    pt = primary["point_analysis"]
    bpt = baseline["point_analysis"]
    day = primary["day_level"]["stats"]
    block = primary["block_level"]["stats"]
    bday = baseline["day_level"]["stats"]
    bblock = baseline["block_level"]["stats"]
    pv = primary["verdict"]
    bv = baseline["verdict"]
    examples: list[dict[str, Any]] = []
    for d in range(1, 8):
        ds = str(d)
        name = DOW_NAMES[d]
        row = pt["weekday_rows"][ds]
        brow = bpt["weekday_rows"][ds]
        st = day["weekday"][ds]
        bst = block["weekday"][ds]
        bd_st = bday["weekday"][ds]
        bb_st = bblock["weekday"][ds]
        day_neg = bool(float(st["ci_high_95"]) < 0.0)
        block_neg = bool(float(bst["ci_high_95"]) < 0.0)
        task = (
            f"Audit the weekday/weekend U.S. birth-gap re-anchoring for {name} dates, "
            "using harmonized SSA daily U.S. birth counts for 2009 and 2014 and the 2010-anchor "
            "comparison baseline. Compute the per-date mean percent change, the day-level stratified "
            "bootstrap 95% percentile interval, the seven-day-block confirmation interval and the "
            "2010->2014 baseline weekday result."
        )
        inputs = (
            f"2009 {name}: date count={row['n_dates_base']}, birth total={row['total_base']}, "
            f"per-date mean={mean1(row['mean_base'])}. 2014 {name}: date count={row['n_dates_end']}, "
            f"birth total={row['total_end']}, per-date mean={mean1(row['mean_end'])}. "
            f"2010 baseline {name}: date count={brow['n_dates_base']}, birth total={brow['total_base']}, "
            f"per-date mean={mean1(brow['mean_base'])}; 2014 mean={mean1(brow['mean_end'])}. "
            "Protocol: seed=12345, B=2000 draws, weighted stratified per-date percentages; day-level "
            "draws both years independently, seven-day-block confirmation uses whole shared blocks "
            "after trimming each year to the first 364 dates (Jan 1 through Dec 30) and dropping Dec 31."
        )
        output = (
            f"{name} per-date mean: 2009 {mean1(row['mean_base'])} -> 2014 {mean1(row['mean_end'])} births/date, "
            f"change {pct(row['pct_change'])}. Day-level primary: {interval_brief(st, include_probs=False)}; "
            f"interval wholly below zero: {bool_word_plain(day_neg)}. "
            f"Seven-day-block confirmation: {interval_brief(bst, include_probs=False)}; "
            f"interval wholly below zero: {bool_word_plain(block_neg)}. "
            f"Verdicts: day-level={verdict_phrase(pv['verdict_day_level'])}, "
            f"block-level={verdict_phrase(pv['verdict_block'])}, effective={verdict_phrase(pv['effective_verdict'])}. "
            f"2010-anchor comparison baseline {name}: 2010 {mean1(brow['mean_base'])} -> 2014 {mean1(brow['mean_end'])} "
            f"births/date, change {pct(brow['pct_change'])}; day-level 95% CI {ci(bd_st['ci_low_95'], bd_st['ci_high_95'])} "
            f"(median {float(bd_st['median']):+.2f}%); block-level 95% CI {ci(bb_st['ci_low_95'], bb_st['ci_high_95'])} "
            f"(median {float(bb_st['median']):+.2f}%); baseline verdicts: day={verdict_phrase(bv['verdict_day_level'])}, "
            f"block={verdict_phrase(bv['verdict_block'])}, effective={verdict_phrase(bv['effective_verdict'])}."
        )
        pred_our = (
            f"{name} 2009->2014: per-date mean {mean1(row['mean_base'])} -> {mean1(row['mean_end'])}, "
            f"change {pct(row['pct_change'])}; day-level 95% interval {ci(st['ci_low_95'], st['ci_high_95'])}, "
            f"median {float(st['median']):+.2f}%, SE {float(st['bootstrap_se']):.2f} pp, wholly below zero={bool_word_plain(day_neg)}; "
            f"block-level 95% interval {ci(bst['ci_low_95'], bst['ci_high_95'])}, median {float(bst['median']):+.2f}%, "
            f"wholly below zero={bool_word_plain(block_neg)}; effective verdict={verdict_phrase(pv['effective_verdict'])}."
        )
        pred_base = (
            f"2010-anchor comparison baseline {name}: 2010 mean {mean1(brow['mean_base'])} -> 2014 {mean1(brow['mean_end'])}, "
            f"change {pct(brow['pct_change'])}; day-level 95% interval {ci(bd_st['ci_low_95'], bd_st['ci_high_95'])}, "
            f"median {float(bd_st['median']):+.2f}%; block-level 95% interval {ci(bb_st['ci_low_95'], bb_st['ci_high_95'])}; "
            f"baseline effective verdict={verdict_phrase(bv['effective_verdict'])}."
        )
        examples.append(_ex(
            "weekday_percent_change_and_interval",
            task, inputs, output, pred_our, pred_base,
            {"weekday": name, "dow": int(d), "comparison_years": [2009, 2014],
             "baseline_years": [2010, 2014], "strata": ["day_level", "block_level_whole_shared_trimmed"]},
        ))
    return examples


def build_group_examples(primary: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    pt = primary["point_analysis"]
    bpt = baseline["point_analysis"]
    day = primary["day_level"]["stats"]
    block = primary["block_level"]["stats"]
    bday = baseline["day_level"]["stats"]
    bblock = baseline["block_level"]["stats"]
    pv = primary["verdict"]
    bv = baseline["verdict"]
    examples: list[dict[str, Any]] = []
    for g in GROUP_DOWS:
        row = pt["group_rows"][g]
        brow = bpt["group_rows"][g]
        st = day["group"][g]
        bst = block["group"][g]
        bd = bday["group"][g]
        bb = bblock["group"][g]
        desc = GROUP_DESCRIPTIONS[g]
        task = (
            f"For the combined weekday group {g} ({desc}; weekday numbers {dows_text(row['dows'])}), "
            "compute the pooled per-date birth mean percent change 2009->2014 (pooling the group's date counts "
            "and birth totals, not averaging weekday percentages), its day-level bootstrap interval, "
            "its seven-day-block confirmation interval, and the same group under the 2010-anchor comparison baseline."
        )
        inputs = (
            f"Group {g}: 2009 dates={row['n_dates_base']}, births={row['total_base']}, weighted per-date mean={mean1(row['mean_base'])}; "
            f"2014 dates={row['n_dates_end']}, births={row['total_end']}, weighted per-date mean={mean1(row['mean_end'])}. "
            f"2010 baseline group {g}: dates={brow['n_dates_base']}, births={brow['total_base']}, "
            f"mean={mean1(brow['mean_base'])}; 2014 mean={mean1(brow['mean_end'])}. "
            "Protocol: seed=12345, B=2000; each date contributes its year-specific 1/count_dow weight; "
            "seven-day-block confirmation trims both years to Jan 1-Dec 30 (52 shared blocks)."
        )
        output = (
            f"{g} ({desc}) pooled per-date mean: 2009 {mean1(row['mean_base'])} -> 2014 {mean1(row['mean_end'])}, "
            f"change {pct(row['pct_change'])}. Day-level primary: {interval_brief(st, include_probs=False)}. "
            f"Seven-day-block confirmation: {interval_brief(bst, include_probs=False)}. "
            f"Verdicts: day-level={verdict_phrase(pv['verdict_day_level'])}, block-level={verdict_phrase(pv['verdict_block'])}, "
            f"effective={verdict_phrase(pv['effective_verdict'])}. "
            f"2010-anchor comparison baseline {g}: 2010 {mean1(brow['mean_base'])} -> 2014 {mean1(brow['mean_end'])}, "
            f"change {pct(brow['pct_change'])}; day-level 95% CI {ci(bd['ci_low_95'], bd['ci_high_95'])} "
            f"(median {float(bd['median']):+.2f}%); block-level 95% CI {ci(bb['ci_low_95'], bb['ci_high_95'])} "
            f"(median {float(bb['median']):+.2f}%); baseline verdicts: day={verdict_phrase(bv['verdict_day_level'])}, "
            f"block={verdict_phrase(bv['verdict_block'])}, effective={verdict_phrase(bv['effective_verdict'])}."
        )
        pred_our = (
            f"{g} pooled group change {pct(row['pct_change'])}; day-level 95% interval "
            f"{ci(st['ci_low_95'], st['ci_high_95'])}, median {float(st['median']):+.2f}%, "
            f"block-level 95% interval {ci(bst['ci_low_95'], bst['ci_high_95'])}, "
            f"median {float(bst['median']):+.2f}%; effective verdict={verdict_phrase(pv['effective_verdict'])}."
        )
        pred_base = (
            f"2010-anchor comparison baseline group {g}: change {pct(brow['pct_change'])}; day-level 95% interval "
            f"{ci(bd['ci_low_95'], bd['ci_high_95'])}, median {float(bd['median']):+.2f}%; block-level 95% interval "
            f"{ci(bb['ci_low_95'], bb['ci_high_95'])}; baseline effective verdict={verdict_phrase(bv['effective_verdict'])}."
        )
        examples.append(_ex(
            "group_pooled_percent_change_and_interval",
            task, inputs, output, pred_our, pred_base,
            {"group": g, "group_dows": [int(x) for x in row["dows"]], "comparison_years": [2009, 2014],
             "baseline_years": [2010, 2014]},
        ))
    return examples


def build_pooled_example(primary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    pt = primary["point_analysis"]
    po = pt["pooled"]
    ub = pt["uniform_baseline"]
    dec = pt["decomposition"]
    bpo = baseline["point_analysis"]["pooled"]
    pv = primary["verdict"]
    bv = baseline["verdict"]
    y09 = pt["years_stats"]["2009"]
    y14 = pt["years_stats"]["2014"]
    y10 = baseline["point_analysis"]["years_stats"]["2010"]
    fall = float(-float(dec["delta_pp"]))
    bfall = float(-float(bpo["delta_gap_pp"]))
    tie = abs(float(bpo["G_base_pct"]) - float(po["G_base_pct"]))
    task = (
        "For the pooled weekday/weekend U.S. birth-gap comparison anchored at the 2009 peak year, with 2010 as "
        "the re-derived comparison baseline and 2014 as the end year, compute: G=100*(W-E)/W for 2009, 2010 and "
        "2014; the 2009-anchor gap change delta and fall magnitude; the 2010-anchor baseline gap change; the "
        "2009-to-2010 gap tie; the uniform absolute proportional decline baseline scaling every 2009 date by "
        "K=total2014/total2009; observed total, weekday, weekend and weekend-total birth changes; and the two "
        "anchor verdicts under the same pre-registered rule."
    )
    inputs = (
        f"Unrounded pooled inputs. 2009: weekday dates={y09['n_weekdays']}, weekday births={y09['weekday_total']}, "
        f"weekday per-date mean W={float(y09['W']):.6f}; weekend dates={y09['n_weekends']}, weekend births={y09['weekend_total']}, "
        f"weekend per-date mean E={float(y09['E']):.6f}; total births={y09['total_births']}. "
        f"2014: weekday dates={y14['n_weekdays']}, weekday births={y14['weekday_total']}, W={float(y14['W']):.6f}; "
        f"weekend dates={y14['n_weekends']}, weekend births={y14['weekend_total']}, E={float(y14['E']):.6f}; "
        f"total births={y14['total_births']}. "
        f"2010 comparison baseline: weekday dates={y10['n_weekdays']}, weekday births={y10['weekday_total']}, "
        f"W={float(y10['W']):.6f}; weekend dates={y10['n_weekends']}, weekend births={y10['weekend_total']}, "
        f"E={float(y10['E']):.6f}; total births={y10['total_births']}."
    )
    output = (
        f"Pooled gap G=100*(W-E)/W: G2009={gap2(po['G_base_pct'])} (raw {gap_raw(po['G_base_pct'])}), "
        f"G2010={gap2(bpo['G_base_pct'])} (raw {gap_raw(bpo['G_base_pct'])}), G2014={gap2(po['G_end_pct'])} "
        f"(raw {gap_raw(po['G_end_pct'])}); 2009-anchor delta = G2014-G2009 = {point_pt(po['delta_gap_pp'])} "
        f"(fall magnitude {plain_pt(fall)}, exact raw delta {float(po['delta_gap_pp']):+.6f} pp); "
        f"2010-anchor delta = G2014-G2010 = {point_pt(bpo['delta_gap_pp'])} (fall magnitude {plain_pt(bfall)}); "
        f"2009-to-2010 gap tie = {float(tie):.6f} pp. "
        f"Uniform proportional baseline: K=total2014/total2009={float(ub['K_total_ratio']):.6f}; "
        f"scaled weekday mean W_prop={mean1(ub['W_prop'])} (raw {float(ub['W_prop']):.6f}); "
        f"scaled weekend mean E_prop={mean1(ub['E_prop'])}; G_prop={gap2(ub['G_prop_pct'])}; delta_prop=0.00 pp "
        f"(construction 0.0; numeric residual {float(ub['delta_prop_numeric_residual']):+.2e} pp). "
        f"Observed 2009->2014 total births change {int(po['total_births_change_count'])} ({pct(po['total_births_pct_change'])}); "
        f"weekday per-date mean change {pct(po['weekday_mean_pct_change'])}; weekend per-date mean change "
        f"{pct(po['weekend_mean_pct_change'])}; weekend total births change {int(po['weekend_total_change_count'])} "
        f"({pct(po['weekend_total_pct_change'])}); weekday total births change {int(po['weekday_total_change_count'])} "
        f"({pct(po['weekday_total_pct_change'])}). "
        f"Day-level 2009-anchor gap delta 95% CI {ci_signed(primary['day_level']['stats']['gap']['gap_delta']['ci_low_95'], primary['day_level']['stats']['gap']['gap_delta']['ci_high_95'])}; "
        f"block-level 95% CI {ci_signed(primary['block_level']['stats']['gap']['gap_delta']['ci_low_95'], primary['block_level']['stats']['gap']['gap_delta']['ci_high_95'])}. "
        f"2009-anchor verdict: day={verdict_phrase(pv['verdict_day_level'])}, block={verdict_phrase(pv['verdict_block'])}, "
        f"effective={verdict_phrase(pv['effective_verdict'])}, block_confirms={bool_word_plain(pv['block_confirms_boolean'])}. "
        f"2010-anchor comparison baseline verdict: day={verdict_phrase(bv['verdict_day_level'])}, "
        f"block={verdict_phrase(bv['verdict_block'])}, effective={verdict_phrase(bv['effective_verdict'])}, "
        f"block_confirms={bool_word_plain(bv['block_confirms_boolean'])}."
    )
    pred_our = (
        f"G2009={gap2(po['G_base_pct'])} (raw {gap_raw(po['G_base_pct'])}), G2014={gap2(po['G_end_pct'])} "
        f"(raw {gap_raw(po['G_end_pct'])}); 2009-anchor delta={point_pt(po['delta_gap_pp'])}, gap fall={plain_pt(fall)}; "
        f"observed weekday mean change {pct(po['weekday_mean_pct_change'])}, weekend mean change "
        f"{pct(po['weekend_mean_pct_change'])}, total births change {int(po['total_births_change_count'])} "
        f"({pct(po['total_births_pct_change'])}), weekend total change {int(po['weekend_total_change_count'])} "
        f"({pct(po['weekend_total_pct_change'])}); day-level delta CI "
        f"{ci_signed(primary['day_level']['stats']['gap']['gap_delta']['ci_low_95'], primary['day_level']['stats']['gap']['gap_delta']['ci_high_95'])}, "
        f"block-level delta CI {ci_signed(primary['block_level']['stats']['gap']['gap_delta']['ci_low_95'], primary['block_level']['stats']['gap']['gap_delta']['ci_high_95'])}; "
        f"effective verdict={verdict_phrase(pv['effective_verdict'])}."
    )
    pred_base = (
        f"2010-anchor comparison baseline: G2010={gap2(bpo['G_base_pct'])} (raw {gap_raw(bpo['G_base_pct'])}), "
        f"G2014={gap2(po['G_end_pct'])}; delta={point_pt(bpo['delta_gap_pp'])}, fall={plain_pt(bfall)}; "
        f"G2009-G2010 tie={float(tie):.6f} pp; baseline effective verdict={verdict_phrase(bv['effective_verdict'])}."
    )
    extra = {"uniform_scaling": True}
    return _ex(
        "pooled_gap_uniform_proportional_baseline_and_anchor_contrast",
        task, inputs, output, pred_our, pred_base,
        extra | {"years": [2009, 2010, 2014], "gap_definition": "G=100*(W-E)/W percent",
                 "uniform_baseline_scaling": "K=total2014/total2009; delta_prop=0 by construction"},
    )
