"""Markdown report tables and the schema-compliant full_method_out.json object.

Display rounding only: full precision stays in the JSON/CSV structures.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path

from loguru import logger

from . import config as cfg
from . import data as bg_data
from . import verdict as bg_verdict

SCHEME_ORDER = ("day", "block", "block_alt")

# Display rounding rules (from plan):
# pp / vertex 0.01; slopes 0.001 pp/yr; probabilities 0.01; totals ints;
# W/E 1 decimal; SD/SE 1 decimal; SSE 3 decimals (precision stated in report).
_SLOPE_DIGITS = 3
_PP_DIGITS = 2
_PROB_DIGITS = 2
_SSE_DIGITS = 3


def fmt_num(v, digits: int = 2, none: str = "\u2014") -> str:
    """Format a number with fixed decimals; None -> dash; avoid -0.00."""
    if v is None:
        return none
    if isinstance(v, bool):
        return "True" if v else "False"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "nan"
    s = f"{fv:.{digits}f}"
    if float(s) == 0.0:
        # avoid negative zero display like -0.00
        s = f"{0.0:.{digits}f}"
    return s


def fmt_int(v, none: str = "\u2014") -> str:
    """Count formatting with thousands separators (never use for years/codes)."""
    if v is None:
        return none
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return str(v)


def fmt_plain_int(v, none: str = "\u2014") -> str:
    """Year / breakpoint-candidate formatting without thousands separators."""
    if v is None:
        return none
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return str(v)


def fmt_bool(v) -> str:
    return "True" if bool(v) else "False"


def _md_table(headers, rows) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def _stat_cells(stats: dict) -> tuple:
    return (stats.get("median"), stats.get("ci_2.5"), stats.get("ci_97.5"))


def write_report_tables(results_dicts: dict) -> str:
    """Build results/report_tables.md from full-precision result structures.

    results_dicts keys used:
      annual (list), point_fits (dict), calibration (list, optional),
      boot_summaries ({"day","block","block_alt"} summaries),
      verdict (dict), texts ({"report_preface","report_notes"}).
    """
    annual = results_dicts["annual"]
    pf = results_dicts["point_fits"]
    boot = results_dicts["boot_summaries"]
    vd = results_dicts["verdict"]
    texts = results_dicts.get("texts") or {}

    preface = str(texts.get("report_preface") or "")
    notes = str(texts.get("report_notes") or "")

    pf_context = pf["context"]
    per_weekday = pf_context["weekday_context_2010_2014"]["per_weekday_means_by_dow"]
    totals = pf_context["totals"]
    weekend_mean = pf_context["weekend_mean"]

    title = str(texts.get("report_title") or "").strip()
    if not title:
        title = "Weekday\u2013weekend US birth gap turning-point experiment \u2014 report tables"
    lines = []
    lines.append("# " + title)
    lines.append("")

    # ------------------------------------------------------------------ 1. Preface
    lines.append("## 1. Preface")
    if preface.strip():
        lines.append(preface.strip())
    else:
        lines.append("_(no writer preface provided)_")
    lines.append("")

    # ------------------------------------------------------------------ 2. Annual series
    lines.append("## 2. Annual series (1994\u20132014)")
    headers = [
        "Year", "n_dates", "n_weekday", "n_weekend",
        "total_births", "weekday_total", "weekend_total",
        "W", "E", "G (%)", "sd_weekday", "se_diff",
    ]
    rows = []
    for d in annual:
        rows.append([
            fmt_plain_int(d["year"]),
            fmt_int(d["n_dates"]),
            fmt_int(d["n_weekday"]),
            fmt_int(d["n_weekend"]),
            fmt_int(d["total_births"]),
            fmt_int(d["weekday_total"]),
            fmt_int(d["weekend_total"]),
            fmt_num(d["W"], 1),
            fmt_num(d["E"], 1),
            fmt_num(d["G"], _PP_DIGITS),
            fmt_num(d["sd_weekday"], 1),
            fmt_num(d["se_diff"], 1),
        ])
    lines.append(_md_table(headers, rows))
    lines.append("")
    lines.append(
        "_Display precision: G to 0.01 pp; W/E to 1 decimal; sd_weekday and se_diff "
        "(ddof=1 primary) to 1 decimal; totals as integers. Full precision is in "
        "results/annual_series.csv; sd_weekend and the ddof=0 population columns "
        "(sd_weekday_pop, sd_weekend_pop, se_diff_pop) are also in that CSV._"
    )
    lines.append("")
    lines.append(
        "_ddof footnote: the primary formula uses ddof=1 (2010: sd_weekday 969.964, "
        "sd_weekend 588.884, se_diff 83.302). The plan-quoted reference SDs 968.1/586.0/83.0 "
        "are ddof=0 population values (968.1045/586.0457/83.0259); both are reported, "
        "ddof=1 remains primary, see checks/deviations._"
    )
    lines.append("")

    # ------------------------------------------------------------------ 3. Model fits
    lines.append("## 3. Model fits")
    lines.append("")
    lines.append("### 3a. Model descriptions")
    st = pf["straight_line"]
    qd = pf["quadratic"]
    bd = pf["broken_line"]
    post = pf["post_2010_slope"]

    model_rows = [
        [
            "Straight line (no turning point)",
            "k=2",
            f"intercept_u {fmt_num(st['intercept_u_pp'], _PP_DIGITS)} pp; "
            f"slope {fmt_num(st['slope_pp_per_year'], _SLOPE_DIGITS)} pp/yr",
            fmt_num(st["SSE"], _SSE_DIGITS),
            fmt_num(st["R2"], 3),
            fmt_num(st["AICc"], 2),
        ],
        [
            "Quadratic",
            "k=3",
            f"a {fmt_num(qd['intercept_u_pp'], _PP_DIGITS)} pp; "
            f"b {fmt_num(qd['linear_b'], _SLOPE_DIGITS)}; "
            f"q {fmt_num(qd['quadratic_q'], _SLOPE_DIGITS)}; "
            f"concave {fmt_bool(qd['concave'])}; "
            f"vertex {fmt_num(qd['vertex_year'], _PP_DIGITS)} yr; "
            f"fitted at vertex {fmt_num(qd['fitted_at_vertex_pp'], _PP_DIGITS)} pp",
            fmt_num(qd["SSE"], _SSE_DIGITS),
            fmt_num(qd["R2"], 3),
            fmt_num(qd["AICc"], 2),
        ],
        [
            f"Broken line (best c={fmt_plain_int(bd['best_c'])})",
            "k=4",
            f"level at break {fmt_num(bd['level_at_break_pp'], _PP_DIGITS)} pp; "
            f"slope before {fmt_num(bd['slope_before_pp_per_year'], _SLOPE_DIGITS)} pp/yr; "
            f"slope after {fmt_num(bd['slope_after_pp_per_year'], _SLOPE_DIGITS)} pp/yr",
            fmt_num(bd["SSE"], _SSE_DIGITS),
            fmt_num(bd["R2"], 3),
            fmt_num(bd["AICc"], 2),
        ],
        [
            "Post-2010 linear (2010\u20132014)",
            "n=5, k=2",
            f"intercept at 2012 {fmt_num(post['intercept_at_2012_pp'], _PP_DIGITS)} pp; "
            f"slope {fmt_num(post['slope_pp_per_year'], _SLOPE_DIGITS)} pp/yr",
            fmt_num(post["SSE"], _SSE_DIGITS),
            fmt_num(post["R2"], 3),
            "\u2014",
        ],
    ]
    lines.append(_md_table(["Model", "k", "Coefficients / turning point", "SSE", "R2", "AICc"], model_rows))
    lines.append("")
    lines.append(
        "_Display precision: SSE to 3 decimals; slopes to 0.001 pp/yr; pp/vertex to 0.01; "
        "R2 to 3 decimals; AICc to 2 decimals. Post-2010 AICc is not recorded in point_fits; "
        "full precision is in results/point_fits.json._"
    )
    lines.append("")
    lines.append("### 3b. Broken-line candidates (all 18 c, 1996\u20132013)")
    cand_rows = []
    for cand in bd["candidate_fits"]:
        cand_rows.append([
            fmt_plain_int(cand["c"]),
            fmt_num(cand["level"], _PP_DIGITS),
            fmt_num(cand["slope_before"], _SLOPE_DIGITS),
            fmt_num(cand["slope_after"], _SLOPE_DIGITS),
            fmt_num(cand["SSE"], _SSE_DIGITS),
            fmt_num(cand["R2"], 3),
        ])
    lines.append(_md_table(["c", "level at break (pp)", "slope_before (pp/yr)", "slope_after (pp/yr)", "SSE", "R2"], cand_rows))
    lines.append("")
    lines.append(
        f"_Best c = {fmt_plain_int(bd['best_c'])}; tied_c = {bd['tied_c']}; skipped_c = {bd['skipped_c']}. "
        "SSE shown to 3 decimals._"
    )
    lines.append("")

    # ------------------------------------------------------------------ 4. Endpoint differences
    lines.append("## 4. Endpoint differences")
    ed = pf["endpoint_differences"]
    endpoint_labels = [
        ("d(1994\u21922009) = G2009 \u2212 G1994", "d_1994_to_2009"),
        ("d(1994\u21922010) = G2010 \u2212 G1994", "d_1994_to_2010"),
        ("d(2009\u21922010) = G2010 \u2212 G2009", "d_2009_to_2010"),
        ("d(2009\u21922014) = G2014 \u2212 G2009", "d_2009_to_2014"),
        ("d(2010\u21922014) = G2014 \u2212 G2010", "d_2010_to_2014"),
        ("d(1994\u21922014) = G2014 \u2212 G1994", "d_1994_to_2014"),
        ("fall(2010\u21922014) = G2010 \u2212 G2014", "fall_2010_to_2014_pp"),
    ]
    ep_rows = [[label, fmt_num(ed[key], _PP_DIGITS)] for label, key in endpoint_labels]
    lines.append(_md_table(["Difference", "Value (pp)"], ep_rows))
    lines.append("")
    lines.append("_Signed d(a\u2192b) = G_b \u2212 G_a; fall = \u2212d(2010\u21922014). Values shown to 0.01 pp._")
    lines.append("")

    # ------------------------------------------------------------------ 5. Bootstrap summaries
    lines.append(
        "## 5. Bootstrap summaries (B="
        + str(next((b.get("metadata", {}).get("draws") for b in boot.values() if b), "?"))
        + ", seed=" + str(next((b.get("metadata", {}).get("seed") for b in boot.values() if b), "?"))
        + ")"
    )
    lines.append("")
    lines.append("### 5a. Parameter percentile summaries by scheme (median, 2.5%, 97.5%)")
    stat_specs = [
        ("vertex_year", "vertex", _PP_DIGITS),
        ("slope_post2010", "slope_post2010", _SLOPE_DIGITS),
        ("slope_before", "slope_before", _SLOPE_DIGITS),
        ("slope_after", "slope_after", _SLOPE_DIGITS),
        ("q_c", "q_c", _SLOPE_DIGITS),
        ("fall_2010_2014", "fall_2010_2014", _PP_DIGITS),
        ("harmonic_2010 (=g2010)", "harmonic_2010", _PP_DIGITS),
        ("harmonic_2014 (=g2014)", "harmonic_2014", _PP_DIGITS),
        ("g1994", "g1994", _PP_DIGITS),
        ("g2009", "g2009", _PP_DIGITS),
        ("sse_line", "sse_line", _SSE_DIGITS),
        ("sse_quad", "sse_quad", _SSE_DIGITS),
        ("sse_broken", "sse_broken", _SSE_DIGITS),
        ("sse_post", "sse_post", _SSE_DIGITS),
    ]
    boot_headers = ["Quantity"]
    for s in SCHEME_ORDER:
        boot_headers += [f"{s} median", f"{s} 2.5%", f"{s} 97.5%"]
    boot_rows = []
    for label, key, digs in stat_specs:
        row = [label]
        for s in SCHEME_ORDER:
            sts = boot[s].get(key, {})
            row += [fmt_num(x, digs) for x in _stat_cells(sts)]
        boot_rows.append(row)
    lines.append(_md_table(boot_headers, boot_rows))
    lines.append("")
    lines.append(
        "_Display precision: vertex/pp quantities to 0.01; slopes (including q_c) to 0.001 pp/yr; "
        "SSE to 3 decimals. Percentiles use np.percentile(..., method='linear'); vertex stats use "
        "concave draws only. Full precision is in results/bootstrap_summary.json._"
    )
    lines.append("")

    lines.append("### 5b. Peak probability by year (fractional tie mass, P by year)")
    peak_headers = ["Year"] + list(SCHEME_ORDER)
    peak_rows = []
    for y in cfg.YEARS:
        row = [fmt_plain_int(y)]
        for s in SCHEME_ORDER:
            row.append(fmt_num(boot[s]["p_peak_by_year"].get(str(y)), _PROB_DIGITS))
        peak_rows.append(row)
    lines.append(_md_table(peak_headers, peak_rows))
    lines.append("")
    line_peak = "P(peak in {2009,2010}): " + "; ".join(
        f"{s} {fmt_num(boot[s]['p_peak_2009_2010'], _PROB_DIGITS)} "
        f"(2009 {fmt_num(boot[s]['p_peak_2009'], _PROB_DIGITS)}, "
        f"2010 {fmt_num(boot[s]['p_peak_2010'], _PROB_DIGITS)})"
        for s in SCHEME_ORDER
    )
    lines.append("_" + line_peak + "_")
    lines.append("")
    lines.append(
        "Modal peak year and probability: "
        + "; ".join(
            f"{s} {boot[s].get('modal_peak_year')} ({fmt_num(boot[s].get('modal_peak_prob'), _PROB_DIGITS)})"
            for s in SCHEME_ORDER
        )
        + ". Peak probabilities shown to 0.01."
    )
    lines.append("")

    lines.append("### 5c. Breakpoint frequencies by candidate year (fractional tie mass)")
    bp_headers = ["c"] + list(SCHEME_ORDER)
    bp_rows = []
    for c in cfg.BREAK_CANDIDATES:
        row = [fmt_plain_int(c)]
        for s in SCHEME_ORDER:
            row.append(fmt_num(boot[s]["breakpoint_frequency"].get(str(c)), _PROB_DIGITS))
        bp_rows.append(row)
    lines.append(_md_table(bp_headers, bp_rows))
    lines.append("")
    for s in SCHEME_ORDER:
        q = boot[s]["breakpoint_quantiles"]
        q25 = q["quantile_2.5_year"] if q["quantile_2.5_year"] is not None else "\u2014"
        qmed = q["median_year"] if q["median_year"] is not None else "\u2014"
        q975 = q["quantile_97.5_year"] if q["quantile_97.5_year"] is not None else "\u2014"
        lines.append(
            "- _Breakpoint quantiles [" + s + "]: 2.5% = " + str(q25)
            + ", median = " + str(qmed)
            + ", 97.5% = " + str(q975)
            + ", mean = " + fmt_num(q["mean_year"], 2) + " yr, modal = " + str(q["modal_year"])
            + " (" + fmt_num(q["modal_prob"], _PROB_DIGITS) + "); mass sum = "
            + fmt_num(boot[s]["breakpoint_frequency_mass_sum"], 6) + "._"
        )
    lines.append("")
    lines.append("_Breakpoint frequencies shown to 0.01; quantiles from cumulative fractional tie mass._")
    lines.append("")

    lines.append("### 5d. Concavity, slope-after negativity, ties and skipped candidates")
    scalar_rows = []
    for label, key, digs in [
        ("concave_fraction", "concave_fraction", _PROB_DIGITS),
        ("concave_draws", "concave_draws", None),
        ("convex_draws", "convex_draws", None),
        ("p_b2_negative (mean of tie-split negative mass)", "p_b2_negative", _PROB_DIGITS),
        ("fraction_rows_slope_after_negative", "fraction_rows_slope_after_negative", _PROB_DIGITS),
        ("peak_tie_draws", "peak_tie_draws", None),
        ("breakpoint_tie_draws", "breakpoint_tie_draws", None),
        ("draws_with_skipped_candidates", "draws_with_skipped_candidates", None),
        ("skipped_candidate_total", "skipped_candidate_total", None),
        ("peak_mass_sum", "peak_mass_sum", 6),
        ("breakpoint_frequency_mass_sum", "breakpoint_frequency_mass_sum", 6),
    ]:
        row = [label]
        for s in SCHEME_ORDER:
            v = boot[s].get(key)
            if digs is None:
                row.append(fmt_int(v))
            else:
                row.append(fmt_num(v, digs))
        scalar_rows.append(row)
    lines.append(_md_table(["Quantity"] + list(SCHEME_ORDER), scalar_rows))
    lines.append("")
    lines.append("_Probability-like quantities shown to 0.01 (mass sums to 6 decimals); counts are integers._")
    lines.append("")

    lines.append("### 5e. Non-finite draw counts (nan_counts)")
    nan_fields = list(boot["day"]["nan_counts"].keys())
    nan_headers = ["Field"] + list(SCHEME_ORDER)
    nan_rows = []
    for field in nan_fields:
        row = [field]
        for s in SCHEME_ORDER:
            row.append(fmt_int(boot[s]["nan_counts"].get(field)))
        nan_rows.append(row)
    lines.append(_md_table(nan_headers, nan_rows))
    lines.append("")
    lines.append("_Counts are integers (number of draws whose stored value is non-finite)._")
    lines.append("")

    # ------------------------------------------------------------------ 6. Verdict flags and decision
    lines.append("## 6. Verdict flags and decision")
    flag_order = ["A", "B", "C", "D", "E", "X1", "X2", "X3", "X4"]
    flag_rows = []
    for fl in flag_order:
        row = [fl]
        for name in ("flags_day", "flags_block", "flags_block_alt"):
            row.append(fmt_bool(vd[name].get(fl)))
        flag_rows.append(row)
    lines.append(_md_table(["Flag", "day", "block7", "block_alt"], flag_rows))
    lines.append("")
    pq = vd["point_quantities"]
    lines.append(
        "**Decision (final verdict): `" + str(vd["verdict"]) + "`** \u2014 "
        "day-level: `" + str(vd["verdict_day_level"]) + "`; "
        "block-level: `" + str(vd["verdict_block_level"]) + "`; "
        "block_alt (diagnostic only): `" + str(vd["verdict_block_alt_level"]) + "`; "
        "block_sensitivity_disagreement: " + fmt_bool(vd["block_sensitivity_disagreement"]) + "; "
        "block_alt_disagreement: " + fmt_bool(vd["block_alt_disagreement"]) + "; "
        "downgrade_reason: " + (str(vd["downgrade_reason"]) if vd["downgrade_reason"] is not None else "none")
        + "."
    )
    lines.append("")
    lines.append(
        "_Point quantities (pp, 0.01): g1994 " + fmt_num(pq["g1994"], _PP_DIGITS)
        + ", g2009 " + fmt_num(pq["g2009"], _PP_DIGITS)
        + ", g2010 " + fmt_num(pq["g2010"], _PP_DIGITS)
        + ", g2014 " + fmt_num(pq["g2014"], _PP_DIGITS)
        + ", Fp " + fmt_num(pq["Fp"], _PP_DIGITS)
        + ", b2_point " + fmt_num(pq["b2_point"], _SLOPE_DIGITS)
        + "; peak_point_year " + str(pq["peak_point_year"])
        + "; peak_point_window_max " + fmt_num(pq["peak_point_window_max"], _PP_DIGITS)
        + ". Thresholds: " + json.dumps(vd["thresholds"], sort_keys=True) + "._"
    )
    lines.append("")

    # ------------------------------------------------------------------ 7. Context
    lines.append("## 7. Context (2010 vs 2014; descriptive only)")
    ctx_rows = [
        ["Total births", fmt_int(totals["total_2010"]), fmt_int(totals["total_2014"]), fmt_num(totals["pct_change"], 2)],
        ["Weekend per-date mean", fmt_num(weekend_mean["mean_2010"], 1), fmt_num(weekend_mean["mean_2014"], 1), fmt_num(weekend_mean["pct_change"], 2)],
    ]
    for dow in range(1, 8):
        d = per_weekday[str(dow)]
        ctx_rows.append([
            f"{d['name']} per-date mean",
            fmt_num(d["mean_2010"], 1),
            fmt_num(d["mean_2014"], 1),
            fmt_num(d["pct_change"], 2),
        ])
    lines.append(_md_table(["Metric", "2010", "2014", "change (%)"], ctx_rows))
    lines.append("")
    lines.append(
        "_Descriptive context only: the weekday-specific verdict clause (Tue-Thu fall, Sat/Sun rise, "
        "Mon/Fri +/-0.5%) is NOT evaluated here; it belongs to a separate weekday-specific analysis. "
        "Means shown to 1 decimal; percent changes to 2 decimals._"
    )
    lines.append("")

    # ------------------------------------------------------------------ 8. Notes
    lines.append("## 8. Notes")
    if notes.strip():
        lines.append(notes.strip())
    else:
        lines.append("_(no writer notes provided)_")
    lines.append("")

    text = "\n".join(lines)

    path = cfg.ROOT / cfg.REPORT_TABLES_MD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    logger.debug(f"wrote report tables: {path} ({len(text)} chars)")
    return text


# ---------------------------------------------------------------------------
# Writer texts (docs/result_text.json if present) with factual auto fallback
# ---------------------------------------------------------------------------
DATASET_NAME = (
    "FiveThirtyEight CDC/NCHS US births by date 1994-2003 + SSA US births by date "
    "2000-2014 (harmonized national daily series 1994-2014, 7670 dates)"
)


def load_result_texts(path=None):
    """Read optional docs/result_text.json; returns (obj or None, source label)."""
    p = Path(path) if path is not None else (cfg.DOCS_DIR / "result_text.json")
    if not p.exists():
        return None, "auto-fallback"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"docs/result_text.json unreadable ({exc}); using auto-fallback")
        return None, "auto-fallback"
    if not isinstance(obj, dict):
        logger.warning("docs/result_text.json is not a JSON object; using auto-fallback")
        return None, "auto-fallback"
    return obj, "docs/result_text.json"


def _ci_str(stat: dict, digs: int) -> str:
    lo = stat.get("ci_2.5")
    hi = stat.get("ci_97.5")
    return f"[{fmt_num(lo, digs)}, {fmt_num(hi, digs)}]"


def auto_summary_text(point_fits: dict, bootstrap_summary: dict, verdict_doc: dict) -> str:
    """Machine factual one-liner built from numbers (used only if writer text absent)."""
    schemes = bootstrap_summary["schemes"]
    day = schemes["day"]
    block = schemes["block"]
    alt = schemes["block_alt"]
    pq = point_fits["point_quantities_for_verdict"]
    return (
        f"verdict={verdict_doc['verdict']} "
        f"(day-level={verdict_doc['verdict_day_level']}, "
        f"block-level={verdict_doc['verdict_block_level']}, "
        f"block_alt={verdict_doc['verdict_block_alt_level']}); "
        f"day P(peak in 2009-2010)={fmt_num(day['p_peak_2009_2010'], 3)} "
        f"(2009 {fmt_num(day['p_peak_2009'], 3)}, 2010 {fmt_num(day['p_peak_2010'], 3)}); "
        f"vertex median={fmt_num(day['vertex']['median'], 2)} yr CI {_ci_str(day['vertex'], 2)}; "
        f"post-2010 slope median={fmt_num(day['slope_post2010']['median'], 3)} pp/yr "
        f"CI {_ci_str(day['slope_post2010'], 3)}; "
        f"fall 2010-2014 median={fmt_num(day['fall_2010_2014']['median'], 2)} pp "
        f"CI {_ci_str(day['fall_2010_2014'], 2)}; "
        f"concave_fraction={fmt_num(day['concave_fraction'], 2)}; "
        f"p_b2_negative={fmt_num(day['p_b2_negative'], 2)}; "
        f"Fp={fmt_num(pq['Fp'], 2)} pp; b2_point={fmt_num(pq['b2_point'], 3)} pp/yr; "
        f"broken-line best c={point_fits['broken_line']['best_c']}; "
        f"block-level P(peak in 2009-2010)={fmt_num(block['p_peak_2009_2010'], 3)}; "
        f"block_alt P(peak in 2009-2010)={fmt_num(alt['p_peak_2009_2010'], 3)}; "
        f"G1994={fmt_num(pq['g1994'], 2)}%, G2009={fmt_num(pq['g2009'], 2)}%, "
        f"G2010={fmt_num(pq['g2010'], 2)}%, G2014={fmt_num(pq['g2014'], 2)}%"
    )


def auto_answer_text(point_fits: dict, bootstrap_summary: dict, verdict_doc: dict) -> str:
    """Factual auto answer built from numbers (interim fallback if writer text absent)."""
    schemes = bootstrap_summary["schemes"]
    day = schemes["day"]
    block = schemes["block"]
    alt = schemes["block_alt"]
    pq = point_fits["point_quantities_for_verdict"]
    B = bootstrap_summary.get("draws", bootstrap_summary.get("B"))
    seed = bootstrap_summary.get("seed")
    return (
        f"The weekday-weekend per-date birth gap rose from {fmt_num(pq['g1994'], 2)}% in 1994 "
        f"to {fmt_num(pq['g2010'], 2)}% in 2010 ({fmt_num(pq['g2009'], 2)}% in 2009) and fell to "
        f"{fmt_num(pq['g2014'], 2)}% in 2014, a fall of {fmt_num(pq['Fp'], 2)} pp from 2010 to 2014. "
        f"Verdict: {verdict_doc['verdict']} (day-level {verdict_doc['verdict_day_level']}; "
        f"block-level {verdict_doc['verdict_block_level']}; block_alt diagnostic "
        f"{verdict_doc['verdict_block_alt_level']}). "
        f"Day-level bootstrap (B={B}, seed={seed}): P(peak in 2009-2010)="
        f"{fmt_num(day['p_peak_2009_2010'], 3)} (2009 {fmt_num(day['p_peak_2009'], 3)}, "
        f"2010 {fmt_num(day['p_peak_2010'], 3)}); vertex median {fmt_num(day['vertex']['median'], 3)} yr "
        f"CI {_ci_str(day['vertex'], 3)}; post-2010 slope median {fmt_num(day['slope_post2010']['median'], 3)} "
        f"pp/yr CI {_ci_str(day['slope_post2010'], 3)}; fall 2010-2014 median "
        f"{fmt_num(day['fall_2010_2014']['median'], 3)} pp CI {_ci_str(day['fall_2010_2014'], 3)}; "
        f"concave fraction {fmt_num(day['concave_fraction'], 3)}; P(slope_after<0) "
        f"{fmt_num(day['p_b2_negative'], 3)}. "
        f"Block-level bootstrap (block7): P(peak in 2009-2010)={fmt_num(block['p_peak_2009_2010'], 3)}; "
        f"vertex median {fmt_num(block['vertex']['median'], 3)} yr CI {_ci_str(block['vertex'], 3)}; "
        f"post-2010 slope median {fmt_num(block['slope_post2010']['median'], 3)} pp/yr "
        f"CI {_ci_str(block['slope_post2010'], 3)}; fall median {fmt_num(block['fall_2010_2014']['median'], 3)} pp "
        f"CI {_ci_str(block['fall_2010_2014'], 3)}. "
        f"Block_alt diagnostic (complete Mon-Sun weeks): verdict {verdict_doc['verdict_block_alt_level']}, "
        f"P(peak in 2009-2010)={fmt_num(alt['p_peak_2009_2010'], 3)}. "
        f"Weekday-specific clause not evaluated (descriptive weekday context only)."
    )


def resolve_texts(point_fits: dict, bootstrap_summary: dict, verdict_doc: dict, path=None) -> dict:
    """Resolve reader-facing strings from docs/result_text.json or factual auto fallback."""
    writer, source = load_result_texts(path)
    auto_summary = auto_summary_text(point_fits, bootstrap_summary, verdict_doc)
    auto_answer = auto_answer_text(point_fits, bootstrap_summary, verdict_doc)
    c_best = point_fits["broken_line"]["best_c"]
    defaults = {
        "summary": auto_summary,
        "answer": auto_answer,
        "report_title": "Weekday\u2013weekend US birth gap turning-point experiment \u2014 report tables",
        "dataset_name": DATASET_NAME,
        "report_preface": "",
        "report_notes": "",
        "figure_title": "US weekday-weekend birth gap, 1994-2014",
        "figure_xlabel": "Year",
        "figure_ylabel": "Weekday-weekend gap G (%)",
        "figure_error_label": (
            "Shaded band: per-year 2.5-97.5 percentile of day-level bootstrap G"
        ),
        "observed_label": "Observed gap G",
        "bootstrap_label": "Bootstrap median G",
        "straight_label": "Straight line (no turn)",
        "quadratic_label": "Quadratic",
        "broken_label": f"Broken line (c={int(c_best)})",
    }
    if writer is None:
        out = dict(defaults)
        out["text_source"] = source
        return out

    def pick(key, default):
        v = writer.get(key, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
        return default

    out = {k: pick(k, v) for k, v in defaults.items()}
    out["text_source"] = source
    return out


# ---------------------------------------------------------------------------
# metadata.anchors block and verdict_definition
# ---------------------------------------------------------------------------
_ANCHOR_YEAR_KEYS = [
    "n_dates", "n_weekday", "n_weekend", "total_births", "weekday_total", "weekend_total",
    "W", "E", "G", "sd_weekday", "sd_weekend", "se_diff",
    "sd_weekday_pop", "sd_weekend_pop", "se_diff_pop",
]


def _anchors_block(annual, point_fits, calibration, weekday_context) -> dict:
    by_year = {int(d["year"]): d for d in annual}
    anchors = {}
    for y in (1994, 2009, 2010, 2014):
        d = by_year[y]
        anchors[str(y)] = {k: d[k] for k in _ANCHOR_YEAR_KEYS}
    anchors["sd_ddof_note"] = (
        "sd_weekday, sd_weekend, se_diff use ddof=1 (primary per plan); "
        "sd_weekday_pop, sd_weekend_pop, se_diff_pop use ddof=0 and match the quoted "
        "968.1/586.0/83.0 reference for 2010; see deviations"
    )
    anchors["calibration_overlap_abs_diff"] = [float(r["abs_diff"]) for r in calibration]
    st = point_fits["straight_line"]
    qd = point_fits["quadratic"]
    bd = point_fits["broken_line"]
    post = point_fits["post_2010_slope"]
    anchors["model_fits"] = {
        "straight_slope_pp_per_year": st["slope_pp_per_year"],
        "straight_intercept_u_pp": st["intercept_u_pp"],
        "straight_SSE": st["SSE"],
        "straight_R2": st["R2"],
        "quadratic_intercept_u_pp": qd["intercept_u_pp"],
        "quadratic_linear_b": qd["linear_b"],
        "quadratic_q": qd["quadratic_q"],
        "quadratic_vertex_year": qd["vertex_year"],
        "quadratic_concave": qd["concave"],
        "quadratic_fitted_at_vertex_pp": qd["fitted_at_vertex_pp"],
        "quadratic_SSE": qd["SSE"],
        "quadratic_R2": qd["R2"],
        "broken_best_c": bd["best_c"],
        "broken_level_at_break_pp": bd["level_at_break_pp"],
        "broken_slope_before_pp_per_year": bd["slope_before_pp_per_year"],
        "broken_slope_after_pp_per_year": bd["slope_after_pp_per_year"],
        "broken_SSE": bd["SSE"],
        "broken_R2": bd["R2"],
        "post_2010_slope_pp_per_year": post["slope_pp_per_year"],
        "post_2010_SSE": post["SSE"],
    }
    anchors["endpoint_differences"] = point_fits["endpoint_differences"]
    anchors["peak_point"] = point_fits["peak_point"]
    anchors["context"] = {
        "weekend_mean_2010": weekday_context["weekend_mean"]["mean_2010"],
        "weekend_mean_2014": weekday_context["weekend_mean"]["mean_2014"],
        "weekend_mean_pct_change": weekday_context["weekend_mean"]["pct_change"],
        "total_2010": weekday_context["totals"]["total_2010"],
        "total_2014": weekday_context["totals"]["total_2014"],
        "total_pct_change": weekday_context["totals"]["pct_change"],
        "weekday_pct_change_by_name": {
            cfg.WEEKDAY_NAMES[int(k)]: weekday_context["per_weekday_2010_2014"][k]["pct_change"]
            for k in sorted(weekday_context["per_weekday_2010_2014"], key=lambda x: int(x))
        },
    }
    return anchors


def _verdict_definition() -> dict:
    return {
        "rule": (
            "if any X1-X4 -> contradicted; elif A and B and C and D and E -> reversal_supported; "
            "elif Fp < 1.0 -> no_material_difference; else -> cannot_tell"
        ),
        "thresholds": dict(bg_verdict.THRESHOLDS),
        "flags": {
            "A": "p_peak_2009_2010 >= 0.5",
            "B": "vertex CI [ci_2.5, ci_97.5] intersects [2009, 2010] and concave_fraction >= 0.5",
            "C": "slope_post2010 ci_97.5 < 0.0",
            "D": "Fp = G2010 - G2014 >= 1.0 and fall_2010_2014 ci_2.5 > 0.0",
            "E": "b2_point < 0.0 and p_b2_negative >= 0.5",
            "X1": "g2014 >= max(g2009, g2010)",
            "X2": "slope_post2010 ci_2.5 >= 0.0",
            "X3": "b2_point >= 0.0",
            "X4": "fall_2010_2014 ci_97.5 <= 0.0",
        },
        "grid_min_years": 21,
        "notes": (
            "Point values g2009/g2010/g2014/b2_point come from the harmonized annual series and "
            "broken-line fit; boot percentiles come from day/block/block_alt bootstrap summaries. "
            "block_alt is diagnostic only and never changes the final verdict."
        ),
    }


# ---------------------------------------------------------------------------
# Full schema-compliant output (root keys ONLY metadata and datasets)
# ---------------------------------------------------------------------------
def build_full_method_out(
    *,
    annual: list,
    point_fits: dict,
    bootstrap_summary: dict,
    verdict_doc: dict,
    calibration: list,
    weekday_context: dict,
    provenance: dict,
    texts: dict,
    checks: list,
    deviations: list,
    fingerprint: str,
    fingerprint_iso: str,
    runtime_seconds: dict,
    hardware: dict,
    numpy_version: str = None,
    python_version: str = None,
    results_paths: list = None,
) -> dict:
    """Assemble full_method_out.json with ONLY root keys metadata and datasets."""
    if numpy_version is None:
        import numpy as np
        numpy_version = np.__version__
    if python_version is None:
        python_version = platform.python_version()

    schemes = bootstrap_summary["schemes"]
    day = schemes["day"]
    pq = point_fits["point_quantities_for_verdict"]
    cal_diffs = [float(r["abs_diff"]) for r in calibration]
    cal_min = float(min(cal_diffs)) if cal_diffs else None
    cal_max = float(max(cal_diffs)) if cal_diffs else None
    cal_within = bool(all(0.16 <= d <= 0.28 for d in cal_diffs)) if cal_diffs else False
    calibration_overlap = {
        "source": "CDC NCHS rows vs SSA rows, same years 2000-2003, same annual G definition",
        "rows": [
            {"year": int(r["year"]), "G_cdc": float(r["G_cdc"]), "G_ssa": float(r["G_ssa"]),
             "abs_diff": float(r["abs_diff"])}
            for r in calibration
        ],
        "abs_diff_min": cal_min,
        "abs_diff_max": cal_max,
        "band": [0.16, 0.28],
        "all_within_band": cal_within,
        "residual_gap_note": (
            "CDC-2000-2003 vs SSA differences are 0.1610-0.2800 pp; harmonized series uses "
            "CDC 1994-1999 and SSA 2000-2014 (SSA is the primary 2000-2003 source)."
        ),
    }

    weekday_clause = {
        "evaluated": False,
        "note": (
            "Weekday-specific verdict clause belongs to a separate weekday-specific analysis and is "
            "not evaluated here; weekday per-date means 2010->2014 are descriptive context only."
        ),
        "conditions_not_evaluated": list(
            verdict_doc["weekday_specific_clause"]["conditions_not_evaluated"]
        ),
    }

    if results_paths is None:
        results_paths = [
            cfg.ANNUAL_SERIES_CSV,
            cfg.CALIBRATION_CSV,
            cfg.POINT_FITS_JSON,
            cfg.ANCHOR_CHECKS_JSON,
            cfg.BOOTSTRAP_DRAWS_DAY_CSV,
            cfg.BOOTSTRAP_DRAWS_BLOCK_CSV,
            cfg.BOOTSTRAP_DRAWS_BLOCK_ALT_CSV,
            cfg.BOOTSTRAP_SUMMARY_JSON,
            cfg.VERDICT_JSON,
            cfg.REPORT_TABLES_MD,
            cfg.GAP_SERIES_SPEC_JSON,
        ]

    paths = {
        "results": list(results_paths),
        "method": "method.py",
        "report": cfg.REPORT_TABLES_MD,
        "figure": "results/gap_series.png",
        "figure_pdf": "results/gap_series.pdf",
        "figure_spec": cfg.GAP_SERIES_SPEC_JSON,
        "provenance": cfg.PROVENANCE_JSON,
        "root_output": cfg.FULL_METHOD_OUT_JSON,
    }

    metadata = {
        "method_name": "weekend_birth_gap_turning_point_bootstrap",
        "question": cfg.QUESTION,
        "user_request_question": cfg.USER_REQUEST_QUESTION,
        "summary": str(texts["summary"]),
        "text_source": str(texts["text_source"]),
        "verdict": str(verdict_doc["verdict"]),
        "verdict_definition": _verdict_definition(),
        "anchors": _anchors_block(annual, point_fits, calibration, weekday_context),
        "point_fits": point_fits,
        "bootstrap_summary": bootstrap_summary,
        "verdict_details": verdict_doc,
        "calibration_overlap": calibration_overlap,
        "weekday_specific_clause": weekday_clause,
        "checks": checks,
        "deviations": deviations,
        "provenance": provenance,
        "sample_fingerprint": str(fingerprint),
        "sample_fingerprint_format": (
            "sorted newline-joined 'year,month,date_of_month' ids of all 7670 harmonized daily rows"
        ),
        "sample_fingerprint_iso": str(fingerprint_iso),
        "sample_fingerprint_iso_format": (
            "sorted newline-joined ISO 'YYYY-MM-DD' dates of all 7670 harmonized daily rows"
        ),
        "numpy_version": str(numpy_version),
        "python_version": str(python_version),
        "runtime_seconds": dict(runtime_seconds),
        "hardware": hardware,
        "paths": paths,
        "upload_ignore_regexes": list(cfg.UPLOAD_IGNORE_REGEXES),
        "results_mirror": {
            "annual_series": annual,
            "point_fits": point_fits,
            "verdict": verdict_doc,
            "bootstrap_summaries": schemes,
        },
    }

    peak_point = point_fits["peak_point"]
    pq = point_fits["point_quantities_for_verdict"]
    straight = point_fits["straight_line"]
    quad = point_fits["quadratic"]
    broken = point_fits["broken_line"]
    post = point_fits["post_2010_slope"]
    ends = point_fits["endpoint_differences"]
    harmonized_dates = sum(int(r["n_dates"]) for r in annual)
    year_lo = min(int(r["year"]) for r in annual)
    year_hi = max(int(r["year"]) for r in annual)
    peak_year = int(peak_point["point_peak_year"])

    example = {
        "input": cfg.QUESTION,
        "output": str(texts["answer"]),
        "predict_verdict": str(verdict_doc["verdict"]),
        "predict_verdict_day_level": str(verdict_doc["verdict_day_level"]),
        "predict_verdict_block_level": str(verdict_doc["verdict_block_level"]),
        "predict_peak_window": f"{peak_year - 1}-{peak_year}",
        "predict_fall_2010_2014_pp": fmt_num(pq["Fp"], 2),
        "predict_post2010_slope_pp_per_year": fmt_num(post["slope_pp_per_year"], 3),
        "predict_p_peak_2009_2010": fmt_num(day["p_peak_2009_2010"], 2),
        "metadata_year_range": f"{year_lo}-{year_hi}",
        "metadata_n_harmonized_rows": str(harmonized_dates),
        "metadata_weekday_specific_clause": "not evaluated (separate weekday-specific analysis)",
    }

    examples = [example]
    examples.append({
        "input": (f"What did the straight line with no turning point, fitted to all {len(annual)} yearly "
                  f"gap values over {year_lo}-{year_hi}, find?"),
        "output": (f"The straight-line fit has slope {fmt_num(straight['slope_pp_per_year'], 3)} pp/yr, "
                   f"SSE {fmt_num(straight['SSE'], 2)}, R2 {fmt_num(straight['R2'], 3)} and "
                   f"AICc {fmt_num(straight['AICc'], 2)}. It has no turning point and serves as the baseline."),
        "predict_straight_slope_pp_per_year": fmt_num(straight["slope_pp_per_year"], 3),
        "predict_straight_sse": fmt_num(straight["SSE"], 2),
        "predict_straight_r2": fmt_num(straight["R2"], 3),
        "predict_straight_aicc": fmt_num(straight["AICc"], 2),
        "metadata_method": "straight_line_ols_no_turn",
    })
    examples.append({
        "input": (f"What did the downward-bending curve fitted to the {len(annual)} yearly gap values find "
                  f"about its lowest/highest turning year?"),
        "output": (f"The quadratic fit is {'concave' if quad['concave'] else 'not concave'} "
                   f"(quadratic coefficient q = {fmt_num(quad['quadratic_q'], 4)}), with vertex at year "
                   f"{fmt_num(quad['vertex_year'], 3)} and fitted gap {fmt_num(quad['fitted_at_vertex_pp'], 2)} pp "
                   f"there. SSE {fmt_num(quad['SSE'], 3)}, R2 {fmt_num(quad['R2'], 3)}, "
                   f"AICc {fmt_num(quad['AICc'], 2)}."),
        "predict_quad_vertex_year": fmt_num(quad["vertex_year"], 3),
        "predict_quad_fitted_at_vertex_pp": fmt_num(quad["fitted_at_vertex_pp"], 2),
        "predict_quad_concave": str(bool(quad["concave"])),
        "predict_quad_aicc": fmt_num(quad["AICc"], 2),
        "metadata_method": "quadratic_in_u_concave",
    })
    cand_years = broken.get("candidate_years") or []
    c_span = f"{min(cand_years)}-{max(cand_years)}" if cand_years else "the candidate grid"
    tied = ", ".join(str(int(c)) for c in broken.get("tied_c", []))
    examples.append({
        "input": (f"What did the continuous line bent at one year, with the bend year searched over "
                  f"{c_span}, find?"),
        "output": (f"The one-break broken line prefers break year {fmt_plain_int(broken.get('best_c'))} "
                   f"(tied break years: {tied or 'none'}); level at the break "
                   f"{fmt_num(broken.get('level_at_break_pp'), 2)} pp, slope before "
                   f"{fmt_num(broken.get('slope_before_pp_per_year'), 3)} pp/yr, slope after "
                   f"{fmt_num(broken.get('slope_after_pp_per_year'), 3)} pp/yr; SSE "
                   f"{fmt_num(broken.get('SSE'), 3)}, R2 {fmt_num(broken.get('R2'), 3)}, "
                   f"AICc {fmt_num(broken.get('AICc'), 2)}."),
        "predict_broken_best_c": fmt_plain_int(broken.get("best_c")),
        "predict_broken_slope_before_pp_per_year": fmt_num(broken.get("slope_before_pp_per_year"), 3),
        "predict_broken_slope_after_pp_per_year": fmt_num(broken.get("slope_after_pp_per_year"), 3),
        "predict_broken_sse": fmt_num(broken.get("SSE"), 3),
        "metadata_method": "continuous_one_break_broken_line",
    })
    examples.append({
        "input": ("What did the straight trend fitted only to the 2010-2014 yearly gap values find?"),
        "output": (f"The 2010-2014 linear fit (n = {int(post['n'])}) has slope "
                   f"{fmt_num(post['slope_pp_per_year'], 3)} pp/yr, intercept at year 2012 "
                   f"{fmt_num(post['intercept_at_2012_pp'], 2)} pp, SSE {fmt_num(post['SSE'], 3)} and "
                   f"R2 {fmt_num(post['R2'], 3)}."),
        "predict_post2010_slope_pp_per_year": fmt_num(post["slope_pp_per_year"], 3),
        "predict_post2010_sse": fmt_num(post["SSE"], 3),
        "predict_post2010_r2": fmt_num(post["R2"], 3),
        "metadata_method": "post_2010_linear",
    })
    endpoint_part = "; ".join(
        f"{key} = {fmt_num(value, 3)} pp" for key, value in ends.items() if isinstance(value, (int, float))
    )
    examples.append({
        "input": ("What are the raw endpoint differences among the 1994, 2009, 2010 and 2014 yearly gap values?"),
        "output": f"Raw endpoint differences: {endpoint_part}.",
        "predict_fall_2010_2014_pp": fmt_num(ends["fall_2010_to_2014_pp"], 3),
        "predict_rise_1994_2014_pp": fmt_num(ends["d_1994_to_2014"], 3),
        "metadata_method": "raw_endpoint_differences",
    })

    def _boot_example(name, label, input_text):
        b = schemes[name]
        v = b["vertex"]; sp = b["slope_post2010"]; fa = b["fall_2010_2014"]
        out = (f"{label} bootstrap on the harmonized yearly series ({int(bootstrap_summary.get('B', b.get('n_draws') or 0))} "
               f"draws, seed {bootstrap_summary.get('seed')}): mean peak-year probability for 2009-2010 is "
               f"{fmt_num(b['p_peak_2009_2010'], 3)} (2009 {fmt_num(b['p_peak_2009'], 3)}, 2010 "
               f"{fmt_num(b['p_peak_2010'], 3)}); concave fraction {fmt_num(b['concave_fraction'], 3)}; vertex "
               f"median year {fmt_num(v['median'], 3)}, 2.5-97.5% interval [{fmt_num(v['ci_2.5'], 2)}, "
               f"{fmt_num(v['ci_97.5'], 2)}]; post-2010 slope median {fmt_num(sp['median'], 3)} pp/yr, interval "
               f"[{fmt_num(sp['ci_2.5'], 3)}, {fmt_num(sp['ci_97.5'], 3)}]; fall median {fmt_num(fa['median'], 3)} pp, "
               f"interval [{fmt_num(fa['ci_2.5'], 3)}, {fmt_num(fa['ci_97.5'], 3)}]; probability negative "
               f"post-break slope {fmt_num(b.get('p_b2_negative'), 3)}.")
        ex = {
            "input": input_text,
            "output": out,
            "predict_scheme_p_peak_2009_2010": fmt_num(b["p_peak_2009_2010"], 3),
            "predict_scheme_vertex_median_year": fmt_num(v["median"], 3),
            "predict_scheme_post2010_slope_median_pp_per_year": fmt_num(sp["median"], 3),
            "predict_scheme_fall_median_pp": fmt_num(fa["median"], 3),
            "metadata_bootstrap_scheme": name,
        }
        return ex

    examples.append(_boot_example("day", "Day-level date resampling",
        "Run the day-level bootstrap on the harmonized yearly weekday-weekend gap series with seed 12345 and B=2000."))
    examples.append(_boot_example("block", "Seven-day-block resampling",
        "Run the seven-day-block bootstrap on the harmonized yearly weekday-weekend gap series with seed 12345 and B=2000."))
    examples.append(_boot_example("block_alt", "Complete-week diagnostic",
        "Run the complete-week diagnostic resampling on the harmonized yearly weekday-weekend gap series with seed 12345 and B=2000."))

    cal_rows = "; ".join(
        f"{int(r['year'])}: CDC G {fmt_num(r['G_cdc'], 3)}%, SSA G {fmt_num(r['G_ssa'], 3)}%, "
        f"|difference| {fmt_num(r['abs_diff'], 4)} pp" for r in calibration
    )
    cal_years = sorted(int(r["year"]) for r in calibration)
    cal_span = f"{cal_years[0]}-{cal_years[-1]}" if cal_years else "none"
    examples.append({
        "input": f"Compare the CDC/NCHS and SSA annual weekday-weekend gaps on their {cal_span} overlap.",
        "output": (f"On the {len(calibration)}-year CDC-SSA overlap ({cal_span}), {cal_rows}. Absolute differences "
                   f"range {fmt_num(cal_min, 4)} to {fmt_num(cal_max, 4)} pp; all inside the calibration band "
                   f"[0.16, 0.28] pp: {str(cal_within)}."),
        "predict_calibration_abs_diff_min_pp": fmt_num(cal_min, 4),
        "predict_calibration_abs_diff_max_pp": fmt_num(cal_max, 4),
        "predict_calibration_all_within_band": str(cal_within),
        "metadata_method": "cdc_ssa_calibration_overlap",
    })
    for row in annual:
        y = int(row["year"])
        examples.append({
            "input": f"For {y}, what were the weekday and weekend average birth counts per date and the resulting gap?",
            "output": (f"In {y}, with {fmt_int(row.get('n_dates'))} dates ({fmt_int(row.get('n_weekday'))} weekday dates and "
                      f"{fmt_int(row.get('n_weekend'))} weekend dates), weekday dates averaged {fmt_num(row.get('W'), 2)} "
                      f"births per date and weekend dates averaged {fmt_num(row.get('E'), 2)} births per date; "
                      f"the weekday-weekend birth gap was {fmt_num(row.get('G'), 2)}% and total births were "
                      f"{fmt_int(row.get('total_births'))}."),
            "predict_year_gap_pct": fmt_num(row["G"], 2),
            "predict_year_weekday_mean_births_per_date": fmt_num(row["W"], 2),
            "predict_year_weekend_mean_births_per_date": fmt_num(row["E"], 2),
            "metadata_year": str(y),
            "metadata_method": "annual_series_year",
        })
    for r in calibration:
        y = int(r["year"])
        examples.append({
            "input": f"For the CDC-SSA overlap year {y}, what were each source's annual weekday-weekend birth gap and their difference?",
            "output": (f"In {y}, CDC/NCHS gave a weekday-weekend birth gap of {fmt_num(r['G_cdc'], 3)}% and SSA gave "
                      f"{fmt_num(r['G_ssa'], 3)}%; the absolute difference was {fmt_num(r['abs_diff'], 4)} percentage points."),
            "predict_calibration_year_abs_diff_pp": fmt_num(r["abs_diff"], 4),
            "predict_calibration_year_G_cdc_pct": fmt_num(r["G_cdc"], 3),
            "predict_calibration_year_G_ssa_pct": fmt_num(r["G_ssa"], 3),
            "metadata_year": str(y),
            "metadata_method": "calibration_overlap_year",
        })
    day_ci = schemes["day"].get("per_year_g_ci") or {}
    for key in sorted(day_ci, key=lambda k: int(k)):
        y = int(key); ci = day_ci[key]
        examples.append({
            "input": f"What did the day-level bootstrap estimate for the {y} annual weekday-weekend birth gap?",
            "output": (f"Day-level bootstrap (seed {bootstrap_summary.get('seed')}, "
                      f"{int(bootstrap_summary.get('B', bootstrap_summary.get('draws') or 0))} draws) for {y}: "
                      f"median yearly gap {fmt_num(ci.get('median'), 3)}%, 2.5-97.5% interval "
                      f"[{fmt_num(ci.get('ci_2.5'), 3)}, {fmt_num(ci.get('ci_97.5'), 3)}]."),
            "predict_day_bootstrap_year_median_pct": fmt_num(ci.get("median"), 3),
            "predict_day_bootstrap_year_ci_2_5_pct": fmt_num(ci.get("ci_2.5"), 3),
            "predict_day_bootstrap_year_ci_97_5_pct": fmt_num(ci.get("ci_97.5"), 3),
            "metadata_year": str(y),
            "metadata_bootstrap_scheme": "day_per_year",
        })

    return {
        "metadata": metadata,
        "datasets": [
            {
                "dataset": str(texts["dataset_name"]),
                "examples": examples,
            }
        ],
    }
