"""Assemble and write the canonical results/ bundle (raw CSV/JSON, verdict sheet, baseline)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.config import (
    CDC_URL,
    COMPARISON_BASE_YEAR,
    COMPARISON_END_YEAR,
    DATA_PROVENANCE_NOTE,
    HOLIDAY_RULES_TEXT,
    LIMIT_FACTS,
    OUT_OF_HOSPITAL_CONTEXT_2009,
    OUT_OF_HOSPITAL_CONTEXT_2014,
    OUT_OF_HOSPITAL_PCT_CHANGE,
    REPORTING_PRECISION,
    SCOPE_CAVEATS,
    SSA_URL,
    THRESHOLDS,
    VERDICT_LABELS,
)
from src.holidays import holiday_weekday_changes
from src.results_export import (
    annual_csv_rows,
    gap_decomposition_wide_row,
    group_csv_rows,
    harmonization_payload,
    holiday_csv_rows,
    reporting_values_payload,
    weekday_csv_rows,
    write_csv,
    write_json,
)
from src.verdict import render_verdict_text


def piece_fingerprint(rows_by_year: dict[int, list[Any]], years: tuple[int, int]) -> str:
    """SHA-256 of sorted ISO date IDs for the compared year slices joined by newline (no trailing newline)."""
    ids: list[str] = []
    for y in years:
        ids.extend(r.iso for r in rows_by_year[int(y)])
    ids.sort()
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _paper_summary(res: dict[str, Any], base_year: int) -> dict[str, Any]:
    """Compact bootstrap-summary section for one base->2014 pair (stats + metadata, no raw points)."""
    return {
        "base_year": base_year, "end_year": 2014, "seed": res["seed"], "bootstrap_draws": res["bootstrap_draws"],
        "primary_method": "day_level",
        "block_confirmation_method": "seven_day_block_whole_shared_trimmed",
        "day_level": {
            "design": res["day_level"]["design"],
            "counts_by_year": res["day_level"]["counts_by_year"],
            "n_by_year_dow": res["day_level"]["n_by_year_dow"],
            "rng_note": res["day_level"]["rng_note"],
            "draw_bundle_digest_sha256": res["day_level"]["draw_bundle_digest_sha256"],
            "stats": res["day_level"]["stats"],
        },
        "block_level": {
            "design": res["block_level"]["design"],
            "counts_by_year": res["block_level"]["counts_by_year"],
            "block_infos": res["block_level"]["block_infos"],
            "dec31_dropped_dates": res["block_level"]["dec31_dropped_dates"],
            "draw_counts_per_group_base": res["block_level"]["draw_counts_per_group_base"],
            "rng_note": res["block_level"]["rng_note"],
            "draw_bundle_digest_sha256": res["block_level"]["draw_bundle_digest_sha256"],
            "stats": res["block_level"]["stats"],
        },
        "diagnostics": {
            k: {
                "method": v["method"], "is_diagnostic": True, "never_drives_verdict": True,
                "seed": v["seed"], "bootstrap_draws": v["bootstrap_draws"],
                "counts_by_year_or_info": v.get("counts_by_year", v.get("counts_info")),
                "block_infos": v.get("block_infos"),
                "rng_note": v["rng_note"], "draw_bundle_digest_sha256": v["draw_bundle_digest_sha256"],
                "stats": v["stats"],
                "verdict_stratum": v.get("verdict_stratum"),
            }
            for k, v in res["diagnostics"].items()
        },
        "determinism": res["determinism"],
    }


def write_core_results(results_dir: Path, rows_by_year: dict[int, list[Any]],
                       cdc: Any, ssa: Any, harm: dict[str, Any], annual_rows: list[dict[str, Any]],
                       overlap: dict[str, Any], holiday_profiles: dict[int, dict[str, Any]],
                       primary: dict[str, Any], baseline: dict[str, Any],
                       contrast: dict[str, Any]) -> dict[str, Any]:
    """Write every planned raw results file (checks and recheck JSON are added later)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    cmp_years = (int(COMPARISON_BASE_YEAR), int(COMPARISON_END_YEAR))
    fp_primary = piece_fingerprint(rows_by_year, (2009, 2014))
    fp_baseline = piece_fingerprint(rows_by_year, cmp_years)
    fp_2009_2010 = piece_fingerprint(rows_by_year, (2009, 2010))
    fp_2009_2010_2014 = piece_fingerprint(rows_by_year, (2009, 2010, 2014))

    # CSV files (raw full-precision floats)
    wk_rows, wk_cols = weekday_csv_rows(primary)
    write_csv(results_dir / "weekday_changes_2009_2014.csv", wk_rows, wk_cols)
    gr_rows, gr_cols = group_csv_rows(primary)
    write_csv(results_dir / "group_changes_2009_2014.csv", gr_rows, gr_cols)
    gap_row, gap_cols = gap_decomposition_wide_row(primary)
    write_csv(results_dir / "gap_decomposition_2009_2014.csv", [gap_row], gap_cols)
    annual_rows_csv, annual_cols = annual_csv_rows(annual_rows)
    write_csv(results_dir / "annual_gap_series.csv", annual_rows_csv, annual_cols)
    hol_rows, hol_cols = holiday_csv_rows(rows_by_year, holiday_profiles)
    write_csv(results_dir / "holiday_excluded_2009_2014.csv", hol_rows, hol_cols)

    # Holiday-exclusion JSON (descriptive only, no verdict effect)
    hc09 = holiday_weekday_changes({2009: rows_by_year[2009], 2014: rows_by_year[2014]}, 2009, 2014)
    hc10 = holiday_weekday_changes({2010: rows_by_year[2010], 2014: rows_by_year[2014]}, 2010, 2014)
    holiday_payload = {
        "rules": HOLIDAY_RULES_TEXT,
        "rules_note": "Sunday-to-Monday observed substitutes only for Jul 4 / Nov 11; Saturday holidays stay at actual date; "
                      "2010 has 11 removed dates (Jul4 Sun + Jul5 Mon substitute; Dec25 Sat), 2009 10 (Jul4 Sat no substitute), 2014 10 weekday dates",
        "profiles": {
            str(y): holiday_profiles[y] for y in (2009, 2010, 2014)
        },
        "removed_counts": {
            str(y): {"holidays_removed": int(holiday_profiles[y]["holidays_removed"]),
                     "removed_weekday_count": int(holiday_profiles[y]["removed_weekday_count"]),
                     "removed_weekend_count": int(holiday_profiles[y]["removed_weekend_count"]),
                     "removed_total_count": int(holiday_profiles[y]["removed_total_count"])}
            for y in (2009, 2010, 2014)
        },
        "holiday_excluded_changes_2009_2014": hc09,
        "holiday_excluded_changes_2010_2014": hc10,
        "note": "descriptive point-only holiday-excluded secondary table; no bootstrap interval, no verdict effect, "
                "verdict and precedence computed on full un-excluded data",
    }
    write_json(results_dir / "holiday_exclusion.json", holiday_payload)

    # Harmonization checks payload
    harmon_payload = harmonization_payload(cdc, ssa, harm, rows_by_year, overlap, annual_rows)
    harmon_payload["piece_fingerprints"] = {
        "2009+2014_730_dates": fp_primary,
        "2010+2014_730_dates": fp_baseline,
        "2009+2010_730_dates": fp_2009_2010,
        "2009+2010+2014_1095_dates": fp_2009_2010_2014,
        "definition": "SHA-256 over sorted ISO date IDs of the selected year slices joined by newline, no trailing newline",
    }
    write_json(results_dir / "harmonization_checks.json", harmon_payload)

    # Bootstrap summary JSON: both strata full stats, diagnostics, digests, determinism, baseline section.
    bootstrap_summary = {
        "format": "birthgap_2009_anchor_bootstrap_summary_v1",
        "seed": int(primary["seed"]), "bootstrap_draws": int(primary["bootstrap_draws"]),
        "rng": "numpy.random.default_rng(12345), fresh generator per resampling method",
        "sample_fingerprint": fp_primary,
        "sample_fingerprint_definition": "SHA-256 over sorted ISO date IDs 2009-01-01..2009-12-31 and 2014-01-01..2014-12-31 joined by newline, no trailing newline (730 dates)",
        "harmonized_fingerprint": harm["fingerprint"],
        "summary_conventions": {
            "interval": "95% percentile interval from np.percentile(draws,[2.5,97.5])",
            "se": "bootstrap SE ddof=1 reported as bootstrap_se/bootstrap_se_ddof1; ddof=0 also recorded",
            "probabilities": "prob_gt_zero, prob_lt_zero, prob_le_minus_2pct, prob_ge_plus_2pct, prob_ge_plus_1pt, prob_le_minus_1pt recorded",
            "point_estimate": "observed point estimate reported separately from draw median; point_in_interval flag",
            "finite_count": "expected B=2000 for every statistic; nan_count/inf_count recorded",
            "uniform_proportional_delta": "all draws 0 by construction; point_estimate 0; interval [0,0]",
        },
        "primary_2009_anchor": _paper_summary(primary, 2009),
        "comparison_baseline_2010_anchor": _paper_summary(baseline, 2010),
        "diagnostic_note": "block_leftover_shared, block_independent_columns_dep1_style and day_pooled_261_weekend_104 are diagnostics only and never drive the verdict",
    }
    write_json(results_dir / "bootstrap_summary.json", bootstrap_summary)

    # Verdict JSON + plain-text verdict sheet
    verdict_obj = primary["verdict"]
    baseline_verdict_obj = baseline["verdict"]
    verdict_json = {
        "format": "birthgap_2009_anchor_verdict_v1",
        "rule_text": verdict_obj["rule_text"],
        "threshold_text": verdict_obj["threshold_text"],
        "precedence_text": verdict_obj["precedence_text"],
        "thresholds": THRESHOLDS,
        "verdict_labels": VERDICT_LABELS,
        "thresholds_note": "unchanged from the declared 2010-anchor dependency; only thresholds, seed 12345 and B=2000 are fixed",
        "verdict_final": verdict_obj["effective_verdict"],
        "verdict_day_level": verdict_obj["verdict_day_level"],
        "verdict_block": verdict_obj["verdict_block"],
        "block_confirms_boolean": verdict_obj["block_confirms_boolean"],
        "verdict_sensitivity_dependent": verdict_obj["verdict_sensitivity_dependent"],
        "block_disagreement": verdict_obj["block_disagreement"],
        "effective_verdict": verdict_obj["effective_verdict"],
        "overlap_note": verdict_obj["overlap_note"],
        "primary": verdict_obj,
        "comparison_baseline": baseline_verdict_obj,
        "baseline_verdict_final": baseline_verdict_obj["effective_verdict"],
        "baseline_note": "comparison baseline 2010-anchor re-derived side by side in this pipeline with same formulas/thresholds/seed/B; "
                         "day-level reproduces dependency art_uKqdHV77qYfV expected_weekday_redistribution; protocol whole-block shared "
                         "also expected; dependency-style diagnostic B matches quoted dep1 block intervals",
    }
    write_json(results_dir / "verdict.json", verdict_json)
    (results_dir / "verdict.txt").write_text(render_verdict_text(verdict_obj, baseline_verdict_obj), encoding="utf-8")

    # Baseline comparison JSON (full baseline recomputation + headline reference contrast)
    baseline_payload = {
        "baseline_name": "2010-anchor weekday/weekend birth-gap comparison (dependency art_uKqdHV77qYfV) re-derived side by side",
        "baseline_base_year": int(COMPARISON_BASE_YEAR), "baseline_end_year": int(COMPARISON_END_YEAR),
        "baseline_sample_fingerprint": fp_baseline,
        "note": "side-by-side baseline comparison in the same pipeline with unchanged formulas, thresholds, seed 12345, B=2000; "
                "not the primary verdict, reported as contrast",
        "baseline": baseline,
    }
    write_json(results_dir / "baseline_comparison_2010_2014.json", baseline_payload)

    # Reporting values rounded to reader conventions
    reporting = reporting_values_payload(primary, baseline, hc09)
    reporting["contrast_2009_to_2010_descriptive"] = {
        "gap_tie_abs_pp": float(contrast["gap_tie_abs_pp"]),
        "gap_2009_pct": float(contrast["year0_G_pct"]), "gap_2010_pct": float(contrast["year1_G_pct"]),
        "weekday_percent_changes": {str(d): round(float(contrast["weekday_rows"][str(d)]["pct_change"]),
                                                REPORTING_PRECISION["percent_changes"]) for d in range(1, 8)},
    }
    reporting["piece_fingerprints"] = {
        "sample_fingerprint_2009_2014": fp_primary, "harmonized_fingerprint": harm["fingerprint"],
    }
    write_json(results_dir / "reporting_values.json", reporting)

    # Data provenance / staged inputs
    provenance = {
        "data_urls": {"CDC_NCHS": CDC_URL, "SSA": SSA_URL},
        "staged_files": {
            "CDC_NCHS": {"filename": cdc.filename, "relative_path": f"data/{cdc.filename}",
                         "bytes": int(cdc.bytes), "sha256": cdc.sha256, "rows": len(cdc.rows)},
            "SSA": {"filename": ssa.filename, "relative_path": f"data/{ssa.filename}",
                    "bytes": int(ssa.bytes), "sha256": ssa.sha256, "rows": len(ssa.rows)},
        },
        "provenance_note": DATA_PROVENANCE_NOTE,
        "declared_dependencies": [
            "art_uKqdHV77qYfV (iter_1/gen_art/gen_art_experiment_2): raw CDC/SSA CSVs, harmonization contract, thresholds, day-level and block-style bootstrap conventions, 2010-anchor baseline",
            "art_QX61q6tPYJST (iter_1/gen_art/gen_art_experiment_3): annual gap series rows 2009/2010/2014, 2014 weekday profile, decomposition/uniform baseline definitions, limits/out-of-hospital context",
        ],
        "harmonization": "CDC rows year<=1999 plus SSA rows year>=2000; overlap 2000-2003 CDC-SSA is calibration only and not used in harmonized piece series",
        "out_of_hospital_context": {
            "year_2009": OUT_OF_HOSPITAL_CONTEXT_2009, "year_2014": OUT_OF_HOSPITAL_CONTEXT_2014,
            "pct_change_about": OUT_OF_HOSPITAL_PCT_CHANGE,
            "role": "competing-explanation context only; aggregate tables carry no place-of-birth variable",
        },
        "limits": LIMIT_FACTS, "scope_caveats": SCOPE_CAVEATS,
    }
    write_json(results_dir / "data_provenance.json", provenance)

    # Master raw experiment results (consumed by independent recheck)
    experiment_results = {
        "format": "birthgap_2009_anchor_experiment_results_v1",
        "experiment": {
            "artifact_plan_id": "gen_plan_experiment_1_idx1",
            "title": "Starting the birth gap comparison at 2009",
            "question": "Starting the comparison from the 2009 peak year instead of 2010, did the post-peak U.S. birth gap fall through a weekday-only drop concentrated on Tuesday through Thursday, with weekend births staying flat?",
            "method_name": "2009-anchor weekday/weekend birth-gap re-anchoring: day-level date bootstrap primary (seed 12345, B=2000) + seven-day-block whole-shared trimmed confirmation, unchanged thresholds, arithmetic decomposition and uniform proportional-decline baseline",
            "baseline_name": "2010-anchor weekday/weekend birth-gap comparison (dependency art_uKqdHV77qYfV) re-derived side by side",
            "seed": int(primary["seed"]), "bootstrap_draws": int(primary["bootstrap_draws"]),
            "sample_fingerprint": fp_primary,
            "sample_fingerprint_definition": "SHA-256 over sorted ISO date IDs 2009+2014 (730 dates) joined by newline, no trailing newline",
            "harmonized_fingerprint": harm["fingerprint"],
            "piece_fingerprints": {
                "2009+2014": fp_primary, "2010+2014": fp_baseline,
                "2009+2010": fp_2009_2010, "2009+2010+2014": fp_2009_2010_2014,
            },
            "verdict_final": primary["verdict"]["effective_verdict"],
            "baseline_verdict_final": baseline["verdict"]["effective_verdict"],
        },
        "primary": primary,
        "baseline": baseline,
        "annual_series": annual_rows,
        "overlap_calibration": overlap,
        "holiday_exclusion": holiday_payload,
        "contrast_2009_to_2010_descriptive": contrast,
        "thresholds": THRESHOLDS,
        "verdict_labels": VERDICT_LABELS,
        "limits": LIMIT_FACTS,
        "scope_caveats": SCOPE_CAVEATS,
    }
    write_json(results_dir / "experiment_results.json", experiment_results)
    return {
        "piece_fingerprints": {
            "2009+2014": fp_primary, "2010+2014": fp_baseline,
            "2009+2010": fp_2009_2010, "2009+2010+2014": fp_2009_2010_2014,
        },
        "harmonized_fingerprint": harm["fingerprint"],
        "files_written": [
            "weekday_changes_2009_2014.csv", "group_changes_2009_2014.csv",
            "gap_decomposition_2009_2014.csv", "annual_gap_series.csv",
            "holiday_excluded_2009_2014.csv", "holiday_exclusion.json",
            "harmonization_checks.json", "bootstrap_summary.json",
            "verdict.json", "verdict.txt", "baseline_comparison_2010_2014.json",
            "reporting_values.json", "data_provenance.json", "experiment_results.json",
        ],
    }
