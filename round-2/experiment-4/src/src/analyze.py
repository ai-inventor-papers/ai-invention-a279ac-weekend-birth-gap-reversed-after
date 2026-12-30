"""Orchestration: point estimates + primary day-level and block-level resampling + diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from src.bootstrap import (
    build_draw_bundle,
    day_level_mboot,
    digest_draw_bundle,
    summarize_bundle,
    whole_block_shared_trimmed_mboot,
)
from src.bootstrap_diagnostics import (
    block_independent_columns_dep1_style_mboot,
    block_leftover_shared_mboot,
    build_pooled_draw_bundle,
    day_pooled_261_weekend_104_mboot,
    determinism_repeat_check,
    summarize_pooled_bundle,
)
from src.config import B, SEED
from src.core import point_pair_analysis
from src.data_io import DailyRow
from src.verdict import combine_verdict, evaluate_stratum


def _digest_bundle(draws: dict[str, np.ndarray]) -> str:
    return digest_draw_bundle(draws)


def analyze_pair(rows_by_year: dict[int, list[DailyRow]], base_year: int, end_year: int,
                 with_diagnostics: bool = True, n_draws: int = B, seed: int = SEED) -> dict[str, Any]:
    """Run the full pipeline for one base->end pair (n_draws=2000 full; smoke may use 20)."""
    years = (int(base_year), int(end_year))
    point = point_pair_analysis(rows_by_year, base_year, end_year)
    logger.info(f"analyze_pair: base={base_year}, end={end_year}, B={n_draws}, seed={seed}")

    # Primary day-level strata
    day_mboot = day_level_mboot(rows_by_year, years, seed=seed, n_draws=n_draws)
    day_draws = build_draw_bundle(day_mboot["mboot"], day_mboot["counts_by_year"], years, n_draws)
    day_stats = summarize_bundle(day_draws, point)
    day_digest = _digest_bundle(day_draws)
    day_v = evaluate_stratum(point, day_stats, "day_level")
    logger.info(f"[{base_year}->{end_year}] day-level verdict={day_v['verdict']} "
                f"D_CI=[{day_stats['D']['ci_low_95']:.4f},{day_stats['D']['ci_high_95']:.4f}] "
                f"weekend_CI=[{day_stats['group']['weekend']['ci_low_95']:.4f},{day_stats['group']['weekend']['ci_high_95']:.4f}]")

    # Primary whole-block shared trimmed strata (confirmation)
    block_mboot = whole_block_shared_trimmed_mboot(rows_by_year, years, seed=seed, n_draws=n_draws)
    block_draws = build_draw_bundle(block_mboot["mboot"], block_mboot["counts_by_year"], years, n_draws)
    block_stats = summarize_bundle(block_draws, point)
    block_digest = _digest_bundle(block_draws)
    block_v = evaluate_stratum(point, block_stats, "block_level_whole_shared_trimmed")
    logger.info(f"[{base_year}->{end_year}] block-level verdict={block_v['verdict']} "
                f"D_CI=[{block_stats['D']['ci_low_95']:.4f},{block_stats['D']['ci_high_95']:.4f}] "
                f"weekend_CI=[{block_stats['group']['weekend']['ci_low_95']:.4f},{block_stats['group']['weekend']['ci_high_95']:.4f}]")

    verdict = combine_verdict(point, day_stats, block_stats)
    logger.info(f"[{base_year}->{end_year}] effective verdict={verdict['effective_verdict']} "
                f"(day={verdict['verdict_day_level']}, block={verdict['verdict_block']}, confirms={verdict['block_confirms_boolean']})")

    day_block = {
        "stratum": "day_level",
        "design": "date-level stratified resampling per weekday dow (52/53 dates with replacement; counts preserved)",
        "seed": int(seed), "bootstrap_draws": int(n_draws),
        "years": list(years),
        "counts_by_year": day_mboot["counts_by_year"],
        "n_by_year_dow": day_mboot["n_by_year_dow"],
        "rng_note": day_mboot["rng_note"],
        "draw_bundle_digest_sha256": day_digest,
        "stats": day_stats,
        "verdict_stratum": day_v,
    }
    block_level = {
        "stratum": "block_level_whole_shared_trimmed",
        "design": ("52 seven-day blocks from Jan 1..Dec 30 per year; one shared block-index draw of shape (B, 52) "
                   "applied to all seven dow columns; Dec 31 dropped; denominators 52 per dow (260 weekday dates, "
                   "104 weekend dates, TTh 156, MonFri 104 per draw); group weights uniform 52"),
        "seed": int(seed), "bootstrap_draws": int(n_draws),
        "years": list(years),
        "counts_by_year": block_mboot["counts_by_year"],
        "block_infos": block_mboot["block_infos"],
        "dec31_dropped_dates": block_mboot["dec31_dropped_dates"],
        "draw_counts_per_group_base": block_mboot["draw_counts_per_group_base"],
        "rng_note": block_mboot["rng_note"],
        "draw_bundle_digest_sha256": block_digest,
        "stats": block_stats,
        "verdict_stratum": block_v,
    }

    result: dict[str, Any] = {
        "base_year": int(base_year), "end_year": int(end_year),
        "seed": int(seed), "bootstrap_draws": int(n_draws),
        "point_analysis": point,
        "day_level": day_block,
        "block_level": block_level,
        "verdict": verdict,
        "diagnostics": {},
        "determinism": {},
    }

    if with_diagnostics:
        diag: dict[str, Any] = {}

        # (A) block_leftover_shared: shared block indices; Dec 31 at trailing weekday denom 53; actual counts.
        a_mb = block_leftover_shared_mboot(rows_by_year, years, seed=seed, n_draws=n_draws)
        a_draws = build_draw_bundle(a_mb["mboot"], a_mb["counts_by_year"], years, n_draws)
        a_stats = summarize_bundle(a_draws, point)
        a_verdict = evaluate_stratum(point, a_stats, "diagnostic_block_leftover_shared")
        diag["block_leftover_shared"] = {
            "method": a_mb["method"], "is_diagnostic": True, "never_drives_verdict": True,
            "seed": int(seed), "bootstrap_draws": int(n_draws),
            "counts_by_year": a_mb["counts_by_year"], "block_infos": a_mb["block_infos"],
            "rng_note": a_mb["rng_note"],
            "draw_bundle_digest_sha256": _digest_bundle(a_draws),
            "stats": a_stats, "verdict_stratum": a_verdict,
        }

        # (B) block_independent_columns_dep1_style: matches the declared 2010-anchor dependency block design.
        b_mb = block_independent_columns_dep1_style_mboot(rows_by_year, years, seed=seed, n_draws=n_draws)
        b_draws = build_draw_bundle(b_mb["mboot"], b_mb["counts_by_year"], years, n_draws)
        b_stats = summarize_bundle(b_draws, point)
        b_verdict = evaluate_stratum(point, b_stats, "diagnostic_block_independent_columns_dep1_style")
        diag["block_independent_columns_dep1_style"] = {
            "method": b_mb["method"], "is_diagnostic": True, "never_drives_verdict": True,
            "matches_dependency": "art_uKqdHV77qYfV block-style resampling (independent block index draw per weekday column; Dec 31 trailing weekday denom 53)",
            "seed": int(seed), "bootstrap_draws": int(n_draws),
            "counts_by_year": b_mb["counts_by_year"], "block_infos": b_mb["block_infos"],
            "rng_note": b_mb["rng_note"],
            "draw_bundle_digest_sha256": _digest_bundle(b_draws),
            "stats": b_stats, "verdict_stratum": b_verdict,
        }

        # (C) day_pooled_261_weekend_104: pooled weekday/weekend strata only (no per-weekday stats).
        c_mb = day_pooled_261_weekend_104_mboot(rows_by_year, years, seed=seed, n_draws=n_draws)
        c_draws = build_pooled_draw_bundle(c_mb["Wdraws"], c_mb["Edraws"], years, n_draws)
        c_stats = summarize_pooled_bundle(c_draws, point)
        diag["day_pooled_261_weekend_104"] = {
            "method": c_mb["method"], "is_diagnostic": True, "never_drives_verdict": True,
            "seed": int(seed), "bootstrap_draws": int(n_draws),
            "counts_info": c_mb["counts_info"], "rng_note": c_mb["rng_note"],
            "draw_bundle_digest_sha256": _digest_bundle(c_draws),
            "stats": c_stats,
            "note": "pooled strata only; no per-weekday or D inference from this variant",
        }
        result["diagnostics"] = diag

        # Determinism repeats: builders run twice; mboot bytes and draw digests must be identical.
        det: dict[str, Any] = {}
        for builder in ("day_level", "whole_block_shared_trimmed",
                       "block_leftover_shared", "block_independent_columns_dep1_style"):
            rep = determinism_repeat_check(builder, rows_by_year, years, seed=seed, n_draws=n_draws)
            det[builder] = rep
        det["primary_day_digest_matches_first_repeat"] = bool(
            day_digest == det["day_level"]["draw_bundle_digest_first"]
        )
        det["primary_block_digest_matches_first_repeat"] = bool(
            block_digest == det["whole_block_shared_trimmed"]["draw_bundle_digest_first"]
        )
        result["determinism"] = det

    return result
