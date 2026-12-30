"""Diagnostic resampling variants for the 2009-anchored birth-gap test (never drive the verdict).

Variants:
  block_left_over_shared_with_leftover: shared block indices, Dec 31 folded into trailing weekday denom 53.
  block_independent_columns_with_leftover_dep1_style: independent block columns per weekday
    (matches art_uKqdHV77qYfV) with leftover denom 53.
  day_pooled_261_weekday_104_weekend: pooled 261-date weekday and 104-date weekend strata for W/E only.
Includes pooled-bundle summaries and determinism repeat checks for all builders.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.config import B, DOW_NAMES, GROUP_DOWS, SEED, WEEKDAYS, WEEKEND
from src.bootstrap import (
    _block_structure,
    build_draw_bundle,
    day_level_mboot,
    digest_draw_bundle,
    summarize_draws,
    _point_of_bundle,
    whole_block_shared_trimmed_mboot,
)
from src.data_io import DailyRow


def block_leftover_shared_mboot(rows_by_year: dict[int, list[DailyRow]],
                                years: tuple[int, int], seed: int = SEED,
                                n_draws: int = B) -> dict[str, Any]:
    """Diagnostic: shared block indices, Dec 31 added to trailing weekday with denominator 53."""
    rng = np.random.default_rng(seed)
    mboot: dict[tuple[int, int], np.ndarray] = {}
    infos: dict[str, Any] = {}
    counts_by_year: dict[int, dict[int, int]] = {}
    for y in years:
        info = _block_structure(rows_by_year[y], y)
        infos[str(y)] = {k: v for k, v in info.items() if k != "blocks"}
        blocks = info["blocks"]
        trailing = int(info["leftover_dow"])
        leftover = float(info["leftover_births"])
        idx = rng.integers(0, 52, size=(n_draws, 52))
        for dow in range(1, 8):
            sampled = blocks[:, dow - 1][idx]
            if dow == trailing:
                mboot[(y, dow)] = (sampled.sum(axis=1) + leftover) / 53.0
            else:
                mboot[(y, dow)] = sampled.sum(axis=1) / 52.0
        counts_by_year[y] = {d: int(info["weekday_counts_by_dow"][d]) for d in range(1, 8)}
    logger.info(f"diagnostic block_leftover_shared: seed={seed}, B={n_draws}, years={years}")
    return {
        "method": "block_left_over_shared_with_leftover",
        "years": tuple(int(y) for y in years),
        "seed": int(seed), "B": int(n_draws),
        "mboot": mboot,
        "counts_by_year": counts_by_year,
        "block_infos": infos,
        "rng_note": "default_rng(seed); shared rng.integers(0, 52, size=(B, 52)) per year; Dec31 added to trailing weekday denom 53",
    }


def block_independent_columns_dep1_style_mboot(rows_by_year: dict[int, list[DailyRow]],
                                               years: tuple[int, int], seed: int = SEED,
                                               n_draws: int = B) -> dict[str, Any]:
    """Diagnostic matching art_uKqdHV77qYfV: independent block column draws per weekday, leftover denom 53."""
    rng = np.random.default_rng(seed)
    mboot: dict[tuple[int, int], np.ndarray] = {}
    infos: dict[str, Any] = {}
    counts_by_year: dict[int, dict[int, int]] = {}
    for y in years:
        info = _block_structure(rows_by_year[y], y)
        infos[str(y)] = {k: v for k, v in info.items() if k != "blocks"}
        blocks = info["blocks"]
        trailing = int(info["leftover_dow"])
        leftover = float(info["leftover_births"])
        for dow in range(1, 8):
            idx = rng.integers(0, 52, size=(n_draws, 52))  # fresh independent indices per dow column
            sampled = blocks[:, dow - 1][idx]
            if dow == trailing:
                mboot[(y, dow)] = (sampled.sum(axis=1) + leftover) / 53.0
            else:
                mboot[(y, dow)] = sampled.sum(axis=1) / 52.0
        counts_by_year[y] = {d: int(info["weekday_counts_by_dow"][d]) for d in range(1, 8)}
    logger.info(f"diagnostic block_independent_columns_dep1_style: seed={seed}, B={n_draws}, years={years}")
    return {
        "method": "block_independent_columns_with_leftover_dep1_style",
        "years": tuple(int(y) for y in years),
        "seed": int(seed), "B": int(n_draws),
        "mboot": mboot,
        "counts_by_year": counts_by_year,
        "block_infos": infos,
        "rng_note": "default_rng(seed); per year, per dow 1..7: rng.integers(0, 52, size=(B, 52)) independent; Dec31 added trailing denom 53",
    }


def day_pooled_261_weekend_104_mboot(rows_by_year: dict[int, list[DailyRow]],
                                    years: tuple[int, int], seed: int = SEED,
                                    n_draws: int = B) -> dict[str, Any]:
    """Diagnostic pooled strata: 261 weekday dates and 104 weekend dates resampled per year."""
    rng = np.random.default_rng(seed)
    Wdraws: dict[int, np.ndarray] = {}
    Edraws: dict[int, np.ndarray] = {}
    info: dict[int, dict[str, int]] = {}
    for y in years:
        rows_y = sorted(rows_by_year[y], key=lambda r: (r.month, r.day))
        wvals = np.array([float(r.births) for r in rows_y if r.dow in WEEKDAYS], dtype=np.float64)
        evals = np.array([float(r.births) for r in rows_y if r.dow in WEEKEND], dtype=np.float64)
        if wvals.size != 261 or evals.size != 104:
            raise ValueError(f"day_pooled_261: year {y} counts weekday={wvals.size} weekend={evals.size}, expected 261/104 (non-leap)")
        info[y] = {"weekday_dates": int(wvals.size), "weekend_dates": int(evals.size)}
        idx_w = rng.integers(0, wvals.size, size=(n_draws, wvals.size))
        Wdraws[y] = wvals[idx_w].mean(axis=1)
        idx_e = rng.integers(0, evals.size, size=(n_draws, evals.size))
        Edraws[y] = evals[idx_e].mean(axis=1)
    logger.info(f"diagnostic day_pooled_261: seed={seed}, B={n_draws}, years={years}")
    return {
        "method": "day_pooled_261_weekday_104_weekend",
        "years": tuple(int(y) for y in years),
        "seed": int(seed), "B": int(n_draws),
        "Wdraws": Wdraws, "Edraws": Edraws, "counts_info": info,
        "rng_note": "default_rng(seed); per year in (base,end): weekday stratum (261) then weekend stratum (104)",
    }

def build_pooled_draw_bundle(Wdraws: dict[int, np.ndarray], Edraws: dict[int, np.ndarray],
                            years: tuple[int, int], n_draws: int = B) -> dict[str, np.ndarray]:
    """Pooled-stratum variation for pooled weekday/weekend means, gap and decomposition only."""
    y0, y1 = years
    W0, E0 = Wdraws[y0], Edraws[y0]
    W1, E1 = Wdraws[y1], Edraws[y1]
    if np.any(W0 <= 0.0) or np.any(W1 <= 0.0):
        raise ValueError("pooled draw weekday mean non-positive")
    G0 = 100.0 * (W0 - E0) / W0
    G1 = 100.0 * (W1 - E1) / W1
    delta = G1 - G0
    G_E = 100.0 * (W0 - E1) / W0
    G_W = 100.0 * (W1 - E0) / W1
    C_E = G_E - G0
    C_W = G_W - G0
    sum_C = C_E + C_W
    interaction = delta - sum_C
    if np.any(delta == 0.0):
        raise ValueError("pooled draw gap delta exactly zero; shares undefined")
    return {
        "group_weekday": 100.0 * (W1 - W0) / W0,
        "group_weekend": 100.0 * (E1 - E0) / E0,
        "gap_G_base": G0, "gap_G_end": G1, "gap_delta": delta, "gap_fall": G0 - G1,
        "dec_G_E": G_E, "dec_G_W": G_W, "dec_C_E": C_E, "dec_C_W": C_W,
        "dec_sum_C": sum_C, "dec_interaction": interaction,
        "dec_share_E": C_E / delta, "dec_share_W": C_W / delta, "dec_recovery": sum_C / delta,
    }

def summarize_pooled_bundle(pooled_draws: dict[str, np.ndarray], point_analysis: dict[str, Any]) -> dict[str, Any]:
    """Summarize the pooled-261 diagnostic (pooled weekday/weekend means, gap, decomposition)."""
    out: dict[str, Any] = {}
    for key, arr in pooled_draws.items():
        point = _point_of_bundle(key, point_analysis)
        out[key] = summarize_draws(arr, point, key)
    return out

def determinism_repeat_check(builder: str, rows_by_year: dict[int, list[DailyRow]],
                             years: tuple[int, int], seed: int = SEED, n_draws: int = B) -> dict[str, Any]:
    """Run a resampling builder twice and compare mboot arrays bit-for-bit plus draw digest."""
    builders = {
        "day_level": day_level_mboot,
        "whole_block_shared_trimmed": whole_block_shared_trimmed_mboot,
        "block_leftover_shared": block_leftover_shared_mboot,
        "block_independent_columns_dep1_style": block_independent_columns_dep1_style_mboot,
    }
    if builder not in builders:
        raise ValueError(f"unknown determinism builder {builder}")
    first = builders[builder](rows_by_year, years, seed=seed, n_draws=n_draws)
    second = builders[builder](rows_by_year, years, seed=seed, n_draws=n_draws)
    max_abs = 0.0
    identical_bytes = True
    for key, arr in first["mboot"].items():
        other = second["mboot"][key]
        if arr.shape != other.shape:
            identical_bytes = False
            raise ValueError(f"determinism builder {builder}: shape mismatch at {key}")
        if arr.tobytes() != np.ascontiguousarray(other, dtype=np.float64).tobytes():
            identical_bytes = False
        max_abs = max(max_abs, float(np.max(np.abs(arr - other))) if arr.size else 0.0)
    bundle1 = build_draw_bundle(first["mboot"], first["counts_by_year"], years, n_draws)
    bundle2 = build_draw_bundle(second["mboot"], second["counts_by_year"], years, n_draws)
    dig1 = digest_draw_bundle(bundle1)
    dig2 = digest_draw_bundle(bundle2)
    return {
        "builder": builder,
        "seed": int(seed), "B": int(n_draws), "years": list(years),
        "mboot_bit_identical": bool(identical_bytes and max_abs == 0.0),
        "mboot_max_abs_diff": float(max_abs),
        "draw_bundle_digest_first": dig1,
        "draw_bundle_digest_second": dig2,
        "draw_bundle_digest_identical": bool(dig1 == dig2),
    }
