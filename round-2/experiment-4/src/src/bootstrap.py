"""Stratified resampling for the 2009-anchored weekday/weekend birth-gap test.

Designs (fresh numpy.random.default_rng(12345) per method, B=2000):
  day_level (primary): for each year in (base, end), then weekday dow 1..7, resample the
    weekday's 52/53 dates with replacement (denominator fixed at n); every weekday's date
    count is preserved.  Group draws compose the same per-weekday mean draws weighted by
    the actual 52/53 date counts of each year.
  seven_day_block_whole_shared_trimmed (confirmation, primary block design, per protocol):
    for each year build 52 blocks of seven consecutive dates from Jan 1 through Dec 30
    (Dec 31 dropped; each block contains each weekday dow once).  Draw 52 block indices
    shared across all seven dow columns (one idx of shape (B, 52)), so within-week
    correlations are preserved; denominator is 52 for every weekday (260 weekday dates,
    104 weekend dates per draw).
Diagnostic variants (never drive the verdict):
  block_left_over_shared_with_leftover: same shared block indices, Dec 31 folded into the
    trailing weekday (Thu 2009, Wed 2014) with denominator 53, actual date counts for group
    weighting.
  block_independent_columns_with_leftover_dep1_style: independent block indices drawn per
    weekday dow column, leftover included at trailing weekday denominator 53; matches the
    declared 2010-anchor dependency's block implementation.
  day_pooled_261_weekday_104_weekend: one pooled weekday stratum (261 dates) and one pooled
    weekend stratum (104 dates) resampled per year for pooled W/E only.

Every draw bundle uses the same mboot arrays, so group, gap, decomposition and D statistics
share the same draws.  Summary convention: median, 2.5th/97.5th percentiles, bootstrap SE
(ddof=1 reported as bootstrap_se, ddof=0 also recorded), tail probabilities, finite count,
point estimate separately from the draw median, point_in_interval.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from loguru import logger

from src.config import (
    B,
    DOW_NAMES,
    GROUP_DOWS,
    SEED,
    WEEKDAYS,
    WEEKEND,
)
from src.core import gap_value, group_stats
from src.data_io import DailyRow, dow_counts, dow_arrays


# ---------------------------------------------------------------------------
# Bootstrap designs
# ---------------------------------------------------------------------------
def day_level_mboot(rows_by_year: dict[int, list[DailyRow]], years: tuple[int, int],
                    seed: int = SEED, n_draws: int = B) -> dict[str, Any]:
    """Date-level stratified bootstrap: fresh rng, y in years, dow 1..7, draw (B, n) dates."""
    rng = np.random.default_rng(seed)
    mboot: dict[tuple[int, int], np.ndarray] = {}
    counts_by_year: dict[int, dict[int, int]] = {}
    n_by_dow: dict[tuple[int, int], int] = {}
    for y in years:
        rows_y = rows_by_year[y]
        counts = dow_counts(rows_y)
        counts_by_year[y] = counts
        arrays = dow_arrays(rows_y)  # calendar-date order within weekday
        for dow in range(1, 8):
            arr = arrays[dow]
            n = int(arr.size)
            if n == 0:
                raise ValueError(f"day_level_mboot: year {y} weekday {dow} has no dates")
            if n != counts[dow]:
                raise ValueError(f"day_level_mboot: year {y} dow {dow} array size {n} != count {counts[dow]}")
            n_by_dow[(y, dow)] = n
            idx = rng.integers(0, n, size=(n_draws, n))  # endpoint 0..n-1
            mboot[(y, dow)] = arr[idx].mean(axis=1)
    logger.info(f"day-level resample: seed={seed}, B={n_draws}, years={years}, dow order 1..7 per year")
    return {
        "method": "day_level",
        "years": tuple(int(y) for y in years),
        "seed": int(seed), "B": int(n_draws),
        "mboot": mboot,
        "counts_by_year": counts_by_year,
        "n_by_year_dow": {str(y): {str(d): int(n_by_dow[(y, d)]) for d in range(1, 8)} for y in years},
        "rng_note": "default_rng(seed); per year in (base,end), then dow 1..7: rng.integers(0, n, size=(B, n))",
    }


def _block_structure(rows: list[DailyRow], year: int) -> dict[str, Any]:
    """52 consecutive seven-day blocks from dates 0..363 (Jan 1..Dec 30) plus Dec 31 leftover."""
    rows_sorted = sorted(rows, key=lambda r: (r.month, r.day))
    if len(rows_sorted) != 365:
        raise ValueError(f"block structure expects 365 dates for non-leap year {year}; got {len(rows_sorted)}")
    blocks = np.zeros((52, 7), dtype=np.float64)
    for k in range(52):
        seen = []
        for j in range(7):
            r = rows_sorted[7 * k + j]
            seen.append(r.dow)
            blocks[k, r.dow - 1] = float(r.births)
        if sorted(seen) != list(range(1, 8)):
            raise ValueError(f"block {k} of {year} does not contain each weekday once: {seen}")
    leftover_row = rows_sorted[364]
    trailing_dow = int(leftover_row.dow)
    counts = dow_counts(rows_sorted)
    expected_counts = {d: (53 if d == trailing_dow else 52) for d in range(1, 8)}
    if counts != expected_counts:
        raise ValueError(
            f"block structure {year}: weekday counts {counts} != {expected_counts} (trailing dow {trailing_dow})"
        )
    return {
        "year": int(year),
        "n_blocks": 52,
        "block_length": 7,
        "blocks": blocks,
        "leftover_iso": leftover_row.iso,
        "leftover_dow": trailing_dow,
        "leftover_weekday": DOW_NAMES[trailing_dow],
        "leftover_births": float(leftover_row.births),
        "weekday_counts_by_dow": {d: int(counts[d]) for d in range(1, 8)},
        "first_block_first_date": rows_sorted[0].iso,
        "last_full_block_last_date": rows_sorted[363].iso,
        "dec31_dropped_for_primary": True,
    }


def whole_block_shared_trimmed_mboot(rows_by_year: dict[int, list[DailyRow]],
                                     years: tuple[int, int], seed: int = SEED,
                                     n_draws: int = B) -> dict[str, Any]:
    """Primary seven-day-block confirmation: 52 shared block draws per year, Dec 31 dropped."""
    rng = np.random.default_rng(seed)
    mboot: dict[tuple[int, int], np.ndarray] = {}
    infos: dict[str, Any] = {}
    counts_by_year: dict[int, dict[int, int]] = {}
    for y in years:
        info = _block_structure(rows_by_year[y], y)
        infos[str(y)] = {k: v for k, v in info.items() if k != "blocks"}
        blocks = info["blocks"]
        idx = rng.integers(0, 52, size=(n_draws, 52))   # SHARED across the seven dow columns
        for dow in range(1, 8):
            sampled = blocks[:, dow - 1][idx]           # shape (B, 52)
            mboot[(y, dow)] = sampled.mean(axis=1)      # denominator 52 for every weekday
        counts_by_year[y] = {d: 52 for d in range(1, 8)}
    logger.info(
        f"whole-block shared resample: seed={seed}, B={n_draws}, years={years}; "
        + ", ".join(f"{y}: trailing Dec31 dow={infos[str(y)]['leftover_dow']} ({infos[str(y)]['leftover_weekday']}) dropped"
                    for y in years)
    )
    return {
        "method": "seven_day_block_whole_shared_trimmed",
        "years": tuple(int(y) for y in years),
        "seed": int(seed), "B": int(n_draws),
        "mboot": mboot,
        "counts_by_year": counts_by_year,
        "block_infos": infos,
        "draw_counts_per_group_base": {g: int(sum(counts_by_year[years[0]][d] for d in ds))
                                       for g, ds in GROUP_DOWS.items()},
        "dec31_dropped_dates": {str(y): infos[str(y)]["leftover_iso"] for y in years},
        "rng_note": "default_rng(seed); per year in (base,end): one rng.integers(0, 52, size=(B, 52)); shared across dow columns",
    }


# ---------------------------------------------------------------------------
# Draw bundle from mboot arrays
# ---------------------------------------------------------------------------
def _group_draw(mboot: dict[tuple[int, int], np.ndarray], counts: dict[int, dict[int, int]],
                y: int, dows: list[int], n_draws: int) -> np.ndarray:
    total_dates = sum(int(counts[y][d]) for d in dows)
    if total_dates <= 0:
        raise ValueError(f"group {dows}: zero date count in year {y}")
    out = np.zeros(n_draws, dtype=np.float64)
    for d in dows:
        out += mboot[(y, d)] * float(counts[y][d])
    return out / float(total_dates)


def build_draw_bundle(mboot: dict[tuple[int, int], np.ndarray],
                      counts_by_year: dict[int, dict[int, int]],
                      years: tuple[int, int], n_draws: int = B) -> dict[str, np.ndarray]:
    """Derive per-weekday, group, gap, decomposition, D and uniform-baseline-constant draws."""
    y0, y1 = years
    draws: dict[str, np.ndarray] = {}
    for dow in range(1, 8):
        m0 = mboot[(y0, dow)]
        m1 = mboot[(y1, dow)]
        if np.any(m0 <= 0.0):
            raise ValueError(f"bootstrap draw year {y0} dow {dow}: non-positive mean")
        draws[f"weekday_{dow}"] = 100.0 * (m1 - m0) / m0

    group_draws_y: dict[str, dict[int, np.ndarray]] = {}
    for g, dows in GROUP_DOWS.items():
        m0 = _group_draw(mboot, counts_by_year, y0, dows, n_draws)
        m1 = _group_draw(mboot, counts_by_year, y1, dows, n_draws)
        if np.any(m0 <= 0.0):
            raise ValueError(f"bootstrap draw year {y0} group {g}: non-positive mean")
        group_draws_y[g] = {y0: m0, y1: m1}
        draws[f"group_{g}"] = 100.0 * (m1 - m0) / m0

    W0 = group_draws_y["weekday"][y0]
    E0 = group_draws_y["weekend"][y0]
    W1 = group_draws_y["weekday"][y1]
    E1 = group_draws_y["weekend"][y1]
    if np.any(W0 <= 0.0) or np.any(W1 <= 0.0):
        raise ValueError("bootstrap weekday mean draw non-positive")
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
        raise ValueError("bootstrap gap delta draw exactly zero; shares undefined")
    share_E = C_E / delta
    share_W = C_W / delta
    recovery = sum_C / delta
    D = draws["group_TTh"] - draws["group_MonFri"]

    draws.update({
        "gap_G_base": G0, "gap_G_end": G1, "gap_delta": delta,
        "gap_fall": G0 - G1,
        "dec_G_E": G_E, "dec_G_W": G_W, "dec_C_E": C_E, "dec_C_W": C_W,
        "dec_sum_C": sum_C, "dec_interaction": interaction,
        "dec_share_E": share_E, "dec_share_W": share_W, "dec_recovery": recovery,
        "D": D,
        "delta_prop": np.zeros(n_draws, dtype=np.float64),
    })
    return draws


# ---------------------------------------------------------------------------
# Summary conventions (mirrors the declared dependencies' summarize_draws)
# ---------------------------------------------------------------------------
def summarize_draws(draws: np.ndarray, point: float | None = None, statistic: str = "") -> dict[str, Any]:
    """Median, 95% percentile interval, bootstrap SE (ddof=1 and ddof=0), tail probabilities, point."""
    arr = np.asarray(draws, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError(f"summarize_draws({statistic}): empty draws")
    finite_flags = np.isfinite(arr)
    finite_count = int(finite_flags.sum())
    nan_count = int(np.isnan(arr).sum())
    lo, hi = np.percentile(arr, [2.5, 97.5])
    med = float(np.median(arr))
    se1 = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se0 = float(np.std(arr, ddof=0))
    out: dict[str, Any] = {
        "statistic": statistic,
        "n_draws": n,
        "finite": bool(finite_flags.all()),
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": int(np.isinf(arr).sum()),
        "median": med,
        "ci_low_95": float(lo),
        "ci_high_95": float(hi),
        "bootstrap_se": se1,
        "bootstrap_se_ddof1": se1,
        "bootstrap_se_ddof0": se0,
        "prob_gt_zero": float(np.mean(arr > 0.0)),
        "prob_lt_zero": float(np.mean(arr < 0.0)),
        "prob_le_zero": float(np.mean(arr <= 0.0)),
        "prob_ge_zero": float(np.mean(arr >= 0.0)),
        "prob_le_minus_2pct": float(np.mean(arr <= -2.0)),
        "prob_ge_plus_2pct": float(np.mean(arr >= 2.0)),
        "prob_ge_plus_1pt": float(np.mean(arr >= 1.0)),
        "prob_le_minus_1pt": float(np.mean(arr <= -1.0)),
        "draw_min": float(np.min(arr)),
        "draw_max": float(np.max(arr)),
    }
    if point is not None:
        out["point_estimate"] = float(point)
        out["point_in_interval"] = bool(float(lo) <= float(point) <= float(hi))
    return out


def _point_of_bundle(key: str, point_analysis: dict[str, Any]) -> float | None:
    """Lookup the observed point estimate matching a draw-bundle key."""
    wd = point_analysis["weekday_rows"]
    gr = point_analysis["group_rows"]
    dec = point_analysis["decomposition"]
    pooled = point_analysis["pooled"]
    lookup: dict[str, float] = {}
    for d in range(1, 8):
        lookup[f"weekday_{d}"] = float(wd[str(d)]["pct_change"])
    for g in GROUP_DOWS:
        lookup[f"group_{g}"] = float(gr[g]["pct_change"])
    lookup.update({
        "gap_G_base": float(pooled["G_base_pct"]),
        "gap_G_end": float(pooled["G_end_pct"]),
        "gap_delta": float(pooled["delta_gap_pp"]),
        "gap_fall": float(pooled["gap_fall_magnitude_pp"]),
        "dec_G_E": float(dec["G_E_pct"]),
        "dec_G_W": float(dec["G_W_pct"]),
        "dec_C_E": float(dec["C_E_pp"]),
        "dec_C_W": float(dec["C_W_pp"]),
        "dec_sum_C": float(dec["sum_C_pp"]),
        "dec_interaction": float(dec["interaction_pp"]),
        "dec_share_E": float(dec["share_E"]) if dec["share_E"] is not None else None,
        "dec_share_W": float(dec["share_W"]) if dec["share_W"] is not None else None,
        "dec_recovery": float(dec["recovery"]) if dec["recovery"] is not None else None,
        "D": float(point_analysis["D_point"]),
        "delta_prop": float(point_analysis["uniform_baseline"]["delta_prop_pp"]),
    })
    value = lookup.get(key)
    if value is None:
        return None
    return float(value)


def summarize_bundle(draws: dict[str, np.ndarray], point_analysis: dict[str, Any]) -> dict[str, Any]:
    """Summarize every draw array, attaching its observed point estimate separately."""
    weekday_stats = {str(d): summarize_draws(draws[f"weekday_{d}"], _point_of_bundle(f"weekday_{d}", point_analysis),
                                             f"weekday_{d}_percent_change") for d in range(1, 8)}
    group_stats_ = {g: summarize_draws(draws[f"group_{g}"], _point_of_bundle(f"group_{g}", point_analysis),
                                       f"group_{g}_percent_change") for g in GROUP_DOWS}
    gap_keys = ["gap_G_base", "gap_G_end", "gap_delta", "gap_fall"]
    gap_stats_ = {k: summarize_draws(draws[k], _point_of_bundle(k, point_analysis), k) for k in gap_keys}
    dec_keys = ["dec_G_E", "dec_G_W", "dec_C_E", "dec_C_W", "dec_sum_C", "dec_interaction",
                "dec_share_E", "dec_share_W", "dec_recovery"]
    dec_stats_ = {k: summarize_draws(draws[k], _point_of_bundle(k, point_analysis), k) for k in dec_keys}
    out = {
        "weekday": weekday_stats,
        "group": group_stats_,
        "gap": gap_stats_,
        "decomposition": dec_stats_,
        "D": summarize_draws(draws["D"], _point_of_bundle("D", point_analysis), "D_tth_minus_monfri"),
        "uniform_proportional_delta": summarize_draws(draws["delta_prop"], _point_of_bundle("delta_prop", point_analysis),
                                                      "delta_prop_uniform_proportional_decline"),
    }
    return out


def digest_draw_bundle(draws: dict[str, np.ndarray]) -> str:
    """SHA-256 over the raw bytes of all draw arrays in a fixed key order (determinism check)."""
    h = hashlib.sha256()
    for key in sorted(draws):
        arr = np.ascontiguousarray(draws[key], dtype=np.float64)
        h.update(key.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()
