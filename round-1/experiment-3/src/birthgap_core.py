#!/usr/bin/env python3
"""Pure statistical core for the 2010->2014 weekday-weekend birth-gap decomposition.

No file I/O, no downloads. Everything takes plain numbers or NumPy arrays, so
the same code serves point estimates, bootstrap draws, toy unit checks and the
secondary sensitivity checks.

Definitions used everywhere (from the shared protocol / direction plan):
  W = per-date mean births on Monday-Friday dates
  E = per-date mean births on Saturday-Sunday dates
  G = 100 * (W - E) / W = 100 * (1 - E / W)  [percent; positive = fewer weekend births]
  G_E = 100 * (1 - E2014 / W2010)  weekend-only what-if gap (weekday mean held at 2010)
  G_W = 100 * (1 - E2010 / W2014)  weekday-only what-if gap (weekend mean held at 2010)
  C_E = G_E - G2010                weekend-only contribution (percentage points)
  C_W = G_W - G2010                weekday-only contribution (percentage points)
  delta = G2014 - G2010            observed gap change (negative = gap fell)
  interaction = delta - (C_E + C_W)
  recovery = (C_E + C_W) / delta
  share_E = C_E / delta, share_W = C_W / delta
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

SEED = 12345
B_PRIMARY = 2000

STAT_KEYS: tuple[str, ...] = (
    "G2010", "G2014", "delta", "G_E", "G_W", "C_E", "C_W",
    "sum_C", "interaction", "share_E", "share_W", "recovery",
    "G_prop", "delta_prop",
)

STAT_DESCRIPTIONS: dict[str, str] = {
    "G2010": "observed 2010 weekday-weekend gap, percent",
    "G2014": "observed 2014 weekday-weekend gap, percent",
    "delta": "observed gap change G2014-G2010, percentage points",
    "G_E": "weekend-only what-if gap 100*(1-E2014/W2010), percent",
    "G_W": "weekday-only what-if gap 100*(1-E2010/W2014), percent",
    "C_E": "weekend-only contribution G_E-G2010, percentage points",
    "C_W": "weekday-only contribution G_W-G2010, percentage points",
    "sum_C": "additive sum C_E+C_W, percentage points",
    "interaction": "delta-(C_E+C_W), percentage points",
    "share_E": "C_E/delta, fraction of observed fall",
    "share_W": "C_W/delta, fraction of observed fall",
    "recovery": "(C_E+C_W)/delta, fraction of observed fall reproduced",
    "G_prop": "uniform proportional-decline baseline gap (equals G2010)",
    "delta_prop": "uniform proportional-decline baseline gap change (equals 0)",
}

STAT_UNITS: dict[str, str] = {
    **{k: "percent" for k in ("G2010", "G2014", "G_E", "G_W", "G_prop")},
    **{k: "percentage_points" for k in ("delta", "C_E", "C_W", "sum_C", "interaction", "delta_prop")},
    **{k: "fraction" for k in ("share_E", "share_W", "recovery")},
}


def gap_pct(W: Any, E: Any) -> np.ndarray:
    """G = 100 * (1 - E/W). Refuses non-finite or non-positive weekday means."""
    W_arr = np.asarray(W, dtype=np.float64)
    E_arr = np.asarray(E, dtype=np.float64)
    if np.any(~np.isfinite(W_arr)) or np.any(~np.isfinite(E_arr)):
        raise ValueError("gap_pct requires finite W and E")
    if np.any(W_arr <= 0.0):
        raise ValueError("gap_pct requires positive weekday per-date mean W")
    return 100.0 * (1.0 - E_arr / W_arr)


def decompose_values(
    W10: Any, E10: Any, W14: Any, E14: Any,
    *,
    n_wd10: int = 261, n_we10: int = 104,
    n_wd14: int = 261, n_we14: int = 104,
) -> dict[str, np.ndarray]:
    """Vectorised decomposition over array inputs (scalars also accepted).

    n_wd*/n_we* are the date counts behind each per-date mean. They only enter
    the uniform proportional-decline baseline: K = total2014/total2010, then
    W_prop = K*W10 and E_prop = K*E10, which leaves G unchanged (G_prop = G10).
    """
    arrays = np.broadcast_arrays(
        np.asarray(W10, dtype=np.float64), np.asarray(E10, dtype=np.float64),
        np.asarray(W14, dtype=np.float64), np.asarray(E14, dtype=np.float64),
    )
    W10_a, E10_a, W14_a, E14_a = arrays

    G10 = gap_pct(W10_a, E10_a)
    G14 = gap_pct(W14_a, E14_a)
    delta = G14 - G10
    G_E = gap_pct(W10_a, E14_a)       # weekday mean held at 2010
    G_W = gap_pct(W14_a, E10_a)       # weekend mean held at 2010
    C_E = G_E - G10
    C_W = G_W - G10
    sum_C = C_E + C_W
    interaction = delta - sum_C
    interaction_algebra = 100.0 * (E14_a - E10_a) * (1.0 / W10_a - 1.0 / W14_a)

    with np.errstate(divide="ignore", invalid="ignore"):
        safe = delta != 0.0
        share_E = np.where(safe, C_E / delta, np.nan)
        share_W = np.where(safe, C_W / delta, np.nan)
        recovery = np.where(safe, sum_C / delta, np.nan)

    total10 = n_wd10 * W10_a + n_we10 * E10_a
    total14 = n_wd14 * W14_a + n_we14 * E14_a
    with np.errstate(divide="ignore", invalid="ignore"):
        K = total14 / total10
    W_prop = K * W10_a
    E_prop = K * E10_a
    G_prop_scaled = gap_pct(W_prop, E_prop)

    # The uniform proportional-decline baseline scales every date by the same K.
    # Algebraically G(K*W, K*E) = G(W,E) and delta_prop = 0 exactly; keep those
    # canonical identities and carry the float-level scaled check beside them.
    G_prop = G10.copy()
    delta_prop = np.zeros_like(G10)

    return {
        "G2010": G10, "G2014": G14, "delta": delta,
        "G_E": G_E, "G_W": G_W, "C_E": C_E, "C_W": C_W,
        "sum_C": sum_C, "interaction": interaction,
        "interaction_algebra": interaction_algebra,
        "share_E": share_E, "share_W": share_W, "recovery": recovery,
        "G_prop": G_prop, "delta_prop": delta_prop,
        "uniform_K": K, "uniform_W_prop": W_prop, "uniform_E_prop": E_prop,
        "uniform_G_scaled": G_prop_scaled,
        "uniform_delta_scaled": G_prop_scaled - G10,
    }


def decompose_point(
    W10: float, E10: float, W14: float, E14: float,
    *, n_wd10: int = 261, n_we10: int = 104,
    n_wd14: int = 261, n_we14: int = 104,
) -> dict[str, float]:
    """Point decomposition as plain Python floats (NaN where a 0 delta blocks a ratio)."""
    raw = decompose_values(W10, E10, W14, E14,
                           n_wd10=n_wd10, n_we10=n_we10,
                           n_wd14=n_wd14, n_we14=n_we14)
    return {key: float(np.asarray(value)) for key, value in raw.items()}


def _draw_means(arrays: Sequence[tuple[np.ndarray, int]], rng: np.random.Generator,
                B: int) -> list[np.ndarray]:
    """For each (array, n) draw n indices in 0..n-1 B times and take the mean."""
    out: list[np.ndarray] = []
    for arr, n in arrays:
        means = np.empty(B, dtype=np.float64)
        for b in range(B):
            means[b] = arr[rng.integers(0, n, n)].mean()
        out.append(means)
    return out


def bootstrap_day(
    wd10: np.ndarray, we10: np.ndarray, wd14: np.ndarray, we14: np.ndarray,
    *, B: int = B_PRIMARY, seed: int = SEED,
) -> dict[str, Any]:
    """Day-level primary bootstrap: resample weekday and weekend dates separately
    with replacement within each year. Denominators stay the stratum date counts.

    Draw order per replicate b is exactly: 2010 weekday, 2010 weekend, 2014 weekday,
    2014 weekend. Same seed -> identical arrays.
    """
    wd10_a = np.asarray(wd10, dtype=np.float64).ravel()
    we10_a = np.asarray(we10, dtype=np.float64).ravel()
    wd14_a = np.asarray(wd14, dtype=np.float64).ravel()
    we14_a = np.asarray(we14, dtype=np.float64).ravel()
    for name, arr in (("wd10", wd10_a), ("we10", we10_a), ("wd14", wd14_a), ("we14", we14_a)):
        if arr.size == 0:
            raise ValueError(f"bootstrap_day: empty stratum {name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"bootstrap_day: non-finite births in stratum {name}")

    rng = np.random.default_rng(int(seed))
    W10b = np.empty(int(B), dtype=np.float64)
    E10b = np.empty(int(B), dtype=np.float64)
    W14b = np.empty(int(B), dtype=np.float64)
    E14b = np.empty(int(B), dtype=np.float64)
    for b in range(int(B)):
        W10b[b] = wd10_a[rng.integers(0, wd10_a.size, wd10_a.size)].mean()
        E10b[b] = we10_a[rng.integers(0, we10_a.size, we10_a.size)].mean()
        W14b[b] = wd14_a[rng.integers(0, wd14_a.size, wd14_a.size)].mean()
        E14b[b] = we14_a[rng.integers(0, we14_a.size, we14_a.size)].mean()
    raw = decompose_values(
        W10b, E10b, W14b, E14b,
        n_wd10=wd10_a.size, n_we10=we10_a.size,
        n_wd14=wd14_a.size, n_we14=we14_a.size,
    )
    return {
        "sensitivity": "day_level",
        "B": int(B),
        "seed": int(seed),
        "strata": {
            "2010_weekday_dates": int(wd10_a.size), "2010_weekend_dates": int(we10_a.size),
            "2014_weekday_dates": int(wd14_a.size), "2014_weekend_dates": int(we14_a.size),
        },
        "resampled_means": {"W10": W10b, "E10": E10b, "W14": W14b, "E14": E14b},
        "stats": {k: np.asarray(raw[k], dtype=np.float64) for k in STAT_KEYS},
        "interaction_algebra": np.asarray(raw["interaction_algebra"], dtype=np.float64),
    }


def bootstrap_block(
    blocks_wd10: np.ndarray, blocks_we10: np.ndarray,
    blocks_wd14: np.ndarray, blocks_we14: np.ndarray,
    *, B: int = B_PRIMARY, seed: int = SEED,
) -> dict[str, Any]:
    """Seven-day-block sensitivity: resample whole blocks with replacement within
    each year. Per replicate b the 2010 weekday block array, 2010 weekend block
    array, 2014 weekday block array and 2014 weekend block array all use the
    YEAR's single block-index draw (i10 for 2010, i14 for 2014), matching the plan.
    """
    vals = [np.asarray(x, dtype=np.float64) for x in (blocks_wd10, blocks_we10, blocks_wd14, blocks_we14)]
    for name, arr in zip(("blocks_wd10", "blocks_we10", "blocks_wd14", "blocks_we14"), vals):
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"bootstrap_block: {name} must be 2-D with at least one block")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"bootstrap_block: non-finite births in {name}")
    nblk10_w, per_w10 = vals[0].shape
    nblk10_e, per_e10 = vals[1].shape
    nblk14_w, per_w14 = vals[2].shape
    nblk14_e, per_e14 = vals[3].shape
    if nblk10_w != nblk10_e or nblk14_w != nblk14_e:
        raise ValueError("bootstrap_block: weekday and weekend block counts differ within a year")

    rng = np.random.default_rng(int(seed))
    W10b = np.empty(int(B), dtype=np.float64)
    E10b = np.empty(int(B), dtype=np.float64)
    W14b = np.empty(int(B), dtype=np.float64)
    E14b = np.empty(int(B), dtype=np.float64)
    for b in range(int(B)):
        i10 = rng.integers(0, nblk10_w, nblk10_w)
        i14 = rng.integers(0, nblk14_w, nblk14_w)
        W10b[b] = vals[0][i10].reshape(-1).mean()
        E10b[b] = vals[1][i10].reshape(-1).mean()   # same i10 as the 2010 weekday draw
        W14b[b] = vals[2][i14].reshape(-1).mean()
        E14b[b] = vals[3][i14].reshape(-1).mean()   # same i14 as the 2014 weekday draw
    raw = decompose_values(
        W10b, E10b, W14b, E14b,
        n_wd10=nblk10_w * per_w10, n_we10=nblk10_e * per_e10,
        n_wd14=nblk14_w * per_w14, n_we14=nblk14_e * per_e14,
    )
    return {
        "sensitivity": "seven_day_block",
        "B": int(B),
        "seed": int(seed),
        "strata": {
            "blocks_per_year": int(nblk10_w), "year_2014_blocks": int(nblk14_w),
            "weekday_dates_per_block": int(per_w10), "weekend_dates_per_block": int(per_e10),
            "weekday_dates_per_draw": int(nblk10_w * per_w10), "weekend_dates_per_draw": int(nblk10_e * per_e10),
        },
        "resampled_means": {"W10": W10b, "E10": E10b, "W14": W14b, "E14": E14b},
        "stats": {k: np.asarray(raw[k], dtype=np.float64) for k in STAT_KEYS},
        "interaction_algebra": np.asarray(raw["interaction_algebra"], dtype=np.float64),
    }


def bootstrap_block_ragged(
    blocks_wd10: Sequence[np.ndarray], blocks_we10: Sequence[np.ndarray],
    blocks_wd14: Sequence[np.ndarray], blocks_we14: Sequence[np.ndarray],
    *, B: int = B_PRIMARY, seed: int = SEED,
) -> dict[str, Any]:
    """Fallback seven-day-block definition: Monday-aligned weeks of variable length.

    A sampled block contributes all dates it holds; a per-date mean is over the
    concatenated sampled dates, so the denominator is the sampled day count of
    each draw (block length weighting by number of dates). Used only if the
    primary 52-block 5w/2we construction fails; labelled as an alternative
    seven-day-block definition.
    """
    wd10_l = [np.asarray(x, dtype=np.float64).ravel() for x in blocks_wd10]
    we10_l = [np.asarray(x, dtype=np.float64).ravel() for x in blocks_we10]
    wd14_l = [np.asarray(x, dtype=np.float64).ravel() for x in blocks_wd14]
    we14_l = [np.asarray(x, dtype=np.float64).ravel() for x in blocks_we14]
    for name, lst in (("wd10", wd10_l), ("we10", we10_l), ("wd14", wd14_l), ("we14", we14_l)):
        if len(lst) == 0:
            raise ValueError(f"bootstrap_block_ragged: empty block list {name}")
        if not any(x.size > 0 for x in lst):
            raise ValueError(f"bootstrap_block_ragged: all {name} blocks empty")
        for x in lst:
            if not np.all(np.isfinite(x)):
                raise ValueError(f"bootstrap_block_ragged: non-finite births in {name}")

    rng = np.random.default_rng(int(seed))
    W10b, E10b, W14b, E14b = [np.empty(int(B), dtype=np.float64) for _ in range(4)]
    n_wd10 = np.empty(int(B), dtype=np.float64)
    n_we10 = np.empty(int(B), dtype=np.float64)
    n_wd14 = np.empty(int(B), dtype=np.float64)
    n_we14 = np.empty(int(B), dtype=np.float64)
    nb10, nb14 = len(wd10_l), len(wd14_l)
    for b in range(int(B)):
        i10 = rng.integers(0, nb10, nb10)
        i14 = rng.integers(0, nb14, nb14)
        cat_w10 = np.concatenate([wd10_l[j] for j in i10])
        cat_e10 = np.concatenate([we10_l[j] for j in i10])
        cat_w14 = np.concatenate([wd14_l[j] for j in i14])
        cat_e14 = np.concatenate([we14_l[j] for j in i14])
        if cat_w10.size == 0 or cat_e10.size == 0 or cat_w14.size == 0 or cat_e14.size == 0:
            raise ValueError("bootstrap_block_ragged: a sampled draw produced an empty stratum")
        W10b[b] = cat_w10.mean(); E10b[b] = cat_e10.mean()
        W14b[b] = cat_w14.mean(); E14b[b] = cat_e14.mean()
        n_wd10[b] = cat_w10.size; n_we10[b] = cat_e10.size
        n_wd14[b] = cat_w14.size; n_we14[b] = cat_e14.size

    raw = decompose_values(
        W10b, E10b, W14b, E14b,
        n_wd10=n_wd10, n_we10=n_we10, n_wd14=n_wd14, n_we14=n_we14,
    )
    return {
        "sensitivity": "seven_day_block_ragged_fallback",
        "definition": "monday_sunday_aligned_weeks_variable_length_blocks",
        "B": int(B),
        "seed": int(seed),
        "strata": {
            "blocks_2010": int(nb10), "blocks_2014": int(nb14),
            "per_draw_weekday_dates": {"min": float(n_wd10.min()), "max": float(n_wd10.max())},
            "per_draw_weekend_dates": {"min": float(n_we10.min()), "max": float(n_we10.max())},
        },
        "resampled_means": {"W10": W10b, "E10": E10b, "W14": W14b, "E14": E14b},
        "stats": {k: np.asarray(raw[k], dtype=np.float64) for k in STAT_KEYS},
        "interaction_algebra": np.asarray(raw["interaction_algebra"], dtype=np.float64),
    }


def summarize_draws(
    draw_stats: dict[str, np.ndarray],
    point_stats: dict[str, float] | None = None,
    *,
    sensitivity: str = "day_level",
    B: int = B_PRIMARY,
    seed: int = SEED,
    strata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Median, 2.5th/97.5th percentiles, mean, SD, negative fraction and zero-crossing flags."""
    stats_out: dict[str, Any] = {}
    nan_counts: dict[str, int] = {}
    for key in STAT_KEYS:
        arr = np.asarray(draw_stats[key], dtype=np.float64).ravel()
        finite = np.isfinite(arr)
        nan_count = int((~finite).sum())
        nan_counts[key] = nan_count
        clean = arr[finite]
        if clean.size == 0:
            stats_out[key] = {"point": point_stats.get(key) if point_stats else None,
                              "median": None, "lo_95": None, "hi_95": None,
                              "mean": None, "sd": None,
                              "fraction_negative": None, "ci_excludes_zero": None,
                              "ci_includes_zero": None}
            continue
        lo, med, hi = [float(x) for x in np.quantile(clean, [0.025, 0.5, 0.975])]
        # Symmetric 95% interval described by the 2.5th and 97.5th percentiles.
        ci_excludes_zero = bool(lo > 0.0 or hi < 0.0)
        stats_out[key] = {
            "point": (float(point_stats[key]) if (point_stats and key in point_stats)
                      and np.isfinite(point_stats[key]) else None),
            "median": med,
            "lo_95": lo,
            "hi_95": hi,
            "mean": float(clean.mean()),
            "sd": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
            "fraction_negative": float((clean < 0).mean()),
            "ci_excludes_zero": ci_excludes_zero,
            "ci_includes_zero": bool(not ci_excludes_zero),
            "n_finite": int(clean.size),
        }
    return {
        "sensitivity": sensitivity,
        "B": int(B),
        "seed": int(seed),
        "strata": strata or {},
        "nan_counts": nan_counts,
        "stats": stats_out,
    }


# ---------------------------------------------------------------------------
# Verdict rule (direction piece)
# ---------------------------------------------------------------------------

def evaluate_verdict(
    delta: float, c_e: float, c_w: float, recovery: float | None,
    ci_ce: Sequence[float] | None, ci_cw: Sequence[float] | None,
    *,
    material_threshold_pp: float = 1.0,
    min_abs_contribution_pp: float = 0.5,
    min_recovery: float = 0.80,
) -> dict[str, Any]:
    """Apply the direction verdict rule with the precedence stated in the plan.

    Rule text: both sides contribute as expected if each contribution has magnitude
    at least 0.5 percentage points with its 95% bootstrap interval excluding 0 and
    together they reproduce at least 80% of the actual fall; the other way if one
    contribution interval includes 0 or one side alone gives the whole fall; no
    material difference if the actual 2010->2014 fall is under 1.0 point; cannot
    tell if intervals include 0.

    Precedence used: no_material -> both_expected -> one_side_whole -> interval-zero
    cannot_tell (with literal other-way flag recorded) -> criteria-not-met cannot_tell.
    """
    delta = float(delta)
    c_e = float(c_e)
    c_w = float(c_w)

    def ci_of(pair: Sequence[float] | None) -> tuple[float, float] | None:
        if pair is None or len(pair) != 2:
            return None
        lo, hi = float(pair[0]), float(pair[1])
        if not np.isfinite(lo) or not np.isfinite(hi):
            return None
        return lo, hi

    ce_ci = ci_of(ci_ce)
    cw_ci = ci_of(ci_cw)

    def excludes_zero(ci: tuple[float, float] | None) -> bool | None:
        if ci is None:
            return None
        return bool(ci[0] > 0.0 or ci[1] < 0.0)

    def includes_zero(ci: tuple[float, float] | None) -> bool | None:
        if ci is None:
            return None
        return bool(ci[0] <= 0.0 <= ci[1])

    ce_excl = excludes_zero(ce_ci)
    cw_excl = excludes_zero(cw_ci)
    ce_incl = includes_zero(ce_ci)
    cw_incl = includes_zero(cw_ci)

    no_material = bool(abs(delta) < material_threshold_pp)
    both_negative = bool(c_e < 0.0 and c_w < 0.0)
    both_magnitude = bool(abs(c_e) >= min_abs_contribution_pp and abs(c_w) >= min_abs_contribution_pp)
    both_intervals_exclude_zero = bool(ce_excl is True and cw_excl is True)
    recovery_ok = bool(recovery is not None and np.isfinite(recovery) and recovery >= min_recovery)
    both_expected_criteria = bool(no_material is False and both_negative and both_magnitude
                                  and both_intervals_exclude_zero and recovery_ok)

    one_interval_includes_zero = bool((ce_incl is True) or (cw_incl is True))
    one_side_alone = bool(abs(c_e) >= abs(delta) or abs(c_w) >= abs(delta))
    # A later-material clause check for exact equality at 1.0: delta=1.0 is NOT under 1.0.
    if no_material:
        verdict = "no material difference"
    elif both_expected_criteria:
        verdict = "both sides contribute as expected"
    elif one_side_alone:
        verdict = "the other way (one side alone accounts for the whole fall)"
    elif one_interval_includes_zero:
        verdict = "cannot tell (one contribution interval includes 0)"
    else:
        verdict = "cannot tell (criteria not met; no one-sided full account)"

    literal_other_way_flag = bool(one_interval_includes_zero or one_side_alone)
    literal_cannot_tell_flag = bool(one_interval_includes_zero)
    literal_no_material_flag = bool(no_material)
    literal_both_expected_flag = bool(no_material is False and both_expected_criteria)

    return {
        "verdict": verdict,
        "verdict_code": {
            "no material difference": "no_material_difference",
            "both sides contribute as expected": "both_sides_expected",
            "the other way (one side alone accounts for the whole fall)": "other_way_one_side_alone",
            "cannot tell (one contribution interval includes 0)": "cannot_tell_interval_includes_zero",
            "cannot tell (criteria not met; no one-sided full account)": "cannot_tell_criteria_not_met",
        }[verdict],
        "booleans": {
            "no_material_difference": no_material,
            "delta_under_1_0_pp": no_material,   # alias of the literal clause
            "both_contributions_negative": both_negative,
            "both_magnitudes_at_least_0_5_pp": both_magnitude,
            "both_intervals_exclude_zero": both_intervals_exclude_zero,
            "recovery_at_least_0_80": recovery_ok,
            "both_sides_contribute_as_expected": both_expected_criteria,
            "one_interval_includes_zero": one_interval_includes_zero,
            "one_side_alone_accounts_for_whole_fall": one_side_alone,
            "ci_ce_excludes_zero": ce_excl,
            "ci_cw_excludes_zero": cw_excl,
            "ci_ce_includes_zero": ce_incl,
            "ci_cw_includes_zero": cw_incl,
        },
        # Raw clause flags exactly as the verbatim sentence pairs them.
        "clause_flags": {
            "both_sides_expected_clause": literal_both_expected_flag,
            "other_way_clause_interval_includes_zero": literal_cannot_tell_flag,
            "other_way_clause_one_side_alone": one_side_alone,
            "no_material_difference_clause": literal_no_material_flag,
            "cannot_tell_clause_intervals_include_zero": literal_cannot_tell_flag,
            "literal_other_way_flag": literal_other_way_flag,
            "literal_other_way_flag_when_label_is_cannot_tell": bool(
                verdict.startswith("cannot tell") and literal_other_way_flag),
        },
        "inputs": {
            "delta": delta, "C_E": c_e, "C_W": c_w,
            "recovery": (None if recovery is None else float(recovery)),
            "ci_ce_95": ce_ci, "ci_cw_95": cw_ci,
            "material_threshold_pp": material_threshold_pp,
            "min_abs_contribution_pp": min_abs_contribution_pp,
            "min_recovery": min_recovery,
        },
        "interval_evidence": {
            "C_E_ci_excludes_zero": ce_excl,
            "C_W_ci_excludes_zero": cw_excl,
            "both_exclude_zero": both_intervals_exclude_zero,
        },
    }


# ---------------------------------------------------------------------------
# Toy unit checks (Stage 4 of the testing plan)
# ---------------------------------------------------------------------------

def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and abs(float(a) - float(b)) <= tol)


def run_unit_checks() -> list[dict[str, Any]]:
    """Toy-data formula tests and synthetic verdict cases. Returns check records."""
    checks: list[dict[str, Any]] = []

    def record(name: str, value: Any, expected: Any, passed: bool, note: str = "",
               tolerance: float | None = None) -> None:
        checks.append({
            "stage": "stage4_unit_tests", "name": name,
            "value": value, "expected": expected, "tolerance": tolerance,
            "pass": bool(passed), "note": note,
        })

    # 1. Basic gap: five weekday dates at 10 births and two weekend dates at 5 births.
    wd = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    we = np.array([5.0, 5.0])
    W, E = float(wd.mean()), float(we.mean())
    G = float(gap_pct(W, E))
    record("toy_gap_basic", {"W": W, "E": E, "G": G},
           {"W": 10.0, "E": 5.0, "G": 50.0}, _close(W, 10.0) and _close(E, 5.0) and _close(G, 50.0))

    # 2. Decomposition on a toy 2010/2014 (W10=10,E10=5,W14=8,E14=6).
    toy = decompose_point(10.0, 5.0, 8.0, 6.0, n_wd10=5, n_we10=2, n_wd14=5, n_we14=2)
    expected = {
        "G2010": 50.0, "G2014": 25.0, "delta": -25.0,
        "G_E": 40.0, "G_W": 37.5, "C_E": -10.0, "C_W": -12.5,
        "sum_C": -22.5, "interaction": -2.5, "interaction_algebra": -2.5,
        "share_E": 0.4, "share_W": 0.5, "recovery": 0.9,
        "G_prop": 50.0, "delta_prop": 0.0,
    }
    mismatches = {k: (toy[k], expected[k]) for k, v in expected.items() if not _close(toy[k], v, 1e-8)}
    record("toy_decomposition", toy, expected, len(mismatches) == 0,
           note=(f"mismatches={mismatches}" if mismatches else "all 14 toy stats match within 1e-8"))

    # Identity tests on the toy.
    ids = {
        "C_E=G_E-G2010": _close(toy["C_E"], toy["G_E"] - toy["G2010"]),
        "C_W=G_W-G2010": _close(toy["C_W"], toy["G_W"] - toy["G2010"]),
        "delta=C_E+C_W+interaction": _close(toy["delta"], toy["C_E"] + toy["C_W"] + toy["interaction"]),
        "interaction_algebra_identity": _close(toy["interaction"], toy["interaction_algebra"], 1e-8),
        "G_prop=G2010": _close(toy["G_prop"], toy["G2010"], 1e-12),
        "delta_prop=0": _close(toy["delta_prop"], 0.0, 1e-12),
    }
    record("toy_identities", ids, "all true", all(ids.values()))

    # 3. gap_pct rejects non-positive / non-finite W.
    rejected = False
    try:
        gap_pct(0.0, 5.0)
    except ValueError:
        rejected = True
    record("gap_pct_rejects_zero_W", rejected, True, rejected)

    # 4. Bootstrap toy: constant strata give constant G=50 on every draw; repeat with
    #    the same seed reproduces identical arrays.
    bd = bootstrap_day(wd, we, wd, we, B=20, seed=SEED)
    const_ok = bool(np.allclose(bd["stats"]["G2010"], 50.0) and np.allclose(bd["stats"]["G_W"], 50.0)
                    and np.allclose(bd["stats"]["delta"], 0.0))
    # delta==0 draws must give NaN ratios, never invented numbers.
    nan_guard = bool(np.all(~np.isfinite(bd["stats"]["recovery"])) and np.all(~np.isfinite(bd["stats"]["share_E"])))
    bd2 = bootstrap_day(wd, we, wd, we, B=20, seed=SEED)
    same = all(np.array_equal(bd["stats"][k], bd2["stats"][k], equal_nan=True) for k in STAT_KEYS)
    record("toy_bootstrap_constant", {"G2010_all_50": const_ok, "nan_ratio_guard": nan_guard, "same_seed_identical": same},
           "all true", const_ok and nan_guard and same)

    # Variable toy strata: bootstrap shape finite and quantile ordered.
    rng = np.random.default_rng(7)
    toy_wd10 = rng.integers(8000, 14000, 261).astype(float)
    toy_we10 = rng.integers(5000, 9000, 104).astype(float)
    toy_wd14 = rng.integers(8000, 14000, 261).astype(float)
    toy_we14 = rng.integers(5000, 9000, 104).astype(float)
    tb = bootstrap_day(toy_wd10, toy_we10, toy_wd14, toy_we14, B=2000, seed=SEED)
    finite = all(np.all(np.isfinite(tb["stats"][k])) for k in STAT_KEYS)
    ordered = all(np.quantile(tb["stats"][k], 0.025) <= np.quantile(tb["stats"][k], 0.5)
                  <= np.quantile(tb["stats"][k], 0.975) for k in ("delta", "C_E", "C_W", "recovery"))
    record("toy_bootstrap_variable", {"B": 2000, "finite": finite, "quantile_ordered": ordered},
           "finite and ordered", finite and ordered)

    # Block bootstrap toy: 52 blocks x (5 weekday, 2 weekend); constant strata -> delta 0.
    blocks_wd = np.full((52, 5), 10.0)
    blocks_we = np.full((52, 2), 5.0)
    bb = bootstrap_block(blocks_wd, blocks_we, blocks_wd, blocks_we, B=20, seed=SEED)
    bb_ok = bool(np.allclose(bb["stats"]["G2010"], 50.0) and np.allclose(bb["stats"]["delta"], 0.0))
    record("toy_block_bootstrap", bb_ok, True, bb_ok,
           note="52 blocks of 5 weekday/2 weekend constant dates give G=50 on every draw")

    # 5. Verdict synthetic cases (each case expects a verdict and selected booleans).
    cases = [
        dict(name="both_sides_expected", delta=-3.33, c_e=-1.94, c_w=-1.35, recovery=0.987,
             ci_ce=(-3.24, -0.74), ci_cw=(-2.17, -0.53),
             expected="both sides contribute as expected", flags={"both_sides_contribute_as_expected": True,
             "no_material_difference": False, "one_interval_includes_zero": False,
             "one_side_alone_accounts_for_whole_fall": False}),
        dict(name="interval_crosses_zero_cannot_tell", delta=-3.33, c_e=-1.94, c_w=-1.35, recovery=0.987,
             ci_ce=(-3.24, 0.30), ci_cw=(-2.17, -0.53),
             expected="cannot tell (one contribution interval includes 0)",
             flags={"one_interval_includes_zero": True, "cannot_tell_clause_intervals_include_zero": True,
                    "literal_other_way_flag": True, "literal_other_way_flag_when_label_is_cannot_tell": True,
                    "both_sides_contribute_as_expected": False}),
        dict(name="one_side_alone_whole_fall", delta=-3.33, c_e=-3.40, c_w=-0.30, recovery=1.0,
             ci_ce=(-4.2, -2.6), ci_cw=(-1.0, 0.10),
             expected="the other way (one side alone accounts for the whole fall)",
             flags={"one_side_alone_accounts_for_whole_fall": True, "one_interval_includes_zero": True,
                    "both_sides_contribute_as_expected": False}),
        dict(name="delta_under_1_0_no_material", delta=-0.9, c_e=-0.6, c_w=-0.5, recovery=1.0,
             ci_ce=(-1.1, -0.1), ci_cw=(-0.9, -0.1),
             expected="no material difference",
             flags={"no_material_difference": True, "delta_under_1_0_pp": True}),
        dict(name="delta_exactly_1_0_not_under_1_0", delta=-1.0, c_e=-0.6, c_w=-0.5, recovery=1.1,
             ci_ce=(-1.1, -0.1), ci_cw=(-0.9, -0.1),
             expected="both sides contribute as expected",
             flags={"no_material_difference": False, "both_sides_contribute_as_expected": True}),
        dict(name="magnitude_below_0_5", delta=-1.3, c_e=-0.3, c_w=-1.1, recovery=1.077,
             ci_ce=(-0.6, -0.05), ci_cw=(-1.6, -0.6),
             expected="cannot tell (criteria not met; no one-sided full account)",
             flags={"both_magnitudes_at_least_0_5_pp": False, "one_side_alone_accounts_for_whole_fall": False}),
        dict(name="recovery_below_0_80", delta=-3.3, c_e=-1.0, c_w=-1.0, recovery=0.606,
             ci_ce=(-1.6, -0.4), ci_cw=(-1.6, -0.4),
             expected="cannot tell (criteria not met; no one-sided full account)",
             flags={"recovery_at_least_0_80": False, "both_intervals_exclude_zero": True,
                    "both_contributions_negative": True, "one_side_alone_accounts_for_whole_fall": False}),
    ]
    for case in cases:
        got = evaluate_verdict(case["delta"], case["c_e"], case["c_w"], case["recovery"],
                               case["ci_ce"], case["ci_cw"])
        verdict_ok = got["verdict"] == case["expected"]
        flag_mismatch = {}
        all_flags = {**got["booleans"], **got["clause_flags"]}
        for k, want in case["flags"].items():
            if all_flags.get(k) != want:
                flag_mismatch[k] = (all_flags.get(k), want)
        record(f"verdict_case_{case['name']}", {"verdict": got["verdict"],
                                                 "flag_mismatches": flag_mismatch},
               {"verdict": case["expected"], "flag_mismatches": {}},
               verdict_ok and not flag_mismatch,
               note=("ok" if verdict_ok and not flag_mismatch else "see mismatches"))

    return checks
