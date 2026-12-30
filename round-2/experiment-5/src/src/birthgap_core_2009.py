#!/usr/bin/env python3
"""Pure statistical core for the 2009-anchored weekday-weekend birth-gap decomposition.

No file I/O and no downloads. All functions accept plain numbers or NumPy arrays,
so the same code serves point estimates, bootstrap draws, toy unit checks and the
secondary holiday diagnostic.

Definitions fixed by the direction / shared protocol (base year b = 2009, comparison
year 2014):
  W_y = per-date mean births on Monday-Friday dates
  E_y = per-date mean births on Saturday-Sunday dates
  G_y = 100 * (W_y - E_y) / W_y = 100 * (1 - E_y / W_y)   percent; positive = fewer weekend births
  delta = G_2014 - G_2009
  G_E = 100 * (W_2009 - E_2014) / W_2009   weekend-only what-if gap (weekday mean held at 2009)
  G_W = 100 * (W_2014 - E_2009) / W_2014   weekday-only what-if gap (weekend mean held at 2009)
  C_E = G_E - G_2009                       weekend-only contribution (percentage points)
  C_W = G_W - G_2009                       weekday-only contribution (percentage points)
  sum_C = C_E + C_W
  interaction = delta - sum_C = 100*(E_2014-E_2009)*(1/W_2009 - 1/W_2014)
  share_E = C_E/delta, share_W = C_W/delta, recovery = sum_C/delta
  uniform-date reference: equal births on every date -> G = 0 (weekday date share 5/7)
  uniform proportional decline: scale every date by K = total_2014/total_2009 ->
    W_prop = K*W_2009, E_prop = K*E_2009, G_prop = G_2009, delta_prop = 0 exactly.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

SEED = 12345
B_PRIMARY = 2000
BASE_YEAR = 2009
COMP_YEAR = 2014
CONTRAST_BASE_YEAR = 2010

# 14 statistics written to decomposition_2009_anchor.csv and the bootstrap summary.
STAT_KEYS: tuple[str, ...] = (
    "G_2009", "G_2014", "delta", "G_E", "G_W", "C_E", "C_W",
    "sum_C", "interaction", "share_E", "share_W", "recovery",
    "G_prop", "delta_prop",
)

# Five supplementary per-draw diagnostics for the uniform proportional-decline baseline.
UNIFORM_KEYS: tuple[str, ...] = (
    "uniform_K", "uniform_W_prop", "uniform_E_prop",
    "uniform_G_scaled", "uniform_delta_scaled",
)
ALL_DRAW_KEYS: tuple[str, ...] = STAT_KEYS + UNIFORM_KEYS

STAT_DESCRIPTIONS: dict[str, str] = {
    "G_2009": "observed 2009 weekday-weekend gap G_2009 = 100*(1-E_2009/W_2009), percent",
    "G_2014": "observed 2014 weekday-weekend gap G_2014 = 100*(1-E_2014/W_2014), percent",
    "delta": "observed gap change G_2014 - G_2009, percentage points",
    "G_E": "weekend-only what-if gap 100*(1-E_2014/W_2009), percent",
    "G_W": "weekday-only what-if gap 100*(1-E_2009/W_2014), percent",
    "C_E": "weekend-only contribution G_E - G_2009, percentage points",
    "C_W": "weekday-only contribution G_W - G_2009, percentage points",
    "sum_C": "additive sum C_E + C_W, percentage points",
    "interaction": "delta - (C_E + C_W), percentage points",
    "share_E": "C_E/delta, fraction of observed fall",
    "share_W": "C_W/delta, fraction of observed fall",
    "recovery": "(C_E+C_W)/delta = sum_C/delta, fraction of observed fall reproduced",
    "G_prop": "uniform proportional-decline baseline gap (equals G_2009), percent",
    "delta_prop": "uniform proportional-decline baseline gap change (equals 0 exactly), percentage points",
}

STAT_UNITS: dict[str, str] = {
    **{k: "percent" for k in ("G_2009", "G_2014", "G_E", "G_W", "G_prop")},
    **{k: "percentage_points" for k in ("delta", "C_E", "C_W", "sum_C", "interaction", "delta_prop")},
    **{k: "fraction" for k in ("share_E", "share_W", "recovery")},
}

UNIFORM_DESCRIPTIONS: dict[str, str] = {
    "uniform_K": "uniform proportional-decline scale factor K = total_2014/total_2009",
    "uniform_W_prop": "uniform proportional-decline weekday per-date mean K*W_2009",
    "uniform_E_prop": "uniform proportional-decline weekend per-date mean K*E_2009",
    "uniform_G_scaled": "float-level gap of the scaled means 100*(1-E_prop/W_prop)",
    "uniform_delta_scaled": "float-level scaled gap change uniform_G_scaled - G_2009_draw",
}

UNIFORM_UNITS: dict[str, str] = {
    "uniform_K": "ratio",
    "uniform_W_prop": "births_per_date",
    "uniform_E_prop": "births_per_date",
    "uniform_G_scaled": "percent",
    "uniform_delta_scaled": "percentage_points",
}

VERDICT_RULE_TEXT = (
    "Precedence on actual values: (1) no_material_difference if |delta| < 1.0 point; "
    "(2) else both_sides_expected if C_E < 0 and C_W < 0, each magnitude at least 0.5 points, "
    "each contribution's 95% interval excludes zero, and recovery at least 0.80; "
    "(3) else one_side if |C_E| >= |delta| or |C_W| >= |delta| (literal rule); "
    "(4) else cannot_tell if a contribution interval includes zero or criteria fail "
    "without a one-sided full account. Thresholds and precedence are never changed."
)

THRESHOLDS: dict[str, float] = {
    "material_threshold_pp": 1.0,
    "min_abs_contribution_pp": 0.5,
    "min_recovery": 0.80,
}

VERDICT_PLAIN_WORDING: dict[str, str] = {
    "no_material_difference": "no material difference",
    "both_sides_expected": "both sides contribute as expected",
    "one_side": "one side alone accounts for the whole fall",
    "cannot_tell": "cannot tell",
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
    W_b: Any, E_b: Any, W_14: Any, E_14: Any,
    *, n_wd_b: int = 261, n_we_b: int = 104,
    n_wd14: int = 261, n_we14: int = 104,
) -> dict[str, np.ndarray]:
    """Vectorised decomposition over array inputs (scalars also accepted).

    n_wd_b/n_we_b and n_wd14/n_we14 are the date counts behind each per-date mean.
    They only enter the uniform proportional-decline baseline K = total14/totalb.
    """
    arrays = np.broadcast_arrays(
        np.asarray(W_b, dtype=np.float64), np.asarray(E_b, dtype=np.float64),
        np.asarray(W_14, dtype=np.float64), np.asarray(E_14, dtype=np.float64),
    )
    Wb_a, Eb_a, W14_a, E14_a = arrays

    G_b = gap_pct(Wb_a, Eb_a)
    G_14 = gap_pct(W14_a, E14_a)
    delta = G_14 - G_b
    G_E = gap_pct(Wb_a, E14_a)          # weekday mean held at base year b
    G_W = gap_pct(W14_a, Eb_a)          # weekend mean held at base year b
    C_E = G_E - G_b
    C_W = G_W - G_b
    sum_C = C_E + C_W
    interaction = delta - sum_C
    interaction_algebra = 100.0 * (E14_a - Eb_a) * (1.0 / Wb_a - 1.0 / W14_a)

    with np.errstate(divide="ignore", invalid="ignore"):
        safe_delta = delta != 0.0
        share_E = np.where(safe_delta, C_E / delta, np.nan)
        share_W = np.where(safe_delta, C_W / delta, np.nan)
        recovery = np.where(safe_delta, sum_C / delta, np.nan)

    total_b = n_wd_b * Wb_a + n_we_b * Eb_a
    total_14 = n_wd14 * W14_a + n_we14 * E14_a
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_total = total_b > 0.0
        K = np.where(safe_total, total_14 / total_b, np.nan)
    W_prop = K * Wb_a
    E_prop = K * Eb_a
    with np.errstate(divide="ignore", invalid="ignore"):
        G_prop_scaled = np.where(np.isfinite(K) & (K * Wb_a > 0.0),
                                 100.0 * (1.0 - E_prop / W_prop), np.nan)

    # Canonical identities: scaling every date by the same K leaves G unchanged.
    G_prop = G_b.copy()
    delta_prop = np.zeros_like(G_b)

    return {
        "G_2009": G_b, "G_2014": G_14, "delta": delta,
        "G_E": G_E, "G_W": G_W, "C_E": C_E, "C_W": C_W,
        "sum_C": sum_C, "interaction": interaction,
        "interaction_algebra": interaction_algebra,
        "share_E": share_E, "share_W": share_W, "recovery": recovery,
        "G_prop": G_prop, "delta_prop": delta_prop,
        "uniform_K": K, "uniform_W_prop": W_prop, "uniform_E_prop": E_prop,
        "uniform_G_scaled": G_prop_scaled,
        "uniform_delta_scaled": G_prop_scaled - G_b,
    }


def decompose_point(
    W_b: float, E_b: float, W_14: float, E_14: float,
    *, n_wd_b: int = 261, n_we_b: int = 104,
    n_wd14: int = 261, n_we14: int = 104,
) -> dict[str, float]:
    """Point decomposition as plain Python floats (NaN where a zero delta blocks a ratio)."""
    raw = decompose_values(W_b, E_b, W_14, E_14,
                           n_wd_b=n_wd_b, n_we_b=n_we_b,
                           n_wd14=n_wd14, n_we14=n_we14)
    out: dict[str, float] = {}
    for key, value in raw.items():
        arr = np.asarray(value, dtype=np.float64)
        out[key] = float(arr.item()) if arr.size == 1 else float(arr[0])
    return out


def bootstrap_day(
    wd_b: np.ndarray, we_b: np.ndarray, wd_14: np.ndarray, we_14: np.ndarray,
    *, B: int = B_PRIMARY, seed: int = SEED,
) -> dict[str, Any]:
    """Day-level primary bootstrap: resample weekday and weekend dates separately with
    replacement within each year. Denominators stay the stratum date counts.

    Per replicate b the draw order is exactly: base-year weekday (261 indices over
    the base weekday stratum), base-year weekend (104), 2014 weekday (261), 2014
    weekend (104). The same seed reproduces the arrays byte-identically.
    """
    wd_b_a = np.asarray(wd_b, dtype=np.float64).ravel()
    we_b_a = np.asarray(we_b, dtype=np.float64).ravel()
    wd14_a = np.asarray(wd_14, dtype=np.float64).ravel()
    we14_a = np.asarray(we_14, dtype=np.float64).ravel()
    for name, arr in (("wd_b", wd_b_a), ("we_b", we_b_a), ("wd14", wd14_a), ("we14", we14_a)):
        if arr.size == 0:
            raise ValueError(f"bootstrap_day: empty stratum {name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"bootstrap_day: non-finite births in stratum {name}")

    rng = np.random.default_rng(int(seed))
    n_b = int(B)
    Wb_draw = np.empty(n_b, dtype=np.float64)
    Eb_draw = np.empty(n_b, dtype=np.float64)
    W14_draw = np.empty(n_b, dtype=np.float64)
    E14_draw = np.empty(n_b, dtype=np.float64)
    for i in range(n_b):
        Wb_draw[i] = wd_b_a[rng.integers(0, wd_b_a.size, wd_b_a.size)].mean()
        Eb_draw[i] = we_b_a[rng.integers(0, we_b_a.size, we_b_a.size)].mean()
        W14_draw[i] = wd14_a[rng.integers(0, wd14_a.size, wd14_a.size)].mean()
        E14_draw[i] = we14_a[rng.integers(0, we14_a.size, we14_a.size)].mean()

    raw = decompose_values(
        Wb_draw, Eb_draw, W14_draw, E14_draw,
        n_wd_b=wd_b_a.size, n_we_b=we_b_a.size,
        n_wd14=wd14_a.size, n_we14=we14_a.size,
    )
    stats = {k: np.asarray(raw[k], dtype=np.float64) for k in ALL_DRAW_KEYS}
    return {
        "sensitivity": "day_level",
        "B": n_b,
        "seed": int(seed),
        "strata": {
            "base_year_weekday_dates": int(wd_b_a.size), "base_year_weekend_dates": int(we_b_a.size),
            "comparison_year_weekday_dates": int(wd14_a.size), "comparison_year_weekend_dates": int(we14_a.size),
            "weekday_dates_per_draw": int(wd_b_a.size), "weekend_dates_per_draw": int(we_b_a.size),
        },
        "resampled_means": {"W_2009": Wb_draw, "E_2009": Eb_draw,
                            "W_2014": W14_draw, "E_2014": E14_draw},
        "stats": stats,
        "interaction_algebra": np.asarray(raw["interaction_algebra"], dtype=np.float64),
    }


def bootstrap_block(
    blocks_wd_b: np.ndarray, blocks_we_b: np.ndarray,
    blocks_wd14: np.ndarray, blocks_we14: np.ndarray,
    *, B: int = B_PRIMARY, seed: int = SEED,
) -> dict[str, Any]:
    """Seven-day-block confirmation: resample whole blocks with replacement within each
    year. For each replicate the base-year weekday block array, base-year weekend block
    array, 2014 weekday block array and 2014 weekend block array share the YEAR's single
    block-index draw. Per-draw denominators are 260 weekday dates (52 blocks x 5) and
    104 weekend dates (52 blocks x 2)."""
    vals = [np.asarray(x, dtype=np.float64) for x in (blocks_wd_b, blocks_we_b,
                                                     blocks_wd14, blocks_we14)]
    for name, arr in zip(("blocks_wd_b", "blocks_we_b", "blocks_wd14", "blocks_we14"), vals):
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"bootstrap_block: {name} must be 2-D with at least one block")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"bootstrap_block: non-finite births in {name}")
    nblk_b_w, per_w_b = vals[0].shape
    nblk_b_e, per_e_b = vals[1].shape
    nblk14_w, per_w14 = vals[2].shape
    nblk14_e, per_e14 = vals[3].shape
    if nblk_b_w != nblk_b_e or nblk14_w != nblk14_e:
        raise ValueError("bootstrap_block: weekday and weekend block counts differ within a year")

    rng = np.random.default_rng(int(seed))
    n_b = int(B)
    Wb_draw = np.empty(n_b, dtype=np.float64)
    Eb_draw = np.empty(n_b, dtype=np.float64)
    W14_draw = np.empty(n_b, dtype=np.float64)
    E14_draw = np.empty(n_b, dtype=np.float64)
    for i in range(n_b):
        i_b = rng.integers(0, nblk_b_w, nblk_b_w)
        i_14 = rng.integers(0, nblk14_w, nblk14_w)
        Wb_draw[i] = vals[0][i_b].reshape(-1).mean()
        Eb_draw[i] = vals[1][i_b].reshape(-1).mean()   # same block draw for base year
        W14_draw[i] = vals[2][i_14].reshape(-1).mean()
        E14_draw[i] = vals[3][i_14].reshape(-1).mean() # same block draw for 2014

    raw = decompose_values(
        Wb_draw, Eb_draw, W14_draw, E14_draw,
        n_wd_b=nblk_b_w * per_w_b, n_we_b=nblk_b_e * per_e_b,
        n_wd14=nblk14_w * per_w14, n_we14=nblk14_e * per_e14,
    )
    stats = {k: np.asarray(raw[k], dtype=np.float64) for k in ALL_DRAW_KEYS}
    return {
        "sensitivity": "seven_day_block",
        "B": n_b,
        "seed": int(seed),
        "strata": {
            "blocks_base_year": int(nblk_b_w), "blocks_comparison_year": int(nblk14_w),
            "weekday_dates_per_block": int(per_w_b), "weekend_dates_per_block": int(per_e_b),
            "weekday_dates_per_draw": int(nblk_b_w * per_w_b),
            "weekend_dates_per_draw": int(nblk_b_e * per_e_b),
        },
        "resampled_means": {"W_2009": Wb_draw, "E_2009": Eb_draw,
                            "W_2014": W14_draw, "E_2014": E14_draw},
        "stats": stats,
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
    """Median, 2.5th/97.5th (NumPy linear quantiles), mean, SD, negative fraction, zero-crossing flags."""
    stats_out: dict[str, Any] = {}
    nan_counts: dict[str, int] = {}

    for key in STAT_KEYS:
        arr = np.asarray(draw_stats[key], dtype=np.float64).ravel()
        finite = np.isfinite(arr)
        nan_count = int((~finite).sum())
        nan_counts[key] = nan_count
        clean = arr[finite]
        if clean.size == 0:
            stats_out[key] = {
                "point": (float(point_stats[key]) if (point_stats and key in point_stats
                                                     and np.isfinite(point_stats[key])) else None),
                "median": None, "lo_95": None, "hi_95": None,
                "mean": None, "sd": None, "fraction_negative": None,
                "ci_excludes_zero": None, "ci_includes_zero": None,
                "n_finite": 0, "n_nan": nan_count,
            }
            continue
        lo, med, hi = [float(x) for x in np.quantile(clean, [0.025, 0.5, 0.975])]
        ci_excludes_zero = bool(lo > 0.0 or hi < 0.0)
        stats_out[key] = {
            "description": STAT_DESCRIPTIONS[key],
            "unit": STAT_UNITS[key],
            "point": (float(point_stats[key])
                      if (point_stats and key in point_stats and np.isfinite(point_stats[key])) else None),
            "median": med,
            "lo_95": lo,
            "hi_95": hi,
            "width_95": hi - lo,
            "mean": float(clean.mean()),
            "sd_draws_ddof1": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
            "min_draw": float(clean.min()),
            "max_draw": float(clean.max()),
            "fraction_negative": float((clean < 0.0).mean()),
            "ci_excludes_zero": ci_excludes_zero,
            "ci_includes_zero": bool(not ci_excludes_zero),
            "n_finite": int(clean.size),
            "n_nan": nan_count,
        }

    uniform_out: dict[str, Any] = {}
    uniform_nan: dict[str, int] = {}
    for key in UNIFORM_KEYS:
        arr = np.asarray(draw_stats[key], dtype=np.float64).ravel()
        finite = np.isfinite(arr)
        nan_count = int((~finite).sum())
        uniform_nan[key] = nan_count
        clean = arr[finite]
        if clean.size == 0:
            uniform_out[key] = {
                "description": UNIFORM_DESCRIPTIONS[key], "unit": UNIFORM_UNITS[key],
                "median": None, "lo_95": None, "hi_95": None, "mean": None,
                "sd_draws_ddof1": None, "min_draw": None, "max_draw": None,
                "n_finite": 0, "n_nan": nan_count,
            }
            continue
        lo, med, hi = [float(x) for x in np.quantile(clean, [0.025, 0.5, 0.975])]
        uniform_out[key] = {
            "description": UNIFORM_DESCRIPTIONS[key], "unit": UNIFORM_UNITS[key],
            "median": med, "lo_95": lo, "hi_95": hi, "width_95": hi - lo,
            "mean": float(clean.mean()),
            "sd_draws_ddof1": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
            "min_draw": float(clean.min()), "max_draw": float(clean.max()),
            "n_finite": int(clean.size), "n_nan": nan_count,
        }

    return {
        "sensitivity": sensitivity,
        "B": int(B),
        "seed": int(seed),
        "quantile_rule": "NumPy np.quantile default linear; 95% interval = [2.5th percentile, 97.5th percentile]; point estimate separate from draw median",
        "strata": strata or {},
        "nan_counts": nan_counts,
        "uniform_nan_counts": uniform_nan,
        "stats": stats_out,
        "uniform_baseline_diagnostics": uniform_out,
    }


def _as_float_ci(pair: Sequence[float] | None) -> tuple[float, float] | None:
    if pair is None or len(pair) != 2:
        return None
    lo, hi = float(pair[0]), float(pair[1])
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    return lo, hi


def evaluate_verdict(
    delta: float, c_e: float, c_w: float, recovery: float | None,
    ci_ce: Sequence[float] | None, ci_cw: Sequence[float] | None,
    *, ci_delta: Sequence[float] | None = None,
    material_threshold_pp: float = 1.0,
    min_abs_contribution_pp: float = 0.5,
    min_recovery: float = 0.80,
) -> dict[str, Any]:
    """Apply the direction verdict rule literally, with the stated precedence.

    Precedence: no_material_difference -> both_sides_expected -> one_side -> cannot_tell.
    A contribution interval that includes zero does NOT automatically produce cannot_tell
    when the one_side clause (|C_E| >= |delta| or |C_W| >= |delta|) is satisfied earlier.
    """
    delta = float(delta)
    c_e = float(c_e)
    c_w = float(c_w)

    ce_ci = _as_float_ci(ci_ce)
    cw_ci = _as_float_ci(ci_cw)
    delta_ci = _as_float_ci(ci_delta)

    def valid_ci(ci: tuple[float, float] | None) -> bool:
        return ci is not None and ci[0] <= ci[1]

    def excludes_zero(ci: tuple[float, float] | None) -> bool | None:
        if ci is None or ci[0] > ci[1]:
            return None
        return bool(ci[0] > 0.0 or ci[1] < 0.0)

    def includes_zero(ci: tuple[float, float] | None) -> bool | None:
        if ci is None or ci[0] > ci[1]:
            return None
        return bool(ci[0] <= 0.0 <= ci[1])

    ce_valid = valid_ci(ce_ci)
    cw_valid = valid_ci(cw_ci)
    ce_excl = excludes_zero(ce_ci) if ce_valid else None
    cw_excl = excludes_zero(cw_ci) if cw_valid else None
    ce_incl = includes_zero(ce_ci) if ce_valid else None
    cw_incl = includes_zero(cw_ci) if cw_valid else None
    delta_excl = excludes_zero(delta_ci) if valid_ci(delta_ci) else None
    delta_incl = includes_zero(delta_ci) if valid_ci(delta_ci) else None

    delta_finite = bool(np.isfinite(delta))
    contribs_finite = bool(np.isfinite(c_e) and np.isfinite(c_w))
    recovery_finite = bool(recovery is not None and np.isfinite(float(recovery)))
    finite_inputs = bool(delta_finite and contribs_finite and recovery_finite
                         and ce_valid and cw_valid)

    no_material = bool(delta_finite and abs(delta) < material_threshold_pp)
    delta_under_1_0 = bool(abs(delta) < material_threshold_pp)
    both_negative = bool(c_e < 0.0 and c_w < 0.0)
    both_magnitude = bool(abs(c_e) >= min_abs_contribution_pp and abs(c_w) >= min_abs_contribution_pp)
    both_intervals_exclude_zero = bool(ce_excl is True and cw_excl is True)
    recovery_ok = bool(recovery_finite and float(recovery) >= min_recovery)
    both_expected_criteria = bool(
        finite_inputs and no_material is False and both_negative and both_magnitude
        and both_intervals_exclude_zero and recovery_ok
    )

    one_interval_includes_zero = bool(ce_incl is True or cw_incl is True)
    one_side_alone = bool(abs(c_e) >= abs(delta) or abs(c_w) >= abs(delta))

    if no_material:
        verdict_code = "no_material_difference"
        branch = "1_no_material_difference"
    elif finite_inputs and both_expected_criteria:
        verdict_code = "both_sides_expected"
        branch = "2_both_sides_expected"
    elif delta_finite and contribs_finite and one_side_alone:
        verdict_code = "one_side"
        branch = "3_one_side"
    elif not finite_inputs or not delta_finite or not contribs_finite:
        verdict_code = "cannot_tell"
        branch = "0_cannot_tell_nonfinite_inputs_or_missing_interval"
    elif one_interval_includes_zero:
        verdict_code = "cannot_tell"
        branch = "4_cannot_tell_interval_includes_zero"
    else:
        verdict_code = "cannot_tell"
        branch = "4_cannot_tell_criteria_failed"

    # Which contribution(s) alone account for at least the whole fall; literal rule.
    qualifying: list[dict[str, Any]] = []
    margins = {}
    for side, value in (("weekend", c_e), ("weekday", c_w)):
        margin = abs(value) - abs(delta)
        margins[side] = margin
        if abs(value) >= abs(delta):
            qualifying.append({"contribution": "C_E" if side == "weekend" else "C_W",
                               "side": side, "value": value, "margin_points": margin})
    dominant_side = None
    dominant_contribution = None
    dominant_value = None
    dominant_margin = None
    if qualifying:
        dominant = max(qualifying, key=lambda q: abs(q["value"]))
        dominant_side = dominant["side"]
        dominant_contribution = dominant["contribution"]
        dominant_value = dominant["value"]
        dominant_margin = dominant["margin_points"]
    same_sign_dominant = (None if dominant_value is None
                          else bool(np.sign(dominant_value) == np.sign(delta) and dominant_value * delta > 0.0))
    dominant_label = None
    if dominant_side is not None:
        dominant_label = "weekday-only" if dominant_side == "weekday" else "weekend-only"

    plain_wording = VERDICT_PLAIN_WORDING[verdict_code]
    if verdict_code == "one_side" and dominant_label is not None:
        plain_wording = f"{plain_wording} ({dominant_label})"

    criteria_failed: list[str] = []
    if not no_material and not both_expected_criteria:
        if not both_negative:
            criteria_failed.append("both_contributions_negative")
        if not both_magnitude:
            criteria_failed.append("both_magnitudes_at_least_0.5_pp")
        if not both_intervals_exclude_zero:
            criteria_failed.append("both_intervals_exclude_zero")
        if not recovery_ok:
            criteria_failed.append("recovery_at_least_0.80")
    if verdict_code == "cannot_tell":
        if not finite_inputs:
            criteria_failed.append("finite_inputs_and_contributions_intervals_available")
        if one_interval_includes_zero:
            criteria_failed.append("one_contribution_interval_includes_zero")
        if not one_side_alone:
            criteria_failed.append("no_one_sided_full_account")

    max_side_margin = max(margins["weekend"], margins["weekday"])
    max_abs_contribution = max(abs(c_e), abs(c_w))

    return {
        "verdict": plain_wording,
        "verdict_code": verdict_code,
        "precedence_branch": branch,
        "rule_text": VERDICT_RULE_TEXT,
        "thresholds": {
            "material_threshold_pp": float(material_threshold_pp),
            "min_abs_contribution_pp": float(min_abs_contribution_pp),
            "min_recovery": float(min_recovery),
        },
        "booleans": {
            "no_material_difference": no_material,
            "delta_under_1_0_pp": delta_under_1_0,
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
            "ci_delta_excludes_zero": delta_excl,
            "ci_delta_includes_zero": delta_incl,
            "finite_inputs_and_intervals": finite_inputs,
        },
        "clause_flags": {
            "no_material_difference_clause": no_material,
            "both_sides_expected_clause": both_expected_criteria,
            "both_expected_criteria": both_expected_criteria,
            "one_interval_includes_zero": one_interval_includes_zero,
            "one_side_alone_accounts_for_whole_fall": one_side_alone,
            "literal_other_way_flag": bool(one_interval_includes_zero or one_side_alone),
            "literal_other_way_flag_when_label_is_cannot_tell": bool(
                verdict_code == "cannot_tell" and (one_interval_includes_zero or one_side_alone)),
        },
        "inputs": {
            "delta": delta, "C_E": c_e, "C_W": c_w,
            "recovery": (None if recovery is None else float(recovery)),
            "ci_ce_95": ce_ci, "ci_cw_95": cw_ci, "ci_delta_95": delta_ci,
            "material_threshold_pp": float(material_threshold_pp),
            "min_abs_contribution_pp": float(min_abs_contribution_pp),
            "min_recovery": float(min_recovery),
        },
        "interval_evidence": {
            "C_E_ci_excludes_zero": ce_excl,
            "C_W_ci_excludes_zero": cw_excl,
            "delta_ci_excludes_zero": delta_excl,
            "both_exclude_zero": both_intervals_exclude_zero,
        },
        "same_sign_dominant": same_sign_dominant,
        "dominant_side": dominant_side,
        "dominant_contribution": dominant_contribution,
        "dominant_value_points": dominant_value,
        "dominant_label": dominant_label,
        "one_side_qualifying_sides": qualifying,
        "one_side_margins_points": {
            "C_E_margin_abs_minus_abs_delta": margins["weekend"],
            "C_W_margin_abs_minus_abs_delta": margins["weekday"],
            "max_abs_contribution_minus_abs_delta": max_side_margin,
            "abs_C_W_minus_abs_delta": margins["weekday"],
        },
        "max_abs_contribution_points": max_abs_contribution,
        "criteria_failed": criteria_failed,
    }


def combine_strata(
    day_eval: dict[str, Any], block_eval: dict[str, Any] | None,
    *, block_available: bool = True,
) -> dict[str, Any]:
    """Require block confirmation of BOTH verdict code and zero-exclusion pattern.

    Effective verdict is the day-level code only when both labels agree and the three
    interval zero-exclusion flags (C_E, C_W, delta) agree between strata; otherwise the
    effective code is cannot_tell with reason sensitivity-dependent strata disagreement.
    """
    pattern_keys = ("ci_ce_excludes_zero", "ci_cw_excludes_zero", "ci_delta_excludes_zero")
    day_flags = {k: day_eval["booleans"].get(k) for k in pattern_keys}
    if block_eval is not None:
        block_flags = {k: block_eval["booleans"].get(k) for k in pattern_keys}
    else:
        block_flags = {k: None for k in pattern_keys}

    same_label = bool(block_eval is not None and day_eval["verdict_code"] == block_eval["verdict_code"])
    pattern_agreement = bool(block_eval is not None and all(
        day_flags[k] is not None and block_flags[k] is not None and day_flags[k] == block_flags[k]
        for k in pattern_keys))
    zero_exclusion_agreement = {
        k: {"day_level": day_flags[k], "seven_day_block": block_flags[k]}
        for k in pattern_keys
    }

    confirmed = bool(block_available and block_eval is not None and same_label and pattern_agreement)
    if confirmed:
        effective_code = day_eval["verdict_code"]
        effective_verdict = day_eval["verdict"]
        effective_source = ("primary day-level rule label; seven-day-block confirmation gives "
                            "the same label and the same zero-exclusion pattern")
        effective_reason = None
    elif not block_available or block_eval is None:
        effective_code = "cannot_tell"
        effective_verdict = VERDICT_PLAIN_WORDING["cannot_tell"]
        effective_source = "cannot_tell because the seven-day-block confirmation stratum is unavailable"
        effective_reason = "block stratum unavailable/not confirmed"
    elif not same_label:
        effective_code = "cannot_tell"
        effective_verdict = VERDICT_PLAIN_WORDING["cannot_tell"]
        effective_source = "cannot_tell: day-level and seven-day-block labels disagree"
        effective_reason = (f"sensitivity-dependent strata disagreement: day label "
                            f"{day_eval['verdict_code']} vs block label {block_eval['verdict_code']}")
    else:
        effective_code = "cannot_tell"
        effective_verdict = VERDICT_PLAIN_WORDING["cannot_tell"]
        effective_source = "cannot_tell: day-level and seven-day-block zero-exclusion patterns disagree"
        effective_reason = "sensitivity-dependent strata disagreement: zero-exclusion pattern differs"

    return {
        "effective_verdict": effective_verdict,
        "effective_verdict_code": effective_code,
        "effective_source": effective_source,
        "effective_reason": effective_reason,
        "block_confirmed": confirmed,
        "day_and_block_same_label": same_label,
        "day_and_block_zero_exclusion_agreement": zero_exclusion_agreement,
        "day_and_block_zero_pattern_agreed": pattern_agreement,
        "day_level_label": (day_eval["verdict_code"] if day_eval else None),
        "block_level_label": (block_eval["verdict_code"] if block_eval else None),
        "block_available": bool(block_available and block_eval is not None),
    }


# ---------------------------------------------------------------------------
# Stage 0 toy unit checks (thresholds/precedence locked before real data)
# ---------------------------------------------------------------------------

def run_unit_checks(*, include_datetime: bool = True) -> list[dict[str, Any]]:
    """Return a list of synthetic/unit assertions; every entry records name, passed, note."""
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, note: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "note": note})

    # (a) calendar orientation: 2009-01-01 Thursday (dow 4), 2014-01-01 Wednesday (dow 3)
    if include_datetime:
        import datetime as dt
        d09 = dt.date(2009, 1, 1).weekday() + 1
        d14 = dt.date(2014, 1, 1).weekday() + 1
        d10 = dt.date(2010, 1, 1).weekday() + 1
        add("calendar_weekday_2009_01_01_thursday_dow4", d09 == 4, f"calendar dow={d09}")
        add("calendar_weekday_2014_01_01_wednesday_dow3", d14 == 3, f"calendar dow={d14}")
        add("calendar_weekday_2010_01_01_friday_dow5", d10 == 5, f"calendar dow={d10}")

    g20 = float(gap_pct(100.0, 80.0).reshape(()))
    add("gap_pct_toy_W100_E80_equals_20", abs(g20 - 20.0) < 1e-12, f"got {g20!r}")
    g_ref = float(gap_pct(12912.5249042146, 7892.5192307692).reshape(()))
    add("gap_pct_reference_2009_equals_38.8770260711",
        abs(g_ref - 38.8770260711) < 1e-7, f"got {g_ref!r}")

    # (b) toy decomposition identities
    toy = decompose_values(12912.5249042146, 7892.5192307692,
                          12226.1149425287, 7879.9615384615)
    delta_t = float(np.asarray(toy["delta"]))
    ce_t = float(np.asarray(toy["C_E"]))
    cw_t = float(np.asarray(toy["C_W"]))
    int_t = float(np.asarray(toy["interaction"]))
    alg_t = float(np.asarray(toy["interaction_algebra"]))
    add("toy_identity_delta_equals_CE_plus_CW_plus_interaction",
        abs(delta_t - (ce_t + cw_t + int_t)) < 1e-12, f"diff={delta_t-(ce_t+cw_t+int_t)}")
    add("toy_identity_interaction_algebra",
        abs(int_t - alg_t) < 1e-9, f"diff={int_t-alg_t}")
    sh_e = float(np.asarray(toy["share_E"]))
    sh_w = float(np.asarray(toy["share_W"]))
    rec = float(np.asarray(toy["recovery"]))
    add("toy_identity_share_sum_equals_recovery",
        abs(sh_e + sh_w - rec) < 1e-12, f"diff={sh_e+sh_w-rec}")
    add("toy_identity_share_E_raw_close_plan_value",
        abs(sh_e - (-0.0292143667)) < 5e-8, f"got {sh_e!r}")
    add("toy_identity_share_W_raw_close_plan_value",
        abs(sh_w - 1.0308545470) < 5e-8, f"got {sh_w!r}")

    # (c) ratio guard: delta == 0 => NaN shares/recovery, no exception
    zero = decompose_values(100.0, 80.0, 100.0, 80.0)
    guard_ok = bool(np.isnan(np.asarray(zero["share_E"])) and np.isnan(np.asarray(zero["share_W"]))
                    and np.isnan(np.asarray(zero["recovery"])))
    add("ratio_guard_delta_zero_gives_nan_shares_recovery", guard_ok,
        f"share_E={zero['share_E']}, share_W={zero['share_W']}, recovery={zero['recovery']}")
    add("ratio_guard_nonratio_stats_finite_at_delta_zero",
        bool(np.isfinite(np.asarray(zero["delta"])) and np.isfinite(np.asarray(zero["C_E"]))
             and np.isfinite(np.asarray(zero["C_W"]))),
        "delta/C_E/C_W remain finite")

    # (d) fold and deterministic hash order
    import hashlib
    def sha(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()
    fold = int(sha(f"{SEED}:2009-01-01"), 16) % 1
    add("fold_sha256_seed_date_modulo_1_equals_0", fold == 0, f"fold={fold}")
    ids = ["2009-01-05", "2009-01-01", "2014-01-01", "2009-01-01"]
    ordered_1 = sorted(ids, key=lambda s: sha(f"{SEED}:{s}"))
    ordered_2 = sorted(ids, key=lambda s: sha(f"{SEED}:{s}"))
    add("ascending_hash_order_deterministic", ordered_1 == ordered_2,
        f"first={ordered_1[0]} last={ordered_1[-1]}")

    # Synthetic verdict matrix (i)-(xi)
    def mk_eval(delta, c_e, c_w, ci_ce, ci_cw, recovery, ci_delta=None):
        return evaluate_verdict(delta, c_e, c_w, recovery, ci_ce, ci_cw, ci_delta=ci_delta)

    # (i) 2010-style both_sides
    ev_i = mk_eval(-3.3328903, -1.9373580, -1.3526556,
                   [-3.1633, -0.6711], [-2.1720, -0.5512], 0.9871353,
                   ci_delta=[-4.8420, -1.8569])
    add("verdict_matrix_i_2010_style_both_sides_expected",
        ev_i["verdict_code"] == "both_sides_expected" and ev_i["booleans"]["both_sides_contribute_as_expected"],
        f"code={ev_i['verdict_code']}")
    # (ii) 2009-style one_side with one interval including zero (precedence)
    ev_ii = mk_eval(-3.328911, 0.097252, -3.431623,
                    [-1.14, 1.33], [-4.28, -2.55], 1.001640,
                    ci_delta=[-4.81, -1.85])
    add("verdict_matrix_ii_2009_style_one_side_precedence",
        ev_ii["verdict_code"] == "one_side"
        and ev_ii["booleans"]["one_interval_includes_zero"] is True
        and ev_ii["booleans"]["one_side_alone_accounts_for_whole_fall"] is True
        and ev_ii["booleans"]["both_sides_contribute_as_expected"] is False
        and ev_ii["booleans"]["no_material_difference"] is False
        and ev_ii["same_sign_dominant"] is True
        and ev_ii["dominant_label"] == "weekday-only",
        f"code={ev_ii['verdict_code']} same_sign={ev_ii['same_sign_dominant']} label={ev_ii['dominant_label']}")
    # (iii) |delta|=0.9 => no_material_difference despite larger contributions
    ev_iii = mk_eval(-0.9, -1.0, -2.0, [-1.8, -0.2], [-2.5, -1.5], 3.333,
                     ci_delta=[-1.3, -0.5])
    add("verdict_matrix_iii_delta_0_9_no_material_difference",
        ev_iii["verdict_code"] == "no_material_difference" and ev_iii["booleans"]["no_material_difference"] is True,
        f"code={ev_iii['verdict_code']}")
    # (iv) |delta|=1.0 exactly is NOT no_material; delta=-1.0, CE=-0.5, CW=-0.5, recovery=1.0
    ev_iv = mk_eval(-1.0, -0.5, -0.5, [-0.7, -0.3], [-0.7, -0.3], 1.0,
                    ci_delta=[-1.4, -0.6])
    add("verdict_matrix_iv_delta_1_0_exact_not_no_material_and_both_sides",
        ev_iv["verdict_code"] == "both_sides_expected" and ev_iv["booleans"]["no_material_difference"] is False,
        f"code={ev_iv['verdict_code']} no_material={ev_iv['booleans']['no_material_difference']}")
    # (v) |C_E|=0.5 exactly counts; just below fails both sides
    ev_v_ok = mk_eval(-1.25, -0.5, -0.5, [-0.7, -0.3], [-0.7, -0.3], 0.8,
                      ci_delta=[-1.6, -0.9])
    add("verdict_matrix_v_magnitude_0_5_exact_counts_both_negative",
        ev_v_ok["booleans"]["both_magnitudes_at_least_0_5_pp"] is True,
        f"magnitude_ok={ev_v_ok['booleans']['both_magnitudes_at_least_0_5_pp']} code={ev_v_ok['verdict_code']}")
    ev_v_below = mk_eval(-1.5, -0.499, -0.7, [-0.8, -0.2], [-1.0, -0.4], (0.499+0.7)/1.5,
                         ci_delta=[-2.0, -1.0])
    add("verdict_matrix_v_magnitude_below_0_5_fails_both_sides",
        ev_v_below["booleans"]["both_sides_contribute_as_expected"] is False
        and ev_v_below["verdict_code"] == "cannot_tell",
        f"code={ev_v_below['verdict_code']} both_expected={ev_v_below['booleans']['both_sides_contribute_as_expected']}")
    # (vi) recovery 0.80 exact passes; 0.7999 fails
    ev_vi_pass = mk_eval(-1.25, -0.5, -0.5, [-0.7, -0.3], [-0.7, -0.3], 1.0/1.25,
                         ci_delta=[-1.6, -0.9])
    ev_vi_fail = mk_eval(-1.2501, -0.5, -0.5, [-0.7, -0.3], [-0.7, -0.3], 1.0/1.2501,
                         ci_delta=[-1.6, -0.9])
    add("verdict_matrix_vi_recovery_0_80_exact_passes",
        ev_vi_pass["booleans"]["recovery_at_least_0_80"] is True
        and ev_vi_pass["verdict_code"] == "both_sides_expected",
        f"recovery={1.0/1.25!r} code={ev_vi_pass['verdict_code']}")
    add("verdict_matrix_vi_recovery_0_7999_fails",
        ev_vi_fail["booleans"]["recovery_at_least_0_80"] is False
        and ev_vi_fail["verdict_code"] == "cannot_tell",
        f"recovery={1.0/1.2501!r} code={ev_vi_fail['verdict_code']}")
    # (vii) positive CE below |delta|, interval excluding zero, no one-side full account => cannot_tell
    ev_vii = mk_eval(-3.0, 0.5, -0.3, [0.2, 1.0], [-0.5, -0.1], (0.5-0.3)/-3.0,
                     ci_delta=[-4.0, -2.0])
    add("verdict_matrix_vii_positive_CE_small_interval_excluding_zero_cannot_tell",
        ev_vii["verdict_code"] == "cannot_tell", f"code={ev_vii['verdict_code']}")
    # (viii) one contribution CI includes zero, no one-sided account => cannot_tell
    ev_viii = mk_eval(-3.0, -1.0, -1.3, [-1.5, 0.5], [-2.0, -0.5], -2.3/-3.0,
                      ci_delta=[-4.0, -2.0])
    add("verdict_matrix_viii_interval_includes_zero_no_one_side_cannot_tell",
        ev_viii["verdict_code"] == "cannot_tell" and ev_viii["booleans"]["one_interval_includes_zero"] is True,
        f"code={ev_viii['verdict_code']}")
    # (ix) day one_side vs block different => effective cannot_tell
    ev_ix_day = mk_eval(-3.328911, 0.097252, -3.431623,
                        [-1.14, 1.33], [-4.28, -2.55], 1.001640,
                        ci_delta=[-4.81, -1.85])
    ev_ix_block = mk_eval(-3.328911, -1.937358, -1.352656,
                          [-2.94, -0.97], [-2.30, -0.53], 0.987135,
                          ci_delta=[-4.26, -2.61])
    comb_ix = combine_strata(ev_ix_day, ev_ix_block)
    add("verdict_matrix_ix_day_one_side_block_both_sides_effective_cannot_tell",
        comb_ix["effective_verdict_code"] == "cannot_tell"
        and comb_ix["block_confirmed"] is False
        and comb_ix["day_and_block_same_label"] is False,
        f"effective={comb_ix['effective_verdict_code']} reason={comb_ix['effective_reason']}")
    # same code but one zero-exclusion flag differs => cannot_tell
    ev_ix_day2 = dict(ev_ix_day)
    ev_ix_block2 = dict(ev_ix_block)
    ev_ix_block2["verdict_code"] = "one_side"
    ev_ix_block2["verdict"] = ev_ix_day["verdict"]
    ev_ix_block2["booleans"] = dict(ev_ix_block["booleans"])
    ev_ix_block2["booleans"]["ci_ce_excludes_zero"] = True  # day-level C_E interval includes zero (False)
    comb_ix2 = combine_strata(ev_ix_day2, ev_ix_block2)
    add("verdict_matrix_ix_pattern_diff_effective_cannot_tell",
        comb_ix2["effective_verdict_code"] == "cannot_tell"
        and comb_ix2["day_and_block_zero_pattern_agreed"] is False,
        f"effective={comb_ix2['effective_verdict_code']}")
    # (x) degenerate delta=0 does not crash evaluator or combine
    ev_x = mk_eval(0.0, float("nan"), float("nan"), [-1.0, 1.0], [-1.0, 1.0], float("nan"),
                   ci_delta=[-1.0, 1.0])
    add("verdict_matrix_x_degenerate_delta_zero_no_crash_no_material_difference",
        ev_x["verdict_code"] == "no_material_difference" and ev_x["booleans"]["no_material_difference"] is True,
        f"code={ev_x['verdict_code']}")
    # (xi) one-side same sign diagnostic false but literal rule still one_side
    ev_xi = mk_eval(-3.0, 3.1, -0.1, [2.0, 4.0], [-0.5, 0.1], (3.1-0.1)/-3.0,
                    ci_delta=[-4.0, -2.0])
    add("verdict_matrix_xi_one_side_opposite_sign_diagnostic_false_still_one_side",
        ev_xi["verdict_code"] == "one_side" and ev_xi["same_sign_dominant"] is False,
        f"code={ev_xi['verdict_code']} same_sign={ev_xi['same_sign_dominant']} dominant={ev_xi['dominant_contribution']}")
    # gap_pct invalid W raises
    raised = False
    try:
        gap_pct(0.0, 80.0)
    except ValueError:
        raised = True
    add("gap_pct_nonpositive_W_raises_ValueError", raised, "raised" if raised else "did not raise")

    return checks
