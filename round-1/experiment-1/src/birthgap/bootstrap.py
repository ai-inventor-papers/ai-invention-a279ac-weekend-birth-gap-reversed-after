"""Draw-level bootstrap for the day, block7 and block_alt schemes.

RNG order (per draw, years 1994..2014 ascending):
  day:        wi=rng.integers(0, len(wd[y]), len(wd[y])); ki=rng.integers(0, len(wk[y]), len(wk[y]))
              W=wd[y][wi].mean(); E=wk[y][ki].mean(); g=100*(W-E)/W
  block7:     idx=rng.integers(0, K_y, K_y) with K_y=53 blocks of consecutive 7 rows
              (52 full blocks + 1 partial block of 1 or 2 days)
              sample is resampled with replacement; W/E are weekday/weekend sums over counts
  block_alt:  idx=rng.integers(0, m_y, m_y) with m_y in 51..52 complete Mon-Sun weeks
Every scheme starts a fresh np.random.default_rng(seed) with seed=12345.

Performance note: block draws compute per-block weekday/weekend sums and counts and
then sum over the sampled block indices.  Because birth counts are integers, both
sums are exact integers (< 2^53) and the resulting W, E, G are bit-identical to
concatenating the sampled blocks in order and masking by dow<=5; the RNG call
sequence is unchanged.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from loguru import logger

from . import config as cfg
from . import models

NAN = float("nan")

# Numeric fields that can become non-finite in a draw (for nan_counts)
NAN_TRACKED_FIELDS = [
    "vertex_year",
    "q_c",
    "slope_before",
    "slope_after",
    "post2010_slope",
    "fall",
    "harmonic_2010",
    "harmonic_2014",
    "g1994",
    "g2009",
    "sse_line",
    "sse_quad",
    "sse_broken",
    "sse_post",
]

RNG_ORDER_DAY = (
    "fresh np.random.default_rng(seed) per scheme; for b in 0..B-1, for year y in "
    "YEARS (1994..2014 ascending): wi=rng.integers(0, len(wd[y]), len(wd[y])); "
    "ki=rng.integers(0, len(wk[y]), len(wk[y])); W=wd[y][wi].mean(); "
    "E=wk[y][ki].mean(); g[i]=100*(W-E)/W; then model fits on the 21-vector g"
)
RNG_ORDER_BLOCK = (
    "fresh np.random.default_rng(seed) per scheme; for b in 0..B-1, for year y in "
    "YEARS (1994..2014 ascending): idx=rng.integers(0, K_y, K_y) with K_y=53 "
    "(52 full 7-row blocks + 1 partial block of 1 or 2 days); blocks sampled with "
    "replacement; W = weekday-birth sum / weekday-count, E = weekend-birth sum / "
    "weekend-count over the 53 sampled blocks; g[i]=100*(W-E)/W; then model fits on g. "
    "Per-block sums/counts are algebraically identical to concatenating sampled blocks "
    "in sampled order and masking dow<=5 (integer sums are exact)."
)
RNG_ORDER_BLOCK_ALT = (
    "fresh np.random.default_rng(seed) per scheme; for b in 0..B-1, for year y in "
    "YEARS (1994..2014 ascending): idx=rng.integers(0, m_y, m_y) with m_y in 51..52 "
    "complete Monday-Sunday weeks wholly inside the year; weeks sampled with "
    "replacement; each week has 5 weekday and 2 weekend dates, so W/E are weekday/weekend "
    "birth sums divided by 5*m_y and 2*m_y; g[i]=100*(W-E)/W; then model fits on g."
)


def _safe_ols(X, y) -> dict:
    try:
        return models.ols(X, y)
    except Exception:  # LinAlgError already handled in models.ols; be extra robust per draw
        return {"beta": None, "sse": None, "r2": None}


# ---------------------------------------------------------------------------
# Per-draw model fits
# ---------------------------------------------------------------------------
def fit_draw(g) -> dict:
    """Compute all draw-level quantities for a 21-vector g (years 1994..2014 order).

    Returns the draw fields listed in config.DRAW_COLUMNS except 'draw' (the run
    function prepends draw=b) plus internal 'skipped_c'.
    """
    g = np.asarray(g, dtype=float)
    if g.shape != (len(cfg.YEARS),):
        raise ValueError(f"fit_draw: expected length {len(cfg.YEARS)}, got {g.shape}")

    row = {}

    # ---- peak (fractional tie mass handled later in summarize_draws) ----
    gmax = float(np.max(g))
    if math.isfinite(gmax):
        tied_idx = np.flatnonzero(models.is_tied(g, gmax))
        peak_year = int(cfg.YEARS[int(tied_idx[0])])
        peak_ties = int(len(tied_idx))
        peak_tie_years = ";".join(str(int(cfg.YEARS[int(i)])) for i in tied_idx)
    else:
        peak_year = None
        peak_ties = 0
        peak_tie_years = ""
    row["peak_year"] = peak_year

    # ---- straight ----
    sres = _safe_ols(models.STRAIGHT_MAT, g)
    sse_line = float(sres["sse"]) if sres["sse"] is not None else NAN

    # ---- quadratic ----
    qres = _safe_ols(models.QUAD_MAT, g)
    qbeta = qres["beta"]
    if qbeta is not None:
        bq = float(qbeta[1])
        qq = float(qbeta[2])
        concave_flag = 1 if (math.isfinite(qq) and qq < 0.0) else 0
        vertex_year = float(cfg.U_CENTER - bq / (2.0 * qq)) if concave_flag == 1 else NAN
        q_c = qq
        sse_quad = float(qres["sse"]) if qres["sse"] is not None else NAN
    else:
        concave_flag = 0
        vertex_year = NAN
        q_c = NAN
        sse_quad = NAN

    # ---- broken line, 18 candidates ----
    sses = []
    cs = []
    betas = {}
    skipped = 0
    for c in cfg.BREAK_CANDIDATES:
        r = _safe_ols(models.BROKEN_MATS[c], g)
        if r["beta"] is None or r["sse"] is None or not math.isfinite(float(r["sse"])):
            skipped += 1
            continue
        sses.append(float(r["sse"]))
        cs.append(int(c))
        betas[int(c)] = r["beta"]

    if not sses:
        breakpoint_year = NAN
        breakpoint_ties = 0
        breakpoint_tie_years = ""
        slope_before = NAN
        slope_after = NAN
        sse_broken = NAN
        neg_mass = NAN
    else:
        sses_arr = np.asarray(sses, dtype=float)
        min_sse = float(np.min(sses_arr))
        tied_local = np.flatnonzero(models.is_tied(sses_arr, min_sse))  # ascending candidate order
        tied_c = [int(cs[int(j)]) for j in tied_local]
        best_c = tied_c[0]
        bbeta = betas[best_c]
        breakpoint_year = int(best_c)
        breakpoint_ties = int(len(tied_c))
        breakpoint_tie_years = ";".join(str(c) for c in tied_c)
        slope_before = float(bbeta[1])
        slope_after = float(bbeta[2])
        sse_broken = float(min_sse)
        neg_mass = float(
            np.mean([1.0 if float(betas[c][2]) < 0.0 else 0.0 for c in tied_c])
        )

    # ---- post-2010 linear on g[16:21] (2010..2014) ----
    pres = _safe_ols(models.POST_MAT, g[16:21])
    pbeta = pres["beta"]
    post2010_slope = float(pbeta[1]) if pbeta is not None else NAN
    sse_post = float(pres["sse"]) if pres["sse"] is not None else NAN

    # ---- endpoint values ----
    harmonic_2010 = float(g[16])
    harmonic_2014 = float(g[20])
    g1994 = float(g[0])
    g2009 = float(g[15])
    fall = float(g[16] - g[20])

    row.update(
        {
            "vertex_year": vertex_year,
            "concave": concave_flag,
            "q_c": q_c,
            "breakpoint_year": breakpoint_year,
            "slope_before": slope_before,
            "slope_after": slope_after,
            "post2010_slope": post2010_slope,
            "fall": fall,
            "harmonic_2010": harmonic_2010,
            "harmonic_2014": harmonic_2014,
            "g1994": g1994,
            "g2009": g2009,
            "sse_line": sse_line,
            "sse_quad": sse_quad,
            "sse_broken": sse_broken,
            "peak_ties": peak_ties,
            "peak_tie_years": peak_tie_years,
            "breakpoint_ties": breakpoint_ties,
            "breakpoint_tie_years": breakpoint_tie_years,
            "slope_after_negative_mass": neg_mass,
            "sse_post": sse_post,
            "g2010": harmonic_2010,
            "g2014": harmonic_2014,
            "skipped_c": int(skipped),
        }
    )
    return row


# ---------------------------------------------------------------------------
# Run functions -> (rows, G_matrix)
# ---------------------------------------------------------------------------
def run_day_bootstrap(prepared, B: int, seed: int):
    """Day-level resampling: resample weekday and weekend dates within each year."""
    rng = np.random.default_rng(seed)
    wd = prepared["day"]["wd"]
    wk = prepared["day"]["wk"]
    rows = []
    G = np.empty((B, len(cfg.YEARS)), dtype=float)

    for b in range(B):
        g = np.empty(len(cfg.YEARS), dtype=float)
        for i, y in enumerate(cfg.YEARS):
            w = wd[y]
            k = wk[y]
            wi = rng.integers(0, len(w), len(w))
            ki = rng.integers(0, len(k), len(k))
            W = w[wi].mean()
            E = k[ki].mean()
            g[i] = 100.0 * (W - E) / W
        G[b] = g
        row = {"draw": int(b)}
        row.update(fit_draw(g))
        rows.append(row)

    return rows, G


def _block_total_arrays(blocks):
    """Per-block weekday/weekend birth sums and counts (exact integer sums)."""
    K = len(blocks)
    wsum = np.empty(K, dtype=float)
    wcnt = np.empty(K, dtype=np.int64)
    esum = np.empty(K, dtype=float)
    ecnt = np.empty(K, dtype=np.int64)
    for j, bl in enumerate(blocks):
        births = bl["births"]
        dow = bl["dow"]
        wmask = dow <= 5
        emask = dow >= 6
        wsum[j] = float(births[wmask].sum())
        wcnt[j] = int(wmask.sum())
        esum[j] = float(births[emask].sum())
        ecnt[j] = int(emask.sum())
    return wsum, wcnt, esum, ecnt


def _run_block_scheme(blocks_by_year, B: int, seed: int):
    rng = np.random.default_rng(seed)
    totals = {}
    K_by_year = {}
    for y in cfg.YEARS:
        blocks = blocks_by_year[y]
        totals[y] = _block_total_arrays(blocks)
        K_by_year[y] = len(blocks)

    rows = []
    G = np.empty((B, len(cfg.YEARS)), dtype=float)

    for b in range(B):
        g = np.empty(len(cfg.YEARS), dtype=float)
        for i, y in enumerate(cfg.YEARS):
            K = K_by_year[y]
            idx = rng.integers(0, K, K)
            wsum, wcnt, esum, ecnt = totals[y]
            w_sum = float(wsum[idx].sum())
            w_n = int(wcnt[idx].sum())
            e_sum = float(esum[idx].sum())
            e_n = int(ecnt[idx].sum())
            if w_n <= 0 or e_n <= 0:
                g[i] = NAN
                continue
            W = w_sum / w_n
            E = e_sum / e_n
            g[i] = 100.0 * (W - E) / W
        G[b] = g
        row = {"draw": int(b)}
        row.update(fit_draw(g))
        rows.append(row)

    return rows, G


def run_block_bootstrap(prepared, B: int, seed: int):
    """Block7 resampling: 53 consecutive 7-row blocks per year (52 full + 1 partial)."""
    return _run_block_scheme(prepared["block7"]["blocks"], B, seed)


def run_block_alt_bootstrap(prepared, B: int, seed: int):
    """Block_alt resampling: complete Monday-Sunday weeks wholly inside each year."""
    return _run_block_scheme(prepared["block_alt"]["blocks"], B, seed)


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def _is_finite_value(v) -> bool:
    if v is None or isinstance(v, str):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _is_nonfinite(v) -> bool:
    return not _is_finite_value(v)


def _finite_list(values):
    out = []
    for v in values:
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            out.append(fv)
    return out


def _stat(values) -> dict:
    vals = _finite_list(values)
    n = len(vals)
    if n == 0:
        return {"n": 0, "median": None, "ci_2.5": None, "ci_97.5": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(n),
        "median": float(np.median(arr)),
        "ci_2.5": float(np.percentile(arr, 2.5, method="linear")),
        "ci_97.5": float(np.percentile(arr, 97.5, method="linear")),
    }


def _parse_tie_years(s: str):
    if not s:
        return []
    return [int(tok) for tok in str(s).split(";") if tok.strip() != ""]


def _first_cumulative_year(mass: dict, years_desc, threshold):
    cum = 0.0
    for y in years_desc:
        cum += float(mass.get(y, 0.0))
        if cum >= threshold - 1e-12:
            return int(y)
    return None


def summarize_draws(rows, years, scheme: str, g_matrix=None, seed: int = cfg.SEED) -> dict:
    """Deterministic JSON-safe summary of bootstrap draws (allow_nan=False friendly)."""
    years = [int(y) for y in years]
    B = len(rows)
    if B == 0:
        raise ValueError("summarize_draws: no draws")

    # ---- peak probability by fractional tie mass ----
    peak_mass = {y: 0.0 for y in years}
    for row in rows:
        tlist = _parse_tie_years(row.get("peak_tie_years", ""))
        if not tlist:
            py = row.get("peak_year")
            if py is not None:
                tlist = [int(py)]
        if not tlist:
            continue
        share = 1.0 / len(tlist)
        for yr in tlist:
            if yr not in peak_mass:
                raise ValueError(f"peak tie year {yr} not in YEARS")
            peak_mass[yr] += share

    p_int = {y: float(peak_mass[y] / B) for y in years}
    p_peak_by_year = {str(y): p_int[y] for y in years}
    peak_mass_sum = float(sum(p_int.values()))

    p_peak_2009_2010 = float(p_int.get(2009, 0.0) + p_int.get(2010, 0.0))
    p_peak_2009 = float(p_int.get(2009, 0.0))
    p_peak_2010 = float(p_int.get(2010, 0.0))

    modal_peak_year = None
    modal_peak_prob = None
    for y in years:
        if modal_peak_prob is None or p_int[y] > modal_peak_prob:
            modal_peak_year, modal_peak_prob = y, p_int[y]

    elsewhere_years = [y for y in years if y not in (2009, 2010)]
    peak_elsewhere = {"year": None, "prob": None}
    best_e = None
    for y in elsewhere_years:
        if best_e is None or p_int[y] > peak_elsewhere["prob"]:
            best_e = y
            peak_elsewhere = {"year": int(y), "prob": float(p_int[y])}

    peak_tie_draws = sum(1 for r in rows if int(r.get("peak_ties", 0) or 0) > 1)

    # ---- quadratic concavity / vertex ----
    concave_draws = sum(1 for r in rows if int(r.get("concave", 0) or 0) == 1)
    convex_draws = B - concave_draws
    concave_fraction = float(concave_draws / B)
    vertex_vals = [
        float(r["vertex_year"])
        for r in rows
        if int(r.get("concave", 0) or 0) == 1 and _is_finite_value(r.get("vertex_year"))
    ]
    vertex_stat = _stat(vertex_vals)

    # ---- breakpoint frequency by fractional tie mass ----
    bp_mass = {c: 0.0 for c in cfg.BREAK_CANDIDATES}
    breakpoint_tie_draws = 0
    for row in rows:
        tlist = _parse_tie_years(row.get("breakpoint_tie_years", ""))
        if len(tlist) > 1:
            breakpoint_tie_draws += 1
        if not tlist:
            continue
        share = 1.0 / len(tlist)
        for c in tlist:
            if c not in bp_mass:
                raise ValueError(f"breakpoint tie year {c} not in BREAK_CANDIDATES")
            bp_mass[c] += share

    bp_freq_int = {c: float(bp_mass[c] / B) for c in cfg.BREAK_CANDIDATES}
    breakpoint_frequency = {str(c): bp_freq_int[c] for c in cfg.BREAK_CANDIDATES}
    bp_mass_sum = float(sum(bp_freq_int.values()))

    q25 = _first_cumulative_year(bp_freq_int, cfg.BREAK_CANDIDATES, 0.025)
    q975 = _first_cumulative_year(bp_freq_int, cfg.BREAK_CANDIDATES, 0.975)
    qmed = _first_cumulative_year(bp_freq_int, cfg.BREAK_CANDIDATES, 0.5)
    if bp_mass_sum > 0.0:
        mean_year = float(
            sum(float(c) * bp_freq_int[c] for c in cfg.BREAK_CANDIDATES) / sum(bp_freq_int.values())
        )
    else:
        mean_year = None
    modal_bp_year = None
    modal_bp_prob = None
    for c in cfg.BREAK_CANDIDATES:
        if modal_bp_prob is None or bp_freq_int[c] > modal_bp_prob:
            modal_bp_year, modal_bp_prob = int(c), float(bp_freq_int[c])

    breakpoint_quantiles = {
        "quantile_2.5_year": q25,
        "quantile_97.5_year": q975,
        "median_year": qmed,
        "mean_year": mean_year,
        "modal_year": modal_bp_year,
        "modal_prob": modal_bp_prob,
    }

    # ---- slope_after negativity ----
    neg_masses = _finite_list(r.get("slope_after_negative_mass") for r in rows)
    p_b2_negative = float(np.mean(np.asarray(neg_masses, dtype=float))) if neg_masses else None
    neg_row_count = sum(
        1 for r in rows if _is_finite_value(r.get("slope_after")) and float(r["slope_after"]) < 0.0
    )
    fraction_rows_slope_after_negative = float(neg_row_count / B)

    # ---- stats dicts (top-level keys used by verdict_rule) ----
    slope_post2010 = _stat([r.get("post2010_slope") for r in rows])
    slope_before = _stat([r.get("slope_before") for r in rows])
    slope_after = _stat([r.get("slope_after") for r in rows])
    q_c_stat = _stat([r.get("q_c") for r in rows])
    fall_stat = _stat([r.get("fall") for r in rows])
    harmonic_2010_stat = _stat([r.get("harmonic_2010") for r in rows])
    harmonic_2014_stat = _stat([r.get("harmonic_2014") for r in rows])
    g2010_stat = _stat([r.get("g2010") for r in rows])
    g2014_stat = _stat([r.get("g2014") for r in rows])
    g1994_stat = _stat([r.get("g1994") for r in rows])
    g2009_stat = _stat([r.get("g2009") for r in rows])
    sse_line_stat = _stat([r.get("sse_line") for r in rows])
    sse_quad_stat = _stat([r.get("sse_quad") for r in rows])
    sse_broken_stat = _stat([r.get("sse_broken") for r in rows])
    sse_post_stat = _stat([r.get("sse_post") for r in rows])

    # ---- per-year bootstrap G percentile CI ----
    per_year_g_ci = None
    if g_matrix is not None:
        gm = np.asarray(g_matrix, dtype=float)
        if gm.shape != (B, len(years)):
            raise ValueError(f"g_matrix shape {gm.shape} != ({B},{len(years)})")
        per_year_g_ci = {}
        for idx, y in enumerate(years):
            col_vals = [float(gm[b, idx]) for b in range(B) if math.isfinite(float(gm[b, idx]))]
            if not col_vals:
                per_year_g_ci[str(y)] = {"median": None, "ci_2.5": None, "ci_97.5": None}
                continue
            arr = np.asarray(col_vals, dtype=float)
            per_year_g_ci[str(y)] = {
                "median": float(np.median(arr)),
                "ci_2.5": float(np.percentile(arr, 2.5, method="linear")),
                "ci_97.5": float(np.percentile(arr, 97.5, method="linear")),
            }

    # ---- nan counts / skipped candidates / ties ----
    nan_counts = {}
    for field in NAN_TRACKED_FIELDS:
        nan_counts[field] = int(sum(1 for r in rows if _is_nonfinite(r.get(field))))
    draws_with_skipped = int(sum(1 for r in rows if int(r.get("skipped_c", 0) or 0) > 0))
    skipped_total = int(sum(int(r.get("skipped_c", 0) or 0) for r in rows))

    metadata = {
        "scheme": scheme,
        "draws": int(B),
        "B": int(B),
        "seed": int(seed),
        "numpy_version": np.__version__,
        "years": years,
        "rng_order": {
            "day": RNG_ORDER_DAY,
            "block": RNG_ORDER_BLOCK,
            "block_alt": RNG_ORDER_BLOCK_ALT,
        }.get(scheme, ""),
        "g_matrix_provided": bool(g_matrix is not None),
    }

    result = {
        "scheme": scheme,
        "p_peak_by_year": p_peak_by_year,
        "p_peak_2009_2010": p_peak_2009_2010,
        "p_peak_2009": p_peak_2009,
        "p_peak_2010": p_peak_2010,
        "peak_mass_sum": peak_mass_sum,
        "peak_tie_draws": int(peak_tie_draws),
        "modal_peak_year": int(modal_peak_year) if modal_peak_year is not None else None,
        "modal_peak_prob": float(modal_peak_prob) if modal_peak_prob is not None else None,
        "peak_elsewhere_diagnostic": peak_elsewhere,
        "concave_fraction": concave_fraction,
        "concave_draws": int(concave_draws),
        "convex_draws": int(convex_draws),
        "vertex": vertex_stat,
        "breakpoint_frequency": breakpoint_frequency,
        "breakpoint_frequency_mass_sum": bp_mass_sum,
        "breakpoint_quantiles": breakpoint_quantiles,
        "p_b2_negative": p_b2_negative,
        "fraction_rows_slope_after_negative": fraction_rows_slope_after_negative,
        "slope_post2010": slope_post2010,
        "slope_before": slope_before,
        "slope_after": slope_after,
        "q_c": q_c_stat,
        "fall_2010_2014": fall_stat,
        "harmonic_2010": harmonic_2010_stat,
        "harmonic_2014": harmonic_2014_stat,
        "g2010": g2010_stat,
        "g2014": g2014_stat,
        "g1994": g1994_stat,
        "g2009": g2009_stat,
        "sse_line": sse_line_stat,
        "sse_quad": sse_quad_stat,
        "sse_broken": sse_broken_stat,
        "sse_post": sse_post_stat,
        "per_year_g_ci": per_year_g_ci,
        "nan_counts": nan_counts,
        "draws_with_skipped_candidates": draws_with_skipped,
        "skipped_candidate_total": skipped_total,
        "tie_draws": {
            "peak_tie_draws": int(peak_tie_draws),
            "breakpoint_tie_draws": int(breakpoint_tie_draws),
        },
        "metadata": metadata,
    }
    return result


# ---------------------------------------------------------------------------
# Draw CSV output (full precision, NaN as nan, booleans as ints)
# ---------------------------------------------------------------------------
def _csv_value(v):
    if isinstance(v, (bool, np.bool_)):
        return str(int(bool(v)))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return "nan" if not math.isfinite(fv) else repr(fv)
    if v is None:
        return "nan"
    return str(v)


def write_draws_csv(path: Path, rows, columns=None) -> None:
    """Write bootstrap draws with full precision (floats repr; NaN -> nan)."""
    columns = list(cfg.DRAW_COLUMNS if columns is None else columns)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(columns)]
    for r in rows:
        lines.append(",".join(_csv_value(r.get(c)) for c in columns))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")
    logger.debug(f"wrote {path} ({len(rows)} rows, {len(columns)} columns)")
