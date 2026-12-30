"""Point-estimate model fits (straight, quadratic, broken line, post-2010),
anchors check table and the point_fits.json object.

Designs (t = 1994..2014, u = t - 2002.5):
  straight:  X = [1, u]                      k=2
  quadratic: X = [1, u, u^2]                 k=3
  broken:    X = [1, v*I(t<=c), v*I(t>c)], v = t - c, c in 1996..2013   k=4
  post-2010: t5=2010..2014, X = [1, t-2012]  k=2, n=5
"""

from __future__ import annotations

import math

import numpy as np

from . import config as cfg


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------
def is_tied(values, target):
    """Elementwise np.isclose(values, target, rtol=TIE_RTOL, atol=TIE_ATOL)."""
    arr = np.asarray(values, dtype=float)
    return np.isclose(arr, float(target), rtol=cfg.TIE_RTOL, atol=cfg.TIE_ATOL)


def ols(X, y) -> dict:
    """Ordinary least squares via np.linalg.lstsq(X, y, rcond=None).

    Returns {"beta": np.ndarray or None, "sse": float or None, "r2": float or None}.
    LinAlgError (and non-finite results) -> all None fields.
    r2 = 1 - sse / sum((y - ymean)^2), None if denominator <= 1e-12.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {"beta": None, "sse": None, "r2": None}
    beta = np.asarray(beta, dtype=float)
    resid = y - X @ beta
    sse = float(np.sum(resid * resid))
    if not np.all(np.isfinite(beta)) or not math.isfinite(sse):
        return {"beta": None, "sse": None, "r2": None}
    denom = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = (1.0 - sse / denom) if denom > 1e-12 else None
    return {"beta": beta, "sse": sse, "r2": float(r2) if r2 is not None else None}


def aicc(n: int, k: int, sse) -> float | None:
    """AICc = n*ln(sse/n) + 2k + 2k(k+1)/(n-k-1), None if undefined."""
    if sse is None or not math.isfinite(float(sse)):
        return None
    sse = float(sse)
    if sse <= 0.0 or n - k - 1 <= 0:
        return None
    return float(
        n * math.log(sse / n) + 2.0 * k + 2.0 * k * (k + 1.0) / (n - k - 1.0)
    )


# ---------------------------------------------------------------------------
# Design matrices (precomputed for the fixed 21-year grid)
# ---------------------------------------------------------------------------
def straight_design(t: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(t)), u])


def quadratic_design(u: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(u)), u, u * u])


def broken_design(t: np.ndarray, c: float) -> np.ndarray:
    v = t - c
    left = v * (t <= c).astype(float)
    right = v * (t > c).astype(float)
    return np.column_stack([np.ones(len(t)), left, right])


STRAIGHT_MAT = straight_design(cfg.T, cfg.T - cfg.U_CENTER)
QUAD_MAT = quadratic_design(cfg.T - cfg.U_CENTER)
BROKEN_MATS = {c: broken_design(cfg.T, float(c)) for c in cfg.BREAK_CANDIDATES}
POST_MAT = np.column_stack([np.ones(len(cfg.POST_T)), cfg.POST_T - cfg.U_POST_CENTER])


# ---------------------------------------------------------------------------
# Point fits
# ---------------------------------------------------------------------------
def _year_map(annual) -> dict:
    if isinstance(annual, dict):
        return {int(k): v for k, v in annual.items()}
    return {int(d["year"]): d for d in annual}


def fit_straight(g) -> dict:
    res = ols(STRAIGHT_MAT, g)
    beta = res["beta"]
    return {
        "beta": beta,
        "sse": res["sse"],
        "r2": res["r2"],
    }


def fit_quadratic(g) -> dict:
    res = ols(QUAD_MAT, g)
    beta = res["beta"]
    out = {
        "beta": beta,
        "sse": res["sse"],
        "r2": res["r2"],
        "a": None,
        "b": None,
        "q": None,
        "concave": False,
        "vertex_year": None,
        "fitted_at_vertex": None,
    }
    if beta is not None:
        a, b, q = float(beta[0]), float(beta[1]), float(beta[2])
        concave = bool(math.isfinite(q) and q < 0.0)
        out["a"], out["b"], out["q"], out["concave"] = a, b, q, concave
        if concave:
            vertex = float(cfg.U_CENTER - b / (2.0 * q))
            u_v = vertex - cfg.U_CENTER
            out["vertex_year"] = vertex
            out["fitted_at_vertex"] = float(a + b * u_v + q * u_v * u_v)
    return out


def fit_broken(g) -> dict:
    """All 18 break candidates; choose min SSE, ties ascending; best = smallest tied c."""
    rows = []
    skipped = []
    betas = {}
    sses = {}
    for c in cfg.BREAK_CANDIDATES:
        res = ols(BROKEN_MATS[c], g)
        if res["beta"] is None or res["sse"] is None or not math.isfinite(res["sse"]):
            skipped.append(int(c))
            rows.append(
                {"c": int(c), "level": None, "slope_before": None, "slope_after": None,
                 "SSE": None, "R2": None}
            )
            continue
        beta = res["beta"]
        b = float(beta[0])
        sb = float(beta[1])
        sa = float(beta[2])
        sse = float(res["sse"])
        rows.append(
            {"c": int(c), "level": b, "slope_before": sb, "slope_after": sa,
             "SSE": sse, "R2": res["r2"]}
        )
        betas[int(c)] = beta
        sses[int(c)] = sse

    if not sses:
        return {
            "best_c": None,
            "tied_c": [],
            "level": None,
            "slope_before": None,
            "slope_after": None,
            "sse": None,
            "r2": None,
            "candidate_fits": rows,
            "skipped_c": skipped,
            "skipped_count": len(skipped),
        }

    finite_c = sorted(sses)
    min_sse = min(sses[c] for c in finite_c)
    tied_c = [
        int(c)
        for c in finite_c
        if bool(np.isclose(sses[c], min_sse, rtol=cfg.TIE_RTOL, atol=cfg.TIE_ATOL))
    ]
    # finite_c is ascending, so tied_c is already ascending
    best_c = tied_c[0]
    bbeta = betas[best_c]
    best_row = next(r for r in rows if r["c"] == best_c)
    return {
        "best_c": int(best_c),
        "tied_c": [int(c) for c in tied_c],
        "level": float(bbeta[0]),
        "slope_before": float(bbeta[1]),
        "slope_after": float(bbeta[2]),
        "sse": float(min_sse),
        "r2": best_row["R2"],
        "candidate_fits": rows,
        "skipped_c": skipped,
        "skipped_count": len(skipped),
    }


def fit_post2010(g) -> dict:
    g5 = np.asarray(g, dtype=float)[16:21]
    res = ols(POST_MAT, g5)
    beta = res["beta"]
    return {
        "beta": beta,
        "sse": res["sse"],
        "r2": res["r2"],
        "intercept": float(beta[0]) if beta is not None else None,
        "slope": float(beta[1]) if beta is not None else None,
    }


def compute_point_fits(annual, weekday_context, calibration, provenance) -> dict:
    """Build the full results/point_fits.json object (including anchors_check)."""
    by_year = _year_map(annual)
    g = np.asarray([float(by_year[y]["G"]) for y in cfg.YEARS], dtype=float)
    if len(g) != 21:
        raise ValueError(f"compute_point_fits: expected 21 annual rows, got {len(g)}")

    n_years = int(len(g))
    g1994 = float(g[0])
    g2009 = float(g[15])
    g2010 = float(g[16])
    g2014 = float(g[20])

    straight = fit_straight(g)
    quad = fit_quadratic(g)
    broken = fit_broken(g)
    post = fit_post2010(g)

    straight_beta = straight["beta"]
    straight_line = {
        "k": 2,
        "model": "no-turning-point baseline",
        "intercept_u_pp": float(straight_beta[0]) if straight_beta is not None else None,
        "slope_pp_per_year": float(straight_beta[1]) if straight_beta is not None else None,
        "SSE": float(straight["sse"]) if straight["sse"] is not None else None,
        "R2": float(straight["r2"]) if straight["r2"] is not None else None,
        "AICc": aicc(n_years, 2, straight["sse"]),
    }

    quad_beta = quad["beta"]
    quadratic = {
        "k": 3,
        "intercept_u_pp": float(quad_beta[0]) if quad_beta is not None else None,
        "linear_b": float(quad_beta[1]) if quad_beta is not None else None,
        "quadratic_q": float(quad_beta[2]) if quad_beta is not None else None,
        "curvature_q": float(quad_beta[2]) if quad_beta is not None else None,
        "vertex_year": quad["vertex_year"],
        "concave": bool(quad["concave"]),
        "fitted_at_vertex_pp": quad["fitted_at_vertex"],
        "SSE": float(quad["sse"]) if quad["sse"] is not None else None,
        "R2": float(quad["r2"]) if quad["r2"] is not None else None,
        "AICc": aicc(n_years, 3, quad["sse"]),
    }

    broken_line = {
        "k": 4,
        "candidate_years": [int(c) for c in cfg.BREAK_CANDIDATES],
        "best_c": broken["best_c"],
        "tied_c": broken["tied_c"],
        "level_at_break_pp": broken["level"],
        "slope_before_pp_per_year": broken["slope_before"],
        "slope_after_pp_per_year": broken["slope_after"],
        "SSE": broken["sse"],
        "R2": broken["r2"],
        "AICc": aicc(n_years, 4, broken["sse"]),
        "candidate_fits": broken["candidate_fits"],
        "skipped_c": broken["skipped_c"],
    }

    post_2010_slope = {
        "n": 5,
        "k": 2,
        "intercept_at_2012_pp": post["intercept"],
        "slope_pp_per_year": post["slope"],
        "SSE": float(post["sse"]) if post["sse"] is not None else None,
        "R2": float(post["r2"]) if post["r2"] is not None else None,
    }

    endpoint_differences = {
        "d_1994_to_2009": float(g2009 - g1994),
        "d_1994_to_2010": float(g2010 - g1994),
        "d_2009_to_2010": float(g2010 - g2009),
        "d_2009_to_2014": float(g2014 - g2009),
        "d_2010_to_2014": float(g2014 - g2010),
        "d_1994_to_2014": float(g2014 - g1994),
        "fall_2010_to_2014_pp": float(g2010 - g2014),   # = -d_2010_to_2014
    }

    window_max = float(max(g2009, g2010))
    point_peak_year = 2010 if g2010 >= g2009 else 2009
    peak_point = {
        "point_peak_year": int(point_peak_year),
        "max_2009_2010_pp": float(window_max),
        "g2009": float(g2009),
        "g2010": float(g2010),
        "g2014": float(g2014),
        "g2014_minus_max_2009_2010": float(g2014 - window_max),
    }

    point_quantities_for_verdict = {
        "g1994": float(g1994),
        "g2009": float(g2009),
        "g2010": float(g2010),
        "g2014": float(g2014),
        "Fp": float(g2010 - g2014),
        "b2_point": float(broken["slope_after"]) if broken["slope_after"] is not None else None,
        "peak_point_window_max": float(window_max),
    }

    context = {
        "weekday_context_2010_2014": {
            "per_weekday_means_by_dow": weekday_context["per_weekday_2010_2014"],
            "weekday_total_per_date_change_by_name": weekday_context["weekday_totals_by_dow"],
        },
        "totals": weekday_context["totals"],
        "weekend_mean": weekday_context["weekend_mean"],
        "weekday_clause_note": "not evaluated",
    }

    pf = {
        "measure": {
            "formula": "G = 100*(W-E)/W with per-date means",
            "definition": (
                "W = mean daily births on weekday dates (ISO Mon-Fri, dow 1..5); "
                "E = mean daily births on weekend dates (ISO Sat-Sun, dow 6..7); "
                "G = 100*(W-E)/W is the percentage gap of the weekend per-date mean below "
                "the weekday per-date mean."
            ),
            "units": "percentage points",
        },
        "years": {"n": 21, "first": 1994, "last": 2014},
        "coordinate": {"t": "calendar year", "u": "t - 2002.5"},
        "straight_line": straight_line,
        "quadratic": quadratic,
        "broken_line": broken_line,
        "post_2010_slope": post_2010_slope,
        "endpoint_differences": endpoint_differences,
        "peak_point": peak_point,
        "point_quantities_for_verdict": point_quantities_for_verdict,
        "context": context,
    }

    anchors_list = build_anchor_checks(annual, weekday_context, calibration, pf, provenance)
    pf["anchors_check"] = {item["name"]: item for item in anchors_list}
    return pf


# ---------------------------------------------------------------------------
# Anchors check table (T1 anchors + structural anchors, plus documented discrepancies)
# ---------------------------------------------------------------------------
def _num_diff(ref, comp):
    if isinstance(ref, bool) or isinstance(comp, bool):
        return 0.0 if bool(ref) == bool(comp) else None
    if isinstance(ref, (int, float)) and isinstance(comp, (int, float)):
        return float(comp) - float(ref)
    return None


def build_anchor_checks(annual, weekday_context, calibration, pf, provenance=None) -> list[dict]:
    """Return the list of anchor check records.

    Each record: {"name","reference","computed","diff","tolerance","pass","status","note"}.
    Tolerances per plan: G/pp 0.02 pp; slopes 0.005 pp/yr; SSE 0.1 pp^2; vertex 0.05 yr;
    SD/SE 0.5 birth; means 1 birth; totals 500 births; R2 0.005.
    The documented discrepancy is the SD ddof reference: plan-quoted 968.1/586.0/83.0 are
    ddof=0 population values while the specified formula uses ddof=1; computed values are
    never forced to match quoted references.
    """
    by_year = _year_map(annual)
    items = []

    def add(name, reference, computed, tolerance, note="", status=None, pass_override=None):
        diff = _num_diff(reference, computed)
        if pass_override is not None:
            ok = bool(pass_override)
        elif diff is None:
            ok = (reference == computed)
        else:
            ok = abs(diff) <= float(tolerance) + 1e-12
        st = status if status is not None else ("pass" if ok else "fail")
        items.append(
            {
                "name": name,
                "reference": reference,
                "computed": computed,
                "diff": diff,
                "tolerance": float(tolerance),
                "pass": bool(ok),
                "status": st,
                "note": note,
            }
        )

    prov = provenance or {}
    hm = prov.get("harmonization") or {}
    file_rows = {}
    for rec in prov.get("files") or []:
        file_rows[rec.get("filename")] = rec.get("data_rows")

    # --- structural anchors (T0) ---
    if cfg.CDC_FILENAME in file_rows:
        add("anchor_cdc_rows", 3652, int(file_rows[cfg.CDC_FILENAME]), 0)
    if cfg.SSA_FILENAME in file_rows:
        add("anchor_ssa_rows", 5479, int(file_rows[cfg.SSA_FILENAME]), 0)

    n_dates_all = int(sum(int(by_year[y]["n_dates"]) for y in cfg.YEARS))
    cdc_part = int(sum(int(by_year[y]["n_dates"]) for y in cfg.YEARS if y <= 1999))
    ssa_part = int(sum(int(by_year[y]["n_dates"]) for y in cfg.YEARS if y >= 2000))

    if hm:
        add("anchor_harmonized_rows", 7670, int(hm.get("rows")), 0)
        add("anchor_harmonized_cdc_part_1994_1999", 2191, int(hm.get("cdc_part_rows_1994_1999")), 0)
        add("anchor_harmonized_ssa_part_2000_2014", 5479, int(hm.get("ssa_part_rows_2000_2014")), 0)
        add("anchor_overlap_2000_2003", 1461, int(hm.get("overlap_rows_2000_2003")), 0)
        add("anchor_harmonized_years", 21, int(hm.get("years")), 0)
        add("anchor_harmonized_calendar_mismatches", 0, int(hm.get("calendar_mismatches_primary")), 0)
        add("anchor_column_calendar_mismatches", 0, int(hm.get("calendar_mismatches_column")), 0)
        add("anchor_harmonized_duplicates", 0, int(hm.get("duplicate_dates")), 0)
        add("anchor_harmonized_missing", 0, int(hm.get("missing_calendar_dates")), 0)
    else:
        add("anchor_harmonized_rows", 7670, n_dates_all, 0)
        add("anchor_harmonized_cdc_part_1994_1999", 2191, cdc_part, 0)
        add("anchor_harmonized_ssa_part_2000_2014", 5479, ssa_part, 0)
        add("anchor_harmonized_years", 21, int(len(by_year)), 0)

    # --- annual anchors ---
    a94 = by_year[1994]
    a09 = by_year[2009]
    a10 = by_year[2010]
    a14 = by_year[2014]

    add("anchor_1994_n_weekday", 260, int(a94["n_weekday"]), 0)
    add("anchor_1994_n_weekend", 105, int(a94["n_weekend"]), 0)
    add("anchor_1994_W", 11728.0115, float(a94["W"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_1994_E", 8604.6095, float(a94["E"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_1994_G", 26.631983, float(a94["G"]), 0.02, "G in pp (->26.63%), tolerance 0.02 pp")
    add("anchor_1994_sd_weekday_ddof1", 725.844, float(a94["sd_weekday"]), 0.5, "ddof=1 primary")
    add("anchor_1994_sd_weekend_ddof1", 496.336, float(a94["sd_weekend"]), 0.5, "ddof=1 primary")

    add("anchor_2009_G", 38.877026, float(a09["G"]), 0.02, "G in pp, tolerance 0.02 pp")

    add("anchor_2010_n_weekday", 261, int(a10["n_weekday"]), 0)
    add("anchor_2010_n_weekend", 104, int(a10["n_weekend"]), 0)
    add("anchor_2010_W", 12496.6973, float(a10["W"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_2010_E", 7637.8558, float(a10["E"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_2010_G", 38.881005, float(a10["G"]), 0.02, "G in pp (->38.88%), tolerance 0.02 pp")
    add("anchor_2010_total_births", 4055975, int(a10["total_births"]), 500, "total births; tolerance 500 births")
    add("anchor_2010_sd_weekday_ddof1", 969.964, float(a10["sd_weekday"]), 0.5, "ddof=1 primary SD")
    add("anchor_2010_sd_weekend_ddof1", 588.884, float(a10["sd_weekend"]), 0.5, "ddof=1 primary SD")
    add("anchor_2010_se_diff_ddof1", 83.302, float(a10["se_diff"]), 0.5, "ddof=1 primary SE of mean difference")
    add("anchor_2010_sd_weekday_pop_ddof0", 968.1045, float(a10["sd_weekday_pop"]), 0.5, "ddof=0 population SD (added column)")
    add("anchor_2010_sd_weekend_pop_ddof0", 586.0457, float(a10["sd_weekend_pop"]), 0.5, "ddof=0 population SD (added column)")
    add("anchor_2010_se_diff_pop_ddof0", 83.0259, float(a10["se_diff_pop"]), 0.5, "ddof=0 population SE (added column)")

    # Plan-quoted SD references vs ddof=1 primary (documented discrepancy) and vs ddof=0
    add(
        "anchor_2010_sd_weekday_plan_quoted_ref_vs_ddof1_primary",
        968.1, float(a10["sd_weekday"]), 0.5,
        "DOCUMENTED SD DISCREPANCY: plan-quoted 968.1 matches ddof=0 population SD 968.1045; "
        "spec formula says ddof=1 -> 969.964 (diff 1.864). ddof=1 kept as primary; ddof0 column added.",
        status="discrepancy",
    )
    add(
        "anchor_2010_sd_weekend_plan_quoted_ref_vs_ddof1_primary",
        586.0, float(a10["sd_weekend"]), 0.5,
        "DOCUMENTED SD DISCREPANCY: plan-quoted 586.0 matches ddof=0 population SD 586.0457; "
        "spec formula says ddof=1 -> 588.884 (diff 2.884). ddof=1 kept as primary; ddof0 column added.",
        status="discrepancy",
    )
    add(
        "anchor_2010_se_diff_plan_quoted_ref_vs_ddof1_primary",
        83.0, float(a10["se_diff"]), 0.5,
        "DOCUMENTED SD DISCREPANCY: plan-quoted 83.0 matches ddof=0 population SE 83.0259; "
        "ddof=1 primary gives 83.302 (diff 0.302, still within 0.5-birth tolerance).",
        status="discrepancy",
    )
    add(
        "anchor_2010_sd_weekday_plan_quoted_ref_vs_ddof0_pop",
        968.1, float(a10["sd_weekday_pop"]), 0.5,
        "plan-quoted reference matches ddof=0 population SD (diff 0.0045)",
    )
    add(
        "anchor_2010_sd_weekend_plan_quoted_ref_vs_ddof0_pop",
        586.0, float(a10["sd_weekend_pop"]), 0.5,
        "plan-quoted reference matches ddof=0 population SD (diff 0.0457)",
    )
    add(
        "anchor_2010_se_diff_plan_quoted_ref_vs_ddof0_pop",
        83.0, float(a10["se_diff_pop"]), 0.5,
        "plan-quoted reference matches ddof=0 population SE (diff 0.0259)",
    )

    add("anchor_2014_W", 12226.1149, float(a14["W"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_2014_E", 7879.9615, float(a14["E"]), 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_2014_G", 35.548115, float(a14["G"]), 0.02, "G in pp (->35.55%), tolerance 0.02 pp")
    add("anchor_2014_total_births", 4010532, int(a14["total_births"]), 500, "total births; tolerance 500 births")

    # --- calibration anchors (CDC vs SSA 2000-2003) ---
    cal_by_year = {int(r["year"]): r for r in calibration}
    cal_refs = {2000: 0.160984, 2001: 0.208417, 2002: 0.279989, 2003: 0.273964}
    for y in (2000, 2001, 2002, 2003):
        add(
            f"anchor_calibration_{y}_abs_diff",
            cal_refs[y], float(cal_by_year[y]["abs_diff"]), 0.001,
            "|G_cdc - G_ssa| in pp; tolerance 0.001 pp",
        )

    # --- model anchors ---
    st = pf["straight_line"]
    add("anchor_straight_slope_pp_per_year", 0.59417033, st["slope_pp_per_year"], 0.005, "slope tolerance 0.005 pp/yr")
    add("anchor_straight_intercept_u_pp", 33.372603, st["intercept_u_pp"], 0.02, "pp tolerance 0.02")
    add("anchor_straight_SSE", 82.711069, st["SSE"], 0.1, "SSE tolerance 0.1 pp^2")
    add("anchor_straight_R2", 0.766716, st["R2"], 0.005, "R2 tolerance 0.005")

    qd = pf["quadratic"]
    add("anchor_quadratic_intercept_u_pp", 35.249796, qd["intercept_u_pp"], 0.02, "pp tolerance 0.02")
    add("anchor_quadratic_linear_b", 0.75779978, qd["linear_b"], 0.005, "slope tolerance 0.005 pp/yr")
    add("anchor_quadratic_q", -0.05454315, qd["quadratic_q"], 0.005, "quadratic coefficient tolerance 0.005")
    add("anchor_quadratic_vertex_year", 2009.446791, qd["vertex_year"], 0.05, "vertex tolerance 0.05 yr")
    add("anchor_quadratic_concave", True, bool(qd["concave"]), 0, "concavity q<0")
    add("anchor_quadratic_SSE", 15.974886, qd["SSE"], 0.1, "SSE tolerance 0.1 pp^2")

    bd = pf["broken_line"]
    add("anchor_broken_best_c", 2007, bd["best_c"], 0, "candidate year")
    add("anchor_broken_level_at_break_pp", 39.199635, bd["level_at_break_pp"], 0.02, "pp tolerance 0.02")
    add("anchor_broken_slope_before", 1.009986, bd["slope_before_pp_per_year"], 0.005, "slope tolerance 0.005 pp/yr")
    add("anchor_broken_slope_after", -0.419379, bd["slope_after_pp_per_year"], 0.005, "slope tolerance 0.005 pp/yr")
    add("anchor_broken_SSE", 6.089222, bd["SSE"], 0.1, "SSE tolerance 0.1 pp^2")

    cf_by_c = {int(r["c"]): r for r in bd["candidate_fits"]}
    for c, ref_sse in ((2008, 6.40851), (2006, 7.19551), (2009, 7.81237)):
        add(
            f"anchor_broken_candidate_c{c}_SSE",
            ref_sse, cf_by_c[c]["SSE"], 0.1,
            "broken-line candidate SSE; tolerance 0.1 pp^2",
        )

    post = pf["post_2010_slope"]
    add("anchor_post_2010_slope_pp_per_year", -0.866811, post["slope_pp_per_year"], 0.005, "slope tolerance 0.005 pp/yr")
    add("anchor_post_2010_SSE", 0.092758, post["SSE"], 0.1, "SSE tolerance 0.1 pp^2")

    # --- endpoint anchors ---
    ed = pf["endpoint_differences"]
    for key, ref in (
        ("d_1994_to_2009", 12.245043),
        ("d_1994_to_2010", 12.249023),
        ("d_2009_to_2010", 0.003979),
        ("d_2009_to_2014", -3.328911),
        ("d_2010_to_2014", -3.332890),
        ("d_1994_to_2014", 8.916132),
        ("fall_2010_to_2014_pp", 3.332890),
    ):
        add(f"anchor_endpoint_{key}", ref, ed[key], 0.02, "pp tolerance 0.02")

    # --- context anchors ---
    wc = weekday_context
    add("anchor_context_weekend_mean_2010", 7637.8558, wc["weekend_mean"]["mean_2010"], 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_context_weekend_mean_2014", 7879.9615, wc["weekend_mean"]["mean_2014"], 1.0, "per-date mean; tolerance 1 birth")
    add("anchor_context_weekend_mean_pct_change", 3.1698, wc["weekend_mean"]["pct_change"], 0.05, "percent change tolerance 0.05 percentage points")
    add("anchor_context_total_2010", 4055975, wc["totals"]["total_2010"], 500, "total births; tolerance 500 births")
    add("anchor_context_total_2014", 4010532, wc["totals"]["total_2014"], 500, "total births; tolerance 500 births")
    add("anchor_context_total_pct_change", -1.1204, wc["totals"]["pct_change"], 0.05, "percent change tolerance 0.05 percentage points")
    weekday_pct_refs = {
        1: ("Monday", 0.44),
        2: ("Tuesday", -2.37),
        3: ("Wednesday", -4.69),
        4: ("Thursday", -3.85),
        5: ("Friday", -0.10),
        6: ("Saturday", 3.36),
        7: ("Sunday", 2.96),
    }
    for dow, (name, ref_pct) in weekday_pct_refs.items():
        computed = float(wc["per_weekday_2010_2014"][str(dow)]["pct_change"])
        add(
            f"anchor_context_weekday_pct_change_{name}",
            ref_pct, computed, 0.05,
            f"2010->2014 per-date mean change for {name}; descriptive context only; "
            "percent change tolerance 0.05 percentage points",
        )

    return items
