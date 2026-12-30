"""Point-estimate definitions for the weekday/weekend birth-gap comparison.

All formulas follow the shared protocol verbatim:
  G = 100 * (W - E) / W percent, W = weekday births per weekday date, E = weekend births per weekend date
  m_{d,y} = births on weekday-d dates in year y / count of those dates
  p_d = 100 * (m_{d,2014} - m_{d,base}) / m_{d,base}
  M_{g,y} = date-count-weighted per-date mean over group g dates; p_g = 100 * (M_{g,2014}/M_{g,base} - 1)
  C_E = 100*(W_base - E_2014)/W_base - G_base ; C_W = 100*(W_2014 - E_base)/W_2014 - G_base
  delta = G_2014 - G_base ; interaction = delta - C_E - C_W
  share_E = C_E/delta ; share_W = C_W/delta ; recovery = (C_E + C_W)/delta
  uniform proportional decline: K = total_2014/total_base; scaling every date by K leaves G unchanged
    (G_prop = G_base, delta_prop = 0 by construction).
"""

from __future__ import annotations

from typing import Any

from src.config import (
    BASE_YEAR,
    COMPARISON_END_YEAR,
    COMPARISON_BASE_YEAR,
    DOW_NAMES,
    END_YEAR,
    GROUP_DESCRIPTIONS,
    GROUP_DOWS,
    WEEKDAYS,
    WEEKEND,
)
from src.data_io import basic_year_stats, dow_counts, dow_arrays


def group_stats(stats: dict[str, Any], dows: list[int]) -> dict[str, Any]:
    """Date-count-weighted per-date mean, count and total for a group of weekdays."""
    counts = stats["counts_by_dow"]
    totals = stats["totals_by_dow"]
    n = sum(int(counts[str(d)]) for d in dows)
    total = sum(int(totals[str(d)]) for d in dows)
    if n <= 0:
        raise ValueError(f"group {dows}: zero date count")
    return {"dows": list(dows), "n_dates": n, "total": total, "mean": total / n}


def gap_value(W: float, E: float) -> float:
    """G = 100*(W-E)/W percent; positive means fewer births per weekend date."""
    if W <= 0:
        raise ValueError(f"weekday mean W={W} must be positive")
    return 100.0 * (W - E) / W


def decomposition(W_base: float, E_base: float, W_end: float, E_end: float) -> dict[str, Any]:
    """Arithmetic what-if decomposition of the observed gap change from base to end."""
    G_base = gap_value(W_base, E_base)
    G_end = gap_value(W_end, E_end)
    delta = G_end - G_base
    G_E = gap_value(W_base, E_end)   # weekday mean held at base, weekend mean at end
    G_W = gap_value(W_end, E_base)   # weekend mean held at base, weekday mean at end
    C_E = G_E - G_base
    C_W = G_W - G_base
    sum_C = C_E + C_W
    interaction = delta - sum_C
    if delta == 0.0:
        share_E = None
        share_W = None
        recovery = None
        shares_defined = False
    else:
        share_E = C_E / delta
        share_W = C_W / delta
        recovery = sum_C / delta
        shares_defined = True
    return {
        "G_base_pct": float(G_base),
        "G_end_pct": float(G_end),
        "delta_pp": float(delta),
        "gap_fall_magnitude_pp": float(-delta),
        "G_E_pct": float(G_E),
        "G_W_pct": float(G_W),
        "C_E_pp": float(C_E),
        "C_W_pp": float(C_W),
        "sum_C_pp": float(sum_C),
        "interaction_pp": float(interaction),
        "share_E": share_E,
        "share_W": share_W,
        "recovery": recovery,
        "shares_defined": shares_defined,
        "formulas": {
            "delta": "G_end - G_base",
            "G_E": "100*(W_base - E_end)/W_base",
            "G_W": "100*(W_end - E_base)/W_end",
            "C_E": "G_E - G_base",
            "C_W": "G_W - G_base",
            "interaction": "delta - C_E - C_W",
            "share": "C/delta",
            "recovery": "(C_E + C_W)/delta",
        },
    }


def uniform_proportional_baseline(W_base: float, E_base: float,
                                  W_end: float, E_end: float,
                                  total_base: float, total_end: float) -> dict[str, Any]:
    """Scale every date by K = total_end/total_base: G is unchanged, delta_prop = 0 exactly."""
    if total_base <= 0:
        raise ValueError("total_base must be positive")
    K = total_end / total_base
    W_prop = K * W_base
    E_prop = K * E_base
    G_base = gap_value(W_base, E_base)
    G_prop = gap_value(W_prop, E_prop)
    delta_prop_numeric = G_prop - G_base
    return {
        "K_total_ratio": float(K),
        "W_prop": float(W_prop),
        "E_prop": float(E_prop),
        "G_prop_pct": float(G_prop),
        "G_base_pct": float(G_base),
        "delta_prop_pp": 0.0,
        "delta_prop_numeric_residual": float(delta_prop_numeric),
        "delta_prop_by_construction": 0.0,
        "note": "uniform absolute proportional decline: all dates scaled by K leaves gap unchanged; delta_prop = 0 exactly",
    }


def weekday_change_row(stats_base: dict[str, Any], stats_end: dict[str, Any], dow: int) -> dict[str, Any]:
    m0 = float(stats_base["means_by_dow"][str(dow)])
    m1 = float(stats_end["means_by_dow"][str(dow)])
    if m0 == 0.0:
        raise ValueError(f"weekday {dow}: base mean is zero")
    return {
        "dow": dow,
        "weekday": DOW_NAMES[dow],
        "n_dates_base": int(stats_base["counts_by_dow"][str(dow)]),
        "n_dates_end": int(stats_end["counts_by_dow"][str(dow)]),
        "total_base": int(stats_base["totals_by_dow"][str(dow)]),
        "total_end": int(stats_end["totals_by_dow"][str(dow)]),
        "mean_base": m0,
        "mean_end": m1,
        "pct_change": float(100.0 * (m1 - m0) / m0),
    }


def group_change_row(stats_base: dict[str, Any], stats_end: dict[str, Any], group: str) -> dict[str, Any]:
    dows = GROUP_DOWS[group]
    g0 = group_stats(stats_base, dows)
    g1 = group_stats(stats_end, dows)
    if g0["mean"] == 0.0:
        raise ValueError(f"group {group}: base mean is zero")
    return {
        "group": group,
        "description": GROUP_DESCRIPTIONS[group],
        "dows": list(dows),
        "n_dates_base": g0["n_dates"],
        "n_dates_end": g1["n_dates"],
        "total_base": g0["total"],
        "total_end": g1["total"],
        "mean_base": float(g0["mean"]),
        "mean_end": float(g1["mean"]),
        "pct_change": float(100.0 * (g1["mean"] - g0["mean"]) / g0["mean"]),
    }


def point_pair_analysis(rows_by_year: dict[int, list[Any]],
                        base_year: int, end_year: int) -> dict[str, Any]:
    """All point estimates for one base->end comparison, plus the uniform proportional baseline."""
    if base_year == end_year:
        raise ValueError("base_year and end_year must differ")
    stats_base = basic_year_stats(rows_by_year[base_year])
    stats_end = basic_year_stats(rows_by_year[end_year])
    weekday_rows = {str(d): weekday_change_row(stats_base, stats_end, d) for d in range(1, 8)}
    group_rows = {g: group_change_row(stats_base, stats_end, g) for g in GROUP_DOWS}
    Wb = float(stats_base["W"])
    Eb = float(stats_base["E"])
    We = float(stats_end["W"])
    Ee = float(stats_end["E"])
    decomp = decomposition(Wb, Eb, We, Ee)
    baseline = uniform_proportional_baseline(Wb, Eb, We, Ee,
                                             float(stats_base["total_births"]),
                                             float(stats_end["total_births"]))
    total_diff = int(stats_end["total_births"] - stats_base["total_births"])
    total_pct = float(100.0 * (stats_end["total_births"] / stats_base["total_births"] - 1.0))
    weekday_pct = float(100.0 * (We / Wb - 1.0))
    weekend_pct = float(100.0 * (Ee / Eb - 1.0))
    weekend_total_diff = int(stats_end["weekend_total"] - stats_base["weekend_total"])
    weekend_total_pct = float(100.0 * (stats_end["weekend_total"] / stats_base["weekend_total"] - 1.0))
    weekday_total_diff = int(stats_end["weekday_total"] - stats_base["weekday_total"])
    weekday_total_pct = float(100.0 * (stats_end["weekday_total"] / stats_base["weekday_total"] - 1.0))
    D_point = float(group_rows["TTh"]["pct_change"] - group_rows["MonFri"]["pct_change"])
    return {
        "base_year": base_year,
        "end_year": end_year,
        "years_stats": {str(base_year): stats_base, str(end_year): stats_end},
        "weekday_rows": weekday_rows,
        "group_rows": group_rows,
        "pooled": {
            "W_base": Wb, "E_base": Eb, "G_base_pct": decomp["G_base_pct"],
            "W_end": We, "E_end": Ee, "G_end_pct": decomp["G_end_pct"],
            "delta_gap_pp": decomp["delta_pp"],
            "gap_fall_magnitude_pp": decomp["gap_fall_magnitude_pp"],
            "weekday_mean_pct_change": weekday_pct,
            "weekend_mean_pct_change": weekend_pct,
            "total_births_base": int(stats_base["total_births"]),
            "total_births_end": int(stats_end["total_births"]),
            "total_births_change_count": total_diff,
            "total_births_pct_change": total_pct,
            "weekday_total_base": int(stats_base["weekday_total"]),
            "weekday_total_end": int(stats_end["weekday_total"]),
            "weekday_total_change_count": weekday_total_diff,
            "weekday_total_pct_change": weekday_total_pct,
            "weekend_total_base": int(stats_base["weekend_total"]),
            "weekend_total_end": int(stats_end["weekend_total"]),
            "weekend_total_change_count": weekend_total_diff,
            "weekend_total_pct_change": weekend_total_pct,
            "weekday_dates_base": int(stats_base["n_weekdays"]),
            "weekend_dates_base": int(stats_base["n_weekends"]),
            "weekday_dates_end": int(stats_end["n_weekdays"]),
            "weekend_dates_end": int(stats_end["n_weekends"]),
            "weekday_counts_by_dow_base": stats_base["counts_by_dow"],
            "weekday_counts_by_dow_end": stats_end["counts_by_dow"],
        },
        "decomposition": decomp,
        "uniform_baseline": baseline,
        "D_point": D_point,
        "abs_D_point": abs(D_point),
        "separation_definition": "D = p_TTh - p_MonFri (percentage points; negative = TTh falls more than MonFri)",
    }


def contrast_pair(rows_by_year: dict[int, list[Any]], year0: int, year1: int) -> dict[str, Any]:
    """Descriptive per-weekday percent changes between two anchored years (e.g. 2009 vs 2010)."""
    s0 = basic_year_stats(rows_by_year[year0])
    s1 = basic_year_stats(rows_by_year[year1])
    rows = {str(d): weekday_change_row(s0, s1, d) for d in range(1, 8)}
    return {
        "year0": year0, "year1": year1,
        "weekday_rows": rows,
        "year0_G_pct": float(s0["G_pct"]), "year1_G_pct": float(s1["G_pct"]),
        "gap_change_pp": float(s1["G_pct"] - s0["G_pct"]),
        "gap_tie_abs_pp": float(abs(s1["G_pct"] - s0["G_pct"])),
        "year0_weekday_mean": float(s0["W"]), "year1_weekday_mean": float(s1["W"]),
        "year0_weekend_mean": float(s0["E"]), "year1_weekend_mean": float(s1["E"]),
        "year0_total_births": int(s0["total_births"]), "year1_total_births": int(s1["total_births"]),
        "note": "descriptive contrast only; not a verdict comparison",
    }


def year_profile_rows(rows_by_year: dict[int, list[Any]], years: list[int]) -> dict[str, Any]:
    """Per-weekday count/mean/total profile for selected years (used for descriptive rows)."""
    out: dict[str, Any] = {}
    for y in years:
        stats = basic_year_stats(rows_by_year[y])
        out[str(y)] = {
            "counts_by_dow": stats["counts_by_dow"],
            "means_by_dow": stats["means_by_dow"],
            "totals_by_dow": stats["totals_by_dow"],
            "W": stats["W"], "E": stats["E"], "G_pct": stats["G_pct"],
            "n_weekdays": stats["n_weekdays"], "n_weekends": stats["n_weekends"],
            "total_births": stats["total_births"],
        }
    return out


# ---------------------------------------------------------------------------
# Tiny synthetic calendar helpers and toy-series construction used by unit tests.
# ---------------------------------------------------------------------------
import datetime as dt  # noqa: E402  (kept local to the toy helper section)


def toy_rows(year: int, dow_values: dict[int, float]) -> list[Any]:
    """365-day toy calendar rows with constant births per weekday dow."""
    from src.data_io import DailyRow

    start = dt.date(year, 1, 1)
    end = dt.date(year, 12, 31)
    cur = start
    rows: list[DailyRow] = []
    while cur <= end:
        dow = cur.weekday() + 1
        value = float(dow_values[dow])
        if value != int(value):
            raise ValueError("toy births must be integers for DailyRow storage")
        rows.append(DailyRow(year=year, month=cur.month, day=cur.day, dow=dow, births=int(value)))
        cur += dt.timedelta(days=1)
    if len(rows) != 365:
        raise ValueError(f"toy rows for {year}: {len(rows)} != 365")
    return rows


def toy_pair(base_values: dict[int, float], end_values: dict[int, float],
             base_year: int = BASE_YEAR, end_year: int = END_YEAR) -> dict[int, list[Any]]:
    """Toy series for two non-leap years built from constant-by-weekday values."""
    if set(base_values) != set(range(1, 8)) or set(end_values) != set(range(1, 8)):
        raise ValueError("toy values must cover dow 1..7")
    return {base_year: toy_rows(base_year, base_values),
            end_year: toy_rows(end_year, end_values)}
