"""Deterministic figure spec for the weekday-weekend birth gap series.

Writes results/gap_series_spec.json (line chart for aii-fig-gen chart_gen.py).
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from . import config as cfg
from . import data as bg_data


def gap_series_spec(annual, point_fits, day_summary: dict, texts: dict | None = None) -> dict:
    """Build the line-chart spec: observed, bootstrap median with band, three fitted lines."""
    tx = texts or {}
    by_year = {int(d["year"]): d for d in annual}
    x = [int(y) for y in cfg.YEARS]
    t = [float(y) for y in cfg.YEARS]
    u = [float(y) - cfg.U_CENTER for y in cfg.YEARS]

    observed = [float(by_year[y]["G"]) for y in cfg.YEARS]

    gci = day_summary.get("per_year_g_ci") or {}
    boot_median = []
    boot_band = []
    for y in cfg.YEARS:
        d = gci.get(str(y), {})
        med = d.get("median")
        lo = d.get("ci_2.5")
        hi = d.get("ci_97.5")
        boot_median.append(float(med) if med is not None else None)
        if lo is not None and hi is not None:
            boot_band.append(float((hi - lo) / 2.0))
        else:
            boot_band.append(None)

    st = point_fits["straight_line"]
    straight_vals = [
        float(st["intercept_u_pp"]) + float(st["slope_pp_per_year"]) * ui for ui in u
    ]

    qd = point_fits["quadratic"]
    quad_vals = [
        float(qd["intercept_u_pp"]) + float(qd["linear_b"]) * ui + float(qd["quadratic_q"]) * ui * ui
        for ui in u
    ]

    bd = point_fits["broken_line"]
    c = float(bd["best_c"])
    level = float(bd["level_at_break_pp"])
    sb = float(bd["slope_before_pp_per_year"])
    sa = float(bd["slope_after_pp_per_year"])
    broken_vals = [
        float(level + sb * (ti - c)) if ti <= c else float(level + sa * (ti - c))
        for ti in t
    ]

    series = [
        {"label": str(tx.get("observed_label") or "Observed gap G"), "x": x, "values": observed},
        {
            "label": str(tx.get("bootstrap_label") or "Bootstrap median G"),
            "x": x,
            "values": boot_median,
            "band": boot_band,
        },
        {
            "label": str(tx.get("straight_label") or "Straight line (no turn)"),
            "x": x,
            "values": straight_vals,
        },
        {"label": str(tx.get("quadratic_label") or "Quadratic"), "x": x, "values": quad_vals},
        {
            "label": str(tx.get("broken_label") or f"Broken line (c={int(bd['best_c'])})"),
            "x": x,
            "values": broken_vals,
        },
    ]

    return {
        "type": "line",
        "show_title": True,
        "title": str(tx.get("figure_title") or "US weekday-weekend birth gap, 1994-2014"),
        "xlabel": str(tx.get("figure_xlabel") or "Year"),
        "ylabel": str(tx.get("figure_ylabel") or "Weekday-weekend gap G (%)"),
        "aspect": "2.1:1",
        "end_labels": True,
        "error_label": str(
            tx.get("figure_error_label")
            or "Shaded band: per-year 2.5-97.5 percentile of day-level bootstrap G"
        ),
        "series": series,
    }


def write_gap_series_spec(
    annual, point_fits, day_summary: dict, texts: dict | None = None, path=None
) -> dict:
    spec = gap_series_spec(annual, point_fits, day_summary, texts=texts)
    out = Path(path) if path is not None else (cfg.ROOT / cfg.GAP_SERIES_SPEC_JSON)
    bg_data.write_json(out, spec)
    logger.debug(f"wrote figure spec: {out}")
    return spec
