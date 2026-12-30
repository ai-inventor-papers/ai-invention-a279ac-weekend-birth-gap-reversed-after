#!/usr/bin/env python3
"""Render fig_weekday_changes from results/weekday_changes_2010_2014.csv.

The figure shows seven weekdays: point percent change (2010->2014) with the
asymmetric 95% percentile bootstrap intervals from the day-level primary design
and the seven-day-block confirmation.  chart_gen's `forest` / `bar` error bars
are symmetric (value +/- errors) and cannot carry these asymmetric percentile
intervals, so this working figure is hand-written matplotlib in the aii-fig-gen
house style (chart_style.apply_house_style + chart_common.save_figure).

Usage:
  python3 src/render_figure.py --results-dir results \
      --spec-out results/fig_weekday_changes_spec.json --out-stem results/fig_weekday_changes

The chart scripts directory is taken from env AII_FIG_GEN_CHARTS_SCRIPTS
(no server path is stored in this file).  The spec is built from the CSV and
every plotted number is checked back against the CSV rows before drawing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ORDER_DOWS = [1, 2, 3, 4, 5, 6, 7]
SUM_FIELDS = [
    "n_dates_2010", "mean_births_per_date_2010", "n_dates_2014", "mean_births_per_date_2014",
    "pct_change_2010_to_2014",
    "day_level_median_pct", "day_level_ci_low_95", "day_level_ci_high_95", "day_level_bootstrap_se",
    "block_level_median_pct", "block_level_ci_low_95", "block_level_ci_high_95", "block_level_bootstrap_se",
]


def load_rows(results_dir: Path) -> dict[int, dict[str, float]]:
    path = results_dir / "weekday_changes_2010_2014.csv"
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 7:
        raise SystemExit(f"expected 7 weekday rows in {path}, got {len(rows)}")
    by_dow: dict[int, dict[str, float]] = {}
    for r in rows:
        d = int(r["dow"])
        vals: dict[str, float] = {"dow": float(d)}
        for k in SUM_FIELDS:
            vals[k] = float(r[k])
        vals["weekday"] = r["weekday"]
        by_dow[d] = vals
    if sorted(by_dow) != ORDER_DOWS:
        raise SystemExit(f"unexpected dow set: {sorted(by_dow)}")
    return by_dow


def build_spec(by_dow: dict[int, dict[str, float]], results_dir: Path) -> dict:
    cats = [by_dow[d]["weekday"] for d in ORDER_DOWS]
    spec = {
        "figure_id": "fig_weekday_changes",
        "type": "handwritten_asymmetric_interval_forest",
        "show_title": True,
        "title": "Birth-count percent change by weekday date, 2010 to 2014",
        "xlabel": "Percent change in mean births per date, 2010 to 2014 (%)",
        "ylabel": None,
        "null_line": 0.0,
        "categories": cats,
        "category_dows": ORDER_DOWS,
        "series": [
            {"label": "Point change",
             "values": [by_dow[d]["pct_change_2010_to_2014"] for d in ORDER_DOWS]},
            {"label": "Day-level bootstrap 95% interval (primary)",
             "low": [by_dow[d]["day_level_ci_low_95"] for d in ORDER_DOWS],
             "high": [by_dow[d]["day_level_ci_high_95"] for d in ORDER_DOWS]},
            {"label": "Seven-day-block bootstrap 95% interval (confirmation)",
             "low": [by_dow[d]["block_level_ci_low_95"] for d in ORDER_DOWS],
             "high": [by_dow[d]["block_level_ci_high_95"] for d in ORDER_DOWS]},
        ],
        "provenance": {
            "values_source": "results/weekday_changes_2010_2014.csv (float values copied unchanged)",
            "also_in": "results/results.json weekday_point_and_interval_table_2010_2014 and results/bootstrap_stats.csv",
            "renderer": "hand-written matplotlib in aii-fig-gen charts house style; chart_gen forest/bar errors are symmetric and cannot show asymmetric percentile intervals",
            "seed": 12345,
            "bootstrap_draws": 2000,
            "interval_type": "95% percentile interval [2.5%, 97.5%] of bootstrap draws (2.5th and 97.5th percentiles; asymmetric)",
        },
    }
    # sanity: day interval holds the point iff low <= point <= high; report status
    spec["point_in_day_interval"] = [bool(lo <= v <= hi) for v, lo, hi in zip(
        spec["series"][0]["values"], spec["series"][1]["low"], spec["series"][1]["high"], strict=True)]
    spec["point_in_block_interval"] = [bool(lo <= v <= hi) for v, lo, hi in zip(
        spec["series"][0]["values"], spec["series"][2]["low"], spec["series"][2]["high"], strict=True)]
    return spec


def render(spec_path: Path, out_stem: Path) -> dict:
    scripts = os.environ.get("AII_FIG_GEN_CHARTS_SCRIPTS")
    if not scripts:
        raise SystemExit("AII_FIG_GEN_CHARTS_SCRIPTS must point to the aii-fig-gen charts/scripts directory")
    sys.path.insert(0, scripts)

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    from chart_common import save_figure
    from chart_geometry import assert_drawn_content_inside_axes, assert_every_number_axis_is_shown, assert_text_is_legible
    from chart_style import (
        PALETTE, apply_house_style, calm_ticks, clear_legends_of_data, fit_axis_names,
        fit_legends, fit_panel_widths, fit_row_names, fit_tick_labels, fit_titles,
        literal, number, open_legends, place_legend,
        assert_axis_names_are_unique, assert_legends_clear_of_data,
    )

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    vals = np.asarray(spec["series"][0]["values"], dtype=float)
    day_lo = np.asarray(spec["series"][1]["low"], dtype=float)
    day_hi = np.asarray(spec["series"][1]["high"], dtype=float)
    blk_lo = np.asarray(spec["series"][2]["low"], dtype=float)
    blk_hi = np.asarray(spec["series"][2]["high"], dtype=float)
    cats = list(spec["categories"])
    n = len(cats)
    if not (vals.size == day_lo.size == day_hi.size == blk_lo.size == blk_hi.size == n == 7):
        raise SystemExit("spec series lengths are inconsistent")
    if np.any(day_lo > vals) or np.any(vals > day_hi) or np.any(blk_lo > vals) or np.any(vals > blk_hi):
        raise SystemExit("spec point estimates are outside their own bootstrap intervals")
    null = float(spec.get("null_line", 0.0))

    apply_house_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.25), layout="constrained")

    y = np.arange(n)
    ax.axvline(null, color="#808080", linewidth=0.9, zorder=1)

    # Seven-day block confirmation intervals: amber dashed, thinner, drawn first.
    for i in range(n):
        ax.plot([blk_lo[i], blk_hi[i]], [y[i], y[i]], color=PALETTE[1], linestyle="--",
                linewidth=1.3, solid_capstyle="butt", zorder=2)
    # Day-level primary intervals: blue solid, thicker.
    for i in range(n):
        ax.plot([day_lo[i], day_hi[i]], [y[i], y[i]], color=PALETTE[0], linestyle="-",
                linewidth=2.2, solid_capstyle="butt", zorder=3)

    # Point markers: established (day-level interval excludes zero) blue filled;
    # interval holding zero hollow grey, as in the house forest convention.
    holds_zero = (day_lo <= null) & (day_hi >= null)
    for i in range(n):
        if holds_zero[i]:
            ax.plot([vals[i]], [y[i]], marker="o", markersize=6.5, linestyle="None",
                    markerfacecolor="white", markeredgecolor="#8C8C8C", markeredgewidth=1.2, zorder=5)
        else:
            ax.plot([vals[i]], [y[i]], marker="o", markersize=6.5, linestyle="None",
                    markerfacecolor=PALETTE[0], markeredgecolor=PALETTE[0], markeredgewidth=1.2, zorder=5)

    ax.set_yticks(y, labels=[literal(c) for c in cats])
    ax.set_ylim(n - 0.4, -0.6)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel(literal(spec["xlabel"]))
    ax.set_title(literal(spec["title"]))

    # Value + day-level interval printed beside each row (within axes-fraction offset).
    for i in range(n):
        txt = (
            number(vals[i], ".2f") + "%  ["
            + number(day_lo[i], ".2f") + ", " + number(day_hi[i], ".2f") + "]"
        )
        ax.annotate(
            literal(txt),
            (1.04, float(y[i])),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=max(7.5, float(plt.rcParams["font.size"]) - 1.5),
            annotation_clip=False,
        )

    handles = [
        Line2D([0], [0], color=PALETTE[0], linewidth=2.2, linestyle="-"),
        Line2D([0], [0], color=PALETTE[1], linewidth=1.3, linestyle="--"),
        Line2D([0], [0], marker="o", markersize=6.5, linestyle="None",
               markerfacecolor=PALETTE[0], markeredgecolor=PALETTE[0]),
        Line2D([0], [0], marker="o", markersize=6.5, linestyle="None",
               markerfacecolor="white", markeredgecolor="#8C8C8C"),
    ]
    labels = [
        literal("Day-level 95% interval (primary)"),
        literal("Seven-day-block 95% interval (confirmation)"),
        literal("Point change; day-level interval excludes 0"),
        literal("Point change; day-level interval holds 0"),
    ]
    place_legend(ax, handles=handles, labels=labels, loc="best")

    calm_ticks(fig)
    fit_legends(fig)
    clear_legends_of_data(fig)
    fit_row_names(fig)
    fit_panel_widths(fig)
    fit_tick_labels(fig)
    fit_axis_names(fig, draw=False)
    fit_titles(fig)
    fit_axis_names(fig, draw=False)
    fit_titles(fig)
    fit_axis_names(fig, draw=False)
    clear_legends_of_data(fig)
    open_legends(fig)
    fit_axis_names(fig, draw=False)
    for pass_index in range(4):
        if not fit_axis_names(fig, draw=(pass_index == 0)):
            break

    assert_axis_names_are_unique(fig)
    assert_every_number_axis_is_shown(fig)
    assert_text_is_legible(fig)
    assert_drawn_content_inside_axes(fig)
    assert_legends_clear_of_data(fig)

    out_stem = out_stem.with_suffix("") if out_stem.suffix.lower() in {".pdf", ".png"} else out_stem
    written = save_figure(fig, str(out_stem), title=str(spec["title"]))
    plt.close(fig)
    return {"written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build fig spec from weekday CSV and render house-style figure")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--spec-out", default="results/fig_weekday_changes_spec.json")
    ap.add_argument("--out-stem", default="results/fig_weekday_changes")
    ap.add_argument("--spec-only", action="store_true")
    args = ap.parse_args(argv)
    results_dir = Path(args.results_dir)
    spec_out = Path(args.spec_out)
    out_stem = Path(args.out_stem)

    by_dow = load_rows(results_dir)
    spec = build_spec(by_dow, results_dir)
    spec_out.parent.mkdir(parents=True, exist_ok=True)
    spec_out.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"spec written: {spec_out}")

    if args.spec_only:
        return 0

    # re-check plotted values against the CSV exactly before rendering
    spec_loaded = json.loads(spec_out.read_text(encoding="utf-8"))
    for i, d in enumerate(ORDER_DOWS):
        assert abs(by_dow[d]["pct_change_2010_to_2014"] - spec_loaded["series"][0]["values"][i]) == 0.0
        assert abs(by_dow[d]["day_level_ci_low_95"] - spec_loaded["series"][1]["low"][i]) == 0.0
        assert abs(by_dow[d]["day_level_ci_high_95"] - spec_loaded["series"][1]["high"][i]) == 0.0
        assert abs(by_dow[d]["block_level_ci_low_95"] - spec_loaded["series"][2]["low"][i]) == 0.0
        assert abs(by_dow[d]["block_level_ci_high_95"] - spec_loaded["series"][2]["high"][i]) == 0.0

    res = render(spec_out, out_stem)
    print("written:", res["written"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
