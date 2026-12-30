#!/usr/bin/env python3
"""Independent stdlib-only audit of descriptive claims: annual rows, primary/holiday tables, contrast.

This is a separate code path from src/: it reads the staged raw CSVs with csv/datetime and
recomputes weekday means, percent changes, pooled gaps and holiday exclusions, then compares
those recomputations against the written result files. It also checks the corrected prose
bounds (holiday-vs-primary maximum 0.56 pp < 0.6; day-level CI widths from 2.7 to 7.3 pp).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent.parent
DOW_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GROUPS = {
    "TTh": (2, 3, 4),
    "WTh": (3, 4),
    "weekend": (6, 7),
    "MonFri": (1, 5),
    "weekday": (1, 2, 3, 4, 5),
}


def read_raw(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            y, m, d = int(rec["year"]), int(rec["month"]), int(rec["date_of_month"])
            date = dt.date(y, m, d)
            dow = date.isoweekday()
            if dow != int(rec["day_of_week"]):
                raise ValueError(f"calendar weekday mismatch {date.isoformat()}")
            out.append({"year": y, "date": date, "dow": dow, "births": int(rec["births"])})
    return out


def year_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dow: dict[int, list[int]] = {d: [] for d in range(1, 8)}
    for r in rows:
        by_dow[r["dow"]].append(r["births"])
    totals = {d: sum(v) for d, v in by_dow.items()}
    counts = {d: len(v) for d, v in by_dow.items()}
    means = {d: totals[d] / counts[d] for d in range(1, 8)}
    weekday_vals = [x for d in range(1, 6) for x in by_dow[d]]
    weekend_vals = [x for d in (6, 7) for x in by_dow[d]]
    W = sum(weekday_vals) / len(weekday_vals)
    E = sum(weekend_vals) / len(weekend_vals)
    G = 100.0 * (W - E) / W
    return {
        "rows": rows, "by_dow": by_dow, "counts": counts, "totals": totals, "means": means,
        "n_weekdays": len(weekday_vals), "n_weekends": len(weekend_vals),
        "weekday_total": sum(weekday_vals), "weekend_total": sum(weekend_vals),
        "total_births": sum(weekday_vals) + sum(weekend_vals),
        "W": W, "E": E, "G": G,
    }


def nth_weekday(year: int, month: int, weekday0: int, nth: int) -> dt.date:
    first = dt.date(year, month, 1)
    first_occ = first + dt.timedelta(days=(weekday0 - first.weekday()) % 7)
    return first_occ + dt.timedelta(days=7 * (nth - 1))


def last_weekday(year: int, month: int, weekday0: int) -> dt.date:
    if month == 12:
        nxt = dt.date(year + 1, 1, 1)
    else:
        nxt = dt.date(year, month + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday0) % 7)


def holiday_dates(year: int) -> set[dt.date]:
    """Ten named federal holidays, with Monday observed substitutes only for Sunday dates."""
    days = {
        dt.date(year, 1, 1),                         # New Year's Day
        nth_weekday(year, 1, 0, 3),                  # Martin Luther King Jr. Day, 3rd Monday January
        nth_weekday(year, 2, 0, 3),                  # Washington's Birthday, 3rd Monday February
        last_weekday(year, 5, 0),                    # Memorial Day, last Monday May
        dt.date(year, 7, 4),                         # Independence Day
        nth_weekday(year, 9, 0, 1),                  # Labor Day, 1st Monday September
        nth_weekday(year, 10, 0, 2),                 # Columbus Day, 2nd Monday October
        dt.date(year, 11, 11),                       # Veterans Day
        nth_weekday(year, 11, 3, 4),                 # Thanksgiving, 4th Thursday November
        dt.date(year, 12, 25),                       # Christmas Day
    }
    for fixed in (dt.date(year, 7, 4), dt.date(year, 11, 11)):
        if fixed.weekday() == 6:                     # Sunday -> Monday observed substitute
            days.add(fixed + dt.timedelta(days=1))
    return days


def excluded_stats(rows: list[dict[str, Any]], holidays: set[dt.date]) -> dict[str, Any]:
    kept = [r for r in rows if r["date"] not in holidays]
    removed = [r for r in rows if r["date"] in holidays]
    s = year_stats(kept)
    s["removed_total"] = len(removed)
    s["removed_weekdays"] = sum(1 for r in removed if r["dow"] <= 5)
    s["removed_weekends"] = sum(1 for r in removed if r["dow"] >= 6)
    return s


def pct(end: float, base: float) -> float:
    return 100.0 * (end / base - 1.0)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def compare_numeric(recomputed: dict[str, Any], written: dict[str, Any], labels: dict[str, str]) -> float:
    mismatches: list[tuple[str, float, Any]] = []
    maxdiff = 0.0
    for key, label in labels.items():
        want = recomputed[key]
        got = written.get(label)
        if isinstance(want, str):
            if str(got) != want:
                mismatches.append((label, float("nan"), got))
            continue
        if got is None or got == "":
            mismatches.append((label, float("nan"), got))
            continue
        d = abs(float(want) - float(got))
        maxdiff = max(maxdiff, d)
        if d > 1e-9 and not math.isnan(d):
            mismatches.append((label, d, got))
    if mismatches:
        raise AssertionError(f"numeric/text mismatches: {mismatches[:12]}")
    return maxdiff


def _rel_to_workspace(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent descriptive-claim audit")
    ap.add_argument("--data-dir", default=str(WORKSPACE / "data"))
    ap.add_argument("--results-dir", default=str(WORKSPACE / "results"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir).resolve()
    results_dir = Path(args.results_dir).resolve()

    cdc = read_raw(data_dir / "US_births_1994-2003_CDC_NCHS.csv")
    ssa = read_raw(data_dir / "US_births_2000-2014_SSA.csv")
    assert len(cdc) == 3652 and len(ssa) == 5479

    by_year_cdc: dict[int, list[dict[str, Any]]] = {}
    for r in cdc:
        by_year_cdc.setdefault(r["year"], []).append(r)
    by_year_ssa: dict[int, list[dict[str, Any]]] = {}
    for r in ssa:
        by_year_ssa.setdefault(r["year"], []).append(r)

    # 1. Harmonized annual descriptive rows (CDC <=1999; SSA >=2000).
    annual_written = {int(r["year"]): r for r in read_csv_rows(results_dir / "annual_gap_series.csv")}
    annual_max = 0.0
    annual_by_year: dict[str, dict[str, Any]] = {}
    for year in range(1994, 2015):
        rows = by_year_cdc[year] if year <= 1999 else by_year_ssa[year]
        s = year_stats(rows)
        w = annual_written[year]
        rec = {"source": "CDC_NCHS" if year <= 1999 else "SSA", "n_dates": len(rows),
               "n_weekdays": s["n_weekdays"], "n_weekends": s["n_weekends"],
               "total_births": s["total_births"], "weekday_total": s["weekday_total"],
               "weekend_total": s["weekend_total"], "W": s["W"], "E": s["E"], "G_pct": s["G"]}
        labels = {"source": "source", "n_dates": "n_dates", "n_weekdays": "n_weekdays",
                  "n_weekends": "n_weekends", "total_births": "total_births",
                  "weekday_total": "weekday_total", "weekend_total": "weekend_total",
                  "W": "W", "E": "E", "G_pct": "G_pct"}
        annual_max = max(annual_max, compare_numeric(rec, w, labels))
        annual_by_year[str(year)] = {"W": s["W"], "E": s["E"], "G_pct": s["G"], "total_births": s["total_births"]}

    # 2. Primary weekday and group rows.
    s09 = year_stats(by_year_ssa[2009])
    s14 = year_stats(by_year_ssa[2014])
    # Ensure exactly the 2009/2014 slices (SSA files only contain those years in relevant blocks).
    assert len(s09["rows"]) == 365 and len(s14["rows"]) == 365

    weekday_written = {int(r["d"]): r for r in read_csv_rows(results_dir / "weekday_changes_2009_2014.csv")}
    wd_max = 0.0
    primary_rows: list[dict[str, Any]] = []
    for dow in range(1, 8):
        rec = {"name": DOW_NAMES[dow - 1], "n_dates_2009": s09["counts"][dow],
               "mean_2009": s09["means"][dow], "n_dates_2014": s14["counts"][dow],
               "mean_2014": s14["means"][dow],
               "p_d": pct(s14["means"][dow], s09["means"][dow])}
        labels = {"name": "name", "n_dates_2009": "n_dates_2009", "mean_2009": "mean_2009",
                  "n_dates_2014": "n_dates_2014", "mean_2014": "mean_2014", "p_d": "p_d"}
        wd_max = max(wd_max, compare_numeric(rec, weekday_written[dow], labels))
        rec["dow"] = dow
        primary_rows.append(rec)

    group_written = {r["group"]: r for r in read_csv_rows(results_dir / "group_changes_2009_2014.csv")}
    gr_max = 0.0
    group_rows: list[dict[str, Any]] = []
    for gname, dows in GROUPS.items():
        tot09 = sum(s09["totals"][d] for d in dows)
        tot14 = sum(s14["totals"][d] for d in dows)
        n09 = sum(s09["counts"][d] for d in dows)
        n14 = sum(s14["counts"][d] for d in dows)
        rec = {"dows": ";".join(str(d) for d in dows), "n_dates_2009": n09, "n_dates_2014": n14,
               "total_2009": tot09, "total_2014": tot14, "mean_2009": tot09 / n09,
               "mean_2014": tot14 / n14, "p_g": pct(tot14 / n14, tot09 / n09)}
        labels = {"dows": "dows", "n_dates_2009": "n_dates_2009", "n_dates_2014": "n_dates_2014",
                  "total_2009": "total_2009", "total_2014": "total_2014",
                  "mean_2009": "mean_2009", "mean_2014": "mean_2014", "p_g": "p_g"}
        gr_max = max(gr_max, compare_numeric(rec, group_written[gname], labels))
        group_rows.append({"group": gname, **rec})

    # 3. Holiday exclusion: recompute dates and kept-row means from raw rows, then compare to results.
    hol_h = {y: holiday_dates(y) for y in (2009, 2010, 2014)}
    ex09 = excluded_stats([r for r in ssa if r["year"] == 2009], hol_h[2009])
    ex10 = excluded_stats([r for r in ssa if r["year"] == 2010], hol_h[2010])
    ex14 = excluded_stats([r for r in ssa if r["year"] == 2014], hol_h[2014])
    assert ex09["rows"] and ex10["rows"] and ex14["rows"]
    assert ex09["removed_total"] == 10 and ex10["removed_total"] == 11 and ex14["removed_total"] == 10
    assert (ex09["removed_weekdays"], ex09["removed_weekends"]) == (9, 1)
    assert (ex10["removed_weekdays"], ex10["removed_weekends"]) == (9, 2)
    assert (ex14["removed_weekdays"], ex14["removed_weekends"]) == (10, 0)

    holiday_csv = {int(r["dow"]): r for r in read_csv_rows(results_dir / "holiday_excluded_2009_2014.csv")}
    hol_csv_max = 0.0
    hol_p_rows: list[dict[str, Any]] = []
    hol_vs_primary: list[dict[str, Any]] = []
    for dow in range(1, 8):
        rec = {"weekday": DOW_NAMES[dow - 1],
               "n_dates_2009_excl": ex09["counts"][dow],
               "n_dates_2014_excl": ex14["counts"][dow],
               "removed_dates_2009": s09["counts"][dow] - ex09["counts"][dow],
               "removed_dates_2014": s14["counts"][dow] - ex14["counts"][dow],
               "mean_2009_excl": ex09["means"][dow], "mean_2014_excl": ex14["means"][dow],
               "pct_change_excl": pct(ex14["means"][dow], ex09["means"][dow])}
        labels = {"weekday": "weekday", "n_dates_2009_excl": "n_dates_2009_excl",
                  "n_dates_2014_excl": "n_dates_2014_excl",
                  "removed_dates_2009": "removed_dates_2009", "removed_dates_2014": "removed_dates_2014",
                  "mean_2009_excl": "mean_2009_excl", "mean_2014_excl": "mean_2014_excl",
                  "pct_change_excl": "pct_change_excl"}
        hol_csv_max = max(hol_csv_max, compare_numeric(rec, holiday_csv[dow], labels))
        hol_p_rows.append({"dow": dow, **rec})

        primary_p = next(r["p_d"] for r in primary_rows if r["dow"] == dow)
        diff = rec["pct_change_excl"] - primary_p
        hol_vs_primary.append({"dow": dow, "weekday": DOW_NAMES[dow - 1],
                               "primary_pct": primary_p, "holiday_excluded_pct": rec["pct_change_excl"],
                               "diff_excl_minus_primary_pp": diff, "abs_diff_pp": abs(diff)})
    hol_vs_primary_max = max(abs(x["diff_excl_minus_primary_pp"]) for x in hol_vs_primary)

    holiday_json = json.loads((results_dir / "holiday_exclusion.json").read_text(encoding="utf-8"))
    hol_json_max = 0.0
    hol_summary: dict[str, Any] = {}
    for key, base, end in (("holiday_excluded_changes_2009_2014", ex09, ex14),
                           ("holiday_excluded_changes_2010_2014", ex10, ex14)):
        written = holiday_json[key]
        rec = {"gap_base_pct": base["G"], "gap_end_pct": end["G"],
               "gap_delta_pp": end["G"] - base["G"],
               "weekday_mean_pct_change": pct(end["W"], base["W"]),
               "weekend_mean_pct_change": pct(end["E"], base["E"])}
        labels = {"gap_base_pct": "gap_base_pct", "gap_end_pct": "gap_end_pct",
                  "gap_delta_pp": "gap_delta_pp", "weekday_mean_pct_change": "weekday_mean_pct_change",
                  "weekend_mean_pct_change": "weekend_mean_pct_change"}
        hol_json_max = max(hol_json_max, compare_numeric(rec, written, labels))
        # point changes by dow for this anchor pair
        for dow in range(1, 8):
            got = float(written["point_changes_by_dow"][str(dow)])
            recomputed = pct(end["means"][dow], base["means"][dow])
            hol_json_max = max(hol_json_max, abs(recomputed - got))
            if abs(recomputed - got) > 1e-9:
                raise AssertionError(f"{key} dow{dow}: {recomputed} != {got}")
        hol_summary[key.replace("holiday_excluded_changes_", "")] = {
            "gap_base_pct": rec["gap_base_pct"], "gap_end_pct": rec["gap_end_pct"],
            "gap_delta_pp": rec["gap_delta_pp"], "weekday_mean_pct_change": rec["weekday_mean_pct_change"],
            "weekend_mean_pct_change": rec["weekend_mean_pct_change"]}

    # 4. 2009-to-2010 contrast recomputed from raw SSA rows.
    s10 = year_stats(by_year_ssa[2010])
    assert len(s10["rows"]) == 365
    contrast = json.loads((results_dir / "experiment_results.json").read_text(encoding="utf-8"))["contrast_2009_to_2010_descriptive"]
    con_max = 0.0
    for dow in range(1, 8):
        rec = {"n_dates_base": s09["counts"][dow], "n_dates_end": s10["counts"][dow],
               "mean_base": s09["means"][dow], "mean_end": s10["means"][dow],
               "pct_change": pct(s10["means"][dow], s09["means"][dow])}
        written = contrast["weekday_rows"][str(dow)]
        labels = {"n_dates_base": "n_dates_base", "n_dates_end": "n_dates_end",
                  "mean_base": "mean_base", "mean_end": "mean_end", "pct_change": "pct_change"}
        con_max = max(con_max, compare_numeric(rec, written, labels))
    con_rec = {"year0_weekday_mean": s09["W"], "year1_weekday_mean": s10["W"],
               "year0_weekend_mean": s09["E"], "year1_weekend_mean": s10["E"],
               "year0_total_births": s09["total_births"], "year1_total_births": s10["total_births"],
               "year0_G_pct": s09["G"], "year1_G_pct": s10["G"],
               "gap_change_pp": s10["G"] - s09["G"], "gap_tie_abs_pp": abs(s10["G"] - s09["G"])}
    con_labels = {k: k for k in con_rec}
    con_max = max(con_max, compare_numeric(con_rec, contrast, con_labels))
    contrast_summary = {"weekday_mean_pct_2009_to_2010": pct(s10["W"], s09["W"]),
                        "weekend_mean_pct_2009_to_2010": pct(s10["E"], s09["E"]),
                        "gap_tie_abs_pp": abs(s10["G"] - s09["G"])}

    # 5. Day-level CI width bounds (corrected prose limits: about 2.7 pp Tuesday to 7.3 pp Thursday).
    widths = []
    for dow in range(1, 8):
        row = weekday_written[dow]
        lo, hi = float(row["day_ci_low_95"]), float(row["day_ci_high_95"])
        widths.append({"dow": dow, "weekday": DOW_NAMES[dow - 1], "day_ci_low_95": lo,
                       "day_ci_high_95": hi, "width_pp": hi - lo})
    min_w = min(widths, key=lambda w: w["width_pp"])
    max_w = max(widths, key=lambda w: w["width_pp"])
    clamp_ok = (abs(min_w["width_pp"] - 2.7) <= 0.05 and abs(max_w["width_pp"] - 7.3) <= 0.05 and len(widths) == 7)

    cats = {"annual_series_csv": annual_max, "weekday_changes_csv": wd_max,
            "group_changes_csv": gr_max, "holiday_excluded_csv": hol_csv_max,
            "holiday_exclusion_json": hol_json_max, "contrast_json": con_max}
    overall = max(cats.values())
    out = {
        "audit": "descriptive_claim_audit.py reads staged raw CSVs with stdlib csv/datetime only; "
                 "imports no src code; recomputes annual harmonized rows, primary weekday/group means, "
                 "holiday-excluded tables/gaps, and 2009-to-2010 contrast then compares to result files.",
        "raw_rows": {"CDC": len(cdc), "SSA": len(ssa)},
        "max_abs_diff_by_category": cats,
        "overall_max_abs_diff": overall,
        "tolerance": 1e-9,
        "all_within_tolerance": bool(overall <= 1e-9),
        "holiday_vs_primary_max_abs_pp": hol_vs_primary_max,
        "holiday_below_0_6_pp": bool(hol_vs_primary_max < 0.6),
        "holiday_vs_primary_rows": hol_vs_primary,
        "holiday_excluded_summary": hol_summary,
        "holiday_removed_counts": {
            "2009": {"total": ex09["removed_total"], "weekdays": ex09["removed_weekdays"], "weekends": ex09["removed_weekends"]},
            "2010": {"total": ex10["removed_total"], "weekdays": ex10["removed_weekdays"], "weekends": ex10["removed_weekends"]},
            "2014": {"total": ex14["removed_total"], "weekdays": ex14["removed_weekdays"], "weekends": ex14["removed_weekends"]},
        },
        "holiday_removed_by_dow_rows": hol_p_rows,
        "contrast_summary": contrast_summary,
        "day_level_ci_widths": widths,
        "day_level_ci_width_min": min_w,
        "day_level_ci_width_max": max_w,
        "day_level_width_claim_bounds_ok": bool(clamp_ok),
        "annual_2009_2010_2014": {y: annual_by_year[y] for y in ("2009", "2010", "2014")},
        "result_path": _rel_to_workspace(results_dir / "descriptive_claim_audit.json"),
    }
    (results_dir / "descriptive_claim_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"overall_max_abs_diff": overall, "all_within_tolerance": out["all_within_tolerance"],
                      "holiday_vs_primary_max_abs_pp": hol_vs_primary_max,
                      "holiday_below_0_6_pp": out["holiday_below_0_6_pp"],
                      "ci_width_min": min_w["width_pp"],
                      "ci_width_max": max_w["width_pp"],
                      "ci_width_bounds_ok": out["day_level_width_claim_bounds_ok"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
