"""Write results JSON / CSV tables / verdict text (relative paths only) and validate them."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from src.config import GROUP_DOWS

REQUIRED_RESULTS_KEYS = [
    "meta", "data_checks", "overlap_calibration", "yearly_gap_table_1994_2014",
    "weekday_point_and_interval_table_2010_2014", "combined_group_table_2010_2014",
    "gap_fall_bootstrap", "baselines", "contrast_1994_2010", "gap_decomposition",
    "noise_scale_2010", "holiday_excluded_descriptive", "reference_checks",
    "reference_checks_summary", "verdict", "verdict_final", "toy_bootstrap_unit_tests",
    "determinism", "checks", "deviations", "sample_fingerprint", "reproduction_command",
    "output_files",
]

OUTPUT_FILES = {
    "results_json": "results/results.json",
    "gap_series_csv": "results/gap_series_1994_2014.csv",
    "weekday_changes_csv": "results/weekday_changes_2010_2014.csv",
    "bootstrap_stats_csv": "results/bootstrap_stats.csv",
    "reference_checks_csv": "results/reference_checks.csv",
    "holiday_excluded_csv": "results/holiday_excluded_weekday_changes.csv",
    "verdict_txt": "results/verdict.txt",
}


def sanitize(obj: Any) -> Any:
    """Convert numpy scalars/arrays to builtin JSON types; reject NaN/Inf values."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key = k.decode() if isinstance(k, bytes) else k
            if not isinstance(key, str):
                key = str(key)
            out[key] = sanitize(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return sanitize(obj.item())
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float in JSON output: {obj}")
        return float(obj)
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"unsupported JSON value type: {type(obj)}")


def write_json(path: Path, obj: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = sanitize(obj)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return len(text.encode("utf-8")) + 1


def json_load_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    obj = json.loads(text)

    def walk(x: Any, where: str = "$") -> None:
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError(f"non-finite float at {where}: {x}")
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{where}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{where}[{i}]")

    walk(obj)
    return obj


def csv_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(sanitize(v), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_cell(row.get(k)) for k in fieldnames})
    return len(rows)


def _row_common_stats(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "point_estimate": stats["point_estimate"],
        "median": stats["median"],
        "ci_low_95": stats["ci_low_95"],
        "ci_high_95": stats["ci_high_95"],
        "bootstrap_se": stats["bootstrap_se"],
        "prob_gt_zero": stats["prob_gt_zero"],
        "prob_lt_zero": stats["prob_lt_zero"],
        "prob_le_minus_2pct": stats["prob_le_minus_2pct"],
        "prob_ge_plus_2pct": stats["prob_ge_plus_2pct"],
        "prob_ge_plus_1pt": stats["prob_ge_plus_1pt"],
        "point_in_interval": stats["point_in_interval"],
        "n_draws": stats["n_draws"],
    }


BOOTSTRAP_FIELDS = [
    "method", "scope", "label", "dow", "group", "dows", "unit",
    "n_dates_year0", "n_dates_year1", "point_estimate", "median",
    "ci_low_95", "ci_high_95", "bootstrap_se", "prob_gt_zero", "prob_lt_zero",
    "prob_le_minus_2pct", "prob_ge_plus_2pct", "prob_ge_plus_1pt",
    "point_in_interval", "n_draws", "seed",
]


def build_bootstrap_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seed = int(results["meta"]["seed"])
    for method_key, method_label in (("day_level_bootstrap", "day_level"),
                                     ("seven_day_block_bootstrap", "seven_day_block")):
        for d in range(1, 8):
            e = results["weekday_point_and_interval_table_2010_2014"][str(d)]
            s = e[method_key]
            row = {"method": method_label, "scope": "weekday", "label": e["weekday"], "dow": int(d),
                   "group": "", "dows": "", "unit": "percent change 2010->2014",
                   "n_dates_year0": int(s["n_dates_year0"]), "n_dates_year1": int(s["n_dates_year1"]),
                   "seed": seed, "point_pct_change_actual": e["pct_change_2010_to_2014"]}
            row.update(_row_common_stats(s))
            rows.append(row)
        for g in ("TTh", "WTh", "weekend", "MonFri", "weekday"):
            e = results["combined_group_table_2010_2014"][g]
            s = e[method_key]
            row = {"method": method_label, "scope": "group", "label": g, "dow": "",
                   "group": g, "dows": "|".join(str(x) for x in e["dows"]),
                   "unit": "percent change 2010->2014",
                   "n_dates_year0": int(s["n_dates_year0"]), "n_dates_year1": int(s["n_dates_year1"]),
                   "seed": seed, "point_pct_change_actual": e["pct_change_2010_to_2014"]}
            row.update(_row_common_stats(s))
            rows.append(row)
    for method_key, method_label in (("day_level_primary", "day_level"),
                                     ("seven_day_block_confirmation", "seven_day_block")):
        s = results["gap_fall_bootstrap"][method_key]
        row = {"method": method_label, "scope": "gap", "label": "gap_fall_G2010_minus_G2014",
               "dow": "", "group": "", "dows": "", "unit": "percentage points of gap G",
               "n_dates_year0": "", "n_dates_year1": "", "seed": seed}
        row.update(_row_common_stats(s))
        row["point_estimate"] = results["gap_fall_bootstrap"]["point_gap_fall_points"]
        rows.append(row)
    return rows


def build_weekday_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d in range(1, 8):
        e = results["weekday_point_and_interval_table_2010_2014"][str(d)]
        dl = e["day_level_bootstrap"]
        bl = e["seven_day_block_bootstrap"]
        rows.append({
            "weekday": e["weekday"], "dow": int(e["dow"]),
            "n_dates_2010": int(e["n_dates_2010"]), "mean_births_per_date_2010": e["mean_births_per_date_2010"],
            "n_dates_2014": int(e["n_dates_2014"]), "mean_births_per_date_2014": e["mean_births_per_date_2014"],
            "pct_change_2010_to_2014": e["pct_change_2010_to_2014"],
            "day_level_median_pct": dl["median"], "day_level_ci_low_95": dl["ci_low_95"],
            "day_level_ci_high_95": dl["ci_high_95"], "day_level_bootstrap_se": dl["bootstrap_se"],
            "day_level_prob_gt0": dl["prob_gt_zero"], "day_level_prob_lt0": dl["prob_lt_zero"],
            "day_level_prob_le_minus2": dl["prob_le_minus_2pct"], "day_level_prob_ge_plus2": dl["prob_ge_plus_2pct"],
            "day_level_point_in_interval": dl["point_in_interval"],
            "block_level_median_pct": bl["median"], "block_level_ci_low_95": bl["ci_low_95"],
            "block_level_ci_high_95": bl["ci_high_95"], "block_level_bootstrap_se": bl["bootstrap_se"],
            "block_level_prob_gt0": bl["prob_gt_zero"], "block_level_prob_lt0": bl["prob_lt_zero"],
            "block_level_prob_le_minus2": bl["prob_le_minus_2pct"], "block_level_prob_ge_plus2": bl["prob_ge_plus_2pct"],
            "block_level_point_in_interval": bl["point_in_interval"],
        })
    return rows


WEEKDAY_FIELDS = [
    "weekday", "dow", "n_dates_2010", "mean_births_per_date_2010", "n_dates_2014",
    "mean_births_per_date_2014", "pct_change_2010_to_2014",
    "day_level_median_pct", "day_level_ci_low_95", "day_level_ci_high_95", "day_level_bootstrap_se",
    "day_level_prob_gt0", "day_level_prob_lt0", "day_level_prob_le_minus2", "day_level_prob_ge_plus2",
    "day_level_point_in_interval",
    "block_level_median_pct", "block_level_ci_low_95", "block_level_ci_high_95", "block_level_bootstrap_se",
    "block_level_prob_gt0", "block_level_prob_lt0", "block_level_prob_le_minus2", "block_level_prob_ge_plus2",
    "block_level_point_in_interval",
]


def build_reference_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in results["reference_checks"]:
        rows.append({
            "check_id": r["check_id"], "category": r["category"], "quantity": r["quantity"],
            "expected": csv_cell(r["expected"]), "actual": csv_cell(r["actual"]),
            "tolerance": csv_cell(r["tolerance"]), "hard": bool(r["hard"]), "pass": bool(r["pass"]),
            "note": r["note"],
        })
    return rows


REFERENCE_FIELDS = ["check_id", "category", "quantity", "expected", "actual", "tolerance", "hard", "pass", "note"]


def build_holiday_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    wc = results["holiday_excluded_descriptive"]["weekday_changes_2010_2014"]
    for d in range(1, 8):
        e = wc[str(d)]
        rows.append({
            "weekday": e["weekday"], "dow": int(e["dow"]),
            "n_dates_2010_excl": int(e["n_dates_2010_excl"]), "n_dates_2014_excl": int(e["n_dates_2014_excl"]),
            "mean_2010_excl": e["mean_2010_excl"], "mean_2014_excl": e["mean_2014_excl"],
            "pct_change_excl": e["pct_change_excl"],
        })
    return rows


HOLIDAY_FIELDS = ["weekday", "dow", "n_dates_2010_excl", "n_dates_2014_excl", "mean_2010_excl", "mean_2014_excl", "pct_change_excl"]


def build_gap_rows(results: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    rows = results["yearly_gap_table_1994_2014"]
    if not rows:
        raise ValueError("yearly gap table empty")
    fields = list(rows[0].keys())
    for row in rows:
        if list(row.keys()) != fields:
            raise ValueError("yearly gap table rows have inconsistent keys")
    return rows, fields


def validate_results_json(path: Path) -> dict[str, Any]:
    obj = json_load_strict(path)
    missing = [k for k in REQUIRED_RESULTS_KEYS if k not in obj]
    if missing:
        raise ValueError(f"results.json missing required keys: {missing}")
    fp = obj["sample_fingerprint"]
    fp_ok = isinstance(fp, str) and len(fp) == 64 and all(c in "0123456789abcdef" for c in fp)
    if not fp_ok:
        raise ValueError(f"invalid sample_fingerprint: {fp!r}")
    final = obj["verdict"]["final_verdict"]
    if not isinstance(final, str) or not final:
        raise ValueError("verdict.final_verdict missing")
    n_ref = len(obj["reference_checks"])
    return {
        "json_roundtrip_valid": True,
        "required_keys_present": True,
        "required_keys_count": len(REQUIRED_RESULTS_KEYS),
        "non_finite_float_count": 0,
        "sample_fingerprint_valid_hex64": fp_ok,
        "reference_check_rows": n_ref,
        "final_verdict": final,
        "results_json_bytes": path.stat().st_size,
        "top_keys": list(obj.keys()),
    }


def write_all_outputs(results_dir: Path, results: dict[str, Any], verdict_text: str) -> dict[str, Any]:
    """Write CSVs, verdict.txt, holiday table, then results.json (updated with output metadata)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    gap_rows, gap_fields = build_gap_rows(results)
    weekday_rows = build_weekday_rows(results)
    bootstrap_rows = build_bootstrap_rows(results)
    reference_rows = build_reference_rows(results)
    holiday_rows = build_holiday_rows(results)

    n_gap = write_csv(results_dir / "gap_series_1994_2014.csv", gap_rows, gap_fields)
    n_weekday = write_csv(results_dir / "weekday_changes_2010_2014.csv", weekday_rows, WEEKDAY_FIELDS)
    n_boot = write_csv(results_dir / "bootstrap_stats.csv", bootstrap_rows, BOOTSTRAP_FIELDS)
    n_ref = write_csv(results_dir / "reference_checks.csv", reference_rows, REFERENCE_FIELDS)
    n_hol = write_csv(results_dir / "holiday_excluded_weekday_changes.csv", holiday_rows, HOLIDAY_FIELDS)

    verdict_path = results_dir / "verdict.txt"
    verdict_path.write_text(verdict_text if verdict_text.endswith("\n") else verdict_text + "\n", encoding="utf-8")

    output_files: dict[str, Any] = {}
    specs = [
        ("gap_series_csv", "gap_series_1994_2014.csv", n_gap, gap_rows),
        ("weekday_changes_csv", "weekday_changes_2010_2014.csv", n_weekday, weekday_rows),
        ("bootstrap_stats_csv", "bootstrap_stats.csv", n_boot, bootstrap_rows),
        ("reference_checks_csv", "reference_checks.csv", n_ref, reference_rows),
        ("holiday_excluded_csv", "holiday_excluded_weekday_changes.csv", n_hol, holiday_rows),
    ]
    for key, name, nrows, rows in specs:
        rel = f"results/{name}"
        p = results_dir / name
        output_files[key] = {"path": rel, "rows": int(nrows), "bytes": int(p.stat().st_size),
                             "fieldnames": list(rows[0].keys()) if rows else []}
    vrel = "results/verdict.txt"
    output_files["verdict_txt"] = {"path": vrel, "rows": len(verdict_text.splitlines()),
                                   "bytes": int(verdict_path.stat().st_size)}
    # results.json cannot contain its own byte size without a self-referential fixed point;
    # its size is recorded on disk / in checks, not inside output_files.
    output_files["results_json"] = {"path": "results/results.json"}
    results["output_files"] = output_files

    rpath = results_dir / "results.json"
    write_json(rpath, results)
    validation = validate_results_json(rpath)
    validation["results_json_bytes"] = int(rpath.stat().st_size)
    logger.info(f"outputs written: gap={n_gap}, weekday={n_weekday}, bootstrap={n_boot}, reference={n_ref}, holiday={n_hol}")
    logger.info(f"results.json validation: {validation}")
    return {"output_files": output_files, "validation": validation,
            "row_counts": {"gap": n_gap, "weekday": n_weekday, "bootstrap": n_boot, "reference": n_ref, "holiday": n_hol}}
