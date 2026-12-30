#!/usr/bin/env python3
"""Production-ready method for gen_art_experiment_2.

Full run: `uv run method.py` -> results/*, logs/run.log, and the complete exp_gen_sol_out
payload written once to full_method_out.json.
Mini test: `uv run method.py --mini` -> schema-shaped test file under scratch/ only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import LOGS_DIR, RESULTS_DIR, SCRATCH_DIR, WORKSPACE_ROOT, relative_to_workspace
from src.data_io import HardCheckFailure
from src.output import json_load_strict, sanitize, validate_results_json, write_json
from src.payload import build_full_payload, validate_schema_payload
from src.run_analysis import run_all, run_mini, update_sizing_report_actual

FULL_OUT_PATH = WORKSPACE_ROOT / "full_method_out.json"
DESCRIPTION_PATH = WORKSPACE_ROOT / "src" / "metadata_description.txt"
LOGFILE = LOGS_DIR / "run.log"


def configure_logging(mini: bool) -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO",
               format="{time:HH:mm:ss}|{level:<7}|{message}", enqueue=False, backtrace=False)
    if not mini:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        logger.add(str(LOGFILE), level="DEBUG", rotation="30 MB", retention=5,
                   format="{time:YYYY-MM-DD HH:mm:ss}|{level:<7}|{message}", enqueue=False, backtrace=False)


def read_optional_description() -> str | None:
    if DESCRIPTION_PATH.exists():
        txt = DESCRIPTION_PATH.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


def read_mini_info() -> dict[str, Any] | None:
    p = SCRATCH_DIR / "mini_sizing_report.json"
    if not p.exists():
        return None
    rep = json_load_strict(p)
    return {
        "run_command": "uv run method.py --mini",
        "mini_file": rep.get("mini_file"),
        "mini_bytes": rep.get("mini_bytes"),
        "mini_bootstrap_draws": rep.get("mini_bootstrap_draws"),
        "mini_examples": rep.get("mini_examples"),
        "mini_internal_schema_valid": rep.get("mini_internal_schema_valid"),
        "estimated_full_output_bytes": rep.get("estimated_full_output_bytes"),
        "estimated_full_output_band": rep.get("estimated_full_output_band"),
        "estimate_method": rep.get("estimate_method"),
        "note": "the mini file was a diagnostic 25-draw test under scratch/, not the full run; estimate checked against actual after full write",
    }


def read_figure_info() -> dict[str, Any] | None:
    png = RESULTS_DIR / "fig_weekday_changes.png"
    pdf = RESULTS_DIR / "fig_weekday_changes.pdf"
    spec = RESULTS_DIR / "fig_weekday_changes_spec.json"
    if not png.exists():
        return None
    info: dict[str, Any] = {
        "figure_id": "fig_weekday_changes",
        "title": "Percent change in mean births per weekday date, 2010 to 2014, with day-level and seven-day-block bootstrap 95% intervals",
        "png_path": relative_to_workspace(png),
        "png_bytes": int(png.stat().st_size),
        "spec_path": relative_to_workspace(spec) if spec.exists() else None,
        "pdf_path": relative_to_workspace(pdf) if pdf.exists() else None,
        "pdf_bytes": int(pdf.stat().st_size) if pdf.exists() else None,
        "rendered_by": "hand-written matplotlib in the aii-fig-gen charts house style (chart_style.apply_house_style, chart_common.save_figure); symmetric chart_gen forest/bar error bars cannot carry asymmetric percentile intervals",
        "data_tables": ["results/weekday_changes_2010_2014.csv", "results/results.json"],
        "role": "data figure of method outputs; informational, not a verdict gate",
    }
    return info


def _record_check(checks: dict[str, Any], name: str, value: Any, limit: Any, passed: bool,
                  hard: bool = True, note: str | None = None) -> None:
    e: dict[str, Any] = {"value": value, "limit": limit, "pass": bool(passed), "hard": bool(hard)}
    if note:
        e["note"] = note
    checks[name] = e
    logger.info(f"CHECK {name}: pass={passed} value={value!r} limit={limit!r}")


def run_full() -> int:
    configure_logging(mini=False)
    logger.info(f"workspace root (relative): {relative_to_workspace(WORKSPACE_ROOT)}")
    logger.info("starting full run: prepare -> inference -> outputs -> payload")

    bundle = run_all()
    results = bundle["results"]
    checks = results["checks"]
    verdict_text = bundle["verdict_text"]

    description = read_optional_description()
    mini_info = read_mini_info()
    figure_info = read_figure_info()

    if figure_info is not None:
        _record_check(checks, "figure_artifacts_exist_informational",
                      {"figure_id": figure_info["figure_id"], "png_path": figure_info["png_path"],
                       "png_bytes": figure_info["png_bytes"], "spec_path": figure_info["spec_path"],
                       "pdf_path": figure_info["pdf_path"]},
                      {"png_bytes_gt_0": True, "spec_json_present": True}, True, hard=False,
                      note="figure rendered after core results; data figure informational only, not verdict-driving")

    payload = build_full_payload(results, description=description, mini_info=mini_info, figure_info=figure_info)
    sv = validate_schema_payload(payload)
    _record_check(checks, "output_payload_schema_exp_gen_sol_out_structural_valid",
                  {"valid": bool(sv["valid"]), "error_count": int(sv["error_count"]), "errors": sv["errors"],
                   "n_datasets": int(sv["n_datasets"]), "n_examples": int(sv["n_examples"]),
                   "top_keys": sv["top_keys"]},
                  {"valid": True, "datasets_min1": True, "examples_min1": True,
                   "examples_target_min": 50, "example_keys_metadata_or_predict_only": True},
                  bool(sv["valid"]) and int(sv["n_examples"]) >= 50, hard=True,
                  note="internal structural validation mirroring exp_gen_sol_out schema; external schema validator run separately")
    if not sv["valid"]:
        raise HardCheckFailure(f"full payload failed internal exp_gen_sol_out structural validation: {sv['errors']}")
    sv_after_check = validate_schema_payload(payload)
    if not sv_after_check["valid"]:
        raise HardCheckFailure(f"full payload failed validation after recording schema check: {sv_after_check['errors']}")

    # results.json final rewrite includes the payload schema check
    rpath = RESULTS_DIR / "results.json"
    write_json(rpath, results)
    val = validate_results_json(rpath)
    if not val["json_roundtrip_valid"]:
        raise HardCheckFailure("results.json failed round-trip validation after adding payload schema check")
    logger.info(f"results.json final bytes={rpath.stat().st_size}, validation={val}")

    data = sanitize(payload)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    FULL_OUT_PATH.write_text(text, encoding="utf-8")  # complete output written once to the single allowed path
    actual_bytes = len(raw)
    logger.info(f"full_method_out.json written once: {relative_to_workspace(FULL_OUT_PATH)} bytes={actual_bytes}")

    # read back strictly + structural check after write
    loaded = json_load_strict(FULL_OUT_PATH)
    sv_written = validate_schema_payload(loaded)
    readback_ok = bool(sv_written["valid"] and loaded.get("metadata", {}).get("sample_fingerprint") == results["sample_fingerprint"])
    logger.info(f"full_method_out readback: schema_valid={sv_written['valid']} readback_ok={readback_ok} bytes={FULL_OUT_PATH.stat().st_size}")
    if not sv_written["valid"] or not readback_ok:
        raise HardCheckFailure(f"full_method_out.json readback validation failed: {sv_written['errors']}")

    update_sizing_report_actual(actual_bytes)

    all_hard = all(bool(c.get("pass", False)) for c in checks.values() if c.get("hard", True))
    hard_failed = sorted(n for n, c in checks.items() if c.get("hard", True) and not c.get("pass", False))
    n_checks = len(checks)
    n_hard = sum(1 for c in checks.values() if c.get("hard", True))

    # concise mechanical summary table on stdout
    vb = results["verdict"]
    print("=== gen_art_experiment_2 full run summary ===")
    print(f"verdict: branch=({vb['decision_branch']}) final={vb['final_verdict']}")
    print("weekday point pct change 2010->2014 with 95% intervals (day-level | seven-day-block):")
    for d in range(1, 8):
        e = results["weekday_point_and_interval_table_2010_2014"][str(d)]
        dl = e["day_level_bootstrap"]
        bl = e["seven_day_block_bootstrap"]
        print(f"  {e['weekday']:<9} n0={e['n_dates_2010']:>2} n1={e['n_dates_2014']:>2} "
              f"point={e['pct_change_2010_to_2014']:+.4f}% "
              f"day95CI=[{dl['ci_low_95']:+.4f},{dl['ci_high_95']:+.4f}] "
              f"blockCI=[{bl['ci_low_95']:+.4f},{bl['ci_high_95']:+.4f}]")
    print("combined groups:")
    for g in ("TTh", "WTh", "weekend", "MonFri", "weekday"):
        e = results["combined_group_table_2010_2014"][g]
        dl = e["day_level_bootstrap"]
        bl = e["seven_day_block_bootstrap"]
        print(f"  {g:<8} point={e['pct_change_2010_to_2014']:+.4f}% "
              f"day95CI=[{dl['ci_low_95']:+.4f},{dl['ci_high_95']:+.4f}] "
              f"block95CI=[{bl['ci_low_95']:+.4f},{bl['ci_high_95']:+.4f}]")
    b = results["baselines"]
    gfb = results["gap_fall_bootstrap"]
    decomp = results["gap_decomposition"]
    print(f"baseline pooled weekday change={b['pooled_weekday_per_date_change_pct']:+.4f}% "
          f"total births change={b['total_birth_change_pct']:+.4f}%")
    print(f"baseline gap G 2010={b['pooled_weekday_vs_weekend_gap_G_pct']['2010']:.4f}% "
          f"2014={b['pooled_weekday_vs_weekend_gap_G_pct']['2014']:.4f}% "
          f"fall={gfb['point_gap_fall_points']:.4f} pt "
          f"day95CI=[{gfb['day_level_primary']['ci_low_95']:+.4f},{gfb['day_level_primary']['ci_high_95']:+.4f}] "
          f"block95CI=[{gfb['seven_day_block_confirmation']['ci_low_95']:+.4f},{gfb['seven_day_block_confirmation']['ci_high_95']:+.4f}]")
    print(f"decomposition weekday_only_share={decomp['weekday_only_share']:.4f} "
          f"weekend_only_share={decomp['weekend_only_share']:.4f}")
    print(f"criteria: shape_expected={vb['criteria_booleans']['shape_expected']} "
          f"ci_day={vb['criteria_booleans']['ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0']} "
          f"ci_block={vb['criteria_booleans']['ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0']} "
          f"strict_band_guard={vb['criteria_booleans']['strict_band_guard']} "
          f"uniform_other={vb['criteria_booleans']['uniform_other']} no_material={vb['criteria_booleans']['no_material']}")
    print(f"checks: total={n_checks} hard={n_hard} hard_failed={len(hard_failed)} all_hard_passed={all_hard}")
    print(f"full_method_out.json: {relative_to_workspace(FULL_OUT_PATH)} bytes={actual_bytes}")
    print(f"results/results.json bytes={rpath.stat().st_size}")
    print(f"reproduction: uv run method.py")

    if not all_hard:
        logger.error(f"hard checks failed: {hard_failed}")
        print(f"FAILED_HARD_CHECKS: {hard_failed}")
        return 1
    return 0


def run_mini_mode() -> int:
    configure_logging(mini=True)
    logger.info("starting mini test run (writes scratch/mini_test_out.json and scratch/mini_sizing_report.json only)")
    info = run_mini(SCRATCH_DIR)
    print("=== gen_art_experiment_2 mini test summary ===")
    print(f"mini_file: {info['mini_file']} bytes={info['mini_bytes']}")
    print(f"mini_schema_valid={info['mini_schema_valid']}")
    print(f"estimated_full_output_bytes={info['estimated_full_output_bytes']} band={info['estimated_band']}")
    print(f"mini_hard_checks_pass={info['mini_checks_pass']}")
    print("reproduction: uv run method.py --mini")
    return 0 if (info["mini_schema_valid"] and info["mini_checks_pass"]) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gen_art_experiment_2 method runner (full or mini test)")
    parser.add_argument("--mini", action="store_true", help="run small mini test writing only scratch/mini_test_out.json")
    args = parser.parse_args(argv)
    if args.mini:
        return run_mini_mode()
    return run_full()


if __name__ == "__main__":
    raise SystemExit(main())
