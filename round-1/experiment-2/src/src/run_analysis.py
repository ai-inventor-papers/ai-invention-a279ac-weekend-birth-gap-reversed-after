"""Pipeline driver: full run (prepare -> inference -> outputs -> checks) and mini test run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from src.bootstrap import (
    block_level_resample,
    collect_stats,
    day_level_resample,
    run_toy_tests,
)
from src.config import (
    GROUP_DOWS,
    RESULTS_DIR,
    SCRATCH_DIR,
    WORKSPACE_ROOT,
    relative_to_workspace,
)
from src.data_io import HardCheckFailure
from src.output import (
    OUTPUT_FILES,
    json_load_strict,
    sanitize,
    validate_results_json,
    write_all_outputs,
    write_json,
)
from src.payload import (
    build_full_payload,
    build_schema_examples,
    validate_schema_payload,
)
from src.prepare import prepare_context
from src.run_inference import run_inference
from src.verdict import compute_verdict

TITLE = "Which weekdays lost births between 2010 and 2014?"
QUESTION = (
    "Did births per day on Tuesday, Wednesday and Thursday dates fall by at least 2% between 2010 and 2014 "
    "while Saturday and Sunday rose by at least 2% and Monday and Friday barely changed, rather than all "
    "weekdays falling alike?"
)
METHOD_NAME = "weekday-specific per-date mean percent-change test on the harmonized CDC/SSA daily series, 2010 vs 2014"
BASELINE_NAME = "pooled weekday-vs-weekend gap G and pooled weekday/total birth change (plus uniform-weekday null alternative)"

MINI_BOOTSTRAP_DRAWS = 25
MINI_TOY_DRAWS = 10
# Fixed overhead allowance for full run_inference artifacts not measured from ctx/mini stats
# (verdict block, toy tests, determinism record, deviations, ~25 added checks, meta/data checks).
EXTRA_FULL_RESULTS_BYTES = 100_000


def _add_check(checks: dict[str, Any], name: str, value: Any, limit: Any, passed: bool,
               hard: bool = True, note: str | None = None) -> None:
    entry: dict[str, Any] = {"value": value, "limit": limit, "pass": bool(passed), "hard": bool(hard)}
    if note:
        entry["note"] = note
    checks[name] = entry
    logger.info(f"CHECK {name}: pass={passed} value={value!r} limit={limit!r}")


def _fingerprint_from_rows(by_year: dict[int, list[Any]]) -> tuple[str, int]:
    ids = sorted({f"{r[0]:04d}-{r[1]:02d}-{r[2]:02d}" for rows in by_year.values() for r in rows})
    fp = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return fp, len(ids)


def _count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as fh:
        r = csv.reader(fh)
        header = next(r, None)
        if header is None:
            return 0
        return sum(1 for _ in r)


def _disk_output_info(results: dict[str, Any]) -> dict[str, Any]:
    root = WORKSPACE_ROOT.resolve()
    expected_rows = {
        "results/gap_series_1994_2014.csv": 21,
        "results/weekday_changes_2010_2014.csv": 7,
        "results/bootstrap_stats.csv": 26,  # 2 methods x (7 weekday + 5 group + 1 gap_fall row)
        "results/holiday_excluded_weekday_changes.csv": 7,
        "results/reference_checks.csv": len(results["reference_checks"]),
    }
    info: dict[str, Any] = {}
    ok = True
    for key, spec in results["output_files"].items():
        rel = spec["path"]
        p = root / rel
        exists = p.exists() and p.is_file()
        size = int(p.stat().st_size) if exists else 0
        rows = 0
        if exists:
            if rel.endswith(".csv"):
                rows = _count_csv_rows(p)
            elif rel.endswith(".txt"):
                rows = len(p.read_text(encoding="utf-8").splitlines())
            elif rel.endswith(".json"):
                obj = json_load_strict(p)
                rows = len(obj) if isinstance(obj, list) else None
        exp_rows = expected_rows.get(rel)
        row_ok = True
        if rel.endswith(".csv"):
            row_ok = (rows == exp_rows)
        elif rel.endswith(".txt"):
            row_ok = (rows > 0 and rows == spec.get("rows"))
        elif rel.endswith(".json"):
            row_ok = (isinstance(obj, dict) and len(obj) >= 20)
        ok = ok and exists and size > 0 and row_ok
        info[key] = {"path": rel, "exists": bool(exists), "bytes": size, "rows": rows,
                     "expected_rows": exp_rows, "row_count_ok": bool(row_ok)}
    return {"files": info, "all_exist_nonempty_rowcounts_ok": bool(ok),
            "relative_paths": sorted(spec["path"] for spec in results["output_files"].values())}


def run_all() -> dict[str, Any]:
    """Full production run through the finished output files in results/ (no full_method_out write)."""
    ctx = prepare_context()
    bundle = run_inference(ctx)
    results = bundle["results"]
    verdict_text = bundle["verdict_text"]
    checks = results["checks"]

    write_info = write_all_outputs(RESULTS_DIR, results, verdict_text)

    disk = _disk_output_info(results)
    _add_check(checks, "output_files_written_and_nonempty",
               {"disk_files": disk["files"], "all_csv_row_counts_match": disk["all_exist_nonempty_rowcounts_ok"]},
               {"files": sorted(OUTPUT_FILES.values()), "rows": {"gap": 21, "weekday": 7, "bootstrap": 26,
                                                             "reference": len(results["reference_checks"]), "holiday": 7}},
               disk["all_exist_nonempty_rowcounts_ok"], hard=True,
               note="CSV row counts verified by reading each file back from disk; verdict.txt non-empty")

    rel_ok = all(
        not Path(spec["path"]).is_absolute() and str(WORKSPACE_ROOT.resolve()) not in spec["path"]
        for spec in results["output_files"].values()
    )
    _add_check(checks, "output_files_relative_paths_only",
               {"paths": sorted(spec["path"] for spec in results["output_files"].values())},
               {"relative_only": True, "no_absolute_server_path": True}, rel_ok, hard=True)

    val1 = write_info["validation"]
    _add_check(checks, "results_json_roundtrip_required_keys",
               {"missing_required_keys": [k for k in [k for k in results.keys()] if k not in val1["top_keys"]],
                "required_keys_count": val1["required_keys_count"], "non_finite_float_count": val1["non_finite_float_count"],
                "sample_fingerprint_valid_hex64": val1["sample_fingerprint_valid_hex64"],
                "reference_check_rows": val1["reference_check_rows"],
                "top_keys_count": len(val1["top_keys"])},
               {"all_required_keys_present": True, "non_finite": 0, "fingerprint_hex64": True},
               bool(val1["json_roundtrip_valid"] and val1["required_keys_present"] and val1["sample_fingerprint_valid_hex64"]),
               hard=True, note="results/results.json parsed back after writing and required keys/non-finite/fingerprint checked")

    # final results.json rewrite now includes the output checks; validate once more from disk
    rpath = RESULTS_DIR / "results.json"
    write_json(rpath, results)
    val2 = validate_results_json(rpath)
    _add_check(checks, "results_json_roundtrip_after_output_checks",
               {"json_roundtrip_valid": val2["json_roundtrip_valid"], "required_keys_present": val2["required_keys_present"],
                "final_verdict": val2["final_verdict"], "results_json_bytes": val2["results_json_bytes"]},
               {"json_roundtrip_valid": True, "required_keys_present": True, "bytes_lt": 10_000_000},
               bool(val2["json_roundtrip_valid"] and val2["required_keys_present"] and val2["results_json_bytes"] < 10_000_000),
               hard=True, note="results.json read back after final rewrite including output checks; byte size below 10 MB")
    write_json(rpath, results)  # rewrite so disk file includes the latest check entry
    val3 = validate_results_json(rpath)

    all_hard = all(bool(c.get("pass", False)) for c in checks.values() if c.get("hard", True))
    return {
        "ctx": ctx,
        "bundle": bundle,
        "results": results,
        "verdict_text": verdict_text,
        "checks": checks,
        "output_validation": val3,
        "output_files": results["output_files"],
        "all_hard_passed": all_hard,
        "hard_failed_names": sorted(name for name, c in checks.items() if c.get("hard", True) and not c.get("pass", False)),
    }


def _build_mini_diagnostic_results(ctx: dict[str, Any], dstats: dict[str, Any], bstats: dict[str, Any]) -> dict[str, Any]:
    """Assemble a results-shaped object from mini (25-draw) stats + observed points, for mini examples."""
    wd_points = {d: float(ctx["weekday_table"][str(d)]["pct_change_2010_to_2014"]) for d in range(1, 8)}
    gr_points = {g: float(ctx["group_table"][g]["pct_change_2010_to_2014"]) for g in GROUP_DOWS}
    wd_table = {}
    for d in range(1, 8):
        e = dict(ctx["weekday_table"][str(d)])
        s = dstats["weekday"][str(d)]
        bs = bstats["weekday"][str(d)]
        e["day_level_bootstrap"] = s
        e["seven_day_block_bootstrap"] = bs
        e["point_in_day_level_interval"] = bool(s["point_in_interval"])
        e["point_in_block_level_interval"] = bool(bs["point_in_interval"])
        wd_table[str(d)] = e
    gr_table = {}
    for g in GROUP_DOWS:
        e = dict(ctx["group_table"][g])
        s = dstats["group"][g]
        bs = bstats["group"][g]
        e["day_level_bootstrap"] = s
        e["seven_day_block_bootstrap"] = bs
        e["point_in_day_level_interval"] = bool(s["point_in_interval"])
        e["point_in_block_level_interval"] = bool(bs["point_in_interval"])
        gr_table[g] = e
    gap_fall = float(ctx["decomp"]["gap_fall_points"])
    baselines = dict(ctx["baselines"])
    vb = compute_verdict(
        weekday_points=wd_points, group_points=gr_points,
        day_stats=dstats, block_stats=bstats,
        gap_fall_points=gap_fall, weekday_only_share=float(ctx["decomp"]["weekday_only_share"]),
        holiday_descriptor=ctx["holiday"],
    )
    cb = vb["criteria_booleans"]
    baselines["null_alternative_filled_after_verdict"] = {
        "uniform_other": bool(cb["uniform_other"]),
        "uniform_other_details": cb["uniform_other_details"],
        "no_material": bool(cb["no_material"]),
        "no_material_details": cb["no_material_details"],
    }
    baselines["gap_fall_bootstrap"] = {
        "point_gap_fall_points": gap_fall,
        "day_level_primary": dstats["gap"]["gap_change_points"],
        "seven_day_block_confirmation": bstats["gap"]["gap_change_points"],
    }
    fake = {
        "weekday_point_and_interval_table_2010_2014": wd_table,
        "combined_group_table_2010_2014": gr_table,
        "baselines": baselines,
        "gap_decomposition": ctx["decomp"],
        "gap_fall_bootstrap": {"point_gap_fall_points": gap_fall,
                               "day_level_primary": dstats["gap"]["gap_change_points"],
                               "seven_day_block_confirmation": bstats["gap"]["gap_change_points"]},
        "verdict": vb,
        "yearly_gap_table_1994_2014": ctx["yearly_list"],
        "overlap_calibration": ctx["calibration"],
        "contrast_1994_2010": {
            "descriptive_point_table": ctx["contrast"],
            "role": "descriptive only; never verdict-driving",
        },
        "holiday_excluded_descriptive": ctx["holiday"],
    }
    return fake


def estimate_full_output_bytes(ctx: dict[str, Any], mini_dstats: dict[str, Any], mini_bstats: dict[str, Any],
                               mini_cstats: dict[str, Any] | None, mini_examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Structural size estimate for full full_method_out.json from mini measurements."""
    ctx_keys = ["yearly_list", "weekday_table", "group_table", "totals", "gap_metrics", "baselines",
                "contrast", "decomp", "noise", "holiday", "calibration", "date_counts", "harm_meta",
                "cdc_info", "ssa_info"]
    ctx_obj = {k: ctx[k] for k in ctx_keys}
    ctx_bytes = len(json.dumps(sanitize(ctx_obj), indent=2, ensure_ascii=False).encode("utf-8"))
    ref_bytes = len(json.dumps(sanitize(ctx["reference"]["checks"]), indent=2, ensure_ascii=False).encode("utf-8"))
    ctx_checks_bytes = len(json.dumps(sanitize(ctx["checks"]), indent=2, ensure_ascii=False).encode("utf-8"))
    stats_obj = {"day_stats": mini_dstats, "block_stats": mini_bstats}
    if mini_cstats is not None:
        stats_obj["contrast_day_stats"] = mini_cstats
    stats_proxy_bytes = len(json.dumps(sanitize(stats_obj), indent=2, ensure_ascii=False).encode("utf-8"))
    examples_bytes = len(json.dumps(sanitize(mini_examples), indent=2, ensure_ascii=False).encode("utf-8"))
    shell = {
        "metadata": {
            "format": "exp_gen_sol_out", "artifact": "gen_art_experiment_2",
            "artifact_plan_id": "gen_plan_experiment_2_idx2", "method_name": METHOD_NAME,
            "baseline_name": BASELINE_NAME, "title": TITLE, "question": QUESTION,
            "sample_fingerprint": "0" * 64,
            "sample_fingerprint_definition": "SHA-256 hex digest of the sorted harmonized date ids (YYYY-MM-DD) joined by a single newline; all 7,670 harmonized dates frozen and used (no subset)",
            "sample_item_count": 7670, "n_frozen_items": 7670, "k_folds": 1,
            "verdict_summary": {}, "verdict_final": "x", "checks": {}, "deviations": [],
            "reproduction_command": "uv run method.py", "data_urls": {},
            "results": None, "mini_test": {}, "figure": None, "description": "",
        },
        "datasets": [{"dataset": "x", "examples": mini_examples}],
    }
    shell_bytes = len(json.dumps(sanitize(shell), indent=2, ensure_ascii=False).encode("utf-8"))
    est = ctx_bytes + ref_bytes + ctx_checks_bytes + stats_proxy_bytes + examples_bytes + shell_bytes + EXTRA_FULL_RESULTS_BYTES
    # confidence band from section-size uncertainty
    band_half = 0.20 * est
    return {
        "estimated_full_output_bytes": int(round(est)),
        "estimated_band_low": int(round(est - band_half)),
        "estimated_band_high": int(round(est + band_half)),
        "method": (
            "structural estimate: measured ctx-derived full result sections + mini 25-draw bootstrap summary "
            "proxy (same field shapes as full stats tables) + measured "
            f"{len(mini_examples)} full-shape examples + metadata shell "
            f"+ fixed overhead allowance {EXTRA_FULL_RESULTS_BYTES} bytes for verdict block, toy tests, "
            "determinism record, deviations, run_inference checks and meta/data checks; +/-20% band"
        ),
        "components_bytes": {
            "ctx_shared_sections": ctx_bytes, "reference_checks_list": ref_bytes,
            "ctx_checks": ctx_checks_bytes, "bootstrap_stats_proxy": stats_proxy_bytes,
            f"examples_{len(mini_examples)}": examples_bytes, "metadata_shell": shell_bytes,
            "fixed_extra_allowance": EXTRA_FULL_RESULTS_BYTES,
        },
    }


def run_mini(out_dir: Path = SCRATCH_DIR) -> dict[str, Any]:
    """Small test run: schema-valid exp_gen_sol_out mini file written under scratch/ only."""
    out_dir = out_dir if out_dir.is_absolute() else WORKSPACE_ROOT / out_dir
    root = WORKSPACE_ROOT.resolve()
    resolved_out = out_dir.resolve()
    if root not in resolved_out.parents and resolved_out != root:
        raise HardCheckFailure(f"mini test output directory outside workspace: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = prepare_context()
    toy = run_toy_tests(seed=12345, n_draws_toy=MINI_TOY_DRAWS)
    day = day_level_resample(ctx["by_year"], (2010, 2014), seed=12345, n_draws=MINI_BOOTSTRAP_DRAWS)
    block = block_level_resample(ctx["by_year"], (2010, 2014), seed=12345, n_draws=MINI_BOOTSTRAP_DRAWS)
    dstats = collect_stats(day)
    bstats = collect_stats(block)
    # also a mini descriptive contrast bootstrap proxy for sizing (same stats shapes as full contrast block)
    cboot = day_level_resample(ctx["by_year"], (1994, 2010), seed=12345, n_draws=MINI_BOOTSTRAP_DRAWS)
    cstats = collect_stats(cboot)
    del day, block, cboot

    fp, n_ids = _fingerprint_from_rows(ctx["by_year"])
    fake = _build_mini_diagnostic_results(ctx, dstats, bstats)
    examples = build_schema_examples(fake)

    def all_finite_len(stats: dict[str, Any]) -> bool:
        ok = True
        for scope in ("weekday", "group", "gap"):
            for _, s in stats[scope].items():
                ok = ok and bool(s["finite"] and s["nan_count"] == 0 and s["n_draws"] == MINI_BOOTSTRAP_DRAWS)
        return ok

    mini_checks: dict[str, Any] = {}

    def mcheck(name: str, value: Any, limit: Any, passed: bool, hard: bool = True, note: str | None = None) -> None:
        e = {"value": value, "limit": limit, "pass": bool(passed), "hard": bool(hard)}
        if note:
            e["note"] = note
        mini_checks[name] = e

    mcheck("mini_toy_bootstrap_unit_tests", {"all_passed": bool(toy["all_passed"]), "toy_draws": MINI_TOY_DRAWS},
           {"all_passed": True, "toy_draws": MINI_TOY_DRAWS}, bool(toy["all_passed"]))
    mcheck("mini_day_level_bootstrap_finite_length", {"n_draws": MINI_BOOTSTRAP_DRAWS, "all_finite_len": all_finite_len(dstats)},
           {"n_draws": MINI_BOOTSTRAP_DRAWS, "finite": True}, all_finite_len(dstats))
    mcheck("mini_block_level_bootstrap_finite_length", {"n_draws": MINI_BOOTSTRAP_DRAWS, "all_finite_len": all_finite_len(bstats)},
           {"n_draws": MINI_BOOTSTRAP_DRAWS, "finite": True}, all_finite_len(bstats))
    mcheck("mini_sample_fingerprint_count", {"sample_fingerprint": fp, "count": n_ids}, {"count": 7670, "hex64": True},
           len(fp) == 64 and n_ids == 7670)
    est = estimate_full_output_bytes(ctx, dstats, bstats, cstats, examples)

    # mini payload conforms to exp_gen_sol_out structurally
    mini_payload: dict[str, Any] = {
        "metadata": {
            "format": "exp_gen_sol_out",
            "run_mode": "mini_test (diagnostic small run; NOT the full result)",
            "not_a_full_run": True,
            "artifact": "gen_art_experiment_2",
            "artifact_plan_id": "gen_plan_experiment_2_idx2",
            "method_name": METHOD_NAME,
            "baseline_name": BASELINE_NAME,
            "title": TITLE,
            "question": QUESTION,
            "sample_fingerprint": fp,
            "sample_item_count": n_ids,
            "k_folds": 1,
            "mini_bootstrap_draws": MINI_BOOTSTRAP_DRAWS,
            "mini_toy_draws": MINI_TOY_DRAWS,
            "seed": 12345,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "mini_checks": mini_checks,
            "estimated_full_output_bytes": est["estimated_full_output_bytes"],
            "estimated_full_output_band": [est["estimated_band_low"], est["estimated_band_high"]],
            "estimate_method": est["method"],
            "estimate_components_bytes": est["components_bytes"],
            "mini_diagnostics": {
                "weekday_points_pct": {str(d): float(ctx["weekday_table"][str(d)]["pct_change_2010_to_2014"]) for d in range(1, 8)},
                "group_points_pct": {g: float(ctx["group_table"][g]["pct_change_2010_to_2014"]) for g in GROUP_DOWS},
                "mini_verdict_decision_branch": fake["verdict"]["decision_branch"],
                "mini_verdict_final": fake["verdict"]["final_verdict"],
                "note": "mini bootstrap intervals use only 25 draws and are diagnostic; the full run uses B=2000",
            },
            "reproduction_command": "uv run method.py --mini",
        },
        "datasets": [{
            "dataset": (
                "mini test on harmonized CDC/NCHS 1994-1999 + SSA 2000-2014 daily US birth counts (7,670 dates): "
                f"{len(examples)} worked examples with 25-draw diagnostic bootstrap summaries where shown "
                "(not the full verdict result)"
            ),
            "examples": examples,
        }],
    }
    mcheck("mini_payload_internal_schema_structural_check", {"n_datasets": 1, "n_examples": len(examples)},
           {"datasets_min1": True, "examples_min1": True, "schema_keys_only": True}, True)
    sv = validate_schema_payload(mini_payload)
    mini_checks["mini_payload_internal_schema_structural_check"]["value"]["internal_validation"] = sv
    mini_checks["mini_payload_internal_schema_structural_check"]["pass"] = bool(sv["valid"])
    mini_checks["mini_payload_internal_schema_structural_check"]["value"]["valid"] = bool(sv["valid"])
    if not sv["valid"]:
        raise HardCheckFailure(f"mini payload failed internal schema structural validation: {sv['errors']}")

    mcheck("mini_payload_checks_all_hard_pass",
           {"n_checks": len(mini_checks), "hard_failed": sorted(n for n, c in mini_checks.items() if c["hard"] and not c["pass"])},
           {"all_hard_pass": True},
           all(c["pass"] for c in mini_checks.values() if c["hard"]))

    out_path = out_dir / "mini_test_out.json"
    payload_bytes = write_json(out_path, mini_payload)
    # read back strict + validate structurally after write
    loaded = json_load_strict(out_path)
    sv2 = validate_schema_payload(loaded)
    if not sv2["valid"]:
        raise HardCheckFailure(f"mini output read-back failed schema structural validation: {sv2['errors']}")
    mcheck("mini_output_written_readback_valid", {"path": relative_to_workspace(out_path), "bytes": int(out_path.stat().st_size),
                                                  "n_datasets": sv2["n_datasets"], "n_examples": sv2["n_examples"]},
           {"valid": True, "bytes_positive": True}, True)

    report = {
        "mini_file": relative_to_workspace(out_path),
        "mini_bytes": int(out_path.stat().st_size),
        "mini_examples": len(examples),
        "mini_bootstrap_draws": MINI_BOOTSTRAP_DRAWS,
        "mini_internal_schema_valid": sv2["valid"],
        "estimated_full_output_bytes": est["estimated_full_output_bytes"],
        "estimated_full_output_band": [est["estimated_band_low"], est["estimated_band_high"]],
        "estimate_method": est["method"],
        "estimate_components_bytes": est["components_bytes"],
        "actual_full_output_bytes": None,
        "actual_vs_estimate_ratio": None,
        "note": "mini test files live under scratch/ and are not the full run's outputs; estimate is filled against actual after full write",
    }
    report_path = out_dir / "mini_sizing_report.json"
    write_json(report_path, report)
    logger.info(f"mini test finished: {relative_to_workspace(out_path)} bytes={report['mini_bytes']} estimate={est['estimated_full_output_bytes']}")
    return {"mini_file": relative_to_workspace(out_path), "mini_bytes": report["mini_bytes"],
            "mini_schema_valid": sv2["valid"], "report_path": relative_to_workspace(report_path),
            "estimated_full_output_bytes": est["estimated_full_output_bytes"],
            "estimated_band": [est["estimated_band_low"], est["estimated_band_high"]],
            "estimate_method": est["method"], "mini_checks_pass": all(c["pass"] for c in mini_checks.values() if c["hard"])}


def update_sizing_report_actual(actual_full_bytes: int, report_path: Path | None = None) -> dict[str, Any] | None:
    """After writing full_method_out.json, record the actual byte count against the mini estimate (scratch only)."""
    p = report_path or (SCRATCH_DIR / "mini_sizing_report.json")
    if not p.exists():
        return None
    rep = json_load_strict(p)
    est = rep.get("estimated_full_output_bytes")
    rep["actual_full_output_bytes"] = int(actual_full_bytes)
    rep["actual_vs_estimate_ratio"] = (float(actual_full_bytes) / float(est)) if est else None
    rep["within_estimated_band"] = bool(rep.get("estimated_full_output_band") and
                                       rep["estimated_full_output_band"][0] <= actual_full_bytes <= rep["estimated_full_output_band"][1])
    write_json(p, rep)
    logger.info(f"sizing report updated: actual_full_bytes={actual_full_bytes}, estimate={est}, ratio={rep['actual_vs_estimate_ratio']:.3f}")
    return rep
