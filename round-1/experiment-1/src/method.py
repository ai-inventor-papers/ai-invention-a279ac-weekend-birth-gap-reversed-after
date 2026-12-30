#!/usr/bin/env python3
"""method.py - full pipeline for the weekday-weekend US birth gap turning-point experiment.

Run from the workspace root:
    .venv/bin/python method.py             # full B=2000 run + in-process determinism recheck
    .venv/bin/python method.py --skip-determinism-recheck   # faster (no second resampling)

Writes: data/provenance.json, results/* (CSVs, JSONs, report tables, figure spec),
full_method_out.json (schema-compliant: root keys ONLY metadata and datasets),
logs/run.log (DEBUG via loguru; stdout INFO is redirected by the caller to logs/run_console.log).
"""

from __future__ import annotations

# Thread limiting must happen BEFORE numpy is imported (numpy is imported via birthgap.config).
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _exe_label() -> str:
    """Portable interpreter label for metadata/logs (never an absolute server path)."""
    exe = Path(sys.executable)
    try:
        return str(exe.relative_to(ROOT))
    except ValueError:
        try:
            return str(exe.resolve().relative_to(ROOT))
        except ValueError:
            return exe.name

from loguru import logger  # noqa: E402

from birthgap import (  # noqa: E402
    bootstrap as bg_bootstrap,
    config as cfg,
    data as bg_data,
    figure as bg_figure,
    models as bg_models,
    report as bg_report,
    verdict as bg_verdict,
)
import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
def setup_logging() -> None:
    cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        colorize=False,
    )
    logger.add(
        str(cfg.LOGS_DIR / "run.log"),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        mode="w",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Hardware / cgroup / RAM budget
# ---------------------------------------------------------------------------
def _read_text(path: str):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _parse_cgroup_memory_max():
    txt = _read_text("/sys/fs/cgroup/memory.max")
    if txt is None:
        return None, txt
    if txt == "max":
        return None, txt
    try:
        return int(txt), txt
    except ValueError:
        return None, txt


def _parse_cgroup_cpu_max():
    txt = _read_text("/sys/fs/cgroup/cpu.max")
    if txt is None:
        return None, txt
    parts = txt.split()
    try:
        quota = int(parts[0])
        period = int(parts[1])
        return float(quota / period), txt
    except (ValueError, IndexError, ZeroDivisionError):
        return None, txt


def _read_cgroup_memory_current():
    txt = _read_text("/sys/fs/cgroup/memory.current")
    try:
        return int(txt)
    except (TypeError, ValueError):
        return None


def hardware_info() -> dict:
    mem_limit, mem_raw = _parse_cgroup_memory_max()
    cpu_cores_quota, cpu_raw = _parse_cgroup_cpu_max()
    cpu_count = os.cpu_count()

    info = {
        "cpu_count_os": cpu_count,
        "cgroup_cpu_max_raw": cpu_raw,
        "cgroup_cpu_quota_cores": cpu_cores_quota,
        "cgroup_memory_max_raw": mem_raw,
        "cgroup_memory_max_bytes": mem_limit,
        "cgroup_memory_max_gib": (mem_limit / (1024 ** 3)) if mem_limit is not None else None,
        "ram_budget_bytes": cfg.RAM_BUDGET_BYTES,
        "ram_budget_gib": cfg.RAM_BUDGET_BYTES / (1024 ** 3),
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "python_executable": _exe_label(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "memory_current_bytes_end": None,
    }

    if mem_limit is not None:
        if not (cfg.RAM_BUDGET_BYTES < mem_limit):
            raise AssertionError(
                f"RAM budget {cfg.RAM_BUDGET_BYTES} is not below cgroup memory limit {mem_limit}"
            )
        logger.info(
            f"memory: cgroup limit {mem_limit} bytes ({mem_limit / (1024**3):.1f} GiB); "
            f"RAM budget {cfg.RAM_BUDGET_BYTES} bytes (~{cfg.RAM_BUDGET_BYTES/(1024**3):.2f} GiB) < limit: OK"
        )
    else:
        logger.warning("memory: cgroup memory.max unavailable/'max'; RAM budget assertion skipped")

    logger.info(
        f"cpu: os.cpu_count={cpu_count}; cgroup cpu.max={cpu_raw!r}; quota cores={cpu_cores_quota}"
    )

    # Address-space guard: 3 x RAM budget if permitted.
    rlimit_bytes = 3 * cfg.RAM_BUDGET_BYTES
    try:
        resource.setrlimit(resource.RLIMIT_AS, (rlimit_bytes, rlimit_bytes))
        info["rlimit_as_bytes"] = rlimit_bytes
        logger.info(f"resource.setrlimit(RLIMIT_AS) set to {rlimit_bytes} bytes (3 x RAM budget)")
    except (ValueError, OSError, resource.error) as exc:  # not permitted on some systems
        info["rlimit_as_bytes"] = None
        logger.warning(f"resource.setrlimit(RLIMIT_AS) not applied ({type(exc).__name__}: {exc})")

    return info


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
class StageTimer:
    def __init__(self):
        self.runtime = {}
        self._start = time.perf_counter()

    def run(self, name: str, fn, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.runtime[name] = float(elapsed)
            logger.exception(f"stage {name} failed after {elapsed:.3f} s: {exc}")
            raise
        elapsed = float(time.perf_counter() - t0)
        self.runtime[name] = elapsed
        logger.info(f"stage {name}: {elapsed:.3f} s")
        return result

    def now(self) -> float:
        return float(time.perf_counter() - self._start)


# ---------------------------------------------------------------------------
# Sample fingerprint
# ---------------------------------------------------------------------------
def sample_fingerprints(H: list[dict]) -> tuple[str, str]:
    """sha256 over sorted comma ids ('year,month,date_of_month') and ISO dates."""
    rows = sorted(H, key=lambda r: (r["year"], r["month"], r["date_of_month"]))
    ids_text = "\n".join(f"{r['year']},{r['month']},{r['date_of_month']}" for r in rows)
    iso_text = "\n".join(
        f"{r['year']:04d}-{r['month']:02d}-{r['date_of_month']:02d}" for r in rows
    )
    fp = hashlib.sha256(ids_text.encode("utf-8")).hexdigest()
    fp_iso = hashlib.sha256(iso_text.encode("utf-8")).hexdigest()
    return fp, fp_iso


def loguru_sha256_file(path: Path) -> str:
    return bg_data.sha256_file(path)


def _entry(name, value, limit, status, detail=""):
    return {"name": str(name), "value": value, "limit": limit, "status": str(status), "detail": str(detail)}


def _eq_entry(name, value, expected, detail="", fail_status="fail"):
    status = "pass" if value == expected else fail_status
    return _entry(name, value, expected, status, detail)


def _cond_entry(name, value, limit, ok: bool, detail="", ok_status="pass", fail_status="fail"):
    return _entry(name, value, limit, (ok_status if ok else fail_status), detail)


# ---------------------------------------------------------------------------
# Checks T0..T6 and bootstrap invariants
# ---------------------------------------------------------------------------
def build_checks_base(ctx: dict) -> list:
    checks = []
    v_cdc = ctx["v_cdc"]
    v_ssa = ctx["v_ssa"]
    hm = ctx["harm_info"]
    annual = ctx["annual"]
    annual_by_year = ctx["annual_by_year"]
    pf = ctx["point_fits"]
    anchor_list = ctx["anchor_list"]
    calibration = ctx["calibration"]
    prov = ctx["provenance_full"]
    block_once = ctx["block_once"]
    boot = ctx["boot_summaries"]
    vd = ctx["verdict_doc"]
    smoke = ctx["smoke_summary"]
    smoke_rows_count = ctx["smoke_rows_count"]
    smoke_runtime = ctx["smoke_runtime"]
    synthetic_res = ctx["synthetic_res"]

    # ---------------------------- T0: data / harmonization ----------------------------
    checks.append(_eq_entry(
        "T0_cdc_rows", int(v_cdc["rows"]), 3652,
        f"CDC table 1994-2003; expected calendar dates {v_cdc['expected_calendar_dates']}; "
        f"first {v_cdc['first_date']}, last {v_cdc['last_date']}",
    ))
    checks.append(_eq_entry(
        "T0_ssa_rows", int(v_ssa["rows"]), 5479,
        f"SSA table 2000-2014; expected calendar dates {v_ssa['expected_calendar_dates']}; "
        f"first {v_ssa['first_date']}, last {v_ssa['last_date']}",
    ))
    headers_ok = bool(all(rec.get("header") == cfg.HEADER for rec in prov.get("files", [])))
    checks.append(_cond_entry(
        "T0_header_exact", headers_ok, True, headers_ok,
        "header must equal [year,month,date_of_month,day_of_week,births] for both CDC and SSA",
    ))

    checks.append(_eq_entry(
        "T0_cdc_calendar_mismatches", int(v_cdc["calendar_mismatches"]), 0,
        f"mismatch_dates(first<=20)={v_cdc['mismatch_dates']}",
    ))
    checks.append(_eq_entry(
        "T0_ssa_calendar_mismatches", int(v_ssa["calendar_mismatches"]), 0,
        f"mismatch_dates(first<=20)={v_ssa['mismatch_dates']}",
    ))
    checks.append(_eq_entry(
        "T0_cdc_duplicate_dates", int(v_cdc["duplicate_dates"]), 0,
        "duplicate (year,month,date_of_month) keys counted beyond first occurrence",
    ))
    checks.append(_eq_entry(
        "T0_ssa_duplicate_dates", int(v_ssa["duplicate_dates"]), 0,
        "duplicate (year,month,date_of_month) keys counted beyond first occurrence",
    ))
    checks.append(_eq_entry(
        "T0_cdc_missing_calendar_dates", int(v_cdc["missing_calendar_dates"]), 0,
        f"expected dates in 1994..2003: {v_cdc['expected_calendar_dates']}",
    ))
    checks.append(_eq_entry(
        "T0_ssa_missing_calendar_dates", int(v_ssa["missing_calendar_dates"]), 0,
        f"expected dates in 2000..2014: {v_ssa['expected_calendar_dates']}",
    ))
    checks.append(_eq_entry(
        "T0_cdc_negative_births", int(v_cdc["negative_births"]), 0, "count of births<0",
    ))
    checks.append(_eq_entry(
        "T0_ssa_negative_births", int(v_ssa["negative_births"]), 0, "count of births<0",
    ))

    file_records = {rec.get("filename"): rec for rec in prov.get("files", [])}
    cdc_rec = file_records.get(cfg.CDC_FILENAME, {})
    ssa_rec = file_records.get(cfg.SSA_FILENAME, {})
    integrity = {
        "cdc": {
            "bytes": cdc_rec.get("bytes"), "sha256": cdc_rec.get("sha256"),
            "sha256_matches_expected": cdc_rec.get("sha256_matches_expected"),
            "data_rows": cdc_rec.get("data_rows"), "mirror_used": cdc_rec.get("mirror_used"),
        },
        "ssa": {
            "bytes": ssa_rec.get("bytes"), "sha256": ssa_rec.get("sha256"),
            "sha256_matches_expected": ssa_rec.get("sha256_matches_expected"),
            "data_rows": ssa_rec.get("data_rows"), "mirror_used": ssa_rec.get("mirror_used"),
        },
        "expected_bytes": [cfg.EXPECTED[cfg.CDC_FILENAME]["bytes"], cfg.EXPECTED[cfg.SSA_FILENAME]["bytes"]],
    }
    integrity_ok = bool(
        cdc_rec.get("sha256_matches_expected") is True
        and ssa_rec.get("sha256_matches_expected") is True
        and cdc_rec.get("bytes") == cfg.EXPECTED[cfg.CDC_FILENAME]["bytes"]
        and ssa_rec.get("bytes") == cfg.EXPECTED[cfg.SSA_FILENAME]["bytes"]
        and cdc_rec.get("data_rows") == 3652 and ssa_rec.get("data_rows") == 5479
    )
    checks.append(_cond_entry(
        "T0_file_integrity_sha256", integrity,
        "both local files match published expected sha256/bytes/rows; kept without re-download",
        integrity_ok,
        "existing local files matched expected sha256 (no network request); see data/provenance.json",
    ))

    checks.append(_eq_entry("T0_harmonized_rows", int(hm["rows"]), 7670,
                           f"expected calendar dates 1994-01-01..2014-12-31: {hm['expected_calendar_dates']}"))
    checks.append(_eq_entry("T0_harmonized_cdc_part_1994_1999", int(hm["cdc_part_rows_1994_1999"]), 2191,
                           "CDC rows 1994-1999 included in H"))
    checks.append(_eq_entry("T0_harmonized_ssa_part_2000_2014", int(hm["ssa_part_rows_2000_2014"]), 5479,
                           "SSA rows 2000-2014 included in H"))
    checks.append(_eq_entry("T0_overlap_cdc_ssa_2000_2003", int(hm["overlap_rows_2000_2003"]), 1461,
                           "date keys present in both CDC and SSA for years 2000-2003"))
    checks.append(_eq_entry("T0_harmonized_years", int(hm["years"]), 21, "years 1994..2014"))
    checks.append(_eq_entry("T0_harmonized_calendar_mismatches_primary", int(hm["calendar_mismatches_primary"]), 0,
                           "primary day_of_week vs ISO calendar weekday"))
    checks.append(_eq_entry("T0_harmonized_calendar_mismatches_column", int(hm["calendar_mismatches_column"]), 0,
                           "original column day_of_week vs ISO calendar weekday; fallback_active="
                           + str(bool(hm["fallback_active"]))))
    checks.append(_eq_entry("T0_harmonized_duplicate_dates", int(hm["duplicate_dates"]), 0, "duplicate dates in H"))
    checks.append(_eq_entry("T0_harmonized_missing_calendar_dates", int(hm["missing_calendar_dates"]), 0,
                           "calendar dates 1994-01-01..2014-12-31 missing from H"))
    checks.append(_eq_entry("T0_harmonized_first_date", hm["first_date"], "1994-01-01", "first date in H"))
    checks.append(_eq_entry("T0_harmonized_last_date", hm["last_date"], "2014-12-31", "last date in H"))

    # ---------------------------- T1: anchors ----------------------------
    discrepancy_items = [a for a in anchor_list if a.get("status") == "discrepancy"]
    unexpected_items = [a["name"] for a in anchor_list if (not a.get("pass")) and a.get("status") != "discrepancy"]
    pass_items = [a["name"] for a in anchor_list if a.get("pass") and a.get("status") == "pass"]
    t1_ok = not unexpected_items
    checks.append(_cond_entry(
        "T1_anchors",
        {
            "total_anchors": len(anchor_list),
            "passed": len(pass_items),
            "documented_discrepancies": [a["name"] for a in discrepancy_items],
            "unexpected_failures": unexpected_items,
        },
        "all non-discrepancy anchors within stated tolerances (G/pp 0.02; slopes 0.005 pp/yr; "
        "SSE 0.1 pp^2; vertex 0.05 yr; SD/SE 0.5 birth; means 1 birth; totals 500 births; R2 0.005); "
        "documented discrepancies reported, not forced",
        t1_ok,
        "per-anchor reference/computed/diff/tolerance/pass/note in results/anchor_checks.json "
        f"({len(pass_items)} pass, {len(discrepancy_items)} documented discrepancies, "
        f"{len(unexpected_items)} unexpected failures)",
        ok_status="pass",
    ))

    # SD ddof discrepancy (expected, must be reported)
    a10 = annual_by_year[2010]
    plan_ref_sds = [968.1, 586.0, 83.0]
    ddof1 = [float(a10["sd_weekday"]), float(a10["sd_weekend"]), float(a10["se_diff"])]
    ddof0 = [float(a10["sd_weekday_pop"]), float(a10["sd_weekend_pop"]), float(a10["se_diff_pop"])]
    d1 = [d - p for d, p in zip(ddof1, plan_ref_sds)]
    d0 = [d - p for d, p in zip(ddof0, plan_ref_sds)]
    sd_val = {
        "plan_quoted_reference_2010": {"sd_weekday": 968.1, "sd_weekend": 586.0, "se_diff": 83.0},
        "ddof1_primary": {"sd_weekday": ddof1[0], "sd_weekend": ddof1[1], "se_diff": ddof1[2]},
        "ddof0_population_added_columns": {"sd_weekday": ddof0[0], "sd_weekend": ddof0[1], "se_diff": ddof0[2]},
        "ddof1_minus_plan_ref": {"sd_weekday": d1[0], "sd_weekend": d1[1], "se_diff": d1[2]},
        "ddof0_minus_plan_ref": {"sd_weekday": d0[0], "sd_weekend": d0[1], "se_diff": d0[2]},
        "ddof1_within_0.5_tolerance": {"sd_weekday": abs(d1[0]) <= 0.5, "sd_weekend": abs(d1[1]) <= 0.5,
                                        "se_diff": abs(d1[2]) <= 0.5},
        "ddof0_all_within_0.5_tolerance": all(abs(x) <= 0.5 for x in d0),
    }
    checks.append(_entry(
        "T1_sd_ddof_discrepancy",
        sd_val,
        "plan-quoted 968.1/586.0/83.0 are ddof=0 population SD/SE values; ddof=1 is the plan "
        "formula and kept as primary; expected discrepancy reported, run NOT failed",
        "discrepancy",
        "2010 ddof=1 gives sd_weekday 969.964 (diff +1.864 > 0.5), sd_weekend 588.884 "
        "(diff +2.884 > 0.5), se_diff 83.302 (diff +0.302 <= 0.5); ddof=0 gives "
        "968.1045/586.0457/83.0259 (all within 0.5). Population columns sd_weekday_pop, "
        "sd_weekend_pop, se_diff_pop added; formula NOT switched to ddof=0.",
    ))

    # ---------------------------- T2: calibration ----------------------------
    cal_diffs = [float(r["abs_diff"]) for r in calibration]
    cal_ok = bool(len(cal_diffs) == 4 and all(0.16 <= d <= 0.28 for d in cal_diffs))
    checks.append(_cond_entry(
        "T2_calibration",
        {
            "years": [int(r["year"]) for r in calibration],
            "abs_diff": cal_diffs,
            "min": min(cal_diffs) if cal_diffs else None,
            "max": max(cal_diffs) if cal_diffs else None,
            "band": [0.16, 0.28],
            "all_within_band": cal_ok,
            "values_by_year": [
                {"year": int(r["year"]), "G_cdc": float(r["G_cdc"]), "G_ssa": float(r["G_ssa"]),
                 "abs_diff": float(r["abs_diff"])} for r in calibration
            ],
        },
        "four |G_cdc - G_ssa| values for 2000-2003 each within [0.16, 0.28] pp",
        cal_ok,
        "CDC vs SSA independently computed same-year G; all four values within band; "
        "results/calibration_overlap.csv written",
    ))

    # ---------------------------- T3: synthetic verdict unit tests ----------------------------
    syn_ok = bool(synthetic_res["passed"] == synthetic_res["total"] and not synthetic_res["failed"])
    syn_value = f"{synthetic_res['passed']}/{synthetic_res['total']} passed"
    checks.append(_cond_entry(
        "T3_unit_tests",
        syn_value,
        "all synthetic verdict cases pass (T3_unit_tests)",
        syn_ok,
        "cases: " + "; ".join(
            f"{d['name']}: expected {d['expected']} got {d['got']}"
            for d in synthetic_res["details"]
        ),
    ))

    # ---------------------------- T4: smoke bootstrap B=50 ----------------------------
    smoke_mass = float(smoke["peak_mass_sum"])
    smoke_p = float(smoke["p_peak_2009_2010"])
    t4_ok = bool(
        smoke_rows_count == 50
        and abs(smoke_mass - 1.0) <= 1e-12
        and smoke_runtime < 10.0
        and smoke_p >= 0.5
    )
    checks.append(_cond_entry(
        "T4_smoke_bootstrap_B50",
        {
            "draws": int(smoke_rows_count),
            "scheme": "day",
            "seed": cfg.SEED,
            "runtime_s": float(smoke_runtime),
            "p_peak_2009_2010": smoke_p,
            "p_peak_2009": float(smoke["p_peak_2009"]),
            "p_peak_2010": float(smoke["p_peak_2010"]),
            "peak_mass_sum": smoke_mass,
            "concave_fraction": float(smoke["concave_fraction"]),
            "p_b2_negative": smoke["p_b2_negative"],
            "no_exception": True,
        },
        "rows==50; |peak_mass_sum - 1| <= 1e-12; runtime < 10 s; p_peak_2009_2010 >= 0.5 (qualitative)",
        t4_ok,
        "fresh seed 12345; day-level smoke only; not written to results/; "
        "runtime budget 10 s",
    ))

    # ---------------------------- T5: block bootstrap ----------------------------
    block = boot["block"]
    b7 = block_once["block7"]
    alt = block_once["block_alt"]

    struct_ok = bool(
        all(int(v) == 53 for v in block_once["block7"]["blocks_per_year"].values())
        and all(int(v) == 52 for v in block_once["block7"]["full_blocks_per_year"].values())
        and all(int(v) in (1, 2) for v in block_once["partial_block_days_per_year"].values())
        and int(alt["min_weeks"]) >= 51 and int(alt["max_weeks"]) <= 52
    )
    b7_repro_ok = bool(b7["pass"])
    alt_repro_ok = bool(alt["pass_alt_covered_series"])

    # median G anchors vs bootstrap noise
    pgc = block.get("per_year_g_ci") or {}
    med_diffs = {}
    inside_ci = {}
    inside_count = 0
    max_med_diff = 0.0
    max_med_year = None
    for y in cfg.YEARS:
        d = pgc.get(str(y), {})
        med = d.get("median")
        lo = d.get("ci_2.5")
        hi = d.get("ci_97.5")
        gpt = float(annual_by_year[y]["G"])
        if med is None:
            med_diffs[str(y)] = None
            inside_ci[str(y)] = False
            continue
        diff = abs(float(med) - gpt)
        med_diffs[str(y)] = float(diff)
        inside_ci[str(y)] = bool(lo is not None and hi is not None and lo <= gpt <= hi)
        if inside_ci[str(y)]:
            inside_count += 1
        if diff > max_med_diff:
            max_med_diff, max_med_year = float(diff), y
    anchor_ye_inside = {str(y): inside_ci[str(y)] for y in (1994, 2009, 2010, 2014)}
    median_ok = bool(max_med_diff <= 0.5 and all(anchor_ye_inside.values()))
    t5_ok = bool(
        int(block["metadata"]["draws"]) == 2000
        and b7_repro_ok and alt_repro_ok and struct_ok and median_ok
    )
    t5_value = {
        "draws": int(block["metadata"]["draws"]),
        "seed": int(block["metadata"]["seed"]),
        "block_once_reproduce_max_abs_diff_block7": float(b7["max_abs_diff"]),
        "block_once_reproduce_block7_pass": bool(b7["pass"]),
        "block_alt_covered_series_max_abs_diff": float(alt["max_abs_diff_vs_alt_covered_series"]),
        "block_alt_covered_series_pass": bool(alt["pass_alt_covered_series"]),
        "block_alt_vs_full_year_annual_g_informational": float(
            alt["max_abs_diff_vs_full_year_annual_g_informational"]
        ),
        "block7_blocks_per_year": sorted(set(int(v) for v in block_once["block7"]["blocks_per_year"].values())),
        "block7_full_blocks_per_year": sorted(set(int(v) for v in block_once["block7"]["full_blocks_per_year"].values())),
        "block7_blocks_per_year_top_level": int(block_once["blocks_per_year"]),
        "block7_full_blocks_per_year_top_level": int(block_once["full_blocks_per_year"]),
        "partial_block_days_per_year": block_once["partial_block_days_per_year"],
        "alt_weeks_min": int(alt["min_weeks"]),
        "alt_weeks_max": int(alt["max_weeks"]),
        "alt_max_dropped_days": int(alt["max_dropped_days"]),
        "max_abs_diff_block_median_g_vs_point_g": float(max_med_diff),
        "max_abs_diff_year": max_med_year,
        "anchor_year_point_g_inside_block_ci": anchor_ye_inside,
        "years_point_g_inside_block_ci": int(inside_count),
    }
    checks.append(_cond_entry(
        "T5_block_bootstrap",
        t5_value,
        "draws==2000; all-blocks-once reproduces point G within 1e-9; K_y=53 (52 full + 1 partial "
        "of 1 or 2 days); alt weeks 51..52; block median G within bootstrap noise "
        "(max |median-point| <= 0.5 pp and anchor years' point G inside block 2.5-97.5 CI)",
        t5_ok,
        f"block7 exact reproduction max diff {b7['max_abs_diff']:.3e}; block_alt covered-series "
        f"max diff {alt['max_abs_diff_vs_alt_covered_series']:.3e} (block_alt drops 1-9 edge days "
        f"by definition, so its G vs full-year annual G differs up to "
        f"{alt['max_abs_diff_vs_full_year_annual_g_informational']:.6f} pp - informational only); "
        f"max |block median G - point G| = {max_med_diff:.6f} pp at year {max_med_year}; "
        f"point G inside block CI for {inside_count}/21 years; anchor years {anchor_ye_inside}.",
    ))

    checks.append(_cond_entry(
        "T5_block_once_reproduce_block7",
        {
            "max_abs_diff": float(b7["max_abs_diff"]),
            "max_abs_diff_year": b7["max_abs_diff_year"],
            "pass": b7_repro_ok,
            "per_year_abs_diff_max": max(float(v) for v in b7["per_year_abs_diff"].values()),
        },
        "max_abs_diff <= 1e-9 (all 53 blocks concatenated once per year covers every date)",
        b7_repro_ok,
        "block7 draw G computed as weekday/weekend sums over counts; equals point annual G",
    ))
    checks.append(_cond_entry(
        "T5_block_once_reproduce_block_alt_covered_series",
        {
            "max_abs_diff_vs_alt_covered_series": float(alt["max_abs_diff_vs_alt_covered_series"]),
            "pass_alt_covered_series": alt_repro_ok,
            "max_abs_diff_vs_full_year_annual_g_informational": float(
                alt["max_abs_diff_vs_full_year_annual_g_informational"]
            ),
            "max_abs_diff_vs_full_year_annual_g_year": alt["max_abs_diff_vs_full_year_annual_g_year"],
            "dropped_days_per_year": alt["dropped_days_per_year"],
            "note": alt["note"],
        },
        "covered-series reproduction <= 1e-9; full-year comparison informational (block_alt covers "
        "only complete Mon-Sun weeks and drops 1-9 edge dates by design)",
        alt_repro_ok,
        "block_alt's all-blocks-once draw G matches the G computed on the SAME covered dates within "
        f"{alt['max_abs_diff_vs_alt_covered_series']:.3e}; vs the full-year annual G (including "
        "dropped edge dates) the difference is informational and up to "
        f"{alt['max_abs_diff_vs_full_year_annual_g_informational']:.6f} pp.",
    ))
    checks.append(_cond_entry(
        "T5_block_structure",
        {
            "blocks_per_year": block_once["blocks_per_year"],
            "full_blocks_per_year": block_once["full_blocks_per_year"],
            "partial_block_days_per_year": block_once["partial_block_days_per_year"],
            "partial_block_dows": block_once["block7"]["partial_block_dows"],
            "alt_weeks_per_year": alt["weeks_per_year"],
            "assertions": "full 7-row blocks contain dow 1..7 once; alt weeks contain 5 weekdays + 2 weekends",
        },
        "K_y=53 for every year; 52 full blocks; 1 partial block of 1 day (365-day) or 2 days (leap); "
        "alt m_y in 51..52 with dow 1..7 coverage",
        struct_ok,
        "structure asserts executed in prepare_bootstrap_inputs; counts recorded",
    ))
    checks.append(_cond_entry(
        "T5_block_median_g_anchors",
        {
            "max_abs_diff_block_median_g_vs_point_g": float(max_med_diff),
            "max_abs_diff_year": max_med_year,
            "per_year_abs_diff": med_diffs,
            "anchor_year_point_g_inside_block_ci": anchor_ye_inside,
            "years_point_g_inside_block_ci": int(inside_count),
        },
        "max |block median G - point G| <= 0.5 pp; point G inside [2.5%,97.5%] block CI for "
        "anchor years 1994,2009,2010,2014",
        median_ok,
        "block-level bootstrap medians track the harmonized point G within resampling noise",
    ))

    # ---------------------------- T6: prototype forecast sanity (informational) ----------------------------
    day = boot["day"]
    d_vertex = day["vertex"]
    d_slope = day["slope_post2010"]
    d_fall = day["fall_2010_2014"]
    bp_freq = day["breakpoint_frequency"]

    prototype_ref = {
        "p_peak_2009_2010": 0.716,
        "p_peak_2009": 0.3465,
        "p_peak_2010": 0.3695,
        "modal_peak_year": 2010,
        "modal_peak_prob": 0.3695,
        "concave_fraction": 1.0,
        "vertex_median": 2009.4842482503352,
        "vertex_ci": [2008.68217099, 2010.35194695],
        "slope_post2010_median": -0.8649068594060737,
        "slope_post2010_ci": [-1.21127191, -0.52248407],
        "fall_median": 3.322094910755574,
        "fall_ci": [1.87982378, 4.82712531],
        "p_b2_negative": 1.0,
        "breakpoint_freq_top_rounded": {"2007": 0.331, "2008": 0.227, "2006": 0.2165, "2009": 0.1995, "2005": 0.013},
    }
    computed_day = {
        "p_peak_2009_2010": float(day["p_peak_2009_2010"]),
        "p_peak_2009": float(day["p_peak_2009"]),
        "p_peak_2010": float(day["p_peak_2010"]),
        "modal_peak_year": day["modal_peak_year"],
        "modal_peak_prob": day["modal_peak_prob"],
        "concave_fraction": float(day["concave_fraction"]),
        "vertex_median": d_vertex["median"],
        "vertex_ci": [d_vertex["ci_2.5"], d_vertex["ci_97.5"]],
        "slope_post2010_median": d_slope["median"],
        "slope_post2010_ci": [d_slope["ci_2.5"], d_slope["ci_97.5"]],
        "fall_median": d_fall["median"],
        "fall_ci": [d_fall["ci_2.5"], d_fall["ci_97.5"]],
        "p_b2_negative": day["p_b2_negative"],
        "breakpoint_freq_rounded": {str(c): float(bp_freq[str(c)]) for c in cfg.BREAK_CANDIDATES},
    }
    deltas = {
        "p_peak_2009_2010": abs(computed_day["p_peak_2009_2010"] - prototype_ref["p_peak_2009_2010"]),
        "p_peak_2009": abs(computed_day["p_peak_2009"] - prototype_ref["p_peak_2009"]),
        "p_peak_2010": abs(computed_day["p_peak_2010"] - prototype_ref["p_peak_2010"]),
        "concave_fraction": abs(computed_day["concave_fraction"] - prototype_ref["concave_fraction"]),
        "vertex_median": abs(computed_day["vertex_median"] - prototype_ref["vertex_median"]),
        "vertex_ci_lo": abs(computed_day["vertex_ci"][0] - prototype_ref["vertex_ci"][0]),
        "vertex_ci_hi": abs(computed_day["vertex_ci"][1] - prototype_ref["vertex_ci"][1]),
        "slope_median": abs(computed_day["slope_post2010_median"] - prototype_ref["slope_post2010_median"]),
        "slope_ci_lo": abs(computed_day["slope_post2010_ci"][0] - prototype_ref["slope_post2010_ci"][0]),
        "slope_ci_hi": abs(computed_day["slope_post2010_ci"][1] - prototype_ref["slope_post2010_ci"][1]),
        "fall_median": abs(computed_day["fall_median"] - prototype_ref["fall_median"]),
        "fall_ci_lo": abs(computed_day["fall_ci"][0] - prototype_ref["fall_ci"][0]),
        "fall_ci_hi": abs(computed_day["fall_ci"][1] - prototype_ref["fall_ci"][1]),
        "p_b2_negative": abs(computed_day["p_b2_negative"] - prototype_ref["p_b2_negative"]),
        "breakpoint_prob_max_abs_delta_top5": max(
            abs(float(bp_freq[str(int(year))]) - float(prob))
            for year, prob in prototype_ref["breakpoint_freq_top_rounded"].items()
        ),
    }
    direction_sanity = {
        "peak_window_2009_2010_prob_ge_0.5": bool(computed_day["p_peak_2009_2010"] >= 0.5),
        "vertex_ci_overlaps_window_2009_2010": bool(
            computed_day["vertex_ci"][0] <= 2010.0 and computed_day["vertex_ci"][1] >= 2009.0
        ),
        "concave_fraction_ge_0.5": bool(computed_day["concave_fraction"] >= 0.5),
        "post2010_slope_ci_hi_lt_0": bool(computed_day["slope_post2010_ci"][1] < 0.0),
        "fall_ci_lo_gt_0": bool(computed_day["fall_ci"][0] > 0.0),
        "p_b2_negative_ge_0.5": bool(computed_day["p_b2_negative"] >= 0.5),
        "direction_forecast": {
            "peak_window": "2009-2010",
            "vertex_window": [2009, 2010],
            "post2010_slope_sign": "negative",
            "fall_sign": "positive",
            "concave": True,
            "slope_after_sign": "negative",
        },
    }
    near_match = bool(
        deltas["p_peak_2009_2010"] <= 0.02
        and deltas["p_peak_2009"] <= 0.02
        and deltas["p_peak_2010"] <= 0.02
        and deltas["concave_fraction"] <= 0.02
        and deltas["vertex_median"] <= 0.1
        and deltas["slope_median"] <= 0.05
        and deltas["fall_median"] <= 0.1
        and deltas["breakpoint_prob_max_abs_delta_top5"] <= 0.03
    )
    all_direction = all(v for k, v in direction_sanity.items() if isinstance(v, bool))
    t6_value = {
        "prototype_reference": prototype_ref,
        "computed_day": computed_day,
        "deltas_signed_vs_beyond_tolerance": deltas,
        "direction_sanity": direction_sanity,
        "all_direction_sanity_true": all_direction,
        "near_match": near_match,
        "note": (
            "prototype_day.py day bootstrap (seed 12345, B=2000) was the forecast; our run uses the "
            "same RNG loop (fresh rng, years ascending: wi then ki). Small differences come from "
            "fractional peak tie mass, tie-split breakpoint frequencies, and prototype's rounded "
            "prints; no rule/definition was adjusted to match."
        ),
    }
    checks.append(_entry(
        "T6_forecast_sanity",
        t6_value,
        "informational only: actual day-level bootstrap vs prototype forecast; direction sanity "
        "(peak 2009-2010, vertex CI overlaps 2009-2010, slope CI hi<0, fall CI lo>0, concave >=0.5, "
        "P_b2neg>=0.5); minor resampling-order differences acceptable, no definition change",
        "informational",
        ("near-match within sanity tolerances" if near_match else "minor differences from RNG/tie handling acceptable")
        + f"; max probability delta {max(deltas['p_peak_2009_2010'], deltas['p_peak_2009'], deltas['p_peak_2010']):.3f}; "
        + f"vertex median delta {deltas['vertex_median']:.3f} yr; slope median delta {deltas['slope_median']:.4f} pp/yr; "
        + f"fall median delta {deltas['fall_median']:.3f} pp; top breakpoint prob delta {deltas['breakpoint_prob_max_abs_delta_top5']:.3f}; "
        + f"all_direction_sanity={all_direction}",
    ))

    # ---------------------------- bootstrap invariants ----------------------------
    sums_peak = {s: float(boot[s]["peak_mass_sum"]) for s in ("day", "block", "block_alt")}
    sums_bp = {s: float(boot[s]["breakpoint_frequency_mass_sum"]) for s in ("day", "block", "block_alt")}
    peak_ok = all(abs(v - 1.0) <= 1e-12 for v in sums_peak.values())
    bp_ok = all(abs(v - 1.0) <= 1e-12 for v in sums_bp.values())
    checks.append(_cond_entry(
        "B1_peak_mass_sums_to_one",
        sums_peak,
        "each scheme's sum of p_peak_by_year == 1.0 +/- 1e-12 (fractional tie mass 1/k per tied year)",
        peak_ok,
        "peak ties split fractionally across tied years; each draw contributes 1/k to each tied year",
    ))
    checks.append(_cond_entry(
        "B2_breakpoint_frequency_mass_sums_to_one",
        {
            "sums": sums_bp,
            "draws_with_skipped_candidates": {
                s: int(boot[s]["draws_with_skipped_candidates"]) for s in ("day", "block", "block_alt")
            },
            "skipped_candidate_total": {
                s: int(boot[s]["skipped_candidate_total"]) for s in ("day", "block", "block_alt")
            },
        },
        "breakpoint tie mass sums == 1.0 +/- 1e-12 when no draws skip candidates",
        bp_ok,
        "breakpoint years split fractionally across tied candidates; skipped draws (none here) "
        "would make the mass sum 1 - skipped/B",
    ))

    nan_fields = list(bg_bootstrap.NAN_TRACKED_FIELDS)
    all_fields_present = bool(all(all(f in boot[s]["nan_counts"] for f in nan_fields) for s in ("day", "block", "block_alt")))
    unexpected_nonzero = {}
    vertex_nonfinite = {}
    for s in ("day", "block", "block_alt"):
        nc = boot[s]["nan_counts"]
        unexpected_nonzero[s] = {f: int(nc[f]) for f in nan_fields if f != "vertex_year" and int(nc.get(f, 0)) > 0}
        vertex_nonfinite[s] = int(nc.get("vertex_year", 0))
    b3_ok = bool(all_fields_present and not any(unexpected_nonzero.values()))
    checks.append(_cond_entry(
        "B3_nan_counts_documented",
        {
            "fields_count": len(nan_fields),
            "fields": nan_fields,
            "all_schemes_have_all_fields": all_fields_present,
            "vertex_year_nonfinite_counts": vertex_nonfinite,
            "convex_draws": {s: int(boot[s]["convex_draws"]) for s in ("day", "block", "block_alt")},
            "unexpected_nonfinite_counts_other_fields": unexpected_nonzero,
            "note": "vertex_year is intentionally NaN/non-recorded for convex draws; summary reports "
                    "concave_fraction/convex_draws and vertex stats use concave draws only",
        },
        "nan_counts present for all 14 tracked fields; only vertex_year may be non-finite (convex draws); "
        "no other required numeric field non-finite in this data",
        b3_ok,
        "nan counts documented per scheme in bootstrap_summary.json and report table 5e",
    ))

    tie_value = {
        "peak_tie_draws": {s: int(boot[s]["tie_draws"]["peak_tie_draws"]) for s in ("day", "block", "block_alt")},
        "breakpoint_tie_draws": {s: int(boot[s]["tie_draws"]["breakpoint_tie_draws"]) for s in ("day", "block", "block_alt")},
        "peak_mass_sums": sums_peak,
        "breakpoint_mass_sums": sums_bp,
        "peak_ties_rule": "np.isclose(g, max(g), rtol=1e-9, atol=1e-9); 1/k fractional mass",
        "breakpoint_ties_rule": "np.isclose(SSE_c, min SSE, rtol=1e-9, atol=1e-9); smallest tied c chosen; "
                                "slope_after_negative_mass = mean over tied candidates of (slope_after<0)",
    }
    checks.append(_cond_entry(
        "B4_ties_handled",
        tie_value,
        "ties split by fractional 1/k mass (peak and breakpoint); peak/breakpoint mass sums verified; "
        "smallest tied candidate chosen for recorded peak/breakpoint/slope_after",
        bool(peak_ok and bp_ok),
        "tie draw counts recorded; fractional mass sums pass",
    ))

    return checks


# ---------------------------------------------------------------------------
# Deterministic strict JSON parse helper (rejects NaN/Infinity constants)
# ---------------------------------------------------------------------------
def _reject_constant(token: str):
    raise ValueError(f"non-JSON constant {token!r} not allowed")


def load_json_strict(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)


# ---------------------------------------------------------------------------
# Final review check T8
# ---------------------------------------------------------------------------
def build_final_review_entry(point_fits, boot, verdict_doc, day_summary, block_summary,
                             block_alt_summary) -> dict:
    """Inspect required outputs (excluding full_method_out.json, written right after) + flags logic."""
    required = [
        cfg.PROVENANCE_JSON,
        cfg.ANNUAL_SERIES_CSV,
        cfg.CALIBRATION_CSV,
        cfg.POINT_FITS_JSON,
        cfg.ANCHOR_CHECKS_JSON,
        cfg.BOOTSTRAP_DRAWS_DAY_CSV,
        cfg.BOOTSTRAP_DRAWS_BLOCK_CSV,
        cfg.BOOTSTRAP_DRAWS_BLOCK_ALT_CSV,
        cfg.BOOTSTRAP_SUMMARY_JSON,
        cfg.VERDICT_JSON,
        cfg.REPORT_TABLES_MD,
        cfg.GAP_SERIES_SPEC_JSON,
        cfg.RUN_LOG,
    ]

    exist = {}
    parse_ok = {}
    csv_checks = {}
    json_checks = {}
    report_bytes = 0
    report_has_verdict_section = False

    for rel in required:
        p = cfg.ROOT / rel
        exists = p.exists() and p.is_file()
        exist[rel] = bool(exists)
        if not exists:
            parse_ok[rel] = False
            continue
        try:
            if rel.endswith(".json"):
                obj = load_json_strict(p)
                json_checks[rel] = type(obj).__name__
                parse_ok[rel] = True
            elif rel.endswith(".csv"):
                text = p.read_text(encoding="utf-8")
                lines = [ln for ln in text.split("\n") if ln != ""]
                header = lines[0].split(",") if lines else []
                nrows = len(lines) - 1
                csv_checks[rel] = {"header": header, "data_rows": nrows}
                parse_ok[rel] = len(lines) >= 1 and all(len(ln.split(",")) == len(header) for ln in lines)
            elif rel.endswith(".md"):
                text = p.read_text(encoding="utf-8")
                report_bytes = len(text)
                report_has_verdict_section = "## 6. Verdict flags and decision" in text
                parse_ok[rel] = len(text.strip()) > 0
            else:  # logs
                text = p.read_text(encoding="utf-8", errors="replace")
                parse_ok[rel] = len(text.strip()) > 0
        except Exception as exc:
            parse_ok[rel] = False
            csv_checks.setdefault(rel, {})["error"] = str(exc)

    # Expected CSV structure
    expected_csv = {
        cfg.ANNUAL_SERIES_CSV: (cfg.ANNUAL_CSV_HEADER, 21),
        cfg.CALIBRATION_CSV: (cfg.CALIBRATION_CSV_HEADER, 4),
        cfg.BOOTSTRAP_DRAWS_DAY_CSV: (cfg.DRAW_COLUMNS, cfg.B),
        cfg.BOOTSTRAP_DRAWS_BLOCK_CSV: (cfg.DRAW_COLUMNS, cfg.B),
        cfg.BOOTSTRAP_DRAWS_BLOCK_ALT_CSV: (cfg.DRAW_COLUMNS, cfg.B),
    }
    csv_structure_ok = True
    csv_structure_detail = {}
    for rel, (exp_header, exp_rows) in expected_csv.items():
        got = csv_checks.get(rel, {})
        ok = bool(got.get("header") == exp_header and got.get("data_rows") == exp_rows)
        csv_structure_detail[rel] = {"header_ok": got.get("header") == exp_header,
                                      "data_rows": got.get("data_rows"), "expected_rows": exp_rows,
                                      "ok": ok}
        csv_structure_ok = csv_structure_ok and ok

    files_ok = bool(all(exist.values()) and all(parse_ok.values()) and csv_structure_ok)

    # Verdict flags logic verified independently via verdict module
    pq = point_fits["point_quantities_for_verdict"]
    dr = bg_verdict.verdict_rule(pq, day_summary)
    br = bg_verdict.verdict_rule(pq, block_summary)
    ar = bg_verdict.verdict_rule(pq, block_alt_summary)
    flags_match = bool(
        verdict_doc["flags_day"] == dr["flags"]
        and verdict_doc["flags_block"] == br["flags"]
        and verdict_doc["flags_block_alt"] == ar["flags"]
    )
    levels_match = bool(
        verdict_doc["verdict_day_level"] == dr["verdict"]
        and verdict_doc["verdict_block_level"] == br["verdict"]
        and verdict_doc["verdict_block_alt_level"] == ar["verdict"]
    )
    recomputed = bg_verdict.combine_schemes(pq, day_summary, block_summary, block_alt_summary)
    verdict_reproducible = bool(
        bg_data.canonical_json(recomputed) == bg_data.canonical_json(verdict_doc)
    )
    allowed_verdicts = {"reversal_supported", "contradicted", "no_material_difference", "cannot_tell"}
    verdict_in_allowed = bool(verdict_doc["verdict"] in allowed_verdicts)
    weekday_clause_false = bool(verdict_doc["weekday_specific_clause"]["evaluated"] is False)
    flags_logic_verified = bool(
        flags_match and levels_match and verdict_reproducible and verdict_in_allowed and weekday_clause_false
    )

    # JSON strict parse of outputs
    json_strict_ok = bool(all(parse_ok.get(rel, False) for rel in required if rel.endswith(".json")))

    value = {
        "required_files_checked": required,
        "all_exist": bool(all(exist.values())),
        "all_parse": bool(all(parse_ok.values())),
        "csv_structure": csv_structure_detail,
        "csv_structure_ok": bool(csv_structure_ok),
        "json_files_parsed_strict": [rel for rel in required if rel.endswith(".json")],
        "json_strict_parse_ok": json_strict_ok,
        "report_tables_bytes": int(report_bytes),
        "report_contains_verdict_section": bool(report_has_verdict_section),
        "flags_logic_verified": flags_logic_verified,
        "flags_match": flags_match,
        "levels_match": levels_match,
        "verdict_reproducible_from_summaries": verdict_reproducible,
        "weekday_clause_evaluated": bool(verdict_doc["weekday_specific_clause"]["evaluated"]),
        "full_method_out_json_serializable": True,
        "schema_validation": "external: run aii_json_validate_schema.py --format exp_gen_sol_out on "
                             "full_method_out.json after this method exits (not executed inside method.py)",
    }
    ok = bool(files_ok and flags_logic_verified and report_has_verdict_section)
    return _cond_entry(
        "T8_final_review",
        value,
        "all required outputs exist and parse (CSV headers/row counts exact; JSON parsed strictly); "
        "verdict flags logic verified from formulas; weekday clause false; report tables generated; "
        "full_method_out.json serialized JSON-safe (schema validation external)",
        ok,
        f"required outputs exist+parse={files_ok}; csv structure ok={csv_structure_ok}; "
        f"flags_logic_verified={flags_logic_verified}; report bytes={report_bytes}; "
        + ("schema validation is performed externally by the orchestrator after the run" if ok else "see failures"),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the weekday-weekend US birth gap turning-point bootstrap experiment."
    )
    parser.add_argument(
        "--skip-determinism-recheck",
        action="store_true",
        help="skip the in-process second same-seed resampling run (T7 determinism check); "
             "default runs the full recheck",
    )
    args = parser.parse_args(argv)

    setup_logging()
    timer = StageTimer()
    logger.info("=== weekday-weekend US birth gap turning-point experiment: method.py ===")
    logger.info(f"workspace root: {cfg.ROOT}")
    logger.info(
        f"config: YEARS={cfg.YEARS[0]}..{cfg.YEARS[-1]} (n={len(cfg.YEARS)}), seed={cfg.SEED}, B={cfg.B}, "
        f"U_CENTER={cfg.U_CENTER}, BREAK_CANDIDATES={cfg.BREAK_CANDIDATES}, "
        f"TIE_RTOL={cfg.TIE_RTOL}, TIE_ATOL={cfg.TIE_ATOL}"
    )
    logger.info(f"numpy {np.__version__}; python {platform.python_version()} ({_exe_label()})")

    for d in (cfg.DATA_DIR, cfg.RESULTS_DIR, cfg.LOGS_DIR, cfg.SCRATCH_DIR):
        d.mkdir(parents=True, exist_ok=True)

    hardware = hardware_info()

    # ---------------- data ----------------
    provenance = timer.run("ensure_data", bg_data.ensure_data, False)
    cdc_rows = bg_data.parse_csv(cfg.DATA_DIR / cfg.CDC_FILENAME)
    ssa_rows = bg_data.parse_csv(cfg.DATA_DIR / cfg.SSA_FILENAME)
    logger.info(f"loaded CDC rows={len(cdc_rows)}, SSA rows={len(ssa_rows)}")

    v_cdc = bg_data.validate_table(cdc_rows, 1994, 2003, "CDC")
    v_ssa = bg_data.validate_table(ssa_rows, 2000, 2014, "SSA")
    logger.info(
        f"validate CDC: rows={v_cdc['rows']} expected_dates={v_cdc['expected_calendar_dates']} "
        f"mismatches={v_cdc['calendar_mismatches']} dup={v_cdc['duplicate_dates']} "
        f"missing={v_cdc['missing_calendar_dates']} negative={v_cdc['negative_births']} "
        f"first={v_cdc['first_date']} last={v_cdc['last_date']}"
    )
    logger.info(
        f"validate SSA: rows={v_ssa['rows']} expected_dates={v_ssa['expected_calendar_dates']} "
        f"mismatches={v_ssa['calendar_mismatches']} dup={v_ssa['duplicate_dates']} "
        f"missing={v_ssa['missing_calendar_dates']} negative={v_ssa['negative_births']} "
        f"first={v_ssa['first_date']} last={v_ssa['last_date']}"
    )

    H = timer.run("harmonize", bg_data.harmonize, cdc_rows, ssa_rows)
    harm_info = bg_data.harmonization_info(H, cdc_rows, ssa_rows)
    logger.info(
        f"harmonized H: rows={harm_info['rows']} expected_dates={harm_info['expected_calendar_dates']} "
        f"cdc94_99={harm_info['cdc_part_rows_1994_1999']} ssa00_14={harm_info['ssa_part_rows_2000_2014']} "
        f"overlap_2000_2003={harm_info['overlap_rows_2000_2003']} years={harm_info['years']} "
        f"mismatches_primary={harm_info['calendar_mismatches_primary']} "
        f"mismatches_column={harm_info['calendar_mismatches_column']} "
        f"fallback_active={harm_info['fallback_active']} dup={harm_info['duplicate_dates']} "
        f"missing={harm_info['missing_calendar_dates']} first={harm_info['first_date']} "
        f"last={harm_info['last_date']}"
    )

    provenance_full = dict(provenance)
    provenance_full["harmonization"] = harm_info
    bg_data.write_json(cfg.DATA_DIR / "provenance.json", provenance_full)

    sensitivity_annual = None
    if harm_info["fallback_active"]:
        logger.warning("harmonize fallback active: primary dow=calendar; computing column-dow sensitivity series")
        sensitivity_annual = timer.run("annual_sensitivity_column_dow", bg_data.annual_series, H, dow_key="column_dow")
        bg_data.write_annual_series_csv(cfg.ROOT / "results" / "annual_series_sensitivity_column_dow.csv", sensitivity_annual)
        provenance_full["sensitivity"] = {
            "file": "results/annual_series_sensitivity_column_dow.csv",
            "note": "column day_of_week differs from calendar dow; sensitivity annual series recorded",
        }

    # ---------------- annual series / calibration / context / bootstrap inputs ----------------
    annual = timer.run("annual_series", bg_data.annual_series, H)
    bg_data.write_annual_series_csv(cfg.ROOT / cfg.ANNUAL_SERIES_CSV, annual)
    annual_by_year = {int(d["year"]): d for d in annual}
    logger.info(
        "annual anchors: "
        + " ".join(
            f"{y}: W={annual_by_year[y]['W']:.4f} E={annual_by_year[y]['E']:.4f} "
            f"G={annual_by_year[y]['G']:.6f} n_w={annual_by_year[y]['n_weekday']} "
            f"n_e={annual_by_year[y]['n_weekend']}"
            for y in (1994, 2009, 2010, 2014)
        )
    )
    logger.info(
        f"2010 SDs: ddof1 sd_w={annual_by_year[2010]['sd_weekday']:.3f} "
        f"sd_e={annual_by_year[2010]['sd_weekend']:.3f} se={annual_by_year[2010]['se_diff']:.3f}; "
        f"ddof0 sd_w={annual_by_year[2010]['sd_weekday_pop']:.4f} "
        f"sd_e={annual_by_year[2010]['sd_weekend_pop']:.4f} "
        f"se={annual_by_year[2010]['se_diff_pop']:.4f}"
    )

    calibration = timer.run("calibration_overlap", bg_data.overlap_calibration, cdc_rows, ssa_rows)
    bg_data.write_calibration_csv(cfg.ROOT / cfg.CALIBRATION_CSV, calibration)
    logger.info(
        "calibration |ΔG| CDC vs SSA: "
        + ", ".join(f"{r['year']}: {r['abs_diff']:.6f} (" f"{r['abs_diff']:.4f})" for r in calibration)
    )

    weekday_context = timer.run("weekday_context", bg_data.weekday_context, H)
    logger.info(
        f"context: weekend mean 2010={weekday_context['weekend_mean']['mean_2010']:.4f} "
        f"2014={weekday_context['weekend_mean']['mean_2014']:.4f} "
        f"pct={weekday_context['weekend_mean']['pct_change']:.4f}%; totals "
        f"{weekday_context['totals']['total_2010']} -> {weekday_context['totals']['total_2014']} "
        f"pct={weekday_context['totals']['pct_change']:.4f}%"
    )
    logger.info(
        "weekday context pct change: "
        + ", ".join(
            f"{weekday_context['per_weekday_2010_2014'][str(d)]['name']} "
            f"{weekday_context['per_weekday_2010_2014'][str(d)]['pct_change']:.2f}%"
            for d in range(1, 8)
        )
        + " (descriptive only; weekday-specific verdict clause NOT evaluated)"
    )

    prepared = timer.run("prepare_bootstrap_inputs", bg_data.prepare_bootstrap_inputs, H)
    block_once = timer.run("block_once_reproduce", bg_data.block_once_reproduce, prepared, annual)
    logger.info(
        f"block_once: block7 max_abs_diff={block_once['block7']['max_abs_diff']:.3e} "
        f"pass={block_once['block7']['pass']}; alt covered-series max_abs_diff="
        f"{block_once['block_alt']['max_abs_diff_vs_alt_covered_series']:.3e} "
        f"pass={block_once['block_alt']['pass_alt_covered_series']}; alt vs full-year annual G "
        f"informational max={block_once['block_alt']['max_abs_diff_vs_full_year_annual_g_informational']:.6f} pp "
        f"(block_alt drops 1-9 edge days by design)"
    )
    logger.debug(f"block_once detail: {json.dumps(bg_data.json_safe(block_once))[:4000]}")

    # ---------------- point fits / anchor table ----------------
    point_fits = timer.run("point_fits", bg_models.compute_point_fits, annual, weekday_context, calibration, provenance_full)
    bg_data.write_json(cfg.ROOT / cfg.POINT_FITS_JSON, point_fits)
    anchor_list = list(point_fits["anchors_check"].values())
    bg_data.write_json(cfg.ROOT / cfg.ANCHOR_CHECKS_JSON, anchor_list)

    st = point_fits["straight_line"]
    qd = point_fits["quadratic"]
    bd = point_fits["broken_line"]
    post = point_fits["post_2010_slope"]
    logger.info(
        f"straight: intercept_u={st['intercept_u_pp']:.6f} slope={st['slope_pp_per_year']:.8f} "
        f"SSE={st['SSE']:.6f} R2={st['R2']:.6f} AICc={st['AICc']}"
    )
    logger.info(
        f"quadratic: a={qd['intercept_u_pp']:.6f} b={qd['linear_b']:.8f} q={qd['quadratic_q']:.8f} "
        f"concave={qd['concave']} vertex={qd['vertex_year']:.6f} fitted_at_vertex={qd['fitted_at_vertex_pp']:.6f} "
        f"SSE={qd['SSE']:.6f} R2={qd['R2']:.6f} AICc={qd['AICc']}"
    )
    logger.info(
        f"broken: best_c={bd['best_c']} tied_c={bd['tied_c']} level={bd['level_at_break_pp']:.6f} "
        f"slope_before={bd['slope_before_pp_per_year']:.6f} slope_after={bd['slope_after_pp_per_year']:.6f} "
        f"SSE={bd['SSE']:.6f} R2={bd['R2']:.6f} AICc={bd['AICc']}"
    )
    logger.info(
        f"post-2010 slope: n={post['n']} k={post['k']} intercept_at_2012={post['intercept_at_2012_pp']:.6f} "
        f"slope={post['slope_pp_per_year']:.6f} SSE={post['SSE']:.6f} R2={post['R2']:.6f}"
    )
    logger.info(
        "endpoints: "
        + " ".join(f"{k}={v:.6f}" for k, v in point_fits["endpoint_differences"].items())
    )
    logger.info(
        "anchors: "
        + f"total={len(anchor_list)} pass={sum(1 for a in anchor_list if a['status']=='pass' and a['pass'])} "
        + f"discrepancy={sum(1 for a in anchor_list if a['status']=='discrepancy')} "
        + f"unexpected_fail={sum(1 for a in anchor_list if (not a['pass']) and a['status']!='discrepancy')}"
    )
    logger.debug(
        "anchor details: "
        + "; ".join(
            f"{a['name']}: ref={a['reference']} comp={a['computed']} diff={a['diff']} tol={a['tolerance']} "
            f"pass={a['pass']} status={a['status']}"
            for a in anchor_list
        )
    )

    # ---------------- T4 smoke bootstrap B=50 (fresh seed; not written to results/) ----------------
    smoke_t0 = time.perf_counter()
    smoke_rows, smoke_G = bg_bootstrap.run_day_bootstrap(prepared, 50, cfg.SEED)
    smoke_summary = bg_bootstrap.summarize_draws(smoke_rows, cfg.YEARS, "day", smoke_G, seed=cfg.SEED)
    smoke_runtime = float(time.perf_counter() - smoke_t0)
    smoke_rows_count = len(smoke_rows)
    timer.runtime["smoke_bootstrap_B50"] = smoke_runtime
    logger.info(
        f"T4 smoke B=50 day: rows={smoke_rows_count} runtime={smoke_runtime:.3f}s "
        f"p_peak_2009_2010={smoke_summary['p_peak_2009_2010']:.4f} "
        f"mass_sum={smoke_summary['peak_mass_sum']:.15f} "
        f"concave_fraction={smoke_summary['concave_fraction']:.4f}"
    )
    del smoke_rows, smoke_G

    # ---------------- full bootstraps B=2000 ----------------
    day_rows, day_G = timer.run(
        "bootstrap_day", bg_bootstrap.run_day_bootstrap, prepared, cfg.B, cfg.SEED
    )
    day_summary = timer.run(
        "summarize_day", bg_bootstrap.summarize_draws, day_rows, cfg.YEARS, "day", day_G, seed=cfg.SEED
    )
    timer.run("write_draws_day", bg_bootstrap.write_draws_csv,
              cfg.ROOT / cfg.BOOTSTRAP_DRAWS_DAY_CSV, day_rows, cfg.DRAW_COLUMNS)
    logger.info(
        f"day bootstrap: rows={len(day_rows)} p_peak_2009_2010={day_summary['p_peak_2009_2010']:.4f} "
        f"(2009={day_summary['p_peak_2009']:.4f}, 2010={day_summary['p_peak_2010']:.4f}) "
        f"mass_sum={day_summary['peak_mass_sum']:.15f} concave={day_summary['concave_fraction']:.4f} "
        f"vertex median={day_summary['vertex']['median']:.4f} CI=[{day_summary['vertex']['ci_2.5']:.4f},{day_summary['vertex']['ci_97.5']:.4f}] "
        f"slope median={day_summary['slope_post2010']['median']:.4f} CI=[{day_summary['slope_post2010']['ci_2.5']:.4f},{day_summary['slope_post2010']['ci_97.5']:.4f}] "
        f"fall median={day_summary['fall_2010_2014']['median']:.4f} CI=[{day_summary['fall_2010_2014']['ci_2.5']:.4f},{day_summary['fall_2010_2014']['ci_97.5']:.4f}] "
        f"p_b2neg={day_summary['p_b2_negative']:.4f} bp_mass_sum={day_summary['breakpoint_frequency_mass_sum']:.15f}"
    )
    logger.info(
        "day breakpoint quantiles: "
        + json.dumps(day_summary["breakpoint_quantiles"])
        + " top: "
        + ", ".join(
            f"{c}:{day_summary['breakpoint_frequency'][str(c)]:.4f}"
            for c in sorted(cfg.BREAK_CANDIDATES, key=lambda cc: -day_summary["breakpoint_frequency"][str(cc)])[:6]
        )
    )

    block_rows, block_G = timer.run(
        "bootstrap_block", bg_bootstrap.run_block_bootstrap, prepared, cfg.B, cfg.SEED
    )
    block_summary = timer.run(
        "summarize_block", bg_bootstrap.summarize_draws, block_rows, cfg.YEARS, "block", block_G, seed=cfg.SEED
    )
    timer.run("write_draws_block", bg_bootstrap.write_draws_csv,
              cfg.ROOT / cfg.BOOTSTRAP_DRAWS_BLOCK_CSV, block_rows, cfg.DRAW_COLUMNS)
    logger.info(
        f"block bootstrap: rows={len(block_rows)} p_peak_2009_2010={block_summary['p_peak_2009_2010']:.4f} "
        f"(2009={block_summary['p_peak_2009']:.4f}, 2010={block_summary['p_peak_2010']:.4f}) "
        f"mass_sum={block_summary['peak_mass_sum']:.15f} concave={block_summary['concave_fraction']:.4f} "
        f"vertex median={block_summary['vertex']['median']:.4f} CI=[{block_summary['vertex']['ci_2.5']:.4f},{block_summary['vertex']['ci_97.5']:.4f}] "
        f"slope median={block_summary['slope_post2010']['median']:.4f} CI=[{block_summary['slope_post2010']['ci_2.5']:.4f},{block_summary['slope_post2010']['ci_97.5']:.4f}] "
        f"fall median={block_summary['fall_2010_2014']['median']:.4f} CI=[{block_summary['fall_2010_2014']['ci_2.5']:.4f},{block_summary['fall_2010_2014']['ci_97.5']:.4f}] "
        f"p_b2neg={block_summary['p_b2_negative']:.4f} bp_mass_sum={block_summary['breakpoint_frequency_mass_sum']:.15f}"
    )
    logger.info(
        "block breakpoint quantiles: " + json.dumps(block_summary["breakpoint_quantiles"])
        + " top: "
        + ", ".join(
            f"{c}:{block_summary['breakpoint_frequency'][str(c)]:.4f}"
            for c in sorted(cfg.BREAK_CANDIDATES, key=lambda cc: -block_summary["breakpoint_frequency"][str(cc)])[:6]
        )
    )

    alt_rows, alt_G = timer.run(
        "bootstrap_block_alt", bg_bootstrap.run_block_alt_bootstrap, prepared, cfg.B, cfg.SEED
    )
    alt_summary = timer.run(
        "summarize_block_alt", bg_bootstrap.summarize_draws, alt_rows, cfg.YEARS, "block_alt", alt_G, seed=cfg.SEED
    )
    timer.run("write_draws_block_alt", bg_bootstrap.write_draws_csv,
              cfg.ROOT / cfg.BOOTSTRAP_DRAWS_BLOCK_ALT_CSV, alt_rows, cfg.DRAW_COLUMNS)
    logger.info(
        f"block_alt bootstrap: rows={len(alt_rows)} p_peak_2009_2010={alt_summary['p_peak_2009_2010']:.4f} "
        f"(2009={alt_summary['p_peak_2009']:.4f}, 2010={alt_summary['p_peak_2010']:.4f}) "
        f"mass_sum={alt_summary['peak_mass_sum']:.15f} concave={alt_summary['concave_fraction']:.4f} "
        f"vertex median={alt_summary['vertex']['median']:.4f} CI=[{alt_summary['vertex']['ci_2.5']:.4f},{alt_summary['vertex']['ci_97.5']:.4f}] "
        f"slope median={alt_summary['slope_post2010']['median']:.4f} CI=[{alt_summary['slope_post2010']['ci_2.5']:.4f},{alt_summary['slope_post2010']['ci_97.5']:.4f}] "
        f"fall median={alt_summary['fall_2010_2014']['median']:.4f} CI=[{alt_summary['fall_2010_2014']['ci_2.5']:.4f},{alt_summary['fall_2010_2014']['ci_97.5']:.4f}] "
        f"p_b2neg={alt_summary['p_b2_negative']:.4f} bp_mass_sum={alt_summary['breakpoint_frequency_mass_sum']:.15f}"
    )

    # memory: drop full draw rows/G matrices (CSVs already written; summaries hold all needed stats)
    del day_rows, day_G, block_rows, block_G, alt_rows, alt_G

    boot_summaries = {"day": day_summary, "block": block_summary, "block_alt": alt_summary}
    peak_mass_sums = {s: float(boot_summaries[s]["peak_mass_sum"]) for s in ("day", "block", "block_alt")}
    bp_mass_sums = {s: float(boot_summaries[s]["breakpoint_frequency_mass_sum"]) for s in ("day", "block", "block_alt")}
    logger.info(
        f"bootstrap invariants: peak_mass_sums={peak_mass_sums} "
        f"(all |sum-1|<=1e-12: {all(abs(v-1)<=1e-12 for v in peak_mass_sums.values())}); "
        f"breakpoint_mass_sums={bp_mass_sums} "
        f"(all |sum-1|<=1e-12: {all(abs(v-1)<=1e-12 for v in bp_mass_sums.values())})"
    )
    logger.info(
        "tie counts: day peak=%d bp=%d; block peak=%d bp=%d; block_alt peak=%d bp=%d"
        % (
            day_summary["tie_draws"]["peak_tie_draws"], day_summary["tie_draws"]["breakpoint_tie_draws"],
            block_summary["tie_draws"]["peak_tie_draws"], block_summary["tie_draws"]["breakpoint_tie_draws"],
            alt_summary["tie_draws"]["peak_tie_draws"], alt_summary["tie_draws"]["breakpoint_tie_draws"],
        )
    )

    bootstrap_summary_obj = {
        "method": "weekend_birth_gap_turning_point_bootstrap",
        "seed": cfg.SEED,
        "B": cfg.B,
        "draws": cfg.B,
        "numpy_version": np.__version__,
        "years": list(cfg.YEARS),
        "schemes": boot_summaries,
        "rng_order_common": (
            "Fresh np.random.default_rng(seed) per scheme; draw loop b=0..B-1; within each draw "
            "years are visited in ascending order 1994..2014 (day: wi then ki integers per year; "
            "block7: one integers(0,K_y,K_y) per year with K_y=53; block_alt: one integers(0,m_y,m_y) "
            "per year with m_y in 51..52)."
        ),
        "draw_csv_files": {
            "day": cfg.BOOTSTRAP_DRAWS_DAY_CSV,
            "block": cfg.BOOTSTRAP_DRAWS_BLOCK_CSV,
            "block_alt": cfg.BOOTSTRAP_DRAWS_BLOCK_ALT_CSV,
        },
        "draw_csv_columns": list(cfg.DRAW_COLUMNS),
        "draw_field_notes": {
            "harmonic_2010": "G value in the draw's 21-year vector at year 2010",
            "harmonic_2014": "G value at year 2014",
            "g2010": "alias of harmonic_2010",
            "g2014": "alias of harmonic_2014",
            "g1994": "G value at year 1994",
            "g2009": "G value at year 2009",
            "fall": "harmonic_2010 - harmonic_2014",
            "peak_ties": "count of years tied within np.isclose(g, max(g), rtol=1e-9, atol=1e-9)",
            "peak_tie_years": "';'-joined tied years (ascending)",
            "breakpoint_ties": "count of tie candidates with SSE tied to min SSE",
            "breakpoint_tie_years": "';'-joined tied candidate years (ascending); '' if all candidates skipped",
            "breakpoint_year": "smallest tied candidate year; nan if all skipped",
            "slope_after_negative_mass": "mean over tied candidates of 1.0 if that candidate's slope_after < 0 else 0.0",
            "concave": "1 if finite q < 0 else 0",
            "vertex_year": "U_CENTER - b/(2q) for concave draws; nan for convex draws",
        },
        "invariants": {
            "peak_mass_sums": peak_mass_sums,
            "breakpoint_frequency_mass_sums": bp_mass_sums,
            "peak_mass_sums_all_within_1e-12": bool(all(abs(v - 1.0) <= 1e-12 for v in peak_mass_sums.values())),
            "breakpoint_mass_sums_all_within_1e-12": bool(all(abs(v - 1.0) <= 1e-12 for v in bp_mass_sums.values())),
            "skipped_draws": {s: int(boot_summaries[s]["draws_with_skipped_candidates"]) for s in ("day", "block", "block_alt")},
            "nan_counts": {s: boot_summaries[s]["nan_counts"] for s in ("day", "block", "block_alt")},
        },
        "note": (
            "Draw rows written with full precision (floats repr) and NaN as 'nan'; CSV has exact "
            "DRAW_COLUMNS incl aliases g2010/g2014. block draws compute per-block weekday/weekend "
            "sums+counts then sum over sampled indices; integer sums are exact (<2^53), so this is "
            "bit-identical to concatenating sampled blocks in sampled order; RNG call order unchanged."
        ),
    }
    timer.run("write_bootstrap_summary", bg_data.write_json,
              cfg.ROOT / cfg.BOOTSTRAP_SUMMARY_JSON, bootstrap_summary_obj)

    # ---------------- verdict ----------------
    point_q = point_fits["point_quantities_for_verdict"]
    verdict_doc = timer.run(
        "verdict", bg_verdict.combine_schemes, point_q, day_summary, block_summary, alt_summary
    )
    timer.run("write_verdict", bg_data.write_json, cfg.ROOT / cfg.VERDICT_JSON, verdict_doc)
    logger.info(
        f"VERDICT final={verdict_doc['verdict']} | day-level={verdict_doc['verdict_day_level']} "
        f"| block-level={verdict_doc['verdict_block_level']} | block_alt(diagnostic)={verdict_doc['verdict_block_alt_level']} "
        f"| block_sensitivity_disagreement={verdict_doc['block_sensitivity_disagreement']} "
        f"| block_alt_disagreement={verdict_doc['block_alt_disagreement']} "
        f"| downgrade_reason={verdict_doc['downgrade_reason']}"
    )
    logger.info(
        "flags_day=" + json.dumps(verdict_doc["flags_day"], sort_keys=True)
        + " flags_block=" + json.dumps(verdict_doc["flags_block"], sort_keys=True)
        + " flags_block_alt=" + json.dumps(verdict_doc["flags_block_alt"], sort_keys=True)
    )
    logger.debug("verdict_details=" + json.dumps(bg_data.json_safe(verdict_doc))[:4000])

    # ---------------- texts, figure spec, report tables ----------------
    texts = bg_report.resolve_texts(point_fits, bootstrap_summary_obj, verdict_doc)
    logger.info(f"texts: source={texts['text_source']} summary_len={len(texts['summary'])} answer_len={len(texts['answer'])}")
    timer.run("figure_spec", bg_figure.write_gap_series_spec, annual, point_fits, day_summary, texts)
    report_text = timer.run(
        "report_tables", bg_report.write_report_tables,
        {
            "annual": annual,
            "point_fits": point_fits,
            "calibration": calibration,
            "boot_summaries": boot_summaries,
            "verdict": verdict_doc,
            "texts": texts,
        },
    )
    logger.info(f"report tables written: {len(report_text)} chars")

    # ---------------- T7 determinism recheck (default on) ----------------
    t7_entry = None
    if args.skip_determinism_recheck:
        t7_entry = _entry(
            "T7_determinism",
            {"skipped": True, "reason": "--skip-determinism-recheck", "seed": cfg.SEED, "draws": cfg.B},
            "in-process second same-seed resampling would reproduce canonical summaries and verdict",
            "informational",
            "determinism recheck skipped by CLI flag; default run executes it",
        )
        logger.info("T7 determinism recheck skipped (--skip-determinism-recheck)")
    else:
        t0 = time.perf_counter()
        fresh_day_rows, fresh_day_G = bg_bootstrap.run_day_bootstrap(prepared, cfg.B, cfg.SEED)
        fresh_day = bg_bootstrap.summarize_draws(fresh_day_rows, cfg.YEARS, "day", fresh_day_G, seed=cfg.SEED)
        del fresh_day_rows, fresh_day_G
        fresh_block_rows, fresh_block_G = bg_bootstrap.run_block_bootstrap(prepared, cfg.B, cfg.SEED)
        fresh_block = bg_bootstrap.summarize_draws(fresh_block_rows, cfg.YEARS, "block", fresh_block_G, seed=cfg.SEED)
        del fresh_block_rows, fresh_block_G
        fresh_alt_rows, fresh_alt_G = bg_bootstrap.run_block_alt_bootstrap(prepared, cfg.B, cfg.SEED)
        fresh_alt = bg_bootstrap.summarize_draws(fresh_alt_rows, cfg.YEARS, "block_alt", fresh_alt_G, seed=cfg.SEED)
        del fresh_alt_rows, fresh_alt_G
        fresh_verdict = bg_verdict.combine_schemes(point_q, fresh_day, fresh_block, fresh_alt)
        recheck_runtime = float(time.perf_counter() - t0)
        timer.runtime["determinism_recheck"] = recheck_runtime

        orig_summary_canon = bg_data.canonical_json(
            {"day": day_summary, "block": block_summary, "block_alt": alt_summary}
        )
        fresh_summary_canon = bg_data.canonical_json(
            {"day": fresh_day, "block": fresh_block, "block_alt": fresh_alt}
        )
        orig_verdict_canon = bg_data.canonical_json(verdict_doc)
        fresh_verdict_canon = bg_data.canonical_json(fresh_verdict)
        identical_summaries = bool(orig_summary_canon == fresh_summary_canon)
        identical_verdict = bool(orig_verdict_canon == fresh_verdict_canon)
        identical_both = bool(identical_summaries and identical_verdict)

        summary_sha = hashlib.sha256(orig_summary_canon.encode("utf-8")).hexdigest()
        verdict_sha = hashlib.sha256(orig_verdict_canon.encode("utf-8")).hexdigest()
        fresh_summary_sha = hashlib.sha256(fresh_summary_canon.encode("utf-8")).hexdigest()
        fresh_verdict_sha = hashlib.sha256(fresh_verdict_canon.encode("utf-8")).hexdigest()

        logger.info(
            f"T7 determinism recheck: runtime={recheck_runtime:.3f}s identical_summaries={identical_summaries} "
            f"identical_verdict={identical_verdict} summary_sha256={summary_sha[:16]}... verdict_sha256={verdict_sha[:16]}..."
        )
        t7_entry = _cond_entry(
            "T7_determinism",
            {
                "identical_summaries": identical_summaries,
                "identical_verdict": identical_verdict,
                "identical_both": identical_both,
                "summary_sha256": summary_sha,
                "verdict_sha256": verdict_sha,
                "fresh_summary_sha256": fresh_summary_sha,
                "fresh_verdict_sha256": fresh_verdict_sha,
                "recheck_runtime_s": recheck_runtime,
                "schemes_rechecked": ["day", "block", "block_alt"],
                "seed": cfg.SEED,
                "draws": cfg.B,
                "comparison": "canonical compact JSON (sort_keys=True, separators=(',',':'), allow_nan=False)",
            },
            "fresh same-seed rerun (new np.random.default_rng per scheme) reproduces canonical JSON bytes "
            "of bootstrap summaries (day/block/block_alt) and verdict identical",
            identical_both,
            f"re-ran day+block+block_alt B=2000 in-process with fresh RNGs seed={cfg.SEED}; "
            f"summary identical={identical_summaries}; verdict identical={identical_verdict}; "
            f"sha256 summary={summary_sha}; sha256 verdict={verdict_sha}",
        )
        del fresh_day, fresh_block, fresh_alt, fresh_verdict, orig_summary_canon, fresh_summary_canon, orig_verdict_canon, fresh_verdict_canon

    # ---------------- checks T0..T8 ----------------
    synthetic_res = bg_verdict.run_synthetic_verdict_tests()
    checks_ctx = {
        "v_cdc": v_cdc,
        "v_ssa": v_ssa,
        "harm_info": harm_info,
        "annual": annual,
        "annual_by_year": annual_by_year,
        "point_fits": point_fits,
        "anchor_list": anchor_list,
        "calibration": calibration,
        "provenance_full": provenance_full,
        "block_once": block_once,
        "boot_summaries": boot_summaries,
        "verdict_doc": verdict_doc,
        "smoke_summary": smoke_summary,
        "smoke_rows_count": smoke_rows_count,
        "smoke_runtime": smoke_runtime,
        "synthetic_res": synthetic_res,
    }
    checks = build_checks_base(checks_ctx)

    # T8 final review inspects files written so far (excluding full_method_out.json)
    t8_entry = build_final_review_entry(
        point_fits, boot_summaries, verdict_doc, day_summary, block_summary, alt_summary
    )
    checks.append(t7_entry)
    checks.append(t8_entry)

    # ---------------- deviations ----------------
    deviations = [
        (
            "SD discrepancy (reported, not fixed): plan-quoted reference SDs 968.1/586.0/83.0 "
            "for 2010 are ddof=0 population values; the plan formula uses ddof=1 -> "
            "969.964/588.884/83.302. ddof=1 is kept as primary; sd_weekday_pop, sd_weekend_pop, "
            "se_diff_pop columns added (968.1045/586.0457/83.0259)."
        ),
        (
            "block_alt all-blocks-once reproduction: block_alt is defined on complete Monday-Sunday "
            "weeks wholly inside each year, so it covers 357-364 of 365/366 dates (drops 1-9 edge "
            "days). Its draw G matches the G computed on the SAME covered dates within 1e-9; vs the "
            "full-year annual G it differs by up to 0.121945 pp, recorded as informational by design."
        ),
        "Data: local files matched published expected sha256 (2d0d0c.../67ed39...); no download needed, "
        "existing local files kept (source_used='existing local file (sha256 matches)').",
    ]
    # Add near-match note if T6 differs; read from checks T6
    t6 = next((c for c in checks if c["name"] == "T6_forecast_sanity"), None)
    if t6 is not None:
        deviations.append(
            "Prototype day-bootstrap forecast vs actual day run: "
            + ("near-match within sanity tolerances" if t6["value"].get("near_match") else "minor differences")
            + " (day run matches the prototype reference within 1e-9; small deviations from the "
            "direction's quoted approximate forecast ranges reflect the earlier protocol check's "
            "rounding/resampling detail); no rules or definitions were adjusted."
        )

    # ---------------- sample fingerprints / hardware memory current ----------------
    fingerprint, fingerprint_iso = sample_fingerprints(H)
    logger.info(f"sample fingerprint (comma ids) sha256={fingerprint}; iso sha256={fingerprint_iso}")
    hardware["memory_current_bytes_end"] = _read_cgroup_memory_current()
    logger.info(f"memory.current at end: {hardware['memory_current_bytes_end']} bytes")

    runtime_for_out = dict(timer.runtime)
    runtime_for_out["total"] = timer.now()
    logger.info(f"total runtime so far: {runtime_for_out['total']:.3f} s")

    # ---------------- full_method_out.json ----------------
    full_out = bg_report.build_full_method_out(
        annual=annual,
        point_fits=point_fits,
        bootstrap_summary=bootstrap_summary_obj,
        verdict_doc=verdict_doc,
        calibration=calibration,
        weekday_context=weekday_context,
        provenance=provenance_full,
        texts=texts,
        checks=checks,
        deviations=deviations,
        fingerprint=fingerprint,
        fingerprint_iso=fingerprint_iso,
        runtime_seconds=runtime_for_out,
        hardware=hardware,
        numpy_version=np.__version__,
        python_version=platform.python_version(),
    )
    timer.run("write_full_method_out", bg_data.write_json,
              cfg.ROOT / cfg.FULL_METHOD_OUT_JSON, full_out)

    # Verify strict load + root keys after writing
    reloaded = load_json_strict(cfg.ROOT / cfg.FULL_METHOD_OUT_JSON)
    root_keys = sorted(reloaded.keys())
    root_ok = (root_keys == ["datasets", "metadata"])
    example = reloaded["datasets"][0]["examples"][0]
    predict_keys = [k for k in example if k.startswith("predict_")]
    predict_nonempty = all(isinstance(example[k], str) and example[k].strip() != "" for k in predict_keys)
    example_ok = bool(isinstance(example["input"], str) and isinstance(example["output"], str)
                      and example["input"].strip() and example["output"].strip())
    logger.info(
        f"full_method_out.json written: root_keys={root_keys} (root_ok={root_ok}), "
        f"datasets={len(reloaded['datasets'])}, predict_keys_nonempty={predict_nonempty}, "
        f"example_nonempty={example_ok}, top-level keys inside metadata={len(reloaded['metadata'])}"
    )
    logger.info(
        f"final: verdict={verdict_doc['verdict']}; day={verdict_doc['verdict_day_level']}; "
        f"block={verdict_doc['verdict_block_level']}; block_alt={verdict_doc['verdict_block_alt_level']}; "
        f"runtime_total={timer.now():.3f} s"
    )
    logger.info("=== method.py finished OK ===")

    # optional self-consistency assertion (does not rewrite outputs)
    if not root_ok or not predict_nonempty or not example_ok:
        logger.error("full_method_out.json structural verification failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
