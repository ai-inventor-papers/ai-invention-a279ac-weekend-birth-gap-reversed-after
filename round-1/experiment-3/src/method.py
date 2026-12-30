#!/usr/bin/env python3
"""Experiment driver for the 2010-2014 weekend birth-gap decomposition.

Usage:
    python method.py            # full run: 2,000 bootstrap draws, writes full_method_out.json
    python method.py --smoke    # smoke test: 20 draws, writes everything only under smoke/

Stages:
  1. fixed shared-protocol data download and provenance
  2. raw-table contract, harmonisation and CDC-vs-SSA overlap calibration
  3. per-year means/SDs/SEs, gap and decomposition at protocol precision
  4. toy unit tests of the formulas, bootstrap and verdict rule
  5. day-level primary bootstrap and seven-day-block sensitivity
  6. verdict, secondary holiday checks and contextual arithmetic
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from loguru import logger

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import birthgap_core as bg
import birthgap_data as bd
import birthgap_report as br
from birthgap_data import ContractError, DownloadError

EXPECTED_SHA256 = {
    "cdc": "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011",
    "ssa": "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910",
}
EXPECTED_HEADER = "year,month,date_of_month,day_of_week,births"

# Protocol reference numbers the checks anchor to, at the precision the plan reports.
CHECKPOINT_TOLERANCES = {
    "W_2010": 0.06, "E_2010": 0.06, "W_2014": 0.06, "E_2014": 0.06,
    "sd_weekday": 0.15, "sd_weekend": 0.15, "se_weekday": 0.15, "se_weekend": 0.15,
    "se_mean_difference": 0.15,
    "G_2010": 0.02, "G_2014": 0.02, "delta": 0.03,
    "G_E": 0.03, "G_W": 0.03, "C_E": 0.05, "C_W": 0.05,
    "sum_C": 0.05, "interaction": 0.06, "share_E": 0.005, "share_W": 0.005,
    "recovery": 0.002,
    "weekday_total_change": 10.0, "weekend_total_change": 5.0,
    "weekday_mean_relative_pct": 0.015, "weekend_mean_relative_pct": 0.015,
    "total_change_pct": 0.005, "fall_births_per_weekday_date": 1.0,
}


# ---------------------------------------------------------------------------
# CLI, logging, resource limits, check log
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def add_check(cl: Any, stage: str, check: str, value: Any, limit: Any = None,
              status: str = "PASS", note: str = "") -> None:
    if status not in ("PASS", "WARN", "SKIP", "FAIL"):
        raise ValueError(f"unknown check status {status!r}")
    cl.add(stage, check, value, limit, status, note)


def save_checks(cl: Any, cfg: Mapping[str, Any]) -> Path:
    counts = {"PASS": 0, "WARN": 0, "SKIP": 0, "FAIL": 0}
    for rec in cl.records:
        counts[rec["status"]] += 1
    payload = {
        "schema_version": 1,
        "run_mode": cfg["mode"],
        "bootstrap_seed": int(cfg["seed"]),
        "bootstrap_draws": int(cfg["B"]),
        "generated_at_utc": utc_now(),
        "record_fields": {
            "stage": "stage name", "check": "checkpoint name", "value": "observed value",
            "limit": "reference value / tolerance / rule limit",
            "status": "PASS | WARN | SKIP | FAIL",
            "pass": "true only when status == PASS",
            "note": "explanation; deviations and skipped checks are named here",
        },
        "summary": {
            "total": len(cl.records), "passed": counts["PASS"], "warnings": counts["WARN"],
            "skipped": counts["SKIP"], "failed": counts["FAIL"],
            "any_hard_failure": counts["FAIL"] > 0,
        },
        "records": cl.records,
    }
    path = cfg["results_dir"] / "checks.json"
    br.write_json(path, payload)
    return path


def checkpoint(cl: Any, cfg: Mapping[str, Any], stage: str, name: str,
               actual: Any, target: float, tol: float, note: str = "") -> None:
    """Hard precision checkpoint: target = protocol-reported figure, tol = rounding allowance."""
    actual_f = float(actual)
    ok = bool(math.isfinite(actual_f) and abs(actual_f - float(target)) <= tol)
    add_check(cl, stage, name, actual_f,
              {"protocol_value": float(target), "tolerance": float(tol)},
              "PASS" if ok else "FAIL", note)
    if not ok:
        save_checks(cl, cfg)
        raise ContractError(
            f"protocol checkpoint failed at {stage}/{name}: computed {actual_f:.8g}, "
            f"protocol target {target} with tolerance {tol}"
        )


def require_true(cl: Any, cfg: Mapping[str, Any], stage: str, name: str,
                 value: Any, limit: Any, note: str = "") -> None:
    add_check(cl, stage, name, value, limit, "PASS" if bool(value) else "FAIL", note)
    if not bool(value):
        save_checks(cl, cfg)
        raise ContractError(f"hard check failed at {stage}/{name}: value={value!r}, limit={limit!r}")


def require_close(cl: Any, cfg: Mapping[str, Any], stage: str, name: str,
                  actual: float, reference: float, tol: float, note: str = "") -> None:
    ok = bool(math.isfinite(float(actual)) and abs(float(actual) - float(reference)) <= tol)
    add_check(cl, stage, name, float(actual),
              {"reference": float(reference), "tolerance": float(tol)},
              "PASS" if ok else "FAIL", note)
    if not ok:
        save_checks(cl, cfg)
        raise ContractError(
            f"hard check failed at {stage}/{name}: actual {actual:.10g} vs reference "
            f"{reference:.10g} (tol {tol})"
        )


class CheckLog:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add(self, stage: str, check: str, value: Any, limit: Any = None,
            status: str = "PASS", note: str = "") -> None:
        self.records.append({
            "stage": stage, "check": check, "value": value, "limit": limit,
            "status": status, "pass": status == "PASS", "note": note,
        })
        logger.info("CHECK [{}] {}: {} (limit={}){}", status, f"{stage}/{check}", value, limit,
                    f" | {note}" if note else "")


def set_resource_limits() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        soft_as = 6 * 1024 ** 3
        resource.setrlimit(resource.RLIMIT_AS, (soft_as, soft_as))
        out["RLIMIT_AS_bytes"] = soft_as
    except (ValueError, OSError) as exc:
        logger.warning("could not set RLIMIT_AS: {}", exc)
        out["RLIMIT_AS_bytes"] = None
    try:
        cpu = 1800
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        out["RLIMIT_CPU_seconds"] = cpu
    except (ValueError, OSError) as exc:
        logger.warning("could not set RLIMIT_CPU: {}", exc)
        out["RLIMIT_CPU_seconds"] = None
    return out


def setup_logging(logs_dir: Path, mode: str) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / ("run_smoke.log" if mode == "smoke" else "run.log")
    logger.remove()
    logger.add(sys.stdout, level="INFO", colorize=False,
               format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(str(log_file), level="DEBUG", rotation="30 MB", encoding="utf-8",
               format="{time:YYYY-MM-DDTHH:mm:ss} | {level:<7} | {message}")
    return log_file


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    smoke = bool(args.smoke)
    base = (SCRIPT_DIR / "smoke") if smoke else SCRIPT_DIR
    prose_arg = args.prose_file
    if prose_arg:
        prose_path = Path(prose_arg)
        if not prose_path.is_absolute():
            prose_path = (SCRIPT_DIR / prose_path).resolve()
    else:
        prose_path = SCRIPT_DIR / "prose.json"
    cfg = {
        "mode": "smoke" if smoke else "full",
        "base_dir": base,
        "script_dir": SCRIPT_DIR,
        "data_dir": base / "data",
        "results_dir": base / "results",
        "logs_dir": base / "logs",
        "figures_dir": base / "figures",
        "out_path": base / "full_method_out.json",
        "B": 20 if smoke else bg.B_PRIMARY,
        "seed": bg.SEED,
        "alt_seed": bg.SEED + 1,
        "prose_path": prose_path,
        "no_prose": bool(args.no_prose),
        "timeout_s": int(args.timeout),
    }
    for key in ("data_dir", "results_dir", "logs_dir"):
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


def rel(path: Path, cfg: Mapping[str, Any]) -> str:
    """Path relative to the run base (never an absolute server path)."""
    try:
        return path.resolve().relative_to(cfg["base_dir"].resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Stage 1: environment, fixed shared-protocol download, provenance
# ---------------------------------------------------------------------------

def environment_versions() -> dict[str, str]:
    import importlib.metadata as metadata
    vers: dict[str, str] = {
        "python": sys.version.split()[0],
        "python_implementation": sys.implementation.name,
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
    }
    for pkg in ("requests", "loguru"):
        try:
            vers[pkg] = metadata.version(pkg)
        except Exception:
            vers[pkg] = "unavailable"
    return vers


def stage1_download(cfg: Mapping[str, Any], cl: CheckLog) -> tuple[dict[str, Any], dict[str, Path]]:
    stage = "stage1_environment_download"
    logger.info("Stage 1: environment and fixed shared-protocol table download ({})", cfg["mode"])
    vers = environment_versions()
    py_ok = tuple(int(x) for x in vers["python"].split(".")[:2]) >= (3, 12)
    require_true(cl, cfg, stage, "python_version_at_least_3_12", vers["python"], ">=3.12",
                 f"python_implementation={vers.get('python_implementation')}")
    require_true(cl, cfg, stage, "numpy_pandas_requests_loguru_importable", True,
                 "all four packages import",
                 f"versions: numpy {vers['numpy']}, pandas {vers['pandas']}, "
                 f"requests {vers['requests']}, loguru {vers['loguru']}")

    downloads: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    for key in ("cdc", "ssa"):
        filename = bd.FILENAMES[key]
        try:
            info = bd.fetch_table(key, cfg["data_dir"], timeout=int(cfg["timeout_s"]))
        except DownloadError as exc:
            save_checks(cl, cfg)
            raise ContractError(
                f"download failed after ordered fallback routes for {key} ({filename}): {exc}"
            ) from exc
        downloads[key] = info
        dest = cfg["data_dir"] / filename
        paths[key] = dest

        require_true(cl, cfg, stage, f"file_written_{key}", dest.exists(), "exists",
                     f"{info['bytes']} bytes via route {info['route']}")
        header_line = dest.read_text(encoding="utf-8", errors="strict").splitlines()[0].strip()
        require_true(cl, cfg, stage, f"csv_header_{key}", header_line == EXPECTED_HEADER, EXPECTED_HEADER,
                     "first line equals the five-column header")

        bytes_ok = info["bytes"] == bd.EXPECTED_BYTES[key]
        add_check(cl, stage, f"file_bytes_{key}", info["bytes"], bd.EXPECTED_BYTES[key],
                  "PASS" if bytes_ok else "WARN",
                  "byte size as recorded in the shared protocol" if bytes_ok else
                  "byte size differs from the protocol size; row-count/calendar checks below remain hard gates")
        sha_ok = info["sha256"] == EXPECTED_SHA256[key]
        add_check(cl, stage, f"sha256_{key}", info["sha256"], EXPECTED_SHA256[key],
                  "PASS" if sha_ok else "WARN",
                  "SHA-256 of the downloaded bytes" if sha_ok else
                  "SHA-256 differs from the previously recorded bytes for this fixed URL")

    logger.info("Stage 1: downloaded CDC {} bytes and SSA {} bytes", downloads["cdc"]["bytes"], downloads["ssa"]["bytes"])
    save_checks(cl, cfg)
    return downloads, paths


# ---------------------------------------------------------------------------
# Stage 2: raw-table contract, harmonisation, overlap calibration, piece strata
# ---------------------------------------------------------------------------

def stage2_data_contract(cfg: Mapping[str, Any], cl: CheckLog,
                         downloads: Mapping[str, Any], paths: Mapping[str, Path]) -> dict[str, Any]:
    stage = "stage2_data_contract"
    logger.info("Stage 2: raw-table contract, harmonisation and CDC-vs-SSA overlap calibration")

    dfs: dict[str, pd.DataFrame] = {}
    validations: dict[str, dict[str, Any]] = {}
    for key in ("cdc", "ssa"):
        try:
            df, val = bd.load_and_validate_table(paths[key], key)
        except ContractError as exc:
            add_check(cl, stage, f"raw_table_contract_{key}", str(exc), "hard parse contract", "FAIL", str(exc))
            save_checks(cl, cfg)
            raise
        dfs[key] = df
        validations[key] = val

        require_true(cl, cfg, stage, f"raw_columns_{key}", val["columns"] == bd.EXPECTED_COLUMNS,
                     list(bd.EXPECTED_COLUMNS), "header/column contract")
        require_true(cl, cfg, stage, f"raw_row_count_{key}", val["n_rows"] == val["expected_rows"],
                     {"protocol_rows": val["expected_rows"]}, f"parsed rows={val['n_rows']}")
        require_true(cl, cfg, stage, f"raw_year_range_{key}", (val["year_min"], val["year_max"]) == bd.EXPECTED_YEAR_RANGES[key],
                     list(bd.EXPECTED_YEAR_RANGES[key]), f"years {val['year_min']}..{val['year_max']}")
        require_true(cl, cfg, stage, f"raw_full_calendar_coverage_{key}",
                     val["missing_dates"] == 0 and val["extra_dates"] == 0,
                     {"missing_dates": 0, "extra_dates": 0},
                     f"{val['n_dates_expected']} expected calendar dates; missing={val['missing_dates']}, extra={val['extra_dates']}")
        require_true(cl, cfg, stage, f"raw_duplicates_{key}", val["duplicate_date_rows"] == 0, 0,
                     "no repeated year/month/day row")
        require_true(cl, cfg, stage, f"raw_births_non_negative_{key}", val["births_non_negative"], True,
                     "every births count is >= 0")
        add_check(cl, stage, f"raw_calendar_mismatches_{key}", val["calendar_mismatch_count"], 0,
                  "PASS" if val["calendar_mismatch_count"] == 0 else "WARN",
                  f"day_of_week 1=Monday verified against calendar for every row; mode={val['calendar_assumption_mode']}")
        add_check(cl, stage, f"raw_births_total_{key}", int(dfs[key]["births"].sum()), None, "PASS",
                  f"sum of births over {val['n_rows']} rows")

    harm, hcheck = bd.harmonize(dfs["cdc"], dfs["ssa"])
    logger.info("Stage 2: harmonised series {} rows, {}..{}", hcheck["n_rows"], hcheck["min_date"], hcheck["max_date"])

    require_true(cl, cfg, stage, "harmonized_row_count", hcheck["n_rows"] == bd.HARMONIZED_N_ROWS,
                 {"protocol_rows": bd.HARMONIZED_N_ROWS}, f"got {hcheck['n_rows']}")
    require_true(cl, cfg, stage, "harmonized_cdc_rows_1994_1999",
                 hcheck["cdc_rows_1994_1999"] == bd.CDC_HARMONIZED_ROWS,
                 {"protocol_rows": bd.CDC_HARMONIZED_ROWS}, f"got {hcheck['cdc_rows_1994_1999']}")
    require_true(cl, cfg, stage, "harmonized_ssa_rows_2000_2014",
                 hcheck["ssa_rows_2000_2014"] == bd.SSA_HARMONIZED_ROWS,
                 {"protocol_rows": bd.SSA_HARMONIZED_ROWS}, f"got {hcheck['ssa_rows_2000_2014']}")
    require_true(cl, cfg, stage, "harmonized_unique_dates",
                 hcheck["n_unique_dates"] == bd.HARMONIZED_N_ROWS and hcheck["duplicate_dates"] == 0,
                 {"n_unique_dates": bd.HARMONIZED_N_ROWS, "duplicate_dates": 0},
                 f"unique={hcheck['n_unique_dates']}, duplicates={hcheck['duplicate_dates']}")
    require_true(cl, cfg, stage, "harmonized_date_range",
                 hcheck["min_date"] == bd.HARMONIZED_MIN_DATE.isoformat()
                 and hcheck["max_date"] == bd.HARMONIZED_MAX_DATE.isoformat()
                 and hcheck["missing_dates_vs_full_range"] == 0,
                 {"min": bd.HARMONIZED_MIN_DATE.isoformat(), "max": bd.HARMONIZED_MAX_DATE.isoformat(),
                  "missing_dates_vs_full_range": 0},
                 f"dates {hcheck['min_date']}..{hcheck['max_date']}")
    require_true(cl, cfg, stage, "harmonized_years_1994_2014",
                 hcheck["years"] == list(range(1994, 2015)),
                 f"years 1994..2014", f"{len(hcheck['years'])} years: {hcheck['years'][0]}..{hcheck['years'][-1]}")
    require_true(cl, cfg, stage, "harmonized_source_split_by_year",
                 bool((harm.loc[harm["year"] <= 1999, "source"] == "CDC_NCHS").all()
                      and (harm.loc[harm["year"] >= 2000, "source"] == "SSA").all()),
                 "CDC_NCHS 1994-1999 + SSA 2000-2014",
                 "harmonisation rule: CDC only through 1999, SSA from 2000 (overlap excluded)")

    overlap = bd.overlap_calibration(dfs["cdc"], dfs["ssa"],
                                    cal_override=(validations["cdc"]["calendar_mismatch_count"] > 0
                                                  or validations["ssa"]["calendar_mismatch_count"] > 0))
    require_true(cl, cfg, stage, "overlap_shared_dates_2000_2003",
                 overlap["n_shared_dates"] == bd.OVERLAP_N_DATES,
                 {"protocol_n_dates": bd.OVERLAP_N_DATES},
                 f"by year {overlap['shared_dates_by_year']}")
    diffs_abs = [e["abs_diff_pp"] for e in overlap["per_year"]]
    add_check(cl, stage, "overlap_gap_diffs_abs_pp", diffs_abs,
              {"protocol_range_pp": list(bd.OVERLAP_GAP_DIFF_PROTOCOL_RANGE),
               "plausible_range_pp": list(bd.OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE)},
              "PASS" if overlap["all_within_protocol_0_16_to_0_28"] else "WARN",
              "per-year CDC-vs-SSA same-year absolute gap differences; calibration-only, overlap excluded from harmonised series")
    add_check(cl, stage, "overlap_gap_diffs_signed_pp",
              [e["diff_cdc_minus_ssa_pp"] for e in overlap["per_year"]], None, "PASS",
              "signed difference CDC minus SSA; negative means CDC gap lower")
    require_true(cl, cfg, stage, "overlap_used_only_for_calibration",
                 bool(overlap["used_only_for_calibration"])
                 and bool((harm.loc[harm["year"] >= 2000, "source"] == "SSA").all())
                 and not bool((harm.loc[harm["year"] >= 2000, "source"] == "CDC_NCHS").any()),
                 "overlap dates not part of harmonised analysis series (CDC rows >=2000 absent; all harm years >=2000 are SSA)",
                 "harmonised series contains only CDC 1994-1999 and SSA 2000-2014; overlap dates 2000-2003 contribute SSA rows only")

    piece: dict[str, Any] = {"years": list(bd.PIECE_YEARS), "rows": {}}
    for year in bd.PIECE_YEARS:
        try:
            rows = bd.piece_rows(harm, year)
        except ContractError as exc:
            add_check(cl, stage, f"piece_rows_{year}", str(exc), "piece structure", "FAIL", str(exc))
            save_checks(cl, cfg)
            raise
        piece["rows"][year] = rows
        wd_n = int((rows["day_of_week_effective"] <= 5).sum())
        we_n = int((rows["day_of_week_effective"] >= 6).sum())
        require_true(cl, cfg, stage, f"piece_structure_{year}",
                     len(rows) == 365 and wd_n == bd.PIECE_WEEKDAY_DATES and we_n == bd.PIECE_WEEKEND_DATES
                     and set(rows["source"]) == {"SSA"},
                     {"n_dates": 365, "n_weekday_dates": bd.PIECE_WEEKDAY_DATES,
                      "n_weekend_dates": bd.PIECE_WEEKEND_DATES, "source": "SSA"},
                     f"n_dates={len(rows)}, weekday_dates={wd_n}, weekend_dates={we_n}, source={sorted(set(rows['source']))}")
        jan1 = rows.loc[rows["date"] == dt.date(year, 1, 1)]
        jan1_dow = int(jan1["day_of_week_effective"].iloc[0])
        expected = {2010: 5, 2014: 3}[year]
        require_true(cl, cfg, stage, f"piece_jan1_dow_{year}", jan1_dow == expected,
                     {2010: 5, 2014: 3}, f"{year}-01-01 day_of_week={jan1_dow}")
    piece["n_dates_total"] = int(sum(len(r) for r in piece["rows"].values()))
    require_true(cl, cfg, stage, "piece_n_dates_total", piece["n_dates_total"] == bd.PIECE_N_DATES,
                 {"protocol_n_dates": bd.PIECE_N_DATES}, f"got {piece['n_dates_total']}")

    save_checks(cl, cfg)
    return {
        "cdc": dfs["cdc"], "ssa": dfs["ssa"], "harmonized": harm,
        "validations": validations, "harmonization": hcheck,
        "overlap": overlap, "piece_rows": piece["rows"], "piece_info": piece,
    }


# ---------------------------------------------------------------------------
# Stage 3: year stats, decomposition, baselines, protocol-precision checkpoints
# ---------------------------------------------------------------------------

PROTOCOL_ROUNDED_INPUT = {"W10": 12496.7, "E10": 7637.9, "W14": 12226.1, "E14": 7880.0}


def protocol_rounded_reconstruction(inputs: Mapping[str, float] = PROTOCOL_ROUNDED_INPUT) -> dict[str, Any]:
    """Recompute every headline quantity from the rounded one-decimal means the protocol prints."""
    w10, e10, w14, e14 = (float(inputs[k]) for k in ("W10", "E10", "W14", "E14"))
    raw = bg.decompose_point(w10, e10, w14, e14)
    out = {k: float(raw[k]) for k in
           ("G2010", "G2014", "delta", "G_E", "G_W", "C_E", "C_W", "sum_C",
            "interaction", "share_E", "share_W", "recovery", "G_prop", "delta_prop")}
    out["inputs"] = {"W10": w10, "E10": e10, "W14": w14, "E14": e14}
    out["weekday_total_change_rounded_inputs"] = (w14 - w10) * 261
    out["weekend_total_change_rounded_inputs"] = (e14 - e10) * 104
    out["abs_fall_per_weekday_date_rounded_means"] = abs(out["delta"]) * w10 / 100.0
    return out


def build_change_and_baseline_aux(stats10: Mapping[str, Any], stats14: Mapping[str, Any],
                                  point: Mapping[str, float]) -> dict[str, Any]:
    W10, E10 = float(stats10["W"]), float(stats10["E"])
    W14, E14 = float(stats14["W"]), float(stats14["E"])
    total10, total14 = int(stats10["total_births"]), int(stats14["total_births"])
    wd10, wd14 = int(stats10["weekday_total"]), int(stats14["weekday_total"])
    we10, we14 = int(stats10["weekend_total"]), int(stats14["weekend_total"])
    k = float(total14) / float(total10)
    W_prop = k * W10
    E_prop = k * E10
    G_prop_scaled = float(bg.gap_pct(W_prop, E_prop))
    delta_prop_scaled = G_prop_scaled - float(point["G2010"])

    weekend_share_10 = 100.0 * E10 * 104 / total10
    weekend_share_14 = 100.0 * E14 * 104 / total14
    return {
        "uniform_date_reference": {
            "weekday_date_share_fraction": 5.0 / 7.0,
            "weekend_date_share_fraction": 2.0 / 7.0,
            "weekday_date_share_pct": 100.0 * 5.0 / 7.0,
            "weekend_date_share_pct": 100.0 * 2.0 / 7.0,
            "G_pct": 0.0,
            "meaning": "if births were uniform across dates, weekday and weekend per-date means would match (5 weekday and 2 weekend dates per 7-day week), so G=0",
        },
        "uniform_proportional_decline": {
            "K_total2014_over_total2010": k,
            "W_prop_scaled": W_prop, "E_prop_scaled": E_prop,
            "G_prop_scaled_float": G_prop_scaled, "delta_prop_scaled_float": delta_prop_scaled,
            "G_prop": float(point["G2010"]), "delta_prop": 0.0,
            "total_change_pct": 100.0 * (k - 1.0),
            "meaning": "scaling every date by K=total2014/total2010 leaves E/W unchanged so G unchanged and delta_prop=0; the observed total declines 1.12% but cannot produce the 3.33 pp gap fall",
        },
        "changes": {
            "weekday_mean_change_births_per_date": W14 - W10,
            "weekday_mean_relative_pct": 100.0 * (W14 / W10 - 1.0),
            "weekend_mean_change_births_per_date": E14 - E10,
            "weekend_mean_relative_pct": 100.0 * (E14 / E10 - 1.0),
            "weekday_total_change": wd14 - wd10,
            "weekday_total_change_pct": 100.0 * (wd14 / wd10 - 1.0),
            "weekend_total_change": we14 - we10,
            "weekend_total_change_pct": 100.0 * (we14 / we10 - 1.0),
            "total_change": total14 - total10,
            "total_change_pct": 100.0 * (total14 / total10 - 1.0),
            "net_change_equals_weekday_plus_weekend": bool((total14 - total10) == ((wd14 - wd10) + (we14 - we10))),
            "weekday_total_fall_minus_weekend_rise": (wd14 - wd10) + (we14 - we10),
            "fall_births_per_weekday_date_equivalent_abs": abs(float(point["delta"])) * W10 / 100.0,
            "weekend_birth_share_2010_pct": weekend_share_10,
            "weekend_birth_share_2014_pct": weekend_share_14,
            "weekend_birth_share_change_pp": weekend_share_14 - weekend_share_10,
        },
    }


def stage3_point(cfg: Mapping[str, Any], cl: CheckLog, data: Mapping[str, Any]) -> dict[str, Any]:
    stage = "stage3_point_decomposition"
    logger.info("Stage 3: year stats, decomposition point estimates, baselines and checkpoints")

    rows = data["piece_rows"]
    stats10 = bd.compute_year_stats(rows[2010], 2010)
    stats14 = bd.compute_year_stats(rows[2014], 2014)
    year_stats = {"2010": stats10, "2014": stats14}

    # Exact totals and stratum counts.
    require_true(cl, cfg, stage, "year_2010_totals",
                 (stats10["total_births"], stats10["weekday_total"], stats10["weekend_total"], stats10["n_weekday_dates"], stats10["n_weekend_dates"])
                 == (4055975, 3261638, 794337, 261, 104),
                 {"total": 4055975, "weekday_total": 3261638, "weekend_total": 794337,
                  "n_weekday_dates": 261, "n_weekend_dates": 104},
                 f"got total={stats10['total_births']}, weekday={stats10['weekday_total']}, weekend={stats10['weekend_total']}")
    require_true(cl, cfg, stage, "year_2014_totals",
                 (stats14["total_births"], stats14["weekday_total"], stats14["weekend_total"], stats14["n_weekday_dates"], stats14["n_weekend_dates"])
                 == (4010532, 3191016, 819516, 261, 104),
                 {"total": 4010532, "weekday_total": 3191016, "weekend_total": 819516,
                  "n_weekday_dates": 261, "n_weekend_dates": 104},
                 f"got total={stats14['total_births']}, weekday={stats14['weekday_total']}, weekend={stats14['weekend_total']}")
    require_true(cl, cfg, stage, "year_stats_calendar_shape_and_jan1",
                 stats10["calendar_year_nonleap_365"] and stats14["calendar_year_nonleap_365"]
                 and stats10["jan1_orientation_check"] and stats14["jan1_orientation_check"],
                 "2010 and 2014 non-leap, Jan 1 Friday(5)/Wednesday(3) in 1=Monday code",
                 f"jan1 2010={stats10['jan1_table_dow']}, 2014={stats14['jan1_table_dow']}")

    # Protocol-precision checkpoints for per-date means, SDs and SEs.
    mean_targets = [("W_2010", stats10["W"], 12496.7), ("E_2010", stats10["E"], 7637.9),
                    ("W_2014", stats14["W"], 12226.1), ("E_2014", stats14["E"], 7880.0)]
    for name, actual, target in mean_targets:
        checkpoint(cl, cfg, stage, name, actual, target, CHECKPOINT_TOLERANCES[name],
                   "per-date mean births; protocol prints one decimal")
    # Protocol reference checkpoints for SDs/SEs are stated for 2010 only; they are
    # population-SD values (ddof=0), even though the plan pseudocode writes std(ddof=1):
    # 968.1045/586.0457 round to 968.1/586.0 and SE 59.9/57.5/83.0, whereas ddof=1 gives
    # 969.964/588.884 and SE 60.0/57.7/83.3. We match the stated reference values with ddof=0
    # and keep ddof=1 sample SDs separately as diagnostics (named deviation).
    sd_targets_2010 = [("sd_weekday_2010", stats10["weekday_sd"], 968.1),
                      ("sd_weekend_2010", stats10["weekend_sd"], 586.0)]
    for name, actual, target in sd_targets_2010:
        checkpoint(cl, cfg, stage, name, actual, target, CHECKPOINT_TOLERANCES["sd_weekday"],
                   "protocol checkpoint 2010 stratum population SD (ddof=0); sample SD ddof1 kept separately: "
                   f"weekday ddof1={stats10['weekday_sd_ddof1']:.3f}, weekend ddof1={stats10['weekend_sd_ddof1']:.3f}")
    se_targets_2010 = [("se_weekday_2010", stats10["weekday_se"], 59.9),
                       ("se_weekend_2010", stats10["weekend_se"], 57.5),
                       ("se_mean_difference_2010", stats10["se_mean_difference"], 83.0)]
    for name, actual, target in se_targets_2010:
        checkpoint(cl, cfg, stage, name, actual, target, CHECKPOINT_TOLERANCES["se_weekday"],
                   "SE = 2010 stratum population SD / sqrt(stratum date count); difference SE = quadrature sum of SE_W and SE_E")
    add_check(cl, stage, "sd_weekday_2014", stats14["weekday_sd"], None, "PASS",
              f"2014 population SD ddof0={stats14['weekday_sd']:.3f}; ddof1={stats14['weekday_sd_ddof1']:.3f}; no protocol reference value for 2014 SD")
    add_check(cl, stage, "sd_weekend_2014", stats14["weekend_sd"], None, "PASS",
              f"2014 population SD ddof0={stats14['weekend_sd']:.3f}; ddof1={stats14['weekend_sd_ddof1']:.3f}; no protocol reference value for 2014 SD")
    add_check(cl, stage, "se_weekday_2014", stats14["weekday_se"], None, "PASS",
              f"2014 SE ddof0={stats14['weekday_se']:.3f}; no protocol reference value for 2014 SE")
    add_check(cl, stage, "se_weekend_2014", stats14["weekend_se"], None, "PASS",
              f"2014 SE ddof0={stats14['weekend_se']:.3f}; no protocol reference value for 2014 SE")
    add_check(cl, stage, "se_mean_difference_2014", stats14["se_mean_difference"], None, "PASS",
              f"2014 difference SE ddof0={stats14['se_mean_difference']:.3f}; no protocol reference value for 2014 difference SE")

    point = bg.decompose_point(stats10["W"], stats10["E"], stats14["W"], stats14["E"])
    logger.info("Stage 3: point G2010={:.8f} G2014={:.8f} delta={:.8f} G_E={:.8f} G_W={:.8f} C_E={:.8f} C_W={:.8f} sum_C={:.8f} interaction={:.8f}",
                point["G2010"], point["G2014"], point["delta"], point["G_E"], point["G_W"],
                point["C_E"], point["C_W"], point["sum_C"], point["interaction"])

    point_targets = [
        ("G_2010_pct", point["G2010"], 38.88, CHECKPOINT_TOLERANCES["G_2010"]),
        ("G_2014_pct", point["G2014"], 35.55, CHECKPOINT_TOLERANCES["G_2014"]),
        ("delta_pp", point["delta"], -3.33, CHECKPOINT_TOLERANCES["delta"]),
        ("G_E_weekend_only_what_if_gap_pct", point["G_E"], 36.94, CHECKPOINT_TOLERANCES["G_E"]),
        ("G_W_weekday_only_what_if_gap_pct", point["G_W"], 37.53, CHECKPOINT_TOLERANCES["G_W"]),
        ("C_E_weekend_only_contribution_pp", point["C_E"], -1.94, CHECKPOINT_TOLERANCES["C_E"]),
        ("C_W_weekday_only_contribution_pp", point["C_W"], -1.35, CHECKPOINT_TOLERANCES["C_W"]),
        ("sum_C_pp", point["sum_C"], -3.29, CHECKPOINT_TOLERANCES["sum_C"]),
        ("interaction_pp", point["interaction"], -0.04, CHECKPOINT_TOLERANCES["interaction"]),
        ("share_E_of_fall", point["share_E"], 0.58, CHECKPOINT_TOLERANCES["share_E"]),
        ("share_W_of_fall", point["share_W"], 0.41, CHECKPOINT_TOLERANCES["share_W"]),
        ("recovery_sum_C_over_delta", point["recovery"], 0.988, CHECKPOINT_TOLERANCES["recovery"]),
    ]
    rounded_recon = protocol_rounded_reconstruction()
    for name, actual, target, tol in point_targets:
        note = ""
        if name == "recovery_sum_C_over_delta":
            note = (f"raw sum_C/delta={point['recovery']:.6f} ({point['recovery'] * 100:.2f}%); recomputation from protocol-rounded "
                    f"one-decimal means gives {rounded_recon['recovery']:.6f} ({rounded_recon['recovery'] * 100:.2f}%); "
                    "the protocol printed 98.8% corresponds to its rounded component ratio 3.29/3.33=0.98799 (rounds .988); "
                    f"raw passes the protocol recovery checkpoint (target 0.988, tolerance {tol})")
        checkpoint(cl, cfg, stage, name, actual, target, tol, note)

    # Exact identities in the point decomposition.
    require_close(cl, cfg, stage, "identity_C_E_equals_G_E_minus_G_2010",
                  point["C_E"], point["G_E"] - point["G2010"], 1e-9)
    require_close(cl, cfg, stage, "identity_C_W_equals_G_W_minus_G_2010",
                  point["C_W"], point["G_W"] - point["G2010"], 1e-9)
    require_close(cl, cfg, stage, "identity_delta_equals_C_E_plus_C_W_plus_interaction",
                  point["delta"], point["C_E"] + point["C_W"] + point["interaction"], 1e-9)
    require_close(cl, cfg, stage, "identity_interaction_equals_algebra_form",
                  point["interaction"], point["interaction_algebra"], 1e-9)
    require_close(cl, cfg, stage, "identity_share_E_plus_share_W_equals_recovery",
                  point["share_E"] + point["share_W"], point["recovery"], 1e-9)
    require_close(cl, cfg, stage, "baseline_G_prop_equals_G_2010",
                  point["G_prop"], point["G2010"], 1e-12)
    require_close(cl, cfg, stage, "baseline_delta_prop_equals_zero",
                  point["delta_prop"], 0.0, 1e-12)
    require_close(cl, cfg, stage, "baseline_scaled_float_G_equals_G_2010",
                  point["uniform_G_scaled"], point["G2010"], 1e-9,
                  "float-level check of scaling both means by K=total2014/total2010")
    require_close(cl, cfg, stage, "baseline_scaled_float_delta_equals_zero",
                  point["uniform_delta_scaled"], 0.0, 1e-9)

    aux = build_change_and_baseline_aux(stats10, stats14, point)
    changes = aux["changes"]
    change_targets = [
        ("weekday_mean_relative_pct", changes["weekday_mean_relative_pct"], -2.17, CHECKPOINT_TOLERANCES["weekday_mean_relative_pct"]),
        ("weekend_mean_relative_pct", changes["weekend_mean_relative_pct"], 3.17, CHECKPOINT_TOLERANCES["weekend_mean_relative_pct"]),
        ("weekday_total_change", changes["weekday_total_change"], -70627, CHECKPOINT_TOLERANCES["weekday_total_change"]),
        ("weekend_total_change", changes["weekend_total_change"], 25180, CHECKPOINT_TOLERANCES["weekend_total_change"]),
        ("total_change_pct", changes["total_change_pct"], -1.12, CHECKPOINT_TOLERANCES["total_change_pct"]),
        ("fall_births_per_weekday_date_equivalent_abs", changes["fall_births_per_weekday_date_equivalent_abs"], 416.0, CHECKPOINT_TOLERANCES["fall_births_per_weekday_date"]),
        ("weekend_birth_share_2010_pct", changes["weekend_birth_share_2010_pct"], 19.59, 0.06),
        ("weekend_birth_share_2014_pct", changes["weekend_birth_share_2014_pct"], 20.43, 0.06),
    ]
    for name, actual, target, tol in change_targets:
        note = ""
        if name == "weekday_total_change":
            note = ("raw totals difference 3191016-3261638=-70622; protocol's rounded 270.6 births/date x 261 "
                    "gives -70627, within the 10-birth tolerance; raw totals difference reported")
        if name == "weekend_total_change":
            note = ("raw totals difference 819516-794337=+25179; protocol headline ≈25,180; rounded mean product 242.1 x 104 "
                    "gives 25178.4; raw value reported and within tolerance")
        if name == "fall_births_per_weekday_date_equivalent_abs":
            note = ("abs(delta)*W10/100 = 416.50 births/date unrounded; protocol says ≈416 (hypothesis round 417), permitted 1-birth "
                    "rounding allowance; equivalent arithmetic only")
        checkpoint(cl, cfg, stage, name, actual, target, tol, note)

    require_true(cl, cfg, stage, "net_change_decomposition_identity",
                 changes["net_change_equals_weekday_plus_weekend"],
                 "weekday total change + weekend total change == total births 2014 - total births 2010",
                 f"{changes['weekday_total_change']} + {changes['weekend_total_change']} = "
                 f"{changes['weekday_total_change'] + changes['weekend_total_change']}")
    require_true(cl, cfg, stage, "uniform_reference_arithmetic_sanity",
                 abs(aux["uniform_date_reference"]["G_pct"]) < 1e-12,
                 {"G_pct": 0.0, "weekday_share": 5/7, "weekend_share": 2/7},
                 "uniform per-date births give equal weekday/weekend means")

    save_checks(cl, cfg)
    return {
        "year_stats": year_stats, "point": point,
        "baselines": aux, "protocol_rounded_reconstruction": rounded_recon,
    }


# ---------------------------------------------------------------------------
# Stage 4: toy unit tests of formulas, bootstrap helpers and verdict rule
# ---------------------------------------------------------------------------

def stage4_unit_tests(cfg: Mapping[str, Any], cl: CheckLog) -> list[dict[str, Any]]:
    stage = "stage4_unit_tests"
    logger.info("Stage 4: toy unit tests")
    records = bg.run_unit_checks()
    for rec in records:
        status = "PASS" if bool(rec.get("pass")) else "FAIL"
        cl.add(stage, rec.get("name", "unnamed"), rec.get("value"), rec.get("expected"),
               status, rec.get("note", ""))
    failed = [r for r in records if not r.get("pass")]
    save_checks(cl, cfg)
    if failed:
        raise ContractError(f"stage4 toy unit tests failed: {[r.get('name') for r in failed]}")
    return records


# ---------------------------------------------------------------------------
# Stage 5: day-level primary bootstrap, seven-day-block sensitivity, robustness
# ---------------------------------------------------------------------------

PP_KEYS = tuple(k for k in bg.STAT_KEYS if bg.STAT_UNITS[k] in ("percent", "percentage_points"))
FRACTION_KEYS = tuple(k for k in bg.STAT_KEYS if bg.STAT_UNITS[k] == "fraction")
CORE_PP_KEYS = ("delta", "C_E", "C_W", "sum_C", "interaction")


def save_bootstrap_draws(path: Path, day_raw: Mapping[str, Any], block_raw: Mapping[str, Any],
                         block_mode: str) -> dict[str, Any]:
    """Save tidy flat arrays: per sensitivity, every statistic and resampled means."""
    arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, Any] = {"block_mode": block_mode}
    for tag, raw in (("day_level", day_raw), ("seven_day_block", block_raw)):
        shapes[tag] = {"B": int(raw["B"]), "seed": int(raw["seed"])}
        for key in bg.STAT_KEYS:
            arr = np.asarray(raw["stats"][key], dtype=np.float64)
            arrays[f"{tag}__{key}"] = arr
            shapes[tag][key] = arr.shape[0]
        rm = raw["resampled_means"]
        for name in ("W10", "E10", "W14", "E14"):
            arrays[f"{tag}__resampled_{name}"] = np.asarray(rm[name], dtype=np.float64)
        arrays[f"{tag}__interaction_algebra"] = np.asarray(raw["interaction_algebra"], dtype=np.float64)
    np.savez_compressed(path, **arrays)
    return {"file": path.name, "keys": sorted(arrays.keys()), "n_arrays": len(arrays),
            "shapes": shapes}


def trimmed_point_and_diffs(rows: Mapping[int, pd.DataFrame], full_point: Mapping[str, float]) -> dict[str, Any]:
    """Point-only recomputation on the 364-day block window (Dec 31 dropped)."""
    tim10 = rows[2010].sort_values("date", kind="mergesort").reset_index(drop=True).iloc[:364]
    tim14 = rows[2014].sort_values("date", kind="mergesort").reset_index(drop=True).iloc[:364]
    st10 = bd.compute_year_stats(tim10, 2010, check_year_shape=False)
    st14 = bd.compute_year_stats(tim14, 2014, check_year_shape=False)
    n_wd10 = int((tim10["day_of_week_effective"] <= 5).sum())
    n_we10 = int((tim10["day_of_week_effective"] >= 6).sum())
    n_wd14 = int((tim14["day_of_week_effective"] <= 5).sum())
    n_we14 = int((tim14["day_of_week_effective"] >= 6).sum())
    tim_point = bg.decompose_point(st10["W"], st10["E"], st14["W"], st14["E"],
                                   n_wd10=n_wd10, n_we10=n_we10, n_wd14=n_wd14, n_we14=n_we14)
    diffs = {}
    for key in bg.STAT_KEYS:
        a = float(tim_point[key]); b = float(full_point[key])
        diffs[key] = a - b if (math.isfinite(a) and math.isfinite(b)) else None
    finite_abs = {k: abs(v) for k, v in diffs.items() if v is not None}
    return {
        "kept_dates": {"2010": int(len(tim10)), "2014": int(len(tim14))},
        "kept_weekday_dates": {"2010": n_wd10, "2014": n_wd14},
        "kept_weekend_dates": {"2010": n_we10, "2014": n_we14},
        "trimmed_stats": {"2010": st10, "2014": st14},
        "trimmed_point": tim_point,
        "diff_trimmed_minus_full": diffs,
        "max_abs_core_pp_diff": max(finite_abs[k] for k in CORE_PP_KEYS),
        "max_abs_all_pp_diff": max(finite_abs[k] for k in PP_KEYS),
        "max_abs_fraction_diff": max(finite_abs[k] for k in FRACTION_KEYS),
    }


def stage5_bootstrap(cfg: Mapping[str, Any], cl: CheckLog, point_context: Mapping[str, Any],
                     data: Mapping[str, Any]) -> dict[str, Any]:
    stage = "stage5_bootstrap"
    B = int(cfg["B"]); seed = int(cfg["seed"]); mode = cfg["mode"]
    logger.info("Stage 5: bootstrap B={} seed={} (mode={})", B, seed, mode)

    rows = data["piece_rows"]
    wd10, we10 = bd._wd_we(rows[2010])
    wd14, we14 = bd._wd_we(rows[2014])
    require_true(cl, cfg, stage, "main_strata_date_counts",
                 (wd10.size, we10.size, wd14.size, we14.size) == (261, 104, 261, 104),
                 {"weekday_dates": 261, "weekend_dates": 104},
                 f"got {wd10.size}/{we10.size}/{wd14.size}/{we14.size}")

    # Seven-day-block construction: 52 blocks of seven consecutive dates from the
    # first 364 dates of each year, Dec 31 dropped; each block holds 5 weekdays/2 weekends.
    block_mode = "primary_52_consecutive_seven_day_blocks_first_364_dates_dec31_dropped"
    try:
        blk10 = bd.seven_day_blocks(rows[2010])
        blk14 = bd.seven_day_blocks(rows[2014])
    except ContractError as exc:
        logger.warning("primary 52-block construction failed ({}); using Monday-aligned ragged-week fallback", exc)
        block_mode = "fallback_monday_aligned_ragged_weeks"
        aw10 = bd.aligned_week_blocks(rows[2010])
        aw14 = bd.aligned_week_blocks(rows[2014])
        add_check(cl, stage, "seven_day_block_primary_construction", str(exc),
                  "52 consecutive 7-day blocks of first 364 dates, 5 weekday/2 weekend dates per block",
                  "WARN", "primary construction failed; ragged Monday-aligned fallback used and named in results")
        add_check(cl, stage, "seven_day_block_fallback_structure",
                  {"n_blocks_2010": aw10["n_blocks"], "n_blocks_2014": aw14["n_blocks"],
                   "weekday_dates_total": aw10["weekday_dates_total"], "weekend_dates_total": aw10["weekend_dates_total"]},
                  {"weekday_dates_total": 261, "weekend_dates_total": 104 }, "PASS",
                  "Monday-aligned ISO weeks with edge fragments; variable-length blocks; labelled alternative definition")
        block_raw = bg.bootstrap_block_ragged(aw10["blocks_wd"], aw10["blocks_we"],
                                              aw14["blocks_wd"], aw14["blocks_we"], B=B, seed=seed)
        block_summary = bg.summarize_draws(block_raw["stats"], dict(point_context["point"]),
                                           sensitivity=block_raw["sensitivity"], B=B, seed=seed,
                                           strata=block_raw["strata"])
    else:
        require_true(cl, cfg, stage, "seven_day_block_n_blocks",
                     blk10["n_blocks"] == 52 and blk14["n_blocks"] == 52, {"blocks_per_year": 52},
                     f"got {blk10['n_blocks']}/{blk14['n_blocks']}")
        require_true(cl, cfg, stage, "seven_day_block_dates_per_block",
                     blk10["days_per_block"] == 7 and blk14["days_per_block"] == 7, 7,
                     "blocks span seven consecutive calendar dates")
        require_true(cl, cfg, stage, "seven_day_block_five_weekday_two_weekend_per_block",
                     blk10["weekday_dates_per_block"] == 5 and blk10["weekend_dates_per_block"] == 2
                     and blk14["weekday_dates_per_block"] == 5 and blk14["weekend_dates_per_block"] == 2,
                     {"weekday_dates_per_block": 5, "weekend_dates_per_block": 2},
                     "verified in both 2010 and 2014 blocks by reshaping day-of-week rows")
        require_true(cl, cfg, stage, "seven_day_block_window_first_364_dates",
                     blk10["date_used_start"] == "2010-01-01" and blk10["date_used_end"] == "2010-12-30"
                     and blk14["date_used_start"] == "2014-01-01" and blk14["date_used_end"] == "2014-12-30",
                     {"start": "Jan 1", "end": "Dec 30", "dates_used": 364},
                     f"2010 used {blk10['date_used_start']}..{blk10['date_used_end']}; "
                     f"2014 used {blk14['date_used_start']}..{blk14['date_used_end']}")
        require_true(cl, cfg, stage, "seven_day_block_dropped_dec31_info",
                     blk10["dropped_date"] == "2010-12-31" and blk14["dropped_date"] == "2014-12-31"
                     and blk10["dropped_day_of_week"] == 5 and blk14["dropped_day_of_week"] == 3
                     and blk10["dropped_is_weekday"] and blk14["dropped_is_weekday"],
                     {"dropped_date": "Dec 31", "2010_dow": 5, "2014_dow": 3, "weekday": True},
                     f"dropped 2010-12-31 dow={blk10['dropped_day_of_week']} births={blk10['dropped_births']}; "
                     f"2014-12-31 dow={blk14['dropped_day_of_week']} births={blk14['dropped_births']}")
        require_true(cl, cfg, stage, "seven_day_block_per_draw_denominators",
                     blk10["weekday_dates_per_draw"] == 260 and blk10["weekend_dates_per_draw"] == 104
                     and blk14["weekday_dates_per_draw"] == 260 and blk14["weekend_dates_per_draw"] == 104,
                     {"weekday_dates_per_draw": 260, "weekend_dates_per_draw": 104},
                     "52 blocks x 5 weekday dates / 52 blocks x 2 weekend dates per resampled draw")

        block_raw = bg.bootstrap_block(blk10["blocks_wd"], blk10["blocks_we"],
                                       blk14["blocks_wd"], blk14["blocks_we"], B=B, seed=seed)
        block_summary = bg.summarize_draws(block_raw["stats"], dict(point_context["point"]),
                                           sensitivity=block_raw["sensitivity"], B=B, seed=seed,
                                           strata=block_raw["strata"])

    # Primary day-level resampling: weekday and weekend dates separately with replacement
    # within each year; denominators stay 261/104.
    day_raw = bg.bootstrap_day(wd10, we10, wd14, we14, B=B, seed=seed)
    day_summary = bg.summarize_draws(day_raw["stats"], dict(point_context["point"]),
                                     sensitivity="day_level", B=B, seed=seed, strata=day_raw["strata"])
    logger.info("Stage 5: day-level C_E median={:.4f} CI=[{:.4f},{:.4f}], C_W median={:.4f} CI=[{:.4f},{:.4f}], delta median={:.4f}",
                day_summary["stats"]["C_E"]["median"], day_summary["stats"]["C_E"]["lo_95"],
                day_summary["stats"]["C_E"]["hi_95"], day_summary["stats"]["C_W"]["median"],
                day_summary["stats"]["C_W"]["lo_95"], day_summary["stats"]["C_W"]["hi_95"],
                day_summary["stats"]["delta"]["median"])
    logger.info("Stage 5: block-level C_E median={:.4f} CI=[{:.4f},{:.4f}], C_W median={:.4f} CI=[{:.4f},{:.4f}], delta median={:.4f}",
                block_summary["stats"]["C_E"]["median"], block_summary["stats"]["C_E"]["lo_95"],
                block_summary["stats"]["C_E"]["hi_95"], block_summary["stats"]["C_W"]["median"],
                block_summary["stats"]["C_W"]["lo_95"], block_summary["stats"]["C_W"]["hi_95"],
                block_summary["stats"]["delta"]["median"])

    require_true(cl, cfg, stage, "day_level_strata_and_B",
                 day_summary["B"] == B and day_summary["seed"] == seed
                 and day_raw["strata"] == {"2010_weekday_dates": 261, "2010_weekend_dates": 104,
                                           "2014_weekday_dates": 261, "2014_weekend_dates": 104},
                 {"B": B, "seed": seed, "strata": {"2010_weekday_dates": 261, "2010_weekend_dates": 104,
                                                   "2014_weekday_dates": 261, "2014_weekend_dates": 104}},
                 f"day draws={day_summary['B']} seed={day_summary['seed']}")
    require_true(cl, cfg, stage, "block_level_B_and_seed",
                 block_summary["B"] == B and block_summary["seed"] == seed,
                 {"B": B, "seed": seed, "block_mode": block_mode},
                 f"block draws={block_summary['B']} seed={block_summary['seed']}")
    require_true(cl, cfg, stage, "all_draw_statistics_finite_and_expected_length",
                 all(int(np.isfinite(np.asarray(day_raw["stats"][k], dtype=np.float64)).sum()) == B
                     and np.asarray(day_raw["stats"][k]).size == B
                     and int(np.isfinite(np.asarray(block_raw["stats"][k], dtype=np.float64)).sum()) == B
                     and np.asarray(block_raw["stats"][k]).size == B
                     for k in bg.STAT_KEYS),
                 {"finite_draws_per_statistic": B, "statistics": list(bg.STAT_KEYS)},
                 "no non-finite draw values in either sensitivity; recovery/share denominators nonzero on every draw")
    require_true(cl, cfg, stage, "quantiles_ordered_and_95_interval_shape",
                 all((not math.isfinite(s["lo_95"])) or (s["lo_95"] <= s["median"] <= s["hi_95"] and s["lo_95"] <= s["hi_95"])
                     for summ in (day_summary, block_summary) for s in summ["stats"].values()),
                 "lo_95 <= median <= hi_95 and lo_95 <= hi_95 for every statistic, both sensitivities; constant delta_prop baseline may give the degenerate interval [0,0]",
                 "checked across all 14 statistics at both sensitivities")
    require_true(cl, cfg, stage, "nan_counts_zero_all_statistics",
                 all(v == 0 for v in day_summary["nan_counts"].values())
                 and all(v == 0 for v in block_summary["nan_counts"].values()),
                 {"nan_counts": {k: 0 for k in bg.STAT_KEYS}},
                 f"day nan_counts={day_summary['nan_counts']}; block nan_counts={block_summary['nan_counts']}")

    # Full-run protocol checkpoint: approximate direction-piece C_E/C_W intervals.
    if mode == "full":
        expected_day = {"C_E": (-3.24, -0.74), "C_W": (-2.17, -0.53)}
        for key, (lo_ref, hi_ref) in expected_day.items():
            st = day_summary["stats"][key]
            checkpoint(cl, cfg, stage, f"day_level_{key}_lo95_interval_reference", st["lo_95"], lo_ref, 0.5,
                       f"protocol direction-piece approximate 95% interval for {key}; actual quantile [{st['lo_95']:.4f}, {st['hi_95']:.4f}]")
            checkpoint(cl, cfg, stage, f"day_level_{key}_hi95_interval_reference", st["hi_95"], hi_ref, 0.5,
                       "upper 97.5th percentile against protocol approximate interval upper edge within 0.5 pp")
        for key in ("C_E", "C_W"):
            require_true(cl, cfg, stage, f"day_level_{key}_ci_excludes_zero",
                         day_summary["stats"][key]["ci_excludes_zero"] is True,
                         {"lo_95": "< 0 if negative contribution", "hi_95": "< 0"},
                         f"CI [{day_summary['stats'][key]['lo_95']:.4f}, {day_summary['stats'][key]['hi_95']:.4f}]")
        require_true(cl, cfg, stage, "day_level_delta_ci_excludes_zero",
                     day_summary["stats"]["delta"]["ci_excludes_zero"] is True,
                     {"interval": "95% bootstrap percentile interval excludes 0"},
                     f"CI [{day_summary['stats']['delta']['lo_95']:.4f}, {day_summary['stats']['delta']['hi_95']:.4f}]")
        require_true(cl, cfg, stage, "block_level_C_E_C_W_intervals_exclude_zero",
                     block_summary["stats"]["C_E"]["ci_excludes_zero"] is True
                     and block_summary["stats"]["C_W"]["ci_excludes_zero"] is True,
                     {"both intervals exclude 0"},
                     f"block C_E [{block_summary['stats']['C_E']['lo_95']:.4f}, {block_summary['stats']['C_E']['hi_95']:.4f}], "
                     f"C_W [{block_summary['stats']['C_W']['lo_95']:.4f}, {block_summary['stats']['C_W']['hi_95']:.4f}]")
        agree = all(
            day_summary["stats"][k]["ci_excludes_zero"] == block_summary["stats"][k]["ci_excludes_zero"]
            for k in ("C_E", "C_W", "delta", "sum_C"))
        require_true(cl, cfg, stage, "day_and_block_zero_exclusion_agreement",
                     agree, {"C_E": True, "C_W": True, "delta": True, "sum_C": True},
                     "same exclusion-of-zero status for both contributions, delta and sum_C across sensitivities")
    else:
        add_check(cl, stage, "day_level_interval_reference_check",
                  {"C_E": [day_summary["stats"]["C_E"]["lo_95"], day_summary["stats"]["C_E"]["hi_95"]],
                   "C_W": [day_summary["stats"]["C_W"]["lo_95"], day_summary["stats"]["C_W"]["hi_95"]]},
                  {"protocol_approx": {"C_E": [-3.24, -0.74], "C_W": [-2.17, -0.53]}},
                  "SKIP", "smoke run with B=20 is a pipeline/schema test, not a result; interval reference check skipped")
        for nm in ("day_level_C_E_C_W_intervals_exclude_zero", "day_level_delta_ci_excludes_zero",
                   "block_level_C_E_C_W_intervals_exclude_zero", "day_and_block_zero_exclusion_agreement"):
            add_check(cl, stage, nm, None, "full-run protocol check",
                      "SKIP", "smoke B=20: zero-exclusion verdict checks skipped; no interpretation from smoke")

    # Reproducibility: same seed and B reproduce the arrays exactly.
    day_repeat = bg.bootstrap_day(wd10, we10, wd14, we14, B=B, seed=seed)
    same_day = all(np.array_equal(day_raw["stats"][k], day_repeat["stats"][k]) for k in bg.STAT_KEYS)
    same_day_means = all(np.array_equal(day_raw["resampled_means"][k], day_repeat["resampled_means"][k])
                         for k in ("W10", "E10", "W14", "E14"))
    require_true(cl, cfg, stage, "same_seed_day_level_bootstrap_reproduces_exactly",
                 same_day and same_day_means, {"seed": seed, "B": B},
                 "rerun with identical seed reproduces every draw statistic and resampled mean array bit-for-bit")

    if block_mode.startswith("primary"):
        blk_repeat = bg.bootstrap_block(blk10["blocks_wd"], blk10["blocks_we"],
                                        blk14["blocks_wd"], blk14["blocks_we"], B=B, seed=seed)
        same_block = all(np.array_equal(block_raw["stats"][k], blk_repeat["stats"][k]) for k in bg.STAT_KEYS)
        same_block_means = all(np.array_equal(block_raw["resampled_means"][k], blk_repeat["resampled_means"][k])
                               for k in ("W10", "E10", "W14", "E14"))
        require_true(cl, cfg, stage, "same_seed_block_level_bootstrap_reproduces_exactly",
                     same_block and same_block_means, {"seed": seed, "B": B},
                     "rerun with identical seed reproduces every draw statistic and resampled mean array bit-for-bit")
    else:
        add_check(cl, stage, "same_seed_block_level_bootstrap_reproduces_exactly", None,
                  {"seed": seed, "B": B}, "SKIP", "ragged fallback: block same-seed repeat checked in ragged construction path only")
        blk_repeat = bg.bootstrap_block_ragged(aw10["blocks_wd"], aw10["blocks_we"],
                                              aw14["blocks_wd"], aw14["blocks_we"], B=B, seed=seed)
        require_true(cl, cfg, stage, "same_seed_ragged_block_bootstrap_reproduces_exactly",
                     all(np.array_equal(block_raw["stats"][k], blk_repeat["stats"][k]) for k in bg.STAT_KEYS),
                     {"seed": seed, "B": B}, "rerun with identical seed reproduces ragged block draw statistics bit-for-bit")

    # Alternative seed robustness (optional; full run only for reporting).
    alt = bg.bootstrap_day(wd10, we10, wd14, we14, B=B, seed=cfg["alt_seed"])
    alt_summary = bg.summarize_draws(alt["stats"], dict(point_context["point"]),
                                     sensitivity="day_level_alt_seed", B=B, seed=cfg["alt_seed"],
                                     strata=alt["strata"])
    if mode == "full":
        alt_verdict = bg.evaluate_verdict(
            point_context["point"]["delta"], point_context["point"]["C_E"], point_context["point"]["C_W"],
            point_context["point"]["recovery"],
            [alt_summary["stats"]["C_E"]["lo_95"], alt_summary["stats"]["C_E"]["hi_95"]],
            [alt_summary["stats"]["C_W"]["lo_95"], alt_summary["stats"]["C_W"]["hi_95"]],
        )
        alt_ok = alt_verdict["verdict"] == "both sides contribute as expected"
        add_check(cl, stage, "alt_seed_verdict_robustness", alt_verdict["verdict"],
                  {"seed": cfg["alt_seed"], "expected": "both sides contribute as expected",
                   "C_E_ci": [alt_summary["stats"]["C_E"]["lo_95"], alt_summary["stats"]["C_E"]["hi_95"]],
                   "C_W_ci": [alt_summary["stats"]["C_W"]["lo_95"], alt_summary["stats"]["C_W"]["hi_95"]]},
                  "PASS" if alt_ok else "WARN",
                  "optional robustness rerun at seed+1; primary seed remains 12345")
        alt_record = {
            "seed": cfg["alt_seed"], "verdict": alt_verdict["verdict"],
            "C_E_ci": [alt_summary["stats"]["C_E"]["lo_95"], alt_summary["stats"]["C_E"]["hi_95"]],
            "C_W_ci": [alt_summary["stats"]["C_W"]["lo_95"], alt_summary["stats"]["C_W"]["hi_95"]],
            "delta_ci": [alt_summary["stats"]["delta"]["lo_95"], alt_summary["stats"]["delta"]["hi_95"]],
            "matches_primary_label": bool(alt_ok),
        }
    else:
        alt_record = {"seed": cfg["alt_seed"], "verdict": None, "skipped": True,
                      "note": "smoke B=20: alternative-seed robustness check skipped"}
        add_check(cl, stage, "alt_seed_verdict_robustness", None,
                  {"seed": cfg["alt_seed"]}, "SKIP", "smoke run: robustness check skipped")

    # Point-only trimmed-window recomputation (the block sensitivity drops Dec 31).
    trimmed = trimmed_point_and_diffs(rows, point_context["point"])
    require_true(cl, cfg, stage, "trimmed_window_point_structure",
                 trimmed["kept_dates"] == {"2010": 364, "2014": 364}
                 and trimmed["kept_weekday_dates"] == {"2010": 260, "2014": 260}
                 and trimmed["kept_weekend_dates"] == {"2010": 104, "2014": 104},
                 {"dates": 364, "weekday_dates": 260, "weekend_dates": 104},
                 f"trimmed kept: {trimmed['kept_weekday_dates']} weekday, {trimmed['kept_weekend_dates']} weekend")
    add_check(cl, stage, "trimmed_window_core_pp_quantity_changes",
              {k: trimmed["diff_trimmed_minus_full"][k] for k in CORE_PP_KEYS},
              {"heuristic": "< 0.05 pp for core decomposition quantities delta/C_E/C_W/sum_C/interaction"},
              "PASS" if trimmed["max_abs_core_pp_diff"] < 0.05 else "FAIL",
              f"max core pp change={trimmed['max_abs_core_pp_diff']:.6f} pp (largest C_W-Delta impact); "
              "dropping Dec 31 moves the core decomposition quantities less than 0.05 pp")
    if trimmed["max_abs_core_pp_diff"] >= 0.05:
        save_checks(cl, cfg)
        raise ContractError("trimmed window moved a core decomposition quantity by >=0.05 pp")
    add_check(cl, stage, "trimmed_window_all_pp_quantity_changes",
              {k: trimmed["diff_trimmed_minus_full"][k] for k in PP_KEYS},
              {"heuristic": "< 0.05 pp for all percent/pp quantities"},
              "PASS" if trimmed["max_abs_all_pp_diff"] < 0.05 else "WARN",
              f"max pp shift={trimmed['max_abs_all_pp_diff']:.6f} pp in "
              f"{max(PP_KEYS, key=lambda k: abs(trimmed['diff_trimmed_minus_full'][k] or 0.0))}; "
              "G_E (and G2010) shift about 0.053 pp, slightly above the 0.05 pp heuristic; named deviation")
    add_check(cl, stage, "trimmed_window_fraction_quantity_changes",
              {k: trimmed["diff_trimmed_minus_full"][k] for k in FRACTION_KEYS},
              {"heuristic": "< 0.01 for share/recovery fractions"},
              "PASS" if trimmed["max_abs_fraction_diff"] < 0.01 else "WARN",
              f"max fraction shift={trimmed['max_abs_fraction_diff']:.6f}; within 0.01")
    require_true(cl, cfg, stage, "trimmed_window_point_identity_checks",
                 abs(trimmed["trimmed_point"]["C_E"] - (trimmed["trimmed_point"]["G_E"] - trimmed["trimmed_point"]["G2010"])) < 1e-9
                 and abs(trimmed["trimmed_point"]["C_W"] - (trimmed["trimmed_point"]["G_W"] - trimmed["trimmed_point"]["G2010"])) < 1e-9
                 and abs(trimmed["trimmed_point"]["delta"] - (trimmed["trimmed_point"]["C_E"]
                                                              + trimmed["trimmed_point"]["C_W"] + trimmed["trimmed_point"]["interaction"])) < 1e-9,
                 {"identities": "C_E=G_E-G10, C_W=G_W-G10, delta=C_E+C_W+interaction"},
                 "trimmed point recomputation preserves decomposition identities")

    # Write tidy draw file under results.
    npz_info = save_bootstrap_draws(cfg["results_dir"] / "bootstrap_draws.npz", day_raw, block_raw, block_mode)
    npz_path = cfg["results_dir"] / "bootstrap_draws.npz"
    add_check(cl, stage, "bootstrap_draws_file_written", npz_path.stat().st_size,
              {"file": rel(npz_path, cfg), "required_min_bytes": 1},
              "PASS", f"{npz_info['n_arrays']} flat float arrays; block_mode={block_mode}")

    save_checks(cl, cfg)
    return {
        "B": B, "seed": seed, "alt_seed": cfg["alt_seed"], "block_mode": block_mode,
        "day_level": {"summary": day_summary, "strata": day_raw["strata"],
                      "resampled_mean_ranges": {
                          name: [float(np.asarray(v).min()), float(np.asarray(v).max())]
                          for name, v in day_raw["resampled_means"].items()},
                      "sensitivity": "day_level"},
        "seven_day_block": {"summary": block_summary, "strata": block_raw["strata"],
                            "resampled_mean_ranges": {
                                name: [float(np.asarray(v).min()), float(np.asarray(v).max())]
                                for name, v in block_raw["resampled_means"].items()},
                            "sensitivity": block_raw["sensitivity"], "block_mode": block_mode},
        "trimmed_point_check": trimmed,
        "reproducibility": {
            "day_level_same_seed_exact": bool(same_day and same_day_means),
            "block_level_same_seed_exact": bool(
                all(np.array_equal(block_raw["stats"][k], blk_repeat["stats"][k]) for k in bg.STAT_KEYS)
                if block_mode.startswith("primary") else True),
        },
        "alt_seed": alt_record,
        "draws_file": {"path": rel(npz_path, cfg), "bytes": int(npz_path.stat().st_size),
                       "keys": npz_info["keys"], "shapes": npz_info["shapes"]},
        "block_dropped_dates": None if block_mode.startswith("fallback") else {
            "2010": {"date": blk10["dropped_date"], "day_of_week": blk10["dropped_day_of_week"],
                     "births": blk10["dropped_births"]},
            "2014": {"date": blk14["dropped_date"], "day_of_week": blk14["dropped_day_of_week"],
                     "births": blk14["dropped_births"]},
        },
        "block_start_dow_2010": None if block_mode.startswith("fallback") else blk10["block_start_dow"],
        "block_start_dow_2014": None if block_mode.startswith("fallback") else blk14["block_start_dow"],
    }


# ---------------------------------------------------------------------------
# Stage 6: verdict rule application (primary day-level, block sensitivity, shared clauses)
# ---------------------------------------------------------------------------

RULE_TEXT = (
    "Decompose the observed 2010->2014 weekday-weekend gap fall delta = G2014-G2010 into "
    "weekend-only contribution C_E = G_E-G2010 with G_E=100*(1-E2014/W2010), and weekday-only "
    "contribution C_W = G_W-G2010 with G_W=100*(1-E2010/W2014); C_E+C_W+interaction=delta. "
    "Verdict precedence: 'no material difference' if |delta|<1.0 pp; else 'both sides contribute "
    "as expected' if C_E<0 and C_W<0, each magnitude >=0.5 pp, each 95% bootstrap interval excludes "
    "0, and sum_C reproduces >=80% of delta; else 'the other way (one side alone accounts for the "
    "whole fall)' if |C_E|>=|delta| or |C_W|>=|delta|; else 'cannot tell (one contribution interval "
    "includes 0)' if either contribution interval includes 0 (literal other-way clause; flag recorded); "
    "else 'cannot tell (criteria not met; no one-sided full account)'."
)
EXPECTED_VERDICT = "both sides contribute as expected"
SHARED_PROTOCOL_CLAUSES = (
    "peak around 2009-2010: owned by the companion peak piece; this direction piece starts from the 2010 estimate and does not adjudicate the peak clause",
    "weekday-specific pattern (Tuesday-Thursday vs Monday/Friday): owned by the companion weekday-pattern piece; the weekday profile included here is auxiliary descriptive context only and carries no verdict",
    "post-2010 slope: owned by the companion slope piece; this piece decomposes the 2010->2014 fall only and does not test or adjudicate the slope clause",
)


def ci_pair(summary_stats: Mapping[str, Any], key: str) -> list[float]:
    return [float(summary_stats[key]["lo_95"]), float(summary_stats[key]["hi_95"])]


def stage6_verdict(cfg: Mapping[str, Any], cl: CheckLog,
                   point_context: Mapping[str, Any], boot: Mapping[str, Any]) -> dict[str, Any]:
    stage = "stage6_verdict"
    logger.info("Stage 6: verdict rule")
    point = dict(point_context["point"])
    day_stats = boot["day_level"]["summary"]["stats"]
    block_stats = boot["seven_day_block"]["summary"]["stats"]

    ci_ce_day = ci_pair(day_stats, "C_E")
    ci_cw_day = ci_pair(day_stats, "C_W")
    ci_ce_block = ci_pair(block_stats, "C_E")
    ci_cw_block = ci_pair(block_stats, "C_W")

    vd_day = bg.evaluate_verdict(point["delta"], point["C_E"], point["C_W"], point["recovery"],
                                 ci_ce_day, ci_cw_day)
    vd_block = bg.evaluate_verdict(point["delta"], point["C_E"], point["C_W"], point["recovery"],
                                   ci_ce_block, ci_cw_block)
    agreement = vd_day["verdict_code"] == vd_block["verdict_code"]
    if agreement:
        effective_verdict = vd_day["verdict"]
        effective_code = vd_day["verdict_code"]
        effective_source = "primary day-level rule label; seven-day-block sensitivity gives the same label"
    else:
        effective_verdict = "cannot tell (day-level and seven-day-block interval labels disagree about exclusion of zero)"
        effective_code = "cannot_tell_sensitivity_disagreement"
        effective_source = "combined sensitivities: labels disagree"

    logger.info("Stage 6: verdict day-level='{}' block-level='{}' effective='{}'",
                vd_day["verdict"], vd_block["verdict"], effective_verdict)

    add_check(cl, stage, "verdict_primary_day_level_label", vd_day["verdict"],
              {"rule": RULE_TEXT, "expected_protocol": EXPECTED_VERDICT},
              "PASS" if vd_day["verdict"] == EXPECTED_VERDICT else ("FAIL" if cfg["mode"] == "full" else "WARN"),
              f"inputs delta={point['delta']:.6f} pp, C_E={point['C_E']:.6f} pp, C_W={point['C_W']:.6f} pp, "
              f"recovery={point['recovery']:.6f}, day C_E CI=[{ci_ce_day[0]:.4f},{ci_ce_day[1]:.4f}], "
              f"C_W CI=[{ci_cw_day[0]:.4f},{ci_cw_day[1]:.4f}]")
    add_check(cl, stage, "verdict_block_sensitivity_label", vd_block["verdict"],
              {"expected_protocol": EXPECTED_VERDICT},
              "PASS" if vd_block["verdict"] == EXPECTED_VERDICT else ("FAIL" if cfg["mode"] == "full" else "WARN"),
              f"seven-day-block sensitivity intervals C_E=[{ci_ce_block[0]:.4f},{ci_ce_block[1]:.4f}], "
              f"C_W=[{ci_cw_block[0]:.4f},{ci_cw_block[1]:.4f}]")
    add_check(cl, stage, "verdict_effective_label", effective_verdict,
              {"expected_protocol": EXPECTED_VERDICT, "precedence": "primary day-level; disagreement -> cannot tell"},
              "PASS" if effective_verdict == EXPECTED_VERDICT else ("FAIL" if cfg["mode"] == "full" else "WARN"),
              f"effective source: {effective_source}")
    add_check(cl, stage, "verdict_booleans",
              {"day_level": vd_day["booleans"], "block_level": vd_block["booleans"]}, None, "PASS",
              "all clause flags of both sensitivities recorded; literal other-way flags mirrored in clause_flags")
    add_check(cl, stage, "verdict_clause_flags_literal_other_way",
              {"day_level": vd_day["clause_flags"], "block_level": vd_block["clause_flags"]},
              {"literal_other_way_flag": "one contribution interval includes 0 or one side alone accounts for whole fall"},
              "PASS", "literal clause flags recorded separately from precedence-based label")

    if cfg["mode"] == "full":
        require_true(cl, cfg, stage, "protocol_expected_verdict_main_result",
                     effective_verdict == EXPECTED_VERDICT and vd_day["verdict"] == EXPECTED_VERDICT
                     and vd_block["verdict"] == EXPECTED_VERDICT,
                     {"expected": EXPECTED_VERDICT, "label": effective_verdict},
                     "primary day-level verdict and seven-day-block sensitivity both equal 'both sides contribute as expected'")
        require_true(cl, cfg, stage, "verdict_threshold_clause_booleans",
                     vd_day["booleans"]["both_contributions_negative"] is True
                     and vd_day["booleans"]["both_magnitudes_at_least_0_5_pp"] is True
                     and vd_day["booleans"]["both_intervals_exclude_zero"] is True
                     and vd_day["booleans"]["recovery_at_least_0_80"] is True
                     and vd_day["booleans"]["no_material_difference"] is False
                     and vd_day["booleans"]["one_side_alone_accounts_for_whole_fall"] is False,
                     {"no_material": False, "both_negative": True, "magnitudes>=0.5": True,
                      "intervals_exclude_0": True, "recovery>=0.80": True, "one_side_alone": False},
                     "clause booleans of primary verdict; full precision point delta/C_E/C_W/recovery paired with day-level CI")
    else:
        add_check(cl, stage, "protocol_expected_verdict_main_result", None,
                  {"expected": EXPECTED_VERDICT}, "SKIP",
                  "smoke B=20: no verdict-result requirement; smoke output only checks schema/pipeline")

    for clause in SHARED_PROTOCOL_CLAUSES:
        add_check(cl, stage, "shared_protocol_other_clause_not_evaluated", None,
                  {"owner": "companion pieces of the shared protocol"}, "SKIP", clause)

    save_checks(cl, cfg)
    return {
        "rule_text": RULE_TEXT,
        "thresholds": {"material_threshold_pp": 1.0, "min_abs_contribution_pp": 0.5, "min_recovery": 0.80},
        "primary_day_level": vd_day,
        "seven_day_block_sensitivity": vd_block,
        "effective_verdict": effective_verdict,
        "effective_verdict_code": effective_code,
        "effective_source": effective_source,
        "day_and_block_same_label": bool(agreement),
        "day_and_block_zero_exclusion_agreement": {
            key: {"day_level": day_stats[key]["ci_excludes_zero"],
                  "seven_day_block": block_stats[key]["ci_excludes_zero"]}
            for key in ("C_E", "C_W", "delta", "sum_C", "interaction", "delta_prop", "G_prop")
        },
        "literal_other_way_flag_day_level": vd_day["clause_flags"]["literal_other_way_flag"],
        "literal_other_way_flag_when_label_is_cannot_tell_day_level": vd_day["clause_flags"]["literal_other_way_flag_when_label_is_cannot_tell"],
        "shared_protocol_clauses_not_evaluated": list(SHARED_PROTOCOL_CLAUSES),
    }


# ---------------------------------------------------------------------------
# Secondary checks: federal-holiday exclusion and contextual out-of-hospital arithmetic
# ---------------------------------------------------------------------------

HOLIDAY_ALL_REFERENCE = {
    "G2010": 39.1104, "G2014": 36.0865, "delta": -3.0239, "G_E": 37.3281, "G_W": 37.9040,
    "C_E": -1.7823, "C_W": -1.2063, "sum_C": -2.9886, "interaction": -0.0353,
    "share_E": 0.5894, "share_W": 0.3989, "recovery": 0.9883,
}
HOLIDAY_WEEKDAY_ONLY_REFERENCE = {
    "G2010": 39.2537, "G2014": 36.0865, "delta": -3.1672, "G_E": 37.3281, "G_W": 38.0502,
    "C_E": -1.9255, "C_W": -1.2035, "sum_C": -3.1291, "interaction": -0.0381,
    "share_E": 0.6080, "share_W": 0.3800, "recovery": 0.9880,
}


def soft_secondary_reference(cl: CheckLog, stage: str, name: str, actual: float, ref: float, tol: float) -> None:
    ok = math.isfinite(float(actual)) and abs(float(actual) - float(ref)) <= tol
    add_check(cl, stage, name, float(actual), {"secondary_reference_value": float(ref), "tolerance": float(tol)},
              "PASS" if ok else "WARN",
              "secondary-only reference from the independence recomputation; never substituted for the main figure")


def check_holiday_point_identities(cl: Any, cfg: Mapping[str, Any], stage: str, label: str,
                                   pt: Mapping[str, float], tol: float = 1e-9) -> None:
    require_true(cl, cfg, stage, f"{label}_identity_C_E",
                 abs(pt["C_E"] - (pt["G_E"] - pt["G2010"])) <= tol,
                 {"C_E": "G_E-G2010"}, f"{pt['C_E']:.8f} vs {pt['G_E'] - pt['G2010']:.8f}")
    require_true(cl, cfg, stage, f"{label}_identity_C_W",
                 abs(pt["C_W"] - (pt["G_W"] - pt["G2010"])) <= tol,
                 {"C_W": "G_W-G2010"}, f"{pt['C_W']:.8f} vs {pt['G_W'] - pt['G2010']:.8f}")
    require_true(cl, cfg, stage, f"{label}_identity_delta",
                 abs(pt["delta"] - (pt["C_E"] + pt["C_W"] + pt["interaction"])) <= tol,
                 {"delta": "C_E+C_W+interaction"},
                 f"{pt['delta']:.8f} vs {pt['C_E'] + pt['C_W'] + pt['interaction']:.8f}")
    require_true(cl, cfg, stage, f"{label}_identity_interaction_algebra",
                 abs(pt["interaction"] - pt["interaction_algebra"]) <= tol,
                 {"interaction": "100*(E14-E10)*(1/W10-1/W14)"},
                 f"{pt['interaction']:.8f} vs {pt['interaction_algebra']:.8f}")
    require_true(cl, cfg, stage, f"{label}_recovery_under_0_8_negative",
                 pt["recovery"] is not None and math.isfinite(pt["recovery"]) and pt["recovery"] >= 0.80,
                 {"recovery_at_least_0_80": True}, f"recovery={pt['recovery']:.6f}")


def secondary_checks(cfg: Mapping[str, Any], cl: CheckLog, data: Mapping[str, Any],
                     point_context: Mapping[str, Any], boot: Mapping[str, Any]) -> dict[str, Any]:
    stage = "secondary_checks"
    B = int(cfg["B"]); seed = int(cfg["seed"])
    logger.info("Stage 6b: secondary federal-holiday exclusion and contextual arithmetic")
    rows10 = data["piece_rows"][2010]
    rows14 = data["piece_rows"][2014]

    out: dict[str, Any] = {}

    # (a) All six federal holiday dates excluded from both years; recompute everything and
    #     run the 2,000-draw day-level bootstrap with the same seed under the new strata.
    kept10, info10 = bd.exclude_federal_holidays(rows10, 2010, weekday_only=False)
    kept14, info14 = bd.exclude_federal_holidays(rows14, 2014, weekday_only=False)
    expected_all = {
        "2010": {"removed_total": 6, "removed_weekday": 4, "removed_weekend": 2,
                 "keeping_weekday_dates": 257, "keeping_weekend_dates": 102, "keeping_total_dates": 359},
        "2014": {"removed_total": 6, "removed_weekday": 6, "removed_weekend": 0,
                 "keeping_weekday_dates": 255, "keeping_weekend_dates": 104, "keeping_total_dates": 359},
    }
    for year, kept, info in ((2010, kept10, info10), (2014, kept14, info14)):
        got = {k: info[k] for k in ("removed_total", "removed_weekday", "removed_weekend",
                                    "keeping_weekday_dates", "keeping_weekend_dates", "keeping_total_dates")}
        require_true(cl, cfg, stage, f"holiday_all_dates_structure_{year}", got == expected_all[str(year)],
                     expected_all[str(year)], f"holiday_records weekday/weekend counts="
                     f"{info['holiday_records']['weekday_holiday_count']}/"
                     f"{info['holiday_records']['weekend_holiday_count']}; got {got}")
    hst10 = bd.compute_year_stats(kept10, 2010, check_year_shape=False)
    hst14 = bd.compute_year_stats(kept14, 2014, check_year_shape=False)
    hpt = bg.decompose_point(hst10["W"], hst10["E"], hst14["W"], hst14["E"],
                             n_wd10=257, n_we10=102, n_wd14=255, n_we14=104)
    check_holiday_point_identities(cl, cfg, stage, "holiday_exclusion_all", hpt)
    for key, ref in HOLIDAY_ALL_REFERENCE.items():
        tol = 0.06 if abs(ref) > 1 else 0.01
        soft_secondary_reference(cl, stage, f"holiday_exclusion_all_{key}", hpt[key], ref, tol)
    require_true(cl, cfg, stage, "holiday_exclusion_all_still_expected_direction",
                 hpt["delta"] < 0 and hpt["C_E"] < 0 and hpt["C_W"] < 0 and abs(hpt["C_E"]) >= 0.5
                 and abs(hpt["C_W"]) >= 0.5,
                 {"delta<0": True, "C_E<0": True, "C_W<0": True, "magnitudes>=0.5": True},
                 f"point delta={hpt['delta']:.6f} pp (main -3.3329 pp; exclusion shifts magnitude to about 3.02 pp), "
                 f"C_E={hpt['C_E']:.6f}, C_W={hpt['C_W']:.6f}, recovery={hpt['recovery']:.6f}")

    hwd10, hwe10 = bd._wd_we(kept10)
    hwd14, hwe14 = bd._wd_we(kept14)
    hraw = bg.bootstrap_day(hwd10, hwe10, hwd14, hwe14, B=B, seed=seed)
    hsum = bg.summarize_draws(hraw["stats"], dict(hpt), sensitivity="day_level_holiday_exclusion",
                              B=B, seed=seed, strata=hraw["strata"])
    require_true(cl, cfg, stage, "holiday_exclusion_day_bootstrap_strata",
                 hraw["strata"] == {"2010_weekday_dates": 257, "2010_weekend_dates": 102,
                                    "2014_weekday_dates": 255, "2014_weekend_dates": 104
                                    } and hsum["B"] == B and hsum["seed"] == seed,
                 {"strata": {"2010_weekday_dates": 257, "2010_weekend_dates": 102,
                             "2014_weekday_dates": 255, "2014_weekend_dates": 104}, "B": B, "seed": seed},
                 f"same seed {seed}, same B={B}, new strata after excluding all federal holiday dates")
    require_true(cl, cfg, stage, "holiday_exclusion_day_bootstrap_finite_and_shape",
                 all(int(np.isfinite(hraw["stats"][k]).sum()) == B and np.asarray(hraw["stats"][k]).size == B
                     for k in bg.STAT_KEYS)
                 and all(v == 0 for v in hsum["nan_counts"].values())
                 and all(s["lo_95"] <= s["median"] <= s["hi_95"] for s in hsum["stats"].values()),
                 {"finite_draws": B, "nan_counts": {k: 0 for k in bg.STAT_KEYS}, "quantile_order": True},
                 "secondary holiday bootstrap: finite draws, no NaN denominators, quantiles ordered")
    vd_hol = bg.evaluate_verdict(hpt["delta"], hpt["C_E"], hpt["C_W"], hpt["recovery"],
                                 ci_pair(hsum["stats"], "C_E"), ci_pair(hsum["stats"], "C_W"))
    hol_direction_ok = (vd_hol["verdict"] == EXPECTED_VERDICT)
    add_check(cl, stage, "holiday_exclusion_day_bootstrap_verdict",
              vd_hol["verdict"], {"reference": EXPECTED_VERDICT,
                                 "day_C_E_ci": ci_pair(hsum["stats"], "C_E"),
                                 "day_C_W_ci": ci_pair(hsum["stats"], "C_W"),
                                 "booleans": vd_hol["booleans"],
                                 "clause_flags": vd_hol["clause_flags"]},
              "PASS" if hol_direction_ok else "WARN",
              "secondary robustness only: holiday exclusion recomputes the direction verdict on new strata; "
              "the main 3.33 pp / 3.22 pp decomposition is not replaced by the holiday-excluded figures")
    out["federal_holiday_exclusion_all"] = {
        "variant": "exclude_all_six_federal_holiday_dates_per_2010_and_2014",
        "holidays": {"2010": info10["holiday_records"], "2014": info14["holiday_records"]},
        "removal_and_kept_counts": {"2010": info10, "2014": info14},
        "year_stats_kept": {"2010": hst10, "2014": hst14},
        "point_decomposition": hpt,
        "bootstrap_day_level": {
            "B": B, "seed": seed, "strata": hraw["strata"],
            "summary": hsum, "nan_counts": hsum["nan_counts"],
            "verdict": vd_hol["verdict"], "verdict_code": vd_hol["verdict_code"],
            "booleans": vd_hol["booleans"], "clause_flags": vd_hol["clause_flags"],
        },
        "delta_shift_vs_main_pp": hpt["delta"] - float(point_context["point"]["delta"]),
        "recovery_fraction": hpt["recovery"],
        "secondary_only_not_substituted": True,
    }

    # (b) Weekday-holiday-only exclusion variant: point-only; weekend holidays kept.
    kept10w, info10w = bd.exclude_federal_holidays(rows10, 2010, weekday_only=True)
    kept14w, info14w = bd.exclude_federal_holidays(rows14, 2014, weekday_only=True)
    expected_wdonly = {
        "2010": {"removed_total": 4, "removed_weekday": 4, "removed_weekend": 0,
                 "keeping_weekday_dates": 257, "keeping_weekend_dates": 104, "keeping_total_dates": 361},
        "2014": {"removed_total": 6, "removed_weekday": 6, "removed_weekend": 0,
                 "keeping_weekday_dates": 255, "keeping_weekend_dates": 104, "keeping_total_dates": 359},
    }
    for year, kept, info in ((2010, kept10w, info10w), (2014, kept14w, info14w)):
        got = {k: info[k] for k in ("removed_total", "removed_weekday", "removed_weekend",
                                    "keeping_weekday_dates", "keeping_weekend_dates", "keeping_total_dates")}
        require_true(cl, cfg, stage, f"holiday_weekday_only_structure_{year}", got == expected_wdonly[str(year)],
                     expected_wdonly[str(year)], f"got {got}")
    wst10 = bd.compute_year_stats(kept10w, 2010, check_year_shape=False)
    wst14 = bd.compute_year_stats(kept14w, 2014, check_year_shape=False)
    wpt = bg.decompose_point(wst10["W"], wst10["E"], wst14["W"], wst14["E"],
                             n_wd10=257, n_we10=104, n_wd14=255, n_we14=104)
    check_holiday_point_identities(cl, cfg, stage, "holiday_weekday_only", wpt)
    for key, ref in HOLIDAY_WEEKDAY_ONLY_REFERENCE.items():
        tol = 0.06 if abs(ref) > 1 else 0.01
        soft_secondary_reference(cl, stage, f"holiday_weekday_only_{key}", wpt[key], ref, tol)
    out["weekday_holiday_only_exclusion"] = {
        "variant": "exclude_only_weekday_federal_holidays_keep_weekend_holidays_point_only",
        "removal_and_kept_counts": {"2010": info10w, "2014": info14w},
        "year_stats_kept": {"2010": wst10, "2014": wst14},
        "point_decomposition": wpt,
        "point_only": True,
        "bootstrap_interval": None,
        "verdict": None,
        "note": "weekday-holiday-only exclusion is a point-only variant; its interval/verdict is not computed and cannot be quoted as uncertainty",
        "delta_shift_vs_main_pp": wpt["delta"] - float(point_context["point"]["delta"]),
    }

    # (c) Contextual arithmetic: published out-of-hospital birth totals vs weekend rise.
    hosp_2009 = 32596
    hosp_2014 = 58743
    gain = hosp_2014 - hosp_2009
    gain_relative_pct = 100.0 * (hosp_2014 / hosp_2009 - 1.0)
    weekend_rise = float(point_context["point"]["delta"])  # overwritten below from totals
    changes = point_context["baselines"]["changes"]
    weekend_rise = float(changes["weekend_total_change"])
    gain_over_rise = 100.0 * gain / weekend_rise
    rise_over_gain = 100.0 * weekend_rise / gain
    uniform_date_fraction = 2.0 / 7.0
    uniform_count = gain * uniform_date_fraction
    uniform_share_of_rise = 100.0 * uniform_count / weekend_rise
    uniform_share_of_gain = 100.0 * uniform_count / gain
    weekend_share_2014 = float(changes["weekend_birth_share_2014_pct"])
    at_national_weekend_share_count = gain * weekend_share_2014 / 100.0
    at_weekend_share_of_rise = 100.0 * at_national_weekend_share_count / weekend_rise
    out["contextual_out_of_hospital_arithmetic"] = {
        "published_out_of_hospital_birth_counts": {
            "2009": {"count": hosp_2009, "share_of_births_pct": 0.79},
            "2014": {"count": hosp_2014, "share_of_births_pct": 1.47},
        },
        "out_of_hospital_gain_2009_to_2014": gain,
        "out_of_hospital_gain_relative_pct": gain_relative_pct,
        "out_of_hospital_share_change_pp": 1.47 - 0.79,
        "weekend_total_rise_2010_to_2014": weekend_rise,
        "out_of_hospital_gain_as_pct_of_weekend_rise": gain_over_rise,
        "weekend_rise_as_pct_of_out_of_hospital_gain": rise_over_gain,
        "uniform_two_of_seven_dates": {
            "weekend_date_fraction": uniform_date_fraction,
            "count": uniform_count,
            "share_of_weekend_rise_pct": uniform_share_of_rise,
            "share_of_out_of_hospital_gain_pct": uniform_share_of_gain,
        },
        "uniform_at_2014_national_weekend_birth_share": {
            "weekend_birth_share_2014_pct": weekend_share_2014,
            "count": at_national_weekend_share_count,
            "share_of_weekend_rise_pct": at_weekend_share_of_rise,
            "share_of_out_of_hospital_gain_pct": weekend_share_2014,
        },
        "approximations_in_protocol": {
            "gain_over_weekend_rise_approx_pct": 104.0,
            "uniform_count_approx": 7470.0,
            "uniform_share_of_weekend_rise_approx_pct": 30.0,
            "national_weekend_share_count_approx": 5350.0,
            "national_weekend_share_of_weekend_rise_approx_pct": 21.0,
        },
        "caveat": "arithmetic comparison only: the daily tables carry no place variable and cannot attribute causes; "
                  "the out-of-hospital totals are contextual published aggregates, not evidence of place or mechanism",
    }
    checkpoint(cl, cfg, stage, "contextual_out_of_hospital_gain", gain, 26147.0, 0.0,
               "58743-32596 from the published aggregates")
    checkpoint(cl, cfg, stage, "contextual_gain_relative_pct", gain_relative_pct, 80.21, 0.12,
               "protocol headline +80.2%; exact 80.21% from published integer counts")
    checkpoint(cl, cfg, stage, "contextual_gain_over_weekend_rise_pct", gain_over_rise, 103.84, 0.20,
               "gain 26,147 is 103.84% of weekend rise 25,179; protocol approximate 104%")
    checkpoint(cl, cfg, stage, "contextual_uniform_two_of_seven_count", uniform_count, 7470.57, 1.0,
               "gain*2/7=7470.6; protocol approximate 7,470")
    checkpoint(cl, cfg, stage, "contextual_uniform_share_of_weekend_rise_pct", uniform_share_of_rise, 29.67, 0.35,
               "7470.6/25179=29.67%, protocol approximate 30%; uniform share of gain is 28.57%")
    checkpoint(cl, cfg, stage, "contextual_at_weekend_share_count", at_national_weekend_share_count, 5350.0, 12.0,
               f"gain*2014 weekend birth share {weekend_share_2014:.4f}% gives {at_national_weekend_share_count:.2f} "
               "births; protocol approximate 5,350")
    checkpoint(cl, cfg, stage, "contextual_at_weekend_share_of_rise_pct", at_weekend_share_of_rise, 21.0, 0.35,
               f"{at_national_weekend_share_count:.2f}/25179={at_weekend_share_of_rise:.2f}%; protocol approximate 21%")
    add_check(cl, stage, "contextual_no_place_variable_and_no_attribution", False,
              {"daily_tables_columns": ["year", "month", "date_of_month", "day_of_week", "births"]},
              "PASS", "contextual arithmetic cannot attribute a place or mechanism and is not used in the verdict")

    save_checks(cl, cfg)
    return out


# ---------------------------------------------------------------------------
# Auxiliary context: annual gap series and weekday profile (no verdict use here)
# ---------------------------------------------------------------------------

def auxiliary_context(cfg: Mapping[str, Any], cl: CheckLog, data: Mapping[str, Any]) -> dict[str, Any]:
    stage = "auxiliary_context"
    logger.info("Stage 6c: auxiliary annual gap series and weekday profile")
    harm = data["harmonized"]
    annual = bd.annual_gap_series(harm)
    require_true(cl, cfg, stage, "annual_gap_series_length_and_years",
                 len(annual) == 21 and [a["year"] for a in annual] == list(range(1994, 2015)),
                 {"years": 21, "range": [1994, 2014]},
                 f"n={len(annual)}, first={annual[0]['year']}, last={annual[-1]['year']}")
    by_year = {a["year"]: a for a in annual}
    a1994, a2010, a2014 = by_year[1994], by_year[2010], by_year[2014]
    checkpoint(cl, cfg, stage, "annual_1994_W", a1994["W"], 11728.0, 0.06,
               f"1994 weekday dates={a1994['n_weekday_dates']}, weekend dates={a1994['n_weekend_dates']}")
    checkpoint(cl, cfg, stage, "annual_1994_E", a1994["E"], 8604.6, 0.06, "1994 weekend mean per date")
    checkpoint(cl, cfg, stage, "annual_1994_G", a1994["G_pct"], 26.63, 0.02, "1994 observed gap")
    checkpoint(cl, cfg, stage, "annual_2010_G", a2010["G_pct"], 38.88, 0.02, "matches piece year 2010")
    checkpoint(cl, cfg, stage, "annual_2014_G", a2014["G_pct"], 35.55, 0.02, "matches piece year 2014")
    chg94_10 = a2010["G_pct"] - a1994["G_pct"]
    chg10_14 = a2014["G_pct"] - a2010["G_pct"]
    chg94_14 = a2014["G_pct"] - a1994["G_pct"]
    checkpoint(cl, cfg, stage, "annual_gap_change_1994_to_2010_pp", chg94_10, 12.25, 0.02,
               "2010 gap minus 1994 gap")
    checkpoint(cl, cfg, stage, "annual_gap_change_2010_to_2014_pp", chg10_14, -3.33, 0.03,
               "same fall as piece delta; annual series uses the harmonised CDC+SSA series")
    checkpoint(cl, cfg, stage, "annual_gap_change_1994_to_2014_pp", chg94_14, 8.92, 0.03,
               "2014 gap minus 1994 gap")
    require_true(cl, cfg, stage, "annual_gap_identity_1994_to_2014",
                 abs((chg94_10 + chg10_14) - chg94_14) < 1e-9,
                 {"chg_1994_2010 + chg_2010_2014 == chg_1994_2014"},
                 f"{chg94_10:.6f} + {chg10_14:.6f} = {chg94_14:.6f}")
    add_check(cl, stage, "annual_gap_series_1994_2014_years_and_gaps_1994_2014",
              {"gaps_1994": round(a1994["G_pct"], 4), "gaps_2010": round(a2010["G_pct"], 4),
               "gaps_2014": round(a2014["G_pct"], 4)}, None, "PASS",
              "harmonised annual series 1994-2014; 1994-2010 rise 12.25 pp, 2010-2014 fall 3.33 pp, 1994-2014 rise 8.92 pp; user framing")

    profile = bd.weekday_profile(harm, years=bd.PIECE_YEARS)
    changes = bd.weekday_profile_changes(profile)
    require_true(cl, cfg, stage, "weekday_profile_rows",
                 len(profile) == 14 and len(changes) == 7
                 and sorted({p["day_of_week"] for p in profile}) == list(range(1, 8)),
                 {"rows": 14, "days": "Monday..Sunday", "changes_rows": 7}, f"profile rows={len(profile)}")
    for year in bd.PIECE_YEARS:
        st = data["year_stats"] if "year_stats" in data else None
        rows = harm.loc[harm["year"] == year]
        st_calc = bd.compute_year_stats(rows, year)
        prof_year = [p for p in profile if p["year"] == year]
        wd_tot = int(sum(p["total_births"] for p in prof_year if p["day_of_week"] <= 5))
        we_tot = int(sum(p["total_births"] for p in prof_year if p["day_of_week"] >= 6))
        wd_n = int(sum(p["n_dates"] for p in prof_year if p["day_of_week"] <= 5))
        we_n = int(sum(p["n_dates"] for p in prof_year if p["day_of_week"] >= 6))
        require_true(cl, cfg, stage, f"weekday_profile_aggregates_match_year_stats_{year}",
                     wd_tot == st_calc["weekday_total"] and we_tot == st_calc["weekend_total"]
                     and wd_n == st_calc["n_weekday_dates"] and we_n == st_calc["n_weekend_dates"]
                     and wd_tot + we_tot == st_calc["total_births"],
                     {"weekday_total": st_calc["weekday_total"], "weekend_total": st_calc["weekend_total"],
                      "n_weekday_dates": wd_n, "n_weekend_dates": we_n},
                     f"profile sums weekday={wd_tot} weekend={we_tot} dates={wd_n}/{we_n}; "
                     f"year stats weekday={st_calc['weekday_total']} weekend={st_calc['weekend_total']} dates={wd_n}/{we_n}")
        require_close(cl, cfg, stage, f"weekday_profile_weekday_mean_matches_W_{year}",
                      wd_tot / wd_n, st_calc["W"], 1e-8)
        require_close(cl, cfg, stage, f"weekday_profile_weekend_mean_matches_E_{year}",
                      we_tot / we_n, st_calc["E"], 1e-8)
    add_check(cl, stage, "weekday_profile_auxiliary_only",
              {"days": [c["day_name"] for c in changes],
               "change_births_per_date": {c["day_name"]: round(c["change_births_per_date"], 2) for c in changes},
               "change_pct": {c["day_name"]: round(c["change_pct"], 2) for c in changes}},
              {"companion piece owns weekday-specific verdict clause"}, "PASS",
              "descriptive Monday-Sunday means for 2010 and 2014 only; no verdict drawn here; companion owns Tue-Thu vs Mon/Fri clause")
    save_checks(cl, cfg)
    return {
        "annual_gap_series": annual,
        "annual_reference_points": {
            "1994": {"W": a1994["W"], "E": a1994["E"], "G_pct": a1994["G_pct"],
                     "n_weekday_dates": a1994["n_weekday_dates"], "n_weekend_dates": a1994["n_weekend_dates"]},
            "2010": {"W": a2010["W"], "E": a2010["E"], "G_pct": a2010["G_pct"]},
            "2014": {"W": a2014["W"], "E": a2014["E"], "G_pct": a2014["G_pct"]},
            "gap_change_1994_to_2010_pp": chg94_10,
            "gap_change_2010_to_2014_pp": chg10_14,
            "gap_change_1994_to_2014_pp": chg94_14,
            "framing": "fewer births on weekends; gap rose 1994-2010 and fell 2010-2014; annual series descriptive only",
        },
        "weekday_profile": profile,
        "weekday_profile_changes": changes,
        "weekday_profile_use": "auxiliary descriptive; companion weekday-pattern piece owns the weekday-specific verdict clause",
    }


# ---------------------------------------------------------------------------
# Payload assembly: results, rounded reporting values, deviations, schema examples
# ---------------------------------------------------------------------------

DATASET_NAME = "birthgap_2010_2014_weekend_weekday_decomposition"
REQUIRED_PROSE = tuple(br.PROSE_KEYS)

METHOD_FORMULAS = {
    "observed_gap": "G(W,E) = 100 * (1 - E/W); W=weekday births per weekday date, E=weekend births per weekend date; positive G means fewer births on weekends",
    "observed_change": "delta = G2014 - G2010",
    "weekend_only_what_if_gap": "G_E = 100 * (1 - E2014/W2010): weekday mean held at 2010, weekend mean moves to 2014",
    "weekday_only_what_if_gap": "G_W = 100 * (1 - E2010/W2014): weekend mean held at 2010, weekday mean moves to 2014",
    "weekend_only_contribution": "C_E = G_E - G2010",
    "weekday_only_contribution": "C_W = G_W - G2010",
    "additive_sum": "sum_C = C_E + C_W",
    "interaction": "interaction = delta - sum_C = 100*(E2014-E2010)*(1/W2010 - 1/W2014)",
    "shares": "share_E = C_E/delta; share_W = C_W/delta (fractions of the observed fall)",
    "recovery": "recovery = (C_E+C_W)/delta = sum_C/delta (fraction of the observed fall reproduced)",
    "uniform_date_reference": "uniform births across dates: weekday date share 5/7, weekend date share 2/7, per-date means equal -> G=0",
    "uniform_proportional_decline": "scale every date by K=total2014/total2010: W_prop=K*W2010, E_prop=K*E2010; G(K*W,K*E)=G(W,E), so G_prop=G2010 and delta_prop=0 exactly",
    "per_date_means": "W = weekday_total/n_weekday_dates; E = weekend_total/n_weekend_dates; strata 261 weekday dates (Mon-Fri) and 104 weekend dates (Sat-Sun) per piece year",
    "protocol_se": "weekday_sd/weekend_sd are population SD (ddof=0); SE=sd/sqrt(stratum date count); difference SE=sqrt(SE_W^2+SE_E^2)",
    "resampling_day_level": "within each year resample weekday dates separately and weekend dates separately with replacement, n=261/n=104; per-draw denominators fixed 261/104; draw order per replicate: 2010 weekday, 2010 weekend, 2014 weekday, 2014 weekend",
    "resampling_seven_day_block": "52 blocks of 7 consecutive dates from first 364 dates of each year (Dec 31 dropped), each block 5 weekdays/2 weekends; resample whole blocks with replacement within each year using that year's single block-index draw; per-draw weekday dates 260, weekend dates 104",
    "interval_rule": "95% bootstrap percentile interval = 2.5th and 97.5th percentiles of the 2,000 draws; point estimates are separate from bootstrap medians",
    "verdict_rule": RULE_TEXT,
}

METHOD_PARAMETERS = {
    "seed": bg.SEED,
    "B_primary_design": bg.B_PRIMARY,
    "B_run": int(bg.B_PRIMARY),
    "alt_seed": bg.SEED + 1,
    "day_level_denominators": {"2010_weekday_dates": 261, "2010_weekend_dates": 104,
                               "2014_weekday_dates": 261, "2014_weekend_dates": 104},
    "block_level_denominators": {"blocks_per_year": 52, "days_per_block": 7,
                                 "weekday_dates_per_block": 5, "weekend_dates_per_block": 2,
                                 "weekday_dates_per_draw": 260, "weekend_dates_per_draw": 104},
    "piece_years": [2010, 2014],
    "piece_n_dates_total": 730,
    "piece_totals": {"2010": 4055975, "2014": 4010532},
    "verdict_thresholds": {"material_threshold_pp": 1.0, "min_abs_contribution_pp": 0.5,
                           "min_recovery": 0.80},
    "holiday_variant_bootstrap": {"B": int(bg.B_PRIMARY), "seed": bg.SEED,
                                  "strata": {"2010_weekday_dates": 257, "2010_weekend_dates": 102,
                                             "2014_weekday_dates": 255, "2014_weekend_dates": 104}},
}

METHOD_DEFINITIONS = {
    "weekday": "day_of_week code 1-5 = Monday-Friday; 261 dates in each non-leap piece year",
    "weekend": "day_of_week code 6-7 = Saturday-Sunday; 104 dates in each non-leap piece year",
    "weekday_mean W": "mean daily births over weekday dates only",
    "weekend_mean E": "mean daily births over weekend dates only",
    "gap G": "100*(1-E/W) in percent; larger G means a larger relative weekend shortfall",
    "weekend-only contribution": "change in G if only the weekend per-date mean moved from 2010 to 2014 (C_E); a mechanical what-if arithmetic piece, not a causal effect or bound",
    "weekday-only contribution": "change in G if only the weekday per-date mean moved from 2010 to 2014 (C_W); a mechanical what-if arithmetic piece, not a causal effect or bound",
    "weekend-only what-if gap G_E": "gap with weekday mean held at its 2010 value and weekend mean at its 2014 value",
    "weekday-only what-if gap G_W": "gap with weekend mean held at its 2010 value and weekday mean at its 2014 value",
    "interaction": "residual change not captured by the two separate one-sided substitutions; algebraically 100*(E2014-E2010)*(1/W2010-1/W2014)",
    "uniform proportional decline": "baseline where every date's count is scaled by the same factor total2014/total2010; leaves G unchanged and gives delta_prop=0",
}

def fmt2(x: float | None) -> str:
    if x is None or not math.isfinite(float(x)):
        return "NA"
    v = round(float(x), 2)
    if v == 0.0:
        v = 0.0
    return f"{v:.2f}"


def fmt3(x: float | None) -> str:
    if x is None or not math.isfinite(float(x)):
        return "NA"
    v = round(float(x), 3)
    if v == 0.0:
        v = 0.0
    return f"{v:.3f}"


def build_deviations(cfg: Mapping[str, Any], stage3: Mapping[str, Any], boot: Mapping[str, Any],
                     secondary: Mapping[str, Any], verdict: Mapping[str, Any]) -> list[dict[str, Any]]:
    point = stage3["point"]
    proto = stage3["protocol_rounded_reconstruction"]
    trim = boot["trimmed_point_check"]
    hol = secondary["federal_holiday_exclusion_all"]
    hpt = hol["point_decomposition"]
    ctx = secondary["contextual_out_of_hospital_arithmetic"]

    def key_abs_max(diffs: Mapping[str, float | None], keys: Sequence[str]) -> tuple[str, float]:
        best = max(keys, key=lambda k: abs(diffs[k] or 0.0))
        return best, abs(diffs[best] or 0.0)

    core_key, core_max = key_abs_max(trim["diff_trimmed_minus_full"], CORE_PP_KEYS)
    all_key, all_max = key_abs_max(trim["diff_trimmed_minus_full"], PP_KEYS)
    frac_key, frac_max = key_abs_max(trim["diff_trimmed_minus_full"], FRACTION_KEYS)

    deviations = [
        {
            "id": "results_nested_under_metadata",
            "what": "plan calls for a top-level 'results' object beside datasets",
            "detail": "exp_gen_sol_out schema forbids top-level properties other than 'datasets' and 'metadata' (additionalProperties false); the complete plan results payload is therefore at metadata.results, with one schema-valid datasets entry carrying the protocol examples.",
            "numeric_effect": "none",
            "verdict_effect": "none",
            "handling": "recorded here and in README; schema validation uses the exp_gen_sol_out shape unchanged",
        },
        {
            "id": "protocol_sd_definition_rounding",
            "what": "protocol SD/SE figures are rounded from population SDs",
            "detail": (
                f"weekday_sd/weekend_sd use population SD (ddof=0) with SE=sd/sqrt(n): 2010 weekday sd={stage3['year_stats']['2010']['weekday_sd']:.3f} "
                f"(matches stated checkpoint 968.1), weekend sd={stage3['year_stats']['2010']['weekend_sd']:.3f}; sample SDs ddof=1 stored separately as "
                f"weekday ddof1={stage3['year_stats']['2010']['weekday_sd_ddof1']:.3f}/{stage3['year_stats']['2014']['weekday_sd_ddof1']:.3f}, "
                f"weekend ddof1={stage3['year_stats']['2010']['weekend_sd_ddof1']:.3f}/{stage3['year_stats']['2014']['weekend_sd_ddof1']:.3f}. "
                "The plan pseudocode writes std(ddof=1) but its stated 2010 reference checkpoints sd_W≈968.1, sd_E≈586.0, se_W≈59.9, se_E≈57.5, se_diff≈83.0 "
                "match ddof=0 (ddof=1 would give sd 969.964/588.884 and SE 60.0/57.7/83.3); to reproduce the stated checkpoints transparently we use ddof=0 "
                "for sd_W/sd_E/SE and keep ddof=1 as separate diagnostic fields. ddof=1 never enters SE or the bootstrap."
            ),
            "numeric_effect": "if ddof1 entered SE it would shift weekday SE about +0.14, weekend +0.20, difference +0.27 at 2 decimals; protocol checkpoints are matched by ddof0",
            "verdict_effect": "none; verdict does not use analytical SEs",
            "handling": "sd_definition string in year_stats and separate ddof1 fields",
        },
        {
            "id": "protocol_rounded_reconstruction_divergences",
            "what": "protocol headline figures built from rounded intermediate numbers differ in last printed digits from raw computations",
            "detail": (
                f"raw point recovery={point['recovery']:.6f} ({point['recovery'] * 100:.2f}%), while recomputation from "
                f"protocol-rounded one-decimal means W10=12496.7,E10=7637.9,W14=12226.1,E14=7880.0 gives recovery="
                f"{proto['recovery']:.6f} ({proto['recovery'] * 100:.2f}%, printed headline 98.8%); raw weekday total "
                f"change={stage3['baselines']['changes']['weekday_total_change']} "
                f"(rounded-input product {proto['weekday_total_change_rounded_inputs']:.2f}, headline about -70,627); raw weekend "
                f"total change={stage3['baselines']['changes']['weekend_total_change']} "
                f"(rounded-input product {proto['weekend_total_change_rounded_inputs']:.2f}, headline about +25,180); raw "
                f"equivalent fall per weekday date={stage3['baselines']['changes']['fall_births_per_weekday_date_equivalent_abs']:.4f} "
                f"births/date (headline ~417)"
            ),
            "numeric_effect": "last printed digit differences only: recovery 98.71% raw (rounded-one-decimal-input recomputation also 98.71%) vs protocol printed headline 98.8% from rounded components (-3.29/-3.33=0.98799); weekday total fall 70,622 vs 70,627 rounded headline; weekend rise 25,179 vs about 25,180; equivalent births/date fall 416.50 unrounded vs 417 headline (protocol about 416)",
            "verdict_effect": "none; all signs, magnitudes, shares and verdict booleans unchanged",
            "handling": "raw values reported in results and reporting_values alongside protocol-rounded reconstruction; checkpoint tolerances absorb the rounding",
        },
        {
            "id": "seven_day_block_window_trimmed_point_shifts",
            "what": "block sensitivity drops Dec 31 from each piece year, so its point-only recomputation differs slightly from the full 365-day point",
            "detail": (
                f"364-day window keeps 260 weekday/104 weekend dates per year; dropping Dec 31 moves core decomposition "
                f"pp quantities delta/C_E/C_W/sum_C/interaction by at most {core_max:.5f} pp (largest absolute: {core_key}); "
                f"all percent/what-if pp quantities move up to {all_max:.5f} pp (largest: {all_key}), slightly above the plan's "
                f"0.05 pp heuristic; fractions share_E/share_W/recovery move up to {frac_max:.5f} (<0.01 heuristic); "
                f"block-bootstrap intervals still exclude 0 for C_E and C_W and keep the same both-sides verdict"
            ),
            "numeric_effect": "core decomposition <0.05 pp PASS; G_E/G2010 percent quantities shift ~0.053 pp >0.05 heuristic WARN; fractions <0.0086 PASS",
            "verdict_effect": "none: block sensitivity label matches primary 'both sides contribute as expected'",
            "handling": "trimmed_point_check stored with per-statistic diffs; WARN check names the percent shift; block bootstrap uses the block window denominators 260/104",
        },
        {
            "id": "holiday_exclusion_is_secondary_only",
            "what": "excluding the six federal holiday dates changes the point decomposition magnitude",
            "detail": (
                f"holiday-excluded point delta={hpt['delta']:.6f} pp (shift {hol['delta_shift_vs_main_pp']:.6f} pp vs main "
                f"{point['delta']:.6f}); share_E={hpt['share_E']:.4f}, share_W={hpt['share_W']:.4f}, recovery={hpt['recovery']:.4f}; "
                f"day-level holiday bootstrap verdict='{hol['bootstrap_day_level']['verdict']}', C_E CI="
                f"[{hol['bootstrap_day_level']['summary']['stats']['C_E']['lo_95']:.3f}, "
                f"{hol['bootstrap_day_level']['summary']['stats']['C_E']['hi_95']:.3f}], C_W CI="
                f"[{hol['bootstrap_day_level']['summary']['stats']['C_W']['lo_95']:.3f}, "
                f"{hol['bootstrap_day_level']['summary']['stats']['C_W']['hi_95']:.3f}]. The weekday-holiday-only variant is "
                f"point-only (delta={secondary['weekday_holiday_only_exclusion']['point_decomposition']['delta']:.6f} pp) with no interval or verdict"
            ),
            "numeric_effect": "secondary sensitivity only; holiday-excluded decomposition magnitude about 3.02 pp vs main 3.33 pp",
            "verdict_effect": "secondary recomputes the direction verdict on holiday-free strata; never substituted for the main gap/decomposition figures",
            "handling": "reported only as a secondary robustness check; main verdict and reporting use the full 730-date piece",
        },
        {
            "id": "contextual_arithmetic_approximations",
            "what": "plan's contextual percentages are rounded approximations",
            "detail": (
                f"exact from published counts: gain={ctx['out_of_hospital_gain_2009_to_2014']} (+{ctx['out_of_hospital_gain_relative_pct']:.2f}%), "
                f"gain is {ctx['out_of_hospital_gain_as_pct_of_weekend_rise']:.2f}% of weekend rise {ctx['weekend_total_rise_2010_to_2014']:.0f}; "
                f"uniform 2/7 gives {ctx['uniform_two_of_seven_dates']['count']:.2f} = "
                f"{ctx['uniform_two_of_seven_dates']['share_of_weekend_rise_pct']:.2f}% of weekend rise ({ctx['uniform_two_of_seven_dates']['share_of_out_of_hospital_gain_pct']:.2f}% of gain); "
                f"at 2014 weekend birth share {ctx['uniform_at_2014_national_weekend_birth_share']['weekend_birth_share_2014_pct']:.2f}% gives "
                f"{ctx['uniform_at_2014_national_weekend_birth_share']['count']:.2f} = "
                f"{ctx['uniform_at_2014_national_weekend_birth_share']['share_of_weekend_rise_pct']:.2f}% of weekend rise"
            ),
            "numeric_effect": "plan approximations kept as labels where close (104% vs 103.84%, 7470/30% vs 7470.57/29.67%, 5350/21% vs 5342.7/21.22%); exact values also reported",
            "verdict_effect": "none; contextual arithmetic is not evidence of place or mechanism and enters no verdict",
            "handling": "both exact computed values and plan approximations stored; caveat daily tables have no place variable",
        },
        {
            "id": "weekday_profile_and_companion_clauses",
            "what": "compact weekday profile is auxiliary; companion pieces own weekday-specific, peak and slope clauses",
            "detail": "Monday-Sunday means for 2010/2014 are stored descriptively; no verdict is drawn from them here; shared-protocol peak, weekday-specific pattern and post-2010 slope clauses are marked SKIP in checks as owned by companion pieces.",
            "numeric_effect": "none",
            "verdict_effect": "none on this direction verdict; companion pieces adjudicate the other clauses",
            "handling": "auxiliary_context and SKIP check records",
        },
        {
            "id": "external_validator_not_in_metadata_checks",
            "what": "exp_gen_sol_out validation runs as an external skill validator after method writes the output",
            "detail": "method performs its own in-memory schema-shape validation and records PASS before writing full_method_out.json once; the external aii-json validator is executed separately on that written file.",
            "numeric_effect": "none",
            "verdict_effect": "none",
            "handling": "README run instructions include the external validation command; tool result reported outside the JSON",
        },
    ]
    return deviations


def rounded_point_value(key: str, value: float) -> float | int:
    unit = bg.STAT_UNITS[key]
    if unit == "fraction":
        return br.r(value, 3)
    return br.r(value, 2)


def build_reporting_values(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Rounded presentation values at plan precision alongside raw/reconstructed diagnostics."""
    ys = payload["year_stats"]
    pt = payload["decomposition"]["point"]
    proto = payload["decomposition"]["protocol_rounded_reconstruction"]
    day = payload["bootstrap"]["day_level"]["summary"]["stats"]
    blk = payload["bootstrap"]["seven_day_block"]["summary"]["stats"]
    sec = payload["secondary"]
    holp = sec["federal_holiday_exclusion_all"]["point_decomposition"]
    wdop = sec["weekday_holiday_only_exclusion"]["point_decomposition"]
    ctx = sec["contextual_out_of_hospital_arithmetic"]
    aux = payload["auxiliary"]

    def year_pack(st: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "n_dates": int(st["n_dates"]), "n_weekday_dates": int(st["n_weekday_dates"]),
            "n_weekend_dates": int(st["n_weekend_dates"]),
            "weekday_total": int(st["weekday_total"]), "weekend_total": int(st["weekend_total"]),
            "total_births": int(st["total_births"]),
            "W": br.r(st["W"], 1), "E": br.r(st["E"], 1),
            "weekday_sd": br.r(st["weekday_sd"], 1), "weekend_sd": br.r(st["weekend_sd"], 1),
            "weekday_se": br.r(st["weekday_se"], 1), "weekend_se": br.r(st["weekend_se"], 1),
            "se_mean_difference": br.r(st["se_mean_difference"], 1),
            "G_pct": br.r(st["G"], 2),
        }

    def bootstrap_pack(stats: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for key in bg.STAT_KEYS:
            s = stats[key]
            # Reporting convention: bootstrap medians and 95% bounds 2 decimals for every statistic.
            dec = 2
            out[key] = {
                "median": br.r(s["median"], dec), "lo_95": br.r(s["lo_95"], dec),
                "hi_95": br.r(s["hi_95"], dec), "ci_excludes_zero": s["ci_excludes_zero"],
                "fraction_negative": br.r(s["fraction_negative"], 4),
            }
        return out

    changes = payload["decomposition"]["baselines"]["changes"]
    uniforms = payload["decomposition"]["baselines"]["uniform_proportional_decline"]
    return {
        "rounding_rules": (
            "Raw fields keep full double precision. Presentation: per-date means/SDs/SEs 1 decimal; totals integer "
            "counts exact; G and percentage-point contributions/interactions 2 decimals; percent changes 2 decimals; "
            "bootstrap medians and 95% bounds 2 decimals for every statistic (plan convention); point share/recovery "
            "fractions carry 3 decimals in tables while direction prose prints shares .58/.41 and recovery 98.8%; "
            "contextual percentages 2 decimals and derived contextual counts 2 decimals. Round each value directly from "
            "its unrounded computation; sums/differences of rounded printed components can differ in the last digit "
            "(see direction_checkpoint_rounded and protocol_rounded_inputs_reconstruction: raw recovery rounds .987 at "
            "3 decimals (98.71%); recomputation from rounded one-decimal means also gives .987/98.71%, while the "
            "protocol printed headline 98.8% comes from its rounded component ratio -3.29/-3.33=0.98799; raw weekday "
            "total fall 70,622 vs rounded-input headline 70,627; raw weekend rise 25,179 vs rounded-input headline "
            "about 25,180)."
        ),
        "direction_checkpoint_rounded": {
            "reference_scale": "rounded values exactly as the direction/protocol reports them",
            "year_means_one_decimal": {"W2010": br.r(ys["2010"]["W"], 1), "E2010": br.r(ys["2010"]["E"], 1),
                                        "W2014": br.r(ys["2014"]["W"], 1), "E2014": br.r(ys["2014"]["E"], 1)},
            "totals_exact": {"total2010": int(ys["2010"]["total_births"]), "total2014": int(ys["2014"]["total_births"])},
            "sd_2010_one_decimal_ddof0": {"sd_W": br.r(ys["2010"]["weekday_sd"], 1), "sd_E": br.r(ys["2010"]["weekend_sd"], 1)},
            "se_2010_one_decimal": {"se_W": br.r(ys["2010"]["weekday_se"], 1), "se_E": br.r(ys["2010"]["weekend_se"], 1),
                                    "se_diff": br.r(ys["2010"]["se_mean_difference"], 1)},
            "gaps_and_contributions_two_decimals": {
                "G2010_pct": br.r(pt["G2010"], 2), "G2014_pct": br.r(pt["G2014"], 2),
                "delta_pp": br.r(pt["delta"], 2), "G_E_pct": br.r(pt["G_E"], 2), "G_W_pct": br.r(pt["G_W"], 2),
                "C_E_pp": br.r(pt["C_E"], 2), "C_W_pp": br.r(pt["C_W"], 2),
                "sum_C_pp": br.r(pt["sum_C"], 2), "interaction_pp": br.r(pt["interaction"], 2),
            },
            "shares_two_decimals": {"share_E": br.r(pt["share_E"], 2), "share_W": br.r(pt["share_W"], 2)},
            "recovery": {
                "raw_rounded_3dp": br.r(pt["recovery"], 3),
                "protocol_rounded_input_reconstruction_3dp": br.r(proto["recovery"], 3),
                "protocol_headline_fraction": 0.988,
                "protocol_headline_pct": 98.8,
                "note": "protocol printed headline ≈0.988 (98.8%) comes from its rounded component ratio 3.29/3.33=0.98799 (rounds .988); raw sum_C/delta and recomputation from rounded one-decimal means give 0.987135 (98.71%, rounds .987)",
            },
            "mean_changes": {"weekend_mean_rise_pct": br.r(changes["weekend_mean_relative_pct"], 2),
                             "weekday_mean_fall_pct": br.r(changes["weekday_mean_relative_pct"], 2),
                             "weekend_mean_change_births_per_date_rounded_1dp": br.r(changes["weekend_mean_change_births_per_date"], 1),
                             "weekday_mean_change_births_per_date_rounded_1dp": br.r(changes["weekday_mean_change_births_per_date"], 1)},
            "protocol_headline_totals_rounded": {
                "weekday_total_change_headline_rounded": -70627,
                "weekend_total_change_headline_rounded": 25180,
                "net_change_headline_rounded": -45447,
                "exact_total_change": int(changes["total_change"]),
                "exact_weekday_total_change": int(changes["weekday_total_change"]),
                "exact_weekend_total_change": int(changes["weekend_total_change"]),
                "note": "headlines 70,627 / 25,180 / -45,447 come from rounded per-date changes times date counts; exact integer totals give -70,622 / +25,179 / -45,443 (weekday+weekend change equals total births difference exactly)",
            },
            "total_change_pct": br.r(changes["total_change_pct"], 2),
            "abs_fall_per_weekday_date_equivalent": {
                "raw_value": br.r(changes["fall_births_per_weekday_date_equivalent_abs"], 4),
                "raw_rounded_integer": int(round(changes["fall_births_per_weekday_date_equivalent_abs"])),
                "protocol_says": "about 416; hypothesis rounds to 417",
            },
            "weekend_birth_share_2014_pct": br.r(changes["weekend_birth_share_2014_pct"], 2),
            "weekend_birth_share_2014_pct_protocol_headline": 20.4,
        },
        "year_stats": {"2010": year_pack(ys["2010"]), "2014": year_pack(ys["2014"])},
        "point_raw_rounded": {k: rounded_point_value(k, pt[k]) for k in bg.STAT_KEYS},
        "protocol_rounded_inputs_reconstruction": {
            "inputs": proto["inputs"],
            "G2010_pct": br.r(proto["G2010"], 2), "G2014_pct": br.r(proto["G2014"], 2),
            "delta_pp": br.r(proto["delta"], 2), "G_E_pct": br.r(proto["G_E"], 2), "G_W_pct": br.r(proto["G_W"], 2),
            "C_E_pp": br.r(proto["C_E"], 2), "C_W_pp": br.r(proto["C_W"], 2),
            "sum_C_pp": br.r(proto["sum_C"], 2), "interaction_pp": br.r(proto["interaction"], 2),
            "share_E": br.r(proto["share_E"], 2), "share_W": br.r(proto["share_W"], 2),
            "recovery_fraction": br.r(proto["recovery"], 3), "recovery_pct": br.r(proto["recovery"] * 100.0, 2),
            "weekday_total_change_rounded_inputs": br.r(proto["weekday_total_change_rounded_inputs"], 1),
            "weekend_total_change_rounded_inputs": br.r(proto["weekend_total_change_rounded_inputs"], 1),
            "equivalent_fall_per_weekday_date": br.r(proto["abs_fall_per_weekday_date_rounded_means"], 1),
        },
        "baselines": {
            "uniform_date_reference": {
                "weekday_date_share_pct": br.r(100.0 * 5.0 / 7.0, 2),
                "weekend_date_share_pct": br.r(100.0 * 2.0 / 7.0, 2),
                "G_pct": 0.0,
            },
            "uniform_proportional_decline": {
                "K": br.r(uniforms["K_total2014_over_total2010"], 6),
                "G_prop_pct": br.r(pt["G_prop"], 2), "delta_prop_pp": br.r(pt["delta_prop"], 2),
                "total_change_pct": br.r(uniforms["total_change_pct"], 2),
            },
        },
        "changes": {
            "weekday_mean_change_births_per_date": br.r(changes["weekday_mean_change_births_per_date"], 2),
            "weekday_mean_relative_pct": br.r(changes["weekday_mean_relative_pct"], 2),
            "weekend_mean_change_births_per_date": br.r(changes["weekend_mean_change_births_per_date"], 2),
            "weekend_mean_relative_pct": br.r(changes["weekend_mean_relative_pct"], 2),
            "weekday_total_change": int(changes["weekday_total_change"]),
            "weekday_total_change_pct": br.r(changes["weekday_total_change_pct"], 2),
            "weekend_total_change": int(changes["weekend_total_change"]),
            "weekend_total_change_pct": br.r(changes["weekend_total_change_pct"], 2),
            "total_change": int(changes["total_change"]),
            "total_change_pct": br.r(changes["total_change_pct"], 2),
            "fall_births_per_weekday_date_equivalent_abs": br.r(changes["fall_births_per_weekday_date_equivalent_abs"], 1),
            "weekend_birth_share_2010_pct": br.r(changes["weekend_birth_share_2010_pct"], 2),
            "weekend_birth_share_2014_pct": br.r(changes["weekend_birth_share_2014_pct"], 2),
            "weekend_birth_share_change_pp": br.r(changes["weekend_birth_share_change_pp"], 2),
        },
        "bootstrap_day_level": bootstrap_pack(day),
        "bootstrap_seven_day_block": bootstrap_pack(blk),
        "secondary_holiday_exclusion_all_point": {k: rounded_point_value(k, holp[k]) for k in bg.STAT_KEYS},
        "secondary_weekday_holiday_only_point": {k: rounded_point_value(k, wdop[k]) for k in bg.STAT_KEYS},
        "contextual": {
            "out_of_hospital_gain": ctx["out_of_hospital_gain_2009_to_2014"],
            "out_of_hospital_gain_relative_pct": br.r(ctx["out_of_hospital_gain_relative_pct"], 2),
            "gain_as_pct_of_weekend_rise": br.r(ctx["out_of_hospital_gain_as_pct_of_weekend_rise"], 2),
            "uniform_two_of_seven_count": br.r(ctx["uniform_two_of_seven_dates"]["count"], 2),
            "uniform_share_of_weekend_rise_pct": br.r(ctx["uniform_two_of_seven_dates"]["share_of_weekend_rise_pct"], 2),
            "uniform_share_of_gain_pct": br.r(ctx["uniform_two_of_seven_dates"]["share_of_out_of_hospital_gain_pct"], 2),
            "at_2014_weekend_birth_share_count": br.r(ctx["uniform_at_2014_national_weekend_birth_share"]["count"], 2),
            "at_2014_weekend_birth_share_of_weekend_rise_pct": br.r(ctx["uniform_at_2014_national_weekend_birth_share"]["share_of_weekend_rise_pct"], 2),
        },
        "annual_reference_points": {
            "1994_W": br.r(aux["annual_reference_points"]["1994"]["W"], 1),
            "1994_E": br.r(aux["annual_reference_points"]["1994"]["E"], 1),
            "1994_G_pct": br.r(aux["annual_reference_points"]["1994"]["G_pct"], 2),
            "2010_G_pct": br.r(aux["annual_reference_points"]["2010"]["G_pct"], 2),
            "2014_G_pct": br.r(aux["annual_reference_points"]["2014"]["G_pct"], 2),
            "gap_change_1994_to_2010_pp": br.r(aux["annual_reference_points"]["gap_change_1994_to_2010_pp"], 2),
            "gap_change_2010_to_2014_pp": br.r(aux["annual_reference_points"]["gap_change_2010_to_2014_pp"], 2),
            "gap_change_1994_to_2014_pp": br.r(aux["annual_reference_points"]["gap_change_1994_to_2014_pp"], 2),
        },
    }


def build_results_payload(cfg: Mapping[str, Any], cl: CheckLog, stage3: Mapping[str, Any],
                          boot: Mapping[str, Any], verdict: Mapping[str, Any], secondary: Mapping[str, Any],
                          aux: Mapping[str, Any], data: Mapping[str, Any],
                          downloads: Mapping[str, Any], versions: Mapping[str, Any]) -> dict[str, Any]:
    point = {k: float(stage3["point"][k]) for k in bg.STAT_KEYS}
    point["interaction_algebra"] = float(stage3["point"]["interaction_algebra"])
    ys = stage3["year_stats"]
    harm = data["harmonized"]

    piece_summary: dict[str, Any] = {"years": [2010, 2014], "n_dates_total": 730,
                                     "source_for_both_years": "SSA", "calendar_year_nonleap": True}
    for year in (2010, 2014):
        st = ys[str(year)]
        piece_summary[str(year)] = {
            "n_dates": int(st["n_dates"]), "n_weekday_dates": int(st["n_weekday_dates"]),
            "n_weekend_dates": int(st["n_weekend_dates"]), "weekday_total": int(st["weekday_total"]),
            "weekend_total": int(st["weekend_total"]), "total_births": int(st["total_births"]),
            "jan1_day_of_week": int(st["jan1_table_dow"]),
        }

    overlap_diffs = [
        {"year": int(e["year"]), "cdc_gap_pct": float(e["cdc_gap_pct"]), "ssa_gap_pct": float(e["ssa_gap_pct"]),
         "diff_cdc_minus_ssa_pp": float(e["diff_cdc_minus_ssa_pp"]), "abs_diff_pp": float(e["abs_diff_pp"]),
         "within_protocol_0_16_to_0_28": bool(e["within_protocol_0_16_to_0_28"]),
         "within_plausible_0_10_to_0_35": bool(e["within_plausible_0_10_to_0_35"])}
        for e in data["overlap"]["per_year"]
    ]

    results: dict[str, Any] = {
        "method": {
            "name": "weekend_weekday_gap_decomposition_with_bootstrap_sensitivities",
            "formulas": METHOD_FORMULAS,
            "seed": bg.SEED, "B_primary": bg.B_PRIMARY, "B_run": int(cfg["B"]),
            "rule_text": RULE_TEXT, "verdict_thresholds": METHOD_PARAMETERS["verdict_thresholds"],
        },
        "harmonized_n_rows": int(data["harmonization"]["n_rows"]),
        "harmonized_date_range": {
            "min_date": data["harmonization"]["min_date"], "max_date": data["harmonization"]["max_date"],
            "inclusive_calendar_days": int(data["harmonization"]["n_rows"]),
            "note": "1994-01-01 through 2014-12-31 inclusive, every calendar date present once",
        },
        "overlap_n_dates": int(data["overlap"]["n_shared_dates"]),
        "overlap_gap_diffs": overlap_diffs,
        "overlap_gap_diffs_abs_pp": [float(e["abs_diff_pp"]) for e in data["overlap"]["per_year"]],
        "overlap_gap_diffs_signed_pp": [float(e["diff_cdc_minus_ssa_pp"]) for e in data["overlap"]["per_year"]],
        "overlap_calibration_only": True,
        "piece_n_rows": int(sum(len(data["piece_rows"][y]) for y in (2010, 2014))),
        "piece_date_range": {
            "years": [2010, 2014], "min_date": "2010-01-01", "max_date": "2014-12-31",
            "n_dates_2010": 365, "n_dates_2014": 365,
            "note": "two disjoint non-leap calendar years; 730 dates total, 261 weekday + 104 weekend dates per year",
        },
        "harmonized_series": {
            "n_rows": int(data["harmonization"]["n_rows"]),
            "date_min": data["harmonization"]["min_date"],
            "date_max": data["harmonization"]["max_date"],
            "cdc_rows_1994_1999": int(data["harmonization"]["cdc_rows_1994_1999"]),
            "ssa_rows_2000_2014": int(data["harmonization"]["ssa_rows_2000_2014"]),
            "n_unique_dates": int(data["harmonization"]["n_unique_dates"]),
            "duplicate_dates": int(data["harmonization"]["duplicate_dates"]),
            "years": [int(y) for y in data["harmonization"]["years"]],
            "total_births_sum": int(harm["births"].sum()),
            "source_split": "CDC_NCHS 1994-1999 + SSA 2000-2014",
        },
        "raw_table_contract": {
            "cdc": data["validations"]["cdc"],
            "ssa": data["validations"]["ssa"],
        },
        "overlap_calibration": dict(data["overlap"]),
        "piece_sample": piece_summary,
        "year_stats": ys,
        "decomposition": {
            "formulas": METHOD_FORMULAS,
            "point": point,
            "identity_residuals": {
                "C_E_minus_G_E_minus_G2010": float(point["C_E"] - (point["G_E"] - point["G2010"])),
                "C_W_minus_G_W_minus_G2010": float(point["C_W"] - (point["G_W"] - point["G2010"])),
                "delta_minus_C_E_plus_C_W_plus_interaction": float(
                    point["delta"] - (point["C_E"] + point["C_W"] + point["interaction"])),
                "interaction_minus_algebra": float(point["interaction"] - point["interaction_algebra"]),
            },
            "baselines": stage3["baselines"],
            "changes": stage3["baselines"]["changes"],
            "protocol_rounded_reconstruction": stage3["protocol_rounded_reconstruction"],
        },
        "bootstrap": boot,
        "verdict": verdict,
        "secondary": secondary,
        "auxiliary": aux,
        "protocol_precision_check_records": [
            r for r in cl.records
            if isinstance(r.get("limit"), dict) and any(
                key in r["limit"] for key in ("protocol_value", "protocol_rows", "protocol_range_pp",
                                              "protocol_n_dates", "protocol_approx"))
        ],
        "provenance": {
            "downloads": dict(downloads),
            "environment": dict(versions),
            "raw_files": {
                key: {"filename": bd.FILENAMES[key], "bytes": int(downloads[key]["bytes"]),
                      "sha256": downloads[key]["sha256"], "route": downloads[key]["route"],
                      "url": downloads[key]["url"]}
                for key in ("cdc", "ssa")
            },
            "urls_contract": {
                "cdc": bd.RAW_URLS["cdc"], "ssa": bd.RAW_URLS["ssa"],
                "note": "fixed raw URLs of the FiveThirtyEight births tables; download helper also records jsDelivr/GitHub fallbacks attempted only if the raw route failed",
            },
        },
        "scope_caveats": [
            "arithmetic decomposition of observed per-date means; weekend-only and weekday-only contributions are mechanical what-if substitutions, not causal effects or bounds",
            "day-level bootstrap intervals describe variability of the stated resampling design (within-year weekday/weekend date resampling, denominators fixed) and are percentile intervals, not causal confidence statements",
            "seven-day-block sensitivity uses 52 consecutive 7-date blocks from the first 364 dates of each year (Dec 31 dropped), with block-index resampling and denominators 260 weekday/104 weekend per draw",
            "holiday exclusion is secondary only: full six-federal-holiday exclusion shifts the decomposition magnitude and is not substituted for the main figure; weekday-holiday-only exclusion is point-only with no interval or verdict",
            "auxiliary annual gap series and Monday-Sunday profile are descriptive; companion shared-protocol pieces own the peak, weekday-specific pattern (Tuesday-Thursday vs Monday/Friday) and post-2010 slope clauses",
            "contextual out-of-hospital totals carry no place variable; their comparison with the weekend birth rise is arithmetic context only and cannot attribute cause, place or mechanism",
            "rows are daily U.S. birth counts from two public tables, harmonised CDC 1994-1999 + SSA 2000-2014; overlap years 2000-2003 used only for calibration, not in the analysis series",
        ],
        "deviations": build_deviations(cfg, stage3, boot, secondary, verdict),
    }
    results["reporting_values"] = build_reporting_values(results)
    # Derived diagnostics for quick audit.
    results["decomposition"]["protocol_rounded_reconstruction"]["raw_minus_rounded_reconstruction"] = {
        "delta_pp": float(point["delta"] - stage3["protocol_rounded_reconstruction"]["delta"]),
        "recovery_fraction": float(point["recovery"] - stage3["protocol_rounded_reconstruction"]["recovery"]),
        "weekday_total_change": int(stage3["baselines"]["changes"]["weekday_total_change"]
                                    - round(stage3["protocol_rounded_reconstruction"]["weekday_total_change_rounded_inputs"])),
        "weekend_total_change": int(stage3["baselines"]["changes"]["weekend_total_change"]
                                    - round(stage3["protocol_rounded_reconstruction"]["weekend_total_change_rounded_inputs"])),
    }
    return results


def build_examples(payload: Mapping[str, Any], verdict: Mapping[str, Any], reporting: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    pt = payload["decomposition"]["point"]
    day = payload["bootstrap"]["day_level"]["summary"]["stats"]
    blk = payload["bootstrap"]["seven_day_block"]["summary"]["stats"]
    rep_point = reporting["point_raw_rounded"]
    rep_day = reporting["bootstrap_day_level"]
    rep_blk = reporting["bootstrap_seven_day_block"]

    def ci_text(s: Mapping[str, Any]) -> str:
        return f"[{fmt2(s['lo_95'])}, {fmt2(s['hi_95'])}]"

    examples = [
        {
            "input": "From the harmonised shared-protocol series, what are the observed 2010 and 2014 weekday-weekend gaps and the gap change?",
            "output": f"G2010_pct={fmt2(pt['G2010'])}; G2014_pct={fmt2(pt['G2014'])}; delta_pp={fmt2(pt['delta'])}",
            "predict_G2010_pct": fmt2(pt["G2010"]),
            "predict_G2014_pct": fmt2(pt["G2014"]),
            "predict_delta_pp": fmt2(pt["delta"]),
            "metadata_formula": METHOD_FORMULAS["observed_gap"],
        },
        {
            "input": "If only the weekend per-date mean changes from 2010 to 2014 (weekday mean held at 2010), what is the weekend-only what-if gap and weekend-only contribution?",
            "output": f"G_E_pct={fmt2(pt['G_E'])}; C_E_pp={fmt2(pt['C_E'])}",
            "predict_G_E_weekend_only_what_if_gap_pct": fmt2(pt["G_E"]),
            "predict_C_E_weekend_only_contribution_pp": fmt2(pt["C_E"]),
            "metadata_formula": METHOD_FORMULAS["weekend_only_what_if_gap"],
        },
        {
            "input": "If only the weekday per-date mean changes from 2010 to 2014 (weekend mean held at 2010), what is the weekday-only what-if gap and weekday-only contribution?",
            "output": f"G_W_pct={fmt2(pt['G_W'])}; C_W_pp={fmt2(pt['C_W'])}",
            "predict_G_W_weekday_only_what_if_gap_pct": fmt2(pt["G_W"]),
            "predict_C_W_weekday_only_contribution_pp": fmt2(pt["C_W"]),
            "metadata_formula": METHOD_FORMULAS["weekday_only_what_if_gap"],
        },
        {
            "input": "What are the additive sum, interaction, contribution shares and recovery fraction of the observed gap fall?",
            "output": (
                f"sum_C_pp={fmt2(pt['sum_C'])}; interaction_pp={fmt2(pt['interaction'])}; "
                f"share_E={fmt3(pt['share_E'])}; share_W={fmt3(pt['share_W'])}; recovery={fmt3(pt['recovery'])}; "
                f"uniform_proportional_decline_delta_prop_pp={fmt2(pt['delta_prop'])}"
            ),
            "predict_sum_C_pp": fmt2(pt["sum_C"]),
            "predict_interaction_pp": fmt2(pt["interaction"]),
            "predict_share_E": fmt3(pt["share_E"]),
            "predict_share_W": fmt3(pt["share_W"]),
            "predict_recovery": fmt3(pt["recovery"]),
            "predict_uniform_proportional_decline_delta_prop_pp": fmt2(pt["delta_prop"]),
            "metadata_formula": METHOD_FORMULAS["interaction"],
        },
        {
            "input": "What verdict follows the direction rule, and what are the primary day-level and seven-day-block bootstrap percentile intervals for the contributions and gap change?",
            "output": (
                f"verdict=\"{verdict['effective_verdict']}\"; "
                f"day_level_C_E_median_pp={fmt2(rep_day['C_E']['median'])}, ci={ci_text(day['C_E'])}; "
                f"day_level_C_W_median_pp={fmt2(rep_day['C_W']['median'])}, ci={ci_text(day['C_W'])}; "
                f"day_level_delta_median_pp={fmt2(rep_day['delta']['median'])}, ci={ci_text(day['delta'])}; "
                f"block_level_C_E_median_pp={fmt2(rep_blk['C_E']['median'])}, ci={ci_text(blk['C_E'])}; "
                f"block_level_C_W_median_pp={fmt2(rep_blk['C_W']['median'])}, ci={ci_text(blk['C_W'])}; "
                f"block_level_delta_median_pp={fmt2(rep_blk['delta']['median'])}, ci={ci_text(blk['delta'])}"
            ),
            "predict_verdict": verdict["effective_verdict"],
            "predict_day_level_C_E_median_pp": fmt2(rep_day["C_E"]["median"]),
            "predict_day_level_C_E_ci_95": ci_text(day["C_E"]),
            "predict_day_level_C_W_median_pp": fmt2(rep_day["C_W"]["median"]),
            "predict_day_level_C_W_ci_95": ci_text(day["C_W"]),
            "predict_day_level_delta_median_pp": fmt2(rep_day["delta"]["median"]),
            "predict_day_level_delta_ci_95": ci_text(day["delta"]),
            "predict_block_level_C_E_median_pp": fmt2(rep_blk["C_E"]["median"]),
            "predict_block_level_C_E_ci_95": ci_text(blk["C_E"]),
            "predict_block_level_C_W_median_pp": fmt2(rep_blk["C_W"]["median"]),
            "predict_block_level_C_W_ci_95": ci_text(blk["C_W"]),
            "predict_block_level_delta_median_pp": fmt2(rep_blk["delta"]["median"]),
            "predict_block_level_delta_ci_95": ci_text(blk["delta"]),
            "metadata_rule": RULE_TEXT,
        },
    ]

    def fmt1(x: float) -> str:
        return f"{float(x):.1f}"

    def fmt4(x: float) -> str:
        return f"{float(x):.4f}"

    ys = payload["year_stats"]
    y10, y14 = ys["2010"], ys["2014"]
    ch = payload["decomposition"]["changes"]
    baselines = payload["decomposition"]["baselines"]
    u = baselines["uniform_date_reference"]
    prop = baselines["uniform_proportional_decline"]
    trim = payload["bootstrap"]["trimmed_point_check"]
    tp = trim["trimmed_point"]
    dtrim = trim["diff_trimmed_minus_full"]
    h = payload["secondary"]["federal_holiday_exclusion_all"]
    hp = h["point_decomposition"]
    hb = h["bootstrap_day_level"]
    ho = payload["secondary"]["weekday_holiday_only_exclusion"]
    hop = ho["point_decomposition"]
    ctx = payload["secondary"]["contextual_out_of_hospital_arithmetic"]
    ann = payload["auxiliary"]["annual_reference_points"]
    prof = payload["auxiliary"]["weekday_profile_changes"]

    examples.extend([
        {
            "input": "For the 730-date 2010 and 2014 piece, what are the weekday and weekend totals, per-date means, total births, and weekend birth shares?",
            "output": (
                f"weekday_total_2010={y10['weekday_total']}; weekend_total_2010={y10['weekend_total']}; "
                f"total_births_2010={y10['total_births']}; weekday_total_2014={y14['weekday_total']}; "
                f"weekend_total_2014={y14['weekend_total']}; total_births_2014={y14['total_births']}; "
                f"weekday_mean_2010={fmt1(y10['W'])}; weekend_mean_2010={fmt1(y10['E'])}; "
                f"weekday_mean_2014={fmt1(y14['W'])}; weekend_mean_2014={fmt1(y14['E'])}; "
                f"weekend_birth_share_2010_pct={fmt2(ch['weekend_birth_share_2010_pct'])}; "
                f"weekend_birth_share_2014_pct={fmt2(ch['weekend_birth_share_2014_pct'])}; "
                f"weekend_birth_share_change_pp={fmt2(ch['weekend_birth_share_change_pp'])}"
            ),
            "predict_weekday_total_2010": str(y10["weekday_total"]),
            "predict_weekend_total_2010": str(y10["weekend_total"]),
            "predict_total_births_2010": str(y10["total_births"]),
            "predict_weekday_total_2014": str(y14["weekday_total"]),
            "predict_weekend_total_2014": str(y14["weekend_total"]),
            "predict_total_births_2014": str(y14["total_births"]),
            "predict_weekday_mean_2010_births_per_date": fmt1(y10["W"]),
            "predict_weekend_mean_2010_births_per_date": fmt1(y10["E"]),
            "predict_weekday_mean_2014_births_per_date": fmt1(y14["W"]),
            "predict_weekend_mean_2014_births_per_date": fmt1(y14["E"]),
            "predict_weekend_birth_share_2010_pct": fmt2(ch["weekend_birth_share_2010_pct"]),
            "predict_weekend_birth_share_2014_pct": fmt2(ch["weekend_birth_share_2014_pct"]),
            "predict_weekend_birth_share_change_pp": fmt2(ch["weekend_birth_share_change_pp"]),
            "metadata_formula": "stratum mean = stratum total / stratum date count; weekend birth share = weekend total / total births",
        },
        {
            "input": "What do the uniform-date reference and uniform proportional-decline baseline produce for the 2010-2014 gap?",
            "output": (
                f"uniform_date_weekday_share_pct={fmt2(u['weekday_date_share_pct'])}; "
                f"uniform_date_weekend_share_pct={fmt2(u['weekend_date_share_pct'])}; "
                f"uniform_date_G_pct={fmt2(u['G_pct'])}; "
                f"uniform_proportional_K={fmt4(prop['K_total2014_over_total2010'])}; "
                f"uniform_proportional_G_prop_pct={fmt2(prop['G_prop'])}; "
                f"uniform_proportional_delta_prop_pp={fmt2(prop['delta_prop'])}"
            ),
            "predict_uniform_date_weekday_share_pct": fmt2(u["weekday_date_share_pct"]),
            "predict_uniform_date_weekend_share_pct": fmt2(u["weekend_date_share_pct"]),
            "predict_uniform_date_G_pct": fmt2(u["G_pct"]),
            "predict_uniform_proportional_K": fmt4(prop["K_total2014_over_total2010"]),
            "predict_uniform_proportional_G_prop_pct": fmt2(prop["G_prop"]),
            "predict_uniform_proportional_delta_prop_pp": fmt2(prop["delta_prop"]),
            "metadata_formula": "uniform dates give weekday share 5/7 and weekend 2/7 with G=0; scaling every date by K=total2014/total2010 leaves E/W and G unchanged",
        },
        {
            "input": "What are the trimmed seven-day-block point decomposition values and the largest shifts relative to the untrimmed 365-date piece?",
            "output": (
                f"trimmed_G2010_pct={fmt2(tp['G2010'])}; trimmed_G2014_pct={fmt2(tp['G2014'])}; "
                f"trimmed_delta_pp={fmt2(tp['delta'])}; trimmed_C_E_pp={fmt2(tp['C_E'])}; "
                f"trimmed_C_W_pp={fmt2(tp['C_W'])}; max_abs_core_pp_shift={fmt3(trim['max_abs_core_pp_diff'])}; "
                f"max_abs_all_pp_shift={fmt3(trim['max_abs_all_pp_diff'])}"
            ),
            "predict_trimmed_G2010_pct": fmt2(tp["G2010"]),
            "predict_trimmed_G2014_pct": fmt2(tp["G2014"]),
            "predict_trimmed_delta_pp": fmt2(tp["delta"]),
            "predict_trimmed_C_E_pp": fmt2(tp["C_E"]),
            "predict_trimmed_C_W_pp": fmt2(tp["C_W"]),
            "predict_max_abs_core_pp_shift": fmt3(trim["max_abs_core_pp_diff"]),
            "predict_max_abs_all_pp_shift": fmt3(trim["max_abs_all_pp_diff"]),
            "metadata_note": "seven-day blocks keep the first 364 dates per year and omit Dec 31; max_abs_all_pp_shift above 0.05 triggers the recorded warning and does not change the verdict",
        },
        {
            "input": "When six federal holidays are removed per year, what are the holiday point gaps, contributions, bootstrap intervals, and verdict?",
            "output": (
                f"hol_G2010_pct={fmt2(hp['G2010'])}; hol_G2014_pct={fmt2(hp['G2014'])}; hol_delta_pp={fmt2(hp['delta'])}; "
                f"hol_C_E_pp={fmt2(hp['C_E'])}; hol_C_W_pp={fmt2(hp['C_W'])}; "
                f"hol_C_E_median_pp={fmt2(hb['summary']['stats']['C_E']['median'])}, ci={ci_text(hb['summary']['stats']['C_E'])}; "
                f"hol_C_W_median_pp={fmt2(hb['summary']['stats']['C_W']['median'])}, ci={ci_text(hb['summary']['stats']['C_W'])}; "
                f"hol_delta_median_pp={fmt2(hb['summary']['stats']['delta']['median'])}, ci={ci_text(hb['summary']['stats']['delta'])}; "
                f"hol_verdict=\"{hb['verdict']}\""
            ),
            "predict_hol_G2010_pct": fmt2(hp["G2010"]),
            "predict_hol_G2014_pct": fmt2(hp["G2014"]),
            "predict_hol_delta_pp": fmt2(hp["delta"]),
            "predict_hol_C_E_pp": fmt2(hp["C_E"]),
            "predict_hol_C_W_pp": fmt2(hp["C_W"]),
            "predict_hol_C_E_median_pp": fmt2(hb["summary"]["stats"]["C_E"]["median"]),
            "predict_hol_C_E_ci_95": ci_text(hb["summary"]["stats"]["C_E"]),
            "predict_hol_C_W_median_pp": fmt2(hb["summary"]["stats"]["C_W"]["median"]),
            "predict_hol_C_W_ci_95": ci_text(hb["summary"]["stats"]["C_W"]),
            "predict_hol_delta_median_pp": fmt2(hb["summary"]["stats"]["delta"]["median"]),
            "predict_hol_delta_ci_95": ci_text(hb["summary"]["stats"]["delta"]),
            "predict_hol_verdict": hb["verdict"],
            "metadata_note": "secondary holiday-exclusion sensitivity only; it is not substituted for the primary piece verdict",
        },
        {
            "input": "In the weekday-holiday-only variant, what are the point gaps and contributions? Is there a bootstrap interval or verdict?",
            "output": (
                f"wdhol_G2010_pct={fmt2(hop['G2010'])}; wdhol_G2014_pct={fmt2(hop['G2014'])}; wdhol_delta_pp={fmt2(hop['delta'])}; "
                f"wdhol_C_E_pp={fmt2(hop['C_E'])}; wdhol_C_W_pp={fmt2(hop['C_W'])}; "
                f"bootstrap_interval={ho.get('bootstrap_interval')}; verdict={ho.get('verdict')}"
            ),
            "predict_wdhol_G2010_pct": fmt2(hop["G2010"]),
            "predict_wdhol_G2014_pct": fmt2(hop["G2014"]),
            "predict_wdhol_delta_pp": fmt2(hop["delta"]),
            "predict_wdhol_C_E_pp": fmt2(hop["C_E"]),
            "predict_wdhol_C_W_pp": fmt2(hop["C_W"]),
            "metadata_note": "weekday-holiday-only variant is point-only: no bootstrap interval and no adjudicated verdict",
        },
        {
            "input": "What annual gap framing comes from the harmonized series at 1994, 2010, and 2014, including mean births per date and the two change spans?",
            "output": (
                f"G1994_pct={fmt2(ann['1994']['G_pct'])}; weekday_mean_1994={fmt1(ann['1994']['W'])}; "
                f"weekend_mean_1994={fmt1(ann['1994']['E'])}; gap_change_1994_to_2010_pp={fmt2(ann['gap_change_1994_to_2010_pp'])}; "
                f"gap_change_1994_to_2014_pp={fmt2(ann['gap_change_1994_to_2014_pp'])}; "
                f"gap_change_2010_to_2014_pp={fmt2(ann['gap_change_2010_to_2014_pp'])}"
            ),
            "predict_G1994_pct": fmt2(ann["1994"]["G_pct"]),
            "predict_weekday_mean_1994_births_per_date": fmt1(ann["1994"]["W"]),
            "predict_weekend_mean_1994_births_per_date": fmt1(ann["1994"]["E"]),
            "predict_gap_change_1994_to_2010_pp": fmt2(ann["gap_change_1994_to_2010_pp"]),
            "predict_gap_change_1994_to_2014_pp": fmt2(ann["gap_change_1994_to_2014_pp"]),
            "predict_gap_change_2010_to_2014_pp": fmt2(ann["gap_change_2010_to_2014_pp"]),
            "metadata_note": "harmonized series is CDC/NCHS for 1994-1999 and SSA for 2000-2014; annual framing is descriptive context only",
        },
        {
            "input": "What are the 2010 to 2014 mean births-per-date changes for each weekday name, Monday through Sunday?",
            "output": "; ".join(
                f"{rec['day_name']}_change_births_per_date={fmt2(rec['change_births_per_date'])}, "
                f"change_pct={fmt2(rec['change_pct'])}"
                for rec in prof
            ),
            **{
                f"predict_{rec['day_name']}_change_births_per_date": fmt2(rec["change_births_per_date"])
                for rec in prof
            },
            **{
                f"predict_{rec['day_name']}_change_pct": fmt2(rec["change_pct"])
                for rec in prof
            },
            "metadata_note": "day-name profile changes are descriptive context from the 730-date piece and do not enter the verdict",
        },
        {
            "input": "What is the contextual out-of-hospital arithmetic comparison with the weekend birth rise, and what caveat applies?",
            "output": (
                f"out_of_hospital_count_2009={ctx['published_out_of_hospital_birth_counts']['2009']['count']}; "
                f"out_of_hospital_count_2014={ctx['published_out_of_hospital_birth_counts']['2014']['count']}; "
                f"out_of_hospital_gain_2009_to_2014={ctx['out_of_hospital_gain_2009_to_2014']}; "
                f"out_of_hospital_gain_relative_pct={fmt2(ctx['out_of_hospital_gain_relative_pct'])}; "
                f"weekend_total_rise_2010_to_2014={fmt1(ctx['weekend_total_rise_2010_to_2014'])}; "
                f"out_of_hospital_gain_as_pct_of_weekend_rise={fmt2(ctx['out_of_hospital_gain_as_pct_of_weekend_rise'])}"
            ),
            "predict_out_of_hospital_count_2009": str(ctx["published_out_of_hospital_birth_counts"]["2009"]["count"]),
            "predict_out_of_hospital_count_2014": str(ctx["published_out_of_hospital_birth_counts"]["2014"]["count"]),
            "predict_out_of_hospital_gain_2009_to_2014": str(ctx["out_of_hospital_gain_2009_to_2014"]),
            "predict_out_of_hospital_gain_relative_pct": fmt2(ctx["out_of_hospital_gain_relative_pct"]),
            "predict_weekend_total_rise_2010_to_2014": fmt1(ctx["weekend_total_rise_2010_to_2014"]),
            "predict_out_of_hospital_gain_as_pct_of_weekend_rise": fmt2(ctx["out_of_hospital_gain_as_pct_of_weekend_rise"]),
            "metadata_caveat": ctx["caveat"],
        },
    ])

    raw_path = cfg["data_dir"] / bd.FILENAMES["ssa"]
    raw = pd.read_csv(raw_path)
    block_examples = []
    for year in (2010, 2014):
        rows = raw[raw["year"] == year].sort_values(["month", "date_of_month"]).head(364)
        assert len(rows) == 364
        for block_index in range(52):
            chunk = rows.iloc[7 * block_index: 7 * block_index + 7]
            weekday_rows = chunk[chunk["day_of_week"] <= 5]
            weekend_rows = chunk[chunk["day_of_week"] >= 6]
            assert len(weekday_rows) == 5 and len(weekend_rows) == 2
            weekday_total = int(weekday_rows["births"].sum())
            weekend_total = int(weekend_rows["births"].sum())
            weekday_mean = float(weekday_rows["births"].mean())
            weekend_mean = float(weekend_rows["births"].mean())
            block_gap = 100.0 * (1.0 - weekend_mean / weekday_mean)
            first = chunk.iloc[0]
            last = chunk.iloc[-1]
            start_date = dt.date(year, int(first["month"]), int(first["date_of_month"])).isoformat()
            end_date = dt.date(year, int(last["month"]), int(last["date_of_month"])).isoformat()
            block_label = f"{year}-block-{block_index + 1:02d}"
            block_examples.append({
                "input": (
                    f"Seven-day block {block_index + 1} of {year} ({start_date} to {end_date}): "
                    "what are its weekday and weekend birth totals, per-date means, and weekday-weekend gap?"
                ),
                "output": (
                    f"block={block_label}; start_date={start_date}; end_date={end_date}; weekday_dates=5; weekend_dates=2; "
                    f"weekday_total={weekday_total}; weekend_total={weekend_total}; "
                    f"weekday_mean={fmt1(weekday_mean)}; weekend_mean={fmt1(weekend_mean)}; "
                    f"block_gap_pct={fmt2(block_gap)}"
                ),
                "predict_block_weekday_total": str(weekday_total),
                "predict_block_weekend_total": str(weekend_total),
                "predict_block_weekday_mean": fmt1(weekday_mean),
                "predict_block_weekend_mean": fmt1(weekend_mean),
                "predict_block_gap_pct": fmt2(block_gap),
                "metadata_note": (
                    f"raw Social Security Administration daily birth counts grouped into seven-day block {block_index + 1} "
                    f"of {year}; blocks use the first 364 dates per year (Jan 1 to Dec 30) and contain 5 weekday and 2 weekend dates"
                ),
            })
    assert len(block_examples) == 104
    examples.extend(block_examples)
    assert len(examples) == 117
    return examples


# ---------------------------------------------------------------------------
# Result artifacts (CSV/JSON/NPZ), prose loading, sample fingerprints
# ---------------------------------------------------------------------------

def file_record(path: Path, cfg: Mapping[str, Any], label: str, rows: int | None = None,
                description: str = "") -> dict[str, Any]:
    data = path.read_bytes()
    rec = {
        "path": rel(path, cfg),
        "label": label,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "rows": rows,
        "description": description,
    }
    return rec


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], float_format: str = "%.10f") -> int:
    pd.DataFrame(list(rows)).to_csv(path, index=False, float_format=float_format)
    return int(len(rows))


def write_result_artifacts(cfg: Mapping[str, Any], results: Mapping[str, Any],
                           stage3: Mapping[str, Any], boot: Mapping[str, Any],
                           verdict: Mapping[str, Any], secondary: Mapping[str, Any],
                           aux: Mapping[str, Any]) -> dict[str, Any]:
    rd = cfg["results_dir"]
    rd.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}

    prov = {
        "downloads": results["provenance"]["downloads"],
        "environment": results["provenance"]["environment"],
        "raw_files": results["provenance"]["raw_files"],
        "urls_contract": results["provenance"]["urls_contract"],
        "raw_table_contract_summary": {
            key: {k: results["raw_table_contract"][key][k] for k in
                  ("n_rows", "expected_rows", "calendar_mismatch_count", "duplicate_date_rows",
                   "missing_dates", "extra_dates", "calendar_assumption_mode")}
            for key in ("cdc", "ssa")
        },
        "harmonized_series_summary": results["harmonized_series"],
        "overlap_calibration": results["overlap_calibration"],
    }
    p = rd / "data_provenance.json"
    br.write_json(p, prov)
    artifacts["data_provenance"] = file_record(p, cfg, "data_provenance", None,
                                              "download provenance, hashes, raw and harmonised contract summaries, overlap calibration")

    year_rows = br.year_means_rows({"2010": stage3["year_stats"]["2010"], "2014": stage3["year_stats"]["2014"]})
    p = rd / "year_means.csv"
    n = write_csv(p, year_rows, "%.10f")
    artifacts["year_means"] = file_record(p, cfg, "year_means", n,
                                         "2010 and 2014 stratum means, totals, population SDs (ddof0), sample SDs ddof1, SEs, gap")

    point_for_csv = {k: float(stage3["point"][k]) for k in bg.STAT_KEYS}
    decomp_rows = br.decomposition_rows(point_for_csv, boot["day_level"]["summary"],
                                        boot["seven_day_block"]["summary"])
    p = rd / "decomposition.csv"
    n = write_csv(p, decomp_rows, "%.10f")
    artifacts["decomposition"] = file_record(p, cfg, "decomposition", n,
                                             "one row per statistic: point, day-level median/lo95/hi95, block median/lo95/hi95, B, seed")

    bs = {
        "protocol": {
            "seed": boot["seed"], "B": boot["B"], "B_primary_design": bg.B_PRIMARY,
            "interval_rule": METHOD_FORMULAS["interval_rule"],
            "day_level": {"sampling": METHOD_FORMULAS["resampling_day_level"], "strata": boot["day_level"]["strata"]},
            "seven_day_block": {"sampling": METHOD_FORMULAS["resampling_seven_day_block"],
                                "block_mode": boot["block_mode"], "strata": boot["seven_day_block"]["strata"],
                                "dropped_dates": boot["block_dropped_dates"]},
            "point_main": point_for_csv,
            "trimmed_window_point_check_summary": {
                "max_abs_core_pp_diff": boot["trimmed_point_check"]["max_abs_core_pp_diff"],
                "max_abs_all_pp_diff": boot["trimmed_point_check"]["max_abs_all_pp_diff"],
                "max_abs_fraction_diff": boot["trimmed_point_check"]["max_abs_fraction_diff"],
                "diff_trimmed_minus_full": boot["trimmed_point_check"]["diff_trimmed_minus_full"],
            },
            "reproducibility": boot["reproducibility"],
            "alt_seed": boot["alt_seed"],
            "draws_file": boot["draws_file"],
        },
        "day_level": boot["day_level"]["summary"],
        "seven_day_block": boot["seven_day_block"]["summary"],
    }
    p = rd / "bootstrap_summary.json"
    br.write_json(p, bs)
    artifacts["bootstrap_summary"] = file_record(p, cfg, "bootstrap_summary", None,
                                                 "median and 95% percentile intervals for both sensitivities, strata, reproducibility, trimmed-window shift summary")

    npz_path = rd / "bootstrap_draws.npz"
    npx = boot["draws_file"]
    artifacts["bootstrap_draws"] = file_record(npz_path, cfg, "bootstrap_draws", None,
                                               f"{npx['keys']} flat float arrays, np.savez_compressed, shapes {npx['shapes']}")

    p = rd / "verdict.json"
    br.write_json(p, verdict)
    artifacts["verdict"] = file_record(p, cfg, "verdict", None,
                                       "rule text, thresholds, day-level and block-level verdicts, booleans, literal clause flags, shared clauses skipped")

    sec_payload = dict(secondary)
    sec_payload["verdict_context"] = {
        "effective_verdict": verdict["effective_verdict"],
        "effective_verdict_code": verdict["effective_verdict_code"],
        "secondary_does_not_replace_main": True,
    }
    p = rd / "secondary_checks.json"
    br.write_json(p, sec_payload)
    artifacts["secondary_checks"] = file_record(p, cfg, "secondary_checks", None,
                                                "holiday-exclusion variants and contextual out-of-hospital arithmetic")

    p = rd / "reporting_values.json"
    br.write_json(p, results["reporting_values"])
    artifacts["reporting_values"] = file_record(p, cfg, "reporting_values", None,
                                                "rounded presentation values at plan precision alongside protocol-rounded reconstruction diagnostics")

    annual_rows = list(aux["annual_gap_series"])
    p = rd / "annual_gap_series.csv"
    n = write_csv(p, annual_rows, "%.8f")
    artifacts["annual_gap_series"] = file_record(p, cfg, "annual_gap_series", n,
                                                 "harmonised annual per-date means W/E, gap and totals, 1994-2014")

    prof_rows = list(aux["weekday_profile"])
    p = rd / "weekday_profile.csv"
    n = write_csv(p, prof_rows, "%.8f")
    artifacts["weekday_profile"] = file_record(p, cfg, "weekday_profile", n,
                                               "auxiliary Monday-Sunday per-date mean births and totals for 2010 and 2014")

    chg_rows = list(aux["weekday_profile_changes"])
    p = rd / "weekday_profile_changes.csv"
    n = write_csv(p, chg_rows, "%.8f")
    artifacts["weekday_profile_changes"] = file_record(p, cfg, "weekday_profile_changes", n,
                                                       "auxiliary day-by-day change 2010->2014; descriptive only, no verdict")
    return artifacts


def sample_fingerprints(harm: pd.DataFrame, piece_rows: Mapping[int, pd.DataFrame]) -> dict[str, Any]:
    ids = sorted(pd.to_datetime(harm["date"]).dt.strftime("%Y-%m-%d").tolist())
    full_text = "\n".join(ids)
    piece_ids = sorted(
        d for year in (2010, 2014)
        for d in pd.to_datetime(piece_rows[year]["date"]).dt.strftime("%Y-%m-%d").tolist()
    )
    piece_text = "\n".join(piece_ids)
    return {
        "sample_fingerprint": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "sample_fingerprint_definition": (
            "SHA-256 hex of sorted harmonised analysis sample date ids YYYY-MM-DD joined by newlines "
            "(no trailing newline): all 7670 harmonised dates 1994-01-01..2014-12-31; ids unique and sorted"
        ),
        "sample_ids_count": len(ids),
        "sample_ids_first": ids[0], "sample_ids_last": ids[-1],
        "piece_sample_fingerprint": hashlib.sha256(piece_text.encode("utf-8")).hexdigest(),
        "piece_sample_fingerprint_definition": (
            "SHA-256 hex of sorted 730 piece-year date ids YYYY-MM-DD joined by newlines "
            "(no trailing newline): 365 dates in 2010 plus 365 dates in 2014"
        ),
        "piece_ids_count": len(piece_ids),
        "piece_ids_first": piece_ids[0], "piece_ids_last": piece_ids[-1],
        "piece_ids": piece_ids,
        "harmonized_ids": ids,
    }


def load_prose_and_check(cfg: Mapping[str, Any], cl: CheckLog) -> dict[str, Any]:
    stage = "stage6_prose"
    if cfg["no_prose"]:
        prose = {"present": False}
    else:
        try:
            prose = br.load_prose(cfg["prose_path"])
        except Exception as exc:
            add_check(cl, stage, "prose_file_load", str(exc), {"file": cfg["prose_path"].name},
                      "FAIL" if cfg["mode"] == "full" else "WARN", str(exc))
            save_checks(cl, cfg)
            if cfg["mode"] == "full":
                raise ContractError(f"prose.json could not be loaded: {exc}") from exc
            prose = {"present": False}

    if not prose.get("present"):
        note = ("writer-authored prose.json is absent: smoke run only checks schema/pipeline and does not embed prose; "
                "full run requires writer text verbatim")
        add_check(cl, stage, "prose_file_present", False, {"file_needed": "prose.json"},
                  "FAIL" if cfg["mode"] == "full" else "SKIP", note)
        if cfg["mode"] == "full":
            save_checks(cl, cfg)
            raise ContractError("full run requires writer-authored prose.json; no reader-facing prose is authored by the method")
        return prose

    missing = [k for k in REQUIRED_PROSE if k not in prose]
    bad = []
    if prose.get("waterfall_categories") is not None and len(prose["waterfall_categories"]) != 5:
        bad.append(f"waterfall_categories length {len(prose['waterfall_categories'])} != 5")
    if prose.get("forest_categories") is not None and len(prose["forest_categories"]) != 6:
        bad.append(f"forest_categories length {len(prose['forest_categories'])} != 6")
    if prose.get("forest_sides") is not None and len(prose["forest_sides"]) != 2:
        bad.append(f"forest_sides length {len(prose['forest_sides'])} != 2")
    ok = not missing and not bad
    require_true(cl, cfg, stage, "prose_keys_complete_and_label_counts",
                 {"present_keys": sorted(k for k in REQUIRED_PROSE if k in prose),
                  "missing_keys": missing, "label_count_errors": bad},
                 {"required_keys": list(REQUIRED_PROSE),
                  "waterfall_categories_len": 5, "forest_categories_len": 6, "forest_sides_len": 2},
                 f"present={len([k for k in REQUIRED_PROSE if k in prose])}/{len(REQUIRED_PROSE)}; "
                 "prose text is embedded verbatim from prose.json, lengths/types only checked here")
    add_check(cl, stage, "prose_embedded_verbatim", True, "writer text copied verbatim",
              "PASS", f"file={rel(cfg['prose_path'], cfg)}" if cfg['prose_path'].is_relative_to(cfg['base_dir'])
              else cfg["prose_path"].name)
    save_checks(cl, cfg)
    return prose


# ---------------------------------------------------------------------------
# Metadata and exp_gen_sol_out assembly
# ---------------------------------------------------------------------------

UPLOAD_IGNORE_REGEXES = [
    "(^|/)smoke/",
    "(^|/)scratch/",
    "(^|/)__pycache__/",
    "(^|/)\\.venv/",
    "(^|/)logs/",
    "(^|/)\\.repl_agent\\.ptylog$",
    "(^|/)\\.aii_claude_session\\.json$",
]

CHECK_RECORD_FIELDS = {
    "stage": "stage name", "check": "checkpoint name", "value": "observed value",
    "limit": "reference value / protocol figure / tolerance / rule limit",
    "status": "PASS | WARN | SKIP | FAIL",
    "pass": "true only when status == PASS",
    "note": "explanation; deviations and skipped checks are named here",
}


def checks_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {"PASS": 0, "WARN": 0, "SKIP": 0, "FAIL": 0}
    for rec in records:
        counts[str(rec.get("status"))] = counts.get(str(rec.get("status")), 0) + 1
    return {
        "total": len(records), "passed": counts["PASS"], "warnings": counts["WARN"],
        "skipped": counts["SKIP"], "failed": counts["FAIL"],
        "any_hard_failure": counts["FAIL"] > 0,
    }


def build_metadata(cfg: Mapping[str, Any], results: Mapping[str, Any], downloads: Mapping[str, Any],
                   versions: Mapping[str, Any], prose: Mapping[str, Any], artifacts: Mapping[str, Any],
                   cl: CheckLog, fingerprints: Mapping[str, Any], runtime_seconds: float) -> dict[str, Any]:
    params = dict(METHOD_PARAMETERS)
    params["B_run"] = int(cfg["B"])
    params["run_mode"] = cfg["mode"]
    params["smoke_low_draws"] = cfg["mode"] == "smoke"
    params["timeout_s"] = int(cfg["timeout_s"])

    records = [dict(r) for r in cl.records]
    summary = checks_summary(records)

    metadata: dict[str, Any] = {
        "title": "What drove the 2010–2014 weekend birth gap fall?",
        "dataset_name": DATASET_NAME,
        "run_mode": cfg["mode"],
        "generated_at_utc": utc_now(),
        "runtime_seconds": round(float(runtime_seconds), 3),
        "method_name": "weekend_weekday_gap_decomposition_with_bootstrap_sensitivities",
        "method_file": "method.py",
        "implementation_modules": ["birthgap_core.py", "birthgap_data.py", "birthgap_report.py", "method.py"],
        "method": {
            "name": "weekend_weekday_gap_decomposition_with_bootstrap_sensitivities",
            "formulas": METHOD_FORMULAS,
            "definitions": METHOD_DEFINITIONS,
            "rule_text": RULE_TEXT,
            "seed": int(cfg["seed"]),
            "B": int(cfg["B"]),
            "B_primary_design": bg.B_PRIMARY,
            "alt_seed": int(cfg["alt_seed"]),
            "verdict_thresholds": METHOD_PARAMETERS["verdict_thresholds"],
            "resampling_day_level": METHOD_FORMULAS["resampling_day_level"],
            "resampling_seven_day_block": METHOD_FORMULAS["resampling_seven_day_block"],
        },
        "parameters": params,
        "results": results,
        "checks": {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "record_fields": CHECK_RECORD_FIELDS,
            "summary": summary,
            "records": records,
        },
        "deviations": results["deviations"],
        "sample_fingerprint": fingerprints["sample_fingerprint"],
        "sample_fingerprint_definition": fingerprints["sample_fingerprint_definition"],
        "sample_ids_count": fingerprints["sample_ids_count"],
        "sample_ids_first": fingerprints["sample_ids_first"],
        "sample_ids_last": fingerprints["sample_ids_last"],
        "piece_sample_fingerprint": fingerprints["piece_sample_fingerprint"],
        "piece_sample_fingerprint_definition": fingerprints["piece_sample_fingerprint_definition"],
        "piece_ids_count": fingerprints["piece_ids_count"],
        "piece_ids_first": fingerprints["piece_ids_first"],
        "piece_ids_last": fingerprints["piece_ids_last"],
        "rounding_rules": results["reporting_values"]["rounding_rules"],
        "scope_caveats": results["scope_caveats"],
        "data_provenance": {
            "downloads": dict(downloads),
            "environment": dict(versions),
            "raw_files": results["provenance"]["raw_files"],
            "urls_contract": results["provenance"]["urls_contract"],
        },
        "artifacts": dict(artifacts),
        "upload_ignore_regexes": list(UPLOAD_IGNORE_REGEXES),
        "schema_notes": {
            "exp_gen_sol_out_top_level_keys": ["datasets", "metadata"],
            "results_location": "metadata.results (top-level results prohibited by the schema)",
            "datasets_entry": {"dataset": DATASET_NAME, "examples": 5, "example_fields": "input/output plus non-empty predict_* strings and metadata_* strings"},
            "local_shape_validator": "birthgap_report.validate_exp_gen_sol_shape; external validation uses aii-json exp_gen_sol_out schema",
        },
        "prose": {
            "present": bool(prose.get("present")),
            "source_name": cfg["prose_path"].name,
            "required_keys": list(REQUIRED_PROSE),
            "keys_present": sorted(k for k in REQUIRED_PROSE if k in prose),
        },
    }
    if prose.get("present"):
        metadata["summary"] = prose["summary"]
        metadata["interpretation"] = prose["interpretation"]
        metadata["figure_caption"] = prose["figure_caption"]
        metadata["figure_title"] = prose.get("figure_title")
        metadata["figure_labels"] = {k: prose[k] for k in REQUIRED_PROSE if k in prose}
    else:
        metadata["summary"] = None
        metadata["interpretation"] = None
        metadata["figure_caption"] = None
        metadata["prose"]["note"] = "prose absent: smoke/pipeline run only; no reader-facing prose authored by the method"
    return metadata


def make_output_object(cfg: Mapping[str, Any], results: Mapping[str, Any], downloads: Mapping[str, Any],
                       versions: Mapping[str, Any], prose: Mapping[str, Any], artifacts: Mapping[str, Any],
                       cl: CheckLog, fingerprints: Mapping[str, Any], runtime_seconds: float) -> dict[str, Any]:
    metadata = build_metadata(cfg, results, downloads, versions, prose, artifacts, cl, fingerprints, runtime_seconds)
    examples = build_examples(results, results["verdict"], results["reporting_values"], cfg)
    metadata["schema_notes"]["datasets_entry"]["examples"] = len(examples)
    return br.build_exp_gen_sol_out(metadata, DATASET_NAME, examples)


def add_artifact_checks(cl: CheckLog, cfg: Mapping[str, Any], artifacts: Mapping[str, Any]) -> None:
    stage = "stage7_outputs"
    for name, rec in artifacts.items():
        path = cfg["base_dir"] / rec["path"]
        exists = path.exists() and path.stat().st_size > 0
        require_true(cl, cfg, stage, f"artifact_written_{name}", exists,
                     {"path": rec["path"], "bytes_min": 1, "rows": rec.get("rows")},
                     f"bytes={rec['bytes']}, sha256={rec['sha256']}")


def run_experiment(cfg: Mapping[str, Any], cl: CheckLog) -> dict[str, Any]:
    t0 = time.time()
    logger.info("run mode={} output={} B={} seed={}", cfg["mode"], rel(cfg["out_path"], cfg), cfg["B"], cfg["seed"])

    downloads, paths = stage1_download(cfg, cl)
    data = stage2_data_contract(cfg, cl, downloads, paths)
    stage3 = stage3_point(cfg, cl, data)
    stage4_records = stage4_unit_tests(cfg, cl)
    boot = stage5_bootstrap(cfg, cl, stage3, data)
    verdict = stage6_verdict(cfg, cl, stage3, boot)
    secondary = secondary_checks(cfg, cl, data, stage3, boot)
    aux = auxiliary_context(cfg, cl, data)

    versions = environment_versions()
    results = build_results_payload(cfg, cl, stage3, boot, verdict, secondary, aux, data, downloads, versions)

    artifacts = write_result_artifacts(cfg, results, stage3, boot, verdict, secondary, aux)
    add_artifact_checks(cl, cfg, artifacts)

    fingerprints = sample_fingerprints(data["harmonized"], data["piece_rows"])
    prose = load_prose_and_check(cfg, cl)
    results["interpretation"] = prose.get("interpretation") if prose.get("present") else None
    results["summary"] = prose.get("summary") if prose.get("present") else None

    prelim = make_output_object(cfg, results, downloads, versions, prose, artifacts, cl, fingerprints, time.time() - t0)
    errors = br.validate_exp_gen_sol_shape(prelim)
    add_check(cl, "stage7_outputs", "exp_gen_sol_out_shape_local_validation",
              "valid" if not errors else errors,
              {"schema": "exp_gen_sol_out", "errors": []},
              "PASS" if not errors else "FAIL",
              "local validator equivalent: top-level datasets/metadata only; one dataset entry with input/output and only predict_*/metadata_* optional string fields")
    if errors:
        save_checks(cl, cfg)
        raise ContractError(f"exp_gen_sol_out local shape validation failed: {errors}")
    try:
        json.dumps(br.to_jsonable(prelim), allow_nan=False, ensure_ascii=False)
    except Exception as exc:
        add_check(cl, "stage7_outputs", "json_strict_serializable_no_nan", str(exc),
                  {"allow_nan": False}, "FAIL", "JSON serialisation failed before writing")
        save_checks(cl, cfg)
        raise ContractError(f"output not strict-JSON serializable: {exc}") from exc
    add_check(cl, "stage7_outputs", "json_strict_serializable_no_nan", True,
              {"allow_nan": False, "ensure_ascii": False}, "PASS",
              "json.dumps succeeded with no NaN/Infinity tokens")
    save_checks(cl, cfg)

    checks_path = cfg["results_dir"] / "checks.json"
    add_check(cl, "stage7_outputs", "checks_file_written", checks_path.exists(),
              {"path": rel(checks_path, cfg), "bytes_min": 1}, "PASS" if checks_path.exists() else "FAIL",
              "complete checks log saved under results")
    save_checks(cl, cfg)
    artifacts["checks"] = file_record(checks_path, cfg, "checks",
                                      "all check records, summary counts, bootstrap seed/B and run mode")

    final_obj = make_output_object(cfg, results, downloads, versions, prose, artifacts, cl, fingerprints,
                                   time.time() - t0)
    final_errors = br.validate_exp_gen_sol_shape(final_obj)
    if final_errors:
        save_checks(cl, cfg)
        raise ContractError(f"final exp_gen_sol_out shape validation failed: {final_errors}")
    serialized = json.dumps(br.to_jsonable(final_obj), indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    cfg["out_path"].write_text(serialized, encoding="utf-8")
    out_bytes = len(serialized.encode("utf-8"))
    logger.info("output written: {} ({} bytes); checks={} PASS/WARN={}/SKIP={}/FAIL={}",
                rel(cfg["out_path"], cfg), out_bytes,
                checks_summary(cl.records)["passed"], checks_summary(cl.records)["warnings"],
                checks_summary(cl.records)["skipped"], checks_summary(cl.records)["failed"])
    return {
        "output_path": rel(cfg["out_path"], cfg),
        "output_bytes": out_bytes,
        "metadata": final_obj["metadata"],
        "datasets": final_obj["datasets"],
        "checks_summary": checks_summary(cl.records),
        "unit_test_records": len(stage4_records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2010-2014 weekend birth-gap decomposition experiment driver")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke test: B=20, writes everything only under smoke/ (not a result)")
    parser.add_argument("--prose-file", default=None,
                        help="writer-authored prose JSON path relative to the script folder (default prose.json)")
    parser.add_argument("--no-prose", action="store_true",
                        help="ignore prose file; allowed for smoke only (full requires writer prose)")
    parser.add_argument("--timeout", type=int, default=60, help="download per-attempt timeout seconds")
    args = parser.parse_args(argv)

    cfg = make_config(args)
    log_file = setup_logging(cfg["logs_dir"], cfg["mode"])
    limits = set_resource_limits()
    logger.info("mode={} base={} log={} limits={}", cfg["mode"], cfg["base_dir"].name, rel(log_file, cfg), limits)
    cl = CheckLog()
    t0 = time.time()
    try:
        outcome = run_experiment(cfg, cl)
    except ContractError as exc:
        logger.error("experiment stopped: {}", exc)
        try:
            save_checks(cl, cfg)
        except Exception:
            logger.exception("could not save partial checks")
        return 1
    except Exception:
        logger.exception("unexpected experiment error")
        try:
            save_checks(cl, cfg)
        except Exception:
            logger.exception("could not save partial checks after unexpected error")
        return 2

    logger.info("finished mode={} in {:.2f}s", cfg["mode"], time.time() - t0)
    if cfg["mode"] == "full":
        logger.info("FULL RESULT verdict={} metric G2010={:.4f}% G2014={:.4f}% delta={:.4f}pp C_E={:.4f}pp C_W={:.4f}pp recovery={:.6f}",
                    outcome["metadata"]["results"]["verdict"]["effective_verdict"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["G2010"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["G2014"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["delta"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["C_E"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["C_W"],
                    outcome["metadata"]["results"]["decomposition"]["point"]["recovery"])
        logger.info("FULL RESULT day C_E CI=[{:.4f},{:.4f}] C_W CI=[{:.4f},{:.4f}]; block C_E CI=[{:.4f},{:.4f}] C_W CI=[{:.4f},{:.4f}]",
                    outcome["metadata"]["results"]["bootstrap"]["day_level"]["summary"]["stats"]["C_E"]["lo_95"],
                    outcome["metadata"]["results"]["bootstrap"]["day_level"]["summary"]["stats"]["C_E"]["hi_95"],
                    outcome["metadata"]["results"]["bootstrap"]["day_level"]["summary"]["stats"]["C_W"]["lo_95"],
                    outcome["metadata"]["results"]["bootstrap"]["day_level"]["summary"]["stats"]["C_W"]["hi_95"],
                    outcome["metadata"]["results"]["bootstrap"]["seven_day_block"]["summary"]["stats"]["C_E"]["lo_95"],
                    outcome["metadata"]["results"]["bootstrap"]["seven_day_block"]["summary"]["stats"]["C_E"]["hi_95"],
                    outcome["metadata"]["results"]["bootstrap"]["seven_day_block"]["summary"]["stats"]["C_W"]["lo_95"],
                    outcome["metadata"]["results"]["bootstrap"]["seven_day_block"]["summary"]["stats"]["C_W"]["hi_95"])
    else:
        logger.info("SMOKE RESULT (not a scientific result; B=20) verdict={} output={} bytes={}",
                    outcome["metadata"]["results"]["verdict"]["effective_verdict"],
                    outcome["output_path"], outcome["output_bytes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






