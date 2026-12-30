#!/usr/bin/env python3
"""Acquire, validate and harmonise the two FiveThirtyEight daily U.S. birth tables,
plus per-year statistics, seven-day blocks, holiday lists and deterministic hash order.

All paths handed to these functions live inside the run workspace.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from loguru import logger

try:
    import requests
except ImportError:  # pragma: no cover - venv supplies requests
    requests = None  # type: ignore[assignment]

from birthgap_core_2009 import SEED, gap_pct, STAT_KEYS

RAW_URLS: dict[str, str] = {
    "cdc": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv",
}
REF_URLS: dict[str, str] = {
    "cdc": "https://raw.githubusercontent.com/fivethirtyeight/data/refs/heads/master/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://raw.githubusercontent.com/fivethirtyeight/data/refs/heads/master/births/US_births_2000-2014_SSA.csv",
}
GITHUB_RAW_URLS: dict[str, str] = {
    "cdc": "https://github.com/fivethirtyeight/data/raw/master/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://github.com/fivethirtyeight/data/raw/master/births/US_births_2000-2014_SSA.csv",
}
JSDELIVR_URLS: dict[str, str] = {
    "cdc": "https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/US_births_2000-2014_SSA.csv",
}
GITHUB_API_URLS: dict[str, str] = {
    "cdc": "https://api.github.com/repos/fivethirtyeight/data/contents/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://api.github.com/repos/fivethirtyeight/data/contents/births/US_births_2000-2014_SSA.csv",
}
FILENAMES: dict[str, str] = {
    "cdc": "US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "US_births_2000-2014_SSA.csv",
}
EXPECTED_BYTES: dict[str, int] = {"cdc": 64494, "ssa": 96748}
EXPECTED_HASHES: dict[str, str] = {
    "cdc": "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011",
    "ssa": "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910",
}
EXPECTED_ROWS: dict[str, int] = {"cdc": 3652, "ssa": 5479}
EXPECTED_COLUMNS: list[str] = ["year", "month", "date_of_month", "day_of_week", "births"]
EXPECTED_YEAR_RANGES: dict[str, tuple[int, int]] = {"cdc": (1994, 2003), "ssa": (2000, 2014)}
CDC_MAX_YEAR = 1999
SSA_MIN_YEAR = 2000
OVERLAP_YEARS = (2000, 2001, 2002, 2003)
OVERLAP_N_DATES = 1461
HARMONIZED_N_ROWS = 7670
HARMONIZED_MIN_DATE = dt.date(1994, 1, 1)
HARMONIZED_MAX_DATE = dt.date(2014, 12, 31)
CDC_HARMONIZED_ROWS = 2191
SSA_HARMONIZED_ROWS = 5479
BASE_YEAR = 2009
CONTRAST_YEAR = 2010
COMP_YEAR = 2014
PIECE_YEARS = (2009, 2010, 2014)
PIECE_N_DATES = 730
YEAR_WEEKDAY_DATES = 261
YEAR_WEEKEND_DATES = 104
EXPECTED_WEEKDAY_COUNTS: dict[int, dict[int, int]] = {
    2009: {1: 52, 2: 52, 3: 52, 4: 53, 5: 52, 6: 52, 7: 52},
    2010: {1: 52, 2: 52, 3: 52, 4: 52, 5: 53, 6: 52, 7: 52},
    2014: {1: 52, 2: 52, 3: 53, 4: 52, 5: 52, 6: 52, 7: 52},
}
EXPECTED_YEAR_TOTALS: dict[int, dict[str, int]] = {
    2009: {"total": 4190991, "weekday": 3370169, "weekend": 820822},
    2010: {"total": 4055975, "weekday": 3261638, "weekend": 794337},
    2014: {"total": 4010532, "weekday": 3191016, "weekend": 819516},
}
OVERLAP_GAP_DIFF_PROTOCOL_RANGE = (0.16, 0.28)
OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE = (0.10, 0.35)

DAY_NAMES: dict[int, str] = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday",
    6: "Saturday", 7: "Sunday",
}

FEDERAL_HOLIDAYS: dict[int, list[dt.date]] = {
    2009: [
        dt.date(2009, 1, 1),   # New Year's Day (Thursday)
        dt.date(2009, 5, 25),  # Memorial Day (Monday)
        dt.date(2009, 7, 4),   # Independence Day (Saturday)
        dt.date(2009, 9, 7),   # Labor Day (Monday)
        dt.date(2009, 11, 26), # Thanksgiving (Thursday)
        dt.date(2009, 12, 25), # Christmas (Friday)
    ],
    2010: [
        dt.date(2010, 1, 1),   # New Year's Day (Friday)
        dt.date(2010, 5, 31),  # Memorial Day (Monday)
        dt.date(2010, 7, 4),   # Independence Day (Sunday)
        dt.date(2010, 9, 6),   # Labor Day (Monday)
        dt.date(2010, 11, 25), # Thanksgiving (Thursday)
        dt.date(2010, 12, 25), # Christmas (Saturday)
    ],
    2014: [
        dt.date(2014, 1, 1),   # New Year's Day (Wednesday)
        dt.date(2014, 5, 26),  # Memorial Day (Monday)
        dt.date(2014, 7, 4),   # Independence Day (Friday)
        dt.date(2014, 9, 1),   # Labor Day (Monday)
        dt.date(2014, 11, 27), # Thanksgiving (Thursday)
        dt.date(2014, 12, 25), # Christmas (Thursday)
    ],
}


class DownloadError(Exception):
    pass


class ContractError(Exception):
    pass


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def looks_like_table(content: bytes) -> bool:
    if not content:
        return False
    try:
        first = content.splitlines()[0].decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return False
    return first.replace("\r", "") == ",".join(EXPECTED_COLUMNS)


def _record_attempt(route: str, url: str | None, content: bytes | None,
                    error: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"route": route, "url": url}
    if content is not None:
        rec["bytes"] = len(content)
        rec["sha256"] = sha256_bytes(content)
        rec["looks_like_csv"] = bool(looks_like_table(content))
    if error is not None:
        rec["error"] = str(error)[:400]
    return rec


def _requests_get(url: str, timeout: int = 60) -> bytes:
    if requests is None:
        raise DownloadError("requests is not importable")
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "birthgap-2009-anchor/1.0"})
    resp.raise_for_status()
    return resp.content


def _curl_get(url: str, tmp_path: Path, timeout: int = 60) -> bytes:
    cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", str(timeout), "-o", str(tmp_path), url]
    subprocess.run(cmd, check=True, timeout=timeout * 2, capture_output=True, text=True)
    return tmp_path.read_bytes()


def _wget_get(url: str, tmp_path: Path, timeout: int = 60) -> bytes:
    cmd = ["wget", "-q", "-O", str(tmp_path), "--tries=3", f"--timeout={timeout}", url]
    subprocess.run(cmd, check=True, timeout=timeout * 2, capture_output=True, text=True)
    return tmp_path.read_bytes()


def _github_contents_api(url: str, timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "birthgap-2009-anchor/1.0",
                                                      "Accept": "application/vnd.github+json"})
    resp.raise_for_status()
    obj = resp.json()
    encoded = obj.get("content")
    if not isinstance(encoded, str) or not encoded:
        raise DownloadError("GitHub contents API returned no base64 content")
    return base64.b64decode(encoded)


def download_table(key: str, scratch_dir: Path, timeout: int = 60) -> tuple[bytes, dict[str, Any]]:
    """Try the documented routes in order; return the first CSV-looking payload and attempt log."""
    attempts: list[dict[str, Any]] = []
    routes = [
        ("raw_github_master", RAW_URLS[key]),
        ("raw_github_refs_heads_master", REF_URLS[key]),
        ("github_com_raw_master", GITHUB_RAW_URLS[key]),
        ("jsdelivr_master", JSDELIVR_URLS[key]),
    ]
    for route, url in routes:
        try:
            content = _requests_get(url, timeout=timeout)
            attempts.append(_record_attempt(route, url, content))
            if looks_like_table(content):
                return content, {"route": route, "url": url, "attempts": attempts}
        except Exception as exc:  # network/HTTP errors are recorded and the next route is tried
            attempts.append(_record_attempt(route, url, None, f"{type(exc).__name__}: {exc}"))

    tmp_path = scratch_dir / f"download_{key}.tmp"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    for route, url, fetcher in (("curl_retry", RAW_URLS[key], _curl_get),
                                ("wget_retry", RAW_URLS[key], _wget_get)):
        try:
            content = fetcher(url, tmp_path, timeout=timeout)
            attempts.append(_record_attempt(route, url, content))
            if looks_like_table(content):
                return content, {"route": route, "url": url, "attempts": attempts}
        except Exception as exc:
            attempts.append(_record_attempt(route, url, None, f"{type(exc).__name__}: {exc}"))
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    try:
        content = _github_contents_api(GITHUB_API_URLS[key], timeout=timeout)
        attempts.append(_record_attempt("github_contents_api_base64", GITHUB_API_URLS[key], content))
        if looks_like_table(content):
            return content, {"route": "github_contents_api_base64", "url": GITHUB_API_URLS[key],
                             "attempts": attempts}
    except Exception as exc:
        attempts.append(_record_attempt("github_contents_api_base64", GITHUB_API_URLS[key], None,
                                        f"{type(exc).__name__}: {exc}"))

    raise DownloadError(f"all download routes failed for {key}: {attempts}")


def acquire_table(key: str, data_dir: Path, scratch_dir: Path | None = None,
                  allow_download: bool = True) -> dict[str, Any]:
    """Use the verified local staged table if present; otherwise download via documented routes.

    Returns provenance for one table including route, bytes, SHA-256, hash_match, staged flag.
    """
    path = data_dir / FILENAMES[key]
    expected_bytes = EXPECTED_BYTES[key]
    expected_hash = EXPECTED_HASHES[key]
    attempts: list[dict[str, Any]] = []

    if path.exists():
        content = path.read_bytes()
        attempts.append(_record_attempt("local_staged_copy_in_data_dir", None, content))
        if len(content) == expected_bytes and sha256_bytes(content) == expected_hash:
            return {
                "key": key, "filename": FILENAMES[key], "repo_relative_path": f"data/{FILENAMES[key]}",
                "source_url": RAW_URLS[key], "route": "local_staged_copy_in_data_dir",
                "staged_vs_downloaded": True, "bytes": len(content), "sha256": sha256_bytes(content),
                "expected_bytes": expected_bytes, "expected_sha256": expected_hash,
                "hash_match": True, "attempts": attempts,
                "source_note": ("staged copy from the published dependency folders round-1/experiment-2 and "
                                "round-1/experiment-3; bytes and SHA-256 verified"),
            }
        # Local copy mismatched: quarantine it before trying downloads (fallback F1).
        quarantine_dir = (scratch_dir or data_dir) / "quarantine"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        quarantine_path = quarantine_dir / f"{key}_local_mismatch.csv"
        quarantine_path.write_bytes(content)
        logger.warning("{} local staged copy mismatch: bytes={} sha256={}; quarantined as {}",
                       key, len(content), sha256_bytes(content), quarantine_path.name)

    if not allow_download:
        raise DownloadError(f"{key}: local table missing/mismatched and downloads disabled")

    scratch_dir = scratch_dir or (data_dir / "_scratch_download")
    content, route_info = download_table(key, scratch_dir)
    attempts.extend(route_info["attempts"])
    got_bytes = len(content)
    got_hash = sha256_bytes(content)
    hash_match = (got_bytes == expected_bytes and got_hash == expected_hash)

    if not looks_like_table(content):
        raise ContractError(f"{key}: downloaded payload is not a CSV table; refusing to use it")
    # Keep a canonical copy; write atomically beside the destination.
    tmp_dest = path.with_suffix(".csv.tmp")
    tmp_dest.write_bytes(content)
    tmp_dest.replace(path)

    prov = {
        "key": key, "filename": FILENAMES[key], "repo_relative_path": f"data/{FILENAMES[key]}",
        "source_url": RAW_URLS[key], "route": route_info["route"],
        "staged_vs_downloaded": False, "bytes": got_bytes, "sha256": got_hash,
        "expected_bytes": expected_bytes, "expected_sha256": expected_hash,
        "hash_match": hash_match, "attempts": attempts,
        "source_note": "downloaded from FiveThirtyEight public GitHub repository during this run",
    }
    if not hash_match:
        logger.warning("{} downloaded bytes/sha differ from protocol: bytes {} sha {}", key, got_bytes, got_hash)
        prov["provenance_confidence"] = "low_hash_mismatch_structurally_checked"
    else:
        prov["provenance_confidence"] = "high"
    return prov


def _iter_dates(start: dt.date, end: dt.date) -> Iterable[dt.date]:
    day = start
    while day <= end:
        yield day
        day += dt.timedelta(days=1)


def load_and_validate_table(path: Path, key: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one CSV and run the raw-table structural contract checks."""
    lo, hi = EXPECTED_YEAR_RANGES[key]
    expected_count = EXPECTED_ROWS[key]
    if not path.exists():
        raise ContractError(f"missing raw table {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ContractError(f"cannot parse {path} as CSV: {type(exc).__name__}: {exc}") from exc

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ContractError(f"{key}: columns {list(df.columns)} != {EXPECTED_COLUMNS}")
    for col in EXPECTED_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise ContractError(f"{key}: column {col} is not integer dtype ({df[col].dtype})")
        if df[col].isna().any():
            raise ContractError(f"{key}: column {col} has missing values")
    n_rows = int(len(df))
    if n_rows != expected_count:
        raise ContractError(f"{key}: row count {n_rows} != expected {expected_count}")
    if (df["births"] < 0).any():
        raise ContractError(f"{key}: negative births rows exist")

    years_present = sorted(int(y) for y in df["year"].unique().tolist())
    expected_years = list(range(lo, hi + 1))
    if years_present != expected_years:
        raise ContractError(f"{key}: year set {years_present} != expected {expected_years}")

    dates_list: list[dt.date] = []
    try:
        for y, m, d in zip(df["year"].tolist(), df["month"].tolist(), df["date_of_month"].tolist()):
            dates_list.append(dt.date(int(y), int(m), int(d)))
    except ValueError as exc:
        raise ContractError(f"{key}: invalid calendar date row: {exc}") from exc
    dates = pd.Series(dates_list, index=df.index, dtype=object)

    dup_count = int(df.duplicated(subset=["year", "month", "date_of_month"]).sum())
    if dup_count != 0:
        raise ContractError(f"{key}: {dup_count} duplicate (year,month,date_of_month) rows")
    if len(dates_list) != len(set(dates_list)):
        raise ContractError(f"{key}: duplicate calendar dates inside table")

    expected_dates = list(_iter_dates(dt.date(lo, 1, 1), dt.date(hi, 12, 31)))
    got_set = set(dates_list)
    missing = sorted(set(expected_dates) - got_set)
    extra = sorted(got_set - set(expected_dates))
    if missing or extra:
        raise ContractError(f"{key}: calendar coverage broken: {len(missing)} missing, {len(extra)} extra")

    cal_dow = dates.map(lambda x: x.weekday() + 1).astype("int64")
    mismatch_mask = cal_dow.to_numpy() != df["day_of_week"].to_numpy()
    mismatch_count = int(mismatch_mask.sum())
    dow_effective = df["day_of_week"].astype("int64").copy()
    calendar_mode = "day_of_week_column_verified_against_calendar"
    if mismatch_count:
        diffs = (df["day_of_week"].to_numpy() - cal_dow.to_numpy()) % 7
        if np.all(diffs == diffs[0]) and diffs[0] != 0:
            raise ContractError(
                f"{key}: day_of_week column appears shifted by {int(diffs[0])} mod 7 relative to calendar; "
                "refusing silent reinterpretation")
        logger.warning("{}: {} of {} day_of_week rows disagree with calendar; using calendar-derived weekday",
                       key, mismatch_count, n_rows)
        dow_effective[mismatch_mask] = cal_dow[mismatch_mask]
        calendar_mode = "calendar_derived_weekday_for_mismatched_rows"

    out = df.copy()
    out["date"] = dates
    out["calendar_day_of_week"] = cal_dow
    out["day_of_week_effective"] = dow_effective.astype("int64")
    for col in EXPECTED_COLUMNS:
        out[col] = out[col].astype("int64")

    return out, {
        "key": key, "n_rows": n_rows, "expected_rows": expected_count,
        "columns": EXPECTED_COLUMNS, "year_min": lo, "year_max": hi,
        "n_dates_expected": len(expected_dates), "missing_dates": len(missing),
        "extra_dates": len(extra), "duplicate_date_rows": dup_count,
        "calendar_mismatch_count": mismatch_count,
        "calendar_mismatch_rows_sample": [
            {"year": int(out.at[i, "year"]), "month": int(out.at[i, "month"]),
             "date_of_month": int(out.at[i, "date_of_month"]),
             "day_of_week": int(out.at[i, "day_of_week"]),
             "calendar_dow": int(cal_dow[i])}
            for i in np.where(mismatch_mask)[0][:10]
        ],
        "calendar_assumption_mode": calendar_mode,
        "day_of_week_orientation_checked": True,
        "births_non_negative": bool((out["births"] >= 0).all()),
    }


def harmonize(cdc: pd.DataFrame, ssa: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build CDC 1994-1999 + SSA 2000-2014 harmonised series and check its contract."""
    cdc_part = cdc[cdc["year"] <= CDC_MAX_YEAR].copy()
    ssa_part = ssa[ssa["year"] >= SSA_MIN_YEAR].copy()
    cdc_part["source"] = "CDC_NCHS"
    ssa_part["source"] = "SSA"
    if len(cdc_part) != CDC_HARMONIZED_ROWS:
        raise ContractError(f"CDC 1994-1999 rows {len(cdc_part)} != {CDC_HARMONIZED_ROWS}")
    if len(ssa_part) != SSA_HARMONIZED_ROWS:
        raise ContractError(f"SSA 2000-2014 rows {len(ssa_part)} != {SSA_HARMONIZED_ROWS}")
    harm = pd.concat([cdc_part, ssa_part], ignore_index=True)
    harm = harm.sort_values(["date", "year", "month", "date_of_month"], kind="mergesort").reset_index(drop=True)
    n = int(len(harm))
    if n != HARMONIZED_N_ROWS:
        raise ContractError(f"harmonised rows {n} != {HARMONIZED_N_ROWS}")
    if harm["date"].nunique() != n:
        raise ContractError("harmonised series has duplicate dates after concat")
    if harm["date"].iloc[0] != HARMONIZED_MIN_DATE or harm["date"].iloc[-1] != HARMONIZED_MAX_DATE:
        raise ContractError("harmonised date range is not 1994-01-01 .. 2014-12-31")
    expected_all = set(_iter_dates(HARMONIZED_MIN_DATE, HARMONIZED_MAX_DATE))
    if set(harm["date"]) != expected_all:
        raise ContractError("harmonised series does not cover every calendar date 1994-2014")
    dup_all = int(harm.duplicated(subset=["year", "month", "date_of_month"]).sum())
    if dup_all:
        raise ContractError(f"harmonised series has {dup_all} duplicate date triples")
    harmonized_years = sorted(int(y) for y in harm["year"].unique())
    if harmonized_years != list(range(1994, 2014 + 1)):
        raise ContractError(f"harmonised year set {harmonized_years} != 1994..2014")
    cdc_rows = int((harm["source"] == "CDC_NCHS").sum())
    ssa_rows = int((harm["source"] == "SSA").sum())
    if (cdc_rows, ssa_rows) != (CDC_HARMONIZED_ROWS, SSA_HARMONIZED_ROWS):
        raise ContractError(f"harmonised source split ({cdc_rows},{ssa_rows}) unexpected")
    if (harm.loc[(harm["year"] >= 2000) & (harm["year"] <= 2003), "source"] != "SSA").any():
        raise ContractError("CDC 2000-2003 rows leaked into harmonised series")
    checks = {
        "n_rows": n, "expected_rows": HARMONIZED_N_ROWS,
        "cdc_rows_1994_1999": cdc_rows, "expected_cdc_rows": CDC_HARMONIZED_ROWS,
        "ssa_rows_2000_2014": ssa_rows, "expected_ssa_rows": SSA_HARMONIZED_ROWS,
        "n_unique_dates": int(harm["date"].nunique()), "duplicate_dates": dup_all,
        "min_date": harm["date"].iloc[0].isoformat(), "max_date": harm["date"].iloc[-1].isoformat(),
        "missing_dates_vs_full_range": int(len(expected_all - set(harm["date"]))),
        "years": harmonized_years,
        "cdc_rows_in_2000_2003": int(((harm["source"] == "CDC_NCHS") & harm["year"].between(2000, 2003)).sum()),
    }
    return harm, checks


def overlap_calibration(cdc: pd.DataFrame, ssa: pd.DataFrame, dow_col: str = "day_of_week_effective") -> dict[str, Any]:
    """2000-2003 CDC-vs-SSA same-year gaps; calibration only, never mixed into harmonised series."""
    merged = cdc.merge(ssa, on=["year", "month", "date_of_month"], how="inner", suffixes=("_cdc", "_ssa"))
    merged = merged[merged["year"].between(min(OVERLAP_YEARS), max(OVERLAP_YEARS))]
    per_year: list[dict[str, Any]] = []
    for y in OVERLAP_YEARS:
        crows = cdc[cdc["year"] == y]
        srows = ssa[ssa["year"] == y]

        def year_gap(df: pd.DataFrame) -> float:
            wd = df.loc[df[dow_col] <= 5, "births"].astype("float64").to_numpy()
            we = df.loc[df[dow_col] >= 6, "births"].astype("float64").to_numpy()
            return float(gap_pct(float(wd.mean()), float(we.mean())).reshape(()))

        g_cdc = year_gap(crows)
        g_ssa = year_gap(srows)
        diff_signed = g_cdc - g_ssa
        abs_diff = abs(diff_signed)
        per_year.append({
            "year": int(y), "n_cdc_dates": int(len(crows)), "n_ssa_dates": int(len(srows)),
            "n_shared_dates": int((merged["year"] == y).sum()),
            "cdc_gap_pct": g_cdc, "ssa_gap_pct": g_ssa,
            "diff_cdc_minus_ssa_pp": diff_signed, "abs_diff_pp": abs_diff,
            "within_protocol_0_16_to_0_28": bool(
                OVERLAP_GAP_DIFF_PROTOCOL_RANGE[0] <= abs_diff <= OVERLAP_GAP_DIFF_PROTOCOL_RANGE[1]),
            "within_plausible_0_10_to_0_35": bool(
                OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE[0] <= abs_diff <= OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE[1]),
        })
    shared_n = int(len(merged))
    by_year_shared = {int(y): int((merged["year"] == y).sum()) for y in OVERLAP_YEARS}
    if shared_n != OVERLAP_N_DATES or sum(by_year_shared.values()) != OVERLAP_N_DATES:
        raise ContractError(f"overlap shared dates {shared_n} != {OVERLAP_N_DATES}")
    return {
        "n_shared_dates": shared_n, "expected_shared_dates": OVERLAP_N_DATES,
        "shared_dates_by_year": by_year_shared, "per_year": per_year,
        "abs_diff_range": [min(e["abs_diff_pp"] for e in per_year), max(e["abs_diff_pp"] for e in per_year)],
        "all_within_protocol_0_16_to_0_28": all(e["within_protocol_0_16_to_0_28"] for e in per_year),
        "all_within_plausible_0_10_to_0_35": all(e["within_plausible_0_10_to_0_35"] for e in per_year),
        "used_only_for_calibration": True,
    }


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _wd_we(rows: pd.DataFrame, dow_col: str = "day_of_week_effective") -> tuple[np.ndarray, np.ndarray]:
    wd = rows.loc[rows[dow_col] <= 5, "births"].astype("float64").to_numpy()
    we = rows.loc[rows[dow_col] >= 6, "births"].astype("float64").to_numpy()
    return wd, we


def compute_year_stats(rows: pd.DataFrame, year: int, dow_col: str = "day_of_week_effective",
                       *, check_year_shape: bool = True) -> dict[str, Any]:
    """Per-date means W/E, SD/SE (ddof 0 protocol and ddof 1 diagnostic), totals, weekday counts, G."""
    if check_year_shape and int(len(rows)) not in (365, 366):
        raise ContractError(f"year {year}: {len(rows)} rows, expected 365 or 366")
    if sorted(int(y) for y in rows["year"].unique()) != [int(year)]:
        raise ContractError(f"year {year}: rows contain other years {sorted(rows['year'].unique())}")
    wd, we = _wd_we(rows, dow_col)
    n_wd, n_we = int(wd.size), int(we.size)
    if n_wd == 0 or n_we == 0:
        raise ContractError(f"year {year}: empty weekday/weekend stratum")
    weekday_total = int(rows.loc[rows[dow_col] <= 5, "births"].sum())
    weekend_total = int(rows.loc[rows[dow_col] >= 6, "births"].sum())
    total = int(rows["births"].sum())
    if weekday_total + weekend_total != total:
        raise ContractError(f"year {year}: weekday+weekend total != total")
    W = float(wd.mean())
    E = float(we.mean())
    if not np.isclose(W * n_wd, float(weekday_total), rtol=0.0, atol=1e-5):
        raise ContractError(f"year {year}: W*n_wd != weekday total")
    if not np.isclose(E * n_we, float(weekend_total), rtol=0.0, atol=1e-5):
        raise ContractError(f"year {year}: E*n_we != weekend total")

    sd_w0 = float(wd.std(ddof=0))
    sd_w1 = float(wd.std(ddof=1)) if n_wd > 1 else float("nan")
    sd_e0 = float(we.std(ddof=0))
    sd_e1 = float(we.std(ddof=1)) if n_we > 1 else float("nan")
    se_w0 = sd_w0 / float(np.sqrt(n_wd))
    se_w1 = sd_w1 / float(np.sqrt(n_wd))
    se_e0 = sd_e0 / float(np.sqrt(n_we))
    se_e1 = sd_e1 / float(np.sqrt(n_we))
    se_diff0 = float(np.sqrt(se_w0 ** 2 + se_e0 ** 2))
    se_diff1 = float(np.sqrt(se_w1 ** 2 + se_e1 ** 2))
    G = float(gap_pct(W, E).reshape(()))

    counts_arr = rows[dow_col].astype("int64").to_numpy()
    weekday_counts = {int(d): int((counts_arr == d).sum()) for d in range(1, 8)}
    weekday_profile_rows: list[dict[str, Any]] = []
    for d in range(1, 8):
        vals = rows.loc[rows[dow_col] == d, "births"].astype("float64").to_numpy()
        weekday_profile_rows.append({
            "year": int(year), "day_of_week": d, "day_name": DAY_NAMES[d],
            "n_dates": int(vals.size), "mean_births": float(vals.mean()),
            "total_births": int(vals.sum()),
            "sd_pop": float(vals.std(ddof=0)) if vals.size else None,
            "sd_sample": float(vals.std(ddof=1)) if vals.size > 1 else None,
        })

    dates = rows["date"].tolist()
    dmin, dmax = min(dates), max(dates)
    if check_year_shape:
        leap = is_leap_year(int(year))
        if leap and len(rows) != 366:
            raise ContractError(f"year {year} is leap but has {len(rows)} rows, expected 366")
        if (not leap) and len(rows) != 365:
            raise ContractError(f"year {year} is non-leap but has {len(rows)} rows, expected 365")
    Jan1_dow_cal = dt.date(int(year), 1, 1).weekday() + 1
    Dec31_dow_cal = dt.date(int(year), 12, 31).weekday() + 1
    jan1_rows = rows.loc[rows["date"] == dt.date(int(year), 1, 1)]
    dec31_rows = rows.loc[rows["date"] == dt.date(int(year), 12, 31)]
    jan1_table_dow = int(jan1_rows[dow_col].iloc[0]) if len(jan1_rows) else None
    dec31_table_dow = int(dec31_rows[dow_col].iloc[0]) if len(dec31_rows) else None
    jan1_births = int(jan1_rows["births"].iloc[0]) if len(jan1_rows) else None
    dec31_births = int(dec31_rows["births"].iloc[0]) if len(dec31_rows) else None
    jan1_ok = bool(jan1_table_dow is not None and jan1_table_dow == Jan1_dow_cal)

    sources = sorted(rows["source"].unique().tolist()) if "source" in rows.columns else []
    return {
        "year": int(year), "n_dates": int(len(rows)),
        "n_weekday_dates": n_wd, "n_weekend_dates": n_we,
        "weekday_total": weekday_total, "weekend_total": weekend_total,
        "total_births": total, "W": W, "E": E,
        "weekday_sd_ddof0": sd_w0, "weekday_sd_ddof1": sd_w1,
        "weekday_se_ddof0": se_w0, "weekday_se_ddof1": se_w1,
        "weekend_sd_ddof0": sd_e0, "weekend_sd_ddof1": sd_e1,
        "weekend_se_ddof0": se_e0, "weekend_se_ddof1": se_e1,
        "se_mean_difference_ddof0": se_diff0, "se_mean_difference_ddof1": se_diff1,
        "G": G, "G_pct": G,
        "source": sources, "sources_all_SSA": bool(sources == ["SSA"]),
        "source_label": "+".join(sources) if sources else None,
        "is_leap_year": bool(is_leap_year(int(year))),
        "calendar_year_nonleap_365": bool(not is_leap_year(int(year))),
        "jan1_calendar_monday_based_dow": Jan1_dow_cal,
        "jan1_table_dow": jan1_table_dow, "jan1_births": jan1_births,
        "jan1_orientation_check": jan1_ok,
        "dec31_calendar_monday_based_dow": Dec31_dow_cal,
        "dec31_table_dow": dec31_table_dow, "dec31_births": dec31_births,
        "dec31_orientation_check": bool(dec31_table_dow == Dec31_dow_cal),
        "weekday_date_counts": weekday_counts,
        "weekday_profile": weekday_profile_rows,
        "sd_definition": "SD ddof=0 is the protocol population SD; ddof=1 diagnostic; SE=sd/sqrt(stratum date count)",
    }


def piece_rows(harm: pd.DataFrame, year: int) -> pd.DataFrame:
    rows = harm.loc[harm["year"] == int(year)].reset_index(drop=True)
    if len(rows) != 365:
        raise ContractError(f"piece year {year}: {len(rows)} rows, expected 365")
    if set(rows["source"]) != {"SSA"}:
        raise ContractError(f"piece year {year}: rows not all SSA ({sorted(set(rows['source']))})")
    wd, we = _wd_we(rows)
    if int(wd.size) != YEAR_WEEKDAY_DATES or int(we.size) != YEAR_WEEKEND_DATES:
        raise ContractError(
            f"piece year {year}: weekday/weekend date counts {wd.size}/{we.size} != "
            f"{YEAR_WEEKDAY_DATES}/{YEAR_WEEKEND_DATES}")
    return rows


def seven_day_blocks(rows: pd.DataFrame) -> dict[str, Any]:
    """52 consecutive 7-day blocks from chronological dates 1..364 (December 31 dropped)."""
    r = rows.sort_values("date", kind="mergesort").reset_index(drop=True)
    if len(r) != 365:
        raise ContractError(f"seven_day_blocks: year has {len(r)} dates, need 365")
    first = r.iloc[:364]
    dow_mat = first["day_of_week_effective"].astype("int64").to_numpy().reshape(52, 7)
    births_mat = first["births"].astype("float64").to_numpy().reshape(52, 7)
    wd_counts = (dow_mat <= 5).sum(axis=1)
    we_counts = (dow_mat >= 6).sum(axis=1)
    if not (np.all(wd_counts == 5) and np.all(we_counts == 2)):
        raise ContractError(
            f"seven_day_blocks: block weekday/weekend counts not constant 5/2 "
            f"(weekday set {sorted(set(wd_counts.tolist()))}, weekend set {sorted(set(we_counts.tolist()))})")
    blocks_wd = np.stack([row[d <= 5] for row, d in zip(births_mat, dow_mat)], axis=0)
    blocks_we = np.stack([row[d >= 6] for row, d in zip(births_mat, dow_mat)], axis=0)
    dropped = r.iloc[364]
    start_dates = [first["date"].iloc[i * 7].isoformat() for i in range(52)]
    end_dates = [first["date"].iloc[i * 7 + 6].isoformat() for i in range(52)]
    return {
        "date_used_start": first["date"].iloc[0].isoformat(),
        "date_used_end": first["date"].iloc[-1].isoformat(),
        "dropped_date": dropped["date"].isoformat(),
        "dropped_day_of_week": int(dropped["day_of_week_effective"]),
        "dropped_is_weekday": bool(int(dropped["day_of_week_effective"]) <= 5),
        "dropped_births": int(dropped["births"]),
        "n_blocks": 52, "days_per_block": 7,
        "weekday_dates_per_block": 5, "weekend_dates_per_block": 2,
        "weekday_dates_per_draw": 260, "weekend_dates_per_draw": 104,
        "block_counts_verified": True,
        "blocks_wd": blocks_wd, "blocks_we": blocks_we,
        "block_start_dow": dow_mat[:, 0].tolist(),
        "block_start_dates": start_dates, "block_end_dates": end_dates,
    }


def order_blocks_by_hash(block_info: dict[str, Any], year: int, seed: int = SEED) -> dict[str, Any]:
    """Order blocks by ascending SHA-256('<seed>:block:<year>:<start ISO date>') for deterministic draws."""
    starts = block_info["block_start_dates"]
    keys = [f"{seed}:block:{year}:{s}" for s in starts]
    hashes = [sha256_text(k) for k in keys]
    order = sorted(range(52), key=lambda i: hashes[i])
    hashes_ordered = [hashes[i] for i in order]
    return {
        "order_definition": "blocks ordered by ascending SHA-256('<seed>:block:<year>:<ISO start date>')",
        "block_item_id_definition": "ISO start date of each chronological 7-day block",
        "order_indices": order,
        "order_keys": [keys[i] for i in order],
        "order_hashes": hashes_ordered,
        "blocks_wd": block_info["blocks_wd"][order],
        "blocks_we": block_info["blocks_we"][order],
        "block_start_dates_ordered": [starts[i] for i in order],
        "block_end_dates_ordered": [block_info["block_end_dates"][i] for i in order],
        "block_start_dow_ordered": [block_info["block_start_dow"][i] for i in order],
    }


def hash_sort_rows(rows: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Deterministic item processing order: ascending SHA-256('<seed>:<ISO date>') for each date."""
    iso = [d.isoformat() for d in rows["date"].tolist()]
    hashes = [sha256_text(f"{seed}:{s}") for s in iso]
    folds = [int(h, 16) % 1 for h in hashes]
    out = rows.copy()
    out["item_id"] = iso
    out["item_hash"] = hashes
    out["fold_k1"] = folds
    out["hash_sort_index"] = np.arange(len(out), dtype=np.int64)
    order = sorted(range(len(out)), key=lambda i: hashes[i])
    out = out.iloc[order].reset_index(drop=True)
    return out


def stratum_arrays_hash_order(rows: pd.DataFrame, dow_col: str = "day_of_week_effective",
                              seed: int = SEED) -> dict[str, Any]:
    """Hash-sorted weekday and weekend birth arrays for the day-level bootstrap strata."""
    sorted_rows = hash_sort_rows(rows, seed)
    wd_rows = sorted_rows.loc[sorted_rows[dow_col] <= 5]
    we_rows = sorted_rows.loc[sorted_rows[dow_col] >= 6]
    return {
        "order_definition": "each year's dates sorted by ascending SHA-256('<seed>:<ISO date>'); weekday/weekend relative order inherited",
        "item_id": "ISO date YYYY-MM-DD",
        "n_rows": int(len(sorted_rows)),
        "weekday_dates": int(len(wd_rows)), "weekend_dates": int(len(we_rows)),
        "wd_births": wd_rows["births"].astype("float64").to_numpy(),
        "we_births": we_rows["births"].astype("float64").to_numpy(),
        "wd_dates": wd_rows["item_id"].tolist(),
        "we_dates": we_rows["item_id"].tolist(),
        "wd_hashes": wd_rows["item_hash"].tolist(),
        "we_hashes": we_rows["item_hash"].tolist(),
        "first_hash": sorted_rows["item_hash"].iloc[0],
        "last_hash": sorted_rows["item_hash"].iloc[-1],
        "fold_values": sorted(set(int(x) for x in sorted_rows["fold_k1"].tolist())),
        "sorted_item_ids": sorted_rows["item_id"].tolist(),
        "sorted_hashes": sorted_rows["item_hash"].tolist(),
        "min_wd_hash": wd_rows["item_hash"].iloc[0], "max_wd_hash": wd_rows["item_hash"].iloc[-1],
    }


def sample_fingerprint_from_ids(ids: Iterable[str]) -> dict[str, Any]:
    """SHA-256 hex digest of sorted unique ids joined by a single newline."""
    sorted_ids = sorted(set(str(x) for x in ids))
    joined = "\n".join(sorted_ids)
    return {
        "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "definition": "SHA-256 hex digest of sorted item ids (YYYY-MM-DD) joined by a single newline",
        "count": len(sorted_ids),
        "first": sorted_ids[0] if sorted_ids else None,
        "last": sorted_ids[-1] if sorted_ids else None,
    }


def holiday_records(rows: pd.DataFrame, year: int, dow_col: str = "day_of_week_effective") -> dict[str, Any]:
    """Verify the six federal-holiday calendar dates exist in the year and match the table weekday."""
    hols = FEDERAL_HOLIDAYS.get(int(year))
    if hols is None:
        raise ContractError(f"no federal-holiday list defined for year {year}")
    lookup = rows.set_index("date")
    recs: list[dict[str, Any]] = []
    missing: list[str] = []
    for h in hols:
        if h not in lookup.index:
            missing.append(h.isoformat())
            continue
        row = lookup.loc[h]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        dow = int(row[dow_col])
        cal = h.weekday() + 1
        recs.append({
            "date": h.isoformat(), "calendar_dow": cal, "table_dow": dow,
            "is_weekday": bool(dow <= 5), "is_weekend": bool(dow >= 6),
            "births": int(row["births"]), "dow_match": bool(dow == cal),
        })
    if missing:
        raise ContractError(f"holiday dates missing from year {year}: {missing}")
    if not all(r["dow_match"] for r in recs):
        raise ContractError(f"holiday day-of-week does not match calendar in year {year}")
    return {
        "year": int(year), "n_holidays": len(recs),
        "weekday_holiday_count": int(sum(r["is_weekday"] for r in recs)),
        "weekend_holiday_count": int(sum(r["is_weekend"] for r in recs)),
        "holidays": recs,
    }


def exclude_federal_holidays(rows: pd.DataFrame, year: int, dow_col: str = "day_of_week_effective") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop all six federal holiday dates for a year; kept counts use actual remaining dates."""
    rec = holiday_records(rows, year, dow_col)
    holiday_set = {dt.date.fromisoformat(r["date"]) for r in rec["holidays"]}
    is_holiday = rows["date"].isin(holiday_set)
    kept = rows.loc[~is_holiday].reset_index(drop=True)
    wd_all, we_all = _wd_we(rows, dow_col)
    wd_kept, we_kept = _wd_we(kept, dow_col)
    removed_weekday = int((is_holiday & (rows[dow_col] <= 5)).sum())
    removed_weekend = int((is_holiday & (rows[dow_col] >= 6)).sum())
    return kept, {
        "year": int(year), "variant": "all_six_federal_holiday_dates_removed",
        "holiday_records": rec,
        "removed_total": int(is_holiday.sum()),
        "removed_weekday": removed_weekday, "removed_weekend": removed_weekend,
        "keeping_weekday_dates": int(wd_kept.size), "keeping_weekend_dates": int(we_kept.size),
        "keeping_total_dates": int(len(kept)),
        "main_sample_weekday_dates": int(wd_all.size), "main_sample_weekend_dates": int(we_all.size),
        "kept_weekday_total": int(kept.loc[kept[dow_col] <= 5, "births"].sum()),
        "kept_weekend_total": int(kept.loc[kept[dow_col] >= 6, "births"].sum()),
        "kept_total_births": int(kept["births"].sum()),
    }


def harmonized_annual_gap_series(harm: pd.DataFrame) -> list[dict[str, Any]]:
    """Annual 1994-2014 gap context from the harmonised series (validation/context only)."""
    out: list[dict[str, Any]] = []
    for y in range(1994, 2014 + 1):
        rows = harm.loc[harm["year"] == y]
        st = compute_year_stats(rows, y)
        out.append({
            "year": y, "source": st["source_label"],
            "n_weekday_dates": st["n_weekday_dates"], "n_weekend_dates": st["n_weekend_dates"],
            "W": st["W"], "E": st["E"], "G_pct": st["G_pct"], "total_births": st["total_births"],
            "weekday_total": st["weekday_total"], "weekend_total": st["weekend_total"],
        })
    return out


def weekday_profile_changes(profile_rows: list[dict[str, Any]], base_year: int, comp_year: int) -> list[dict[str, Any]]:
    """Descriptive per-weekday mean context only; carries no verdict (companion piece owns it)."""
    by = {(p["year"], p["day_of_week"]): p for p in profile_rows}
    out: list[dict[str, Any]] = []
    for d in range(1, 8):
        a = by.get((base_year, d)); b = by.get((comp_year, d))
        if a is None or b is None:
            continue
        out.append({
            "day_of_week": d, "day_name": DAY_NAMES[d],
            "n_dates_base": a["n_dates"], "mean_base": a["mean_births"],
            "n_dates_comp": b["n_dates"], "mean_comp": b["mean_births"],
            "change_births_per_date": b["mean_births"] - a["mean_births"],
            "change_pct": 100.0 * (b["mean_births"] / a["mean_births"] - 1.0),
            "n_dates_2010": by.get((2010, d), {}).get("n_dates"),
            "mean_2010": by.get((2010, d), {}).get("mean_births"),
        })
    return out
