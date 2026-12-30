#!/usr/bin/env python3
"""Download, validate and harmonise the two FiveThirtyEight daily-birth tables,
plus small helpers for per-year stats, seven-day blocks, holidays and profiles.

All paths handed to these functions are relative to the run workspace; nothing
here writes outside the caller's directory tree.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from loguru import logger

try:
    import requests
except ImportError:  # requests is in the venv; a no-network-free stdlib route still exists
    requests = None  # type: ignore[assignment]

from birthgap_core import gap_pct, STAT_KEYS, STAT_UNITS

# ---------------------------------------------------------------------------
# Constants fixed by the shared protocol / direction plan
# ---------------------------------------------------------------------------

RAW_URLS: dict[str, str] = {
    "cdc": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv",
    "ssa": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv",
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
PIECE_YEARS = (2010, 2014)
PIECE_N_DATES = 730
PIECE_WEEKDAY_DATES = 261
PIECE_WEEKEND_DATES = 104
PIECE_TOTALS = {2010: 4055975, 2014: 4010532}
OVERLAP_GAP_DIFF_PROTOCOL_RANGE = (0.16, 0.28)
OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE = (0.10, 0.35)

FEDERAL_HOLIDAYS: dict[int, list[dt.date]] = {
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
    """All download routes failed; never synthesise data."""


class ContractError(Exception):
    """A hard data contract check failed (row count, coverage, calendar, parse)."""


# ---------------------------------------------------------------------------
# Download with fallback routes
# ---------------------------------------------------------------------------

def _looks_like_table(content: bytes) -> bool:
    if not content:
        return False
    head = content.split(b"\n", 1)[0].strip()
    return head == b"year,month,date_of_month,day_of_week,births"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _columns_api_bytes(url: str, timeout: int) -> bytes | None:
    if requests is None:
        return None
    resp = requests.get(url, timeout=timeout, headers={"Accept": "application/vnd.github+json"})
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub contents API HTTP {resp.status_code}")
    payload = resp.json()
    return base64.b64decode(payload["content"])


def _fetch_via(key: str, url: str, route: str, timeout: int, tmp_path: Path) -> bytes:
    if route == "requests":
        if requests is None:
            raise RuntimeError("requests module not installed")
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        return resp.content
    if route == "urllib":
        with urllib.request.urlopen(url, timeout=timeout) as fh:
            return fh.read()
    if route == "curl":
        exe = shutil.which("curl")
        if not exe:
            raise RuntimeError("curl not found")
        tmp_path.unlink(missing_ok=True)
        proc = subprocess.run(
            [exe, "-fsSL", "--retry", "3", "--max-time", str(timeout), "-o", str(tmp_path), url],
            capture_output=True, timeout=timeout + 20, check=False,
        )
        if proc.returncode != 0 or not tmp_path.exists():
            raise RuntimeError(f"curl exit {proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[:160]}")
        data = tmp_path.read_bytes()
        tmp_path.unlink(missing_ok=True)
        return data
    if route == "wget":
        exe = shutil.which("wget")
        if not exe:
            raise RuntimeError("wget not found")
        tmp_path.unlink(missing_ok=True)
        proc = subprocess.run(
            [exe, "-q", "-T", str(timeout), "-O", str(tmp_path), url],
            capture_output=True, timeout=timeout + 20, check=False,
        )
        if proc.returncode != 0 or not tmp_path.exists():
            raise RuntimeError(f"wget exit {proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[:160]}")
        data = tmp_path.read_bytes()
        tmp_path.unlink(missing_ok=True)
        return data
    if route == "github_api":
        data = _columns_api_bytes(url, timeout)
        if data is None:
            raise RuntimeError("requests module not installed for GitHub API route")
        return data
    raise RuntimeError(f"unknown route {route}")


def fetch_table(key: str, data_dir: Path, timeout: int = 60) -> dict[str, Any]:
    """Fetch one raw CSV with ordered fallbacks and write it into data_dir.

    Route order: raw.githubusercontent (requests, urllib, curl, wget), jsDelivr
    mirror (requests, urllib, curl, wget), GitHub contents API (base64). Every
    attempt is logged; writes only happen on a table-shaped response.
    """
    if key not in FILENAMES:
        raise ValueError(f"unknown table key {key!r}")
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / FILENAMES[key]
    tmp_path = dest.with_suffix(".csv.tmp")
    candidates: list[tuple[str, str]] = []
    for route in ("requests", "urllib", "curl", "wget"):
        candidates.append((RAW_URLS[key], route))
        candidates.append((JSDELIVR_URLS[key], route))
    candidates.append((GITHUB_API_URLS[key], "github_api"))

    attempts: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for url, route in candidates:
        started = time.time()
        try:
            content = _fetch_via(key, url, route, timeout, tmp_path)
        except Exception as exc:  # explicit: record each failed route, keep trying the next
            attempts.append({
                "url": url, "route": route, "ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                "duration_s": round(time.time() - started, 2),
            })
            logger.warning("download attempt failed", key=key, route=route, url=url, error=str(exc)[:160])
            continue
        ok_shape = _looks_like_table(content)
        if not ok_shape:
            attempts.append({
                "url": url, "route": route, "ok": False,
                "error": "response is not the expected header year,month,date_of_month,day_of_week,births",
                "duration_s": round(time.time() - started, 2),
            })
            logger.warning("download route returned a non-table response", key=key, route=route)
            continue
        sha = hashlib.sha256(content).hexdigest()
        dest.write_bytes(content)
        chosen = {
            "url": url, "route": route, "bytes": len(content), "sha256": sha
        }
        attempts.append({
            "url": url, "route": route, "ok": True, "bytes": len(content), "sha256": sha,
            "duration_s": round(time.time() - started, 2),
        })
        logger.info("downloaded {} via {} ({} bytes, sha256 {})", FILENAMES[key], route, len(content), sha)
        break

    if chosen is None:
        raise DownloadError(
            f"all download routes failed for {key} ({FILENAMES[key]}); no data written. "
            f"Attempts: {json.dumps([{a['route']: a['ok'], 'error': a.get('error', '')} for a in attempts])[:600]}"
        )

    return {
        "key": key,
        "filename": FILENAMES[key],
        "local_path": str(dest.relative_to(data_dir.parent)) if dest.is_relative_to(data_dir.parent) else str(dest),
        "url": chosen["url"],
        "route": chosen["route"],
        "bytes": chosen["bytes"],
        "sha256": chosen["sha256"],
        "downloaded_at_utc": _utc_now(),
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Table loading and contract validation
# ---------------------------------------------------------------------------

def _iter_dates(start: dt.date, end: dt.date) -> Iterable[dt.date]:
    day = start
    while day <= end:
        yield day
        day += dt.timedelta(days=1)


def load_and_validate_table(path: Path, key: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one CSV and run the raw-table contract checks. Hard failures raise ContractError."""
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
        raise ContractError(f"{key}: row count {n_rows} != protocol {expected_count}; harmonised contract broken")
    if (df["births"] < 0).any():
        raise ContractError(f"{key}: negative births rows exist")

    years_present = sorted(int(y) for y in df["year"].unique().tolist())
    expected_years = list(range(lo, hi + 1))
    if years_present != expected_years:
        raise ContractError(f"{key}: year set {years_present} != expected {expected_years}")

    # Build calendar dates safely; invalid month/day raises ValueError -> ContractError.
    dates_list: list[dt.date] = []
    try:
        for y, m, d in zip(df["year"].tolist(), df["month"].tolist(), df["date_of_month"].tolist()):
            dates_list.append(dt.date(int(y), int(m), int(d)))
    except ValueError as exc:
        raise ContractError(f"{key}: invalid calendar date row: {exc}") from exc
    dates = pd.Series(dates_list, index=df.index, dtype=object)

    dup_count = int(df.duplicated(subset=["year", "month", "date_of_month"]).sum())
    if dup_count != 0:
        raise ContractError(f"{key}: {dup_count} duplicate (year, month, date_of_month) rows")

    # Every calendar date of the table's year range must appear exactly once.
    expected_dates = list(_iter_dates(dt.date(lo, 1, 1), dt.date(hi, 12, 31)))
    got_set = set(dates_list)
    missing = sorted(set(expected_dates) - got_set)
    extra = sorted(got_set - set(expected_dates))
    if missing or extra:
        raise ContractError(
            f"{key}: calendar coverage broken: {len(missing)} missing, {len(extra)} extra dates "
            f"(first missing {missing[:3]}, first extra {extra[:3]})"
        )
    if len(dates_list) != len(set(dates_list)):
        raise ContractError(f"{key}: duplicate calendar dates inside table")

    cal_dow = dates.map(lambda x: x.weekday() + 1).astype("int64")
    mismatch_mask = cal_dow.to_numpy() != df["day_of_week"].to_numpy()
    mismatch_count = int(mismatch_mask.sum())

    dow_effective = df["day_of_week"].astype("int64").copy()
    calendar_assumption_mode = "day_of_week_column_verified_against_calendar"
    if mismatch_count:
        diffs = (df["day_of_week"].to_numpy() - cal_dow.to_numpy()) % 7
        if np.all(diffs == diffs[0]) and diffs[0] != 0:
            raise ContractError(
                f"{key}: day_of_week column appears shifted by {int(diffs[0])} mod 7 relative to "
                "calendar (1=Monday convention broken); refusing to reinterpret silently"
            )
        logger.warning("{}: {} of {} day_of_week rows disagree with the calendar; replacing those rows "
                       "by calendar-derived weekday per fallback plan", key, mismatch_count, n_rows)
        dow_effective[mismatch_mask] = cal_dow[mismatch_mask]
        calendar_assumption_mode = "calendar_derived_weekday_for_mismatched_rows"

    df = df.copy()
    df["date"] = dates
    df["calendar_day_of_week"] = cal_dow
    df["day_of_week_effective"] = dow_effective.astype("int64")
    df["year"] = df["year"].astype("int64")
    df["month"] = df["month"].astype("int64")
    df["date_of_month"] = df["date_of_month"].astype("int64")
    df["day_of_week"] = df["day_of_week"].astype("int64")
    df["births"] = df["births"].astype("int64")

    return df, {
        "key": key,
        "n_rows": n_rows,
        "expected_rows": expected_count,
        "columns": EXPECTED_COLUMNS,
        "year_min": lo, "year_max": hi,
        "n_dates_expected": len(expected_dates),
        "missing_dates": len(missing),
        "extra_dates": len(extra),
        "duplicate_date_rows": dup_count,
        "calendar_mismatch_count": mismatch_count,
        "calendar_mismatch_rows_sample": [
            {"year": int(df.at[i, "year"]), "month": int(df.at[i, "month"]),
             "date_of_month": int(df.at[i, "date_of_month"]),
             "day_of_week": int(df.at[i, "day_of_week"]),
             "calendar_dow": int(cal_dow[i])}
            for i in np.where(mismatch_mask)[0][:10]
        ],
        "calendar_assumption_mode": calendar_assumption_mode,
        "day_of_week_orientation_checked": True,
        "births_non_negative": bool((df["births"] >= 0).all()),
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
        raise ContractError(
            f"harmonised range [{harm['date'].iloc[0]}, {harm['date'].iloc[-1]}] != "
            f"[{HARMONIZED_MIN_DATE}, {HARMONIZED_MAX_DATE}]"
        )
    expected_all = set(_iter_dates(HARMONIZED_MIN_DATE, HARMONIZED_MAX_DATE))
    if set(harm["date"]) != expected_all:
        raise ContractError("harmonised series does not cover every calendar date 1994-01-01..2014-12-31")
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

    checks = {
        "n_rows": n, "expected_rows": HARMONIZED_N_ROWS,
        "cdc_rows_1994_1999": cdc_rows, "expected_cdc_rows": CDC_HARMONIZED_ROWS,
        "ssa_rows_2000_2014": ssa_rows, "expected_ssa_rows": SSA_HARMONIZED_ROWS,
        "n_unique_dates": int(harm["date"].nunique()),
        "duplicate_dates": dup_all,
        "min_date": harm["date"].iloc[0].isoformat(),
        "max_date": harm["date"].iloc[-1].isoformat(),
        "missing_dates_vs_full_range": int(len(expected_all - set(harm["date"]))),
        "years": harmonized_years,
    }
    return harm, checks


def overlap_calibration(cdc: pd.DataFrame, ssa: pd.DataFrame,
                        cal_override: bool = False) -> dict[str, Any]:
    """2000-2003 CDC-vs-SSA same-year gaps; calibration only, not in harmonised series."""
    dow_col = "day_of_week_effective" if cal_override else "day_of_week"
    merged = cdc.merge(ssa, on=["year", "month", "date_of_month"], how="inner", suffixes=("_cdc", "_ssa"))
    merged = merged[merged["year"].between(min(OVERLAP_YEARS), max(OVERLAP_YEARS))]

    per_year: list[dict[str, Any]] = []
    for y in OVERLAP_YEARS:
        crows = cdc[cdc["year"] == y]
        srows = ssa[ssa["year"] == y]

        def year_gap(df: pd.DataFrame) -> float:
            wd = df.loc[df[dow_col] <= 5, "births"].astype("float64").to_numpy()
            we = df.loc[df[dow_col] >= 6, "births"].astype("float64").to_numpy()
            return float(gap_pct(float(wd.mean()), float(we.mean())))

        g_cdc = year_gap(crows)
        g_ssa = year_gap(srows)
        diff_signed = g_cdc - g_ssa
        per_year.append({
            "year": y,
            "n_cdc_dates": int(len(crows)),
            "n_ssa_dates": int(len(srows)),
            "n_shared_dates": int(((merged["year"] == y)).sum()),
            "cdc_gap_pct": g_cdc,
            "ssa_gap_pct": g_ssa,
            "diff_cdc_minus_ssa_pp": diff_signed,
            "abs_diff_pp": abs(diff_signed),
            "within_protocol_0_16_to_0_28": bool(
                OVERLAP_GAP_DIFF_PROTOCOL_RANGE[0] <= abs(diff_signed) <= OVERLAP_GAP_DIFF_PROTOCOL_RANGE[1]
            ),
            "within_plausible_0_10_to_0_35": bool(
                OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE[0] <= abs(diff_signed) <= OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE[1]
            ),
        })

    shared_n = int(len(merged))
    by_year_shared = {int(y): int(((merged["year"] == y)).sum()) for y in OVERLAP_YEARS}
    if shared_n != OVERLAP_N_DATES or sum(by_year_shared.values()) != OVERLAP_N_DATES:
        raise ContractError(f"overlap shared dates {shared_n} != {OVERLAP_N_DATES}")
    for entry in per_year:
        if not entry["within_plausible_0_10_to_0_35"]:
            raise ContractError(
                f"overlap calibration anomaly: {entry['year']} gap difference "
                f"{entry['abs_diff_pp']:.4f} pp outside plausible {OVERLAP_GAP_DIFF_PLAUSIBLE_RANGE}"
            )

    return {
        "n_shared_dates": shared_n,
        "expected_shared_dates": OVERLAP_N_DATES,
        "shared_dates_by_year": by_year_shared,
        "per_year": per_year,
        "abs_diff_range": [min(e["abs_diff_pp"] for e in per_year), max(e["abs_diff_pp"] for e in per_year)],
        "all_within_protocol_0_16_to_0_28": all(e["within_protocol_0_16_to_0_28"] for e in per_year),
        "used_only_for_calibration": True,
    }


# ---------------------------------------------------------------------------
# Per-year stats and piece strata
# ---------------------------------------------------------------------------

def _wd_we(rows: pd.DataFrame, dow_col: str = "day_of_week_effective") -> tuple[np.ndarray, np.ndarray]:
    wd = rows.loc[rows[dow_col] <= 5, "births"].astype("float64").to_numpy()
    we = rows.loc[rows[dow_col] >= 6, "births"].astype("float64").to_numpy()
    return wd, we


def compute_year_stats(rows: pd.DataFrame, year: int, dow_col: str = "day_of_week_effective",
                       *, check_year_shape: bool = True) -> dict[str, Any]:
    """Per-date means W/E, population SDs, protocol SEs, totals and G for one year.

    check_year_shape=True enforces the 365/366-day calendar shape (piece years and
    annual series); holiday-excluded subsets pass False and are labelled by their
    kept-date counts.
    """
    if check_year_shape and int(len(rows)) != 365 and int(len(rows)) != 366:
        raise ContractError(f"year {year}: {len(rows)} rows, expected 365 or 366")
    if sorted(int(y) for y in rows["year"].unique()) != [year]:
        raise ContractError(f"year {year}: rows contain other years {sorted(rows['year'].unique())}")
    wd, we = _wd_we(rows, dow_col)
    n_wd, n_we = int(wd.size), int(we.size)
    if n_wd == 0 or n_we == 0:
        raise ContractError(f"year {year}: empty weekday/weekend stratum")
    W = float(wd.mean())
    E = float(we.mean())
    weekday_total = int(rows.loc[rows[dow_col] <= 5, "births"].sum())
    weekend_total = int(rows.loc[rows[dow_col] >= 6, "births"].sum())
    total = int(rows["births"].sum())
    if weekday_total + weekend_total != total:
        raise ContractError(f"year {year}: weekday+weekend total != total")
    if not np.isclose(W * n_wd, float(weekday_total), rtol=0, atol=1e-6):
        raise ContractError(f"year {year}: W*n_wd != weekday total (means/totals inconsistent)")

    sd_w_pop = float(wd.std(ddof=0)) if n_wd > 0 else float("nan")
    sd_w_sample = float(wd.std(ddof=1)) if n_wd > 1 else float("nan")
    sd_e_pop = float(we.std(ddof=0)) if n_we > 0 else float("nan")
    sd_e_sample = float(we.std(ddof=1)) if n_we > 1 else float("nan")
    se_w = sd_w_pop / float(np.sqrt(n_wd))
    se_e = sd_e_pop / float(np.sqrt(n_we))
    se_diff = float(np.sqrt(se_w ** 2 + se_e ** 2))
    G = float(gap_pct(W, E))

    # Exact calendar facts used by the reference checkpoints.
    dates = rows["date"].tolist()
    dmin, dmax = min(dates), max(dates)
    is_leap = (dmin.year % 4 == 0 and (dmin.year % 100 != 0 or dmin.year % 400 == 0))
    if check_year_shape:
        if is_leap and len(rows) != 366:
            raise ContractError(f"year {year} is leap but has {len(rows)} rows, expected 366")
        if (not is_leap) and len(rows) != 365:
            raise ContractError(f"year {year} is non-leap but has {len(rows)} rows, expected 365")
    Jan1_dow_cal = dt.date(year, 1, 1).weekday() + 1
    jan1_rows = rows.loc[rows["date"] == dt.date(year, 1, 1)]
    Jan1_row_dow = int(jan1_rows["day_of_week"].iloc[0]) if len(jan1_rows) else None
    # 2010-01-01 is Friday (5); 2014-01-01 is Wednesday (3) under 1=Monday.
    expected_jan1 = {2010: 5, 2014: 3}.get(year) if check_year_shape else None
    jan1_ok = bool(expected_jan1 is None or (
        Jan1_row_dow is not None and Jan1_dow_cal == expected_jan1 and Jan1_row_dow == expected_jan1))

    return {
        "year": int(year),
        "n_dates": int(len(rows)),
        "n_weekday_dates": n_wd,
        "n_weekend_dates": n_we,
        "weekday_total": weekday_total,
        "weekend_total": weekend_total,
        "total_births": total,
        "W": W,
        "E": E,
        "weekday_sd": sd_w_pop,
        "weekday_sd_ddof0": sd_w_pop,
        "weekday_sd_ddof1": sd_w_sample,
        "weekend_sd": sd_e_pop,
        "weekend_sd_ddof0": sd_e_pop,
        "weekend_sd_ddof1": sd_e_sample,
        "weekday_se": se_w,
        "weekend_se": se_e,
        "se_mean_difference": se_diff,
        "G": G,
        "G_pct": G,
        "source": sorted(rows["source"].unique().tolist()),
        "sources_all_SSA": bool(set(rows["source"]) == {"SSA"}),
        "calendar_year_nonleap_365": bool(not is_leap),
        "is_leap_year": bool(is_leap),
        "jan1_calendar_monday_based_dow": Jan1_dow_cal,
        "jan1_table_dow": Jan1_row_dow,
        "jan1_orientation_check": jan1_ok,
        "sd_definition": "weekday_sd/weekend_sd are population SD (ddof=0); SE = sd/sqrt(n) using stratum date counts",
        "weekday_mean_equals_total_over_dates": True,
    }


def piece_rows(harm: pd.DataFrame, year: int) -> pd.DataFrame:
    rows = harm.loc[harm["year"] == year].reset_index(drop=True)
    if len(rows) != 365:
        raise ContractError(f"piece year {year}: {len(rows)} rows, expected 365")
    if set(rows["source"]) != {"SSA"}:
        raise ContractError(f"piece year {year}: rows not all SSA ({sorted(set(rows['source']))})")
    wd, we = _wd_we(rows)
    if int(wd.size) != PIECE_WEEKDAY_DATES or int(we.size) != PIECE_WEEKEND_DATES:
        raise ContractError(
            f"piece year {year}: weekday/weekend date counts {wd.size}/{we.size} != "
            f"{PIECE_WEEKDAY_DATES}/{PIECE_WEEKEND_DATES} (orientation or leap bug suspect)"
        )
    return rows


def seven_day_blocks(rows: pd.DataFrame) -> dict[str, Any]:
    """52 consecutive 7-day blocks from dates 1..364 (date 365 dropped); each must hold 5w/2we."""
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
            f"(got weekday {sorted(set(wd_counts.tolist()))}, weekend {sorted(set(we_counts.tolist()))})"
        )
    blocks_wd = np.stack([row[d <= 5] for row, d in zip(births_mat, dow_mat)], axis=0)
    blocks_we = np.stack([row[d >= 6] for row, d in zip(births_mat, dow_mat)], axis=0)
    dropped = r.iloc[364]
    # Each block's first date weekday tells the block layout (blocks start at date 1's weekday).
    return {
        "date_used_start": first["date"].iloc[0].isoformat(),
        "date_used_end": first["date"].iloc[-1].isoformat(),
        "dropped_date": dropped["date"].isoformat(),
        "dropped_day_of_week": int(dropped["day_of_week_effective"]),
        "dropped_is_weekday": bool(int(dropped["day_of_week_effective"]) <= 5),
        "dropped_births": int(dropped["births"]),
        "n_blocks": 52,
        "days_per_block": 7,
        "weekday_dates_per_block": 5,
        "weekend_dates_per_block": 2,
        "weekday_dates_per_draw": 260,
        "weekend_dates_per_draw": 104,
        "block_counts_verified": True,
        "blocks_wd": blocks_wd,
        "blocks_we": blocks_we,
        "block_start_dow": dow_mat[:, 0].tolist(),
    }


def aligned_week_blocks(rows: pd.DataFrame) -> dict[str, Any]:
    """Fallback seven-day definition: Monday-aligned ISO weeks with edge fragments.

    Returns ragged weekday/weekend arrays per week and per-block sizes; resampling
    weights days by their count (variable-length blocks).
    """
    r = rows.sort_values("date", kind="mergesort").reset_index(drop=True)
    week_keys = [d - dt.timedelta(days=d.weekday()) for d in r["date"].tolist()]
    r = r.assign(week_start=week_keys)
    wd_list: list[np.ndarray] = []
    we_list: list[np.ndarray] = []
    sizes: list[int] = []
    keys_sorted = sorted(set(week_keys))
    for key in keys_sorted:
        block = r.loc[r["week_start"] == key]
        wd = block.loc[block["day_of_week_effective"] <= 5, "births"].astype("float64").to_numpy()
        we = block.loc[block["day_of_week_effective"] >= 6, "births"].astype("float64").to_numpy()
        wd_list.append(wd)
        we_list.append(we)
        sizes.append(int(len(block)))
    return {
        "definition": "monday_sunday_aligned_weeks_variable_length_blocks",
        "n_blocks": len(keys_sorted),
        "block_sizes": sizes,
        "block_start_date_first": keys_sorted[0].isoformat(),
        "block_start_date_last": keys_sorted[-1].isoformat(),
        "weekday_dates_total": int(sum(len(x) for x in wd_list)),
        "weekend_dates_total": int(sum(len(x) for x in we_list)),
        "blocks_wd": wd_list,
        "blocks_we": we_list,
    }


# ---------------------------------------------------------------------------
# Holiday exclusion (secondary only)
# ---------------------------------------------------------------------------

def holiday_records(rows: pd.DataFrame, year: int, dow_col: str = "day_of_week_effective") -> dict[str, Any]:
    """Verify the six calendar federal holiday dates exist in the year and describe their dow."""
    hols = FEDERAL_HOLIDAYS.get(year)
    if hols is None:
        raise ValueError(f"no federal-holiday list defined for year {year}")
    lookup = rows.set_index("date")
    recs: list[dict[str, Any]] = []
    missing: list[str] = []
    for h in hols:
        if h not in lookup.index:
            missing.append(h.isoformat())
            continue
        row = lookup.loc[h]
        if isinstance(row, pd.DataFrame):  # duplicated dates cannot occur after contract checks
            row = row.iloc[0]
        dow = int(row[dow_col])
        cal = h.weekday() + 1
        recs.append({
            "date": h.isoformat(),
            "calendar_dow": cal,
            "table_dow": dow,
            "is_weekday": bool(dow <= 5),
            "births": int(row["births"]),
            "dow_match": bool(dow == cal),
        })
    if missing:
        raise ContractError(f"holiday dates missing from year {year}: {missing}")
    if not all(r["dow_match"] for r in recs):
        raise ContractError(f"holiday day-of-week does not match calendar in year {year}")
    return {
        "year": int(year),
        "n_holidays": len(recs),
        "weekday_holiday_count": int(sum(r["is_weekday"] for r in recs)),
        "weekend_holiday_count": int(sum(not r["is_weekday"] for r in recs)),
        "holidays": recs,
    }


def exclude_federal_holidays(rows: pd.DataFrame, year: int, weekday_only: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop the year's six federal holiday dates; weekday_only drops only weekday holidays."""
    rec = holiday_records(rows, year)
    holiday_set = {dt.date.fromisoformat(r["date"]) for r in rec["holidays"]}
    is_holiday = rows["date"].isin(holiday_set)
    is_wd = rows["day_of_week_effective"] <= 5
    mask_remove = is_holiday & is_wd if weekday_only else is_holiday
    kept = rows.loc[~mask_remove].reset_index(drop=True)
    wd_all, we_all = _wd_we(rows)
    wd_kept, we_kept = _wd_we(kept)
    return kept, {
        "year": int(year),
        "variant": "weekday_holidays_only" if weekday_only else "all_federal_holiday_dates",
        "holiday_records": rec,
        "removed_total": int(mask_remove.sum()),
        "removed_weekday": int((mask_remove & is_wd).sum()),
        "removed_weekend": int((mask_remove & ~is_wd).sum()),
        "keeping_weekday_dates": int(wd_kept.size),
        "keeping_weekend_dates": int(we_kept.size),
        "keeping_total_dates": int(len(kept)),
        "main_sample_weekday_dates": int(wd_all.size),
        "main_sample_weekend_dates": int(we_all.size),
    }


# ---------------------------------------------------------------------------
# Auxiliary context: annual gap series 1994-2014 and weekday profile
# ---------------------------------------------------------------------------

def annual_gap_series(harm: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for y in range(1994, 2014 + 1):
        rows = harm.loc[harm["year"] == y]
        st = compute_year_stats(rows, y)
        out.append({
            "year": y,
            "source": st["source"][0],
            "n_weekday_dates": st["n_weekday_dates"],
            "n_weekend_dates": st["n_weekend_dates"],
            "W": st["W"], "E": st["E"], "G_pct": st["G_pct"],
            "total_births": st["total_births"],
            "weekday_total": st["weekday_total"], "weekend_total": st["weekend_total"],
        })
    return out


def weekday_profile(harm: pd.DataFrame, years: Sequence[int] = PIECE_YEARS) -> list[dict[str, Any]]:
    """Auxiliary day-by-day profile (no verdict use here; companion piece owns that test)."""
    names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday",
             6: "Saturday", 7: "Sunday"}
    out: list[dict[str, Any]] = []
    for y in years:
        rows = harm.loc[harm["year"] == y]
        for dow in range(1, 8):
            vals = rows.loc[rows["day_of_week_effective"] == dow, "births"].astype("float64").to_numpy()
            out.append({
                "year": int(y), "day_of_week": dow, "day_name": names[dow],
                "n_dates": int(vals.size),
                "mean_births": float(vals.mean()),
                "total_births": int(vals.sum()),
                "sd_pop": float(vals.std(ddof=0)),
                "sd_sample": float(vals.std(ddof=1)) if vals.size > 1 else float("nan"),
            })
    return out


def weekday_profile_changes(profile: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_year_dow = {(p["year"], p["day_of_week"]): p for p in profile}
    out: list[dict[str, Any]] = []
    for dow in range(1, 8):
        a = by_year_dow[(PIECE_YEARS[0], dow)]
        b = by_year_dow[(PIECE_YEARS[1], dow)]
        out.append({
            "day_of_week": dow, "day_name": a["day_name"],
            "mean_2010": a["mean_births"], "mean_2014": b["mean_births"],
            "change_births_per_date": b["mean_births"] - a["mean_births"],
            "change_pct": 100.0 * (b["mean_births"] / a["mean_births"] - 1.0),
            "n_dates_2010": a["n_dates"], "n_dates_2014": b["n_dates"],
        })
    return out
