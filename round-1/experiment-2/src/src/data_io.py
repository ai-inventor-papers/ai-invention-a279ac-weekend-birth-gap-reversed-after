"""Data acquisition, integrity checks, harmonization, calibration and helpers.

The two FiveThirtyEight daily birth tables are small public text tables.  All
paths are derived from the workspace root; the code never writes outside it.
No row is dropped except the harmonized year filter defined by the protocol:
CDC rows 1994-1999 plus SSA rows 2000-2014 (all 7,670 harmonized dates used).
"""

from __future__ import annotations

import calendar
import csv
import datetime as dt
import hashlib
import io
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from src.config import (
    CDC_FILENAME,
    CDC_MIRROR_URLS,
    CDC_URL,
    DATA_DIR,
    EXPECTED_CDC_BYTES,
    EXPECTED_CDC_ROWS,
    EXPECTED_HEADER,
    EXPECTED_HARMONIZED_CDC_ROWS,
    EXPECTED_HARMONIZED_ROWS,
    EXPECTED_HARMONIZED_SSA_ROWS,
    EXPECTED_OVERLAP_ROWS,
    EXPECTED_SSA_BYTES,
    EXPECTED_SSA_ROWS,
    HARMONIZED_YEARS,
    HOLIDAY_RULES,
    HARD_CODED_HOLIDAYS,
    LEAP_YEARS,
    RECORDED_CDC_SHA256,
    RECORDED_SSA_SHA256,
    SSA_FILENAME,
    SSA_MIRROR_URLS,
    SSA_URL,
    WORKSPACE_ROOT,
)

Row = tuple[int, int, int, int, int]  # (year, month, date_of_month, day_of_week, births)


class HardCheckFailure(RuntimeError):
    """Raised when a pre-registered hard data/reference check fails."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_once(url: str, timeout: int = 60) -> tuple[bytes | None, str]:
    """Fetch one URL via urllib; return (bytes, status) or (None, reason)."""
    req = urllib.request.Request(url, headers={"User-Agent": "aii-artifact-fetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read()
            return body, f"urllib HTTP {status}, {len(body)} bytes"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return None, f"urllib failed: {type(exc).__name__}: {exc}"


def _curl_fetch(url: str, dest: Path, timeout: int = 60) -> tuple[bool, str]:
    """Fallback download with curl -L --fail into an explicit destination."""
    proc = subprocess.run(
        ["curl", "-sSL", "--fail", "--max-time", str(timeout), "-o", str(dest), url],
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0 and dest.exists()
    detail = f"curl exit {proc.returncode}" + (f": {proc.stderr.strip()[:300]}" if proc.stderr.strip() else "")
    return ok, detail


def fetch_table(
    urls: list[str],
    mirrors: list[str],
    dest: Path,
    expected_bytes: int,
    recorded_sha256: str,
    label: str,
) -> dict[str, Any]:
    """Ensure a verified copy of a fixed public table exists in data/.

    Order of attempts: verify an existing local copy (byte size + recorded
    SHA-256), then primary URL (up to 3 urllib attempts), then mirror URLs,
    then curl fallback for primary and each mirror.  Any copy accepted must
    match the expected byte size exactly.  Never fabricates data.
    """
    attempts: list[dict[str, str]] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raw = dest.read_bytes()
        if len(raw) == expected_bytes and sha256_bytes(raw) == recorded_sha256:
            attempts.append({"source": "existing_verified_local_copy", "detail": f"{len(raw)} bytes; SHA-256 matches recorded"})
            logger.info(f"{label}: using verified local copy {dest.name} ({len(raw)} bytes)")
            return {"source": "verified_local_copy", "urls": urls, "bytes": len(raw), "sha256": sha256_bytes(raw), "attempts": attempts}
        attempts.append({"source": "existing_local_copy", "detail": f"rejected: bytes={len(raw)} (expected {expected_bytes}), sha={sha256_bytes(raw)}"})

    all_urls = [urls[0]] + mirrors
    # 3 retries on the primary URL first, then mirrors.
    for attempt in range(3):
        body, detail = _download_once(urls[0])
        attempts.append({"source": urls[0], "detail": detail})
        if body is not None and len(body) == expected_bytes:
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(body)
            tmp.replace(dest)
            sha = sha256_bytes(body)
            logger.info(f"{label}: downloaded {len(body)} bytes from primary URL; SHA-256 {sha}")
            return {"source": urls[0], "urls": urls, "bytes": len(body), "sha256": sha, "attempts": attempts}
        if body is not None:
            attempts.append({"source": urls[0], "detail": f"size mismatch: {len(body)} bytes vs expected {expected_bytes}"})

    for url in mirrors:
        body, detail = _download_once(url)
        attempts.append({"source": url, "detail": detail})
        if body is not None and len(body) == expected_bytes:
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(body)
            tmp.replace(dest)
            sha = sha256_bytes(body)
            logger.info(f"{label}: downloaded {len(body)} bytes from mirror URL; SHA-256 {sha}")
            return {"source": url, "urls": urls, "bytes": len(body), "sha256": sha, "attempts": attempts}

    # curl fallback
    for url in all_urls:
        tmp = dest.with_suffix(dest.suffix + ".curl.tmp")
        ok, detail = _curl_fetch(url, tmp)
        attempts.append({"source": url + " (curl)", "detail": detail})
        if ok and tmp.exists() and tmp.stat().st_size == expected_bytes:
            tmp.replace(dest)
            raw = dest.read_bytes()
            sha = sha256_bytes(raw)
            logger.info(f"{label}: curl downloaded {len(raw)} bytes; SHA-256 {sha}")
            return {"source": url + " (curl)", "urls": urls, "bytes": len(raw), "sha256": sha, "attempts": attempts}
        if tmp.exists() and tmp.stat().st_size != expected_bytes:
            attempts.append({"source": url + " (curl)", "detail": f"size mismatch: {tmp.stat().st_size} bytes vs expected {expected_bytes}"})

    fail_path = RESULTS_DIR / "fetch_failed.json"
    fail_path.parent.mkdir(parents=True, exist_ok=True)
    fail_path.write_text(json.dumps({
        "label": label,
        "urls_attempted": urls + mirrors,
        "expected_bytes": expected_bytes,
        "attempts": attempts,
        "note": "All fetch attempts failed; no data were substituted or fabricated.",
    }, indent=2))
    raise HardCheckFailure(f"{label}: could not obtain a {expected_bytes}-byte copy from any URL; see results/fetch_failed.json")


def parse_table(path: Path, expected_rows: int) -> dict[str, Any]:
    """Parse a FiveThirtyEight daily birth table with strict field validation."""
    raw_text = path.read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    reader = csv.reader(io.StringIO("\n".join(lines)))
    parsed = list(reader)
    if not parsed:
        raise HardCheckFailure(f"{path.name}: empty table")
    header = [c.strip() for c in parsed[0]]
    if header != EXPECTED_HEADER:
        raise HardCheckFailure(f"{path.name}: header mismatch {header!r} != {EXPECTED_HEADER!r}")
    rows: list[Row] = []
    bad_rows: list[dict[str, Any]] = []
    for lineno, fields in enumerate(parsed[1:], start=2):
        cells = [c.strip() for c in fields]
        if len(cells) != 5:
            bad_rows.append({"line": lineno, "fields": fields, "reason": f"expected 5 fields, got {len(cells)}"})
            continue
        try:
            y, m, d, dow, births = (int(c) for c in cells)
        except ValueError as exc:
            bad_rows.append({"line": lineno, "fields": fields, "reason": f"non-integer cell: {exc}"})
            continue
        if births < 0:
            bad_rows.append({"line": lineno, "fields": fields, "reason": "negative births"})
            continue
        if dow < 1 or dow > 7:
            bad_rows.append({"line": lineno, "fields": fields, "reason": f"day_of_week {dow} outside 1..7"})
            continue
        rows.append((y, m, d, dow, births))
    if bad_rows:
        raise HardCheckFailure(f"{path.name}: {len(bad_rows)} invalid rows, e.g. {bad_rows[:3]}")
    if len(rows) != expected_rows:
        raise HardCheckFailure(f"{path.name}: parsed {len(rows)} rows, expected {expected_rows}")
    dates = [(r[0], r[1], r[2]) for r in rows]
    if len(set(dates)) != len(dates):
        dups = [k for k, v in defaultdict(int, {d: dates.count(d) for d in set(dates)}).items() if v > 1]
        raise HardCheckFailure(f"{path.name}: duplicate dates found: {dups[:10]}")
    mismatches: list[dict[str, Any]] = []
    invalid_dates: list[dict[str, Any]] = []
    for r in rows:
        y, m, d, dow = r[0], r[1], r[2], r[3]
        try:
            cal_dow = dt.date(y, m, d).weekday() + 1  # Monday=1 .. Sunday=7
        except ValueError as exc:
            invalid_dates.append({"date": (y, m, d), "reason": str(exc)})
            continue
        if cal_dow != dow:
            mismatches.append({"date": f"{y:04d}-{m:02d}-{d:02d}", "day_of_week": dow, "calendar_day_of_week": cal_dow})
    if invalid_dates:
        raise HardCheckFailure(f"{path.name}: invalid calendar dates: {invalid_dates[:5]}")
    if mismatches:
        mismatch_path = RESULTS_DIR / "calendar_mismatches.json"
        mismatch_path.parent.mkdir(parents=True, exist_ok=True)
        mismatch_path.write_text(json.dumps(mismatches, indent=2))
        raise HardCheckFailure(f"{path.name}: {len(mismatches)} calendar mismatches; see results/calendar_mismatches.json (do not remap day_of_week)")
    return {
        "path": str(path.name),
        "header": header,
        "rows": rows,
        "row_count": len(rows),
        "duplicate_count": 0,
        "calendar_missing_or_invalid_dates": 0,
        "calendar_mismatch_count": 0,
        "births_min": min(r[4] for r in rows),
        "births_max": max(r[4] for r in rows),
        "date_min": f"{min(dates)[0]:04d}-{min(dates)[1]:02d}-{min(dates)[2]:02d}",
        "date_max": f"{max(dates)[0]:04d}-{max(dates)[1]:02d}-{max(dates)[2]:02d}",
        "first_row": list(rows[0]),
        "last_row": list(rows[-1]),
    }


def harmonize(cdc_rows: list[Row], ssa_rows: list[Row]) -> tuple[list[Row], dict[str, Any]]:
    """Build CDC 1994-1999 + SSA 2000-2014 (7,670 rows); CDC 2000-2003 never enters."""
    cdc_part = [r for r in cdc_rows if r[0] <= 1999]
    ssa_part = [r for r in ssa_rows if r[0] >= 2000]
    if len(cdc_part) != EXPECTED_HARMONIZED_CDC_ROWS:
        raise HardCheckFailure(f"CDC rows with year<=1999: {len(cdc_part)} != {EXPECTED_HARMONIZED_CDC_ROWS}")
    if len(ssa_part) != EXPECTED_HARMONIZED_SSA_ROWS:
        raise HardCheckFailure(f"SSA rows with year>=2000: {len(ssa_part)} != {EXPECTED_HARMONIZED_SSA_ROWS}")
    harm = cdc_part + ssa_part
    if len(harm) != EXPECTED_HARMONIZED_ROWS:
        raise HardCheckFailure(f"harmonized rows: {len(harm)} != {EXPECTED_HARMONIZED_ROWS}")
    if any(r[0] >= 2000 for r in cdc_part):
        raise HardCheckFailure("CDC 2000-2003 rows leaked into harmonized series")
    if len(set((r[0], r[1], r[2]) for r in harm)) != len(harm):
        raise HardCheckFailure("duplicate dates in harmonized series")
    years_present = sorted(set(r[0] for r in harm))
    if years_present != HARMONIZED_YEARS:
        raise HardCheckFailure(f"harmonized years {years_present} != 1994..2014")
    by_year: dict[int, list[Row]] = defaultdict(list)
    for r in harm:
        by_year[r[0]].append(r)
    year_meta: dict[str, Any] = {}
    for y in HARMONIZED_YEARS:
        rows_y = by_year[y]
        expected_days = 366 if calendar.isleap(y) else 365
        if len(rows_y) != expected_days:
            raise HardCheckFailure(f"harmonized year {y}: {len(rows_y)} dates != {expected_days}")
        ord_list = sorted(dt.date(y, r[1], r[2]).toordinal() for r in rows_y)
        if len(set(ord_list)) != len(ord_list):
            raise HardCheckFailure(f"harmonized year {y}: duplicate calendar dates")
        if ord_list[0] != dt.date(y, 1, 1).toordinal() or ord_list[-1] != dt.date(y, 12, 31).toordinal():
            raise HardCheckFailure(f"harmonized year {y}: date span does not start Jan 1 and end Dec 31")
        if any(ord_list[i + 1] - ord_list[i] != 1 for i in range(len(ord_list) - 1)):
            raise HardCheckFailure(f"harmonized year {y}: missing calendar date(s)")
        year_meta[str(y)] = {
            "rows": len(rows_y),
            "expected_days_in_year": expected_days,
            "leap_year": calendar.isleap(y),
            "starts": "Jan 1",
            "ends": "Dec 31",
            "contiguous": True,
        }
    logger.info(f"Harmonized series: {len(harm)} rows across {len(HARMONIZED_YEARS)} years 1994..2014")
    return harm, {
        "harmonized_rows": len(harm),
        "harmonized_cdc_rows_1994_1999": len(cdc_part),
        "harmonized_ssa_rows_2000_2014": len(ssa_part),
        "years": years_present,
        "year_counts": year_meta,
        "leap_years_366": LEAP_YEARS,
        "duplicate_count": 0,
        "overlap_cdc_rows_2000_2003_excluded": len([r for r in cdc_rows if 2000 <= r[0] <= 2003]),
    }


def group_rows_by_year(rows: list[Row]) -> dict[int, list[Row]]:
    by_year: dict[int, list[Row]] = defaultdict(list)
    for r in rows:
        by_year[r[0]].append(r)
    for y in by_year:
        by_year[y].sort(key=lambda r: (r[1], r[2]))
    return dict(by_year)


def dow_counts(rows: list[Row]) -> dict[int, int]:
    counts = {d: 0 for d in range(1, 8)}
    for r in rows:
        counts[r[3]] += 1
    return counts


def dow_stats(rows: list[Row], dow: int) -> dict[str, Any]:
    arr = np.array([r[4] for r in rows if r[3] == dow], dtype=np.float64)
    if arr.size == 0:
        raise HardCheckFailure(f"no dates for weekday {dow}")
    total = float(arr.sum())
    return {
        "dow": dow, "weekday": {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
                                5: "Friday", 6: "Saturday", 7: "Sunday"}[dow],
        "n_dates": int(arr.size), "total_births": total,
        "mean_births_per_date": float(arr.mean()),
        "sd_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "sd_ddof0": float(arr.std(ddof=0)),
    }


def group_stats(rows: list[Row], group_dows: list[int]) -> dict[str, Any]:
    arr = np.array([r[4] for r in rows if r[3] in group_dows], dtype=np.float64)
    if arr.size == 0:
        raise HardCheckFailure(f"no dates for group dows={group_dows}")
    total = float(arr.sum())
    return {
        "dows": list(group_dows), "n_dates": int(arr.size), "total_births": total,
        "mean_births_per_date": float(arr.mean()),
    }


def weekday_date_counts(rows_year: list[Row]) -> dict[str, Any]:
    counts = dow_counts(rows_year)
    return {
        "counts_by_dow": {str(d): int(c) for d, c in counts.items()},
        "counts_by_name": {d: int(c) for d, c in counts.items()},
        "n_weekdays": int(sum(counts[d] for d in range(1, 6))),
        "n_weekends": int(sum(counts[d] for d in range(6, 8))),
        "n_dates": int(sum(counts.values())),
    }


def yearly_stats(rows_by_year: dict[int, list[Row]]) -> list[dict[str, Any]]:
    """1994-2014 yearly weekday/weekend per-date means, gap, totals, SDs and SEs.

    ddof=1 sample SD is the plan's primary convention; ddof=0 population SD is
    also reported because the quoted reference SD/SE sanity targets (968.1,
    59.9, 586.0, 57.5, 83.0) match the ddof=0 convention.
    """
    out: list[dict[str, Any]] = []
    for y in HARMONIZED_YEARS:
        rows = rows_by_year[y]
        wk = np.array([r[4] for r in rows if r[3] <= 5], dtype=np.float64)
        we = np.array([r[4] for r in rows if r[3] >= 6], dtype=np.float64)
        n_wk, n_we = int(wk.size), int(we.size)
        W, E = float(wk.mean()), float(we.mean())
        G = 100.0 * (W - E) / W
        sd1_w, sd1_e = float(wk.std(ddof=1)), float(we.std(ddof=1))
        sd0_w, sd0_e = float(wk.std(ddof=0)), float(we.std(ddof=0))
        se1_w, se1_e = sd1_w / np.sqrt(n_wk), sd1_e / np.sqrt(n_we)
        se0_w, se0_e = sd0_w / np.sqrt(n_wk), sd0_e / np.sqrt(n_we)
        se1_diff = float(np.sqrt(se1_w ** 2 + se1_e ** 2))
        se0_diff = float(np.sqrt(se0_w ** 2 + se0_e ** 2))
        total = int(wk.sum() + we.sum())  # exact integer
        wd_total = int(wk.sum()); we_total = int(we.sum())
        out.append({
            "year": int(y),
            "n_dates": int(len(rows)),
            "n_weekdays": n_wk,
            "n_weekends": n_we,
            "weekday_mean_W": W,
            "weekend_mean_E": E,
            "gap_pct_G": G,
            "weekday_weekend_relative_rate_W_over_E": float(W / E),
            "total_births": total,
            "weekday_births_total": wd_total,
            "weekend_births_total": we_total,
            "weekday_daily_sd_ddof1": sd1_w,
            "weekend_daily_sd_ddof1": sd1_e,
            "weekday_se_ddof1": float(se1_w),
            "weekend_se_ddof1": float(se1_e),
            "se_of_weekday_weekend_difference_ddof1": se1_diff,
            "weekday_daily_sd_ddof0": sd0_w,
            "weekend_daily_sd_ddof0": sd0_e,
            "weekday_se_ddof0": float(se0_w),
            "weekend_se_ddof0": float(se0_e),
            "se_of_weekday_weekend_difference_ddof0": se0_diff,
        })
    return out


def gap_metrics_for_year(rows: list[Row]) -> dict[str, Any]:
    wk = [r[4] for r in rows if r[3] <= 5]
    we = [r[4] for r in rows if r[3] >= 6]
    W = float(np.mean(wk)); E = float(np.mean(we))
    return {"W": W, "E": E, "G": 100.0 * (W - E) / W, "n_weekdays": len(wk), "n_weekends": len(we)}


def overlap_calibration(cdc_rows: list[Row], ssa_rows: list[Row]) -> dict[str, Any]:
    """Calibrate CDC vs SSA on the 2000-2003 overlap only (never in harm)."""
    cdc_ov = [r for r in cdc_rows if 2000 <= r[0] <= 2003]
    ssa_ov = [r for r in ssa_rows if 2000 <= r[0] <= 2003]
    if len(cdc_ov) != EXPECTED_OVERLAP_ROWS or len(ssa_ov) != EXPECTED_OVERLAP_ROWS:
        raise HardCheckFailure(f"overlap rows CDC={len(cdc_ov)}, SSA={len(ssa_ov)} (expected {EXPECTED_OVERLAP_ROWS} each)")
    cdc_dates = {(r[0], r[1], r[2]) for r in cdc_ov}
    ssa_dates = {(r[0], r[1], r[2]) for r in ssa_ov}
    if cdc_dates != ssa_dates:
        raise HardCheckFailure("2000-2003 overlap date sets differ between CDC and SSA")
    per_year: list[dict[str, Any]] = []
    diffs: list[float] = []
    lo, hi = (0.16, 0.28)
    tol = 0.01
    for y in (2000, 2001, 2002, 2003):
        c_rows = sorted([r for r in cdc_ov if r[0] == y], key=lambda r: (r[1], r[2]))
        s_rows = sorted([r for r in ssa_ov if r[0] == y], key=lambda r: (r[1], r[2]))
        gc, gs = gap_metrics_for_year(c_rows), gap_metrics_for_year(s_rows)
        diff = gs["G"] - gc["G"]
        within = (lo - tol) <= diff <= (hi + tol)
        diffs.append(diff)
        per_year.append({
            "year": y, "cdc_rows": len(c_rows), "ssa_rows": len(s_rows),
            "cdc_W": gc["W"], "cdc_E": gc["E"], "cdc_G_pct": gc["G"],
            "ssa_W": gs["W"], "ssa_E": gs["E"], "ssa_G_pct": gs["G"],
            "gap_diff_ssa_minus_cdc_points": diff,
            "expected_window_pts": [lo, hi], "tolerance_pts": tol,
            "within_expected_range_with_tolerance": bool(within),
        })
    return {
        "overlap_rows_cdc": len(cdc_ov), "overlap_rows_ssa": len(ssa_ov),
        "overlap_dates_equal": True, "overlap_dates_count": len(cdc_dates),
        "rows": per_year,
        "gap_diff_points_ssa_minus_cdc": diffs,
        "expected_window_pts": [lo, hi],
        "tolerance_pts": tol,
        "all_within_window_with_tolerance": bool(all(p["within_expected_range_with_tolerance"] for p in per_year)),
        "range_observed_pts": [float(min(diffs)), float(max(diffs))],
        "note": "Calibration only; CDC rows for 2000-2003 never enter the harmonized analysis series.",
    }


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:  # weekday 0=Monday
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    last = dt.date(year, month, calendar.monthrange(year, month)[1])
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def holiday_dates_from_rules(year: int) -> dict[str, tuple[int, int, int]]:
    """Independent rule-based reconstruction of the hard-coded holiday list."""
    dates: dict[str, tuple[int, int, int]] = {
        "New Year's Day": (year, 1, 1),
        "Martin Luther King Jr. Day": (year, _nth_weekday(year, 1, 0, 3).month, _nth_weekday(year, 1, 0, 3).day),
        "Washington's Birthday": (year, _nth_weekday(year, 2, 0, 3).month, _nth_weekday(year, 2, 0, 3).day),
        "Memorial Day": (year, _last_weekday(year, 5, 0).month, _last_weekday(year, 5, 0).day),
        "Independence Day": (year, 7, 4),
        "Labor Day": (year, _nth_weekday(year, 9, 0, 1).month, _nth_weekday(year, 9, 0, 1).day),
        "Columbus Day": (year, _nth_weekday(year, 10, 0, 2).month, _nth_weekday(year, 10, 0, 2).day),
        "Veterans Day": (year, 11, 11),
        "Thanksgiving": (year, _nth_weekday(year, 11, 3, 4).month, _nth_weekday(year, 11, 3, 4).day),
        "Christmas Day": (year, 12, 25),
    }
    ind = dt.date(year, 7, 4)
    if ind.weekday() == 6:  # Sunday -> Monday observed
        dates["Independence Day observed Monday"] = (year, 7, 5)
    vet = dt.date(year, 11, 11)
    if vet.weekday() == 6:
        dates["Veterans Day observed Monday"] = (year, 11, 12)
    return dates


def holiday_descriptor(rows_by_year: dict[int, list[Row]]) -> dict[str, Any]:
    """Descriptive US-federal-holiday-excluded sensitivity table (not verdict-driving)."""
    years = [2010, 2014]
    out: dict[str, Any] = {
        "role": "descriptive_only_not_verdict_driving",
        "primary_verdict_rule_remains_on_all_calendar_dates": True,
        "rule_text": HOLIDAY_RULES,
        "observed_rule_note": (
            "Hard-coded dates include the actual holiday date plus a Monday substitute only when "
            "the holiday falls on Sunday (Independence Day 2010-07-04 Sunday -> 2010-07-05 Monday). "
            "Saturday holidays stay on the actual date (Christmas Day 2010-12-25 Saturday; no Friday substitute)."
        ),
        "hard_coded_hardcode_rule_consistency": {},
        "per_year": {},
        "weekday_changes_2010_2014": {},
        "group_changes_2010_2014": {},
        "gap_excluded": {},
        "descriptive_rule_consistency": {},
    }
    excluded_rows: dict[int, list[Row]] = {}
    for y in years:
        hard = HARD_CODED_HOLIDAYS[y]
        hard_dates = {(a, b, c) for _, (a, b, c) in hard}
        rule_dates = holiday_dates_from_rules(y)
        rule_set = set(rule_dates.values())
        hard_match_rule = hard_dates == rule_set
        if not hard_match_rule:
            raise HardCheckFailure(f"{y}: hard-coded holiday dates differ from rule reconstruction: {sorted(hard_dates ^ rule_set)}")
        if len(hard_dates) != len(hard):
            raise HardCheckFailure(f"{y}: duplicate holiday dates in hard-coded list")
        entries = []
        counts_by_dow = {d: 0 for d in range(1, 8)}
        for label, (a, b, c) in hard:
            d = dt.date(a, b, c)
            dow = d.weekday() + 1
            counts_by_dow[dow] += 1
            entries.append({
                "label": label, "date": f"{a:04d}-{b:02d}-{c:02d}", "date_tuple": [a, b, c],
                "day_of_week": dow, "weekday_name": {1: "Monday", 2: "Tuesday", 3: "Wednesday",
                                                     4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}[dow],
            })
        entries.sort(key=lambda e: e["date_tuple"])
        n_weekday_h = sum(counts_by_dow[d] for d in range(1, 6))
        n_weekend_h = sum(counts_by_dow[d] for d in range(6, 8))
        rows_excl = [r for r in rows_by_year[y] if (r[0], r[1], r[2]) not in hard_dates]
        excluded_rows[y] = rows_excl
        counts_excl = dow_counts(rows_excl)
        out["hard_coded_hardcode_rule_consistency"][str(y)] = bool(hard_match_rule)
        out["per_year"][str(y)] = {
            "holiday_entries": entries,
            "holiday_total": len(hard_dates),
            "holiday_counts_by_dow": {str(d): int(c) for d, c in counts_by_dow.items()},
            "holiday_n_weekdays": int(n_weekday_h),
            "holiday_n_weekends": int(n_weekend_h),
            "rows_after_exclusion": len(rows_excl),
            "date_counts_after_exclusion_by_dow": {str(d): int(c) for d, c in counts_excl.items()},
        }

    # weekday means and percent changes excluding holidays
    means: dict[int, dict[int, dict[str, Any]]] = {}
    for y in years:
        means[y] = {d: dow_stats(excluded_rows[y], d) for d in range(1, 8)}
    weekday_changes = {}
    for d in range(1, 8):
        m10 = means[2010][d]["mean_births_per_date"]; m14 = means[2014][d]["mean_births_per_date"]
        p = 100.0 * (m14 - m10) / m10
        weekday_changes[str(d)] = {
            "dow": d, "weekday": dow_stats(excluded_rows[2014], d)["weekday"],
            "n_dates_2010_excl": means[2010][d]["n_dates"], "n_dates_2014_excl": means[2014][d]["n_dates"],
            "mean_2010_excl": m10, "mean_2014_excl": m14,
            "pct_change_excl": float(p),
        }
    group_changes = {}
    for g, ds in {
        "TTh": [2, 3, 4], "WTh": [3, 4], "weekend": [6, 7], "MonFri": [1, 5], "weekday": [1, 2, 3, 4, 5],
    }.items():
        a = group_stats(excluded_rows[2010], ds)
        b = group_stats(excluded_rows[2014], ds)
        group_changes[g] = {
            "dows": ds,
            "n_dates_2010_excl": a["n_dates"], "n_dates_2014_excl": b["n_dates"],
            "mean_2010_excl": a["mean_births_per_date"], "mean_2014_excl": b["mean_births_per_date"],
            "pct_change_excl": float(100.0 * (b["mean_births_per_date"] - a["mean_births_per_date"]) / a["mean_births_per_date"]),
        }
    out["weekday_changes_2010_2014"] = weekday_changes
    out["group_changes_2010_2014"] = group_changes
    W10e = group_stats(excluded_rows[2010], [1, 2, 3, 4, 5])["mean_births_per_date"]
    E10e = group_stats(excluded_rows[2010], [6, 7])["mean_births_per_date"]
    W14e = group_stats(excluded_rows[2014], [1, 2, 3, 4, 5])["mean_births_per_date"]
    E14e = group_stats(excluded_rows[2014], [6, 7])["mean_births_per_date"]
    G10e = 100.0 * (W10e - E10e) / W10e
    G14e = 100.0 * (W14e - E14e) / W14e
    out["gap_excluded"] = {
        "W_2010_excl": W10e, "E_2010_excl": E10e, "G_2010_excl": float(G10e),
        "W_2014_excl": W14e, "E_2014_excl": E14e, "G_2014_excl": float(G14e),
        "gap_fall_excl_points": float(G10e - G14e),
        "shared_protocol_quote_gap_fall_3_02_note": (
            "Not asserted: the shared-protocol quote of 3.02 pts belongs to another holiday convention; "
            "this descriptive table uses actual dates plus Sunday->Monday substitutes and yields the recorded value."
        ),
    }
    # Descriptive consistency of holiday-excluded weekday point changes with the fixed
    # weekday-specific shape bands; never used to change the primary verdict.
    p = {d: weekday_changes[str(d)]["pct_change_excl"] for d in range(1, 8)}
    cons = {
        "Tue_Wed_Thu_each_le_minus2": bool(p[2] <= -2.0 and p[3] <= -2.0 and p[4] <= -2.0),
        "Sat_Sun_each_ge_plus2": bool(p[6] >= 2.0 and p[7] >= 2.0),
        "Mon_Fri_abs_le_0_5": bool(abs(p[1]) <= 0.5 and abs(p[5]) <= 0.5),
    }
    cons["shape_expected_excluded_descriptive"] = bool(all(cons.values()))
    out["descriptive_rule_consistency"] = cons
    return out


def compute_totals_and_volume(rows_by_year: dict[int, list[Row]]) -> dict[str, Any]:
    """2010 vs 2014 weekday/weekend birth-volume decomposition."""
    t10 = sum(r[4] for r in rows_by_year[2010])
    t14 = sum(r[4] for r in rows_by_year[2014])
    wd10 = sum(r[4] for r in rows_by_year[2010] if r[3] <= 5)
    wd14 = sum(r[4] for r in rows_by_year[2014] if r[3] <= 5)
    we10 = sum(r[4] for r in rows_by_year[2010] if r[3] >= 6)
    we14 = sum(r[4] for r in rows_by_year[2014] if r[3] >= 6)
    return {
        "total_2010": int(t10), "total_2014": int(t14),
        "total_change_pct": float(100.0 * (t14 - t10) / t10),
        "weekday_births_2010": int(wd10), "weekday_births_2014": int(wd14),
        "weekend_births_2010": int(we10), "weekend_births_2014": int(we14),
        "weekday_volume_change_pct": float(100.0 * (wd14 - wd10) / wd10),
        "weekend_volume_change_pct": float(100.0 * (we14 - we10) / we10),
        "weekday_contribution_to_total_change_pts": float(100.0 * (wd14 - wd10) / t10),
        "weekend_contribution_to_total_change_pts": float(100.0 * (we14 - we10) / t10),
        "weekday_share_2010_pct": float(100.0 * wd10 / t10),
        "weekend_share_2010_pct": float(100.0 * we10 / t10),
        "weekday_share_2014_pct": float(100.0 * wd14 / t14),
        "weekend_share_2014_pct": float(100.0 * we14 / t14),
    }


def compute_contrast_1994_2010(rows_by_year: dict[int, list[Row]]) -> dict[str, Any]:
    """Descriptive 1994->2010 weekday percent-change contrast (not verdict-driving)."""
    out: dict[str, Any] = {}
    for d in range(1, 8):
        a = dow_stats(rows_by_year[1994], d)
        b = dow_stats(rows_by_year[2010], d)
        out[str(d)] = {
            "dow": d, "weekday": b["weekday"],
            "n_dates_1994": a["n_dates"], "n_dates_2010": b["n_dates"],
            "mean_1994": a["mean_births_per_date"], "mean_2010": b["mean_births_per_date"],
            "pct_change_1994_to_2010": float(100.0 * (b["mean_births_per_date"] - a["mean_births_per_date"]) / a["mean_births_per_date"]),
        }
    gm94 = gap_metrics_for_year(rows_by_year[1994])
    gm10 = gap_metrics_for_year(rows_by_year[2010])
    out["gap"] = {
        "G_1994_pct": gm94["G"], "G_2010_pct": gm10["G"],
        "gap_rise_1994_to_2010_points": float(gm10["G"] - gm94["G"]),
    }
    return out
