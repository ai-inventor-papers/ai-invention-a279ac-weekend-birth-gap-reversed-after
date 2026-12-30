#!/usr/bin/env python3
"""Weekday-specific vs uniform weekday birth decline, 2009 -> 2014.

Executes the artifact plan ``gen_plan_experiment_3_idx3`` for the piece
"Did weekday births fall evenly after 2009?" using only the two public
FiveThirtyEight daily U.S. birth tables (CDC/NCHS 1994-2003 and SSA
2000-2014).  CPU-only; numpy + pandas + loguru; matplotlib only for the
optional figure which is rendered separately through the aii-fig-gen
chart generator.

The script is deterministic: every RNG is ``np.random.default_rng`` with a
fixed seed, the draw order is fixed by the shared protocol, and no
seed-hunting is performed.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Stay within the 2-vCPU cgroup: BLAS threads must be set before numpy import.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
from loguru import logger   # noqa: E402

# Workspace root: this file lives in <workspace>/src/run_weekday_specific.py
WORKDIR = Path(__file__).resolve().parent.parent


def display_path(path: Path) -> str:
    """Return a workspace-relative POSIX path when possible (never an absolute server path)."""
    try:
        resolved = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
        rel = resolved.relative_to(WORKDIR.resolve())
        return rel.as_posix()
    except (OSError, ValueError):
        return path.name if path.name else str(path)


def sanitize_text(text: str) -> str:
    """Replace absolute workspace/skill paths in subprocess or log text with relative/placeholder paths."""
    if not text:
        return text
    ws = str(WORKDIR.resolve())
    out = text.replace(ws + os.sep, "").replace(ws, ".")
    skill_raw = os.environ.get("AII_FIG_SKILL_DIR", "").strip()
    if skill_raw:
        try:
            skill_abs = str(Path(skill_raw).resolve())
        except OSError:
            skill_abs = skill_raw
        out = out.replace(skill_abs, "<AII_FIG_SKILL_DIR>")
    return out


def _log_filter(record: dict[str, Any]) -> bool:
    """Sanitize every loguru message before it reaches stdout or logs/run.log."""
    record["message"] = sanitize_text(str(record["message"]))
    return True

# ---------------------------------------------------------------------------
# Fixed constants from the direction / shared protocol (never altered)
# ---------------------------------------------------------------------------
DOW_NAMES: dict[int, str] = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday",
}
DOW_ABBR: dict[int, str] = {
    1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun",
}
DAY_LIST = [1, 2, 3, 4, 5, 6, 7]
GROUPS: dict[str, list[int]] = {
    "TTh": [2, 3, 4],          # Tuesday-Thursday
    "MonFri": [1, 5],          # Monday and Friday
    "weekend": [6, 7],
    "weekday": [1, 2, 3, 4, 5],
}
GROUP_ORDER = ["TTh", "MonFri", "weekend", "weekday"]
GROUP_MEMBER_LABELS = {
    "TTh": "Tue,Wed,Thu",
    "MonFri": "Mon,Fri",
    "weekend": "Sat,Sun",
    "weekday": "Mon-Fri",
}
# Zero-based indices into the 7-column dow arrays.
GROUP_IDX = {g: [d - 1 for d in ds] for g, ds in GROUPS.items()}

B_DEFAULT = 2000
SEED_DEFAULT = 12345
ALT_SEED = 12346
PLACEBO_SEEDS = [101, 202, 303, 404, 505]
PCT_LOW = 2.5
PCT_HIGH = 97.5
THRESHOLD = -1.0

EXPECTED_COLS = ["year", "month", "date_of_month", "day_of_week", "births"]

CDC_FILE = "US_births_1994-2003_CDC_NCHS.csv"
SSA_FILE = "US_births_2000-2014_SSA.csv"
CDC_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_1994-2003_CDC_NCHS.csv"
SSA_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv"
CDC_MIRROR = "https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/US_births_1994-2003_CDC_NCHS.csv"
SSA_MIRROR = "https://cdn.jsdelivr.net/gh/fivethirtyeight/data@master/births/US_births_2000-2014_SSA.csv"
CDC_BYTES = 64494
SSA_BYTES = 96748
CDC_SHA256 = "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011"
SSA_SHA256 = "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910"

# Sample years frozen for this piece (SSA rows, both non-leap).
PIECE_YEARS = (2009, 2014)
N_BY_DOW_2009 = np.array([52, 52, 52, 53, 52, 52, 52], dtype=np.int64)
N_BY_DOW_2014 = np.array([52, 52, 53, 52, 52, 52, 52], dtype=np.int64)
EXPECTED_TOTAL_2009 = 4190991
EXPECTED_TOTAL_2014 = 4010532
EXPECTED_WEEKDAY_TOTAL_2009 = 3370169
EXPECTED_WEEKEND_TOTAL_2009 = 820822
EXPECTED_WEEKDAY_TOTAL_2014 = 3191016
EXPECTED_WEEKEND_TOTAL_2014 = 819516

# Sanity anchors from the direction and dependency artifacts (rounded values).
EXPECTED_P_D = {1: -3.143, 2: -6.153, 3: -7.664, 4: -5.906,
                5: -3.441, 6: -0.494, 7: 0.222}
EXPECTED_E_D = {1: 1.16, 2: -1.85, 3: -3.36, 4: -1.60,
                5: 0.86, 6: 3.81, 7: 4.53}
EXPECTED_P_GROUP = {"TTh": -6.569, "MonFri": -3.294,
                    "weekend": -0.159, "weekday": -5.316}
EXPECTED_D = -3.276                 # raw; rounded -3.28
EXPECTED_D_ROUNDED = -3.28
EXPECTED_P_TOTAL = -4.3059          # rounded -4.31
EXPECTED_P_TOTAL_ROUNDED = "-4.31"
EXPECTED_K = 0.95694
# Unrounded dependency references for W, E, G, delta.
REF_W2009 = 12912.5249042146
REF_E2009 = 7892.5192307692
REF_W2014 = 12226.1149425287
REF_E2014 = 7879.9615384615
REF_G2009 = 38.8770260711
REF_G2014 = 35.5481150349
REF_DELTA = -3.3289110362
REF_G2010 = 38.8810053179
REF_W2010 = 12496.7
REF_E2010 = 7637.9
REF_TOTAL_2010 = 4055975
REF_GAP_TIE_2009_2010 = 0.0039792468
REF_C_E = 0.097
REF_C_W = -3.432
REF_INTERACTION = 0.0055
REF_SHARE_E = -0.0292
REF_SHARE_W = 1.031
REF_RECOVERY = 1.0016
# Dependency reference: 2010-anchor weekday percent changes (2010 -> 2014).
REF_P_D_2010_2014 = {1: 0.438, 2: -2.373, 3: -4.688, 4: -3.854,
                     5: -0.104, 6: 3.355, 7: 2.961}
REF_P_TTH_2010 = -3.638
REF_P_MONFRI_2010 = 0.152
REF_P_WEEKEND_2010 = 3.170
REF_P_WEEKDAY_2010 = -2.165
REF_D_2010 = -3.790
# Long-run context from the dependency annual series.
REF_G1994 = 26.632
REF_GAP_NET_1994_2014 = 8.92   # 35.548 - 26.632 = 8.916; dependency reports 8.92

# Verdict rule text verbatim from the direction.
RULE_TEXT = (
    "weekday_specific_fall if D is at most -1.0 point with its 95% interval "
    "below zero at both day-level and seven-day-block strata; "
    "uniform_weekday_fall if the D interval includes zero; cannot_tell if "
    "the D interval excludes zero but D is above -1.0 point, or the strata "
    "disagree."
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

class ContractError(RuntimeError):
    """A hard protocol contract failed; the run must stop."""


def fmt(value: float | int | None, nd: int = 2, signed: bool = False) -> str:
    """Format a number for display without changing the stored raw value."""
    if value is None:
        return ""
    v = float(value)
    if not math.isfinite(v):
        return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    if signed and v > 0:
        s = f"+{v:.{nd}f}"
    elif signed:
        s = f"{v:.{nd}f}"
    else:
        s = f"{v:.{nd}f}"
    # Normalise negative zero display (e.g. "-0.00" -> "0.00").
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def raw_display(value: float | int | None, nd: int = 2, signed: bool = False) -> dict[str, Any]:
    """Return raw float plus its rounded display string (raw stays unrounded)."""
    if value is None:
        return {"raw": None, "display": ""}
    v = float(value)
    return {"raw": v, "display": fmt(v, nd, signed=signed)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_hash_order(seed: int, ids: list[str]) -> list[str]:
    """Deterministic processing order: ascending SHA-256('<seed>:<item id>')."""
    return sorted(ids, key=lambda item: sha256_text(f"{seed}:{item}"))


def fold_of(seed: int, item_id: str, k: int = 1) -> int:
    """fold = int(SHA-256('<seed>:<item id>'), 16) modulo k (k=1 -> 0)."""
    return int(sha256_text(f"{seed}:{item_id}"), 16) % k


def date_key(year: int, month: int, day: int) -> tuple[int, int, int]:
    return (int(year), int(month), int(day))


# ---------------------------------------------------------------------------
# Check recorder: every PASS/WARN/SKIP/FAIL row with value and limit
# ---------------------------------------------------------------------------

class CheckRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.counts = {"PASS": 0, "WARN": 0, "SKIP": 0, "FAIL": 0}

    def add(self, cid: str, stage: str, name: str,
            status: str, value: Any, limit: Any,
            note: str = "", hard: bool = False) -> str:
        status = status.upper()
        if status not in self.counts:
            raise ValueError(f"bad check status {status!r}")
        rec = {
            "id": cid,
            "stage": stage,
            "name": name,
            "status": status,
            "value": value if isinstance(value, (int, float)) else str(value),
            "limit": limit if isinstance(limit, (int, float)) else str(limit),
            "note": note,
        }
        self.records.append(rec)
        self.counts[status] += 1
        logger.info(
            f"CHECK [{status}] {cid}: {name} | value={rec['value']} | "
            f"limit={rec['limit']}" + (f" | {note}" if note else "")
        )
        if status == "FAIL" and hard:
            raise ContractError(
                f"hard contract failed: {cid} ({name}); value={rec['value']} "
                f"limit={rec['limit']} note={note}"
            )
        return status

    def verdict(self, cid: str, stage: str, name: str, ok: bool, value: Any,
                limit: Any, note: str = "", hard: bool = False,
                warn_status: str = "FAIL") -> str:
        """Convenience: PASS when ok else `warn_status` (WARN or FAIL)."""
        status = "PASS" if ok else warn_status
        return self.add(cid, stage, name, status, value, limit, note=note, hard=hard)

    def one_line(self, rec: dict[str, Any]) -> str:
        s = f"{rec['status']} | {rec['id']} ({rec['name']}): value={rec['value']}, limit={rec['limit']}"
        if rec.get("note"):
            s += f" [{rec['note']}]"
        return s

    def one_lines(self) -> list[str]:
        return [self.one_line(r) for r in self.records]

    def summary_counts(self) -> dict[str, int]:
        return dict(self.counts)

    def payload(self) -> dict[str, Any]:
        return {
            "summary": {
                "total": len(self.records),
                **self.counts,
            },
            "checks": self.records,
        }


# ---------------------------------------------------------------------------
# Stage 1: provenance, staged copy or download fallback, hash verification
# ---------------------------------------------------------------------------

def download_with_fallback(urls: list[str], dest: Path, timeout: int = 60) -> str:
    """Try each URL in order; write the first successful payload; return URL."""
    import urllib.request
    errors: list[str] = []
    for url in urls:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "aii-artifact-executor/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                errors.append(f"{url}: empty body")
                continue
            dest.write_bytes(data)
            return url
        except Exception as exc:  # network / HTTP errors
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("all download routes failed: " + " | ".join(errors))


def prepare_raw_files(data_dir: Path, recorder: CheckRecorder) -> dict[str, Any]:
    """Locate staged copies first; fall back to downloads with hash checks."""
    data_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "key": "cdc",
            "filename": CDC_FILE,
            "bytes_expected": CDC_BYTES,
            "sha256_expected": CDC_SHA256,
            "source_url": CDC_URL,
            "mirror_url": CDC_MIRROR,
            "label": "CDC_NCHS",
        },
        {
            "key": "ssa",
            "filename": SSA_FILE,
            "bytes_expected": SSA_BYTES,
            "sha256_expected": SSA_SHA256,
            "source_url": SSA_URL,
            "mirror_url": SSA_MIRROR,
            "label": "SSA",
        },
    ]
    records: list[dict[str, Any]] = []
    for spec in specs:
        dest = data_dir / spec["filename"]
        route = "staged_dependency_copy"
        url_used = spec["source_url"]
        if dest.exists() and dest.stat().st_size > 0:
            route = "staged_dependency_copy"
            staged_note = (
                "identical staged copies were present in dependency artifacts "
                "art_uKqdHV77qYfV and art_QX61q6tPYJST under data/"
            )
        else:
            try:
                url_used = download_with_fallback(
                    [spec["source_url"], spec["mirror_url"]], dest, timeout=60
                )
                route = "download"
                staged_note = f"downloaded from {url_used}"
            except RuntimeError as exc:
                recorder.add(
                    f"raw_{spec['key']}_available", "stage1_provenance",
                    f"{spec['key']} raw table available",
                    "FAIL", str(exc), "staged copy or download succeeds",
                    hard=True,
                )
                raise
        bytes_actual = dest.stat().st_size
        sha_actual = sha256_file(dest)
        bytes_ok = bytes_actual == spec["bytes_expected"]
        sha_ok = sha_actual == spec["sha256_expected"]
        recorder.verdict(
            f"raw_{spec['key']}_bytes", "stage1_provenance",
            f"{spec['key']} raw file bytes", bytes_ok, f"{bytes_actual}",
            f"=={spec['bytes_expected']}", note=staged_note, hard=True,
        )
        # Hash mismatch but matching rows/cols is an anomaly, not a hard stop yet.
        recorder.verdict(
            f"raw_{spec['key']}_sha256", "stage1_provenance",
            f"{spec['key']} raw file sha256", sha_ok, sha_actual,
            f"=={spec['sha256_expected']}", note=staged_note,
            warn_status="WARN",
        )
        recorder.add(
            f"raw_{spec['key']}_route", "stage1_provenance",
            f"{spec['key']} provenance route", "PASS", route, "staged copy or verified download",
            note=f"canonical source {spec['source_url']}",
        )
        records.append({
            "key": spec["key"],
            "filename": spec["filename"],
            "relative_path": f"data/{spec['filename']}",
            "label": spec["label"],
            "route": route,
            "url_used": url_used if route == "download" else None,
            "canonical_source_url": spec["source_url"],
            "mirror_url": spec["mirror_url"],
            "bytes": bytes_actual,
            "bytes_expected": spec["bytes_expected"],
            "bytes_match": bytes_ok,
            "sha256": sha_actual,
            "sha256_expected": spec["sha256_expected"],
            "sha256_match": sha_ok,
            "note": staged_note,
        })
    return {
        "files": records,
        "canonical_sources": {"cdc": CDC_URL, "ssa": SSA_URL},
        "routes": ["staged_dependency_copy", "download(urllib, timeout=60, raw.githubusercontent then jsDelivr mirror)"],
    }


# ---------------------------------------------------------------------------
# Stage 2a: raw-table contract checks (columns, rows, calendar, coverage)
# ---------------------------------------------------------------------------

def _calendar_dates_between(start_date: dt.date, end_date: dt.date) -> list[dt.date]:
    out: list[dt.date] = []
    d = start_date
    while d <= end_date:
        out.append(d)
        d += dt.timedelta(days=1)
    return out


def load_raw_table(path: Path, key: str, label: str,
                   expected_rows: int, start_year: int, end_year: int,
                   recorder: CheckRecorder) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one raw CSV and run the contract checks; stop on hard failures."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        recorder.add(f"raw_{key}_readable", "stage2_raw_contract",
                     f"{key} raw CSV readable", "FAIL", f"{type(exc).__name__}: {exc}",
                     "pandas.read_csv succeeds", hard=True)
        raise

    cols_ok = list(df.columns) == EXPECTED_COLS
    recorder.verdict(
        f"raw_{key}_columns", "stage2_raw_contract",
        f"{key} raw CSV columns exact", cols_ok, str(list(df.columns)),
        str(EXPECTED_COLS), hard=True,
    )

    n_rows = int(len(df))
    rows_ok = n_rows == expected_rows
    recorder.verdict(
        f"raw_{key}_rows", "stage2_raw_contract",
        f"{key} raw CSV data rows", rows_ok, f"{n_rows}", f"=={expected_rows}",
        hard=True,
    )
    if not cols_ok:
        raise ContractError(f"{key} raw CSV columns differ: {list(df.columns)}")

    # Convert numeric columns defensively (only after columns verified).
    for c in ["year", "month", "date_of_month", "day_of_week", "births"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    int_dtype_ok = all(np.issubdtype(df[c].dtype, np.integer)
                       for c in ["year", "month", "date_of_month", "day_of_week", "births"])
    births_nonneg = bool((df["births"] >= 0).all()) if len(df) else False
    months_ok = bool(df["month"].between(1, 12).all()) if len(df) else False
    dow_range_ok = bool(df["day_of_week"].between(1, 7).all()) if len(df) else False
    recorder.verdict(
        f"raw_{key}_births_nonnegative_int", "stage2_raw_contract",
        f"{key} births non-negative integers", bool(int_dtype_ok and births_nonneg and months_ok and dow_range_ok),
        f"int_dtype_ok={int_dtype_ok} births_nonneg={births_nonneg} months_ok={months_ok} dow_range_ok={dow_range_ok}",
        "integers; births>=0; month 1..12; dow 1..7", hard=True,
    )

    # Row-by-row calendar check: day_of_week == datetime weekday + 1 (Monday=1).
    dates: list[dt.date] = []
    mismatches: list[tuple[int, int, int, int, int]] = []
    invalid_dates = 0
    for rec in df.itertuples(index=False):
        y, m, dd = int(rec.year), int(rec.month), int(rec.date_of_month)
        try:
            d = dt.date(y, m, dd)
        except ValueError:
            invalid_dates += 1
            dates.append(None)  # placeholder; coverage check will fail loudly
            continue
        dow_calc = d.weekday() + 1  # Monday=0 in datetime -> +1 -> 1..7
        dow_raw = int(rec.day_of_week)
        if dow_raw != dow_calc:
            mismatches.append((y, m, dd, dow_raw, dow_calc))
        dates.append(d)

    recorder.verdict(
        f"raw_{key}_invalid_dates", "stage2_raw_contract",
        f"{key} invalid calendar dates", invalid_dates == 0, f"{invalid_dates}",
        "==0", hard=True,
    )
    recorder.verdict(
        f"raw_{key}_calendar_mismatches", "stage2_raw_contract",
        f"{key} day_of_week vs calendar mismatch count", len(mismatches) == 0,
        f"{len(mismatches)}", "==0",
        note="day_of_week 1=Monday verified against datetime.date.weekday()+1",
        hard=True,
    )
    if mismatches:
        # Fallback plan: replace mismatched rows with calendar dow; if the column
        # is systematically shifted for every row, stop and diagnose.
        offsets = {(raw - calc) % 7 for (_, _, _, raw, calc) in mismatches}
        if len(mismatches) == len(df) and len(offsets) == 1:
            recorder.add(
                f"raw_{key}_systematic_shift", "stage2_raw_contract",
                f"{key} day_of_week systematic shift", "FAIL",
                f"all {len(df)} rows share one offset", "no systematic column shift allowed",
                note="refusing to silently reinterpret shifted weekday labels", hard=True,
            )
            raise ContractError(f"{key} day_of_week column appears shifted for all rows")
        recorder.add(
            f"raw_{key}_mismatch_fallback", "stage2_raw_contract",
            f"{key} mismatched weekday labels replaced by calendar", "WARN",
            f"{len(mismatches)} rows", "protocol deviation logged",
            note="dow recomputed from calendar for mismatched rows only",
        )
        df["day_of_week"] = [d.weekday() + 1 if d is not None else int(dow)
                             for d, dow in zip(dates, df["day_of_week"])]

    # Duplicate date triples.
    dup_key_count = int(df.duplicated(subset=["year", "month", "date_of_month"]).sum())
    recorder.verdict(
        f"raw_{key}_duplicate_dates", "stage2_raw_contract",
        f"{key} duplicate date triples", dup_key_count == 0, f"{dup_key_count}",
        "==0", hard=True,
    )

    # Complete calendar coverage per year for the file's year range.
    actual_keys = {(int(y), int(m), int(dd))
                   for y, m, dd in zip(df["year"], df["month"], df["date_of_month"])}
    expected_keys = set()
    year_counts: dict[int, int] = {}
    missing_by_year: dict[int, int] = {}
    per_year_ok = True
    for y in range(start_year, end_year + 1):
        cal_days = [d for d in _calendar_dates_between(dt.date(y, 1, 1), dt.date(y, 12, 31))]
        year_counts[y] = len(cal_days)
        want = {(y, d.month, d.day) for d in cal_days}
        got = {k for k in actual_keys if k[0] == y}
        missing = len(want - got)
        extra = len(got - want)
        missing_by_year[y] = missing + extra
        if missing or extra:
            per_year_ok = False
        expected_keys |= want
    extra_total = len(actual_keys - expected_keys)
    coverage_ok = per_year_ok and extra_total == 0 and len(actual_keys) == len(expected_keys)
    recorder.verdict(
        f"raw_{key}_year_coverage", "stage2_raw_contract",
        f"{key} calendar coverage by year", coverage_ok,
        f"per_year_dates={year_counts}, mismatched_dates={missing_by_year}, extra={extra_total}",
        f"every calendar date {start_year}-01-01..{end_year}-12-31 once", hard=True,
    )

    df["date"] = dates
    df["source"] = label
    summary = {
        "label": label,
        "rows": n_rows,
        "years": [int(df["year"].min()), int(df["year"].max())],
        "year_date_counts": year_counts,
        "calendar_mismatches": len(mismatches),
        "invalid_dates": invalid_dates,
        "duplicate_dates": dup_key_count,
        "births_total": int(df["births"].sum()),
    }
    return df, summary


# ---------------------------------------------------------------------------
# Stage 2b: harmonization (CDC 1994-1999 + SSA 2000-2014), overlap calibration
# ---------------------------------------------------------------------------

def harmonize_and_validate(cdc_df: pd.DataFrame, ssa_df: pd.DataFrame,
                           recorder: CheckRecorder) -> dict[str, Any]:
    """Build the harmonized series and run the protocol contract checks."""
    cdc_part = cdc_df[cdc_df["year"] <= 1999].copy()
    ssa_part = ssa_df[ssa_df["year"] >= 2000].copy()

    recorder.verdict(
        "harmonized_cdc_part_rows", "stage2_raw_contract",
        "CDC rows used in harmonized series (1994-1999)", len(cdc_part) == 2191,
        f"{len(cdc_part)}", "==2191", hard=True,
    )
    recorder.verdict(
        "harmonized_ssa_part_rows", "stage2_raw_contract",
        "SSA rows used in harmonized series (2000-2014)", len(ssa_part) == 5479,
        f"{len(ssa_part)}", "==5479", hard=True,
    )

    harm = pd.concat([cdc_part, ssa_part], ignore_index=True)
    harm = harm.sort_values("date", kind="mergesort").reset_index(drop=True)
    n = len(harm)

    recorder.verdict(
        "harmonized_rows", "stage2_raw_contract",
        "harmonized series row count", n == 7670, f"{n}", "==7670", hard=True,
    )
    unique_dates = len(set(harm["date"]))
    recorder.verdict(
        "harmonized_unique_dates", "stage2_raw_contract",
        "harmonized series unique dates", unique_dates == n, f"{unique_dates}",
        f"=={n}", hard=True,
    )
    min_date = min(harm["date"])
    max_date = max(harm["date"])
    recorder.verdict(
        "harmonized_date_min", "stage2_raw_contract",
        "harmonized series date minimum", str(min_date) == "1994-01-01",
        str(min_date), "1994-01-01", hard=True,
    )
    recorder.verdict(
        "harmonized_date_max", "stage2_raw_contract",
        "harmonized series date maximum", str(max_date) == "2014-12-31",
        str(max_date), "2014-12-31", hard=True,
    )

    expected_all = set(_calendar_dates_between(dt.date(1994, 1, 1), dt.date(2014, 12, 31)))
    actual_all = set(harm["date"])
    missing = len(expected_all - actual_all)
    extra = len(actual_all - expected_all)
    recorder.verdict(
        "harmonized_full_calendar_coverage", "stage2_raw_contract",
        "harmonized series covers every date 1994-01-01..2014-12-31 once",
        (missing == 0 and extra == 0 and n == len(expected_all)),
        f"rows={n}, expected_dates={len(expected_all)}, missing={missing}, extra={extra}",
        "missing=0 extra=0", hard=True,
    )

    src_counts = harm["source"].value_counts().to_dict()
    recorder.verdict(
        "harmonized_source_counts", "stage2_raw_contract",
        "harmonized series source composition",
        src_counts.get("CDC_NCHS", 0) == 2191 and src_counts.get("SSA", 0) == 5479,
        f"CDC_NCHS={src_counts.get('CDC_NCHS', 0)}, SSA={src_counts.get('SSA', 0)}",
        "CDC_NCHS==2191, SSA==5479", hard=True,
    )

    # Overlap calibration for 2000-2003 (CDC vs SSA, calibration only).
    c_over = cdc_df[(cdc_df["year"] >= 2000) & (cdc_df["year"] <= 2003)].copy()
    s_over = ssa_df[(ssa_df["year"] >= 2000) & (ssa_df["year"] <= 2003)].copy()
    recorder.verdict(
        "overlap_cdc_rows_2000_2003", "stage2_raw_contract",
        "CDC overlap rows 2000-2003", len(c_over) == 1461, f"{len(c_over)}", "==1461", hard=True,
    )
    recorder.verdict(
        "overlap_ssa_rows_2000_2003", "stage2_raw_contract",
        "SSA overlap rows 2000-2003", len(s_over) == 1461, f"{len(s_over)}", "==1461", hard=True,
    )
    c_keys = {(int(y), int(m), int(d)) for y, m, d in zip(c_over["year"], c_over["month"], c_over["date_of_month"])}
    s_keys = {(int(y), int(m), int(d)) for y, m, d in zip(s_over["year"], s_over["month"], s_over["date_of_month"])}
    shared = c_keys & s_keys
    recorder.verdict(
        "overlap_shared_dates", "stage2_raw_contract",
        "CDC-SSA shared dates 2000-2003", len(shared) == 1461, f"{len(shared)}", "==1461", hard=True,
    )
    shared_by_year = {y: sum(1 for k in shared if k[0] == y) for y in (2000, 2001, 2002, 2003)}
    recorder.verdict(
        "overlap_shared_by_year", "stage2_raw_contract",
        "CDC-SSA shared dates by year", shared_by_year == {2000: 366, 2001: 365, 2002: 365, 2003: 365},
        str(shared_by_year), "{2000:366,2001:365,2002:365,2003:365}", hard=True,
    )

    overlap_rows: list[dict[str, Any]] = []
    for y in (2000, 2001, 2002, 2003):
        dc = c_over[c_over["year"] == y].sort_values("date").reset_index(drop=True)
        ds = s_over[s_over["year"] == y].sort_values("date").reset_index(drop=True)
        ac = aggregates_from_dates_births(list(dc["date"]), dc["births"].to_numpy(dtype=np.float64))
        as_ = aggregates_from_dates_births(list(ds["date"]), ds["births"].to_numpy(dtype=np.float64))
        gc = gap_from_counts_totals(ac["counts_by_dow"], ac["totals_by_dow"])
        gs = gap_from_counts_totals(as_["counts_by_dow"], as_["totals_by_dow"])
        diff = gc["G_raw"] - gs["G_raw"]
        absdiff = abs(diff)
        ok = (0.16 <= absdiff <= 0.28)
        recorder.verdict(
            f"overlap_gap_diff_{y}", "stage2_raw_contract",
            f"CDC-vs-SSA same-year gap difference {y}", ok,
            f"|diff|={absdiff:.6f} pp (CDC {gc['G_raw']:.6f}, SSA {gs['G_raw']:.6f}; signed {diff:.6f})",
            "0.16 <= |diff| <= 0.28 pp (protocol); anomaly band 0.10-0.35",
            note="calibration only; overlap rows never enter harmonized series",
        )
        overlap_rows.append({
            "year": y,
            "shared_dates": shared_by_year[y],
            "cdc_W": gc["W_raw"], "cdc_E": gc["E_raw"], "cdc_G": gc["G_raw"],
            "ssa_W": gs["W_raw"], "ssa_E": gs["E_raw"], "ssa_G": gs["G_raw"],
            "signed_diff_cdc_minus_ssa": diff, "abs_diff": absdiff,
        })
    max_abs = max(r["abs_diff"] for r in overlap_rows)
    min_abs = min(r["abs_diff"] for r in overlap_rows)
    recorder.verdict(
        "overlap_gap_diffs_all_within_protocol", "stage2_raw_contract",
        "all four CDC-vs-SSA overlap gap differences within protocol band",
        (min_abs >= 0.16 and max_abs <= 0.28),
        f"min={min_abs:.6f}, max={max_abs:.6f} pp", "0.16..0.28 pp", hard=True,
    )

    # SSA rows are used for 2000-2014; selected 2009/2014 rows must all be SSA.
    sel = harm[harm["year"].isin(PIECE_YEARS)]
    sel_sources = sel["source"].value_counts().to_dict()
    recorder.verdict(
        "selected_years_source_ssa", "stage2_raw_contract",
        "2009 and 2014 rows come from SSA (no CDC->SSA switch)",
        set(sel_sources.keys()) == {"SSA"} and sel_sources.get("SSA", 0) == 730,
        f"source_counts={sel_sources}", "SSA only, 730 rows", hard=True,
    )

    return {
        "data": harm,
        "n_rows": n,
        "unique_dates": unique_dates,
        "date_min": str(min_date),
        "date_max": str(max_date),
        "source_counts": src_counts,
        "overlap_calibration": overlap_rows,
        "overlap_shared_by_year": shared_by_year,
        "overlap_max_abs_diff": max_abs,
        "overlap_min_abs_diff": min_abs,
        "overlap_note": "CDC-SSA overlap 2000-2003 is calibration only; harmonized series uses SSA 2000-2014.",
    }


# ---------------------------------------------------------------------------
# Year aggregates, gaps, point estimates
# ---------------------------------------------------------------------------

def aggregates_from_dates_births(dates: list[dt.date], births: np.ndarray) -> dict[str, Any]:
    """Aggregate births by dow for a chronologically sorted date list."""
    b = np.asarray(births, dtype=np.float64)
    dow_arr = np.array([d.weekday() + 1 for d in dates], dtype=np.int64)
    if len(dow_arr) != len(b):
        raise ValueError(f"dates/births length mismatch: {len(dow_arr)} vs {len(b)}")
    counts = np.zeros(7, dtype=np.int64)
    totals = np.zeros(7, dtype=np.float64)
    vals_by_dow: dict[int, np.ndarray] = {}
    pos_by_dow: dict[int, np.ndarray] = {}
    for dow in DAY_LIST:
        mask = dow_arr == dow
        pos_by_dow[dow] = np.where(mask)[0]
        vals_by_dow[dow] = b[mask]
        counts[dow - 1] = int(mask.sum())
        totals[dow - 1] = float(b[mask].sum())
    return {
        "dates": dates,
        "births_by_date": b,
        "dow_by_position": dow_arr,
        "counts_by_dow": counts,
        "totals_by_dow": totals,
        "vals_by_dow": vals_by_dow,
        "positions_by_dow": pos_by_dow,
        "total": float(b.sum()),
        "n_dates": int(len(b)),
    }


def gap_from_counts_totals(counts: np.ndarray, totals: np.ndarray) -> dict[str, float]:
    """Protocol gap G = 100*(W-E)/W over weekday/weekend dates."""
    wd_dates = int(np.asarray(counts)[:5].sum())
    we_dates = int(np.asarray(counts)[5:].sum())
    wd_total = float(np.asarray(totals, dtype=np.float64)[:5].sum())
    we_total = float(np.asarray(totals, dtype=np.float64)[5:].sum())
    W = wd_total / wd_dates
    E = we_total / we_dates
    G = 100.0 * (W - E) / W
    return {
        "n_weekday_dates": wd_dates, "n_weekend_dates": we_dates,
        "weekday_total": wd_total, "weekend_total": we_total,
        "W_raw": W, "E_raw": E, "G_raw": G,
    }


def sd_stats(values: np.ndarray, n_dates: int) -> dict[str, float]:
    """Population and sample SDs plus SEs of a per-date mean."""
    v = np.asarray(values, dtype=np.float64)
    sd0 = float(np.std(v, ddof=0))
    sd1 = float(np.std(v, ddof=1)) if v.size > 1 else float("nan")
    se0 = sd0 / math.sqrt(n_dates)
    se1 = sd1 / math.sqrt(n_dates) if v.size > 1 else float("nan")
    return {"sd_ddof0_raw": sd0, "sd_ddof1_raw": sd1, "se_ddof0_raw": se0, "se_ddof1_raw": se1}


def build_year_stats(dates: list[dt.date], births: np.ndarray, year: int,
                     source: str = "SSA") -> dict[str, Any]:
    agg = aggregates_from_dates_births(dates, births)
    agg["year"] = int(year)
    agg["source"] = source
    agg["is_leap"] = bool(calendar.isleap(year))
    wd_vals = np.concatenate([agg["vals_by_dow"][d] for d in range(1, 6)])
    we_vals = np.concatenate([agg["vals_by_dow"][d] for d in range(6, 8)])
    agg["weekday_values"] = wd_vals
    agg["weekend_values"] = we_vals
    agg["weekday_sd"] = sd_stats(wd_vals, int((agg["dow_by_position"] <= 5).sum()))
    agg["weekend_sd"] = sd_stats(we_vals, int((agg["dow_by_position"] >= 6).sum()))
    agg["gap"] = gap_from_counts_totals(agg["counts_by_dow"], agg["totals_by_dow"])
    # SE difference depends only on n_weekday_dates and n_weekend_dates (not total n).
    n_wd = agg["gap"]["n_weekday_dates"]
    n_we = agg["gap"]["n_weekend_dates"]
    wsd = agg["weekday_sd"]; esd = agg["weekend_sd"]
    agg["weekday_se_ddof0_raw"] = wsd["se_ddof0_raw"]
    agg["weekday_se_ddof1_raw"] = wsd["se_ddof1_raw"]
    agg["weekend_se_ddof0_raw"] = esd["se_ddof0_raw"]
    agg["weekend_se_ddof1_raw"] = esd["se_ddof1_raw"]
    agg["weekday_minus_weekend_se_ddof0_raw"] = math.sqrt(
        (wsd["sd_ddof0_raw"] ** 2) / n_wd + (esd["sd_ddof0_raw"] ** 2) / n_we
    )
    agg["weekday_minus_weekend_se_ddof1_raw"] = math.sqrt(
        (wsd["sd_ddof1_raw"] ** 2) / n_wd + (esd["sd_ddof1_raw"] ** 2) / n_we
    )
    return agg


def compute_point_stats(s09: dict[str, Any], s14: dict[str, Any]) -> dict[str, Any]:
    """All protocol point estimates with raw floats (no rounding before math)."""
    c09 = np.asarray(s09["counts_by_dow"], dtype=np.float64)
    c14 = np.asarray(s14["counts_by_dow"], dtype=np.float64)
    t09 = np.asarray(s09["totals_by_dow"], dtype=np.float64)
    t14 = np.asarray(s14["totals_by_dow"], dtype=np.float64)
    m09 = {d: float(t09[d - 1] / c09[d - 1]) for d in DAY_LIST}
    m14 = {d: float(t14[d - 1] / c14[d - 1]) for d in DAY_LIST}
    p_d = {d: 100.0 * (m14[d] - m09[d]) / m09[d] for d in DAY_LIST}

    total09 = float(s09["total"])
    total14 = float(s14["total"])
    p_total = 100.0 * (total14 / total09 - 1.0)
    k = total14 / total09
    e_d = {d: p_d[d] - p_total for d in DAY_LIST}

    groups: dict[str, Any] = {}
    for g in GROUP_ORDER:
        idx = GROUP_IDX[g]
        n09g = int(s09["counts_by_dow"][idx].sum())
        n14g = int(s14["counts_by_dow"][idx].sum())
        b09g = float(s09["totals_by_dow"][idx].sum())
        b14g = float(s14["totals_by_dow"][idx].sum())
        M09 = b09g / n09g
        M14 = b14g / n14g
        p_g = 100.0 * (M14 / M09 - 1.0)
        groups[g] = {
            "dow_members": GROUPS[g],
            "dow_member_labels": GROUP_MEMBER_LABELS[g],
            "n_dates_2009": n09g,
            "n_dates_2014": n14g,
            "births_2009": b09g,
            "births_2014": b14g,
            "M2009_raw": M09,
            "M2014_raw": M14,
            "p_group_raw": p_g,
        }

    p_TTh = groups["TTh"]["p_group_raw"]
    p_MonFri = groups["MonFri"]["p_group_raw"]
    D = p_TTh - p_MonFri

    # Gap and fixed-2009 decomposition context.
    W09 = float(t09[:5].sum()) / float(c09[:5].sum())
    E09 = float(t09[5:].sum()) / float(c09[5:].sum())
    W14 = float(t14[:5].sum()) / float(c14[:5].sum())
    E14 = float(t14[5:].sum()) / float(c14[5:].sum())
    G09 = 100.0 * (W09 - E09) / W09
    G14 = 100.0 * (W14 - E14) / W14
    delta = G14 - G09
    G_E = 100.0 * (W09 - E14) / W09
    C_E = G_E - G09
    G_W = 100.0 * (W14 - E09) / W14
    C_W = G_W - G09
    interaction = delta - C_E - C_W
    with np.errstate(divide="ignore", invalid="ignore"):
        share_E = C_E / delta if delta != 0 else float("nan")
        share_W = C_W / delta if delta != 0 else float("nan")
        recovery = (C_E + C_W) / delta if delta != 0 else float("nan")

    return {
        "m_2009": m09,
        "m_2014": m14,
        "p_d_raw": p_d,
        "e_d_raw": e_d,
        "p_total_raw": float(p_total),
        "k_raw": float(k),
        "total_2009": total09,
        "total_2014": total14,
        "counts_by_dow_2009": [int(x) for x in c09.astype(int)],
        "counts_by_dow_2014": [int(x) for x in c14.astype(int)],
        "groups": groups,
        "D_raw": float(D),
        "p_TTh_raw": float(p_TTh),
        "p_MonFri_raw": float(p_MonFri),
        "p_weekend_raw": float(groups["weekend"]["p_group_raw"]),
        "p_weekday_raw": float(groups["weekday"]["p_group_raw"]),
        "W2009_raw": W09, "E2009_raw": E09,
        "W2014_raw": W14, "E2014_raw": E14,
        "G2009_raw": G09, "G2014_raw": G14,
        "delta_raw": float(delta),
        "G_E_raw": float(G_E), "C_E_raw": float(C_E),
        "G_W_raw": float(G_W), "C_W_raw": float(C_W),
        "interaction_raw": float(interaction),
        "share_E_raw": float(share_E), "share_W_raw": float(share_W),
        "recovery_raw": float(recovery),
    }


def compute_uniform_baseline(pt: dict[str, Any]) -> dict[str, Any]:
    """Uniform proportional-decline null: every date scaled by k=total2014/total2009."""
    k = pt["k_raw"]
    pred_m14 = {d: k * pt["m_2009"][d] for d in DAY_LIST}
    pred_p_d = {d: 100.0 * (pred_m14[d] - pt["m_2009"][d]) / pt["m_2009"][d] for d in DAY_LIST}
    pred_e_d = {d: pred_p_d[d] - pt["p_total_raw"] for d in DAY_LIST}
    pred_p_groups = {}
    for g in GROUP_ORDER:
        p = pt["groups"][g]["p_group_raw"]
        n = pt["groups"][g]["n_dates_2009"]
        # Predicted 2014 group mean under uniform scaling.
        pred_M14 = k * pt["groups"][g]["M2009_raw"]
        pred_p_groups[g] = 100.0 * (pred_M14 / pt["groups"][g]["M2009_raw"] - 1.0)
    pred_D = pred_p_groups["TTh"] - pred_p_groups["MonFri"]
    pred_W14 = k * pt["W2009_raw"]
    pred_E14 = k * pt["E2009_raw"]
    pred_G14 = 100.0 * (pred_W14 - pred_E14) / pred_W14
    pred_delta = pred_G14 - pt["G2009_raw"]
    return {
        "k_raw": float(k),
        "predicted_p_total_raw": float(pt["p_total_raw"]),  # scaling parameter equals observed total change
        "predicted_m2014": pred_m14,
        "predicted_p_d": pred_p_d,
        "predicted_e_d": pred_e_d,
        "predicted_p_groups": pred_p_groups,
        "predicted_D_raw": float(pred_D),
        "predicted_W2014_raw": float(pred_W14),
        "predicted_E2014_raw": float(pred_E14),
        "predicted_G2014_raw": float(pred_G14),
        "predicted_delta_raw": float(pred_delta),
    }


def compute_trimmed_stats(pt_full: dict[str, Any], s09_trim: dict[str, Any],
                         s14_trim: dict[str, Any]) -> dict[str, Any]:
    """Point estimates on Jan 1 - Dec 30 trimmed windows (364 dates/year)."""
    t = compute_point_stats(s09_trim, s14_trim)
    diffs = {
        "D_trim_minus_full": t["D_raw"] - pt_full["D_raw"],
        "delta_trim_minus_full": t["delta_raw"] - pt_full["delta_raw"],
        "p_total_trim_minus_full": t["p_total_raw"] - pt_full["p_total_raw"],
        "p_d_trim_minus_full": {d: t["p_d_raw"][d] - pt_full["p_d_raw"][d] for d in DAY_LIST},
        "e_d_trim_minus_full": {d: t["e_d_raw"][d] - pt_full["e_d_raw"][d] for d in DAY_LIST},
        "p_group_trim_minus_full": {
            g: t["groups"][g]["p_group_raw"] - pt_full["groups"][g]["p_group_raw"]
            for g in GROUP_ORDER
        },
    }
    max_abs_e = max(abs(diffs["e_d_trim_minus_full"][d]) for d in DAY_LIST)
    max_abs_p = max(abs(diffs["p_d_trim_minus_full"][d]) for d in DAY_LIST)
    max_abs_group = max(abs(v) for v in diffs["p_group_trim_minus_full"].values())
    return {
        "trimmed_point_stats": t,
        "trimmed_minus_full": diffs,
        "max_abs_D_diff": abs(diffs["D_trim_minus_full"]),
        "max_abs_delta_diff": abs(diffs["delta_trim_minus_full"]),
        "max_abs_p_total_diff": abs(diffs["p_total_trim_minus_full"]),
        "max_abs_e_d_diff": max_abs_e,
        "max_abs_p_d_diff": max_abs_p,
        "max_abs_group_diff": max_abs_group,
        "trimmed_counts": {
            "2009": [int(x) for x in s09_trim["counts_by_dow"]],
            "2014": [int(x) for x in s14_trim["counts_by_dow"]],
            "2009_weekday_dates": int(s09_trim["counts_by_dow"][:5].sum()),
            "2009_weekend_dates": int(s09_trim["counts_by_dow"][5:].sum()),
            "2014_weekday_dates": int(s14_trim["counts_by_dow"][:5].sum()),
            "2014_weekend_dates": int(s14_trim["counts_by_dow"][5:].sum()),
        },
    }


# ---------------------------------------------------------------------------
# Seven-day-block layout: first 364 dates, Dec 31 dropped, 52 blocks x 7
# ---------------------------------------------------------------------------

BLOCK_DROP_DOW = {2009: 4, 2014: 3}  # Dec31 2009 Thursday (4); 2014 Wednesday (3)


def build_block_layout(sdata: dict[str, Any], year: int, recorder: CheckRecorder) -> dict[str, Any]:
    """Build the (52,7) block-position matrix and verify block structure."""
    dates: list[dt.date] = sdata["dates"]
    dow_arr = sdata["dow_by_position"]
    births = sdata["births_by_date"]
    if len(dates) != 365:
        raise ContractError(f"block layout needs 365 dates for {year}, got {len(dates)}")
    if dates[0] != dt.date(year, 1, 1) or dates[-1] != dt.date(year, 12, 31):
        raise ContractError(f"date sequence for {year} does not span Jan 1..Dec 31")
    drop_date = dates[-1]
    drop_dow = int(dt.date(year, 12, 31).weekday() + 1)
    if drop_date != dt.date(year, 12, 31):
        raise ContractError(f"last date for {year} is {drop_date}, expected Dec 31")
    drop_ok = drop_dow == BLOCK_DROP_DOW[year]
    recorder.verdict(
        f"block_drop_date_{year}", "stage2_raw_contract",
        f"Dec 31 dropped from block layout {year}",
        (str(drop_date) == f"{year}-12-31" and drop_ok),
        f"drop={drop_date} dow={drop_dow} ({DOW_NAMES[drop_dow]})",
        f"drop {year}-12-31 dow={BLOCK_DROP_DOW[year]} "
        f"({DOW_NAMES[BLOCK_DROP_DOW[year]]})", hard=True,
    )

    pos_matrix = np.zeros((52, 7), dtype=np.int64)
    blocks_ok = True
    for k in range(52):
        block_positions = list(range(7 * k, 7 * k + 7))
        dows_in_block = [int(dow_arr[p]) for p in block_positions]
        if sorted(dows_in_block) != [1, 2, 3, 4, 5, 6, 7]:
            blocks_ok = False
            continue
        for p in block_positions:
            dow = int(dow_arr[p])
            pos_matrix[k, dow - 1] = p
    recorder.verdict(
        f"blocks_dow_once_{year}", "stage2_raw_contract",
        f"52 seven-day blocks each contain dow 1..7 exactly once ({year})",
        blocks_ok, f"52 blocks checked",
        "each block: sorted dows == [1..7]", hard=True,
    )
    if not blocks_ok:
        raise ContractError(f"block layout for {year} has duplicate/missing weekday")
    if len(np.unique(pos_matrix)) != 364 or pos_matrix.max() != 363 or pos_matrix.min() != 0:
        raise ContractError(f"block position matrix for {year} does not cover positions 0..363 once")

    trimmed_counts = np.bincount(dow_arr[:364], minlength=8)[1:8]
    trimmed_ok = (
        trimmed_counts.tolist() == [52] * 7
        and int(trimmed_counts[:5].sum()) == 260
        and int(trimmed_counts[5:].sum()) == 104
        and int(trimmed_counts[[1, 2, 3]].sum()) == 156
        and int(trimmed_counts[[0, 4]].sum()) == 104
    )
    recorder.verdict(
        f"trimmed_counts_{year}", "stage2_raw_contract",
        f"trimmed window (Jan 1-Dec 30 {year}) weekday counts",
        trimmed_ok, str(trimmed_counts.tolist() + [int(trimmed_counts[:5].sum()), int(trimmed_counts[5:].sum())]),
        "[52]*7; weekday 260, weekend 104, TTh 156, MonFri 104", hard=True,
    )

    return {
        "year": int(year),
        "pos_matrix": pos_matrix,                 # (52,7): position into births_by_date
        "trimmed_counts_by_dow": trimmed_counts,
        "dropped_date": str(drop_date),
        "dropped_dow": drop_dow,
        "dropped_dow_name": DOW_NAMES[drop_dow],
        "n_blocks": 52,
        "block_size": 7,
        "blocks_share_one_index_per_year": True,
        "block_dow_occurrences": "1 each per block",
    }


# ---------------------------------------------------------------------------
# Bootstrap arrays (protocol draw order, fresh RNG per stratum)
# ---------------------------------------------------------------------------

def bootstrap_day_draws(stats_by_year: dict[int, dict[str, Any]],
                        seed: int, B: int) -> dict[int, np.ndarray]:
    """Day-level strata: for year 2009 then 2014, dow 1..7, resample dates."""
    rng = np.random.default_rng(seed)
    m: dict[int, np.ndarray] = {}
    for y in (2009, 2014):
        cols = []
        for dow in DAY_LIST:
            vals = np.asarray(stats_by_year[y]["vals_by_dow"][dow], dtype=np.float64)
            n = int(vals.size)
            if n <= 0:
                raise ContractError(f"no dates for dow={dow} in year {y}")
            idx = rng.integers(0, n, size=(B, n))  # upper exclusive 0..n-1
            cols.append(vals[idx].mean(axis=1))    # (B,)
        m[y] = np.stack(cols, axis=1)              # (B,7), dow-1 columns
    return m


def bootstrap_block_draws(bv_by_year: dict[int, np.ndarray], seed: int, B: int) -> dict[int, np.ndarray]:
    """Seven-day-block strata: shared block-index vector per year across dows."""
    rng = np.random.default_rng(seed)
    m: dict[int, np.ndarray] = {}
    for y in (2009, 2014):
        bv = np.asarray(bv_by_year[y], dtype=np.float64)
        if bv.shape != (52, 7):
            raise ContractError(f"block matrix shape {bv.shape} for {y}, expected (52,7)")
        idx = rng.integers(0, 52, size=(B, 52))    # once per year, shared across dows
        out = np.empty((B, 7), dtype=np.float64)
        for dow_idx in range(7):
            # bv[idx, dow_idx] -> (B,52); mean over sampled blocks
            out[:, dow_idx] = bv[idx, dow_idx].mean(axis=1)
        m[y] = out
    return m


def block_values_for_year(sdata: dict[str, Any], layout: dict[str, Any]) -> np.ndarray:
    """bv[k, dow-1] = births at the dow's date position inside block k."""
    pos = layout["pos_matrix"]               # (52,7)
    births = np.asarray(sdata["births_by_date"], dtype=np.float64)
    return births[pos]                       # (52,7)


def weights_by_year(stats_by_year: dict[int, dict[str, Any]]) -> dict[int, np.ndarray]:
    return {y: np.asarray(stats_by_year[y]["counts_by_dow"], dtype=np.float64) for y in (2009, 2014)}


def block_weights() -> dict[int, np.ndarray]:
    # After dropping Dec 31 each dow has 52 dates per draw in both years.
    return {2009: np.ones(7, dtype=np.float64) * 52.0,
            2014: np.ones(7, dtype=np.float64) * 52.0}


def derive_draws(m: dict[int, np.ndarray], w_by_year: dict[int, np.ndarray]) -> dict[str, Any]:
    """Derive all protocol draw arrays from resampled dow means and fixed weights."""
    m09 = np.asarray(m[2009], dtype=np.float64)  # (B,7)
    m14 = np.asarray(m[2014], dtype=np.float64)
    B = m09.shape[0]
    if m14.shape != m09.shape:
        raise ValueError("m[2014] and m[2009] shapes differ")
    w09 = np.asarray(w_by_year[2009], dtype=np.float64)
    w14 = np.asarray(w_by_year[2014], dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_d = np.empty((B, 7), dtype=np.float64)
        for j in range(7):
            p_d[:, j] = 100.0 * (m14[:, j] - m09[:, j]) / m09[:, j]

        Mg09: dict[str, np.ndarray] = {}
        Mg14: dict[str, np.ndarray] = {}
        p_group: dict[str, np.ndarray] = {}
        for g in GROUP_ORDER:
            idx = GROUP_IDX[g]
            wg09 = w09[idx]
            wg14 = w14[idx]
            Mg09[g] = (m09[:, idx] * wg09).sum(axis=1) / float(wg09.sum())
            Mg14[g] = (m14[:, idx] * wg14).sum(axis=1) / float(wg14.sum())
            p_group[g] = 100.0 * (Mg14[g] / Mg09[g] - 1.0)

        tot09 = (m09 * w09).sum(axis=1)
        tot14 = (m14 * w14).sum(axis=1)
        p_total = 100.0 * (tot14 / tot09 - 1.0)
        e_d = p_d - p_total[:, None]
        D = p_group["TTh"] - p_group["MonFri"]

        W09 = Mg09["weekday"]
        E09 = Mg09["weekend"]
        W14 = Mg14["weekday"]
        E14 = Mg14["weekend"]
        G09 = 100.0 * (W09 - E09) / W09
        G14 = 100.0 * (W14 - E14) / W14
        delta = G14 - G09
        G_E = 100.0 * (W09 - E14) / W09
        C_E = G_E - G09
        G_W = 100.0 * (W14 - E09) / W14
        C_W = G_W - G09
        interaction = delta - C_E - C_W
        share_E = C_E / delta
        share_W = C_W / delta
        recovery = (C_E + C_W) / delta

    return {
        "m_2009": m09, "m_2014": m14,
        "p_d": p_d, "e_d": e_d,
        "p_TTh": p_group["TTh"], "p_MonFri": p_group["MonFri"],
        "p_weekend": p_group["weekend"], "p_weekday": p_group["weekday"],
        "p_group": p_group,
        "D": D,
        "p_total": p_total,
        "M_TTh_2009": Mg09["TTh"], "M_TTh_2014": Mg14["TTh"],
        "M_MonFri_2009": Mg09["MonFri"], "M_MonFri_2014": Mg14["MonFri"],
        "M_weekend_2009": Mg09["weekend"], "M_weekend_2014": Mg14["weekend"],
        "M_weekday_2009": Mg09["weekday"], "M_weekday_2014": Mg14["weekday"],
        "W_2009": W09, "E_2009": E09, "W_2014": W14, "E_2014": E14,
        "G_2009": G09, "G_2014": G14, "delta": delta,
        "C_E": C_E, "C_W": C_W, "interaction": interaction,
        "share_E": share_E, "share_W": share_W, "recovery": recovery,
        "total_2009": tot09, "total_2014": tot14,
    }


# ---------------------------------------------------------------------------
# Summary of a draw array: percentiles, median, SE ddof=1, zero flags
# ---------------------------------------------------------------------------

def summarize_draws(arr: np.ndarray, point: float | None,
                    nd: int = 2, signed: bool = False) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("empty draw array")
    lo = float(np.percentile(a, PCT_LOW))
    hi = float(np.percentile(a, PCT_HIGH))
    med = float(np.median(a))
    se = float(np.std(a, ddof=1)) if a.size > 1 else float("nan")
    nan_count = int(np.isnan(a).sum())
    inf_count = int(np.isinf(a).sum())
    frac_neg = float(np.mean(a < 0)) if a.size else float("nan")
    frac_pos = float(np.mean(a > 0)) if a.size else float("nan")
    contains_zero = bool(lo <= 0.0 <= hi)
    excludes_zero = not contains_zero
    below_zero = bool(hi < 0.0)
    above_zero = bool(lo > 0.0)
    point_raw = None if point is None else float(point)
    point_in_interval = (lo <= point_raw <= hi) if point_raw is not None else None
    return {
        "n_draws": int(a.size),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "point_raw": point_raw,
        "point_display": fmt(point_raw, nd, signed=signed) if point_raw is not None else "",
        "median_raw": med, "median_display": fmt(med, nd, signed=signed),
        "lo_raw": lo, "lo_display": fmt(lo, nd, signed=signed),
        "hi_raw": hi, "hi_display": fmt(hi, nd, signed=signed),
        "se_raw": se, "se_display": fmt(se, nd, signed=signed),
        "frac_negative_raw": frac_neg, "frac_negative_display": fmt(frac_neg, 3),
        "frac_positive_raw": frac_pos, "frac_positive_display": fmt(frac_pos, 3),
        "contains_zero": contains_zero,
        "excludes_zero": excludes_zero,
        "below_zero": below_zero,
        "above_zero": above_zero,
        "point_in_interval": point_in_interval,
        "quantile_order_ok": bool(lo <= med <= hi),
        "all_finite": bool(nan_count == 0 and inf_count == 0),
    }


def summarize_bootstrap_stats(draws: dict[str, Any], pt: dict[str, Any]) -> dict[str, Any]:
    """Summaries for every required statistic and context statistic in one stratum."""
    out: dict[str, Any] = {}
    for d in DAY_LIST:
        out[f"p_d_{DOW_NAMES[d]}"] = summarize_draws(draws["p_d"][:, d - 1], pt["p_d_raw"][d], 2, signed=True)
        out[f"e_d_{DOW_NAMES[d]}"] = summarize_draws(draws["e_d"][:, d - 1], pt["e_d_raw"][d], 2, signed=True)
    out["p_TTh"] = summarize_draws(draws["p_TTh"], pt["p_TTh_raw"], 2, signed=True)
    out["p_MonFri"] = summarize_draws(draws["p_MonFri"], pt["p_MonFri_raw"], 2, signed=True)
    out["p_weekend"] = summarize_draws(draws["p_weekend"], pt["p_weekend_raw"], 2, signed=True)
    out["p_weekday"] = summarize_draws(draws["p_weekday"], pt["p_weekday_raw"], 2, signed=True)
    out["p_total"] = summarize_draws(draws["p_total"], pt["p_total_raw"], 2, signed=True)
    out["D"] = summarize_draws(draws["D"], pt["D_raw"], 2, signed=True)
    out["G_2009"] = summarize_draws(draws["G_2009"], pt["G2009_raw"], 2)
    out["G_2014"] = summarize_draws(draws["G_2014"], pt["G2014_raw"], 2)
    out["delta"] = summarize_draws(draws["delta"], pt["delta_raw"], 2, signed=True)
    out["C_E"] = summarize_draws(draws["C_E"], pt["C_E_raw"], 2, signed=True)
    out["C_W"] = summarize_draws(draws["C_W"], pt["C_W_raw"], 2, signed=True)
    out["interaction"] = summarize_draws(draws["interaction"], pt["interaction_raw"], 4, signed=True)
    out["share_E"] = summarize_draws(draws["share_E"], pt["share_E_raw"], 4, signed=True)
    out["share_W"] = summarize_draws(draws["share_W"], pt["share_W_raw"], 4, signed=True)
    out["recovery"] = summarize_draws(draws["recovery"], pt["recovery_raw"], 4, signed=True)
    return out


def all_finite_and_ordered(summaries: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify every summary has zero NaN/Inf and lo<=med<=hi."""
    bad: list[str] = []
    for name, s in summaries.items():
        if not s["all_finite"]:
            bad.append(f"{name}: nan={s['nan_count']} inf={s['inf_count']}")
        if not s["quantile_order_ok"]:
            bad.append(f"{name}: lo>med or med>hi")
    return len(bad) == 0, bad


def max_nan_count(summaries: dict[str, Any]) -> int:
    return max((s["nan_count"] + s["inf_count"]) for s in summaries.values())


# ---------------------------------------------------------------------------
# Stage 6: pre-registered verdict rule (literal clauses, no seed-hunting)
# ---------------------------------------------------------------------------

CLAUSE_1 = ("clause_1: D <= -1.0 point and both strata 95% interval upper "
            "endpoints < 0 -> weekday_specific_fall")
CLAUSE_2 = ("clause_2: both strata 95% intervals contain zero -> "
            "uniform_weekday_fall")
CLAUSE_3A = ("clause_3a: strata disagree on interval-below-zero or "
             "contains-zero flags -> cannot_tell")
CLAUSE_3B = ("clause_3b: both intervals exclude zero but D > -1.0 point -> "
             "cannot_tell")
CLAUSE_3C = ("clause_3c: an interval excludes zero in the positive/above-zero "
             "direction while the weekday_specific_fall test fails -> cannot_tell")
CLAUSE_4 = ("clause_4: no branch matched -> cannot_tell (default)")


def stratum_only_label(D_point: float, lo: float, hi: float) -> str:
    """Per-stratum diagnostic label using the same precedence, one stratum."""
    if D_point <= THRESHOLD and hi < 0.0:
        return "weekday_specific_fall"
    if lo <= 0.0 <= hi:
        return "uniform_weekday_fall"
    return "cannot_tell"


def apply_verdict(D_point: float, day_lo: float, day_hi: float,
                  block_lo: float, block_hi: float) -> dict[str, Any]:
    """Apply the pre-registered rule to point D and two strata intervals."""
    d_le_minus1 = bool(D_point <= THRESHOLD)
    day_below_zero = bool(day_hi < 0.0)
    block_below_zero = bool(block_hi < 0.0)
    day_contains_zero = bool(day_lo <= 0.0 <= day_hi)
    block_contains_zero = bool(block_lo <= 0.0 <= block_hi)
    day_excludes_zero = not day_contains_zero
    block_excludes_zero = not block_contains_zero
    day_above_zero = bool(day_lo > 0.0)
    block_above_zero = bool(block_lo > 0.0)
    strata_disagree = bool(
        (day_below_zero != block_below_zero)
        or (day_contains_zero != block_contains_zero)
    )
    exclusion_same_sign = bool(
        day_excludes_zero and block_excludes_zero
        and ((day_below_zero and block_below_zero)
             or (day_above_zero and block_above_zero))
    )

    if d_le_minus1 and day_below_zero and block_below_zero:
        label, clause_id, clause_text = "weekday_specific_fall", "clause_1", CLAUSE_1
    elif day_contains_zero and block_contains_zero:
        label, clause_id, clause_text = "uniform_weekday_fall", "clause_2", CLAUSE_2
    elif strata_disagree:
        label, clause_id, clause_text = "cannot_tell", "clause_3a", CLAUSE_3A
    elif day_excludes_zero and block_excludes_zero and D_point > THRESHOLD:
        label, clause_id, clause_text = "cannot_tell", "clause_3b", CLAUSE_3B
    elif day_above_zero or block_above_zero:
        label, clause_id, clause_text = "cannot_tell", "clause_3c", CLAUSE_3C
    else:
        label, clause_id, clause_text = "cannot_tell", "clause_4", CLAUSE_4

    day_only = stratum_only_label(D_point, day_lo, day_hi)
    block_only = stratum_only_label(D_point, block_lo, block_hi)

    booleans = {
        "d_le_minus1": d_le_minus1,
        "day_below_zero": day_below_zero,
        "block_below_zero": block_below_zero,
        "day_contains_zero": day_contains_zero,
        "block_contains_zero": block_contains_zero,
        "day_excludes_zero": day_excludes_zero,
        "block_excludes_zero": block_excludes_zero,
        "day_above_zero": day_above_zero,
        "block_above_zero": block_above_zero,
        "strata_disagree": strata_disagree,
        "strata_agreement": not strata_disagree,
        "exclusion_same_sign": exclusion_same_sign,
    }
    return {
        "threshold_point": THRESHOLD,
        "rule_text_verbatim": RULE_TEXT,
        "clauses_in_order": [CLAUSE_1, CLAUSE_2, CLAUSE_3A, CLAUSE_3B, CLAUSE_3C, CLAUSE_4],
        "inputs": {
            "D_point_raw": float(D_point),
            "D_point_display": fmt(D_point, 2, signed=True),
            "day_lo_raw": float(day_lo), "day_lo_display": fmt(day_lo, 2, signed=True),
            "day_hi_raw": float(day_hi), "day_hi_display": fmt(day_hi, 2, signed=True),
            "block_lo_raw": float(block_lo), "block_lo_display": fmt(block_lo, 2, signed=True),
            "block_hi_raw": float(block_hi), "block_hi_display": fmt(block_hi, 2, signed=True),
        },
        "booleans": booleans,
        "strata_disagree": strata_disagree,
        "strata_agreement": not strata_disagree,
        "exclusion_same_sign": exclusion_same_sign,
        "day_level_only_label": day_only,
        "block_level_only_label": block_only,
        "stratum_only_labels_agree": day_only == block_only,
        "effective_verdict": label,
        "verdict_clause_id": clause_id,
        "verdict_clause_text": clause_text,
        "note": ("literal pre-registered rule applied to the observed point D "
                 "and both strata percentile intervals; no seed hunting; e_d "
                 "and decomposition context never override this rule"),
    }


# ---------------------------------------------------------------------------
# Stage 4: toy unit tests and synthetic verdict-branch tests
# ---------------------------------------------------------------------------

def make_toy_stats(year: int, dow_values: dict[int, float]) -> dict[str, Any]:
    dates = [dt.date(year, 1, 1) + dt.timedelta(days=i) for i in range(365)]
    births = np.array([float(dow_values[d.weekday() + 1]) for d in dates], dtype=np.float64)
    return build_year_stats(dates, births, year, source="toy")


def _toy_checks_list(checks: list[dict[str, Any]], name: str, ok: bool,
                     value: str, limit: str) -> None:
    checks.append({
        "name": name,
        "status": "PASS" if ok else "FAIL",
        "value": value,
        "limit": limit,
    })


def _toy_verdict_from_draws(draws: dict[str, Any], pt: dict[str, Any]) -> dict[str, Any]:
    dsum = summarize_draws(draws["D"], pt["D_raw"], 2, signed=True)
    return apply_verdict(pt["D_raw"], dsum["lo_raw"], dsum["hi_raw"],
                         dsum["lo_raw"], dsum["hi_raw"])


def run_toy_tests(toy_B: int = 20) -> dict[str, Any]:
    """Toy unit tests (formulas, bootstrap shapes, verdict branches)."""
    toy_rec = CheckRecorder()
    toy_checks: list[dict[str, Any]] = []
    cases_out: dict[str, Any] = {}
    verdict_cases_out: list[dict[str, Any]] = []

    def bootstrap_pair(s09: dict[str, Any], s14: dict[str, Any]) -> dict[str, Any]:
        stats = {2009: s09, 2014: s14}
        m_day = bootstrap_day_draws(stats, SEED_DEFAULT, toy_B)
        dd = derive_draws(m_day, weights_by_year(stats))
        bv = {}
        for y in (2009, 2014):
            lay = build_block_layout(stats[y], y, toy_rec)
            bv[y] = block_values_for_year(stats[y], lay)
        m_blk = bootstrap_block_draws(bv, SEED_DEFAULT, toy_B)
        db = derive_draws(m_blk, block_weights())
        return {"day": dd, "block": db, "m_day": m_day, "m_block": m_blk}

    # T01: constant births by weekday, same both years -> all changes 0, D=0.
    v01 = {1: 1000.0, 2: 800.0, 3: 800.0, 4: 800.0, 5: 1000.0, 6: 500.0, 7: 500.0}
    s01_09 = make_toy_stats(2009, v01)
    s01_14 = make_toy_stats(2014, v01)
    p01 = compute_point_stats(s01_09, s01_14)
    b01 = bootstrap_pair(s01_09, s01_14)
    max_abs_pd = max(abs(p01["p_d_raw"][d]) for d in DAY_LIST)
    max_abs_ed = max(abs(p01["e_d_raw"][d]) for d in DAY_LIST)
    max_abs_D_day = float(np.max(np.abs(b01["day"]["D"])))
    max_abs_D_blk = float(np.max(np.abs(b01["block"]["D"])))
    v01v = _toy_verdict_from_draws(b01["day"], p01)
    # both strata intervals are [0,0], so verdict uses the day call (same numbers).
    _toy_checks_list(toy_checks, "toy01_p_d_zero", max_abs_pd <= 1e-9,
                     f"max|p_d|={max_abs_pd:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy01_e_d_zero", max_abs_ed <= 1e-9,
                     f"max|e_d|={max_abs_ed:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy01_D_zero", abs(p01["D_raw"]) <= 1e-9,
                     f"D={p01['D_raw']:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy01_bootstrap_D_zero_both_strata",
                     max(max_abs_D_day, max_abs_D_blk) <= 1e-9,
                     f"day max|D|={max_abs_D_day:.3e}; block max|D|={max_abs_D_blk:.3e}",
                     "(B,7) draws collapse to zero")
    _toy_checks_list(toy_checks, "toy01_verdict_uniform", v01v["effective_verdict"] == "uniform_weekday_fall",
                     v01v["effective_verdict"], "uniform_weekday_fall (interval [0,0] contains zero)")
    cases_out["T01_constant_by_dow_same_both_years"] = {
        "point": {"D_raw": p01["D_raw"], "p_total_raw": p01["p_total_raw"], "G_2009_raw": p01["G2009_raw"],
                  "G_2014_raw": p01["G2014_raw"]},
        "bootstrap_D_max_abs": {"day": max_abs_D_day, "block": max_abs_D_blk},
        "verdict": v01v["effective_verdict"],
    }

    # T02: Tue-Thu per-date births lower in 2014 than Mon-Fri -> D negative, specific.
    v02_09 = {1: 1200.0, 2: 1000.0, 3: 1000.0, 4: 1000.0, 5: 1200.0, 6: 500.0, 7: 500.0}
    v02_14 = {1: 1100.0, 2: 800.0, 3: 800.0, 4: 800.0, 5: 1100.0, 6: 500.0, 7: 500.0}
    s02_09 = make_toy_stats(2009, v02_09)
    s02_14 = make_toy_stats(2014, v02_14)
    p02 = compute_point_stats(s02_09, s02_14)
    b02 = bootstrap_pair(s02_09, s02_14)
    exp_pd02 = {1: 100.0 * (1100.0 - 1200.0) / 1200.0,
                2: -20.0, 3: -20.0, 4: -20.0,
                5: 100.0 * (1100.0 - 1200.0) / 1200.0,
                6: 0.0, 7: 0.0}
    exp_pt02 = 100.0 * ((157.0 * 800.0 + 104.0 * 1100.0 + 104.0 * 500.0)
                        / (157.0 * 1000.0 + 104.0 * 1200.0 + 104.0 * 500.0) - 1.0)
    exp_D02 = -20.0 - (100.0 * (1100.0 - 1200.0) / 1200.0)
    max_abs_pd02 = max(abs(p02["p_d_raw"][d] - exp_pd02[d]) for d in DAY_LIST)
    max_abs_ed02 = max(abs(p02["e_d_raw"][d] - (exp_pd02[d] - exp_pt02)) for d in DAY_LIST)
    dayD02_dev = float(np.max(np.abs(b02["day"]["D"] - exp_D02)))
    blkD02_dev = float(np.max(np.abs(b02["block"]["D"] - exp_D02)))
    v02v = apply_verdict(p02["D_raw"],
                         float(np.percentile(b02["day"]["D"], PCT_LOW)),
                         float(np.percentile(b02["day"]["D"], PCT_HIGH)),
                         float(np.percentile(b02["block"]["D"], PCT_LOW)),
                         float(np.percentile(b02["block"]["D"], PCT_HIGH)))
    _toy_checks_list(toy_checks, "toy02_p_d_expected", max_abs_pd02 <= 1e-9,
                     f"max|p_d - hand expected|={max_abs_pd02:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy02_e_d_expected", max_abs_ed02 <= 1e-9,
                     f"max|e_d - hand expected|={max_abs_ed02:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy02_D_expected", abs(p02["D_raw"] - exp_D02) <= 1e-9,
                     f"D={p02['D_raw']:.10f} vs hand D={exp_D02:.10f}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy02_bootstrap_D_constant", max(dayD02_dev, blkD02_dev) <= 1e-9,
                     f"day dev={dayD02_dev:.3e}, block dev={blkD02_dev:.3e}", "<=1e-9 (constant-per-dow)")
    _toy_checks_list(toy_checks, "toy02_verdict_weekday_specific", v02v["effective_verdict"] == "weekday_specific_fall",
                     f"verdict={v02v['effective_verdict']} D={p02['D_raw']:.4f} hi_day={fmt(np.max(b02['day']['D']),2)}",
                     "weekday_specific_fall")
    cases_out["T02_TTh_lower_2014"] = {
        "point": {"D_raw": p02["D_raw"], "p_total_raw": p02["p_total_raw"], "p_TTh_raw": p02["p_TTh_raw"],
                  "p_MonFri_raw": p02["p_MonFri_raw"], "e_d_raw": p02["e_d_raw"]},
        "bootstrap_D": {
            "day_min_raw": float(np.min(b02["day"]["D"])), "day_max_raw": float(np.max(b02["day"]["D"])),
            "block_min_raw": float(np.min(b02["block"]["D"])), "block_max_raw": float(np.max(b02["block"]["D"])),
        },
        "verdict": v02v["effective_verdict"],
    }

    # T03: uniform weekday fall (all weekdays -20%, weekends unchanged) -> D=0, uniform.
    v03_09 = dict(v02_09)
    v03_14 = {1: 960.0, 2: 800.0, 3: 800.0, 4: 800.0, 5: 960.0, 6: 500.0, 7: 500.0}
    s03_09 = make_toy_stats(2009, v03_09)
    s03_14 = make_toy_stats(2014, v03_14)
    p03 = compute_point_stats(s03_09, s03_14)
    b03 = bootstrap_pair(s03_09, s03_14)
    max_abs_D03 = float(np.max(np.abs(b03["day"]["D"])))
    max_abs_D03b = float(np.max(np.abs(b03["block"]["D"])))
    v03v = _toy_verdict_from_draws(b03["day"], p03)
    expected_weekday_p = -20.0
    maxdev_weekdays03 = max(abs(p03["p_d_raw"][d] - expected_weekday_p) for d in range(1, 6))
    _toy_checks_list(toy_checks, "toy03_uniform_weekday_change", maxdev_weekdays03 <= 1e-9,
                     f"max|weekday p_d +20|={maxdev_weekdays03:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy03_D_zero", abs(p03["D_raw"]) <= 1e-9 and max(max_abs_D03, max_abs_D03b) <= 1e-9,
                     f"D={p03['D_raw']:.3e}; day max|D|={max_abs_D03:.3e}; block max|D|={max_abs_D03b:.3e}",
                     "<=1e-9 both strata")
    _toy_checks_list(toy_checks, "toy03_verdict_uniform", v03v["effective_verdict"] == "uniform_weekday_fall",
                     v03v["effective_verdict"], "uniform_weekday_fall (both intervals [0,0])")
    cases_out["T03_uniform_weekday_fall"] = {
        "point": {"D_raw": p03["D_raw"], "p_TTh_raw": p03["p_TTh_raw"], "p_MonFri_raw": p03["p_MonFri_raw"],
                  "p_total_raw": p03["p_total_raw"]},
        "bootstrap_D_max_abs": {"day": max_abs_D03, "block": max_abs_D03b},
        "verdict": v03v["effective_verdict"],
    }

    # T04: calendar-composition composition effect: Tue/Wed/Thu distinct but same
    # values in both years; weekday date counts swap (Wed 52->53, Thu 53->52).
    # p_d=0 everywhere, but full-window group means differ slightly because the
    # per-dow calendar counts differ; trimmed window has 52 dates per dow -> D_trim=0.
    v04 = {1: 1000.0, 2: 1000.0, 3: 1100.0, 4: 1200.0, 5: 1000.0, 6: 500.0, 7: 500.0}
    s04_09 = make_toy_stats(2009, v04)
    s04_14 = make_toy_stats(2014, v04)
    p04 = compute_point_stats(s04_09, s04_14)
    b04 = bootstrap_pair(s04_09, s04_14)
    exp_D04 = 100.0 * (172700.0 / 172800.0 - 1.0)  # M_TTh: (52*1000+53*1100+52*1200)/(52*1000+52*1100+53*1200)
    day_dev04 = float(np.max(np.abs(b04["day"]["D"] - exp_D04)))
    blk_dev04 = float(np.max(np.abs(b04["block"]["D"] - 0.0)))
    trim04 = compute_trimmed_stats(p04,
                                   build_year_stats(s04_09["dates"][:364], s04_09["births_by_date"][:364], 2009, "toy"),
                                   build_year_stats(s04_14["dates"][:364], s04_14["births_by_date"][:364], 2014, "toy"))
    v04v = apply_verdict(p04["D_raw"],
                         float(np.min(b04["day"]["D"])), float(np.max(b04["day"]["D"])),
                         float(np.min(b04["block"]["D"])), float(np.max(b04["block"]["D"])))
    _toy_checks_list(toy_checks, "toy04_p_d_all_zero", max(abs(p04["p_d_raw"][d]) for d in DAY_LIST) <= 1e-9,
                     f"max|p_d|={max(abs(p04['p_d_raw'][d]) for d in DAY_LIST):.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy04_composition_D_expected", abs(p04["D_raw"] - exp_D04) <= 1e-9,
                     f"D={p04['D_raw']:.10f} vs hand D={exp_D04:.10f}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy04_day_bootstrap_constant", day_dev04 <= 1e-9,
                     f"day dev={day_dev04:.3e}", "<=1e-9")
    _toy_checks_list(toy_checks, "toy04_block_bootstrap_trimmed_zero", blk_dev04 <= 1e-9,
                     f"block dev={blk_dev04:.3e}", "<=1e-9 (trimmed window all 52/dow)")
    _toy_checks_list(toy_checks, "toy04_trimmed_D_diff", abs(trim04["trimmed_minus_full"]["D_trim_minus_full"] - (0.0 - exp_D04)) <= 1e-9,
                     f"trimmed D={trim04['trimmed_point_stats']['D_raw']:.3e}; trim-full={trim04['trimmed_minus_full']['D_trim_minus_full']:.3e}",
                     "trimmed D=0, trim-full=+0.05787")
    _toy_checks_list(toy_checks, "toy04_verdict_cannot_tell_strata_disagree",
                     v04v["effective_verdict"] == "cannot_tell" and b04["day"]["D"][0] < 0 and b04["block"]["D"][0] == 0.0,
                     f"verdict={v04v['effective_verdict']} clause={v04v['verdict_clause_id']}", "cannot_tell via strata disagree")
    cases_out["T04_composition_swap_distinct_TTh"] = {
        "point": {"D_raw": p04["D_raw"], "p_TTh_raw": p04["p_TTh_raw"], "p_MonFri_raw": p04["p_MonFri_raw"]},
        "trimmed_D_raw": trim04["trimmed_point_stats"]["D_raw"],
        "bootstrap_D": {"day_raw": float(b04["day"]["D"][0]), "block_raw": float(b04["block"]["D"][0])},
        "verdict": v04v["effective_verdict"],
    }

    # Synthetic verdict-branch cases (inputs in percentage points).
    branch_inputs = [
        ("case01_both_below_D_le_minus1", -2.0, -2.5, -1.5, -3.0, -1.0, "weekday_specific_fall"),
        ("case02_both_contain_zero", -3.0, -4.0, 0.5, -2.0, 1.0, "uniform_weekday_fall"),
        ("case03_D_above_threshold_both_below", -0.5, -1.0, -0.2, -0.9, -0.1, "cannot_tell"),
        ("case04_day_below_block_contains", -2.0, -2.5, -1.5, -1.0, 0.5, "cannot_tell"),
        ("case05_day_contains_block_below", -2.0, -3.0, 0.2, -2.5, -1.2, "cannot_tell"),
        ("case06_D_exact_minus1_both_below", -1.0, -1.5, -0.6, -1.4, -0.7, "weekday_specific_fall"),
        ("case07_day_hi_zero_boundary_block_below", -1.0, -1.8, 0.0, -1.4, -0.7, "cannot_tell"),
        ("case08_D_positive_but_intervals_below", 0.5, -1.0, -0.1, -0.8, -0.2, "cannot_tell"),
        ("case09_D_positive_both_above", 0.5, 0.1, 0.8, 0.2, 0.9, "cannot_tell"),
        ("case10_one_interval_above_other_below", -2.0, -2.5, -1.5, 0.2, 0.9, "cannot_tell"),
        ("case11_day_contains_block_above", -2.0, -3.0, 0.5, 0.2, 0.9, "cannot_tell"),
        ("case12_positive_D_both_contain_zero", 0.5, -0.5, 0.8, -0.3, 1.0, "uniform_weekday_fall"),
        ("case13_both_contain_zero_D_below_minus1", -2.0, -3.0, 0.0, -1.5, 0.5, "uniform_weekday_fall"),
        ("case14_block_hi_exactly_zero_day_below", -2.0, -2.6, -1.3, -1.3, 0.0, "cannot_tell"),
    ]
    branch_fail = 0
    for name, D, dlo, dhi, blo, bhi, exp in branch_inputs:
        app = apply_verdict(D, dlo, dhi, blo, bhi)
        match = app["effective_verdict"] == exp
        if not match:
            branch_fail += 1
        verdict_cases_out.append({
            "name": name,
            "inputs": {"D_point": D, "day_lo": dlo, "day_hi": dhi, "block_lo": blo, "block_hi": bhi},
            "expected_label": exp,
            "applied_label": app["effective_verdict"],
            "match": match,
            "clause_id": app["verdict_clause_id"],
            "booleans": app["booleans"],
            "day_level_only_label": app["day_level_only_label"],
            "block_level_only_label": app["block_level_only_label"],
        })
    _toy_checks_list(toy_checks, "toy_verdict_branch_cases", branch_fail == 0,
                     f"{len(branch_inputs)} cases, failures={branch_fail}",
                     "all expected labels match the literal clause precedence")

    all_pass = all(c["status"] == "PASS" for c in toy_checks)
    payload = {
        "toy_B": int(toy_B),
        "seed": SEED_DEFAULT,
        "toy_cases": cases_out,
        "verdict_branch_cases": verdict_cases_out,
        "toy_checks": toy_checks,
        "all_pass": all_pass,
        "toy_check_recorder_summary": toy_rec.summary_counts(),
    }
    return payload


# ---------------------------------------------------------------------------
# Stage 7: shuffled-birth placebo trials (seeds 101,202,303,404,505)
# ---------------------------------------------------------------------------

def run_placebo_trial(seed: int, sample_sdata: dict[int, dict[str, Any]],
                      layouts: dict[int, dict[str, Any]], B: int,
                      pt_observed: dict[str, Any]) -> dict[str, Any]:
    """Year-wise shuffle of births across date slots; same bootstrap code path."""
    rng = np.random.default_rng(seed)
    shuf_stats: dict[int, dict[str, Any]] = {}
    shuf_births: dict[int, np.ndarray] = {}
    preservation: dict[str, Any] = {}
    lengths = {}
    for y in (2009, 2014):
        orig = np.asarray(sample_sdata[y]["births_by_date"], dtype=np.float64)
        if orig.size != 365:
            raise ContractError(f"placebo shuffle needs 365 dates, got {orig.size}")
        perm = rng.permutation(365)
        shub = orig[perm]
        st = build_year_stats(list(sample_sdata[y]["dates"]), shub, y, source="shuffled")
        shuf_stats[y] = st
        shuf_births[y] = shub
        lengths[str(y)] = int(perm.size)
        preservation[str(y)] = {
            "total_preserved": bool(abs(st["total"] - sample_sdata[y]["total"]) <= 1e-9),
            "total_before": float(sample_sdata[y]["total"]), "total_after": float(st["total"]),
            "weekday_counts_preserved": bool(
                np.array_equal(st["counts_by_dow"], sample_sdata[y]["counts_by_dow"])
            ),
            "daily_multiset_preserved": bool(np.array_equal(np.sort(shub), np.sort(orig))),
            "n_dates_preserved": bool(st["n_dates"] == sample_sdata[y]["n_dates"]),
        }
    ptp = compute_point_stats(shuf_stats[2009], shuf_stats[2014])
    p_total_preserved = bool(abs(ptp["p_total_raw"] - pt_observed["p_total_raw"]) <= 1e-9)

    # Day-level bootstrap on shuffled births, fresh RNG per stratum per trial.
    m_day = bootstrap_day_draws(shuf_stats, SEED_DEFAULT, B)
    draws_day = derive_draws(m_day, weights_by_year(shuf_stats))
    # Seven-day-block bootstrap: 52 blocks x 7 from first 364 dates, same layout.
    bv_shuf = {}
    for y in (2009, 2014):
        pos = layouts[y]["pos_matrix"]
        bv_shuf[y] = shuf_births[y][pos]  # (52,7)
    m_blk = bootstrap_block_draws(bv_shuf, SEED_DEFAULT, B)
    draws_blk = derive_draws(m_blk, block_weights())

    day_s = summarize_bootstrap_stats(draws_day, ptp)
    blk_s = summarize_bootstrap_stats(draws_blk, ptp)
    verdict = apply_verdict(
        ptp["D_raw"],
        day_s["D"]["lo_raw"], day_s["D"]["hi_raw"],
        blk_s["D"]["lo_raw"], blk_s["D"]["hi_raw"],
    )
    both_contain_zero = bool(
        day_s["D"]["contains_zero"] and blk_s["D"]["contains_zero"]
    )
    near_zero = bool(both_contain_zero and verdict["effective_verdict"] != "weekday_specific_fall")
    anomaly = bool(verdict["effective_verdict"] == "weekday_specific_fall")

    def dow_point_map(raw: dict[int, float], nd=2, signed=True) -> dict[str, Any]:
        return {DOW_NAMES[d]: raw_display(raw[d], nd, signed=signed) for d in DAY_LIST}

    selected_keys = [
        "D", "p_TTh", "p_MonFri", "p_weekend", "p_weekday", "p_total", "delta",
    ] + [f"p_d_{DOW_NAMES[d]}" for d in DAY_LIST] + [f"e_d_{DOW_NAMES[d]}" for d in DAY_LIST]

    trial = {
        "seed": int(seed),
        "B": int(B),
        "bootstrap_seed": SEED_DEFAULT,
        "lengths": lengths,
        "preservation": preservation,
        "p_total_preserved_within_1e-9": p_total_preserved,
        "point": {
            "D_p_raw": ptp["D_raw"], "D_p_display": fmt(ptp["D_raw"], 2, signed=True),
            "p_TTh_p_raw": ptp["p_TTh_raw"], "p_TTh_p_display": fmt(ptp["p_TTh_raw"], 2, signed=True),
            "p_MonFri_p_raw": ptp["p_MonFri_raw"], "p_MonFri_p_display": fmt(ptp["p_MonFri_raw"], 2, signed=True),
            "p_weekend_p_raw": ptp["p_weekend_raw"], "p_weekend_p_display": fmt(ptp["p_weekend_raw"], 2, signed=True),
            "p_weekday_p_raw": ptp["p_weekday_raw"], "p_weekday_p_display": fmt(ptp["p_weekday_raw"], 2, signed=True),
            "p_total_p_raw": ptp["p_total_raw"], "p_total_p_display": fmt(ptp["p_total_raw"], 2, signed=True),
            "delta_p_raw": ptp["delta_raw"], "delta_p_display": fmt(ptp["delta_raw"], 2, signed=True),
            "p_d_p": dow_point_map(ptp["p_d_raw"], 2, signed=True),
            "e_d_p": dow_point_map(ptp["e_d_raw"], 2, signed=True),
        },
        "day_level": {k: day_s[k] for k in selected_keys},
        "seven_day_block": {k: blk_s[k] for k in selected_keys},
        "verdict": verdict,
        "both_strata_contain_zero": both_contain_zero,
        "near_zero": near_zero,
        "placebo_anomaly": anomaly,
        "n_draws": int(B),
        # Private draw arrays (kept for bootstrap_draws.npz / independent checks;
        # stripped before JSON serialisation by build_placebo_public_json).
        "draw_D_day": np.asarray(draws_day["D"], dtype=np.float64).copy(),
        "draw_D_block": np.asarray(draws_blk["D"], dtype=np.float64).copy(),
    }
    return trial


def summarize_placebo_trials(trials: list[dict[str, Any]], observed_D_raw: float) -> dict[str, Any]:
    absD = [abs(t["point"]["D_p_raw"]) for t in trials]
    median_abs = float(np.median(absD))
    max_abs = float(np.max(absD))
    all_near_zero = all(t["near_zero"] for t in trials)
    all_both_zero = all(t["both_strata_contain_zero"] for t in trials)
    any_weekday_specific = any(t["verdict"]["effective_verdict"] == "weekday_specific_fall" for t in trials)
    any_interval_excludes = any(
        t["day_level"]["D"]["excludes_zero"] or t["seven_day_block"]["D"]["excludes_zero"]
        for t in trials
    )
    all_positive_large = all(t["point"]["D_p_raw"] >= 1.0 for t in trials)
    inconclusive = bool(
        (not all_both_zero) or any_weekday_specific or all_positive_large
    )
    return {
        "trial_count": len(trials),
        "seeds": [t["seed"] for t in trials],
        "D_p_point_raw_by_seed": [t["point"]["D_p_raw"] for t in trials],
        "median_abs_D_p_raw": median_abs,
        "median_abs_D_p_display": fmt(median_abs, 2),
        "max_abs_D_p_raw": max_abs,
        "max_abs_D_p_display": fmt(max_abs, 2),
        "observed_abs_D_raw": abs(observed_D_raw),
        "observed_abs_D_display": fmt(abs(observed_D_raw), 2),
        "all_trials_both_strata_contain_zero": all_both_zero,
        "all_trials_near_zero": all_near_zero,
        "any_trial_weekday_specific_fall": any_weekday_specific,
        "any_interval_excludes_zero": any_interval_excludes,
        "placebo_anomaly": any_weekday_specific,
        "all_point_placebos_positive_and_large": all_positive_large,
        "inconclusive": inconclusive,
        "near_zero_reading": (
            "All five placebo trials must have both strata 95% intervals "
            "containing zero so none is labelled weekday_specific_fall; "
            "no per-trial |D_p|<1.0 hard cut is imposed."
        ),
    }


# ---------------------------------------------------------------------------
# Optional secondary diagnostics: alt seed and reproducibility
# ---------------------------------------------------------------------------

def reproducibility_rerun_check(observed_day: dict[str, Any], observed_block: dict[str, Any],
                                sample_stats: dict[int, dict[str, Any]],
                                sample_bv: dict[int, np.ndarray], seed: int, B: int) -> dict[str, Any]:
    """Rerun both strata with the same seed/B and compare every derived array."""
    m_day2 = bootstrap_day_draws(sample_stats, seed, B)
    dd2 = derive_draws(m_day2, weights_by_year(sample_stats))
    m_blk2 = bootstrap_block_draws(sample_bv, seed, B)
    db2 = derive_draws(m_blk2, block_weights())

    keys = ["D", "p_d", "e_d", "p_TTh", "p_MonFri", "p_weekend", "p_weekday",
            "p_total", "G_2009", "G_2014", "delta", "C_E", "C_W", "interaction",
            "share_E", "share_W", "recovery"]
    maxdiff = 0.0
    identical = True
    compared = []
    for stratum_name, obs, new in (("day_level", observed_day, dd2),
                                   ("seven_day_block", observed_block, db2)):
        for k in keys:
            a = np.asarray(obs[k], dtype=np.float64)
            b_ = np.asarray(new[k], dtype=np.float64)
            same = bool(np.array_equal(a, b_)) if a.shape == b_.shape else False
            if a.shape == b_.shape:
                diff = float(np.max(np.abs(a - b_))) if a.size else 0.0
            else:
                diff = float("inf")
            maxdiff = max(maxdiff, diff)
            identical = identical and same
            compared.append({"stratum": stratum_name, "key": k, "identical": same,
                             "max_abs_diff_raw": diff})
    return {
        "seed": seed, "B": B,
        "all_arrays_identical": identical,
        "max_abs_diff_raw": maxdiff,
        "keys_compared": keys,
        "n_comparisons": len(compared),
        "comparisons": compared,
        "note": "same-code-path rerun with fresh default_rng(seed); byte/array identical expected",
    }


def alt_seed_sensitivity(sample_stats: dict[int, dict[str, Any]],
                         sample_bv: dict[int, np.ndarray], pt: dict[str, Any],
                         B: int, main_verdict: str) -> dict[str, Any]:
    """Optional alt-seed 12346 check; never tune back; verdict label must be unchanged."""
    seed = ALT_SEED
    m_day = bootstrap_day_draws(sample_stats, seed, B)
    dd = derive_draws(m_day, weights_by_year(sample_stats))
    m_blk = bootstrap_block_draws(sample_bv, seed, B)
    db = derive_draws(m_blk, block_weights())
    dayD = summarize_draws(dd["D"], pt["D_raw"], 2, signed=True)
    blkD = summarize_draws(db["D"], pt["D_raw"], 2, signed=True)
    verdict = apply_verdict(pt["D_raw"], dayD["lo_raw"], dayD["hi_raw"],
                            blkD["lo_raw"], blkD["hi_raw"])
    return {
        "seed": seed, "B": B,
        "D_point_raw": pt["D_raw"],
        "day_level_D": dayD,
        "seven_day_block_D": blkD,
        "verdict": verdict,
        "verdict_label": verdict["effective_verdict"],
        "main_verdict": main_verdict,
        "verdict_unchanged": verdict["effective_verdict"] == main_verdict,
        "note": "optional alt-seed sensitivity; endpoints reported; no tuning back",
    }


# ---------------------------------------------------------------------------
# Output builders: raw + rounded display alongside each other
# ---------------------------------------------------------------------------

def dow_raw_map(raw: dict[int, float]) -> dict[str, float]:
    return {DOW_NAMES[d]: float(raw[d]) for d in DAY_LIST}


def dow_display_map(raw: dict[int, float], nd: int = 2, signed: bool = False) -> dict[str, str]:
    return {DOW_NAMES[d]: fmt(raw[d], nd, signed=signed) for d in DAY_LIST}


def point_json(pt: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe point-estimate payload with dow-name keys and raw floats."""
    groups = {}
    for g in GROUP_ORDER:
        gg = pt["groups"][g]
        groups[g] = {
            "dow_members": gg["dow_members"],
            "dow_member_labels": gg["dow_member_labels"],
            "n_dates_2009": gg["n_dates_2009"],
            "n_dates_2014": gg["n_dates_2014"],
            "births_2009": gg["births_2009"],
            "births_2014": gg["births_2014"],
            "M2009_raw": gg["M2009_raw"],
            "M2009_display": fmt(gg["M2009_raw"], 1),
            "M2014_raw": gg["M2014_raw"],
            "M2014_display": fmt(gg["M2014_raw"], 1),
            "p_group_raw": gg["p_group_raw"],
            "p_group_display": fmt(gg["p_group_raw"], 2, signed=True),
        }
    return {
        "m_2009": dow_raw_map(pt["m_2009"]),
        "m_2009_display": dow_display_map(pt["m_2009"], 1),
        "m_2014": dow_raw_map(pt["m_2014"]),
        "m_2014_display": dow_display_map(pt["m_2014"], 1),
        "p_d_raw": dow_raw_map(pt["p_d_raw"]),
        "p_d_display": dow_display_map(pt["p_d_raw"], 2, signed=True),
        "e_d_raw": dow_raw_map(pt["e_d_raw"]),
        "e_d_display": dow_display_map(pt["e_d_raw"], 2, signed=True),
        "p_total_raw": pt["p_total_raw"],
        "p_total_display": fmt(pt["p_total_raw"], 2, signed=True),
        "k_raw": pt["k_raw"],
        "k_display": fmt(pt["k_raw"], 5),
        "total_2009": pt["total_2009"],
        "total_2014": pt["total_2014"],
        "groups": groups,
        "D_raw": pt["D_raw"],
        "D_display": fmt(pt["D_raw"], 2, signed=True),
        "p_TTh_raw": pt["p_TTh_raw"],
        "p_TTh_display": fmt(pt["p_TTh_raw"], 2, signed=True),
        "p_MonFri_raw": pt["p_MonFri_raw"],
        "p_MonFri_display": fmt(pt["p_MonFri_raw"], 2, signed=True),
        "p_weekend_raw": pt["p_weekend_raw"],
        "p_weekend_display": fmt(pt["p_weekend_raw"], 2, signed=True),
        "p_weekday_raw": pt["p_weekday_raw"],
        "p_weekday_display": fmt(pt["p_weekday_raw"], 2, signed=True),
        "W2009_raw": pt["W2009_raw"], "W2009_display": fmt(pt["W2009_raw"], 1),
        "E2009_raw": pt["E2009_raw"], "E2009_display": fmt(pt["E2009_raw"], 1),
        "W2014_raw": pt["W2014_raw"], "W2014_display": fmt(pt["W2014_raw"], 1),
        "E2014_raw": pt["E2014_raw"], "E2014_display": fmt(pt["E2014_raw"], 1),
        "G2009_raw": pt["G2009_raw"], "G2009_display": fmt(pt["G2009_raw"], 2),
        "G2014_raw": pt["G2014_raw"], "G2014_display": fmt(pt["G2014_raw"], 2),
        "delta_raw": pt["delta_raw"], "delta_display": fmt(pt["delta_raw"], 2, signed=True),
        "G_E_raw": pt["G_E_raw"], "G_E_display": fmt(pt["G_E_raw"], 2),
        "C_E_raw": pt["C_E_raw"], "C_E_display": fmt(pt["C_E_raw"], 2, signed=True),
        "G_W_raw": pt["G_W_raw"], "G_W_display": fmt(pt["G_W_raw"], 2),
        "C_W_raw": pt["C_W_raw"], "C_W_display": fmt(pt["C_W_raw"], 2, signed=True),
        "interaction_raw": pt["interaction_raw"],
        "interaction_display": fmt(pt["interaction_raw"], 4, signed=True),
        "share_E_raw": pt["share_E_raw"], "share_E_display": fmt(pt["share_E_raw"], 3, signed=True),
        "share_W_raw": pt["share_W_raw"], "share_W_display": fmt(pt["share_W_raw"], 3),
        "recovery_raw": pt["recovery_raw"], "recovery_display": fmt(pt["recovery_raw"], 3),
    }


def flatten_summary(row: dict[str, Any], prefix: str, s: dict[str, Any]) -> dict[str, Any]:
    """Flatten one bootstrap summary into CSV columns for a row dict."""
    row[f"{prefix}_median_raw"] = s["median_raw"]
    row[f"{prefix}_median_display"] = s["median_display"]
    row[f"{prefix}_lo_raw"] = s["lo_raw"]
    row[f"{prefix}_lo_display"] = s["lo_display"]
    row[f"{prefix}_hi_raw"] = s["hi_raw"]
    row[f"{prefix}_hi_display"] = s["hi_display"]
    row[f"{prefix}_se_raw"] = s["se_raw"]
    row[f"{prefix}_se_display"] = s["se_display"]
    row[f"{prefix}_frac_negative_raw"] = s["frac_negative_raw"]
    row[f"{prefix}_frac_negative_display"] = s["frac_negative_display"]
    row[f"{prefix}_frac_positive_raw"] = s["frac_positive_raw"]
    row[f"{prefix}_frac_positive_display"] = s["frac_positive_display"]
    row[f"{prefix}_contains_zero"] = s["contains_zero"]
    row[f"{prefix}_excludes_zero"] = s["excludes_zero"]
    row[f"{prefix}_below_zero"] = s["below_zero"]
    row[f"{prefix}_above_zero"] = s["above_zero"]
    row[f"{prefix}_point_in_interval"] = s["point_in_interval"]
    row[f"{prefix}_quantile_order_ok"] = s["quantile_order_ok"]
    row[f"{prefix}_nan_count"] = s["nan_count"]
    row[f"{prefix}_inf_count"] = s["inf_count"]
    row[f"{prefix}_n_draws"] = s["n_draws"]
    return row


def build_year_means_rows(sample_stats: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    rows = []
    for y in (2009, 2014):
        s = sample_stats[y]
        gap = s["gap"]
        row: dict[str, Any] = {
            "year": y,
            "source": s["source"],
            "n_dates": int(s["n_dates"]),
            "n_weekday_dates": int(gap["n_weekday_dates"]),
            "n_weekend_dates": int(gap["n_weekend_dates"]),
            "weekday_total": int(gap["weekday_total"]),
            "weekend_total": int(gap["weekend_total"]),
            "total_births": int(s["total"]),
            "W_raw": gap["W_raw"], "W_display": fmt(gap["W_raw"], 1),
            "E_raw": gap["E_raw"], "E_display": fmt(gap["E_raw"], 1),
            "W_minus_E_raw": gap["W_raw"] - gap["E_raw"],
            "G_raw": gap["G_raw"], "G_display": fmt(gap["G_raw"], 2),
            "weekday_sd_ddof0_raw": s["weekday_sd"]["sd_ddof0_raw"],
            "weekday_sd_ddof0_display": fmt(s["weekday_sd"]["sd_ddof0_raw"], 1),
            "weekday_sd_ddof1_raw": s["weekday_sd"]["sd_ddof1_raw"],
            "weekday_sd_ddof1_display": fmt(s["weekday_sd"]["sd_ddof1_raw"], 1),
            "weekday_se_ddof0_raw": s["weekday_se_ddof0_raw"],
            "weekday_se_ddof0_display": fmt(s["weekday_se_ddof0_raw"], 1),
            "weekday_se_ddof1_raw": s["weekday_se_ddof1_raw"],
            "weekday_se_ddof1_display": fmt(s["weekday_se_ddof1_raw"], 1),
            "weekend_sd_ddof0_raw": s["weekend_sd"]["sd_ddof0_raw"],
            "weekend_sd_ddof0_display": fmt(s["weekend_sd"]["sd_ddof0_raw"], 1),
            "weekend_sd_ddof1_raw": s["weekend_sd"]["sd_ddof1_raw"],
            "weekend_sd_ddof1_display": fmt(s["weekend_sd"]["sd_ddof1_raw"], 1),
            "weekend_se_ddof0_raw": s["weekend_se_ddof0_raw"],
            "weekend_se_ddof0_display": fmt(s["weekend_se_ddof0_raw"], 1),
            "weekend_se_ddof1_raw": s["weekend_se_ddof1_raw"],
            "weekend_se_ddof1_display": fmt(s["weekend_se_ddof1_raw"], 1),
            "weekday_minus_weekend_se_ddof0_raw": s["weekday_minus_weekend_se_ddof0_raw"],
            "weekday_minus_weekend_se_ddof0_display": fmt(s["weekday_minus_weekend_se_ddof0_raw"], 2),
            "weekday_minus_weekend_se_ddof1_raw": s["weekday_minus_weekend_se_ddof1_raw"],
            "weekday_minus_weekend_se_ddof1_display": fmt(s["weekday_minus_weekend_se_ddof1_raw"], 2),
        }
        for dow in DAY_LIST:
            row[f"n_{DOW_NAMES[dow]}"] = int(s["counts_by_dow"][dow - 1])
        rows.append(row)
    cols = list(rows[0].keys())
    return rows, cols


def build_weekday_change_rows(pt: dict[str, Any], day_s: dict[str, Any],
                              blk_s: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    rows = []
    expected_sign = {1: "positive", 2: "negative", 3: "negative", 4: "negative",
                     5: "positive", 6: "positive", 7: "positive"}
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        name_tag = f"p_d_{name}"
        row: dict[str, Any] = {
            "weekday": name,
            "dow": d,
            "n_dates_2009": int(pt["counts_by_dow_2009"][d - 1]),
            "n_dates_2014": int(pt["counts_by_dow_2014"][d - 1]),
        }
        row["m2009_raw"] = pt["m_2009"][d]
        row["m2009_display"] = fmt(pt["m_2009"][d], 1)
        row["m2014_raw"] = pt["m_2014"][d]
        row["m2014_display"] = fmt(pt["m_2014"][d], 1)
        row["p_d_point_raw"] = pt["p_d_raw"][d]
        row["p_d_point_display"] = fmt(pt["p_d_raw"][d], 2, signed=True)
        flatten_summary(row, "p_d_day", day_s[name_tag])
        flatten_summary(row, "p_d_block", blk_s[name_tag])
        row["e_d_point_raw"] = pt["e_d_raw"][d]
        row["e_d_point_display"] = fmt(pt["e_d_raw"][d], 2, signed=True)
        flatten_summary(row, "e_d_day", day_s[f"e_d_{name}"])
        flatten_summary(row, "e_d_block", blk_s[f"e_d_{name}"])
        sign = "negative" if pt["e_d_raw"][d] < 0 else ("positive" if pt["e_d_raw"][d] > 0 else "zero")
        row["e_d_sign"] = sign
        row["e_d_matches_expected_sign"] = bool(sign == expected_sign[d])
        row["e_d_expected_anchor"] = EXPECTED_E_D[d]
        rows.append(row)
    cols = list(rows[0].keys())
    return rows, cols


def build_group_change_rows(pt: dict[str, Any], day_s: dict[str, Any],
                            blk_s: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    rows = []
    for g in GROUP_ORDER:
        gg = pt["groups"][g]
        summ_key = f"p_{g}"
        row: dict[str, Any] = {
            "group": g,
            "dow_member_labels": gg["dow_member_labels"],
            "dow_members": str(gg["dow_members"]),
            "n_dates_2009": gg["n_dates_2009"],
            "n_dates_2014": gg["n_dates_2014"],
            "counts_equal_across_years": bool(gg["n_dates_2009"] == gg["n_dates_2014"]),
            "births_2009": gg["births_2009"],
            "births_2014": gg["births_2014"],
            "M2009_raw": gg["M2009_raw"], "M2009_display": fmt(gg["M2009_raw"], 1),
            "M2014_raw": gg["M2014_raw"], "M2014_display": fmt(gg["M2014_raw"], 1),
            "p_group_point_raw": gg["p_group_raw"],
            "p_group_point_display": fmt(gg["p_group_raw"], 2, signed=True),
        }
        flatten_summary(row, "p_group_day", day_s[summ_key])
        flatten_summary(row, "p_group_block", blk_s[summ_key])
        rows.append(row)
    cols = list(rows[0].keys())
    return rows, cols


def build_protocol_info(B: int, seed: int, sample_meta: dict[str, Any],
                        layouts: dict[int, dict[str, Any]]) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "B": int(B),
        "percentiles": [PCT_LOW, PCT_HIGH],
        "percentile_method": "numpy.percentile linear interpolation (default)",
        "SE_ddof": 1,
        "point_estimates_reported_separately_from_draw_medians": True,
        "item_id": "ISO date YYYY-MM-DD",
        "sample_n_items": 730,
        "harmonized_rows_context": 7670,
        "k_folds": 1,
        "fold_rule": "SHA-256('<seed>:<item id>') modulo 1 = 0 for k=1",
        "fold_value_verified": 0,
        "processing_order": "ascending SHA-256('<seed>:<item id>')",
        "rng": "numpy.random.default_rng, fresh instance per stratum (and per placebo trial stratum)",
        "rng_draw_order": {
            "day_level": (
                "fresh default_rng(seed); year order (2009, 2014); within each year dow 1..7; "
                "idx = rng.integers(0, n_dow_year, size=(B, n_dow_year)); "
                "m_draw[y, dow] = vals_by_dow[y, dow][idx].mean(axis=1); "
                "vals are births in ascending calendar-date order for that dow"
            ),
            "seven_day_block": (
                "fresh default_rng(seed); year order (2009, 2014); one idx_y = rng.integers(0, 52, "
                "size=(B, 52)) drawn once per year and shared across all dow columns; "
                "m_draw[y][dow] = bv_y[idx_y, dow].mean(axis=1)"
            ),
        },
        "day_level_strata": {
            "resampling_unit": "calendar dates with replacement within each year and weekday category",
            "n_by_dow_2009": [int(x) for x in sample_meta["n_by_dow_2009"]],
            "n_by_dow_2014": [int(x) for x in sample_meta["n_by_dow_2014"]],
            "n_weekday_dates": {"2009": 261, "2014": 261},
            "n_weekend_dates": {"2009": 104, "2014": 104},
            "TTh_dates": {"2009": 157, "2014": 157},
            "MonFri_dates": {"2009": 104, "2014": 104},
            "group_weights": (
                "date-weighted with actual calendar counts n_by[y][d]; "
                "M_g_draw(y,g) = sum_{d in g} n_by[y][d]*m_draw[y][d] / sum_{d in g} n_by[y][d]"
            ),
            "year_total_draw": "total_draw[y] = sum_d n_by[y][d]*m_draw[y][d]",
        },
        "seven_day_block_strata": {
            "resampling_unit": (
                "seven-day blocks of 7 consecutive dates; 52 blocks per year; "
                "whole blocks resampled with replacement; one block index per sampled block"
            ),
            "window": "first 364 dates per year (January 1 through December 30); December 31 dropped",
            "drop": {
                "2009": "2009-12-31 dow=4 Thursday",
                "2014": "2014-12-31 dow=3 Wednesday",
            },
            "n_blocks": 52, "block_size": 7,
            "dates_per_year_per_draw": 364,
            "dates_per_dow_per_draw": 52,
            "weekday_dates_per_draw": 260,
            "weekend_dates_per_draw": 104,
            "TTh_dates_per_draw": 156,
            "MonFri_dates_per_draw": 104,
            "weights_per_dow": 52,
            "block_dow_occurrences": "each block contains dow 1..7 exactly once",
            "note": (
                "reimplemented from the shared protocol wording (dropped Dec 31); "
                "does not import dep1's trailing-Dec31 block routine"
            ),
        },
        "strata_labels": ["day_level", "seven_day_block"],
        "no_seed_hunting": True,
        "reproducibility_note": (
            "fresh default_rng(seed) per stratum; rerunning the same code path with the "
            "same seed/B reproduces identical draw arrays (verified in checks)"
        ),
    }


def build_bootstrap_summary(protocol: dict[str, Any], pt: dict[str, Any],
                            day_s: dict[str, Any], blk_s: dict[str, Any]) -> dict[str, Any]:
    nan_day = int(sum(s["nan_count"] + s["inf_count"] for s in day_s.values()))
    nan_blk = int(sum(s["nan_count"] + s["inf_count"] for s in blk_s.values()))
    finite_day = all(s["all_finite"] for s in day_s.values())
    finite_blk = all(s["all_finite"] for s in blk_s.values())
    order_day = all(s["quantile_order_ok"] for s in day_s.values())
    order_blk = all(s["quantile_order_ok"] for s in blk_s.values())
    return {
        "protocol": protocol,
        "point_estimates": point_json(pt),
        "day_level": day_s,
        "seven_day_block": blk_s,
        "nan_counts": {
            "day_level_total": nan_day,
            "seven_day_block_total": nan_blk,
            "day_level_summary_count": len(day_s),
            "seven_day_block_summary_count": len(blk_s),
        },
        "all_finite": bool(finite_day and finite_blk),
        "quantile_order_all_ok": bool(order_day and order_blk),
        "summary_scope_note": (
            "each summary reports point estimate separately from draw median; "
            "95% intervals are 2.5th/97.5th percentiles; SE is std ddof=1; "
            "contains_zero = lo<=0<=hi; below_zero = hi<0; above_zero = lo>0"
        ),
    }


def build_uniform_baseline_rows(pt: dict[str, Any], ub: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    k = ub["k_raw"]
    p_total = pt["p_total_raw"]
    rows: list[dict[str, Any]] = []

    def add_row(row_type: str, metric: str, weekday: str, dow: int | None,
                observed: float, predicted: float,
                pred_m2014: float | None = None,
                obs_nd: int = 2, signed_obs: bool = True) -> None:
        resid = observed - predicted
        rows.append({
            "row_type": row_type,
            "metric": metric,
            "weekday": weekday,
            "dow": dow if dow is not None else "",
            "observed_raw": float(observed),
            "observed_display": fmt(observed, obs_nd, signed=signed_obs),
            "predicted_raw": float(predicted),
            "predicted_display": fmt(predicted, obs_nd, signed=signed_obs),
            "residual_observed_minus_predicted_raw": float(resid),
            "residual_display": fmt(resid, obs_nd, signed=True),
            "uniform_match": bool(abs(resid) <= 1e-9),
            "k_raw": float(k),
            "k_display": fmt(k, 5),
            "predicted_scaled_m2014_raw": float(pred_m2014) if pred_m2014 is not None else "",
            "predicted_scaled_m2014_display": fmt(pred_m2014, 1) if pred_m2014 is not None else "",
        })

    # Scaling factor row.
    add_row("baseline", "k = total2014/total2009", "", None, k, k, obs_nd=5, signed_obs=False)
    # Total percent change baseline row.
    add_row("baseline", "p_total", "", None, p_total, ub["predicted_p_total_raw"], obs_nd=2, signed_obs=True)
    # Per-weekday p_d and e_d rows.
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        add_row("weekday_p_d", "p_d", name, d,
                pt["p_d_raw"][d], ub["predicted_p_d"][d],
                pred_m2014=ub["predicted_m2014"][d], obs_nd=2, signed_obs=True)
        add_row("weekday_e_d", "e_d", name, d,
                pt["e_d_raw"][d], ub["predicted_e_d"][d],
                pred_m2014=None, obs_nd=2, signed_obs=True)
    # Group percent changes under uniform scaling.
    for g in GROUP_ORDER:
        add_row("group_p", f"p_group_{g}", g, None,
                pt["groups"][g]["p_group_raw"], ub["predicted_p_groups"][g],
                pred_m2014=k * pt["groups"][g]["M2009_raw"], obs_nd=2, signed_obs=True)
    # D, delta, G2014 baseline rows.
    add_row("contrast", "D = p_TTh - p_MonFri", "", None,
            pt["D_raw"], ub["predicted_D_raw"], obs_nd=2, signed_obs=True)
    add_row("contrast", "delta = G2014 - G2009", "", None,
            pt["delta_raw"], ub["predicted_delta_raw"], obs_nd=2, signed_obs=True)
    add_row("contrast", "G2014", "", None,
            pt["G2014_raw"], ub["predicted_G2014_raw"], obs_nd=2, signed_obs=False)
    cols = list(rows[0].keys())
    return rows, cols


def build_uniform_baseline_json(pt: dict[str, Any], ub: dict[str, Any]) -> dict[str, Any]:
    expected_pd_equal_p_total = max(abs(ub["predicted_p_d"][d] - pt["p_total_raw"]) for d in DAY_LIST)
    expected_ed_zero = max(abs(ub["predicted_e_d"][d]) for d in DAY_LIST)
    return {
        "definition": (
            "uniform proportional-decline null: every date scaled by "
            "k = total_births_2014/total_births_2009; predicted p_d = p_total for every weekday, "
            "predicted e_d = 0, predicted D = 0, predicted G2014 = G2009, predicted delta = 0"
        ),
        "k_raw": ub["k_raw"], "k_display": fmt(ub["k_raw"], 5),
        "p_total_observed_raw": pt["p_total_raw"],
        "p_total_observed_display": fmt(pt["p_total_raw"], 2, signed=True),
        "predicted_m2014_raw": {DOW_NAMES[d]: ub["predicted_m2014"][d] for d in DAY_LIST},
        "predicted_m2014_display": {DOW_NAMES[d]: fmt(ub["predicted_m2014"][d], 1) for d in DAY_LIST},
        "predicted_p_d_raw": {DOW_NAMES[d]: ub["predicted_p_d"][d] for d in DAY_LIST},
        "predicted_p_d_display": {DOW_NAMES[d]: fmt(ub["predicted_p_d"][d], 2, signed=True) for d in DAY_LIST},
        "predicted_e_d_raw": {DOW_NAMES[d]: ub["predicted_e_d"][d] for d in DAY_LIST},
        "predicted_e_d_display": {DOW_NAMES[d]: fmt(ub["predicted_e_d"][d], 2, signed=True) for d in DAY_LIST},
        "predicted_p_groups_raw": ub["predicted_p_groups"],
        "predicted_p_groups_display": {g: fmt(ub["predicted_p_groups"][g], 2, signed=True) for g in GROUP_ORDER},
        "predicted_D_raw": ub["predicted_D_raw"],
        "predicted_D_display": fmt(ub["predicted_D_raw"], 2, signed=True),
        "predicted_W2014_raw": ub["predicted_W2014_raw"],
        "predicted_E2014_raw": ub["predicted_E2014_raw"],
        "predicted_G2014_raw": ub["predicted_G2014_raw"],
        "predicted_G2014_display": fmt(ub["predicted_G2014_raw"], 2),
        "predicted_delta_raw": ub["predicted_delta_raw"],
        "predicted_delta_display": fmt(ub["predicted_delta_raw"], 2, signed=True),
        "observed_vs_predicted": {
            "p_d_max_abs_residual_raw": max(abs(pt["p_d_raw"][d] - ub["predicted_p_d"][d]) for d in DAY_LIST),
            "e_d_max_abs_residual_raw": max(abs(pt["e_d_raw"][d] - ub["predicted_e_d"][d]) for d in DAY_LIST),
            "D_observed_minus_predicted_raw": pt["D_raw"] - ub["predicted_D_raw"],
            "delta_observed_minus_predicted_raw": pt["delta_raw"] - ub["predicted_delta_raw"],
            "G2014_observed_minus_predicted_raw": pt["G2014_raw"] - ub["predicted_G2014_raw"],
        },
        "identity_check": {
            "max_abs_predicted_p_d_minus_p_total_raw": float(expected_pd_equal_p_total),
            "max_abs_predicted_e_d_raw": float(expected_ed_zero),
            "predicted_D_raw": float(ub["predicted_D_raw"]),
            "predicted_delta_raw": float(ub["predicted_delta_raw"]),
            "predicted_G2014_equals_G2009_abs_diff": float(abs(ub["predicted_G2014_raw"] - pt["G2009_raw"])),
        },
    }


def build_e_d_sign_summary(pt: dict[str, Any], day_s: dict[str, Any],
                           blk_s: dict[str, Any]) -> dict[str, Any]:
    expected = {1: "positive", 2: "negative", 3: "negative", 4: "negative",
                5: "positive", 6: "positive", 7: "positive"}
    weekdays = {}
    all_match = True
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        val = pt["e_d_raw"][d]
        sign = "negative" if val < 0 else ("positive" if val > 0 else "zero")
        match = sign == expected[d]
        all_match = all_match and match
        ds = day_s[f"e_d_{name}"]
        bs = blk_s[f"e_d_{name}"]
        weekdays[name] = {
            "dow": d,
            "e_d_point_raw": float(val),
            "e_d_point_display": fmt(val, 2, signed=True),
            "expected_sign": expected[d],
            "sign": sign,
            "matches_expected_sign": match,
            "day_level_contains_zero": ds["contains_zero"],
            "day_level_excludes_zero": ds["excludes_zero"],
            "day_level_below_zero": ds["below_zero"],
            "day_level_above_zero": ds["above_zero"],
            "day_level_lo_raw": ds["lo_raw"], "day_level_lo_display": ds["lo_display"],
            "day_level_hi_raw": ds["hi_raw"], "day_level_hi_display": ds["hi_display"],
            "day_level_median_raw": ds["median_raw"], "day_level_median_display": ds["median_display"],
            "day_level_se_raw": ds["se_raw"], "day_level_se_display": ds["se_display"],
            "block_contains_zero": bs["contains_zero"],
            "block_excludes_zero": bs["excludes_zero"],
            "block_below_zero": bs["below_zero"],
            "block_above_zero": bs["above_zero"],
            "block_lo_raw": bs["lo_raw"], "block_lo_display": bs["lo_display"],
            "block_hi_raw": bs["hi_raw"], "block_hi_display": bs["hi_display"],
            "block_median_raw": bs["median_raw"], "block_median_display": bs["median_display"],
            "block_se_raw": bs["se_raw"], "block_se_display": bs["se_display"],
        }
    return {
        "auxiliary": True,
        "verdict_driving": False,
        "note": (
            "e_d = p_d - p_total are auxiliary excess percent-change readouts; their intervals "
            "are reported but never classify uniform_weekday_fall or any verdict; "
            "uniform_weekday_fall is classified from the D interval rule alone"
        ),
        "expected_sign_pattern": {DOW_NAMES[d]: expected[d] for d in DAY_LIST},
        "all_signs_match_expected": all_match,
        "weekdays": weekdays,
    }


def build_decomposition_context(pt: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": "descriptive fixed-2009 gap decomposition context only; not verdict-driving",
        "base_year": 2009,
        "G2009_raw": pt["G2009_raw"], "G2009_display": fmt(pt["G2009_raw"], 2),
        "G2014_raw": pt["G2014_raw"], "G2014_display": fmt(pt["G2014_raw"], 2),
        "delta_raw": pt["delta_raw"], "delta_display": fmt(pt["delta_raw"], 2, signed=True),
        "G_E_raw": pt["G_E_raw"], "G_E_display": fmt(pt["G_E_raw"], 2),
        "C_E_raw": pt["C_E_raw"], "C_E_display": fmt(pt["C_E_raw"], 2, signed=True),
        "G_W_raw": pt["G_W_raw"], "G_W_display": fmt(pt["G_W_raw"], 2),
        "C_W_raw": pt["C_W_raw"], "C_W_display": fmt(pt["C_W_raw"], 2, signed=True),
        "interaction_raw": pt["interaction_raw"],
        "interaction_display": fmt(pt["interaction_raw"], 4, signed=True),
        "share_E_raw": pt["share_E_raw"], "share_E_display": fmt(pt["share_E_raw"], 3, signed=True),
        "share_W_raw": pt["share_W_raw"], "share_W_display": fmt(pt["share_W_raw"], 3),
        "recovery_raw": pt["recovery_raw"], "recovery_display": fmt(pt["recovery_raw"], 3),
        "formulas": {
            "G": "100*(W-E)/W percent; W weekday births per weekday date; E weekend births per weekend date",
            "C_E": "100*(W_b - E_2014)/W_b - G_b (weekend-only what-if step)",
            "C_W": "100*(W_2014 - E_b)/W_2014 - G_b (weekday-only what-if step)",
            "delta": "G_2014 - G_b",
            "interaction": "delta - C_E - C_W",
            "share": "C/delta",
            "recovery": "(C_E + C_W)/delta",
        },
        "note": (
            "weekday-only share ~1.03 and weekend-only step ~+0.10 in this fixed-2009 anchor "
            "context; descriptive arithmetic, not the verdict"
        ),
    }


def build_verdict_payload(verdict_obj: dict[str, Any], pt: dict[str, Any],
                          day_s: dict[str, Any], blk_s: dict[str, Any],
                          decomposition: dict[str, Any],
                          uniform_json: dict[str, Any]) -> dict[str, Any]:
    payload = dict(verdict_obj)
    payload["verdict_driving_rule"] = "D and two strata intervals only"
    payload["e_d_sign_summary"] = build_e_d_sign_summary(pt, day_s, blk_s)
    payload["decomposition_context"] = decomposition
    payload["uniform_baseline_context"] = {
        "k_raw": uniform_json["k_raw"], "k_display": uniform_json["k_display"],
        "predicted_D_raw": uniform_json["predicted_D_raw"],
        "predicted_D_display": uniform_json["predicted_D_display"],
        "predicted_delta_raw": uniform_json["predicted_delta_raw"],
        "predicted_delta_display": uniform_json["predicted_delta_display"],
        "predicted_G2014_raw": uniform_json["predicted_G2014_raw"],
        "observed_D_raw": pt["D_raw"], "observed_D_display": fmt(pt["D_raw"], 2, signed=True),
        "observed_delta_raw": pt["delta_raw"],
        "observed_delta_display": fmt(pt["delta_raw"], 2, signed=True),
    }
    payload["auxiliary_note"] = (
        "e_d intervals and fixed-2009 decomposition context are auxiliary, descriptive "
        "readouts; they never override the D verdict; uniform_weekday_fall is never "
        "classified from e_d alone"
    )
    payload["candidate_labels_from_shared_protocol"] = [
        "expected_weekday_redistribution", "weekday_only_fall", "uniform_weekday_fall",
        "both_sides_expected", "one_side", "no_material_difference", "cannot_tell",
    ]
    payload["this_piece_labels_only"] = [
        "weekday_specific_fall", "uniform_weekday_fall", "cannot_tell",
    ]
    payload["verdict_summary_line"] = (
        f"D={fmt(pt['D_raw'], 2, signed=True)} points; day-level 95% CI "
        f"[{fmt(day_s['D']['lo_raw'], 2, signed=True)}, {fmt(day_s['D']['hi_raw'], 2, signed=True)}]; "
        f"seven-day-block 95% CI [{fmt(blk_s['D']['lo_raw'], 2, signed=True)}, "
        f"{fmt(blk_s['D']['hi_raw'], 2, signed=True)}]; threshold -1.0 point; "
        f"effective verdict = {verdict_obj['effective_verdict']} ({verdict_obj['verdict_clause_id']})"
    )
    return payload


def build_d_summary(pt: dict[str, Any], day_s: dict[str, Any], blk_s: dict[str, Any],
                    verdict_obj: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return JSON and a single-row CSV dict for the D diagnostic."""
    json_obj = {
        "metric": "D = p_TTh - p_MonFri (percentage points; negative favours the Tue-Thu group declining more than the Mon,Fri group)",
        "D_point_raw": pt["D_raw"], "D_point_display": fmt(pt["D_raw"], 2, signed=True),
        "p_TTh_point_raw": pt["p_TTh_raw"], "p_TTh_point_display": fmt(pt["p_TTh_raw"], 2, signed=True),
        "p_MonFri_point_raw": pt["p_MonFri_raw"], "p_MonFri_point_display": fmt(pt["p_MonFri_raw"], 2, signed=True),
        "p_total_point_raw": pt["p_total_raw"], "p_total_point_display": fmt(pt["p_total_raw"], 2, signed=True),
        "threshold_point": THRESHOLD,
        "day_level": day_s["D"],
        "seven_day_block": blk_s["D"],
        "verdict": verdict_obj,
    }
    row: dict[str, Any] = {
        "metric": "D = p_TTh - p_MonFri",
        "D_point_raw": pt["D_raw"], "D_point_display": fmt(pt["D_raw"], 2, signed=True),
        "p_TTh_point_raw": pt["p_TTh_raw"], "p_TTh_point_display": fmt(pt["p_TTh_raw"], 2, signed=True),
        "p_MonFri_point_raw": pt["p_MonFri_raw"], "p_MonFri_point_display": fmt(pt["p_MonFri_raw"], 2, signed=True),
        "p_total_point_raw": pt["p_total_raw"], "p_total_point_display": fmt(pt["p_total_raw"], 2, signed=True),
        "threshold_point": THRESHOLD,
    }
    flatten_summary(row, "D_day", day_s["D"])
    flatten_summary(row, "D_block", blk_s["D"])
    for k, v in verdict_obj["booleans"].items():
        row[f"bool_{k}"] = v
    row["strata_disagree"] = verdict_obj["strata_disagree"]
    row["strata_agreement"] = verdict_obj["strata_agreement"]
    row["day_level_only_label"] = verdict_obj["day_level_only_label"]
    row["block_level_only_label"] = verdict_obj["block_level_only_label"]
    row["effective_verdict"] = verdict_obj["effective_verdict"]
    row["verdict_clause_id"] = verdict_obj["verdict_clause_id"]
    return json_obj, row


# ---------------------------------------------------------------------------
# Worked examples for full_method_out.json (exp_gen_sol_out schema)
# ---------------------------------------------------------------------------

def _bool_word(v: Any) -> str:
    return "yes" if bool(v) else "no"


def build_examples(pt: dict[str, Any], day_s: dict[str, Any], blk_s: dict[str, Any],
                   verdict_obj: dict[str, Any], verdict_payload: dict[str, Any],
                   ub: dict[str, Any], ub_json: dict[str, Any],
                   trials: list[dict[str, Any]], placebo_summary: dict[str, Any],
                   alt_result: dict[str, Any] | None,
                   harm_info: dict[str, Any], pt2010: dict[str, Any],
                   sample_meta: dict[str, Any], protocol: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []

    def add_example(input_text: str, output_text: str,
                    metadata: dict[str, Any] | None = None,
                    predict: dict[str, Any] | None = None) -> None:
        ex: dict[str, Any] = {"input": input_text, "output": output_text}
        for k, v in (metadata or {}).items():
            ex[f"metadata_{k}"] = v
        for k, v in (predict or {}).items():
            ex[f"predict_{k}"] = str(v)
        # exp_gen_sol_out additionalProperties=false: only input/output/metadata_*/predict_*
        for k in ex:
            if k not in ("input", "output") and not k.startswith("metadata_") \
                    and not k.startswith("predict_"):
                raise ValueError(f"example key not allowed by schema: {k}")
        examples.append(ex)

    p_total_disp = fmt(pt["p_total_raw"], 2, signed=True)
    k_disp = fmt(pt["k_raw"], 5)

    # 1) Seven weekday rows: p_d, e_d, both-strata intervals.
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        pd = pt["p_d_raw"][d]
        ed = pt["e_d_raw"][d]
        day_p = day_s[f"p_d_{name}"]
        blk_p = blk_s[f"p_d_{name}"]
        day_e = day_s[f"e_d_{name}"]
        blk_e = blk_s[f"e_d_{name}"]
        inp = (
            f"2009->2014 weekday {name} (dow={d}): 2009 dates n={pt['counts_by_dow_2009'][d - 1]}, "
            f"per-date mean m={fmt(pt['m_2009'][d], 4)}; 2014 dates n={pt['counts_by_dow_2014'][d - 1]}, "
            f"per-date mean m={fmt(pt['m_2014'][d], 4)}; p_total={fmt(pt['p_total_raw'], 4, signed=True)}% "
            f"(uniform scaling k={k_disp}); e_d = p_d - p_total."
        )
        out = (
            f"{name}: p_d={fmt(pd, 2, signed=True)}% (raw {fmt(pd, 6, signed=True)}); "
            f"e_d={fmt(ed, 2, signed=True)} points (raw {fmt(ed, 6, signed=True)}); "
            f"day-level 95% CI [{fmt(day_p['lo_raw'], 2, signed=True)}, {fmt(day_p['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(day_p['median_raw'], 2, signed=True)}, SE {fmt(day_p['se_raw'], 2)}); "
            f"seven-day-block 95% CI [{fmt(blk_p['lo_raw'], 2, signed=True)}, {fmt(blk_p['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(blk_p['median_raw'], 2, signed=True)}, SE {fmt(blk_p['se_raw'], 2)}); "
            f"e_d day-level CI [{fmt(day_e['lo_raw'], 2, signed=True)}, {fmt(day_e['hi_raw'], 2, signed=True)}] "
            f"(contains zero={_bool_word(day_e['contains_zero'])}); "
            f"e_d seven-day-block CI [{fmt(blk_e['lo_raw'], 2, signed=True)}, {fmt(blk_e['hi_raw'], 2, signed=True)}] "
            f"(contains zero={_bool_word(blk_e['contains_zero'])})."
        )
        add_example(
            inp, out,
            metadata={
                "kind": "weekday_p_d_and_e_d_with_two_strata_bootstrap",
                "weekday": name, "dow": d,
                "seed": protocol["seed"], "bootstrap_B": protocol["B"],
                "e_d_expected_sign": "negative" if d in (2, 3, 4) else "positive",
                "e_d_expected_anchor_points": EXPECTED_E_D[d],
            },
            predict={
                "our_method": (
                    f"{name}: p_d={fmt(pd, 2, signed=True)}%, e_d={fmt(ed, 2, signed=True)} points; "
                    f"day-level CI [{fmt(day_p['lo_raw'], 2, signed=True)}, {fmt(day_p['hi_raw'], 2, signed=True)}]; "
                    f"block-level CI [{fmt(blk_p['lo_raw'], 2, signed=True)}, {fmt(blk_p['hi_raw'], 2, signed=True)}]"
                ),
                "uniform_baseline": (
                    f"{name}: uniform proportional-decline prediction p_d={p_total_disp}%, e_d=0.00 points"
                ),
            },
        )

    # 2) Four grouped percent-change rows.
    for g in GROUP_ORDER:
        gg = pt["groups"][g]
        ps_day = day_s[f"p_{g}"]
        ps_blk = blk_s[f"p_{g}"]
        inp = (
            f"Group {g} ({gg['dow_member_labels']}, dow members {gg['dow_members']}): "
            f"2009 dates n={gg['n_dates_2009']}, births={int(gg['births_2009'])}, per-date mean M2009={fmt(gg['M2009_raw'], 2)}; "
            f"2014 dates n={gg['n_dates_2014']}, births={int(gg['births_2014'])}, per-date mean M2014={fmt(gg['M2014_raw'], 2)}; "
            f"group percent change = 100*(M2014/M2009 - 1); p_total={fmt(pt['p_total_raw'], 4, signed=True)}% "
            f"(uniform scaling k={k_disp})."
        )
        out = (
            f"{g}: M2009={fmt(gg['M2009_raw'], 1)} births/date, M2014={fmt(gg['M2014_raw'], 1)} births/date, "
            f"combined percent change p_group={fmt(gg['p_group_raw'], 2, signed=True)}% "
            f"(raw {fmt(gg['p_group_raw'], 6, signed=True)}); "
            f"day-level 95% CI [{fmt(ps_day['lo_raw'], 2, signed=True)}, {fmt(ps_day['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(ps_day['median_raw'], 2, signed=True)}, SE {fmt(ps_day['se_raw'], 2)}); "
            f"seven-day-block 95% CI [{fmt(ps_blk['lo_raw'], 2, signed=True)}, {fmt(ps_blk['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(ps_blk['median_raw'], 2, signed=True)}, SE {fmt(ps_blk['se_raw'], 2)}); "
            f"date counts equal across years={_bool_word(gg['n_dates_2009'] == gg['n_dates_2014'])}."
        )
        add_example(
            inp, out,
            metadata={
                "kind": "group_p_group_with_two_strata_bootstrap",
                "group": g, "dow_members": gg["dow_members"],
                "seed": protocol["seed"], "bootstrap_B": protocol["B"],
                "group_anchor_points": EXPECTED_P_GROUP[g],
            },
            predict={
                "our_method": (
                    f"{g}: p_group={fmt(gg['p_group_raw'], 2, signed=True)}%, "
                    f"day-level CI [{fmt(ps_day['lo_raw'], 2, signed=True)}, {fmt(ps_day['hi_raw'], 2, signed=True)}], "
                    f"block-level CI [{fmt(ps_blk['lo_raw'], 2, signed=True)}, {fmt(ps_blk['hi_raw'], 2, signed=True)}]"
                ),
                "uniform_baseline": (
                    f"{g}: uniform proportional-decline prediction p_group={p_total_disp}% (all dates scaled by k)"
                ),
            },
        )

    # 3) D diagnostic and verdict example.
    dayD = day_s["D"]; blkD = blk_s["D"]
    booleans = verdict_obj["booleans"]
    inp_d = (
        f"D = p_TTh - p_MonFri (percentage points; negative favours the Tue-Thu group falling more than the Mon,Fri group): "
        f"p_TTh={fmt(pt['p_TTh_raw'], 4, signed=True)}%, p_MonFri={fmt(pt['p_MonFri_raw'], 4, signed=True)}%, "
        f"D={fmt(pt['D_raw'], 4, signed=True)} points; threshold={THRESHOLD} point; "
        f"day-level 95% CI [{fmt(dayD['lo_raw'], 4, signed=True)}, {fmt(dayD['hi_raw'], 4, signed=True)}]; "
        f"seven-day-block 95% CI [{fmt(blkD['lo_raw'], 4, signed=True)}, {fmt(blkD['hi_raw'], 4, signed=True)}]."
    )
    out_d = (
        f"D={fmt(pt['D_raw'], 2, signed=True)} points; day-level median {fmt(dayD['median_raw'], 2, signed=True)} "
        f"(95% CI [{fmt(dayD['lo_raw'], 2, signed=True)}, {fmt(dayD['hi_raw'], 2, signed=True)}], SE {fmt(dayD['se_raw'], 2)}); "
        f"seven-day-block median {fmt(blkD['median_raw'], 2, signed=True)} "
        f"(95% CI [{fmt(blkD['lo_raw'], 2, signed=True)}, {fmt(blkD['hi_raw'], 2, signed=True)}], SE {fmt(blkD['se_raw'], 2)}); "
        f"d_le_minus1={_bool_word(booleans['d_le_minus1'])}; day_below_zero={_bool_word(booleans['day_below_zero'])}; "
        f"block_below_zero={_bool_word(booleans['block_below_zero'])}; strata_disagree={_bool_word(booleans['strata_disagree'])}; "
        f"effective verdict={verdict_obj['effective_verdict']} ({verdict_obj['verdict_clause_id']})."
    )
    add_example(
        inp_d, out_d,
        metadata={
            "kind": "D_contrast_and_pre_registered_verdict",
            "seed": protocol["seed"], "bootstrap_B": protocol["B"],
            "threshold_point": THRESHOLD,
            "effective_verdict": verdict_obj["effective_verdict"],
            "verdict_clause_id": verdict_obj["verdict_clause_id"],
            "strata_disagree": verdict_obj["strata_disagree"],
            "letter_labels": verdict_obj["day_level_only_label"] + " / " + verdict_obj["block_level_only_label"],
        },
        predict={
            "our_method": verdict_payload["verdict_summary_line"],
            "uniform_baseline": "uniform proportional-decline null predicts D=0.00 points (Tue-Thu and Mon,Fri groups change equally)",
        },
    )

    # 4) Seven uniform-baseline weekday rows (predicted vs observed p_d and e_d).
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        obs_pd = pt["p_d_raw"][d]
        obs_ed = pt["e_d_raw"][d]
        pred_pd = ub["predicted_p_d"][d]
        pred_ed = ub["predicted_e_d"][d]
        pred_m14 = ub["predicted_m2014"][d]
        inp = (
            f"Uniform proportional-decline baseline, {name}: scale every 2009 date by k={k_disp} "
            f"(total2014/total2009); predicted m2014* = k*m2009 = {fmt(pred_m14, 1)} vs observed m2014="
            f"{fmt(pt['m_2014'][d], 1)} births/date; predicted p_d* = p_total = {fmt(pt['p_total_raw'], 2, signed=True)}%, "
            f"predicted e_d* = 0.00 points."
        )
        out = (
            f"{name}: observed p_d={fmt(obs_pd, 2, signed=True)}% vs predicted {fmt(pred_pd, 2, signed=True)}% "
            f"(residual {fmt(obs_pd - pred_pd, 2, signed=True)} points); "
            f"observed e_d={fmt(obs_ed, 2, signed=True)} points vs predicted {fmt(pred_ed, 2, signed=True)} "
            f"(residual {fmt(obs_ed - pred_ed, 2, signed=True)} points); uniform_match={_bool_word(abs(obs_ed - pred_ed) <= 1e-9)}."
        )
        add_example(
            inp, out,
            metadata={
                "kind": "uniform_baseline_weekday_row",
                "weekday": name, "dow": d, "k": k_disp,
            },
            predict={
                "our_method": f"{name}: observed p_d={fmt(obs_pd, 2, signed=True)}%, e_d={fmt(obs_ed, 2, signed=True)} points",
                "baseline": f"{name}: predicted p_d={fmt(pred_pd, 2, signed=True)}%, e_d={fmt(pred_ed, 2, signed=True)} points",
            },
        )

    # 5) Uniform baseline contrast/G summary row.
    inp_ub = (
        f"Uniform proportional-decline summary: k={k_disp}, p_total={fmt(pt['p_total_raw'], 2, signed=True)}%; "
        f"under scaling every date by k, D* = p_TTh* - p_MonFri* = 0, delta* = G2014* - G2009* = 0, "
        f"G2014* = G2009 = {fmt(pt['G2009_raw'], 2)}%. Observed: D={fmt(pt['D_raw'], 2, signed=True)} points, "
        f"delta={fmt(pt['delta_raw'], 2, signed=True)} points, G2014={fmt(pt['G2014_raw'], 2)}%."
    )
    out_ub = (
        f"predicted D={fmt(ub['predicted_D_raw'], 2, signed=True)} points vs observed {fmt(pt['D_raw'], 2, signed=True)} "
        f"(residual {fmt(pt['D_raw'] - ub['predicted_D_raw'], 2, signed=True)}); "
        f"predicted delta={fmt(ub['predicted_delta_raw'], 2, signed=True)} vs observed {fmt(pt['delta_raw'], 2, signed=True)} "
        f"(residual {fmt(pt['delta_raw'] - ub['predicted_delta_raw'], 2, signed=True)}); "
        f"predicted G2014={fmt(ub['predicted_G2014_raw'], 2)}% equals G2009={fmt(pt['G2009_raw'], 2)}%, "
        f"observed G2014={fmt(pt['G2014_raw'], 2)}%; the observed gap fall is not reproduced by uniform scaling."
    )
    add_example(
        inp_ub, out_ub,
        metadata={
            "kind": "uniform_proportional_decline_contrast_and_gap_summary",
            "k": k_disp, "observed_delta_points": fmt(pt["delta_raw"], 2, signed=True),
            "predicted_delta_points": fmt(ub["predicted_delta_raw"], 2, signed=True),
        },
        predict={
            "our_method": f"observed D={fmt(pt['D_raw'], 2, signed=True)}, delta={fmt(pt['delta_raw'], 2, signed=True)}",
            "baseline": "uniform scaling predicts D=0.00 points, delta=0.00 points, G2014=G2009",
        },
    )

    # 6) Gap and fixed-2009 decomposition context.
    inp_dec = (
        f"Gap G=100*(W-E)/W; base 2009: W={fmt(pt['W2009_raw'], 2)}, E={fmt(pt['E2009_raw'], 2)}, G2009={fmt(pt['G2009_raw'], 2)}%; "
        f"2014: W={fmt(pt['W2014_raw'], 2)}, E={fmt(pt['E2014_raw'], 2)}, G2014={fmt(pt['G2014_raw'], 2)}%; "
        f"delta=G2014-G2009; what-if decomposition holds 2009 on one side and 2014 on the other."
    )
    out_dec = (
        f"delta={fmt(pt['delta_raw'], 2, signed=True)} points; weekend-only step C_E={fmt(pt['C_E_raw'], 2, signed=True)} "
        f"(share {fmt(pt['share_E_raw'], 3, signed=True)}); weekday-only step C_W={fmt(pt['C_W_raw'], 2, signed=True)} "
        f"(share {fmt(pt['share_W_raw'], 3)}); interaction={fmt(pt['interaction_raw'], 4, signed=True)}; "
        f"recovery={fmt(pt['recovery_raw'], 3)}; these are descriptive fixed-2009 context only and not verdict-driving."
    )
    add_example(
        inp_dec, out_dec,
        metadata={
            "kind": "fixed_2009_gap_decomposition_context_descriptive_only",
            "base_year": 2009,
            "verdict_driving": False,
            "weekday_only_share": fmt(pt["share_W_raw"], 3),
        },
    )

    # 7) Five shuffled-birth placebo trials.
    for t in trials:
        seed = t["seed"]
        ptp = t["point"]
        dd = t["day_level"]["D"]
        bd = t["seven_day_block"]["D"]
        pd = ptp["p_d_p"]; ed = ptp["e_d_p"]
        inp_p = (
            f"Shuffled-birth placebo trial seed={seed}: within each year (2009 then 2014) randomly permute the 365 "
            f"birth counts across the calendar date slots (preserving annual totals and weekday-label date counts); "
            f"B={protocol['B']}, bootstrap seed={protocol['seed']}, same two strata code path as observed data."
        )
        out_p = (
            f"seed={seed}: annual totals preserved={_bool_word(all(v['total_preserved'] for v in t['preservation'].values()))}; "
            f"p_total_p={fmt(ptp['p_total_p_raw'], 2, signed=True)}% (unchanged by within-year shuffling); "
            f"p_TTh_p={fmt(ptp['p_TTh_p_raw'], 2, signed=True)}%, p_MonFri_p={fmt(ptp['p_MonFri_p_raw'], 2, signed=True)}%, "
            f"D_p={fmt(ptp['D_p_raw'], 2, signed=True)} points; "
            f"day-level 95% CI [{fmt(dd['lo_raw'], 2, signed=True)}, {fmt(dd['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(dd['median_raw'], 2, signed=True)}, SE {fmt(dd['se_raw'], 2)}, contains zero={_bool_word(dd['contains_zero'])}); "
            f"seven-day-block 95% CI [{fmt(bd['lo_raw'], 2, signed=True)}, {fmt(bd['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(bd['median_raw'], 2, signed=True)}, SE {fmt(bd['se_raw'], 2)}, contains zero={_bool_word(bd['contains_zero'])}); "
            f"e_d_p Mon/Tue/Wed/Thu/Fri/Sat/Sun="
            f"{fmt(ed['Monday']['raw'], 2, signed=True)}/{fmt(ed['Tuesday']['raw'], 2, signed=True)}/"
            f"{fmt(ed['Wednesday']['raw'], 2, signed=True)}/{fmt(ed['Thursday']['raw'], 2, signed=True)}/"
            f"{fmt(ed['Friday']['raw'], 2, signed=True)}/{fmt(ed['Saturday']['raw'], 2, signed=True)}/"
            f"{fmt(ed['Sunday']['raw'], 2, signed=True)} points; "
            f"verdict={t['verdict']['effective_verdict']}; near_zero={_bool_word(t['near_zero'])}."
        )
        add_example(
            inp_p, out_p,
            metadata={
                "kind": "shuffled_birth_placebo_trial",
                "seed": seed, "bootstrap_B": protocol["B"], "bootstrap_seed": protocol["seed"],
                "both_strata_contain_zero": t["both_strata_contain_zero"],
                "near_zero": t["near_zero"],
                "placebo_verdict": t["verdict"]["effective_verdict"],
                "p_total_p_reserved": fmt(ptp["p_total_p_raw"], 2, signed=True),
            },
            predict={
                "our_method": (
                    f"seed={seed}: D_p={fmt(ptp['D_p_raw'], 2, signed=True)} points, "
                    f"day-level CI [{fmt(dd['lo_raw'], 2, signed=True)}, {fmt(dd['hi_raw'], 2, signed=True)}], "
                    f"block-level CI [{fmt(bd['lo_raw'], 2, signed=True)}, {fmt(bd['hi_raw'], 2, signed=True)}], "
                    f"verdict={t['verdict']['effective_verdict']}"
                ),
                "null_expectation": (
                    "shuffled-birth placebo: D_p expected near zero with both strata 95% intervals containing zero"
                ),
            },
        )

    # 8) Per-stratum bootstrap summaries for D (raw ordering point vs median).
    dayD = day_s["D"]; blkD = blk_s["D"]
    inp_day = (
        f"Day-level bootstrap summary for D = p_TTh - p_MonFri: B={protocol['B']}, seed={protocol['seed']}, "
        f"fresh default_rng per stratum; resampled dates with replacement within each year and weekday category: "
        f"2009 n_by_dow=[52,52,52,53,52,52,52]; 2014 n_by_dow=[52,52,53,52,52,52,52]; "
        f"261 weekday and 104 weekend dates per year; TTh 157 and MonFri 104 dates both years; point D={fmt(pt['D_raw'], 4, signed=True)}."
    )
    out_day = (
        f"day-level B={protocol['B']} draws: median={fmt(dayD['median_raw'], 2, signed=True)}, "
        f"95% interval (2.5th/97.5th percentiles)=[{fmt(dayD['lo_raw'], 2, signed=True)}, {fmt(dayD['hi_raw'], 2, signed=True)}], "
        f"SE(ddof=1)={fmt(dayD['se_raw'], 2)}, frac negative={fmt(dayD['frac_negative_raw'], 3)}, "
        f"frac positive={fmt(dayD['frac_positive_raw'], 3)}, contains zero={_bool_word(dayD['contains_zero'])}, "
        f"below zero={_bool_word(dayD['below_zero'])}, point in interval={_bool_word(dayD['point_in_interval'])}, "
        f"nan/inf count={dayD['nan_count'] + dayD['inf_count']}; point estimate reported separately from median."
    )
    add_example(
        inp_day, out_day,
        metadata={
            "kind": "day_level_D_bootstrap_summary",
            "stratum": "day_level", "B": protocol["B"], "seed": protocol["seed"],
            "n_draws": dayD["n_draws"],
        },
        predict={
            "our_method": (
                f"day-level: median {fmt(dayD['median_raw'], 2, signed=True)}, "
                f"95% CI [{fmt(dayD['lo_raw'], 2, signed=True)}, {fmt(dayD['hi_raw'], 2, signed=True)}], "
                f"SE {fmt(dayD['se_raw'], 2)}"
            ),
        },
    )
    inp_blk = (
        f"Seven-day-block bootstrap summary for D: B={protocol['B']}, seed={protocol['seed']}, fresh default_rng per stratum; "
        f"52 blocks of 7 consecutive dates from the first 364 dates per year (Jan 1-Dec 30; Dec 31 dropped: "
        f"2009-12-31 dow=4 Thursday, 2014-12-31 dow=3 Wednesday); one block-index vector per year shared across dow columns; "
        f"52 dates per dow per draw, 260 weekday / 104 weekend, TTh 156, MonFri 104 per draw; point D={fmt(pt['D_raw'], 4, signed=True)}."
    )
    out_blk = (
        f"seven-day-block B={protocol['B']} draws: median={fmt(blkD['median_raw'], 2, signed=True)}, "
        f"95% interval (2.5th/97.5th percentiles)=[{fmt(blkD['lo_raw'], 2, signed=True)}, {fmt(blkD['hi_raw'], 2, signed=True)}], "
        f"SE(ddof=1)={fmt(blkD['se_raw'], 2)}, frac negative={fmt(blkD['frac_negative_raw'], 3)}, "
        f"frac positive={fmt(blkD['frac_positive_raw'], 3)}, contains zero={_bool_word(blkD['contains_zero'])}, "
        f"below zero={_bool_word(blkD['below_zero'])}, point in interval={_bool_word(blkD['point_in_interval'])}, "
        f"nan/inf count={blkD['nan_count'] + blkD['inf_count']}; point estimate reported separately from median."
    )
    add_example(
        inp_blk, out_blk,
        metadata={
            "kind": "seven_day_block_D_bootstrap_summary",
            "stratum": "seven_day_block", "B": protocol["B"], "seed": protocol["seed"],
            "n_draws": blkD["n_draws"],
            "block_drop_dates": ["2009-12-31 dow=4", "2014-12-31 dow=3"],
            "blocks": 52, "dates_per_year_per_draw": 364,
        },
        predict={
            "our_method": (
                f"seven-day-block: median {fmt(blkD['median_raw'], 2, signed=True)}, "
                f"95% CI [{fmt(blkD['lo_raw'], 2, signed=True)}, {fmt(blkD['hi_raw'], 2, signed=True)}], "
                f"SE {fmt(blkD['se_raw'], 2)}"
            ),
        },
    )

    # 9) Optional alt-seed sensitivity example.
    if alt_result is not None:
        ad = alt_result["day_level_D"]; ab = alt_result["seven_day_block_D"]
        inp_a = (
            f"Alt-seed sensitivity check: rerun day-level and seven-day-block bootstrap with seed={ALT_SEED}, "
            f"B={protocol['B']}, same strata and draw order; observed point D={fmt(pt['D_raw'], 4, signed=True)}; "
            f"no tuning back toward a preferred verdict."
        )
        out_a = (
            f"seed={ALT_SEED}: day-level 95% CI [{fmt(ad['lo_raw'], 2, signed=True)}, {fmt(ad['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(ad['median_raw'], 2, signed=True)}, SE {fmt(ad['se_raw'], 2)}); "
            f"seven-day-block 95% CI [{fmt(ab['lo_raw'], 2, signed=True)}, {fmt(ab['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(ab['median_raw'], 2, signed=True)}, SE {fmt(ab['se_raw'], 2)}); "
            f"verdict={alt_result['verdict_label']}; unchanged from main verdict={_bool_word(alt_result['verdict_unchanged'])}."
        )
        add_example(
            inp_a, out_a,
            metadata={
                "kind": "alt_seed_sensitivity",
                "seed": ALT_SEED, "B": protocol["B"],
                "verdict_unchanged": alt_result["verdict_unchanged"],
            },
        )

    # 10) Four CDC-SSA overlap calibration examples (2000-2003).
    for row in harm_info.get("overlap_calibration", []):
        inp_o = (
            f"CDC-SSA overlap calibration year {row['year']}: {row['shared_dates']} shared calendar dates; "
            f"compute same-year weekday/weekend gap G from CDC rows and from SSA rows (calibration only; "
            f"overlap rows never enter the harmonized series)."
        )
        out_o = (
            f"{row['year']}: CDC G={fmt(row['cdc_G'], 4)}%, SSA G={fmt(row['ssa_G'], 4)}%, "
            f"signed diff CDC-SSA={fmt(row['signed_diff_cdc_minus_ssa'], 4)} pp, |diff|={fmt(row['abs_diff'], 4)} pp "
            f"(protocol band 0.16-0.28 pp)."
        )
        add_example(
            inp_o, out_o,
            metadata={
                "kind": "cdc_ssa_overlap_calibration",
                "year": row["year"], "shared_dates": row["shared_dates"],
                "calibration_only": True,
            },
        )

    # 11) Dependency 2010-anchor reference comparison (no recomputation substitute for verdict).
    refs10 = " / ".join(f"{DOW_ABBR[d]} {fmt(REF_P_D_2010_2014[d], 3, signed=True)}%" for d in DAY_LIST)
    comp10 = " / ".join(f"{DOW_ABBR[d]} {fmt(pt2010['p_d_raw'][d], 3, signed=True)}%" for d in DAY_LIST)
    inp_10 = (
        f"2010-anchor dependency reference (comparison only): 2010 total births={REF_TOTAL_2010}, "
        f"W2010={fmt(REF_W2010, 1)}, E2010={fmt(REF_E2010, 1)}, G2010={fmt(REF_G2010, 4)}%; "
        f"reference 2010->2014 weekday changes: {refs10}; reference TTh={fmt(REF_P_TTH_2010, 3, signed=True)}%, "
        f"MonFri={fmt(REF_P_MONFRI_2010, 3, signed=True)}%, weekend={fmt(REF_P_WEEKEND_2010, 3, signed=True)}%; "
        f"D_2010 reference={fmt(REF_D_2010, 3, signed=True)}. Raw SSA 2010 rows are present in the harmonized series."
    )
    out_10 = (
        f"Raw SSA 2010 rows recomputed: weekday changes {comp10}; TTh={fmt(pt2010['p_TTh_raw'], 3, signed=True)}%, "
        f"MonFri={fmt(pt2010['p_MonFri_raw'], 3, signed=True)}%, weekend={fmt(pt2010['p_weekend_raw'], 3, signed=True)}%, "
        f"D_2010={fmt(pt2010['D_raw'], 3, signed=True)} points (vs reference {fmt(REF_D_2010, 3, signed=True)}); "
        f"G2010={fmt(pt2010['G2009_raw'], 4)}% (base-year slot G_2009_raw of the 2010 comparison), "
        f"G2009={fmt(pt['G2009_raw'], 4)}%, 2009-2010 gap difference={fmt(abs(pt2010['G2009_raw'] - pt['G2009_raw']), 6)} points "
        f"(fixed base year 2009 is directed, not adjudicated here)."
    )
    add_example(
        inp_10, out_10,
        metadata={
            "kind": "dependency_2010_anchor_reference_comparison",
            "comparison_only": True,
            "reference_D_2010_points": REF_D_2010,
            "recomputed_D_2010_points": pt2010["D_raw"],
            "base_year_fixed_2009": True,
        },
    )

    return examples


def build_figure_spec(pt: dict[str, Any], day_s: dict[str, Any], blk_s: dict[str, Any],
                      protocol: dict[str, Any],
                      chart_text: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Forest panel: e_d for Monday..Sunday and D, with both strata intervals.

    ``chart_text`` optionally carries writer-supplied figure title, panel
    titles, x-label, sides and interval labels; technical defaults are used
    only when it is absent.
    """
    ct = chart_text or {}
    contrast_label = str(ct.get("figure_contrast_category") or "D (Tue-Thu vs Mon,Fri)")
    categories = [DOW_NAMES[d] for d in DAY_LIST] + [contrast_label]
    values_day = [pt["e_d_raw"][d] for d in DAY_LIST] + [pt["D_raw"]]
    low_day = [day_s[f"e_d_{DOW_NAMES[d]}"]["lo_raw"] for d in DAY_LIST] + [day_s["D"]["lo_raw"]]
    high_day = [day_s[f"e_d_{DOW_NAMES[d]}"]["hi_raw"] for d in DAY_LIST] + [day_s["D"]["hi_raw"]]
    values_blk = [pt["e_d_raw"][d] for d in DAY_LIST] + [pt["D_raw"]]
    low_blk = [blk_s[f"e_d_{DOW_NAMES[d]}"]["lo_raw"] for d in DAY_LIST] + [blk_s["D"]["lo_raw"]]
    high_blk = [blk_s[f"e_d_{DOW_NAMES[d]}"]["hi_raw"] for d in DAY_LIST] + [blk_s["D"]["hi_raw"]]

    inside_day = all(low_day[i] <= values_day[i] <= high_day[i] for i in range(len(values_day)))
    inside_blk = all(low_blk[i] <= values_blk[i] <= high_blk[i] for i in range(len(values_blk)))
    point_inside = bool(inside_day and inside_blk)

    overall_title = str(ct.get("figure_title") or
                        "Weekday excess changes e_d and the Tue-Thu vs Mon,Fri contrast D, 2009 to 2014")
    xlabel = str(ct.get("figure_xlabel") or "Percent-point change")
    sides_raw = ct.get("figure_sides")
    if isinstance(sides_raw, list) and len(sides_raw) == 2:
        sides = [str(sides_raw[0]), str(sides_raw[1])]
    else:
        sides = ["stronger decline", "weaker decline"]
    day_panel_title = str(ct.get("figure_panel_day_title") or "Day-level dates")
    block_panel_title = str(ct.get("figure_panel_block_title") or "Seven-day blocks")
    default_error = "95% interval ({stratum})"
    err_day = str(ct.get("figure_error_label_day") or default_error.format(stratum="dates"))
    err_block = str(ct.get("figure_error_label_block") or default_error.format(stratum="blocks"))

    def forest_panel(title: str, values: list[float], low: list[float], high: list[float],
                     stratum: str, error_label: str) -> dict[str, Any]:
        # Forest refuses low<=value<=high violations; if the point estimate falls
        # outside a stratum's percentile interval (rare percentile-bootstrap shift),
        # the visible bar is widened to include the point and the flag is recorded.
        vals = []
        lows = []
        highs = []
        for i in range(len(values)):
            v = values[i]
            l = min(low[i], v) if v < low[i] else low[i]
            h = max(high[i], v) if v > high[i] else high[i]
            vals.append(v)
            lows.append(l)
            highs.append(h)
        return {
            "type": "forest",
            "title": title,
            "xlabel": xlabel,
            "null_line": 0.0,
            "annotate": True,
            "fmt": ".2f",
            "sides": sides,
            "error_label": error_label,
            "categories": categories,
            "series": [{"values": vals, "low": lows, "high": highs}],
        }

    spec = {
        "type": "panel",
        "title": overall_title,
        "aspect": "4:3",
        "ncols": 1,
        "panel_labels": True,
        "panels": [
            forest_panel(day_panel_title, values_day, low_day, high_day,
                         "day-level", err_day),
            forest_panel(block_panel_title, values_blk, low_blk, high_blk,
                         "seven-day-block", err_block),
        ],
    }

    plotted_rows: list[dict[str, Any]] = []
    for panel, stratum in zip(spec["panels"], ["day_level", "seven_day_block"]):
        series = panel["series"][0]
        for category, value, low, high in zip(panel["categories"],
                                              series["values"], series["low"], series["high"]):
            plotted_rows.append({
                "panel": stratum, "category": category,
                "value_raw": float(value), "low_raw": float(low), "high_raw": float(high),
            })
    info = {
        "all_points_inside_stratum_intervals": point_inside,
        "day_points_inside": inside_day,
        "block_points_inside": inside_blk,
        "rows_per_panel": len(categories),
        "plotted_row_count": len(plotted_rows),
        "plotted_rows": plotted_rows,
        "raw_percentile_interval_lows_highs": {
            "day_level": {"low_raw": low_day, "high_raw": high_day,
                          "values_raw": values_day},
            "seven_day_block": {"low_raw": low_blk, "high_raw": high_blk,
                                "values_raw": values_blk},
        },
    }
    return spec, info


# ---------------------------------------------------------------------------
# Part 5A: output serialisation helpers, reporting values, provenance artifacts
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    raise TypeError(f"object of type {type(o).__name__} is not JSON serializable")


def write_json_file(path: Path, obj: Any) -> None:
    """Strict JSON: no NaN/Inf tokens; allow_nan=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                      default=_json_default) + "\n"
    path.write_text(text, encoding="utf-8")


def write_csv_rows(path: Path, rows: list[dict[str, Any]], cols: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        if not rows:
            raise ValueError(f"cannot infer columns for empty rows writing {path}")
        cols = list(rows[0].keys())
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(path, index=False)
    logger.info(f"wrote CSV {path} rows={len(rows)} cols={len(cols)}")


def file_artifact(path: Path, base_root: Path, label: str, description: str = "",
                   rows: Any = None) -> dict[str, Any]:
    rel = path.relative_to(base_root).as_posix() if path.is_relative_to(base_root) else path.name
    return {
        "path": rel,
        "label": label,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "rows": rows,
        "description": description,
    }


def build_annual_gap_rows(harm_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    for y in range(1994, 2015):
        sub = harm_df[harm_df["year"] == y].sort_values("date", kind="mergesort")
        agg = aggregates_from_dates_births(list(sub["date"]),
                                           sub["births"].to_numpy(dtype=np.float64))
        gp = gap_from_counts_totals(agg["counts_by_dow"], agg["totals_by_dow"])
        srcs = sorted(set(str(s) for s in sub["source"]))
        rows.append({
            "year": int(y),
            "source": ",".join(srcs),
            "n_dates": int(agg["n_dates"]),
            "n_weekday_dates": int(gp["n_weekday_dates"]),
            "n_weekend_dates": int(gp["n_weekend_dates"]),
            "weekday_total": float(gp["weekday_total"]),
            "weekend_total": float(gp["weekend_total"]),
            "W_raw": float(gp["W_raw"]), "W_display": fmt(gp["W_raw"], 1),
            "E_raw": float(gp["E_raw"]), "E_display": fmt(gp["E_raw"], 1),
            "G_raw": float(gp["G_raw"]), "G_display": fmt(gp["G_raw"], 2),
            "G_display_3": fmt(gp["G_raw"], 3),
            "note": "harmonised series: CDC_NCHS 1994-1999 + SSA 2000-2014",
        })
    cols = list(rows[0].keys())
    return rows, cols


def build_trimmed_rows(td: dict[str, Any], pt_full: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """One row per metric: exact full 365-day value vs Jan1-Dec30 trimmed value."""
    t = td["trimmed_point_stats"]
    diffs = td["trimmed_minus_full"]
    rows: list[dict[str, Any]] = []

    def add(metric: str, key: str, full: float, trim: float, diff: float,
            nd: int = 2, signed: bool = True) -> None:
        rows.append({
            "metric": metric,
            "key": key,
            "full_raw": float(full),
            "full_display": fmt(full, nd, signed=signed),
            "trimmed_raw": float(trim),
            "trimmed_display": fmt(trim, nd, signed=signed),
            "trimmed_minus_full_raw": float(diff),
            "trimmed_minus_full_display": fmt(diff, nd, signed=True),
        })

    add("D", "D_contrast", pt_full["D_raw"], t["D_raw"], diffs["D_trim_minus_full"], 2, True)
    add("delta", "delta_gap_change", pt_full["delta_raw"], t["delta_raw"],
        diffs["delta_trim_minus_full"], 2, True)
    add("p_total", "p_total", pt_full["p_total_raw"], t["p_total_raw"],
        diffs["p_total_trim_minus_full"], 2, True)
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        add("p_d", f"p_d_{name}", pt_full["p_d_raw"][d], t["p_d_raw"][d],
            diffs["p_d_trim_minus_full"][d], 2, True)
        add("e_d", f"e_d_{name}", pt_full["e_d_raw"][d], t["e_d_raw"][d],
            diffs["e_d_trim_minus_full"][d], 2, True)
    for g in GROUP_ORDER:
        add("p_group", f"p_group_{g}", pt_full["groups"][g]["p_group_raw"],
            t["groups"][g]["p_group_raw"], diffs["p_group_trim_minus_full"][g], 2, True)
    cols = list(rows[0].keys())
    return rows, cols


def identity_checks(pt: dict[str, Any], recorder: CheckRecorder) -> dict[str, Any]:
    """Weighted p_d identities: strict naive weighting fails by the calendar-count swap."""
    n09 = np.asarray(pt["counts_by_dow_2009"], dtype=np.float64)
    n14 = np.asarray(pt["counts_by_dow_2014"], dtype=np.float64)
    b09 = np.array([pt["m_2009"][d] * n09[d - 1] for d in DAY_LIST], dtype=np.float64)
    b14 = np.array([pt["m_2014"][d] * n14[d - 1] for d in DAY_LIST], dtype=np.float64)
    total09 = float(pt["total_2009"])
    total14 = float(pt["total_2014"])
    w09 = b09 / total09
    w14 = b14 / total14
    p_d = np.array([pt["p_d_raw"][d] for d in DAY_LIST], dtype=np.float64)
    p_total = float(pt["p_total_raw"])

    naive09 = float(np.sum(w09 * p_d))
    resid09 = naive09 - p_total
    naive14 = float(np.sum(w14 * p_d))
    resid14 = naive14 - p_total
    # Exact identity when the 2014/2009 calendar date-count factor is retained:
    # p_total = 100 * sum_d w09_d * [(n14_d/n09_d)*(1+p_d/100) - 1].
    corrected = float(100.0 * np.sum(w09 * ((n14 / n09) * (1.0 + p_d / 100.0) - 1.0)))
    resid_corr = corrected - p_total

    recorder.verdict(
        "identity_naive_birth_weighted_2009_shares", "stage3_point_estimates",
        "naive birth-weighted p_d identity using 2009 birth shares",
        abs(resid09) <= 1e-9,
        f"residual={resid09:.9f} pp (weighted_p_d={naive09:.9f}, p_total={p_total:.9f})",
        "<=1e-9 pp for the strict naive identity",
        note=("strict naive identity does not hold by 0.001356 pp because Wed 52->53 and "
              "Thu 53->52 date-count swap changes weights; anticipated deviation"),
        warn_status="WARN", hard=False,
    )
    recorder.verdict(
        "identity_naive_birth_weighted_2014_shares", "stage3_point_estimates",
        "naive birth-weighted p_d identity using 2014 birth shares",
        abs(resid14) <= 1e-9,
        f"residual={resid14:.9f} pp (weighted_p_d={naive14:.9f}, p_total={p_total:.9f})",
        "<=1e-9 pp for the strict naive identity",
        note="2014-weighting is not the total-change identity; reported as diagnostic only",
        warn_status="WARN", hard=False,
    )
    recorder.verdict(
        "identity_corrected_calendar_count_factors", "stage3_point_estimates",
        "corrected weighted p_d identity retaining n14/n09 factors",
        abs(resid_corr) <= 1e-9,
        f"residual={resid_corr:.3e} pp (corrected={corrected:.12f}, p_total={p_total:.12f})",
        "<=1e-9 pp",
        note="exact algebra: p_total=100*sum_d (b09_d/total09)*[(n14_d/n09_d)*(1+p_d/100)-1]",
        warn_status="FAIL", hard=True,
    )
    obj = {
        "naive_identity_2009_birth_weights": {
            "weighted_p_d_raw": naive09, "p_total_raw": p_total,
            "residual_raw": resid09, "residual_display": fmt(resid09, 6, signed=True),
            "meets_strict_1e-9": bool(abs(resid09) <= 1e-9),
        },
        "naive_identity_2014_birth_weights": {
            "weighted_p_d_raw": naive14, "p_total_raw": p_total,
            "residual_raw": resid14, "residual_display": fmt(resid14, 6, signed=True),
            "meets_strict_1e-9": bool(abs(resid14) <= 1e-9),
        },
        "corrected_identity_with_calendar_count_factors": {
            "weighted_p_d_raw": corrected, "p_total_raw": p_total,
            "residual_raw": resid_corr, "residual_display": f"{resid_corr:.3e}",
            "meets_strict_1e-9": bool(abs(resid_corr) <= 1e-9),
            "formula": "100*sum_d (b09_d/total09)*[(n14_d/n09_d)*(1+p_d/100)-1]",
        },
        "composition_swap": {
            "wednesday": {"n_dates_2009": int(n09[2]), "n_dates_2014": int(n14[2])},
            "thursday": {"n_dates_2009": int(n09[3]), "n_dates_2014": int(n14[3])},
        },
        "note": (
            "the literal naive identity (weighted p_d == p_total to 1e-9) fails by "
            "-0.001356 pp because 2009 has Wed=52, Thu=53 dates while 2014 has Wed=53, "
            "Thu=52; the corrected identity retaining n14/n09 factors passes at machine precision"
        ),
    }
    return obj


def _ref_row(recorder: CheckRecorder, rows_list: list[dict[str, Any]],
             cid: str, name: str, metric: str, computed: float,
             reference: float, tolerance: float, note: str = "",
             hard: bool = True) -> str:
    diff = abs(float(computed) - float(reference))
    ok = diff <= tolerance
    status = recorder.verdict(
        cid, "stage3_reference_anchors", name, ok,
        f"computed={computed:.10g}, reference={reference:.10g}, abs_diff={diff:.3e}",
        f"<= {tolerance:.3e}", note=note, warn_status="FAIL", hard=hard,
    )
    rows_list.append({
        "metric": metric,
        "computed_raw": float(computed),
        "reference_raw": float(reference),
        "abs_diff_raw": float(diff),
        "tolerance": float(tolerance),
        "status": status,
        "note": note,
    })
    return status


def run_reference_anchors(pt: dict[str, Any], pt2010: dict[str, Any],
                          annual_by_year: dict[int, dict[str, Any]],
                          recorder: CheckRecorder) -> list[dict[str, Any]]:
    """Checks every supplied rounded/exact anchor against raw computed values."""
    rows_list: list[dict[str, Any]] = []

    def rtol(nd: int) -> float:
        # Slightly beyond half an ulp of the printed decimal precision.
        return 0.6 * (10.0 ** (-nd))

    # Per-weekday 2009->2014 percent changes (3 decimals) and excess e_d (2 decimals).
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        _ref_row(recorder, rows_list, f"anchor_p_d_{name.lower()}", f"anchor p_d {name}",
                 f"p_d_{name}", pt["p_d_raw"][d], EXPECTED_P_D[d], rtol(3),
                 note="expected anchor rounded to 3 decimals")
        _ref_row(recorder, rows_list, f"anchor_e_d_{name.lower()}", f"anchor e_d {name}",
                 f"e_d_{name}", pt["e_d_raw"][d], EXPECTED_E_D[d], rtol(2),
                 note="expected anchor rounded to 2 decimals")

    # Group percent changes.
    for g in GROUP_ORDER:
        _ref_row(recorder, rows_list, f"anchor_p_group_{g.lower()}",
                 f"anchor p_group {g}", f"p_group_{g}",
                 pt["groups"][g]["p_group_raw"], EXPECTED_P_GROUP[g], rtol(3),
                 note="expected anchor rounded to 3 decimals")

    # Headline D, p_total, k.
    _ref_row(recorder, rows_list, "anchor_D", "anchor contrast D",
             "D", pt["D_raw"], EXPECTED_D, rtol(3),
             note="expected D raw -3.276 (display -3.28)")
    _ref_row(recorder, rows_list, "anchor_p_total", "anchor p_total",
             "p_total", pt["p_total_raw"], EXPECTED_P_TOTAL, rtol(4),
             note="expected rounded -4.31 (anchor -4.3059)")
    _ref_row(recorder, rows_list, "anchor_k", "anchor scaling factor k",
             "k", pt["k_raw"], EXPECTED_K, rtol(5),
             note="expected k rounded 0.95694")

    # Exact dependency W/E/G/delta references.
    ex_tol = 1e-8
    for key, ref, metric in [
        ("W2009_raw", REF_W2009, "W_2009"),
        ("E2009_raw", REF_E2009, "E_2009"),
        ("W2014_raw", REF_W2014, "W_2014"),
        ("E2014_raw", REF_E2014, "E_2014"),
        ("G2009_raw", REF_G2009, "G_2009"),
        ("G2014_raw", REF_G2014, "G_2014"),
        ("delta_raw", REF_DELTA, "delta"),
    ]:
        _ref_row(recorder, rows_list, f"anchor_{metric.lower()}", f"anchor {metric}",
                 metric, pt[key], ref, ex_tol,
                 note="unrounded dependency reference, tolerance 1e-8")

    # Decomposition context (descriptive, rounded anchors).
    for key, ref, metric, nd in [
        ("C_E_raw", REF_C_E, "C_E", 3),
        ("C_W_raw", REF_C_W, "C_W", 3),
        ("interaction_raw", REF_INTERACTION, "interaction", 4),
        ("share_E_raw", REF_SHARE_E, "share_E", 4),
        ("share_W_raw", REF_SHARE_W, "share_W", 3),
        ("recovery_raw", REF_RECOVERY, "recovery", 4),
    ]:
        _ref_row(recorder, rows_list, f"anchor_{metric.lower()}",
                 f"anchor decomposition {metric}", metric,
                 pt[key], ref, rtol(nd),
                 note="descriptive decomposition context anchor only")

    # 2010-anchor dependency comparison.
    _ref_row(recorder, rows_list, "anchor_2010_total", "2010 total births",
             "total_2010", float(pt2010["total_2009"]), float(REF_TOTAL_2010), 0.0,
             note="integer total exactly 4055975", hard=True)
    _ref_row(recorder, rows_list, "anchor_2010_W", "2010 weekday mean W",
             "W_2010", pt2010["W2009_raw"], REF_W2010, rtol(1),
             note="reference W2010 rounded 1 decimal")
    _ref_row(recorder, rows_list, "anchor_2010_E", "2010 weekend mean E",
             "E_2010", pt2010["E2009_raw"], REF_E2010, rtol(1),
             note="reference E2010 rounded 1 decimal")
    _ref_row(recorder, rows_list, "anchor_2010_G", "2010 gap G",
             "G_2010", pt2010["G2009_raw"], REF_G2010, ex_tol,
             note="2010 gap reference; 2009 fixed base is directed, not adjudicated")
    for d in DAY_LIST:
        name = DOW_NAMES[d]
        _ref_row(recorder, rows_list, f"anchor_2010_p_d_{name.lower()}",
                 f"2010->2014 p_d {name}", f"p_d_2010_{name}",
                 pt2010["p_d_raw"][d], REF_P_D_2010_2014[d], rtol(3),
                 note="2010-anchor weekday change reference rounded 3 decimals")
    for key, ref, metric in [
        ("p_TTh_raw", REF_P_TTH_2010, "p_TTh_2010"),
        ("p_MonFri_raw", REF_P_MONFRI_2010, "p_MonFri_2010"),
        ("p_weekend_raw", REF_P_WEEKEND_2010, "p_weekend_2010"),
        ("p_weekday_raw", REF_P_WEEKDAY_2010, "p_weekday_2010"),
        ("D_raw", REF_D_2010, "D_2010"),
    ]:
        _ref_row(recorder, rows_list, f"anchor_{metric.lower()}",
                 f"2010-anchor {metric}", metric, pt2010[key], ref, rtol(3),
                 note="2010-anchor reference rounded 3 decimals; comparison only")

    # Gap-tie 2009 vs 2010 and annual long-run anchors.
    gap_tie = abs(pt2010["G2009_raw"] - pt["G2009_raw"])
    _ref_row(recorder, rows_list, "anchor_gap_tie_2009_2010", "2009-2010 gap tie difference",
             "gap_abs_diff_2009_vs_2010", gap_tie, REF_GAP_TIE_2009_2010, ex_tol,
             note="2009 and 2010 gaps differ by only ~0.004 points; fixed base 2009 directed")
    g1994 = float(annual_by_year[1994]["G_raw"])
    g2014_annual = float(annual_by_year[2014]["G_raw"])
    _ref_row(recorder, rows_list, "anchor_G1994", "1994 gap G", "G_1994",
             g1994, REF_G1994, rtol(3), note="annual harmonised series context anchor")
    net_raw = g2014_annual - g1994
    _ref_row(recorder, rows_list, "anchor_net_1994_2014", "1994-2014 net gap change",
             "net_G_change_1994_2014", net_raw, REF_GAP_NET_1994_2014, rtol(2),
             note="dependency reports 8.92 (2-decimal rounding); raw 8.916132")
    # Cross-check annual-series G for piece years matches piece point G.
    for y, val in [(2009, pt["G2009_raw"]), (2014, pt["G2014_raw"]),
                   (2010, pt2010["G2009_raw"])]:
        diff = abs(float(annual_by_year[y]["G_raw"]) - float(val))
        recorder.verdict(
            f"annual_gap_matches_piece_{y}", "stage3_reference_anchors",
            f"annual gap series G matches {y} point gap",
            diff <= 1e-9,
            f"abs_diff={diff:.3e}",
            "<=1e-9",
            note="annual G and point G computed by same formula",
            warn_status="FAIL", hard=True,
        )
    return rows_list


def build_placebo_csv_rows(trials: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    for t in trials:
        p = t["point"]
        dd = t["day_level"]["D"]
        bd = t["seven_day_block"]["D"]
        row: dict[str, Any] = {
            "seed": t["seed"],
            "bootstrap_seed": t["bootstrap_seed"],
            "B": t["B"],
            "D_p_raw": p["D_p_raw"], "D_p_display": p["D_p_display"],
            "p_TTh_p_raw": p["p_TTh_p_raw"], "p_TTh_p_display": p["p_TTh_p_display"],
            "p_MonFri_p_raw": p["p_MonFri_p_raw"], "p_MonFri_p_display": p["p_MonFri_p_display"],
            "p_weekend_p_raw": p["p_weekend_p_raw"], "p_weekend_p_display": p["p_weekend_p_display"],
            "p_weekday_p_raw": p["p_weekday_p_raw"], "p_weekday_p_display": p["p_weekday_p_display"],
            "p_total_p_raw": p["p_total_p_raw"], "p_total_p_display": p["p_total_p_display"],
            "delta_p_raw": p["delta_p_raw"], "delta_p_display": p["delta_p_display"],
            "p_total_preserved_within_1e-9": t["p_total_preserved_within_1e-9"],
            "total_preserved_2009": t["preservation"]["2009"]["total_preserved"],
            "total_preserved_2014": t["preservation"]["2014"]["total_preserved"],
            "weekday_counts_preserved_2009": t["preservation"]["2009"]["weekday_counts_preserved"],
            "weekday_counts_preserved_2014": t["preservation"]["2014"]["weekday_counts_preserved"],
            "daily_multiset_preserved_2009": t["preservation"]["2009"]["daily_multiset_preserved"],
            "daily_multiset_preserved_2014": t["preservation"]["2014"]["daily_multiset_preserved"],
        }
        for pref, s in [("day_D", dd), ("block_D", bd)]:
            row[f"{pref}_point_raw"] = s["point_raw"]
            row[f"{pref}_point_display"] = s["point_display"]
            row[f"{pref}_median_raw"] = s["median_raw"]
            row[f"{pref}_median_display"] = s["median_display"]
            row[f"{pref}_lo_raw"] = s["lo_raw"]
            row[f"{pref}_lo_display"] = s["lo_display"]
            row[f"{pref}_hi_raw"] = s["hi_raw"]
            row[f"{pref}_hi_display"] = s["hi_display"]
            row[f"{pref}_se_raw"] = s["se_raw"]
            row[f"{pref}_se_display"] = s["se_display"]
            row[f"{pref}_frac_negative_raw"] = s["frac_negative_raw"]
            row[f"{pref}_frac_positive_raw"] = s["frac_positive_raw"]
            row[f"{pref}_contains_zero"] = s["contains_zero"]
            row[f"{pref}_excludes_zero"] = s["excludes_zero"]
            row[f"{pref}_below_zero"] = s["below_zero"]
            row[f"{pref}_above_zero"] = s["above_zero"]
            row[f"{pref}_point_in_interval"] = s["point_in_interval"]
            row[f"{pref}_nan_count"] = s["nan_count"]
        row["effective_verdict"] = t["verdict"]["effective_verdict"]
        row["verdict_clause_id"] = t["verdict"]["verdict_clause_id"]
        row["both_strata_contain_zero"] = t["both_strata_contain_zero"]
        row["near_zero"] = t["near_zero"]
        row["placebo_anomaly"] = t["placebo_anomaly"]
        rows.append(row)
    cols = list(rows[0].keys())
    return rows, cols


def build_placebo_public_json(trials: list[dict[str, Any]],
                              summary: dict[str, Any]) -> dict[str, Any]:
    """Drop private draw arrays before JSON serialisation; keep all summaries."""
    public_trials = []
    for t in trials:
        pub = {k: v for k, v in t.items()
               if k not in ("draw_D_day", "draw_D_block")}
        public_trials.append(pub)
    return {
        "trials": public_trials,
        "summary": summary,
        "design": (
            "five deterministic shuffled-birth placebo trials; seeds 101,202,303,404,505; "
            "within each year (2009 then 2014) permute 365 birth counts across date slots, "
            "preserving annual totals and weekday-label date counts; same day-level and "
            "seven-day-block bootstrap code path, B per protocol, fresh default_rng(12345) per stratum"
        ),
        "anomaly_recording_note": (
            "near_zero requires both strata D intervals to contain zero; anomalies are "
            "recorded explicitly in trial flags and summary rather than hidden"
        ),
    }


def build_reporting_values(*, pt: dict[str, Any], pt2010: dict[str, Any],
                           harm_info: dict[str, Any], annual_by_year: dict[int, dict[str, Any]],
                           annual_rows: list[dict[str, Any]],
                           day_s: dict[str, Any], blk_s: dict[str, Any],
                           verdict_obj: dict[str, Any], verdict_payload: dict[str, Any],
                           decomp: dict[str, Any], ub_json: dict[str, Any],
                           placebo_summary: dict[str, Any], trials: list[dict[str, Any]],
                           alt_result: dict[str, Any] | None,
                           repro: dict[str, Any], td: dict[str, Any],
                           identity_obj: dict[str, Any],
                           protocol: dict[str, Any],
                           sample_meta: dict[str, Any],
                           sample_fp: str, harmonized_fp: str) -> dict[str, Any]:
    """Complete machine-readable reporting payload; raw values + display strings."""
    g1994 = float(annual_by_year[1994]["G_raw"])
    g2010 = float(annual_by_year[2010]["G_raw"])
    g2014a = float(annual_by_year[2014]["G_raw"])
    net = g2014a - g1994

    ptr2010 = {
        "p_d_raw": {DOW_NAMES[d]: pt2010["p_d_raw"][d] for d in DAY_LIST},
        "p_d_display": {DOW_NAMES[d]: fmt(pt2010["p_d_raw"][d], 3, signed=True) for d in DAY_LIST},
        "p_TTh_raw": pt2010["p_TTh_raw"], "p_TTh_display": fmt(pt2010["p_TTh_raw"], 3, signed=True),
        "p_MonFri_raw": pt2010["p_MonFri_raw"], "p_MonFri_display": fmt(pt2010["p_MonFri_raw"], 3, signed=True),
        "p_weekend_raw": pt2010["p_weekend_raw"], "p_weekend_display": fmt(pt2010["p_weekend_raw"], 3, signed=True),
        "p_weekday_raw": pt2010["p_weekday_raw"], "p_weekday_display": fmt(pt2010["p_weekday_raw"], 3, signed=True),
        "D_raw": pt2010["D_raw"], "D_display": fmt(pt2010["D_raw"], 3, signed=True),
        "total_2010": float(pt2010["total_2009"]),
        "W_2010_raw": pt2010["W2009_raw"], "W_2010_display": fmt(pt2010["W2009_raw"], 1),
        "E_2010_raw": pt2010["E2009_raw"], "E_2010_display": fmt(pt2010["E2009_raw"], 1),
        "G_2010_raw": pt2010["G2009_raw"], "G_2010_display": fmt(pt2010["G2009_raw"], 2),
        "gap_abs_diff_2009_vs_2010_raw": abs(pt2010["G2009_raw"] - pt["G2009_raw"]),
        "gap_abs_diff_2009_vs_2010_display": fmt(abs(pt2010["G2009_raw"] - pt["G2009_raw"]), 6),
        "reference_D_2010_raw": REF_D_2010,
    }
    trial_Dp = [
        {"seed": t["seed"], "D_p_raw": t["point"]["D_p_raw"],
         "D_p_display": t["point"]["D_p_display"],
         "day_lo_raw": t["day_level"]["D"]["lo_raw"], "day_hi_raw": t["day_level"]["D"]["hi_raw"],
         "block_lo_raw": t["seven_day_block"]["D"]["lo_raw"],
         "block_hi_raw": t["seven_day_block"]["D"]["hi_raw"],
         "both_strata_contain_zero": t["both_strata_contain_zero"],
         "near_zero": t["near_zero"],
         "effective_verdict": t["verdict"]["effective_verdict"]}
        for t in trials
    ]

    return {
        "piece_plan_id": "gen_plan_experiment_3_idx3",
        "piece_title": "Did weekday births fall evenly after 2009?",
        "section": "weekday_specific_vs_uniform_weekday_fall_2009_2014",
        "verdict": verdict_obj["effective_verdict"],
        "verdict_clause_id": verdict_obj["verdict_clause_id"],
        "verdict_summary_line": verdict_payload["verdict_summary_line"],
        "rule_text_verbatim": RULE_TEXT,
        "threshold_point": THRESHOLD,
        "verdict_driving_rule": "D and two strata intervals only",
        "point_estimates": point_json(pt),
        "D_summary": {
            "D_point_raw": pt["D_raw"], "D_point_display": fmt(pt["D_raw"], 2, signed=True),
            "p_TTh_point_raw": pt["p_TTh_raw"], "p_TTh_point_display": fmt(pt["p_TTh_raw"], 2, signed=True),
            "p_MonFri_point_raw": pt["p_MonFri_raw"], "p_MonFri_point_display": fmt(pt["p_MonFri_raw"], 2, signed=True),
            "p_total_point_raw": pt["p_total_raw"], "p_total_point_display": fmt(pt["p_total_raw"], 2, signed=True),
            "threshold_point": THRESHOLD,
            "day_level": day_s["D"],
            "seven_day_block": blk_s["D"],
        },
        "day_level_summaries": day_s,
        "seven_day_block_summaries": blk_s,
        "verdict_payload": verdict_payload,
        "decomposition_context": decomp,
        "uniform_baseline_context": ub_json,
        "uniform_baseline_identity": ub_json["identity_check"],
        "observed_vs_uniform_baseline_residuals": ub_json["observed_vs_predicted"],
        "summaries_finite": {
            "all_finite": bool(all_finite_and_ordered(day_s)[0] and all_finite_and_ordered(blk_s)[0]),
            "max_nan_count_day_level": int(max_nan_count(day_s)),
            "max_nan_count_seven_day_block": int(max_nan_count(blk_s)),
            "all_quantile_orders_ok": bool(all_finite_and_ordered(day_s)[0] and all_finite_and_ordered(blk_s)[0]),
        },
        "sample": {
            "sample_fingerprint": sample_fp,
            "sample_fingerprint_definition": SAMPLE_FP_DEFINITION,
            "sample_item_count": 730,
            "k_folds": 1,
            "fold_value": 0,
            "harmonized_fingerprint": harmonized_fp,
            "harmonized_fingerprint_definition": HARM_FP_DEFINITION,
            "harmonized_rows": int(harm_info["n_rows"]),
            "n_by_dow_2009": [int(x) for x in sample_meta["n_by_dow_2009"]],
            "n_by_dow_2014": [int(x) for x in sample_meta["n_by_dow_2014"]],
        },
        "protocol": {k: protocol[k] for k in
                     ["seed", "B", "percentiles", "percentile_method", "SE_ddof",
                      "point_estimates_reported_separately_from_draw_medians",
                      "rng", "strata_labels", "no_seed_hunting"]},
        "long_run_context": {
            "G_1994_raw": g1994, "G_1994_display": fmt(g1994, 2),
            "G_2009_raw": pt["G2009_raw"], "G_2009_display": fmt(pt["G2009_raw"], 2),
            "G_2010_raw": g2010, "G_2010_display": fmt(g2010, 2),
            "G_2014_raw": pt["G2014_raw"], "G_2014_display": fmt(pt["G2014_raw"], 2),
            "net_G_change_1994_2014_raw": net, "net_G_change_1994_2014_display": fmt(net, 2, signed=True),
            "reference_G_1994_raw": REF_G1994,
            "reference_net_2dp_raw": REF_GAP_NET_1994_2014,
            "annual_series_rows": len(annual_rows),
            "annual_series_file": "results/annual_gap_series_1994_2014.csv",
            "note": "long-run 1994-2014 context only; no long-run verdict computed here",
        },
        "anchor_2010_comparison": ptr2010,
        "identity_checks": identity_obj,
        "trimmed_window_diagnostics": {
            "base": "full 365-day 2009/2014 sample; trimmed = first 364 dates each year (Dec 31 dropped)",
            "max_abs_D_diff_raw": td["max_abs_D_diff"],
            "max_abs_D_diff_display": fmt(td["max_abs_D_diff"], 6),
            "max_abs_delta_diff_raw": td["max_abs_delta_diff"],
            "max_abs_delta_diff_display": fmt(td["max_abs_delta_diff"], 6),
            "max_abs_p_total_diff_raw": td["max_abs_p_total_diff"],
            "max_abs_p_total_diff_display": fmt(td["max_abs_p_total_diff"], 6),
            "max_abs_e_d_diff_raw": td["max_abs_e_d_diff"],
            "max_abs_e_d_diff_display": fmt(td["max_abs_e_d_diff"], 6),
            "max_abs_p_d_diff_raw": td["max_abs_p_d_diff"],
            "max_abs_p_d_diff_display": fmt(td["max_abs_p_d_diff"], 6),
            "max_abs_group_diff_raw": td["max_abs_group_diff"],
            "max_abs_group_diff_display": fmt(td["max_abs_group_diff"], 6),
            "trimmed_per_dow_counts": td["trimmed_counts"],
            "note": "diagnostic only; not substituted for the 365-day point or verdict",
        },
        "placebo_summary": placebo_summary,
        "placebo_trial_D_p_points": trial_Dp,
        "alt_seed_sensitivity": alt_result if alt_result is not None else {"present": False},
        "reproducibility": {
            "rerun_seed": repro["seed"], "rerun_B": repro["B"],
            "all_arrays_identical": repro["all_arrays_identical"],
            "max_abs_diff_raw": repro["max_abs_diff_raw"],
            "n_comparisons": repro["n_comparisons"],
            "keys_compared": repro["keys_compared"],
        },
        "overlap_calibration": {
            "rows": harm_info["overlap_calibration"],
            "shared_by_year": harm_info["overlap_shared_by_year"],
            "max_abs_diff_raw": harm_info["overlap_max_abs_diff"],
            "min_abs_diff_raw": harm_info["overlap_min_abs_diff"],
            "note": harm_info["overlap_note"],
        },
        "deviations_and_limitations": {
            "composition_swap_naive_identity": (
                "naive birth-weighted identity residual = -0.0013558 pp because 2009 has "
                "52 Wed/53 Thu dates and 2014 has 53 Wed/52 Thu dates; corrected identity "
                "with n14/n09 factors passes at machine precision"
            ),
            "holiday_exclusion_and_out_of_hospital_controls": (
                "holiday exclusion, out-of-hospital/hospital controls and 2009-vs-2010 peak "
                "adjudication are out of scope for this piece and not performed"
            ),
            "decomposition_context": (
                "fixed-2009 decomposition is descriptive arithmetic context only; not verdict-driving"
            ),
            "e_d_auxiliary": (
                "e_d weekday excess changes and their intervals are auxiliary; verdict driven "
                "only by D and two strata intervals"
            ),
            "seven_day_block_window": (
                "block strata use first 364 dates (Dec 31 dropped: 2009 dow=4 Thursday, "
                "2014 dow=3 Wednesday); trimmed-window diagnostic differences reported"
            ),
        },
        "scope_caveats": SCOPE_CAVEATS,
    }


# Fingerprint definitions (newline-joined, no trailing newline).
SAMPLE_FP_DEFINITION = (
    "SHA-256 hex of the 730 piece-sample date ids YYYY-MM-DD (all 365 dates of 2009 "
    "plus all 365 dates of 2014 from SSA rows), sorted ascending and joined by newline "
    "with no trailing newline"
)
HARM_FP_DEFINITION = (
    "SHA-256 hex of all 7670 harmonised series date ids YYYY-MM-DD (1994-01-01..2014-12-31, "
    "CDC_NCHS 1994-1999 + SSA 2000-2014), sorted ascending and joined by newline with no "
    "trailing newline"
)
SCOPE_CAVEATS = [
    "D = p_TTh - p_MonFri is a bespoke diagnostic contrast; the -1.0-point threshold is the piece's pre-registered rule, not a standard statistical test",
    "day-level and seven-day-block intervals are percentile bootstrap intervals describing the stated resampling designs (within-year weekday category dates; 52 whole seven-day blocks from the first 364 dates), not causal confidence",
    "seven-day-block strata drop Dec 31 of each piece year (2009-12-31 Thursday, 2014-12-31 Wednesday), so their point-only recomputation slightly shifts per-dow point statistics; trimmed diagnostics report the shift",
    "e_d = p_d - p_total weekday excess percent changes are auxiliary readouts; their bootstrap intervals never override the D-based verdict and uniform_weekday_fall is never classified from e_d alone",
    "fixed-2009 gap decomposition (weekend-only and weekday-only steps, shares, recovery) is mechanical descriptive arithmetic, not causal attribution and not verdict-driving",
    "holiday-excluded recomputation, out-of-hospital/hospital checks and adjudication of the 2009-vs-2010 top-gap near-tie are outside this piece's scope and were not performed",
    "the harmonised series uses CDC/NCHS rows 1994-1999 and SSA rows 2000-2014; 2000-2003 CDC-SSA overlap is calibration only and never enters the analysis series",
    "sample is only the 730 SSA dates of 2009 and 2014; no full-year bootstrap or long-run 1994-2014 verdict is computed here",
]

# ---------------------------------------------------------------------------
# Part 5B: figure rendering (optional; aii-fig-gen chart generator)
# ---------------------------------------------------------------------------

def render_figure(spec_path: Path, out_prefix: Path, recorder: CheckRecorder) -> dict[str, Any]:
    """Render the forest panel if chart_gen is available via AII_FIG_SKILL_DIR."""
    skill_dir_raw = os.environ.get("AII_FIG_SKILL_DIR", "").strip()
    chart_gen = Path(skill_dir_raw) / "scripts" / "chart_gen.py" if skill_dir_raw else None
    if not chart_gen or not chart_gen.exists():
        recorder.add(
            "figure_rendering_optional", "stage3_figure",
            "optional aii-fig-gen forest panel rendering", "SKIP",
            "chart_gen.py not found", "AII_FIG_SKILL_DIR points to aii-fig-gen/charts",
            note="figure_spec.json and figure_plotted_values.json written; PNG/PDF optional",
        )
        return {"rendered": False, "status": "SKIP", "png": None, "pdf": None,
                "reason": "chart_gen.py not found via AII_FIG_SKILL_DIR"}
    cmd = [sys.executable, str(chart_gen), "--spec", str(spec_path), "--out", str(out_prefix)]
    logger.info(f"rendering figure via chart_gen: spec={display_path(spec_path)}, out_prefix={display_path(out_prefix)}")
    try:
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    except Exception as exc:
        reason = sanitize_text(f"{type(exc).__name__}: {exc}")
        recorder.add("figure_rendering_optional", "stage3_figure",
                     "optional aii-fig-gen forest panel rendering", "WARN",
                     reason, "chart_gen exits 0",
                     note="figure is optional; spec remains available", hard=False)
        return {"rendered": False, "status": "WARN", "png": None, "pdf": None,
                "reason": reason}
    if proc.returncode != 0:
        tail = sanitize_text((proc.stderr or proc.stdout or "").strip())[-600:]
        recorder.add("figure_rendering_optional", "stage3_figure",
                     "optional aii-fig-gen forest panel rendering", "WARN",
                     f"exit={proc.returncode}: {tail}", "chart_gen exits 0",
                     note="figure is optional; spec remains available", hard=False)
        return {"rendered": False, "status": "WARN", "png": None, "pdf": None,
                "reason": f"exit={proc.returncode}: {tail}"}
    png_path = Path(str(out_prefix) + ".png")
    pdf_path = Path(str(out_prefix) + ".pdf")
    ok = png_path.exists() and pdf_path.exists() and png_path.stat().st_size > 0 and pdf_path.stat().st_size > 0
    stdout_tail = sanitize_text((proc.stdout or "").strip())[-300:]
    png_rel = display_path(png_path)
    pdf_rel = display_path(pdf_path)
    if ok:
        recorder.add(
            "figure_rendering_optional", "stage3_figure",
            "optional aii-fig-gen forest panel rendered", "PASS",
            f"png_bytes={png_path.stat().st_size}, pdf_bytes={pdf_path.stat().st_size}", "both files exist and are non-empty",
            note=(stdout_tail + " | " if stdout_tail else "") + "rendered from figure_spec.json via chart_gen",
        )
        logger.info(f"figure rendered: {png_rel} ({png_path.stat().st_size} bytes), {pdf_rel}")
        return {"rendered": True, "status": "PASS", "png": png_rel, "pdf": pdf_rel,
                "stdout_tail": stdout_tail}
    recorder.add("figure_rendering_optional", "stage3_figure",
                 "optional aii-fig-gen forest panel rendered", "WARN",
                 f"png_exists={png_path.exists()}, pdf_exists={pdf_path.exists()}", "both files exist and non-empty",
                 note="chart_gen exited 0 but expected files missing", hard=False)
    return {"rendered": False, "status": "WARN", "png": None, "pdf": None,
            "reason": "chart_gen exited 0 but output files missing"}


# ---------------------------------------------------------------------------
# Part 5B-1: runtime setup, npz store, decomposition CSV, independent recheck
# ---------------------------------------------------------------------------

def configure_logging(out_root: Path) -> None:
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}", filter=_log_filter)
    logger.add(str(logs_dir / "run.log"), rotation="30 MB", level="DEBUG", filter=_log_filter)


def set_resource_limits() -> None:
    """CPU-time and virtual-memory caps for the 2-vCPU / 16 GB container."""
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
    except (ValueError, OSError) as exc:
        logger.warning(f"could not set RLIMIT_CPU: {exc}")
    try:
        ram_cap = 4 * 1024 ** 3   # well under the 16 GB cgroup limit
        resource.setrlimit(resource.RLIMIT_AS, (ram_cap, ram_cap))
    except (ValueError, OSError) as exc:
        logger.warning(f"could not set RLIMIT_AS: {exc}")


NPZ_DRAW_KEYS = [
    "D", "p_d", "e_d", "p_TTh", "p_MonFri", "p_weekend", "p_weekday", "p_total",
    "G_2009", "G_2014", "delta", "C_E", "C_W", "interaction",
    "share_E", "share_W", "recovery",
    "m_2009", "m_2014", "W_2009", "E_2009", "W_2014", "E_2014",
    "total_2009", "total_2014",
]


def save_bootstrap_npz(path: Path, dd_day: dict[str, Any], dd_blk: dict[str, Any],
                       trials: list[dict[str, Any]], seed: int, B: int) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, Any] = {}
    for prefix, draws in [("day", dd_day), ("block", dd_blk)]:
        for k in NPZ_DRAW_KEYS:
            arr = np.asarray(draws[k], dtype=np.float64)
            arrays[f"{prefix}_{k}"] = arr
            shapes[f"{prefix}_{k}"] = list(arr.shape)
    # Private placebo draw arrays (day-level and block-level D draws), shape (5,B).
    arrays["placebo_D_day"] = np.stack(
        [np.asarray(t["draw_D_day"], dtype=np.float64) for t in trials], axis=0
    )
    arrays["placebo_D_block"] = np.stack(
        [np.asarray(t["draw_D_block"], dtype=np.float64) for t in trials], axis=0
    )
    arrays["placebo_Dp_point"] = np.array(
        [float(t["point"]["D_p_raw"]) for t in trials], dtype=np.float64
    )
    arrays["meta_seed"] = np.array(int(seed), dtype=np.int64)
    arrays["meta_B"] = np.array(int(B), dtype=np.int64)
    shapes["placebo_D_day"] = [len(trials), int(B)]
    shapes["placebo_D_block"] = [len(trials), int(B)]
    shapes["placebo_Dp_point"] = [len(trials)]
    shapes["meta_seed"] = []
    shapes["meta_B"] = []
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    logger.info(f"wrote bootstrap draws npz {path}: keys={len(arrays)}")
    return {
        "keys": sorted(arrays.keys()),
        "shapes": shapes,
        "B": int(B), "seed": int(seed),
        "compression": "np.savez_compressed",
    }


def build_decomp_summary_rows(decomp: dict[str, Any], day_s: dict[str, Any],
                              blk_s: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Optional descriptive decomposition context point + bootstrap intervals."""
    items = [
        ("delta", "delta_raw", "delta_display"),
        ("C_E", "C_E_raw", "C_E_display"),
        ("C_W", "C_W_raw", "C_W_display"),
        ("interaction", "interaction_raw", "interaction_display"),
        ("share_E", "share_E_raw", "share_E_display"),
        ("share_W", "share_W_raw", "share_W_display"),
        ("recovery", "recovery_raw", "recovery_display"),
    ]
    rows: list[dict[str, Any]] = []
    for metric, raw_key, disp_key in items:
        row: dict[str, Any] = {
            "metric": metric,
            "point_raw": float(decomp[raw_key]),
            "point_display": decomp[disp_key],
            "base_year": 2009,
            "descriptive_only": True,
            "verdict_driving": False,
        }
        flatten_summary(row, f"day_{metric}", day_s[metric])
        flatten_summary(row, f"block_{metric}", blk_s[metric])
        rows.append(row)
    cols = list(rows[0].keys())
    return rows, cols


def run_independent_recheck(out_root: Path, results_dir: Path, data_dir: Path,
                           recorder: CheckRecorder) -> dict[str, Any] | None:
    """Run the separate stdlib-csv + manual-percentile audit script if present."""
    script = WORKDIR / "results" / "independent_recheck.py"
    if not script.exists():
        recorder.add(
            "independent_recheck_script_present", "stage8_independent_recheck",
            "independent recheck script present and run", "SKIP",
            f"missing {script.name}", "results/independent_recheck.py exists",
            note="optional independent audit not available", hard=False,
        )
        return None
    cmd = [sys.executable, str(script), "--root", str(out_root), "--data-dir", str(data_dir)]
    logger.info("running independent recheck")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except Exception as exc:
        recorder.add("independent_recheck_execution", "stage8_independent_recheck",
                     "independent recheck execution", "FAIL",
                     f"{type(exc).__name__}: {exc}", "script exits 0", hard=True)
        raise
    if proc.returncode != 0:
        tail = sanitize_text((proc.stderr or proc.stdout or "").strip())[-800:]
        recorder.add("independent_recheck_execution", "stage8_independent_recheck",
                     "independent recheck execution", "FAIL",
                     f"exit={proc.returncode}: {tail}", "script exits 0", hard=True)
        raise ContractError(f"independent recheck failed: {tail}")
    out_json = results_dir / "independent_recheck.json"
    if not out_json.exists():
        recorder.add("independent_recheck_output", "stage8_independent_recheck",
                     "independent recheck output JSON written", "FAIL",
                     "independent_recheck.json missing", "file exists", hard=True)
        raise ContractError("independent recheck did not write independent_recheck.json")
    obj = json.loads(out_json.read_text(encoding="utf-8"))
    ok = bool(obj.get("all_pass"))
    recorder.verdict(
        "independent_recheck_agrees", "stage8_independent_recheck",
        "separate-code-path independent recheck agrees with parent outputs",
        ok,
        f"all_pass={ok}, n_checks={obj.get('n_checks')}, max_abs_diff={obj.get('max_abs_diff')}",
        "every comparison within declared tolerance",
        note=("stdlib csv + manual percentile/median/SE; raw CSV recomputation and npz "
              "draw summaries compared against parent JSON"),
        warn_status="FAIL", hard=True,
    )
    logger.info(
        f"independent recheck: all_pass={ok} n_checks={obj.get('n_checks')} "
        f"max_abs_diff={obj.get('max_abs_diff')} "
        f"stdout_tail={sanitize_text((proc.stdout or '').strip())[-250:]}"
    )
    return obj


def validate_exp_gen_sol_out_shape(payload: dict[str, Any]) -> None:
    """Local shape check before writing (external aii-json validator still runs)."""
    if not isinstance(payload, dict):
        raise ContractError("payload is not an object")
    if set(payload.keys()) != {"metadata", "datasets"}:
        raise ContractError(f"top-level keys must be metadata/datasets, got {list(payload.keys())}")
    if not isinstance(payload["metadata"], dict):
        raise ContractError("metadata must be an object")
    ds = payload["datasets"]
    if not isinstance(ds, list) or len(ds) < 1:
        raise ContractError("datasets must be a non-empty list")
    for i, d in enumerate(ds):
        if not isinstance(d, dict) or set(d.keys()) != {"dataset", "examples"}:
            raise ContractError(f"dataset[{i}] keys must be dataset/examples")
        if not isinstance(d["dataset"], str) or not d["dataset"]:
            raise ContractError(f"dataset[{i}].dataset must be non-empty string")
        ex = d["examples"]
        if not isinstance(ex, list) or len(ex) < 1:
            raise ContractError(f"dataset[{i}].examples must be a non-empty list")
        for j, e in enumerate(ex):
            if not isinstance(e, dict):
                raise ContractError(f"dataset[{i}].examples[{j}] not an object")
            if not isinstance(e.get("input"), str) or not isinstance(e.get("output"), str):
                raise ContractError(f"dataset[{i}].examples[{j}] input/output must be strings")
            for k, v in e.items():
                if k in ("input", "output"):
                    continue
                if not (k.startswith("metadata_") or k.startswith("predict_")):
                    raise ContractError(f"dataset[{i}].examples[{j}] forbidden key {k}")
                if k.startswith("metadata_"):
                    # schema pattern is metadata_[a-zA-Z_][a-zA-Z0-9_]*
                    tail = k[len("metadata_"):]
                    if not tail or not (tail[0].isalpha() or tail[0] == "_") \
                            or not all(ch.isalnum() or ch == "_" for ch in tail):
                        raise ContractError(f"bad metadata key {k}")
                if k.startswith("predict_") and not isinstance(v, str):
                    raise ContractError(f"predict value must be string for {k}")
    logger.info("local exp_gen_sol_out shape check passed")


def build_method_dict(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "weekday_specific_vs_uniform_weekday_fall_2009_2014_two_strata_bootstrap",
        "definitions": {
            "m_d_y": "per-calendar-date mean births for weekday d and year y = total births on dow d / number of dates with dow d",
            "p_d": "100*(m_d_2014 - m_d_2009)/m_d_2009 percent",
            "p_total": "100*(total_births_2014/total_births_2009 - 1) percent",
            "k": "total_births_2014/total_births_2009",
            "e_d": "p_d - p_total percentage points (auxiliary weekday excess)",
            "M_group": "date-weighted mean over group dates: sum_d births_d / sum_d n_d = sum_d n_d*m_d / sum_d n_d",
            "p_group": "100*(M_group_2014/M_group_2009 - 1) percent",
            "D": "p_TTh - p_MonFri percentage points, TTh={Tue,Wed,Thu}, MonFri={Mon,Fri}",
            "G": "100*(W-E)/W percent, W weekday births per weekday date, E weekend births per weekend date",
            "delta": "G2014 - G2009 percentage points",
            "decomposition": "C_E=100*(W_2009-E_2014)/W_2009-G2009; C_W=100*(W_2014-E_2009)/W_2014-G2009; interaction=delta-C_E-C_W; share=C/delta; recovery=(C_E+C_W)/delta (descriptive, base 2009)",
            "uniform_baseline": "every date scaled by k -> p_d*=p_total, e_d*=0, D*=0, delta*=0, G2014*=G2009",
        },
        "rule_text": RULE_TEXT,
        "threshold_point": THRESHOLD,
        "seed": protocol["seed"],
        "B": protocol["B"],
        "alt_seed": ALT_SEED,
        "placebo_seeds": PLACEBO_SEEDS,
        "day_level_bootstrap": protocol["day_level_strata"],
        "seven_day_block_bootstrap": protocol["seven_day_block_strata"],
        "rng_draw_order": protocol["rng_draw_order"],
        "no_seed_hunting": True,
    }


ROUNDING_RULES = (
    "Raw fields keep full double precision. Presentation strings: totals and date counts are exact "
    "integers; per-date means/SDs/SEs 1 decimal; percent changes p_d, p_group, p_total, D and e_d "
    "2 decimals (percentage points); W/E/G and gap contributions/interactions/shares/recovery "
    "2 decimals in tables except share_E/share_W/recovery 3 decimals and interaction 4 decimals "
    "in context fields; bootstrap medians, 95% bounds and SE ddof=1 2 decimals for every statistic; "
    "fraction-negative/positive 3 decimals; k 5 decimals; raw float fields beside every display value."
)


def collect_artifacts(out_root: Path, results_dir: Path, *, fig_result: dict[str, Any],
                      recheck_obj: dict[str, Any] | None,
                      n_year_rows: int, n_week_rows: int, n_group_rows: int,
                      n_trials: int, n_ub_rows: int, n_annual_rows: int,
                      n_trim_rows: int, n_decomp_rows: int, n_ref_rows: int,
                      n_records: int, npz_info: dict[str, Any],
                      harm_info: dict[str, Any], sample_meta: dict[str, Any]) -> dict[str, Any]:
    """Artifact map with relative paths, bytes, sha256, row counts and brief descriptions."""
    artifacts: dict[str, Any] = {}

    def add(key: str, filename: str, label: str, description: str, rows: Any = None,
            subdir: str = "results") -> None:
        p = results_dir / filename if subdir == "results" else out_root / filename
        if p.exists():
            artifacts[key] = file_artifact(p, out_root, label, description, rows)

    add("data_provenance", "data_provenance.json", "data_provenance",
        "raw-file bytes/sha256/route and raw-table + harmonisation contract summaries; overlap calibration", None)
    add("year_means", "year_means_2009_2014.csv", "year_means",
        "2009 and 2014 date counts, totals, weekday/weekend means, G, population/sample SDs and SEs", n_year_rows)
    add("weekday_changes", "weekday_changes_2009_2014.csv", "weekday_changes",
        "Monday-Sunday p_d, e_d point values and both-strata bootstrap intervals; auxiliary e_d signs", n_week_rows)
    add("group_changes", "group_changes_2009_2014.csv", "group_changes",
        "TTh, MonFri, weekend and weekday date-weighted combined percent changes and both-strata intervals", n_group_rows)
    add("D_summary_json", "D_summary.json", "D_summary_json",
        "contrast D point, p_TTh/p_MonFri/p_total, both-strata D summaries and the literal verdict object", None)
    add("D_summary_csv", "D_summary.csv", "D_summary_csv",
        "one flattened row with D point, day/block intervals, verdict booleans and clause id", 1)
    add("bootstrap_summary", "bootstrap_summary.json", "bootstrap_summary",
        "full shared protocol plus point estimates and median/95% percentile summaries for every statistic, both strata", None)
    add("bootstrap_draws", "bootstrap_draws.npz", "bootstrap_draws",
        f"float draw arrays: day/block strata keys {NPZ_DRAW_KEYS}; placebo D draw matrices; seed/B metadata",
        npz_info.get("keys"))
    add("verdict_json", "verdict.json", "verdict_json",
        "literal pre-registered rule, booleans, clause id, e_d sign summary, descriptive decomposition and uniform-baseline context", None)
    add("placebo_trials_json", "placebo_trials.json", "placebo_trials_json",
        "five shuffled-birth placebo trials, preservation checks, both-strata summaries and recorded anomaly flags", n_trials)
    add("placebo_trials_csv", "placebo_trials.csv", "placebo_trials_csv",
        "one flattened row per placebo trial with D_p, point summaries, two-strata intervals and near-zero/anomaly flags", n_trials)
    add("uniform_baseline_json", "uniform_baseline.json", "uniform_baseline_json",
        "uniform proportional-decline null predictions, observed-vs-predicted residuals and identity checks", None)
    add("uniform_baseline_csv", "uniform_baseline.csv", "uniform_baseline_csv",
        "one row per weekday p_d/e_d and contrast summary comparing observed values with uniform-baseline predictions", n_ub_rows)
    add("annual_gap_series", "annual_gap_series_1994_2014.csv", "annual_gap_series",
        "harmonised annual weekday/weekend totals, per-date means W/E and gap G, 1994-2014", n_annual_rows)
    add("trimmed_window_diagnostics", "trimmed_window_diagnostics.csv", "trimmed_window_diagnostics",
        "full 365-day vs Jan1-Dec30 trimmed per-dow/group point values and differences (diagnostic only)", n_trim_rows)
    add("trimmed_window_json", "trimmed_window_diagnostics.json", "trimmed_window_json",
        "trimmed point stats, per-metric diffs, trimmed weekday counts and max shifts", None)
    add("toy_unit_tests", "toy_unit_tests.json", "toy_unit_tests",
        "toy cases for formulas/bootstrap, and synthetic verdict branch cases with expected/applied labels", None)
    add("alt_seed_sensitivity", "alt_seed_sensitivity.json", "alt_seed_sensitivity",
        "seed 12346 day/block D endpoints and verdict comparison (optional sensitivity; no tuning)", None)
    add("reproducibility_rerun", "reproducibility_rerun.json", "reproducibility_rerun",
        "same-seed same-B rerun array comparisons per stratum and key, max abs diff", None)
    add("overlap_calibration", "overlap_calibration.csv", "overlap_calibration",
        "CDC-vs-SSA 2000-2003 same-year gap calibration rows (calibration only, not analysis rows)", 4)
    add("identity_checks", "identity_checks.json", "identity_checks",
        "naive birth-weighted identity residuals (composition-swap deviation) and corrected identity factor result", None)
    add("gap_decomposition_context", "gap_decomposition_context.json", "gap_decomposition_context",
        "descriptive fixed-2009 gap decomposition context; not verdict-driving", None)
    add("gap_decomposition_summary", "gap_decomposition_summary.csv", "gap_decomposition_summary",
        "delta/C_E/C_W/interaction/share/recovery points plus day/block bootstrap intervals (auxiliary descriptive)", n_decomp_rows)
    add("reference_checks", "reference_checks.csv", "reference_checks",
        "computed raw vs reference anchor values, abs differences, tolerances and PASS status", n_ref_rows)
    add("reporting_values", "reporting_values.json", "reporting_values",
        "machine-readable headline raw + display values and structured verdict, baseline, placebo, sensitivity and caveat context", None)
    add("checks_json", "checks.json", "checks_json",
        "all PASS/WARN/SKIP/FAIL check records with values, limits and notes plus summary counts", n_records)
    add("checks_csv", "checks.csv", "checks_csv",
        "same check records flattened as CSV", n_records)
    add("independent_recheck_json", "independent_recheck.json", "independent_recheck_json",
        "separate stdlib csv + manual percentile audit comparisons, all_pass and max abs diff", None)
    add("independent_recheck_script", "independent_recheck.py", "independent_recheck_script",
        "standalone independent recheck script (stdlib csv + manual percentile/median/SE; reads parent results)", None)
    add("figure_spec", "figure_spec.json", "figure_spec",
        "aii-fig-gen panel/forest spec drawing e_d Monday-Sunday and D under both strata intervals", None)
    add("figure_plotted_values", "figure_plotted_values.json", "figure_plotted_values",
        "exactly the plotted rows: 16 rows (8 categories x 2 strata panels) with value and interval raw numbers", 16)
    if fig_result.get("rendered") or (results_dir / "weekday_excess_and_D.png").exists():
        add("figure_png", "weekday_excess_and_D.png", "figure_png",
            "rendered forest panel PNG (optional figure)", None)
        add("figure_pdf", "weekday_excess_and_D.pdf", "figure_pdf",
            "rendered forest panel PDF (optional figure)", None)
    return artifacts


# ---------------------------------------------------------------------------
# Part 5B-2: full pipeline (analysis -> outputs -> checks -> payload)
# ---------------------------------------------------------------------------

def run_pipeline(out_root: Path, B: int, seed: int, toy_B: int,
                 write_payload: bool = True) -> dict[str, Any]:
    t_start = time.time()
    configure_logging(out_root)
    results_dir = out_root / "results"
    logs_dir = out_root / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    set_resource_limits()

    is_smoke = out_root != WORKDIR
    run_mode = "smoke" if is_smoke else "full"
    rel_root = "." if out_root == WORKDIR else out_root.relative_to(WORKDIR).as_posix()
    logger.info(
        f"run start: out_root={rel_root} mode={run_mode} B={B} seed={seed} "
        f"toy_B={toy_B} payload={write_payload}"
    )
    rec = CheckRecorder()
    data_dir = WORKDIR / "data"

    # Writer-supplied reader prose (results/reader_text.json) if already present.
    prose_path = results_dir / "reader_text.json"
    prose_present = prose_path.exists()
    prose: dict[str, Any] = {}
    if prose_present:
        try:
            loaded_prose = json.loads(prose_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ContractError(f"results/reader_text.json is not valid JSON: {type(exc).__name__}: {exc}")
        if not isinstance(loaded_prose, dict):
            raise ContractError("results/reader_text.json must contain a JSON object")
        prose = loaded_prose
        logger.info(f"loaded writer prose keys: {sorted(prose.keys())}")

    # ------------------------------------------------------------ stages 1-2
    logger.info("stage 1-2: raw file provenance, raw contracts, harmonisation, overlap calibration")
    prov = prepare_raw_files(data_dir, rec)
    cdc_df, cdc_summary = load_raw_table(
        data_dir / CDC_FILE, "cdc", "CDC_NCHS", 3652, 1994, 2003, rec
    )
    ssa_df, ssa_summary = load_raw_table(
        data_dir / SSA_FILE, "ssa", "SSA", 5479, 2000, 2014, rec
    )
    harm = harmonize_and_validate(cdc_df, ssa_df, rec)
    harm_df = harm["data"]

    harm_ids = sorted(str(d) for d in harm_df["date"])
    harm_fp = sha256_text("\n".join(harm_ids))
    harm_fp_format_ok = (len(harm_fp) == 64 and all(c in "0123456789abcdef" for c in harm_fp))
    rec.verdict(
        "harmonized_fingerprint_sha256", "stage2_raw_contract",
        "SHA-256 fingerprint of 7670 harmonised ISO date ids",
        harm_fp_format_ok, harm_fp,
        "64 hexadecimal chars, SHA-256 of sorted newline-joined ids",
        note="harmonised series fingerprint; sample fingerprint recorded below",
        warn_status="FAIL", hard=True,
    )

    # ------------------------------------------------- annual long-run series
    logger.info("stage 3 context: annual harmonised gap series 1994-2014")
    annual_rows, annual_cols = build_annual_gap_rows(harm_df)
    annual_by_year = {int(r["year"]): r for r in annual_rows}
    write_csv_rows(results_dir / "annual_gap_series_1994_2014.csv", annual_rows, annual_cols)
    rec.verdict(
        "annual_series_rows", "stage3_context",
        "annual gap series rows 1994-2014", len(annual_rows) == 21,
        f"{len(annual_rows)}", "==21", hard=True,
    )

    # ------------------------------------------------- CDC-SSA overlap CSV
    overlap_rows = harm["overlap_calibration"]
    overlap_cols = [
        "year", "shared_dates", "cdc_W", "cdc_E", "cdc_G",
        "ssa_W", "ssa_E", "ssa_G", "signed_diff_cdc_minus_ssa", "abs_diff",
    ]
    write_csv_rows(results_dir / "overlap_calibration.csv", overlap_rows, overlap_cols)

    # ----------------------------------------------------------- sample years
    logger.info("stage 2b: piece sample 2009 & 2014 SSA rows (730 dates)")
    sample_df = harm_df[harm_df["year"].isin(PIECE_YEARS)].copy()
    sample_df = sample_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    sample_ids_sorted = sorted(str(d) for d in sample_df["date"])
    sample_fp = sha256_text("\n".join(sample_ids_sorted))
    sample_fp_format_ok = (len(sample_fp) == 64 and all(c in "0123456789abcdef" for c in sample_fp))

    sample_by_year: dict[int, tuple[list[dt.date], np.ndarray]] = {}
    sample_sdata: dict[int, dict[str, Any]] = {}
    for y in PIECE_YEARS:
        sub = harm_df[harm_df["year"] == y].sort_values("date", kind="mergesort")
        dates_y = list(sub["date"])
        births_y = sub["births"].to_numpy(dtype=np.float64)
        sample_by_year[y] = (dates_y, births_y)
        sample_sdata[y] = build_year_stats(dates_y, births_y, y, source="SSA")

    s09 = sample_sdata[2009]
    s14 = sample_sdata[2014]
    n09 = np.asarray(s09["counts_by_dow"], dtype=np.int64)
    n14 = np.asarray(s14["counts_by_dow"], dtype=np.int64)
    sample_src_counts = sample_df["source"].value_counts().to_dict()

    rec.verdict(
        "sample_rows_730", "stage2_sample_contract",
        "sample rows (2009 and 2014 SSA dates)", len(sample_df) == 730,
        f"{len(sample_df)}", "==730", hard=True,
    )
    rec.verdict(
        "sample_year_2009_rows", "stage2_sample_contract",
        "sample rows for 2009", int((sample_df["year"] == 2009).sum()) == 365,
        f"{int((sample_df['year'] == 2009).sum())}", "==365", hard=True,
    )
    rec.verdict(
        "sample_year_2014_rows", "stage2_sample_contract",
        "sample rows for 2014", int((sample_df["year"] == 2014).sum()) == 365,
        f"{int((sample_df['year'] == 2014).sum())}", "==365", hard=True,
    )
    rec.verdict(
        "sample_source_all_ssa", "stage2_sample_contract",
        "sample rows source is SSA only", set(sample_src_counts.keys()) == {"SSA"} and
        sample_src_counts.get("SSA", 0) == 730,
        str(sample_src_counts), "only SSA, 730 rows", hard=True,
    )
    rec.verdict(
        "sample_date_span", "stage2_sample_contract",
        "sample date span 2009-01-01..2014-12-31",
        str(min(sample_df["date"])) == "2009-01-01" and str(max(sample_df["date"])) == "2014-12-31",
        f"min={min(sample_df['date'])}, max={max(sample_df['date'])}",
        "2009-01-01..2014-12-31", hard=True,
    )
    rec.verdict(
        "sample_fingerprint_sha256", "stage2_sample_contract",
        "SHA-256 fingerprint of sorted 730 sample ISO date ids",
        sample_fp_format_ok, sample_fp,
        "64 hex chars, SHA-256 of sorted newline-joined ids",
        note=("sample_item_count=730; definition recorded as sample_fingerprint_definition"),
        warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "sample_n_by_dow_2009", "stage2_sample_contract",
        "2009 date counts by Monday-Sunday", n09.tolist() == [52, 52, 52, 53, 52, 52, 52],
        str(n09.tolist()), "[52,52,52,53,52,52,52]", hard=True,
    )
    rec.verdict(
        "sample_n_by_dow_2014", "stage2_sample_contract",
        "2014 date counts by Monday-Sunday", n14.tolist() == [52, 52, 53, 52, 52, 52, 52],
        str(n14.tolist()), "[52,52,53,52,52,52,52]", hard=True,
    )
    g09 = s09["gap"]
    g14 = s14["gap"]
    rec.verdict(
        "sample_weekday_dates", "stage2_sample_contract",
        "weekday date counts 261 each year and weekend 104 each year",
        (g09["n_weekday_dates"] == 261 and g14["n_weekday_dates"] == 261
         and g09["n_weekend_dates"] == 104 and g14["n_weekend_dates"] == 104),
        f"2009 weekday={g09['n_weekday_dates']} weekend={g09['n_weekend_dates']}; "
        f"2014 weekday={g14['n_weekday_dates']} weekend={g14['n_weekend_dates']}",
        "weekday=261, weekend=104 each year", hard=True,
    )
    tth09 = int(n09[[1, 2, 3]].sum()); monfri09 = int(n09[[0, 4]].sum())
    tth14 = int(n14[[1, 2, 3]].sum()); monfri14 = int(n14[[0, 4]].sum())
    rec.verdict(
        "sample_group_date_counts", "stage2_sample_contract",
        "TTh 157 and MonFri 104 dates each year",
        tth09 == 157 and tth14 == 157 and monfri09 == 104 and monfri14 == 104,
        f"2009 TTh={tth09} MonFri={monfri09}; 2014 TTh={tth14} MonFri={monfri14}",
        "TTh=157, MonFri=104 each year", hard=True,
    )
    totals_ok = (
        int(round(float(s09["total"]))) == EXPECTED_TOTAL_2009
        and int(round(float(s14["total"]))) == EXPECTED_TOTAL_2014
    )
    rec.verdict(
        "sample_total_births", "stage2_sample_contract",
        "annual total births 2009 and 2014",
        totals_ok, f"2009={int(round(float(s09['total'])))}; 2014={int(round(float(s14['total'])))}",
        f"{EXPECTED_TOTAL_2009}; {EXPECTED_TOTAL_2014}", hard=True,
    )
    splits_ok = (
        int(round(float(g09["weekday_total"]))) == EXPECTED_WEEKDAY_TOTAL_2009
        and int(round(float(g09["weekend_total"]))) == EXPECTED_WEEKEND_TOTAL_2009
        and int(round(float(g14["weekday_total"]))) == EXPECTED_WEEKDAY_TOTAL_2014
        and int(round(float(g14["weekend_total"]))) == EXPECTED_WEEKEND_TOTAL_2014
    )
    rec.verdict(
        "sample_weekday_weekend_totals", "stage2_sample_contract",
        "weekday/weekend birth totals 2009 and 2014",
        splits_ok,
        f"2009 weekday={int(round(float(g09['weekday_total'])))} weekend={int(round(float(g09['weekend_total'])))}; "
        f"2014 weekday={int(round(float(g14['weekday_total'])))} weekend={int(round(float(g14['weekend_total'])))}",
        f"2009 {EXPECTED_WEEKDAY_TOTAL_2009}/{EXPECTED_WEEKEND_TOTAL_2009}; "
        f"2014 {EXPECTED_WEEKDAY_TOTAL_2014}/{EXPECTED_WEEKEND_TOTAL_2014}", hard=True,
    )

    hash_order = encode_hash_order(seed, sample_ids_sorted)
    fold_first = fold_of(seed, sample_ids_sorted[0], k=1)
    rec.verdict(
        "sample_fold_value_zero", "stage2_sample_contract",
        "sample fold value for k=1", fold_first == 0,
        f"fold(first id {sample_ids_sorted[0]})={fold_first}; k_folds=1",
        "int(SHA-256('<seed>:<id>'),16) mod 1 = 0", hard=True,
    )
    rec.add(
        "sample_processing_order_hash_info", "stage2_sample_contract",
        "sample deterministic processing order", "PASS",
        f"first3={hash_order[:3]}; last={hash_order[-1]}",
        "ascending SHA-256('<seed>:<item id>') (information; k_folds=1)",
        note="order recorded for protocol audit; bootstrap draws use ascending calendar-date vals per dow",
    )

    sample_meta: dict[str, Any] = {
        "sample_rows": 730,
        "n_dates_2009": int(s09["n_dates"]), "n_dates_2014": int(s14["n_dates"]),
        "n_by_dow_2009": [int(x) for x in n09.tolist()],
        "n_by_dow_2014": [int(x) for x in n14.tolist()],
        "weekday_dates_2009": int(g09["n_weekday_dates"]),
        "weekend_dates_2009": int(g09["n_weekend_dates"]),
        "weekday_dates_2014": int(g14["n_weekday_dates"]),
        "weekend_dates_2014": int(g14["n_weekend_dates"]),
        "weekday_total_2009": float(g09["weekday_total"]),
        "weekend_total_2009": float(g09["weekend_total"]),
        "weekday_total_2014": float(g14["weekday_total"]),
        "weekend_total_2014": float(g14["weekend_total"]),
        "total_2009": float(s09["total"]),
        "total_2014": float(s14["total"]),
        "n_TTh_dates_2009": tth09, "n_MonFri_dates_2009": monfri09,
        "n_TTh_dates_2014": tth14, "n_MonFri_dates_2014": monfri14,
        "date_min": "2009-01-01", "date_max": "2014-12-31",
        "sample_ids_first": sample_ids_sorted[0], "sample_ids_last": sample_ids_sorted[-1],
        "processing_order_first3": [str(x) for x in hash_order[:3]],
        "processing_order_last": str(hash_order[-1]),
        "fold_value_first_item": int(fold_first),
        "k_folds": 1,
        "source": "SSA",
    }

    # ---------------------------------------------------------- block layouts
    logger.info("stage 2c: seven-day-block layouts (first 364 dates; Dec 31 dropped)")
    layouts: dict[int, dict[str, Any]] = {}
    for y in (2009, 2014):
        layouts[y] = build_block_layout(sample_sdata[y], y, rec)

    # ------------------------------------------------------- point estimates
    logger.info("stage 3: point estimates and reference anchors")
    pt = compute_point_stats(s09, s14)

    sub10 = harm_df[harm_df["year"] == 2010].sort_values("date", kind="mergesort")
    s10 = build_year_stats(list(sub10["date"]), sub10["births"].to_numpy(dtype=np.float64),
                           2010, source="SSA")
    pt2010 = compute_point_stats(s10, s14)
    rec.verdict(
        "reference_2010_year_rows", "stage3_reference_anchors",
        "reference 2010 SSA rows present (365 dates)", int(s10["n_dates"]) == 365,
        f"{int(s10['n_dates'])}", "==365", hard=True,
    )

    ref_rows = run_reference_anchors(pt, pt2010, annual_by_year, rec)
    write_csv_rows(results_dir / "reference_checks.csv", ref_rows, list(ref_rows[0].keys()))
    logger.info(f"reference anchor checks: {len(ref_rows)} rows")

    identity_obj = identity_checks(pt, rec)
    write_json_file(results_dir / "identity_checks.json", identity_obj)

    # ------------------------------------------------ uniform baseline null
    logger.info("stage 3 baseline: uniform proportional-decline comparison")
    ub = compute_uniform_baseline(pt)
    ub_rows, ub_cols = build_uniform_baseline_rows(pt, ub)
    write_csv_rows(results_dir / "uniform_baseline.csv", ub_rows, ub_cols)
    ub_json = build_uniform_baseline_json(pt, ub)
    write_json_file(results_dir / "uniform_baseline.json", ub_json)
    ident_ub = ub_json["identity_check"]

    rec.verdict(
        "uniform_baseline_p_d_equals_p_total", "stage3_uniform_baseline",
        "uniform baseline predicted p_d equals p_total for every weekday",
        ident_ub["max_abs_predicted_p_d_minus_p_total_raw"] <= 1e-9,
        f"max_abs_diff={ident_ub['max_abs_predicted_p_d_minus_p_total_raw']:.3e}",
        "<=1e-9 pp", note="scaling every date by k=total2014/total2009 leaves p_d=p_total",
        warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "uniform_baseline_e_d_zero", "stage3_uniform_baseline",
        "uniform baseline predicted e_d zero for every weekday",
        ident_ub["max_abs_predicted_e_d_raw"] <= 1e-9,
        f"max_abs={ident_ub['max_abs_predicted_e_d_raw']:.3e}", "<=1e-9 points",
        note="e_d*=p_d-p_total=0 under uniform scaling", warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "uniform_baseline_predicted_D_zero", "stage3_uniform_baseline",
        "uniform baseline predicted D zero",
        abs(ident_ub["predicted_D_raw"]) <= 1e-9,
        f"predicted_D={ident_ub['predicted_D_raw']:.3e}", "|D*|<=1e-9 points",
        note="TTh and MonFri both scale by k -> equal percent change -> D*=0",
        warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "uniform_baseline_predicted_delta_zero", "stage3_uniform_baseline",
        "uniform baseline predicted gap change delta zero",
        abs(ident_ub["predicted_delta_raw"]) <= 1e-9,
        f"predicted_delta={ident_ub['predicted_delta_raw']:.3e}", "|delta*|<=1e-9 points",
        note="uniform scaling leaves G unchanged -> delta*=0", warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "uniform_baseline_predicted_G2014_equals_G2009", "stage3_uniform_baseline",
        "uniform baseline predicted G2014 equals G2009",
        ident_ub["predicted_G2014_equals_G2009_abs_diff"] <= 1e-9,
        f"abs_diff={ident_ub['predicted_G2014_equals_G2009_abs_diff']:.3e}",
        "<=1e-9 pp", note="ratio G invariant under scaling W and E by k",
        warn_status="FAIL", hard=True,
    )
    rec.add(
        "uniform_baseline_observed_residuals", "stage3_uniform_baseline",
        "observed vs uniform baseline residuals recorded", "PASS",
        f"observed D={fmt(pt['D_raw'], 2, signed=True)} vs predicted {fmt(ub['predicted_D_raw'], 2, signed=True)} "
        f"(residual {fmt(ub_json['observed_vs_predicted']['D_observed_minus_predicted_raw'], 2, signed=True)}); "
        f"observed delta={fmt(pt['delta_raw'], 2, signed=True)} vs predicted {fmt(ub['predicted_delta_raw'], 2, signed=True)} "
        f"(residual {fmt(ub_json['observed_vs_predicted']['delta_observed_minus_predicted_raw'], 2, signed=True)}); "
        f"observed G2014={fmt(pt['G2014_raw'], 2)} vs predicted {fmt(ub['predicted_G2014_raw'], 2)} "
        f"(residual {fmt(ub_json['observed_vs_predicted']['G2014_observed_minus_predicted_raw'], 2, signed=True)})",
        "descriptive comparison; uniform baseline does not reproduce observed contrast or gap fall",
        note="baseline method computed for comparison, never used as verdict",
    )

    # --------------------------------------------- trimmed-window diagnostic
    logger.info("stage 3 diagnostic: Jan1-Dec30 trimmed-window point shifts")
    s09_trim = build_year_stats(list(s09["dates"])[:364],
                                np.asarray(s09["births_by_date"], dtype=np.float64)[:364],
                                2009, source="SSA")
    s14_trim = build_year_stats(list(s14["dates"])[:364],
                                np.asarray(s14["births_by_date"], dtype=np.float64)[:364],
                                2014, source="SSA")
    td = compute_trimmed_stats(pt, s09_trim, s14_trim)
    trim_rows, trim_cols = build_trimmed_rows(td, pt)
    write_csv_rows(results_dir / "trimmed_window_diagnostics.csv", trim_rows, trim_cols)
    td_payload = dict(td)
    td_payload["base_note"] = (
        "full 365-day piece sample vs trimmed first 364 dates each year (Dec 31 dropped "
        "2009-12-31 dow=4 Thursday, 2014-12-31 dow=3 Wednesday); diagnostic only, never verdict-driving"
    )
    write_json_file(results_dir / "trimmed_window_diagnostics.json", td_payload)

    rec.verdict(
        "trimmed_window_D_shift", "stage3_trimmed_diagnostics",
        "trimmed-window D shift from Dec 31 drop", td["max_abs_D_diff"] <= 0.05,
        f"max_abs_D_diff={td['max_abs_D_diff']:.6f} pp", "<=0.05 pp diagnostic tolerance",
        note="soft diagnostic; block strata deliberately drop Dec 31 per shared protocol", warn_status="WARN", hard=False,
    )
    rec.verdict(
        "trimmed_window_e_d_shift", "stage3_trimmed_diagnostics",
        "trimmed-window e_d shift from Dec 31 drop", td["max_abs_e_d_diff"] <= 0.1,
        f"max_abs_e_d_diff={td['max_abs_e_d_diff']:.6f} pp", "<=0.1 pp diagnostic tolerance",
        note="soft diagnostic only", warn_status="WARN", hard=False,
    )
    rec.verdict(
        "trimmed_window_group_shift", "stage3_trimmed_diagnostics",
        "trimmed-window group p shift from Dec 31 drop", td["max_abs_group_diff"] <= 0.05,
        f"max_abs_group_diff={td['max_abs_group_diff']:.6f} pp", "<=0.05 pp diagnostic tolerance",
        note="soft diagnostic only", warn_status="WARN", hard=False,
    )

    # ------------------------------------------------------------ toy tests
    logger.info(f"stage 6 prerequisite: toy unit tests (toy_B={toy_B})")
    toy = run_toy_tests(toy_B=toy_B)
    write_json_file(results_dir / "toy_unit_tests.json", toy)
    for i, tc in enumerate(toy["toy_checks"]):
        rec.add(
            f"toy_check_{i:02d}", "stage6_toy_tests", str(tc["name"]),
            str(tc["status"]), tc["value"], tc["limit"],
            note="toy unit/formula/bootstrap/verdict-branch check; details in results/toy_unit_tests.json",
        )
    rec.add(
        "toy_unit_tests_all_pass", "stage6_toy_tests",
        "all toy checks PASS", "PASS" if toy["all_pass"] else "FAIL",
        f"checks={len(toy['toy_checks'])}, all_pass={toy['all_pass']}",
        "every toy check PASS", note="toy formulas, bootstrap shapes and verdict branch precedence", hard=True,
    )

    # ---------------------------------------------------------- bootstrap
    logger.info(f"stage 5: bootstrapping (B={B}, seed={seed})")
    expected_B = 20 if is_smoke else B_DEFAULT
    rec.verdict(
        "bootstrap_B_run_mode_contract", "stage5_bootstrap",
        "bootstrap B for run mode", B == expected_B, f"{B}", f"=={expected_B} ({run_mode})",
        note=("smoke test B=20 (test-only, not final protocol result)" if is_smoke
              else "full protocol B=2000"), warn_status="FAIL", hard=True,
    )
    rec.verdict(
        "bootstrap_seed_protocol", "stage5_bootstrap",
        "bootstrap RNG seed", seed == SEED_DEFAULT, f"{seed}", f"=={SEED_DEFAULT}",
        note="fresh numpy.random.default_rng(seed) per stratum", warn_status="FAIL", hard=True,
    )
    if is_smoke:
        rec.add(
            "smoke_run_B20_marker", "stage_smoke",
            "smoke-run marker", "PASS", f"out_root={rel_root}; B={B}",
            "smoke B=20 and out-root smoke; never writes full-run outputs",
            note="smoke outputs only under smoke/; full run B=2000 writes workspace outputs",
        )

    sample_bv = {y: block_values_for_year(sample_sdata[y], layouts[y]) for y in (2009, 2014)}
    w_by_year = weights_by_year(sample_sdata)
    m_day = bootstrap_day_draws(sample_sdata, seed, B)
    dd_day = derive_draws(m_day, w_by_year)
    m_blk = bootstrap_block_draws(sample_bv, seed, B)
    dd_blk = derive_draws(m_blk, block_weights())

    rec.verdict(
        "bootstrap_day_draw_shape", "stage5_bootstrap",
        "day-level resampled dow means shape (B,7) per year",
        (m_day[2009].shape == (B, 7) and m_day[2014].shape == (B, 7)),
        f"2009={m_day[2009].shape}, 2014={m_day[2014].shape}", f"(B,7) with B={B}", hard=True,
    )
    rec.verdict(
        "bootstrap_block_draw_shape", "stage5_bootstrap",
        "seven-day-block resampled dow means shape (B,7) per year",
        (m_blk[2009].shape == (B, 7) and m_blk[2014].shape == (B, 7)),
        f"2009={m_blk[2009].shape}, 2014={m_blk[2014].shape}", f"(B,7) with B={B}", hard=True,
    )
    day_s = summarize_bootstrap_stats(dd_day, pt)
    blk_s = summarize_bootstrap_stats(dd_blk, pt)

    rec.verdict(
        "bootstrap_draw_count_day_D", "stage5_bootstrap",
        "day-level D summary n_draws equals B", day_s["D"]["n_draws"] == B,
        f"{day_s['D']['n_draws']}", f"=={B}", hard=True,
    )
    rec.verdict(
        "bootstrap_draw_count_block_D", "stage5_bootstrap",
        "seven-day-block D summary n_draws equals B", blk_s["D"]["n_draws"] == B,
        f"{blk_s['D']['n_draws']}", f"=={B}", hard=True,
    )
    nan_day_total = int(sum(s["nan_count"] + s["inf_count"] for s in day_s.values()))
    nan_blk_total = int(sum(s["nan_count"] + s["inf_count"] for s in blk_s.values()))
    fin_day, bad_day = all_finite_and_ordered(day_s)
    fin_blk, bad_blk = all_finite_and_ordered(blk_s)
    rec.verdict(
        "bootstrap_summaries_finite_ordered", "stage5_bootstrap",
        "all day/block summaries finite with ordered quantiles", fin_day and fin_blk,
        f"nan_day={nan_day_total}, nan_block={nan_blk_total}, bad={bad_day + bad_blk}",
        "nan/inf counts 0; lo<=median<=hi for every summary", hard=True,
    )
    rec.verdict(
        "bootstrap_day_nan_inf_zero", "stage5_bootstrap",
        "day-level summaries contain zero NaN/Inf draws", nan_day_total == 0,
        f"{nan_day_total} (summed over {len(day_s)} summaries)", "==0", hard=True,
    )
    rec.verdict(
        "bootstrap_block_nan_inf_zero", "stage5_bootstrap",
        "seven-day-block summaries contain zero NaN/Inf draws", nan_blk_total == 0,
        f"{nan_blk_total} (summed over {len(blk_s)} summaries)", "==0", hard=True,
    )
    rec.verdict(
        "bootstrap_se_ddof1_day_D", "stage5_bootstrap",
        "day-level D SE uses sample SD ddof=1",
        abs(day_s["D"]["se_raw"] - float(np.std(dd_day["D"], ddof=1))) <= 1e-12,
        f"SE={day_s['D']['se_raw']:.6f} vs np.std(ddof=1)={float(np.std(dd_day['D'], ddof=1)):.6f}",
        "<=1e-12 (SE definition np.std(draws, ddof=1))", hard=False,
    )
    rec.verdict(
        "bootstrap_se_ddof1_block_D", "stage5_bootstrap",
        "seven-day-block D SE uses sample SD ddof=1",
        abs(blk_s["D"]["se_raw"] - float(np.std(dd_blk["D"], ddof=1))) <= 1e-12,
        f"SE={blk_s['D']['se_raw']:.6f} vs np.std(ddof=1)={float(np.std(dd_blk['D'], ddof=1)):.6f}",
        "<=1e-12 (SE definition np.std(draws, ddof=1))", hard=False,
    )
    rec.verdict(
        "bootstrap_D_point_in_day_interval", "stage5_bootstrap",
        "point D within day-level percentile interval (diagnostic)", day_s["D"]["point_in_interval"],
        f"D_point={fmt(pt['D_raw'], 4, signed=True)}, day CI=[{fmt(day_s['D']['lo_raw'], 2, signed=True)}, "
        f"{fmt(day_s['D']['hi_raw'], 2, signed=True)}], median={fmt(day_s['D']['median_raw'], 2, signed=True)}",
        "point_in_interval True (diagnostic; point estimate reported separately from median)",
        note="soft diagnostic; percentile interval need not contain the point estimate",
        warn_status="WARN", hard=False,
    )
    rec.verdict(
        "bootstrap_D_point_in_block_interval", "stage5_bootstrap",
        "point D within seven-day-block percentile interval (diagnostic)",
        blk_s["D"]["point_in_interval"],
        f"D_point={fmt(pt['D_raw'], 4, signed=True)}, block CI=[{fmt(blk_s['D']['lo_raw'], 2, signed=True)}, "
        f"{fmt(blk_s['D']['hi_raw'], 2, signed=True)}], median={fmt(blk_s['D']['median_raw'], 2, signed=True)}",
        "point_in_interval True (diagnostic; point estimate reported separately from median)",
        note="soft diagnostic; percentile interval need not contain the point estimate",
        warn_status="WARN", hard=False,
    )
    rec.add(
        "bootstrap_percentile_se_protocol_info", "stage5_bootstrap",
        "bootstrap percentile/SE method recorded", "PASS",
        f"95% intervals 2.5th/97.5th percentiles (numpy.percentile linear interpolation); SE ddof=1; "
        f"point estimates separate from medians; B={B}; seed={seed}",
        "protocol",
        note="day level has 261 weekday/104 weekend dates; block level has 260/104 (52 per dow) after Dec 31 drop",
    )

    # --------------------------------------------------------- structured tables
    logger.info("stage 4 tables: year means, weekday changes, group changes")
    year_rows, year_cols = build_year_means_rows(sample_sdata)
    write_csv_rows(results_dir / "year_means_2009_2014.csv", year_rows, year_cols)
    week_rows, week_cols = build_weekday_change_rows(pt, day_s, blk_s)
    write_csv_rows(results_dir / "weekday_changes_2009_2014.csv", week_rows, week_cols)
    group_rows, group_cols = build_group_change_rows(pt, day_s, blk_s)
    write_csv_rows(results_dir / "group_changes_2009_2014.csv", group_rows, group_cols)
    rec.verdict(
        "year_means_row_count", "stage4_tables",
        "year means table rows (2009, 2014)", len(year_rows) == 2,
        f"{len(year_rows)}", "==2", hard=True,
    )
    rec.verdict(
        "weekday_changes_row_count", "stage4_tables",
        "weekday changes table rows Monday-Sunday", len(week_rows) == 7,
        f"{len(week_rows)}", "==7", hard=True,
    )
    rec.verdict(
        "group_changes_row_count", "stage4_tables",
        "group changes table rows (TTh, MonFri, weekend, weekday)", len(group_rows) == 4,
        f"{len(group_rows)}", "==4", hard=True,
    )

    # ---------------------------------------------------- verdict + context
    logger.info("stage 6: literal verdict rule and auxiliary context")
    verdict_obj = apply_verdict(
        pt["D_raw"],
        day_s["D"]["lo_raw"], day_s["D"]["hi_raw"],
        blk_s["D"]["lo_raw"], blk_s["D"]["hi_raw"],
    )
    decomp = build_decomposition_context(pt)
    verdict_payload = build_verdict_payload(verdict_obj, pt, day_s, blk_s, decomp, ub_json)
    write_json_file(results_dir / "verdict.json", verdict_payload)
    write_json_file(results_dir / "gap_decomposition_context.json", decomp)

    d_json, d_csv_row = build_d_summary(pt, day_s, blk_s, verdict_obj)
    write_json_file(results_dir / "D_summary.json", d_json)
    write_csv_rows(results_dir / "D_summary.csv", [d_csv_row], list(d_csv_row.keys()))

    decomp_rows, decomp_cols = build_decomp_summary_rows(decomp, day_s, blk_s)
    write_csv_rows(results_dir / "gap_decomposition_summary.csv", decomp_rows, decomp_cols)

    rec.verdict(
        "observed_verdict_expected_weekday_specific_fall", "stage6_verdict",
        "observed effective verdict matches the expected plan direction",
        verdict_obj["effective_verdict"] == "weekday_specific_fall",
        f"{verdict_obj['effective_verdict']}", "expected weekday_specific_fall",
        note=verdict_payload["verdict_summary_line"], warn_status="WARN", hard=False,
    )
    rec.verdict(
        "observed_verdict_clause_1", "stage6_verdict",
        "observed verdict applied clause_1 literal rule",
        verdict_obj["verdict_clause_id"] == "clause_1",
        f"{verdict_obj['verdict_clause_id']}: {verdict_obj['verdict_clause_text']}",
        "clause_1: D<=-1.0 point and both strata 95% upper endpoints <0",
        note="literal pre-registered rule, no seed hunting; e_d/decomposition never override",
        warn_status="WARN", hard=False,
    )
    rec.verdict(
        "verdict_D_at_most_minus1", "stage6_verdict",
        "D at most the -1.0 point threshold",
        verdict_obj["booleans"]["d_le_minus1"],
        f"D={fmt(pt['D_raw'], 4, signed=True)} points", f"<= {THRESHOLD} point", warn_status="WARN", hard=False,
    )
    rec.verdict(
        "verdict_both_strata_below_zero", "stage6_verdict",
        "both strata D 95% intervals below zero",
        verdict_obj["booleans"]["day_below_zero"] and verdict_obj["booleans"]["block_below_zero"],
        f"day_hi={fmt(day_s['D']['hi_raw'], 2, signed=True)}, block_hi={fmt(blk_s['D']['hi_raw'], 2, signed=True)}",
        "day_hi<0 and block_hi<0", warn_status="WARN", hard=False,
    )
    sign_summary = verdict_payload["e_d_sign_summary"]
    rec.verdict(
        "e_d_sign_pattern_expected_auxiliary", "stage3_auxiliary",
        "auxiliary weekday excess signs match Tue/Wed/Thu negative and Mon/Fri/Sat/Sun positive",
        bool(sign_summary["all_signs_match_expected"]),
        "signs=" + ", ".join(f"{DOW_ABBR[d]}={sign_summary['weekdays'][DOW_NAMES[d]]['sign']}" for d in DAY_LIST),
        "Tue/Wed/Thu negative; Mon/Fri/Sat/Sun positive",
        note=("e_d and its intervals are auxiliary and never verdict-driving; "
              "uniform_weekday_fall is never classified from e_d alone"),
        warn_status="WARN", hard=False,
    )

    # ------------------------------------------------- reproducibility & alt seed
    logger.info("stage 5 secondary: reproducibility rerun and alt seed 12346")
    repro = reproducibility_rerun_check(dd_day, dd_blk, sample_sdata, sample_bv, seed, B)
    write_json_file(results_dir / "reproducibility_rerun.json", repro)
    rec.verdict(
        "reproducibility_same_seed_rerun_identical", "stage5_reproducibility",
        "same-seed same-B rerun reproduces every derived array exactly",
        repro["all_arrays_identical"],
        f"max_abs_diff={repro['max_abs_diff_raw']:.3e}; comparisons={repro['n_comparisons']}",
        "all arrays identical; max_abs_diff == 0",
        note=repro["note"], warn_status="FAIL", hard=True,
    )
    alt = alt_seed_sensitivity(sample_sdata, sample_bv, pt, B, verdict_obj["effective_verdict"])
    write_json_file(results_dir / "alt_seed_sensitivity.json", alt)
    rec.verdict(
        "alt_seed_sensitivity_verdict_unchanged", "stage5_sensitivity",
        "optional alt-seed 12346 sensitivity verdict unchanged",
        alt["verdict_unchanged"],
        f"seed={ALT_SEED}, verdict={alt['verdict_label']}, day CI=[{fmt(alt['day_level_D']['lo_raw'], 2, signed=True)}, "
        f"{fmt(alt['day_level_D']['hi_raw'], 2, signed=True)}], block CI=[{fmt(alt['seven_day_block_D']['lo_raw'], 2, signed=True)}, "
        f"{fmt(alt['seven_day_block_D']['hi_raw'], 2, signed=True)}]",
        f"same verdict as main ({verdict_obj['effective_verdict']})",
        note="optional sensitivity only; endpoints reported; no tuning back toward preferred verdict",
        warn_status="WARN", hard=False,
    )

    # ------------------------------------------------------ placebo trials
    logger.info(f"stage 7: five shuffled-birth placebo trials seeds={PLACEBO_SEEDS} B={B}")
    trials: list[dict[str, Any]] = []
    for s_seed in PLACEBO_SEEDS:
        trial = run_placebo_trial(s_seed, sample_sdata, layouts, B, pt)
        trials.append(trial)

        pres09 = trial["preservation"]["2009"]
        pres14 = trial["preservation"]["2014"]
        pres_ok = (
            pres09["total_preserved"] and pres14["total_preserved"]
            and pres09["weekday_counts_preserved"] and pres14["weekday_counts_preserved"]
            and pres09["daily_multiset_preserved"] and pres14["daily_multiset_preserved"]
            and pres09["n_dates_preserved"] and pres14["n_dates_preserved"]
            and trial["p_total_preserved_within_1e-9"]
        )
        rec.verdict(
            f"placebo_seed_{s_seed}_preservation", "stage7_placebo",
            f"shuffled-birth placebo seed {s_seed} preserves totals, weekday-label counts and daily multiset",
            pres_ok,
            f"totals_preserved=2009:{pres09['total_preserved']},2014:{pres14['total_preserved']}; "
            f"weekday_counts_preserved=2009:{pres09['weekday_counts_preserved']},2014:{pres14['weekday_counts_preserved']}; "
            f"daily_multiset_preserved=2009:{pres09['daily_multiset_preserved']},2014:{pres14['daily_multiset_preserved']}; "
            f"p_total_p={fmt(trial['point']['p_total_p_raw'], 2, signed=True)} vs observed "
            f"{fmt(pt['p_total_raw'], 2, signed=True)} (within_1e-9={trial['p_total_preserved_within_1e-9']})",
            "annual totals, weekday-label date counts, daily multiset preserved; p_total unchanged within 1e-9",
            note="within-year permutation keeps 2009/2014 totals and dow label counts; p_total therefore preserved",
            warn_status="FAIL", hard=True,
        )
        dd = trial["day_level"]["D"]
        bd = trial["seven_day_block"]["D"]
        rec.verdict(
            f"placebo_seed_{s_seed}_near_zero", "stage7_placebo",
            f"shuffled-birth placebo seed {s_seed}: both strata D intervals contain zero, not weekday_specific_fall",
            trial["near_zero"],
            f"D_p={fmt(trial['point']['D_p_raw'], 2, signed=True)} points; "
            f"day 95% CI [{fmt(dd['lo_raw'], 2, signed=True)}, {fmt(dd['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(dd['median_raw'], 2, signed=True)}, SE {fmt(dd['se_raw'], 2)}); "
            f"block 95% CI [{fmt(bd['lo_raw'], 2, signed=True)}, {fmt(bd['hi_raw'], 2, signed=True)}] "
            f"(median {fmt(bd['median_raw'], 2, signed=True)}, SE {fmt(bd['se_raw'], 2)}); "
            f"verdict={trial['verdict']['effective_verdict']}",
            "both strata D 95% intervals contain zero; near_zero=True; no weekday_specific_fall",
            note="near_zero = both strata contain zero AND verdict != weekday_specific_fall; anomalies recorded honestly",
            warn_status="WARN", hard=False,
        )

    rec.verdict(
        "placebo_seeds_protocol", "stage7_placebo",
        "placebo trial seed set exactly 101,202,303,404,505",
        [t["seed"] for t in trials] == PLACEBO_SEEDS,
        str([t["seed"] for t in trials]), str(PLACEBO_SEEDS), hard=True,
    )

    placebo_summary = summarize_placebo_trials(trials, pt["D_raw"])
    placebo_csv_rows, placebo_csv_cols = build_placebo_csv_rows(trials)
    write_csv_rows(results_dir / "placebo_trials.csv", placebo_csv_rows, placebo_csv_cols)
    placebo_public = build_placebo_public_json(trials, placebo_summary)
    write_json_file(results_dir / "placebo_trials.json", placebo_public)

    rec.verdict(
        "placebo_all_trials_both_strata_contain_zero", "stage7_placebo",
        "all five placebo trials have both strata D intervals containing zero",
        placebo_summary["all_trials_both_strata_contain_zero"],
        f"median|D_p|={fmt(placebo_summary['median_abs_D_p_raw'], 2)}; "
        f"max|D_p|={fmt(placebo_summary['max_abs_D_p_raw'], 2)}; "
        f"observed|D|={fmt(placebo_summary['observed_abs_D_raw'], 2)}; "
        f"any_weekday_specific_fall={placebo_summary['any_trial_weekday_specific_fall']}; "
        f"any_interval_excludes_zero={placebo_summary['any_interval_excludes_zero']}",
        "all five trials both strata contain zero; near_zero all five",
        note=placebo_summary["near_zero_reading"], warn_status="WARN", hard=False,
    )
    rec.verdict(
        "placebo_no_trial_weekday_specific_fall", "stage7_placebo",
        "no placebo trial classified weekday_specific_fall",
        not placebo_summary["any_trial_weekday_specific_fall"],
        f"any_trial_weekday_specific_fall={placebo_summary['any_trial_weekday_specific_fall']}",
        "False (expected under null)", note="anomaly would be recorded explicitly rather than hidden",
        warn_status="WARN", hard=False,
    )
    rec.verdict(
        "placebo_summary_not_inconclusive", "stage7_placebo",
        "placebo summary inconclusive flag false",
        not placebo_summary["inconclusive"],
        f"all_five_both_zero={placebo_summary['all_trials_both_strata_contain_zero']}; "
        f"all_near_zero={placebo_summary['all_trials_near_zero']}; "
        f"any_weekday_specific={placebo_summary['any_trial_weekday_specific_fall']}; "
        f"all_positive_large={placebo_summary['all_point_placebos_positive_and_large']}",
        "inconclusive=False expected (both-strata zero holds, no anomalies)",
        note="inconclusive is computed from anomaly flags; recorded honestly", warn_status="WARN", hard=False,
    )
    rec.add(
        "placebo_median_max_abs_D_p_reported", "stage7_placebo",
        "placebo median and max |D_p| reported", "PASS",
        f"median|D_p|={fmt(placebo_summary['median_abs_D_p_raw'], 2)} points, "
        f"max|D_p|={fmt(placebo_summary['max_abs_D_p_raw'], 2)} points, "
        f"observed|D|={fmt(placebo_summary['observed_abs_D_raw'], 2)} points; "
        f"D_p by seed: " + ", ".join(f"{t['seed']}={fmt(t['point']['D_p_raw'], 2, signed=True)}" for t in trials),
        "report only; no per-trial |D_p|<1.0 hard cut imposed",
        note="near-zero criterion is both strata intervals containing zero",
    )
    logger.info(
        f"placebo summary: median|D_p|={fmt(placebo_summary['median_abs_D_p_raw'], 2)} "
        f"max|D_p|={fmt(placebo_summary['max_abs_D_p_raw'], 2)} "
        f"all_five_both_zero={placebo_summary['all_trials_both_strata_contain_zero']} "
        f"inconclusive={placebo_summary['inconclusive']}"
    )

    # ------------------------------------------------------------ npz store
    logger.info("storing bootstrap draw arrays")
    npz_info = save_bootstrap_npz(results_dir / "bootstrap_draws.npz",
                                  dd_day, dd_blk, trials, seed, B)

    # ------------------------------------------------------- bootstrap summary JSON
    protocol = build_protocol_info(B=B, seed=seed, sample_meta=sample_meta, layouts=layouts)
    boot_summary_payload = build_bootstrap_summary(protocol, pt, day_s, blk_s)
    boot_summary_payload["sample_fingerprint"] = sample_fp
    boot_summary_payload["sample_fingerprint_definition"] = SAMPLE_FP_DEFINITION
    boot_summary_payload["harmonized_fingerprint"] = harm_fp
    boot_summary_payload["harmonized_fingerprint_definition"] = HARM_FP_DEFINITION
    boot_summary_payload["run_mode"] = run_mode
    write_json_file(results_dir / "bootstrap_summary.json", boot_summary_payload)

    # ------------------------------------------------- optional figure
    logger.info("figure: building forest panel spec and optional rendering")
    chart_text = prose if prose_present else None
    fig_spec, fig_info = build_figure_spec(pt, day_s, blk_s, protocol, chart_text=chart_text)
    spec_path = results_dir / "figure_spec.json"
    write_json_file(spec_path, fig_spec)
    write_json_file(results_dir / "figure_plotted_values.json", {
        "rows": fig_info["plotted_rows"],
        "row_count": int(fig_info["plotted_row_count"]),
        "note": "exactly the rows drawn by chart_gen: value_raw and interval endpoints low_raw/high_raw per panel/category",
    })
    write_json_file(results_dir / "figure_interval_diagnostics.json", {
        "all_points_inside_stratum_intervals": fig_info["all_points_inside_stratum_intervals"],
        "day_points_inside": fig_info["day_points_inside"],
        "block_points_inside": fig_info["block_points_inside"],
        "raw_percentile_interval_lows_highs": fig_info["raw_percentile_interval_lows_highs"],
        "note": ("if all_points_inside_stratum_intervals is false, a visible bar was widened to include "
                 "the point estimate; raw percentile intervals are kept here"),
    })
    rec.verdict(
        "figure_points_inside_stratum_intervals", "stage3_figure",
        "all point estimates lie inside both strata percentile intervals (forest low<=value<=high)",
        fig_info["all_points_inside_stratum_intervals"],
        f"day_points_inside={fig_info['day_points_inside']}, block_points_inside={fig_info['block_points_inside']}, "
        f"rows={fig_info['plotted_row_count']}",
        "all 16 plotted rows satisfy low<=value<=high",
        note="if false, forest bars were widened to include the point; raw intervals recorded in figure_interval_diagnostics.json",
        warn_status="WARN", hard=False,
    )
    fig_result = render_figure(spec_path, results_dir / "weekday_excess_and_D", rec)

    # ------------------------------------- independent recheck (separate script)
    logger.info("stage 8: independent recheck")
    recheck_obj = run_independent_recheck(out_root, results_dir, data_dir, rec)

    # ------------------------------------------------- reporting values JSON
    logger.info("writing reporting values and data provenance")
    reporting = build_reporting_values(
        pt=pt, pt2010=pt2010, harm_info=harm, annual_by_year=annual_by_year,
        annual_rows=annual_rows, day_s=day_s, blk_s=blk_s,
        verdict_obj=verdict_obj, verdict_payload=verdict_payload,
        decomp=decomp, ub_json=ub_json, placebo_summary=placebo_summary,
        trials=trials, alt_result=alt, repro=repro, td=td,
        identity_obj=identity_obj, protocol=protocol, sample_meta=sample_meta,
        sample_fp=sample_fp, harmonized_fp=harm_fp,
    )
    reporting["independent_recheck"] = (
        None if recheck_obj is None else {
            "all_pass": bool(recheck_obj.get("all_pass")),
            "n_checks": int(recheck_obj.get("n_checks", 0)),
            "max_abs_diff": float(recheck_obj.get("max_abs_diff", float("nan"))),
            "tolerance_point_raw": recheck_obj.get("tolerance_point_raw"),
            "tolerance_summary_abs": recheck_obj.get("tolerance_summary_abs"),
        }
    )
    reporting["figure_rendering"] = {
        "status": fig_result["status"],
        "rendered": bool(fig_result.get("rendered")),
        "png": "results/weekday_excess_and_D.png" if fig_result.get("rendered") else None,
        "pdf": "results/weekday_excess_and_D.pdf" if fig_result.get("rendered") else None,
        "reason": fig_result.get("reason"),
    }
    reporting["outputs_not_available_or_optional"] = {
        "holiday_excluded_recomputation": "out of scope; not performed",
        "out_of_hospital_controls": "out of scope; not performed",
        "hospital_controls": "out of scope; not performed",
        "2009_vs_2010_peak_adjudication": "out of scope; comparison only, fixed base 2009 directed",
    }
    write_json_file(results_dir / "reporting_values.json", reporting)

    prov_payload = {
        "piece_plan_id": "gen_plan_experiment_3_idx3",
        "piece_title": "Did weekday births fall evenly after 2009?",
        "raw_file_records": prov["files"],
        "raw_route_summary": prov["routes"],
        "canonical_sources": prov["canonical_sources"],
        "raw_table_summaries": {"cdc": cdc_summary, "ssa": ssa_summary},
        "harmonized_series": {
            "rows": int(harm["n_rows"]),
            "unique_dates": int(harm["unique_dates"]),
            "date_min": harm["date_min"], "date_max": harm["date_max"],
            "source_counts": harm["source_counts"],
            "fingerprint": harm_fp,
            "fingerprint_definition": HARM_FP_DEFINITION,
            "fingerprint_ids_first": harm_ids[0], "fingerprint_ids_last": harm_ids[-1],
            "source_rule": "CDC_NCHS rows 1994-1999 + SSA rows 2000-2014; 2000-2003 CDC-SSA overlap calibration only",
        },
        "overlap_calibration": {
            "rows": harm["overlap_calibration"],
            "shared_by_year": harm["overlap_shared_by_year"],
            "max_abs_diff_raw": harm["overlap_max_abs_diff"],
            "min_abs_diff_raw": harm["overlap_min_abs_diff"],
            "note": harm["overlap_note"],
        },
        "sample": {
            "fingerprint": sample_fp,
            "fingerprint_definition": SAMPLE_FP_DEFINITION,
            "item_count": 730,
            "ids_count": 730,
            "ids_first_sorted": sample_ids_sorted[0],
            "ids_last_sorted": sample_ids_sorted[-1],
            "years": {"2009": 365, "2014": 365},
            "source": "SSA only",
            "n_by_dow_2009": sample_meta["n_by_dow_2009"],
            "n_by_dow_2014": sample_meta["n_by_dow_2014"],
            "weekday_dates": {"2009": 261, "2014": 261},
            "weekend_dates": {"2009": 104, "2014": 104},
            "totals": {"2009": sample_meta["total_2009"], "2014": sample_meta["total_2014"]},
            "weekday_totals": {"2009": sample_meta["weekday_total_2009"], "2014": sample_meta["weekday_total_2014"]},
            "weekend_totals": {"2009": sample_meta["weekend_total_2009"], "2014": sample_meta["weekend_total_2014"]},
            "k_folds": 1,
            "fold_value": 0,
        },
        "downloads_note": (
            "raw tables are small public FiveThirtyEight CSV tables; staged dependency copies with "
            "identical bytes/sha256 were used in this run; canonical URLs and jsDelivr mirrors are recorded "
            "as fallback routes for fresh runs"
        ),
    }
    write_json_file(results_dir / "data_provenance.json", prov_payload)

    # ------------------------------------- required outputs present check
    required_files = [
        "data_provenance.json",
        "year_means_2009_2014.csv",
        "weekday_changes_2009_2014.csv",
        "group_changes_2009_2014.csv",
        "D_summary.json", "D_summary.csv",
        "bootstrap_summary.json", "bootstrap_draws.npz",
        "verdict.json",
        "placebo_trials.csv", "placebo_trials.json",
        "uniform_baseline.csv", "uniform_baseline.json",
        "annual_gap_series_1994_2014.csv",
        "trimmed_window_diagnostics.csv", "trimmed_window_diagnostics.json",
        "toy_unit_tests.json", "alt_seed_sensitivity.json", "reproducibility_rerun.json",
        "overlap_calibration.csv", "identity_checks.json",
        "gap_decomposition_context.json", "gap_decomposition_summary.csv",
        "reference_checks.csv", "reporting_values.json",
        "figure_spec.json", "figure_plotted_values.json", "figure_interval_diagnostics.json",
    ]
    if recheck_obj is not None:
        required_files.append("independent_recheck.json")
    missing_files = [name for name in required_files if not (results_dir / name).exists()]
    rec.verdict(
        "required_output_files_present", "stage9_outputs",
        "all required result files present", len(missing_files) == 0,
        f"missing={missing_files}", f"all {len(required_files)} required files exist",
        note="checks.json/csv and full_method_out.json are written immediately after this check",
        warn_status="FAIL", hard=True,
    )

    # ------------------------------------------------------- checks JSON/CSV
    checks_payload = {
        "schema_version": 1,
        "generated_at_utc": utc_now_iso(),
        "record_fields": ["id", "stage", "name", "status", "value", "limit", "note"],
        "run_mode": run_mode, "B": int(B), "seed": int(seed), "toy_B": int(toy_B),
        "summary": rec.summary_counts(),
        "total": len(rec.records),
        "records": rec.records,
    }
    write_json_file(results_dir / "checks.json", checks_payload)
    rec_csv_rows = [
        {"id": r["id"], "stage": r["stage"], "name": r["name"], "status": r["status"],
         "value": r["value"], "limit": r["limit"], "note": r["note"]}
        for r in rec.records
    ]
    write_csv_rows(results_dir / "checks.csv", rec_csv_rows,
                   ["id", "stage", "name", "status", "value", "limit", "note"])

    # ------------------------------------------------------- artifacts map
    artifacts = collect_artifacts(
        out_root=out_root, results_dir=results_dir,
        fig_result=fig_result, recheck_obj=recheck_obj,
        n_year_rows=len(year_rows), n_week_rows=len(week_rows),
        n_group_rows=len(group_rows), n_trials=len(trials),
        n_ub_rows=len(ub_rows), n_annual_rows=len(annual_rows),
        n_trim_rows=len(trim_rows), n_decomp_rows=len(decomp_rows),
        n_ref_rows=len(ref_rows), n_records=len(rec.records),
        npz_info=npz_info, harm_info=harm, sample_meta=sample_meta,
    )
    # Figure interval diagnostics artifact (written above).
    p_diag = results_dir / "figure_interval_diagnostics.json"
    if p_diag.exists():
        artifacts["figure_interval_diagnostics"] = file_artifact(
            p_diag, out_root, "figure_interval_diagnostics",
            "raw percentile intervals and check whether all plotted points lie inside them", None,
        )
    p_reader = results_dir / "reader_text.json"
    if p_reader.exists():
        artifacts["reader_text"] = file_artifact(
            p_reader, out_root, "reader_text",
            "writer-supplied reader-facing prose (title, summary, description, interpretation, verdict summary, chart text, captions) loaded by the full payload generation", None,
        )

    # ------------------------------------------------- reader prose presence
    if write_payload and not is_smoke:
        if not prose_present:
            raise ContractError(
                "results/reader_text.json is missing; full published payload metadata prose "
                "must come from the writer before writing full_method_out.json"
            )
        required_prose_keys = [
            "title", "summary", "description", "interpretation", "verdict_summary",
            "figure_title", "figure_caption",
            "figure_panel_day_title", "figure_panel_block_title", "figure_xlabel",
            "figure_sides", "figure_error_label_day", "figure_error_label_block",
            "figure_contrast_category", "scope_caveats",
        ]
        missing_prose = [k for k in required_prose_keys
                         if not prose.get(k) or (isinstance(prose.get(k), str) and not prose[k].strip())]
        if missing_prose:
            raise ContractError(f"results/reader_text.json missing required prose keys: {missing_prose}")

    prose_scope = None
    if prose_present and isinstance(prose.get("scope_caveats"), list) and len(prose["scope_caveats"]) > 0:
        prose_scope = [str(x) for x in prose["scope_caveats"]]

    # Worked examples built before metadata so metadata records their exact count.
    examples: list[dict[str, Any]] = []
    if write_payload:
        logger.info("building worked examples for exp_gen_sol_out payload")
        examples = build_examples(
            pt=pt, day_s=day_s, blk_s=blk_s, verdict_obj=verdict_obj,
            verdict_payload=verdict_payload, ub=ub, ub_json=ub_json,
            trials=trials, placebo_summary=placebo_summary, alt_result=alt,
            harm_info=harm, pt2010=pt2010, sample_meta=sample_meta, protocol=protocol,
        )

    # ------------------------------------------------------- metadata object
    known_deviations = [
        {
            "id": "results_nested_under_metadata",
            "what": "plan's complete results object is stored under metadata.results rather than beside datasets at top level",
            "detail": ("exp_gen_sol_out schema allows only top-level datasets and metadata (additionalProperties=false); "
                       "all raw/display evidence is also written to the results/ files listed in artifacts"),
        },
        {
            "id": "composition_swap_naive_birth_weighted_identity",
            "what": "strict naive birth-weighted p_d identity does not hold to 1e-9",
            "detail": (f"naive residual={fmt(identity_obj['naive_identity_2009_birth_weights']['residual_raw'], 6, signed=True)} pp "
                       f"(2014 shares residual={fmt(identity_obj['naive_identity_2014_birth_weights']['residual_raw'], 6, signed=True)} pp); "
                       "2009 has Wed=52, Thu=53 dates while 2014 has Wed=53, Thu=52, so date-count weights swap; "
                       f"corrected identity retaining n14/n09 factors residual={identity_obj['corrected_identity_with_calendar_count_factors']['residual_display']} pp PASSES"),
        },
        {
            "id": "seven_day_block_window_drops_dec31",
            "what": "seven-day-block strata drop Dec 31 each piece year, so block point-only recomputation shifts per-dow stats slightly",
            "detail": (f"trimmed max |D diff|={fmt(td['max_abs_D_diff'], 6)} pp, max |e_d diff|={fmt(td['max_abs_e_d_diff'], 6)} pp, "
                       f"max |p_group diff|={fmt(td['max_abs_group_diff'], 6)} pp; dropped 2009-12-31 dow=4 Thursday and "
                       "2014-12-31 dow=3 Wednesday; block draws use 52 blocks x 7 dates (260 weekday/104 weekend, 52 per dow)"),
        },
        {
            "id": "e_d_and_decomposition_auxiliary",
            "what": "weekday excess e_d and fixed-2009 decomposition context are auxiliary, not verdict-driving",
            "detail": ("verdict uses only D point and both strata D intervals; e_d intervals never classify uniform_weekday_fall "
                       "or override the D rule; decomposition shares/recovery are descriptive arithmetic"),
        },
        {
            "id": "holiday_exclusion_and_out_of_hospital_not_performed",
            "what": "holiday-excluded recomputation, out-of-hospital/hospital controls and 2009-vs-2010 peak adjudication are out of scope",
            "detail": "not performed in this piece; listed as limitations only, not substituted for the main estimates or verdict",
        },
        {
            "id": "fixed_2009_base_directed_near_tie_not_adjudicated",
            "what": "base year 2009 is directed by the plan; the 2009-2010 top-gap near-tie is not adjudicated",
            "detail": (f"G2009={fmt(pt['G2009_raw'], 4)}%, G2010={fmt(pt2010['G2009_raw'], 4)}%, "
                       f"|difference|={fmt(abs(pt2010['G2009_raw'] - pt['G2009_raw']), 6)} points; 2010-anchor values reported as comparison only"),
        },
    ]
    deviations = list(known_deviations)
    if fig_result["status"] != "PASS":
        deviations.append({
            "id": "optional_figure_not_rendered",
            "what": "optional forest figure PNG/PDF was not rendered in this run",
            "detail": (f"status={fig_result['status']}, reason={fig_result.get('reason')}; "
                       "figure_spec.json and figure_plotted_values.json are present and rerunnable with chart_gen"),
        })
    for r in rec.records:
        if r["status"] == "WARN":
            deviations.append({
                "id": r["id"],
                "what": r["name"],
                "detail": f"WARN record: value={r['value']}; limit={r['limit']}; note={r['note']}",
            })

    dataset_name = "weekday_specific_fall_2009_2014_two_strata_bootstrap"
    metadata: dict[str, Any] = {
        "dataset_name": dataset_name,
        "run_mode": run_mode,
        "generated_at_utc": utc_now_iso(),
        "runtime_seconds": round(time.time() - t_start, 3),
        "method_name": "weekday_specific_vs_uniform_weekday_fall_2009_2014_two_strata_bootstrap",
        "method_file": "method.py",
        "implementation_modules": ["src/run_weekday_specific.py"],
        "piece_plan_id": "gen_plan_experiment_3_idx3",
        "piece_title": "Did weekday births fall evenly after 2009?",
        "method": build_method_dict(protocol),
        "protocol": protocol,
        "parameters": {
            "seed": int(seed), "alt_seed": ALT_SEED, "B": int(B), "B_primary_design": B_DEFAULT,
            "toy_B": int(toy_B),
            "piece_years": [2009, 2014],
            "piece_n_dates": 730,
            "n_by_dow_2009": sample_meta["n_by_dow_2009"],
            "n_by_dow_2014": sample_meta["n_by_dow_2014"],
            "piece_totals": {"2009": float(sample_meta["total_2009"]), "2014": float(sample_meta["total_2014"])},
            "verdict_threshold_point": THRESHOLD,
            "placebo_seeds": PLACEBO_SEEDS,
            "run_mode": run_mode,
            "bootstrap_B_expected": expected_B,
        },
        "results": reporting,
        "checks": rec.one_lines(),
        "check_summary": rec.summary_counts(),
        "checks_total": len(rec.records),
        "deviations": deviations,
        "sample_fingerprint": sample_fp,
        "sample_fingerprint_definition": SAMPLE_FP_DEFINITION,
        "sample_item_count": 730,
        "sample_ids_count": 730,
        "sample_ids_first": sample_ids_sorted[0],
        "sample_ids_last": sample_ids_sorted[-1],
        "sample_processing_order_first3": sample_meta["processing_order_first3"],
        "sample_processing_order_last": sample_meta["processing_order_last"],
        "n_frozen_items": 730,
        "k_folds": 1,
        "fold_value": 0,
        "harmonized_fingerprint": harm_fp,
        "harmonized_fingerprint_definition": HARM_FP_DEFINITION,
        "harmonized_item_count": 7670,
        "harmonized_ids_first": harm_ids[0],
        "harmonized_ids_last": harm_ids[-1],
        "rounding_rules": ROUNDING_RULES,
        "scope_caveats": prose_scope if prose_scope is not None else SCOPE_CAVEATS,
        "data_provenance": prov_payload,
        "artifacts": artifacts,
        "upload_ignore_regexes": [
            "(^|/)smoke/",
            "(^|/)scratch/",
            "(^|/)__pycache__/",
            "(^|/)\\.venv/",
            "(^|/)logs/",
            "(^|/)\\.repl_agent\\.ptylog$",
            "(^|/)\\.aii_claude_session\\.json$",
        ],
        "schema_notes": {
            "exp_gen_sol_out_top_level_keys": ["datasets", "metadata"],
            "results_location": "metadata.results (top-level results forbidden by schema additionalProperties=false); full evidence also in results/ files",
            "datasets_entry": {"dataset": dataset_name, "examples": f"{len(examples)} worked examples (week/day/group/D/baseline/gap/placebo/strata/overlap/2010)"},
            "checks_shape": "metadata.checks is one string per PASS/WARN/SKIP/FAIL check: 'STATUS | id (name): value=..., limit=... [note]'",
            "artifacts_shape": "metadata.artifacts maps label -> {path relative to output root, bytes, sha256, rows, description}",
            "external_validation": ("after writing, validate with aii-json aii_json_validate_schema.py --format exp_gen_sol_out; "
                                    "mini/preview via aii_json_format_mini_preview.py"),
            "prose_source": ("all reader-facing prose fields (title, summary, description, interpretation, verdict_summary, "
                             "figure_title, figure_caption, chart labels, scope_caveats) come from results/reader_text.json written by the writer subagent"),
        },
        "prose": {
            "present": bool(prose_present),
            "source_name": "writer" if prose_present else None,
            "source_file": "results/reader_text.json" if prose_present else None,
            "keys_present": sorted(str(k) for k in prose.keys()) if prose_present else [],
            "note": ("smoke/test run without writer prose; full published run requires results/reader_text.json"
                     if not prose_present else "reader-facing prose loaded from writer-supplied reader_text.json"),
        },
        "figure_rendering": {
            "status": fig_result["status"],
            "rendered": bool(fig_result.get("rendered")),
            "png": "results/weekday_excess_and_D.png" if fig_result.get("rendered") else None,
            "pdf": "results/weekday_excess_and_D.pdf" if fig_result.get("rendered") else None,
            "spec": "results/figure_spec.json",
            "plotted_values": "results/figure_plotted_values.json",
        },
        "examples_count": len(examples),
    }

    if prose_present:
        title = str(prose["title"]).strip()
        metadata["title"] = title
        metadata["summary"] = str(prose["summary"]).strip()
        metadata["description"] = str(prose["description"]).strip()
        metadata["interpretation"] = str(prose["interpretation"]).strip()
        metadata["verdict_summary"] = str(prose["verdict_summary"]).strip()
        metadata["figure_title"] = str(prose["figure_title"]).strip()
        metadata["figure_caption"] = str(prose["figure_caption"]).strip()
        metadata["figure_labels"] = {
            "summary": metadata["summary"],
            "interpretation": metadata["interpretation"],
            "verdict_summary": metadata["verdict_summary"],
            "figure_caption": metadata["figure_caption"],
            "figure_title": metadata["figure_title"],
            "panel_day_title": fig_spec["panels"][0]["title"],
            "panel_block_title": fig_spec["panels"][1]["title"],
            "chart_xlabel": fig_spec["panels"][0]["xlabel"],
            "chart_sides": fig_spec["panels"][0]["sides"],
            "forest_categories": fig_spec["panels"][0]["categories"],
            "forest_error_label_day": fig_spec["panels"][0]["error_label"],
            "forest_error_label_block": fig_spec["panels"][1]["error_label"],
            "contrast_category": str(prose.get("figure_contrast_category", "")),
        }
    else:
        # Smoke/test only: technical title; no reader-facing prose fields claimed.
        metadata["title"] = "Weekday birth changes after 2009 (smoke test run)"
        metadata["figure_title"] = fig_spec["title"]
        metadata["figure_caption"] = (
            "Optional forest panel of weekday excess changes e_d (Monday-Sunday) and contrast D for 2009-2014, "
            "with day-level and seven-day-block 95% percentile intervals; smoke test run."
        )
        metadata["figure_labels"] = {
            "figure_title": fig_spec["title"],
            "panel_day_title": fig_spec["panels"][0]["title"],
            "panel_block_title": fig_spec["panels"][1]["title"],
            "chart_xlabel": fig_spec["panels"][0]["xlabel"],
            "chart_sides": fig_spec["panels"][0]["sides"],
            "forest_categories": fig_spec["panels"][0]["categories"],
            "forest_error_label_day": fig_spec["panels"][0]["error_label"],
            "forest_error_label_block": fig_spec["panels"][1]["error_label"],
        }

    # final payload only when requested
    if write_payload:
        logger.info("assembling exp_gen_sol_out payload")
        payload = {
            "metadata": metadata,
            "datasets": [{"dataset": dataset_name, "examples": examples}],
        }
        validate_exp_gen_sol_out_shape(payload)
        out_file = out_root / "full_method_out.json"
        write_json_file(out_file, payload)
        logger.info(
            f"wrote {out_file.relative_to(WORKDIR).as_posix() if out_file.is_relative_to(WORKDIR) else out_file.name}: "
            f"examples={len(examples)}, checks={len(rec.records)}, "
            f"metadata_results_bytes~={len(json.dumps(metadata['results'], default=_json_default))}"
        )

    logger.info(
        f"run complete: mode={run_mode} runtime={time.time() - t_start:.2f}s "
        f"checks={rec.summary_counts()} verdict={verdict_obj['effective_verdict']}"
    )
    return {
        "out_root": out_root,
        "run_mode": run_mode,
        "payload_written": bool(write_payload),
        "runtime_seconds": round(time.time() - t_start, 3),
        "check_summary": rec.summary_counts(),
        "verdict": verdict_obj["effective_verdict"],
        "examples_count": len(examples) if write_payload else 0,
        "figure_status": fig_result["status"],
    }


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Weekday-specific vs uniform weekday birth fall 2009->2014; "
                     "writes results/ and full_method_out.json (full run B=2000) or smoke/ test outputs.")
    )
    parser.add_argument("--out-root", default=".", help="output root relative to workspace (default '.' = workspace)")
    parser.add_argument("--B", type=int, default=B_DEFAULT, help="bootstrap draws (2000 full; 20 smoke)")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT, help="bootstrap RNG seed (protocol 12345)")
    parser.add_argument("--toy-B", type=int, default=20, help="toy bootstrap draws (20)")
    parser.add_argument("--smoke", action="store_true", help="shortcut: out-root smoke and B=20, test only")
    parser.add_argument("--skip-payload", action="store_true",
                        help="write all analysis results but do not write full_method_out.json")
    return parser.parse_args(argv)


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    if args.smoke:
        out_root = (WORKDIR / "smoke").resolve()
        B = 20
    else:
        raw_out = Path(args.out_root).expanduser()
        out_root = raw_out.resolve() if raw_out.is_absolute() else (WORKDIR / raw_out).resolve()
        B = int(args.B)
    # Every write must stay inside the workspace.
    if not out_root.is_relative_to(WORKDIR):
        raise ContractError(f"out-root {out_root} is outside workspace {WORKDIR}")
    seed = int(args.seed)
    toy_B = int(args.toy_B)
    write_payload = not bool(args.skip_payload)

    result = run_pipeline(out_root, B, seed, toy_B, write_payload=write_payload)
    logger.info(f"main finished: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
