"""Data acquisition, parsing, validation, harmonization, annual series, calibration,
weekday context and bootstrap inputs.

All formulas follow docs/build_spec.md exactly.
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import io
import json
import math
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
from loguru import logger

from . import config as cfg

HTTP_TIMEOUT = 60
HTTP_RETRIES = 3
RETRY_SLEEP_S = 2
GIT_TIMEOUT = 120


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def json_safe(obj):
    """Recursively convert numpy scalars / non-finite floats to plain JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def write_json(path: Path, obj, indent: int = 2, sort_keys: bool = False) -> None:
    """Write deterministic JSON (allow_nan=False so every number is JSON-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False, indent=indent, sort_keys=sort_keys)
    path.write_text(text + "\n", encoding="utf-8")


def canonical_json(obj) -> str:
    """Canonical compact JSON used for deterministic hashing/comparison."""
    return json.dumps(
        json_safe(obj), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_csv(path_or_bytes):
    """Parse a birth CSV (path or raw bytes) into dicts of ints.

    Keys are exactly year, month, date_of_month, day_of_week, births.
    Raises ValueError on a wrong header, non-int fields or missing columns.
    """
    if isinstance(path_or_bytes, (bytes, bytearray)):
        text = bytes(path_or_bytes).decode("utf-8-sig")
        f = io.StringIO(text, newline="")
        handle = f
    else:
        handle = open(Path(path_or_bytes), "r", newline="", encoding="utf-8")

    try:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        if header != cfg.HEADER:
            raise ValueError(f"header mismatch: {header!r} != {cfg.HEADER!r}")
        rows = []
        for line_no, rec in enumerate(reader, start=2):
            if rec is None:
                continue
            try:
                row = {
                    "year": int(rec["year"]),
                    "month": int(rec["month"]),
                    "date_of_month": int(rec["date_of_month"]),
                    "day_of_week": int(rec["day_of_week"]),
                    "births": int(rec["births"]),
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"non-int field at CSV line {line_no}: {rec!r} ({exc})") from None
            rows.append(row)
        return rows
    finally:
        if not isinstance(path_or_bytes, (bytes, bytearray)):
            handle.close()


# ---------------------------------------------------------------------------
# Fetch with fallbacks (primary raw URL, jsDelivr CDN, GitHub contents API,
# git clone --depth 1 into scratch/data_repo)
# ---------------------------------------------------------------------------
def _http_get(url: str, timeout: int = HTTP_TIMEOUT) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "birthgap-experiment/1.0 (+local research run)",
            "Accept": "application/vnd.github+json, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_github_contents_api(url: str, timeout: int = HTTP_TIMEOUT) -> bytes:
    raw = _http_get(url, timeout=timeout)
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"GitHub API returned non-object payload: {type(payload).__name__}")
    content = payload.get("content")
    if content:
        return base64.b64decode(content, validate=False)
    download_url = payload.get("download_url")
    if download_url:
        return _http_get(download_url, timeout=timeout)
    raise ValueError("GitHub API payload lacks both 'content' and 'download_url'")


def _fetch_git_clone(filename: str, timeout: int = GIT_TIMEOUT) -> bytes:
    repo_dir = cfg.SCRATCH_DIR / "data_repo"
    cfg.SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    if repo_dir.exists():
        shutil.rmtree(repo_dir)          # only our own scratch directory
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", cfg.GIT_CLONE_URL, str(repo_dir)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git clone exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}"
        )
    src = repo_dir / "births" / filename
    if not src.exists():
        raise FileNotFoundError(f"git clone succeeded but births/{filename} is missing")
    return src.read_bytes()


def _sanity_check_bytes(raw: bytes, filename: str) -> tuple[bool, str]:
    """Row-count and header sanity check on received bytes."""
    exp = cfg.EXPECTED[filename]
    try:
        rows = parse_csv(raw)
    except Exception as exc:  # header mismatch / bad ints
        return False, f"parse/sanity failed: {exc}"
    if len(rows) != exp["rows"]:
        return False, f"row count {len(rows)} != expected {exp['rows']}"
    return True, f"header ok; rows={len(rows)} (expected {exp['rows']})"


def fetch_with_fallbacks(filename: str, url: str):
    """Try primary URL, jsDelivr CDN, GitHub contents API and git clone in order.

    Each HTTP source gets 3 attempts with timeout 60 s and 2 s sleep between
    retries (never after the last).  Git clone has subprocess timeout 120 s.
    Returns (bytes, source_used, attempts).  Raises RuntimeError with the
    attempts list if every source fails; never fabricates data.
    """
    exp = cfg.EXPECTED[filename]
    attempts = []

    def record(source: str, target: str, attempt: int, ok: bool, detail: str):
        attempts.append(
            {"source": source, "target": target, "attempt": attempt, "ok": bool(ok), "detail": detail}
        )

    sources = [
        ("primary_raw_github", url),
        ("fallback1_jsdelivr_cdn", cfg.CDN_BASE + filename),
        ("fallback2_github_contents_api", cfg.GITHUB_API_URL.format(filename=filename)),
        ("fallback3_git_clone", cfg.GIT_CLONE_URL),
    ]

    for label, target in sources:
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                if label == "fallback2_github_contents_api":
                    raw = _fetch_github_contents_api(target)
                elif label == "fallback3_git_clone":
                    raw = _fetch_git_clone(filename)
                else:
                    raw = _http_get(target)

                ok, detail = _sanity_check_bytes(raw, filename)
                record(label, target, attempt, ok, detail)
                if ok:
                    logger.debug(
                        f"fetched {filename} via {label} attempt {attempt}: {len(raw)} bytes, {detail}"
                    )
                    return raw, label, attempts
                # sanity failed -> treat as a failed attempt and retry
            except Exception as exc:  # urllib, timeout, json, base64, subprocess, ...
                record(label, target, attempt, False, f"{type(exc).__name__}: {exc}")
            if attempt < HTTP_RETRIES:
                time.sleep(RETRY_SLEEP_S)

    raise RuntimeError(
        f"could not fetch {filename} from any source; attempts={json.dumps(attempts)[:2000]}"
    )


def ensure_data(force: bool = False) -> dict:
    """Keep sha-matching local files, otherwise fetch with fallbacks.

    Returns the provenance object (also written to data/provenance.json with
    deterministic keys and no timestamps).
    """
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    url_by_file = {cfg.CDC_FILENAME: cfg.CDC_URL, cfg.SSA_FILENAME: cfg.SSA_URL}
    for filename in (cfg.CDC_FILENAME, cfg.SSA_FILENAME):
        exp = cfg.EXPECTED[filename]
        path = cfg.DATA_DIR / filename
        url = url_by_file[filename]

        if not force and path.exists():
            raw = path.read_bytes()
            sha = sha256_bytes(raw)
            if sha == exp["sha256"]:
                rows = parse_csv(raw)  # validates header + ints
                logger.info(
                    f"ensure_data: keep existing {filename} ({len(raw)} bytes, sha256 matches expected)"
                )
                records.append(
                    {
                        "filename": filename,
                        "url_requested": url,
                        "mirror_used": "existing local file (sha256 matches)",
                        "attempts": [
                            {
                                "source": "existing local file (sha256 matches)",
                                "target": str(path.relative_to(cfg.ROOT)),
                                "attempt": 1,
                                "ok": True,
                                "detail": "sha256 equals published expected sha256; no network request",
                            }
                        ],
                        "bytes": len(raw),
                        "sha256": sha,
                        "sha256_matches_expected": True,
                        "header": cfg.HEADER,
                        "data_rows": len(rows),
                        "expected_sha256": exp["sha256"],
                        "expected_rows": exp["rows"],
                        "expected_bytes": exp["bytes"],
                    }
                )
                continue

            logger.warning(
                f"ensure_data: existing {filename} sha256 {sha} != expected {exp['sha256']}; fetching"
            )

        raw, source_used, attempts = fetch_with_fallbacks(filename, url)
        rows = parse_csv(raw)  # re-check
        if len(rows) != exp["rows"]:
            raise RuntimeError(f"{filename}: sanity row count changed ({len(rows)})")
        sha = sha256_bytes(raw)
        path.write_bytes(raw)  # verbatim bytes, only after sanity passed
        logger.info(
            f"ensure_data: wrote {filename} from {source_used} ({len(raw)} bytes, sha {sha[:12]}...)"
        )
        records.append(
            {
                "filename": filename,
                "url_requested": url,
                "mirror_used": source_used,
                "attempts": attempts,
                "bytes": len(raw),
                "sha256": sha,
                "sha256_matches_expected": sha == exp["sha256"],
                "header": cfg.HEADER,
                "data_rows": len(rows),
                "expected_sha256": exp["sha256"],
                "expected_rows": exp["rows"],
                "expected_bytes": exp["bytes"],
            }
        )

    provenance = {
        "files": records,
        "sources_configured": {
            "primary": {"cdc": cfg.CDC_URL, "ssa": cfg.SSA_URL},
            "fallback1_jsdelivr_cdn": cfg.CDN_BASE,
            "fallback2_github_contents_api": cfg.GITHUB_API_URL,
            "fallback3_git_clone": cfg.GIT_CLONE_URL,
            "http_timeout_s": HTTP_TIMEOUT,
            "http_retries": HTTP_RETRIES,
            "retry_sleep_s": RETRY_SLEEP_S,
            "git_timeout_s": GIT_TIMEOUT,
        },
        "expected": {
            cfg.CDC_FILENAME: {
                "sha256": cfg.EXPECTED[cfg.CDC_FILENAME]["sha256"],
                "bytes": cfg.EXPECTED[cfg.CDC_FILENAME]["bytes"],
                "rows": cfg.EXPECTED[cfg.CDC_FILENAME]["rows"],
                "years": "1994-2003",
            },
            cfg.SSA_FILENAME: {
                "sha256": cfg.EXPECTED[cfg.SSA_FILENAME]["sha256"],
                "bytes": cfg.EXPECTED[cfg.SSA_FILENAME]["bytes"],
                "rows": cfg.EXPECTED[cfg.SSA_FILENAME]["rows"],
                "years": "2000-2014",
            },
        },
    }
    write_json(cfg.DATA_DIR / "provenance.json", provenance)
    return provenance


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_table(rows, lo: int, hi: int, tag: str) -> dict:
    """Calendar / duplicate / missing / negative-birth validation for one table."""
    expected_days = sum(
        (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1 for y in range(lo, hi + 1)
    )
    seen = set()
    duplicates = 0
    missing_check_keys = set()
    mismatches = 0
    mismatch_dates = []
    invalid_dates = []
    negative_births = 0
    calendar_dow = []

    for r in rows:
        key = (r["year"], r["month"], r["date_of_month"])
        try:
            iso_date = dt.date(r["year"], r["month"], r["date_of_month"])
            iso_dow = iso_date.isoweekday()
        except ValueError:
            iso_dow = None
            invalid_dates.append(f"{r['year']}-{r['month']}-{r['date_of_month']}")

        calendar_dow.append(iso_dow)
        if iso_dow != r["day_of_week"]:
            mismatches += 1
            if len(mismatch_dates) < 20:
                iso_str = (
                    iso_date.isoformat()
                    if iso_dow is not None
                    else f"invalid:{r['year']}-{r['month']}-{r['date_of_month']}"
                )
                mismatch_dates.append(
                    {
                        "date": iso_str,
                        "column_dow": r["day_of_week"],
                        "calendar_dow": iso_dow,
                    }
                )
        if r["births"] < 0:
            negative_births += 1
        if key in seen:
            duplicates += 1
        seen.add(key)
        missing_check_keys.add(key)

    missing_calendar_dates = expected_days - len(seen)
    if seen:
        first_key = min(seen)
        last_key = max(seen)
        first_date = f"{first_key[0]:04d}-{first_key[1]:02d}-{first_key[2]:02d}"
        last_date = f"{last_key[0]:04d}-{last_key[1]:02d}-{last_key[2]:02d}"
    else:
        first_date = None
        last_date = None

    return {
        "tag": tag,
        "lo": int(lo),
        "hi": int(hi),
        "rows": len(rows),
        "expected_calendar_dates": int(expected_days),
        "calendar_mismatches": int(mismatches),
        "duplicate_dates": int(duplicates),
        "missing_calendar_dates": int(missing_calendar_dates),
        "invalid_dates": invalid_dates[:20],
        "invalid_date_count": len(invalid_dates),
        "negative_births": int(negative_births),
        "first_date": first_date,
        "last_date": last_date,
        "mismatch_dates": mismatch_dates,
        "calendar_dow": calendar_dow,  # per-row ISO weekday (optional, in-memory)
    }


# ---------------------------------------------------------------------------
# Harmonization: CDC 1994-1999 + SSA 2000-2014 -> H sorted by (y,m,d)
# ---------------------------------------------------------------------------
def harmonize(cdc, ssa):
    """Build the harmonized daily series H (7670 rows, 1994-01-01..2014-12-31).

    Fallback rule: if any day_of_week column value disagrees with the calendar,
    the primary day_of_week is rebuilt from the calendar and the original column
    dow is kept as column_dow for a sensitivity series.
    """
    combined = []
    for r in cdc:
        if 1994 <= r["year"] <= 1999:
            combined.append(dict(r))
    for r in ssa:
        if 2000 <= r["year"] <= 2014:
            combined.append(dict(r))
    combined.sort(key=lambda r: (r["year"], r["month"], r["date_of_month"]))

    for r in combined:
        iso = dt.date(r["year"], r["month"], r["date_of_month"]).isoweekday()
        r["calendar_dow"] = iso
        r["column_dow"] = r["day_of_week"]

    mismatches = sum(1 for r in combined if r["calendar_dow"] != r["column_dow"])
    if mismatches > 0:
        logger.warning(
            f"harmonize: {mismatches} calendar mismatches -> using calendar dow as primary; "
            f"column dow kept as column_dow sensitivity"
        )
        for r in combined:
            r["day_of_week"] = r["calendar_dow"]

    # Invariants
    if len(combined) != cfg.HARMONIZED["rows"]:
        raise AssertionError(f"harmonize rows {len(combined)} != {cfg.HARMONIZED['rows']}")
    cdc_part = sum(1 for r in combined if r["year"] <= 1999)
    ssa_part = sum(1 for r in combined if r["year"] >= 2000)
    if cdc_part != cfg.HARMONIZED["cdc_part_rows"] or ssa_part != cfg.HARMONIZED["ssa_part_rows"]:
        raise AssertionError(f"harmonize part rows cdc={cdc_part}, ssa={ssa_part}")

    keys = [(r["year"], r["month"], r["date_of_month"]) for r in combined]
    if len(set(keys)) != len(keys):
        raise AssertionError("harmonize: duplicate dates")
    if sorted({r["year"] for r in combined}) != cfg.YEARS:
        raise AssertionError("harmonize: year set is not 1994..2014")

    cur = dt.date(1994, 1, 1)
    end = dt.date(2014, 12, 31)
    k = 0
    while cur <= end:
        if cur.year >= 1994:
            y, m, d = cur.year, cur.month, cur.day
            if (y, m, d) != keys[k]:
                raise AssertionError(f"harmonize: calendar gap/mismatch at {cur.isoformat()}")
            k += 1
        cur += dt.timedelta(days=1)
    # The loop above starts at 1994-01-01; end 2014-12-31 covers exactly 7670 days.
    if k != len(keys):
        raise AssertionError("harmonize: calendar coverage does not match rows")

    return combined


def harmonization_info(H, cdc, ssa) -> dict:
    """Aggregate harmonization/validation facts for checks, anchors and provenance."""
    v = validate_table(H, 1994, 2014, "H")
    cdc_keys_2000_03 = {
        (r["year"], r["month"], r["date_of_month"])
        for r in cdc
        if 2000 <= r["year"] <= 2003
    }
    ssa_keys_2000_03 = {
        (r["year"], r["month"], r["date_of_month"])
        for r in ssa
        if 2000 <= r["year"] <= 2003
    }
    overlap_keys = cdc_keys_2000_03 & ssa_keys_2000_03
    mismatches = sum(1 for r in H if r["day_of_week"] != r["calendar_dow"])
    column_mismatches = sum(1 for r in H if r["column_dow"] != r["calendar_dow"])

    n_cdc_part = sum(1 for r in H if r["year"] <= 1999)
    n_ssa_part = sum(1 for r in H if r["year"] >= 2000)

    return {
        "rows": int(v["rows"]),
        "expected_calendar_dates": int(v["expected_calendar_dates"]),
        "calendar_mismatches_primary": int(mismatches),
        "calendar_mismatches_column": int(column_mismatches),
        "fallback_active": bool(column_mismatches > 0),
        "duplicate_dates": int(v["duplicate_dates"]),
        "missing_calendar_dates": int(v["missing_calendar_dates"]),
        "invalid_date_count": int(v["invalid_date_count"]),
        "negative_births": int(v["negative_births"]),
        "first_date": v["first_date"],
        "last_date": v["last_date"],
        "cdc_part_rows_1994_1999": int(n_cdc_part),
        "ssa_part_rows_2000_2014": int(n_ssa_part),
        "overlap_rows_2000_2003": int(len(overlap_keys)),
        "years": int(len({r["year"] for r in H})),
    }


# ---------------------------------------------------------------------------
# Annual series
# ---------------------------------------------------------------------------
def _annual_stats_for_rows(yr_rows, dow_key):
    wd = [float(r["births"]) for r in yr_rows if r[dow_key] in cfg.WEEKDAY_DOWS]
    wk = [float(r["births"]) for r in yr_rows if r[dow_key] in cfg.WEEKEND_DOWS]
    n_w = len(wd)
    n_e = len(wk)
    if n_w == 0 or n_e == 0:
        raise ValueError("annual_series: a year has no weekday or weekend dates")
    W = float(np.mean(wd))
    E = float(np.mean(wk))
    G = float(100.0 * (W - E) / W)
    sd_w = float(np.std(wd, ddof=1))
    sd_e = float(np.std(wk, ddof=1))
    se_diff = float(math.sqrt(sd_w * sd_w / n_w + sd_e * sd_e / n_e))
    sd_w_pop = float(np.std(wd, ddof=0))
    sd_e_pop = float(np.std(wk, ddof=0))
    se_diff_pop = float(math.sqrt(sd_w_pop * sd_w_pop / n_w + sd_e_pop * sd_e_pop / n_e))
    return {
        "year": int(yr_rows[0]["year"]),
        "n_dates": int(len(yr_rows)),
        "n_weekday": int(n_w),
        "n_weekend": int(n_e),
        "total_births": int(sum(r["births"] for r in yr_rows)),
        "weekday_total": int(sum(wd)),
        "weekend_total": int(sum(wk)),
        "W": W,
        "E": E,
        "G": G,
        "sd_weekday": sd_w,
        "sd_weekend": sd_e,
        "se_diff": se_diff,
        "sd_weekday_pop": sd_w_pop,
        "sd_weekend_pop": sd_e_pop,
        "se_diff_pop": se_diff_pop,
    }


def annual_series(H, dow_key: str = "day_of_week") -> list[dict]:
    """Annual weekday/weekend per-date means and gap G for 1994..2014."""
    by_year = {}
    for r in H:
        by_year.setdefault(r["year"], []).append(r)
    out = []
    for y in cfg.YEARS:
        yr_rows = by_year.get(y, [])
        if not yr_rows:
            raise ValueError(f"annual_series: no rows for year {y}")
        out.append(_annual_stats_for_rows(yr_rows, dow_key))
    return out


def write_annual_series_csv(path, series) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(cfg.ANNUAL_CSV_HEADER)]
    for s in series:
        vals = []
        for col in cfg.ANNUAL_CSV_HEADER:
            v = s[col]
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                vals.append(str(int(v)))
            else:
                vals.append(repr(float(v)))
        lines.append(",".join(vals))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CDC vs SSA overlap calibration 2000-2003
# ---------------------------------------------------------------------------
def _g_from_rows(rows, dow_key: str = "day_of_week") -> float:
    wd = [float(r["births"]) for r in rows if r[dow_key] in cfg.WEEKDAY_DOWS]
    wk = [float(r["births"]) for r in rows if r[dow_key] in cfg.WEEKEND_DOWS]
    W = float(np.mean(wd))
    E = float(np.mean(wk))
    return float(100.0 * (W - E) / W)


def overlap_calibration(cdc, ssa) -> list[dict]:
    """G computed independently from CDC rows and SSA rows for 2000..2003."""
    out = []
    for y in range(2000, 2004):
        cdc_rows = [r for r in cdc if r["year"] == y]
        ssa_rows = [r for r in ssa if r["year"] == y]
        g_cdc = _g_from_rows(cdc_rows)
        g_ssa = _g_from_rows(ssa_rows)
        out.append(
            {
                "year": int(y),
                "G_cdc": float(g_cdc),
                "G_ssa": float(g_ssa),
                "abs_diff": float(abs(g_cdc - g_ssa)),
            }
        )
    return out


def write_calibration_csv(path, calibration) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(cfg.CALIBRATION_CSV_HEADER)]
    for row in calibration:
        vals = [str(int(row["year"]))] + [repr(float(row[c])) for c in cfg.CALIBRATION_CSV_HEADER[1:]]
        lines.append(",".join(vals))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Weekday context 2010 -> 2014 (descriptive only)
# ---------------------------------------------------------------------------
def weekday_context(H) -> dict:
    """Descriptive weekday-specific context for 2010 vs 2014 (NOT a verdict clause)."""
    by_year = {}
    for r in H:
        by_year.setdefault(r["year"], []).append(r)
    rows10 = by_year.get(2010, [])
    rows14 = by_year.get(2014, [])

    per = {}
    totals_by_dow = {}
    for dow in range(1, 8):
        r10 = [r for r in rows10 if r["day_of_week"] == dow]
        r14 = [r for r in rows14 if r["day_of_week"] == dow]
        m10 = float(np.mean([float(r["births"]) for r in r10]))
        m14 = float(np.mean([float(r["births"]) for r in r14]))
        t10 = int(sum(r["births"] for r in r10))
        t14 = int(sum(r["births"] for r in r14))
        pct = float(100.0 * (m14 / m10 - 1.0))  # percent change of per-date mean
        pct_total = float(100.0 * (t14 / t10 - 1.0))
        name = cfg.WEEKDAY_NAMES[dow]
        per[str(dow)] = {
            "dow": int(dow),
            "name": name,
            "n_dates_2010": int(len(r10)),
            "n_dates_2014": int(len(r14)),
            "mean_2010": m10,
            "mean_2014": m14,
            "pct_change": pct,
            "total_2010": t10,
            "total_2014": t14,
            "total_pct_change": pct_total,
        }
        totals_by_dow[name] = {
            "dow": int(dow),
            "total_2010": t10,
            "total_2014": t14,
            "pct_change": pct_total,
        }

    wk10 = [float(r["births"]) for r in rows10 if r["day_of_week"] in cfg.WEEKEND_DOWS]
    wk14 = [float(r["births"]) for r in rows14 if r["day_of_week"] in cfg.WEEKEND_DOWS]
    e10 = float(np.mean(wk10))
    e14 = float(np.mean(wk14))
    total10 = int(sum(r["births"] for r in rows10))
    total14 = int(sum(r["births"] for r in rows14))

    return {
        "years": [2010, 2014],
        "weekday_names": {str(k): v for k, v in cfg.WEEKDAY_NAMES.items()},
        "per_weekday_2010_2014": per,
        "weekday_totals_by_dow": totals_by_dow,
        "weekend_mean": {
            "mean_2010": e10,
            "mean_2014": e14,
            "pct_change": float(100.0 * (e14 / e10 - 1.0)),
        },
        "totals": {
            "total_2010": total10,
            "total_2014": total14,
            "pct_change": float(100.0 * (total14 / total10 - 1.0)),
        },
        "weekday_clause_note": "descriptive context only; weekday-specific verdict clause is NOT evaluated here",
    }


# ---------------------------------------------------------------------------
# Bootstrap inputs: day, block7 (consecutive 7-row chunks), block_alt (full Mon-Sun weeks)
# ---------------------------------------------------------------------------
def prepare_bootstrap_inputs(H) -> dict:
    """Build day resampling arrays and block structures for each year.

    block7: chronological rows split into consecutive 7-row blocks;
            52 full blocks + partial block of 1 (365-day) or 2 (leap) days -> K_y=53.
    block_alt: complete Monday-Sunday weeks wholly inside each year (m_y in 51..52).
    """
    by_year = {}
    for r in H:
        by_year.setdefault(r["year"], []).append(r)

    day_wd = {}
    day_wk = {}
    day_counts = {}
    block7_blocks = {}
    block7_structure = {}
    alt_blocks = {}
    alt_structure = {}

    for y in cfg.YEARS:
        rows = sorted(
            by_year.get(y, []), key=lambda r: (r["month"], r["date_of_month"])
        )
        n = len(rows)
        if n not in (365, 366):
            raise AssertionError(f"{y}: n_dates={n} not 365/366")
        # chronologically consecutive dates inside the year
        for prev, cur in zip(rows, rows[1:]):
            if dt.date(cur["year"], cur["month"], cur["date_of_month"]) - dt.date(
                prev["year"], prev["month"], prev["date_of_month"]
            ) != dt.timedelta(days=1):
                raise AssertionError(f"{y}: rows are not consecutive calendar dates")

        dow_col = np.array([int(r["day_of_week"]) for r in rows], dtype=int)
        births = np.array([float(r["births"]) for r in rows], dtype=float)
        dow_cal = np.array([int(r["calendar_dow"]) for r in rows], dtype=int)

        # --- day-level resampling arrays (CSV/chronological order) ---
        day_wd[y] = births[dow_col <= 5]
        day_wk[y] = births[dow_col >= 6]
        day_counts[y] = {
            "n_dates": int(n),
            "n_weekday": int((dow_col <= 5).sum()),
            "n_weekend": int((dow_col >= 6).sum()),
        }

        # --- block7: consecutive chunks of 7 rows ---
        blocks7 = []
        for start in range(0, n, 7):
            chunk = rows[start:start + 7]
            blocks7.append(
                {
                    "births": np.array([float(r["births"]) for r in chunk], dtype=float),
                    "dow": np.array([int(r["day_of_week"]) for r in chunk], dtype=int),
                }
            )
        k_y = len(blocks7)
        if k_y != 53:
            raise AssertionError(f"{y}: K_y={k_y} != 53")
        full_blocks = [b for b in blocks7 if len(b["births"]) == 7]
        partial_blocks = [b for b in blocks7 if len(b["births"]) < 7]
        if len(full_blocks) != 52:
            raise AssertionError(f"{y}: full blocks {len(full_blocks)} != 52")
        if len(partial_blocks) != 1:
            raise AssertionError(f"{y}: expected exactly one partial block, got {len(partial_blocks)}")
        for b in full_blocks:
            if sorted(int(d) for d in b["dow"]) != [1, 2, 3, 4, 5, 6, 7]:
                raise AssertionError(f"{y}: a full block does not contain each weekday once")
        partial_len = int(len(partial_blocks[0]["births"]))
        if partial_len != (2 if n == 366 else 1):
            raise AssertionError(f"{y}: partial block len {partial_len} inconsistent with n={n}")
        block7_blocks[y] = blocks7
        block7_structure[y] = {
            "n_dates": int(n),
            "blocks": int(k_y),
            "full_blocks": int(len(full_blocks)),
            "partial_block_days": [partial_len],
            "partial_block_dows": [int(d) for d in partial_blocks[0]["dow"]],
        }

        # --- block_alt: complete Monday-Sunday weeks wholly inside the year ---
        dates = [dt.date(r["year"], r["month"], r["date_of_month"]) for r in rows]
        first_monday_idx = None
        for i, d in enumerate(dates):
            if d.isoweekday() == 1:
                first_monday_idx = i
                break
        if first_monday_idx is None:
            raise AssertionError(f"{y}: no Monday found in year dates")
        # dow from calendar to be safe; assert equals column
        for r, d in zip(rows, dates):
            if d.isoweekday() != int(r["day_of_week"]) or d.isoweekday() != int(r["column_dow"]):
                raise AssertionError(
                    f"{y}: calendar dow {d.isoweekday()} != column dow {r['day_of_week']} "
                    f"/ {r['column_dow']}"
                )
        alt = []
        i = first_monday_idx
        while i + 6 < n:
            chunk = rows[i:i + 7]
            chunk_dow = np.array([dt.date(r["year"], r["month"], r["date_of_month"]).isoweekday() for r in chunk], dtype=int)
            if sorted(int(d) for d in chunk_dow) != [1, 2, 3, 4, 5, 6, 7]:
                raise AssertionError(f"{y}: alt week does not cover 1..7 exactly once")
            if int((chunk_dow <= 5).sum()) != 5 or int((chunk_dow >= 6).sum()) != 2:
                raise AssertionError(f"{y}: alt week weekday/weekend counts not 5/2")
            alt.append(
                {
                    "births": np.array([float(r["births"]) for r in chunk], dtype=float),
                    "dow": chunk_dow,
                }
            )
            i += 7
        m_y = len(alt)
        if not (51 <= m_y <= 52):
            raise AssertionError(f"{y}: alt weeks m_y={m_y} outside 51..52")
        covered = 7 * m_y
        dropped = n - covered
        dropped_dates = [dates[j].isoformat() for j in range(n) if j < first_monday_idx or j >= i]
        alt_blocks[y] = alt
        alt_structure[y] = {
            "n_dates": int(n),
            "weeks": int(m_y),
            "first_monday_index": int(first_monday_idx),
            "first_monday_date": dates[first_monday_idx].isoformat(),
            "covered_days": int(covered),
            "dropped_days": int(dropped),
            "dropped_dates": dropped_dates,
            "last_covered_date": dates[i - 1].isoformat(),
        }

    return {
        "years": list(cfg.YEARS),
        "day": {"wd": day_wd, "wk": day_wk, "counts": day_counts},
        "block7": {"blocks": block7_blocks, "structure": block7_structure},
        "block_alt": {"blocks": alt_blocks, "structure": alt_structure},
    }


# ---------------------------------------------------------------------------
# block-once reproduction
# ---------------------------------------------------------------------------
def _concat_year_blocks(blocks):
    vals = np.concatenate([b["births"] for b in blocks]).astype(float)
    dows = np.concatenate([b["dow"] for b in blocks]).astype(int)
    return vals, dows


def _g_from_arrays(vals, dows):
    ws = dows <= 5
    nw = int(ws.sum())
    ne = int((~ws).sum())
    W = float(vals[ws].sum() / nw)
    E = float(vals[~ws].sum() / ne)
    return float(100.0 * (W - E) / W), W, E, nw, ne


def block_once_reproduce(prepared, annual) -> dict:
    """Concatenate every block of a year exactly once and reproduce the point G.

    block7 (all 53 blocks) covers every date of the year, so its all-blocks-once
    G must equal the annual G within 1e-9.
    block_alt covers only complete Mon-Sun weeks and therefore drops 1-9 edge days;
    its draw formula is reproduced against the G computed from the SAME covered
    dates (pass <= 1e-9).  The difference vs full-year annual G is recorded as an
    informational quantity describing the edge-day truncation (up to ~0.122 pp).
    """
    annual_by_year = {int(d["year"]): d for d in annual}

    b7_diffs = {}
    b7_max = 0.0
    b7_max_year = None
    alt_vs_covered = {}
    alt_vs_full = {}
    alt_pass_max = 0.0
    alt_full_max = 0.0
    alt_full_max_year = None

    for y in cfg.YEARS:
        # ---- block7 ----
        vals, dows = _concat_year_blocks(prepared["block7"]["blocks"][y])
        g, W, E, nw, ne = _g_from_arrays(vals, dows)
        diff = abs(g - annual_by_year[y]["G"])
        b7_diffs[str(y)] = float(diff)
        if diff > b7_max:
            b7_max, b7_max_year = float(diff), y

        # ---- block_alt ----
        vals_a, dows_a = _concat_year_blocks(prepared["block_alt"]["blocks"][y])
        g_a, W_a, E_a, nwa, nea = _g_from_arrays(vals_a, dows_a)
        # annual G restricted to the same covered dates (np.mean over masked arrays)
        wd = vals_a[dows_a <= 5]
        wk = vals_a[dows_a >= 6]
        Wa = float(np.mean(wd))
        Ea = float(np.mean(wk))
        g_covered = float(100.0 * (Wa - Ea) / Wa)
        d_cov = abs(g_a - g_covered)
        d_full = abs(g_a - annual_by_year[y]["G"])
        alt_vs_covered[str(y)] = float(d_cov)
        alt_vs_full[str(y)] = float(d_full)
        alt_pass_max = max(alt_pass_max, d_cov)
        if d_full > alt_full_max:
            alt_full_max, alt_full_max_year = float(d_full), y

    structure7 = prepared["block7"]["structure"]
    structure_alt = prepared["block_alt"]["structure"]

    return {
        "max_abs_diff": float(b7_max),
        "max_abs_diff_year": b7_max_year,
        "pass": bool(b7_max <= 1e-9 and alt_pass_max <= 1e-9),
        "block7": {
            "max_abs_diff": float(b7_max),
            "max_abs_diff_year": b7_max_year,
            "per_year_abs_diff": b7_diffs,
            "pass": bool(b7_max <= 1e-9),
            "blocks_per_year": {str(y): int(structure7[y]["blocks"]) for y in cfg.YEARS},
            "full_blocks_per_year": {str(y): int(structure7[y]["full_blocks"]) for y in cfg.YEARS},
            "partial_block_days": {
                str(y): [int(x) for x in structure7[y]["partial_block_days"]] for y in cfg.YEARS
            },
            "partial_block_dows": {
                str(y): [int(x) for x in structure7[y]["partial_block_dows"]] for y in cfg.YEARS
            },
        },
        "block_alt": {
            "max_abs_diff_vs_alt_covered_series": float(alt_pass_max),
            "max_abs_diff_vs_alt_covered_series_year": max(
                cfg.YEARS, key=lambda yy: alt_vs_covered[str(yy)]
            ),
            "max_abs_diff_vs_full_year_annual_g_informational": float(alt_full_max),
            "max_abs_diff_vs_full_year_annual_g_year": alt_full_max_year,
            "per_year_abs_diff_vs_alt_covered_series": alt_vs_covered,
            "per_year_abs_diff_vs_full_year_annual_g": alt_vs_full,
            "pass_alt_covered_series": bool(alt_pass_max <= 1e-9),
            "weeks_per_year": {str(y): int(structure_alt[y]["weeks"]) for y in cfg.YEARS},
            "min_weeks": int(min(structure_alt[y]["weeks"] for y in cfg.YEARS)),
            "max_weeks": int(max(structure_alt[y]["weeks"] for y in cfg.YEARS)),
            "dropped_days_per_year": {str(y): int(structure_alt[y]["dropped_days"]) for y in cfg.YEARS},
            "max_dropped_days": int(max(structure_alt[y]["dropped_days"] for y in cfg.YEARS)),
            "note": (
                "block_alt resamples only complete Monday-Sunday weeks; all-blocks-once "
                "draw G matches the G of the covered dates within 1e-9. Comparing it to "
                "the full-year annual G (which keeps 1-9 edge days) differs by up to "
                f"{alt_full_max:.6f} pp by design."
            ),
        },
        "blocks_per_year": 53,
        "full_blocks_per_year": 52,
        "partial_block_days_per_year": {
            str(y): int(structure7[y]["partial_block_days"][0]) for y in cfg.YEARS
        },
        "years": list(cfg.YEARS),
    }
