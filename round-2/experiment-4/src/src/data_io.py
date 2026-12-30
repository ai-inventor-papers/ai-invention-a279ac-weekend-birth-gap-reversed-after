"""Data loading, contract validation, harmonization, overlap calibration and holiday rules.

The two raw tables are read as CSV dict rows and validated against the fixed shared contract:
header, integer nonnegative births, calendar weekday match for every row, exactly one row per
calendar date in each table's year range, recorded byte sizes, row counts and SHA-256 digests.
Any violation raises ValueError instead of silently repairing the data.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from loguru import logger

from src.config import (
    CDC_FILENAME,
    CDC_HARMONIZED_MAX_YEAR,
    CDC_URL,
    CDC_YEAR_MAX,
    CDC_YEAR_MIN,
    DATA_DIR,
    DOW_NAMES,
    EXPECTED_CDC_BYTES,
    EXPECTED_CDC_ROWS,
    EXPECTED_HARMONIZED_CDC_ROWS,
    EXPECTED_HARMONIZED_ROWS,
    EXPECTED_HARMONIZED_SSA_ROWS,
    EXPECTED_HEADER,
    EXPECTED_OVERLAP_ROWS,
    EXPECTED_SSA_BYTES,
    EXPECTED_SSA_ROWS,
    HARMONIZED_YEARS,
    HOLIDAY_RULES_TEXT,
    OVERLAP_CALIBRATION_DIFF_TOL_PP,
    OVERLAP_CALIBRATION_DIFF_WINDOW_PP,
    OVERLAP_YEARS,
    RECORDED_CDC_SHA256,
    RECORDED_SSA_SHA256,
    SSA_FILENAME,
    SSA_URL,
    SSA_YEAR_MAX,
    SSA_YEAR_MIN,
    WEEKDAYS,
    WEEKEND,
)


class DataContractError(ValueError):
    """Raised when a raw table or the harmonized series violates the fixed contract."""


@dataclass(frozen=True)
class DailyRow:
    year: int
    month: int
    day: int
    dow: int
    births: int

    @property
    def iso(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"

    def as_dict(self) -> dict[str, Any]:
        return {"year": self.year, "month": self.month, "day": self.day,
                "dow": self.dow, "births": self.births, "iso": self.iso}


@dataclass
class ValidatedTable:
    source: str
    filename: str
    url: str
    path: str
    bytes: int
    sha256: str
    rows: list[DailyRow]
    years: list[int]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_int_field(value: str, field: str, row_index: int) -> int:
    text = value.strip()
    if text == "" or (text[0] in "+-" and len(text) == 1):
        raise DataContractError(f"row {row_index}: field {field!r} is empty")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise DataContractError(f"row {row_index}: field {field!r} is not an integer: {text!r}") from exc
    return parsed


def _expected_calendar_dates(year_min: int, year_max: int) -> list[dt.date]:
    dates: list[dt.date] = []
    for year in range(year_min, year_max + 1):
        start = dt.date(year, 1, 1)
        end = dt.date(year, 12, 31)
        cur = start
        while cur <= end:
            dates.append(cur)
            cur += dt.timedelta(days=1)
    return dates


def load_validated_table(path: Path, source: str, filename: str, url: str,
                         year_min: int, year_max: int,
                         expected_bytes: int, expected_rows: int,
                         recorded_sha256: str) -> ValidatedTable:
    """Load one raw CSV and validate it against every fixed contract clause."""
    if not path.is_file():
        raise DataContractError(f"raw table missing: {path}")
    raw = path.read_bytes()
    if len(raw) != expected_bytes:
        raise DataContractError(
            f"{filename}: byte size {len(raw)} != recorded {expected_bytes} (file changed or truncated)"
        )
    digest = sha256_file(path)
    if digest != recorded_sha256:
        raise DataContractError(
            f"{filename}: SHA-256 {digest} != recorded {recorded_sha256} (redo the download, do not repair)"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataContractError(f"{filename}: not valid UTF-8 ({exc})") from exc

    reader = csv.reader(text.splitlines())
    try:
        header = next(reader)
    except StopIteration as exc:
        raise DataContractError(f"{filename}: empty file, header missing") from exc
    if header != EXPECTED_HEADER:
        raise DataContractError(f"{filename}: header {header} != expected {EXPECTED_HEADER}")

    rows: list[DailyRow] = []
    seen_dates: dict[dt.date, DailyRow] = {}
    for index, fields in enumerate(reader, start=1):
        if len(fields) != len(EXPECTED_HEADER):
            raise DataContractError(
                f"{filename} row {index}: {len(fields)} fields != {len(EXPECTED_HEADER)} expected"
            )
        year = _parse_int_field(fields[0], "year", index)
        month = _parse_int_field(fields[1], "month", index)
        day = _parse_int_field(fields[2], "date_of_month", index)
        dow = _parse_int_field(fields[3], "day_of_week", index)
        births = _parse_int_field(fields[4], "births", index)
        if births < 0:
            raise DataContractError(f"{filename} row {index}: negative births {births}")
        if not (year_min <= year <= year_max):
            raise DataContractError(
                f"{filename} row {index}: year {year} outside {year_min}-{year_max}"
            )
        try:
            cal = dt.date(year, month, day)
        except ValueError as exc:
            raise DataContractError(
                f"{filename} row {index}: invalid calendar date {year}-{month}-{day} ({exc})"
            ) from exc
        expected_dow = cal.weekday() + 1
        if dow != expected_dow:
            raise DataContractError(
                f"{filename} row {index}: date {cal.isoformat()} labelled dow={dow}, "
                f"calendar weekday is {expected_dow} ({DOW_NAMES[expected_dow]})"
            )
        if cal in seen_dates:
            raise DataContractError(f"{filename}: duplicate date {cal.isoformat()} at row {index}")
        row = DailyRow(year=year, month=month, day=day, dow=dow, births=births)
        seen_dates[cal] = row
        rows.append(row)

    if len(rows) != expected_rows:
        raise DataContractError(f"{filename}: {len(rows)} data rows != recorded {expected_rows}")
    expected_dates = set(_expected_calendar_dates(year_min, year_max))
    if set(seen_dates) != expected_dates:
        missing = sorted(expected_dates - set(seen_dates))[:5]
        extra = sorted(set(seen_dates) - expected_dates)[:5]
        raise DataContractError(
            f"{filename}: date coverage mismatch; missing(e.g.) {missing}, extra(e.g.) {extra}"
        )
    years = sorted({r.year for r in rows})
    logger.info(
        f"validated {filename}: {len(rows)} rows, years {years[0]}-{years[-1]}, "
        f"sha256={digest[:12]}..., calendar weekday mismatches=0"
    )
    return ValidatedTable(source=source, filename=filename, url=url,
                          path=str(path), bytes=len(raw), sha256=digest,
                          rows=rows, years=years)


def load_both_tables(data_dir: Path = DATA_DIR) -> tuple[ValidatedTable, ValidatedTable]:
    cdc = load_validated_table(
        data_dir / CDC_FILENAME, "CDC_NCHS", CDC_FILENAME, CDC_URL,
        CDC_YEAR_MIN, CDC_YEAR_MAX, EXPECTED_CDC_BYTES, EXPECTED_CDC_ROWS, RECORDED_CDC_SHA256,
    )
    ssa = load_validated_table(
        data_dir / SSA_FILENAME, "SSA", SSA_FILENAME, SSA_URL,
        SSA_YEAR_MIN, SSA_YEAR_MAX, EXPECTED_SSA_BYTES, EXPECTED_SSA_ROWS, RECORDED_SSA_SHA256,
    )
    return cdc, ssa


def harmonize(cdc: ValidatedTable, ssa: ValidatedTable) -> dict[str, Any]:
    """CDC rows year<=1999 plus SSA rows year>=2000 -> one sorted unique series (2014-365 days)."""
    cdc_part = [r for r in cdc.rows if r.year <= CDC_HARMONIZED_MAX_YEAR]
    ssa_part = [r for r in ssa.rows if r.year >= 2000]
    if len(cdc_part) != EXPECTED_HARMONIZED_CDC_ROWS:
        raise DataContractError(
            f"harmonized CDC slice has {len(cdc_part)} rows != {EXPECTED_HARMONIZED_CDC_ROWS}"
        )
    if len(ssa_part) != EXPECTED_HARMONIZED_SSA_ROWS:
        raise DataContractError(
            f"harmonized SSA slice has {len(ssa_part)} rows != {EXPECTED_HARMONIZED_SSA_ROWS}"
        )
    combined = cdc_part + ssa_part
    by_iso: dict[str, DailyRow] = {}
    for r in combined:
        if r.iso in by_iso:
            raise DataContractError(f"harmonized series duplicate date {r.iso}")
        by_iso[r.iso] = r
    ids = sorted(by_iso)
    if len(ids) != EXPECTED_HARMONIZED_ROWS:
        raise DataContractError(
            f"harmonized series has {len(ids)} dates != {EXPECTED_HARMONIZED_ROWS}"
        )
    if ids[0] != "1994-01-01" or ids[-1] != "2014-12-31":
        raise DataContractError(f"harmonized range {ids[0]}..{ids[-1]} != 1994-01-01..2014-12-31")
    expected_dates = _expected_calendar_dates(1994, 2014)
    if len(expected_dates) != len(ids):
        raise DataContractError("calendar day count 1994-2014 mismatch")
    # spot-check every date's dow and that iso parses back to it (full check is O(7670), cheap)
    for iso in ids:
        y, m, d = map(int, iso.split("-"))
        cal = dt.date(y, m, d)
        if cal.isoformat() != iso or cal.weekday() + 1 != by_iso[iso].dow:
            raise DataContractError(f"harmonized row {iso}: calendar weekday mismatch")
    years = sorted({r.year for r in by_iso.values()})
    if years != HARMONIZED_YEARS:
        raise DataContractError(f"harmonized years {years} != {HARMONIZED_YEARS}")
    logger.info(
        f"harmonized series: CDC<=1999 rows={len(cdc_part)}, SSA>=2000 rows={len(ssa_part)}, "
        f"dates={len(ids)}, range {ids[0]}..{ids[-1]}"
    )
    return {
        "ids": ids,
        "by_iso": by_iso,
        "rows": [by_iso[i] for i in ids],
        "cdc_rows_used": len(cdc_part),
        "ssa_rows_used": len(ssa_part),
        "n_dates": len(ids),
        "first_iso": ids[0],
        "last_iso": ids[-1],
        "years": years,
        "fingerprint": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
    }


def source_of_year(year: int) -> str:
    return "CDC_NCHS" if year <= CDC_HARMONIZED_MAX_YEAR else "SSA"


def year_rows(harm: dict[str, Any], year: int) -> list[DailyRow]:
    """Rows of one harmonized year, sorted by calendar date (month, day)."""
    rows = [r for r in harm["rows"] if r.year == year]
    rows.sort(key=lambda r: (r.month, r.day))
    if not rows:
        raise DataContractError(f"no harmonized rows for year {year}")
    # full contiguous calendar coverage from Jan 1 to Dec 31
    start, end = dt.date(year, 1, 1), dt.date(year, 12, 31)
    expected = {start + dt.timedelta(days=i) for i in range((end - start).days + 1)}
    got = {dt.date(r.year, r.month, r.day) for r in rows}
    if got != expected:
        raise DataContractError(f"year {year}: {len(rows)} rows do not cover every calendar date")
    return rows


def dow_counts(rows: list[DailyRow]) -> dict[int, int]:
    return {d: sum(1 for r in rows if r.dow == d) for d in range(1, 8)}


def dow_arrays(rows: list[DailyRow]) -> dict[int, np.ndarray]:
    """Birth counts per weekday dow in calendar-date order."""
    return {
        d: np.array([float(r.births) for r in rows if r.dow == d], dtype=np.float64)
        for d in range(1, 8)
    }


def basic_year_stats(rows: list[DailyRow]) -> dict[str, Any]:
    """Observed totals, per-weekday means, pooled weekday/weekend means and gap G."""
    counts = dow_counts(rows)
    totals = {d: sum(r.births for r in rows if r.dow == d) for d in range(1, 8)}
    means = {d: totals[d] / counts[d] if counts[d] else float("nan") for d in range(1, 8)}
    n_dates = len(rows)
    n_weekdays = sum(counts[d] for d in WEEKDAYS)
    n_weekends = sum(counts[d] for d in WEEKEND)
    weekday_total = sum(totals[d] for d in WEEKDAYS)
    weekend_total = sum(totals[d] for d in WEEKEND)
    total_births = weekday_total + weekend_total
    W = weekday_total / n_weekdays
    E = weekend_total / n_weekends
    G = 100.0 * (W - E) / W
    weekday_vals = np.array([float(r.births) for r in rows if r.dow in WEEKDAYS], dtype=np.float64)
    weekend_vals = np.array([float(r.births) for r in rows if r.dow in WEEKEND], dtype=np.float64)
    return {
        "year": rows[0].year,
        "source": source_of_year(rows[0].year),
        "n_dates": n_dates,
        "n_weekdays": n_weekdays,
        "n_weekends": n_weekends,
        "counts_by_dow": {str(d): int(counts[d]) for d in range(1, 8)},
        "totals_by_dow": {str(d): int(totals[d]) for d in range(1, 8)},
        "means_by_dow": {str(d): float(means[d]) for d in range(1, 8)},
        "weekday_total": int(weekday_total),
        "weekend_total": int(weekend_total),
        "total_births": int(total_births),
        "W": float(W),
        "E": float(E),
        "G_pct": float(G),
        "weekday_weekend_ratio_W_over_E": float(W / E),
        "weekday_sd_ddof0": float(np.std(weekday_vals, ddof=0)),
        "weekday_sd_ddof1": float(np.std(weekday_vals, ddof=1)),
        "weekend_sd_ddof0": float(np.std(weekend_vals, ddof=0)),
        "weekend_sd_ddof1": float(np.std(weekend_vals, ddof=1)),
    }


def annual_series(harm: dict[str, Any]) -> list[dict[str, Any]]:
    """21 descriptive annual rows (1994-2014) from the harmonized CDC-1994-1999 + SSA-2000-2014 series."""
    out: list[dict[str, Any]] = []
    for year in HARMONIZED_YEARS:
        stats = basic_year_stats(year_rows(harm, year))
        out.append(stats)
    if len(out) != 21:
        raise DataContractError(f"annual series has {len(out)} rows != 21")
    if out[0]["G_pct"] != out[0]["G_pct"]:  # pragma: no cover - NaN guard
        raise DataContractError("annual series contains NaN")
    return out


def _map_from_table(table: ValidatedTable) -> dict[str, DailyRow]:
    return {r.iso: r for r in table.rows}


def overlap_calibration(cdc: ValidatedTable, ssa: ValidatedTable) -> dict[str, Any]:
    """CDC-SSA overlap 2000-2003 on 1,461 shared dates; calibration only, never used in series."""
    cdc_map = _map_from_table(cdc)
    ssa_map = _map_from_table(ssa)
    shared = sorted(set(cdc_map) & set(ssa_map))
    if len(shared) != EXPECTED_OVERLAP_ROWS:
        raise DataContractError(f"overlap has {len(shared)} shared dates != {EXPECTED_OVERLAP_ROWS}")
    if shared[0] != "2000-01-01" or shared[-1] != "2003-12-31":
        raise DataContractError(f"overlap range {shared[0]}..{shared[-1]} != 2000-01-01..2003-12-31")
    dow_mismatch = 0
    daily_abs_diffs: list[float] = []
    for iso in shared:
        rc = cdc_map[iso]
        rs = ssa_map[iso]
        if rc.dow != rs.dow:
            dow_mismatch += 1
        daily_abs_diffs.append(abs(float(rc.births) - float(rs.births)))
    if dow_mismatch != 0:
        raise DataContractError(f"overlap weekday labels disagree on {dow_mismatch} dates")

    rows_by_year_cdc: dict[int, list[DailyRow]] = {}
    rows_by_year_ssa: dict[int, list[DailyRow]] = {}
    for y in OVERLAP_YEARS:
        rows_by_year_cdc[y] = [cdc_map[i] for i in shared if i[:4] == str(y)]
        rows_by_year_ssa[y] = [ssa_map[i] for i in shared if i[:4] == str(y)]
        if len(rows_by_year_cdc[y]) != len(rows_by_year_ssa[y]):
            raise DataContractError(f"overlap year {y}: row count mismatch between sources")

    cal_rows: list[dict[str, Any]] = []
    for y in OVERLAP_YEARS:
        rc_rows = rows_by_year_cdc[y]
        rs_rows = rows_by_year_ssa[y]

        def pooled(rows: list[DailyRow]) -> tuple[float, float, float]:
            wvals = np.array([float(r.births) for r in rows if r.dow in WEEKDAYS], dtype=np.float64)
            evals = np.array([float(r.births) for r in rows if r.dow in WEEKEND], dtype=np.float64)
            W = float(wvals.mean())
            E = float(evals.mean())
            return W, E, 100.0 * (W - E) / W

        Wc, Ec, Gc = pooled(rc_rows)
        Ws, Es, Gs = pooled(rs_rows)
        diffs = [abs(float(c.births) - float(s.births))
                 for c, s in zip(rc_rows, rs_rows)]
        cal_rows.append({
            "year": y,
            "n_shared_dates": len(rc_rows),
            "n_weekday_dates": sum(1 for r in rc_rows if r.dow in WEEKDAYS),
            "n_weekend_dates": sum(1 for r in rc_rows if r.dow in WEEKEND),
            "cdc_weekday_mean": Wc, "cdc_weekend_mean": Ec,
            "cdc_gap_pct": Gc,
            "ssa_weekday_mean": Ws, "ssa_weekend_mean": Es,
            "ssa_gap_pct": Gs,
            "gap_diff_ssa_minus_cdc_pp": Gs - Gc,
            "mean_abs_daily_birth_diff": float(np.mean(diffs)),
            "max_abs_daily_birth_diff": float(np.max(diffs)),
        })
    diffs_pp = [r["gap_diff_ssa_minus_cdc_pp"] for r in cal_rows]
    lo_bound = min(diffs_pp)
    hi_bound = max(diffs_pp)
    window_lo = OVERLAP_CALIBRATION_DIFF_WINDOW_PP[0] - OVERLAP_CALIBRATION_DIFF_TOL_PP
    window_hi = OVERLAP_CALIBRATION_DIFF_WINDOW_PP[1] + OVERLAP_CALIBRATION_DIFF_TOL_PP
    within = all(window_lo <= d <= window_hi for d in diffs_pp)
    logger.info(
        f"overlap calibration: shared dates={len(shared)}, dow mismatches=0, "
        f"SSA-CDC gap diffs pp={[round(d, 6) for d in diffs_pp]}, window={OVERLAP_CALIBRATION_DIFF_WINDOW_PP}, within={within}"
    )
    return {
        "years": OVERLAP_YEARS,
        "n_shared_dates": len(shared),
        "first_iso": shared[0],
        "last_iso": shared[-1],
        "dow_mismatch_count": dow_mismatch,
        "mean_abs_daily_birth_diff_all": float(np.mean(daily_abs_diffs)),
        "max_abs_daily_birth_diff_all": float(np.max(daily_abs_diffs)),
        "gap_diff_min_pp": lo_bound,
        "gap_diff_max_pp": hi_bound,
        "gap_diff_window_pp": list(OVERLAP_CALIBRATION_DIFF_WINDOW_PP),
        "gap_diff_tolerance_pp": OVERLAP_CALIBRATION_DIFF_TOL_PP,
        "gap_diff_within_window_with_tolerance": bool(within),
        "rows": cal_rows,
        "note": "calibration only; harmonized series uses CDC<=1999 and SSA>=2000, never CDC overlap rows",
    }
