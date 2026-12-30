"""Observed federal holiday rules and holiday-excluded descriptive profiles.

Holiday exclusion is secondary and descriptive only (no bootstrap interval or verdict effect).
Rules follow HOLIDAY_RULES_TEXT: actual holiday date, plus a Monday substitute only when the
holiday falls on Sunday (Jul 4 or Nov 11); Saturday holidays remain on their actual date.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from src.config import DOW_NAMES, HOLIDAY_RULES_TEXT, WEEKDAYS, WEEKEND
from src.data_io import DailyRow, dow_counts


# ---------------------------------------------------------------------------
# Holiday dates from the shared rule (observed federal holidays; Sunday->Monday
# substitutes only).  Used descriptively for the holiday-excluded table.
# ---------------------------------------------------------------------------
def _nth_weekday_of_month(year: int, month: int, weekday: int, nth: int) -> dt.date:
    count = 0
    cur = dt.date(year, month, 1)
    while cur.month == month:
        if cur.weekday() == weekday:
            count += 1
            if count == nth:
                return cur
        cur += dt.timedelta(days=1)
    raise ValueError(f"nth weekday {nth} not found in {year}-{month}")


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    cur = dt.date(year, month, 1)
    last = None
    while cur.month == month:
        if cur.weekday() == weekday:
            last = cur
        cur += dt.timedelta(days=1)
    if last is None:
        raise ValueError(f"no weekday {weekday} in {year}-{month}")
    return last


def _first_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    cur = dt.date(year, month, 1)
    while cur.month == month:
        if cur.weekday() == weekday:
            return cur
        cur += dt.timedelta(days=1)
    raise ValueError(f"no weekday {weekday} in {year}-{month}")


def holidays_for_year(year: int) -> list[dict[str, Any]]:
    """Observed federal holiday dates for a year under HOLIDAY_RULES_TEXT.

    Actual date plus a Monday substitute when the falling date is Sunday (Jul 4 or Nov 11).
    Saturday holidays remain on their actual date (no Friday substitute).
    """
    items: list[tuple[str, dt.date]] = [
        ("New Year's Day", dt.date(year, 1, 1)),
        ("Martin Luther King Jr. Day (3rd Mon Jan)", _nth_weekday_of_month(year, 1, 0, 3)),
        ("Washington's Birthday (3rd Mon Feb)", _nth_weekday_of_month(year, 2, 0, 3)),
        ("Memorial Day (last Mon May)", _last_weekday_of_month(year, 5, 0)),
    ]
    indep = dt.date(year, 7, 4)
    items.append(("Independence Day", indep))
    if indep.weekday() == 6:  # Sunday -> Monday substitute
        items.append(("Independence Day observed Monday", dt.date(year, 7, 5)))
    items.append(("Labor Day (1st Mon Sep)", _first_weekday_of_month(year, 9, 0)))
    items.append(("Columbus Day (2nd Mon Oct)", _nth_weekday_of_month(year, 10, 0, 2)))
    vet = dt.date(year, 11, 11)
    items.append(("Veterans Day", vet))
    if vet.weekday() == 6:  # Sunday -> Monday substitute
        items.append(("Veterans Day observed Monday", dt.date(year, 11, 12)))
    items.append(("Thanksgiving (4th Thu Nov)", _nth_weekday_of_month(year, 11, 3, 4)))
    items.append(("Christmas Day", dt.date(year, 12, 25)))
    out = []
    for name, date in items:
        dow = date.weekday() + 1
        out.append({
            "name": name, "iso": date.isoformat(), "year": date.year,
            "month": date.month, "day": date.day, "dow": dow, "weekday": DOW_NAMES[dow],
        })
    # sanity: expected counts by rule (2010: 11 dates, 2014: 10 dates, 2009: 10 dates)
    if len(out) != len({d["iso"] for d in out}):
        raise ValueError(f"holiday list for {year} contains duplicate dates")
    return out


def holiday_exclusion_profile(rows_by_year: dict[int, list[DailyRow]]) -> dict[int, dict[str, Any]]:
    """Descriptive holiday-excluded weekday profile, gap and removed counts for each year."""
    out: dict[int, dict[str, Any]] = {}
    for year, rows in rows_by_year.items():
        hols = holidays_for_year(year)
        hset = {(h["month"], h["day"]) for h in hols}
        removed = [r for r in rows if (r.month, r.day) in hset]
        if len(removed) != len(hols):
            raise ValueError(f"holiday removal {year}: matched {len(removed)} rows != {len(hols)} holidays")
        kept = [r for r in rows if (r.month, r.day) not in hset]
        counts = dow_counts(kept)
        totals = {d: sum(r.births for r in kept if r.dow == d) for d in range(1, 8)}
        means = {d: totals[d] / counts[d] for d in range(1, 8)}
        wvals = np.array([float(r.births) for r in kept if r.dow in WEEKDAYS], dtype=np.float64)
        evals = np.array([float(r.births) for r in kept if r.dow in WEEKEND], dtype=np.float64)
        W = float(wvals.mean())
        E = float(evals.mean())
        rem_weekday = sum(1 for r in removed if r.dow in WEEKDAYS)
        rem_weekend = sum(1 for r in removed if r.dow in WEEKEND)
        out[year] = {
            "year": year,
            "holidays_removed": len(hols),
            "removed_weekday_count": rem_weekday,
            "removed_weekend_count": rem_weekend,
            "removed_total_count": len(removed),
            "holiday_dates": hols,
            "kept_n_dates": len(kept),
            "kept_n_weekdays": sum(counts[d] for d in WEEKDAYS),
            "kept_n_weekends": sum(counts[d] for d in WEEKEND),
            "kept_counts_by_dow": {str(d): int(counts[d]) for d in range(1, 8)},
            "kept_totals_by_dow": {str(d): int(totals[d]) for d in range(1, 8)},
            "kept_means_by_dow": {str(d): float(means[d]) for d in range(1, 8)},
            "kept_weekday_total": int(sum(totals[d] for d in WEEKDAYS)),
            "kept_weekend_total": int(sum(totals[d] for d in WEEKEND)),
            "kept_W": W, "kept_E": E, "kept_G_pct": float(100.0 * (W - E) / W),
        }
    return out


def holiday_weekday_changes(rows_by_year: dict[int, list[DailyRow]],
                            base_year: int, end_year: int) -> dict[str, Any]:
    """Holiday-excluded weekday percent changes and gap change, point-only descriptive."""
    prof = holiday_exclusion_profile({base_year: rows_by_year[base_year],
                                     end_year: rows_by_year[end_year]})
    b, e = prof[base_year], prof[end_year]
    point_changes: dict[int, float] = {}
    for d in range(1, 8):
        m0 = b["kept_means_by_dow"][str(d)]
        m1 = e["kept_means_by_dow"][str(d)]
        point_changes[d] = float(100.0 * (m1 - m0) / m0)
    delta_gap = float(e["kept_G_pct"] - b["kept_G_pct"])
    weekday_pct = float(100.0 * (e["kept_W"] / b["kept_W"] - 1.0))
    weekend_pct = float(100.0 * (e["kept_E"] / b["kept_E"] - 1.0))
    return {
        "base_year": base_year, "end_year": end_year,
        "profiles": {str(base_year): b, str(end_year): e},
        "point_changes_by_dow": {str(d): point_changes[d] for d in range(1, 8)},
        "day_names": {str(d): DOW_NAMES[d] for d in range(1, 8)},
        "gap_base_pct": b["kept_G_pct"], "gap_end_pct": e["kept_G_pct"],
        "gap_delta_pp": delta_gap,
        "weekday_mean_pct_change": weekday_pct, "weekend_mean_pct_change": weekend_pct,
        "note": "descriptive point-only holiday-excluded table; no bootstrap interval or verdict effect",
    }
