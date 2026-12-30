"""Stratified bootstrap resampling: day-level (primary) and seven-day-block sensitivity.

Resampling order is fixed by the plan with a fresh np.random.default_rng(12345)
per method: for each year in (2010, 2014), then weekday dow 1..7 (Monday..Sunday).
Every weekday's date count is preserved: day-level draws `n` dates with replacement
from that weekday's n dates (52 or 53); block-level draws 52 complete seven-day
blocks with replacement and keeps the fixed trailing single day of the 365-day year.
Grouped statistics use the same weekday-mean draw arrays weighted by actual date counts.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any

import numpy as np
from loguru import logger

from src.config import B, DOW_NAMES, GROUP_DOWS, SEED, WEEKDAYS, WEEKEND

Row = tuple[int, int, int, int, int]


def day_level_resample(
    by_year_rows: dict[int, list[Row]],
    years: tuple[int, int],
    seed: int = SEED,
    n_draws: int = B,
) -> dict[str, Any]:
    """Date-level stratified bootstrap within each year and weekday.

    Random order: for y in years (caller passes (2010, 2014) for the primary
    comparison), for dow in 1..7, rng.integers(0, n, size=(n_draws, n)) once per
    (year, weekday). Resampled weekday means mboot[y, dow] have shape (n_draws,).
    """
    rng = np.random.default_rng(seed)
    y0, y1 = years
    mboot: dict[tuple[int, int], np.ndarray] = {}
    n_by: dict[tuple[int, int], int] = {}
    counts_by_year: dict[str, dict[str, int]] = {}
    for y in years:
        rows_y = sorted(by_year_rows[y], key=lambda r: (r[1], r[2]))
        counts = {d: 0 for d in range(1, 8)}
        for r in rows_y:
            counts[r[3]] += 1
        counts_by_year[str(y)] = {str(d): int(c) for d, c in counts.items()}
        for dow in range(1, 8):
            arr = np.array([r[4] for r in rows_y if r[3] == dow], dtype=np.float64)
            n = int(arr.size)
            if n == 0:
                raise ValueError(f"day_level_resample: year {y} weekday {dow} has no dates")
            n_by[(y, dow)] = n
            idx = rng.integers(0, n, size=(n_draws, n))  # [0, n) default endpoint=False
            mboot[(y, dow)] = arr[idx].mean(axis=1)

    # Observed per-date means and percent-change point estimates
    means: dict[tuple[int, int], float] = {}
    for y in years:
        rows_y = sorted(by_year_rows[y], key=lambda r: (r[1], r[2]))
        for dow in range(1, 8):
            vals = [r[4] for r in rows_y if r[3] == dow]
            means[(y, dow)] = float(np.mean(np.asarray(vals, dtype=np.float64)))

    points_dow = {
        dow: float(100.0 * (means[(y1, dow)] - means[(y0, dow)]) / means[(y0, dow)])
        for dow in range(1, 8)
    }
    draws: dict[tuple[str, str], np.ndarray] = {}
    for dow in range(1, 8):
        draws[("weekday", str(dow))] = (
            100.0 * (mboot[(y1, dow)] - mboot[(y0, dow)]) / mboot[(y0, dow)]
        )

    # Combined groups: weighted by the actual date counts of each weekday in that year.
    points_group: dict[str, float] = {}
    m_group_y: dict[str, dict[int, np.ndarray]] = {}
    for g, ds in GROUP_DOWS.items():
        num0 = sum(n_by[(y0, d)] for d in ds)
        num1 = sum(n_by[(y1, d)] for d in ds)
        m0 = sum(mboot[(y0, d)] * n_by[(y0, d)] for d in ds) / num0
        m1 = sum(mboot[(y1, d)] * n_by[(y1, d)] for d in ds) / num1
        m_group_y[g] = {y0: m0, y1: m1}
        pd = 100.0 * (m1 - m0) / m0
        draws[("group", g)] = pd
        # Direct observed point: total births on group dates / number of group dates.
        rows0 = sorted(by_year_rows[y0], key=lambda r: (r[1], r[2]))
        rows1 = sorted(by_year_rows[y1], key=lambda r: (r[1], r[2]))
        obs0 = sum(r[4] for r in rows0 if r[3] in ds) / num0
        obs1 = sum(r[4] for r in rows1 if r[3] in ds) / num1
        points_group[g] = float(100.0 * (obs1 - obs0) / obs0)

    # Gap G_y = 100*(W_y-E_y)/W_y draws from the same weekday/weekend mean draws.
    G_draws: dict[int, np.ndarray] = {}
    for y in years:
        Wd = m_group_y["weekday"][y]
        Ed = m_group_y["weekend"][y]
        G_draws[y] = 100.0 * (Wd - Ed) / Wd
    gap_change_draws = G_draws[y0] - G_draws[y1]   # G(y0) - G(y1)
    gap_rise_draws = G_draws[y1] - G_draws[y0]     # G(y1) - G(y0)
    draws[("gap", "gap_change_points")] = gap_change_draws
    draws[("gap", "gap_rise_points")] = gap_rise_draws

    # Gap point estimates from observed means (should equal group-level means).
    rows0 = sorted(by_year_rows[y0], key=lambda r: (r[1], r[2]))
    rows1 = sorted(by_year_rows[y1], key=lambda r: (r[1], r[2]))
    W0 = float(np.mean([r[4] for r in rows0 if r[3] in WEEKDAYS]))
    E0 = float(np.mean([r[4] for r in rows0 if r[3] in WEEKEND]))
    W1 = float(np.mean([r[4] for r in rows1 if r[3] in WEEKDAYS]))
    E1 = float(np.mean([r[4] for r in rows1 if r[3] in WEEKEND]))
    G0 = 100.0 * (W0 - E0) / W0
    G1 = 100.0 * (W1 - E1) / W1

    logger.info(
        f"day-level resample done: seed={seed}, B={n_draws}, years={years}, "
        f"gap_change_point={G0 - G1:.4f} pts"
    )
    return {
        "method": "day_level",
        "years": [int(y0), int(y1)],
        "seed": int(seed),
        "B": int(n_draws),
        "n_by_year_dow": {str(y): {str(d): int(n_by[(y, d)]) for d in range(1, 8)} for y in years},
        "counts_by_year_dow": counts_by_year,
        "mboot": mboot,
        "points_dow": points_dow,
        "points_group": points_group,
        "gap_point_G_by_year": {str(y0): float(G0), str(y1): float(G1)},
        "gap_change_points": float(G0 - G1),
        "gap_rise_points": float(G1 - G0),
        "draws": draws,
        "rng_note": "numpy.random.default_rng(seed); rng.integers(0, n, size=(B, n)) in order year0, year1 then dow 1..7",
    }


def _block_structure(year: int, rows: list[Row]) -> dict[str, Any]:
    """Build 52 consecutive seven-day blocks + fixed Dec 31 leftover for a 365-day year."""
    rows_sorted = sorted(rows, key=lambda r: (r[1], r[2]))
    if len(rows_sorted) != 365:
        raise ValueError(
            f"seven-day-block resampling is defined for the 365-day years 2010 and 2014 only; "
            f"year {year} has {len(rows_sorted)} rows (leap-year block layout is not used in this piece)"
        )
    jan1_ord = dt.date(year, 1, 1).toordinal()
    for i, r in enumerate(rows_sorted):
        yy, mm, dd, dow, _ = r
        if yy != year:
            raise ValueError(f"block structure: row year {yy} != {year}")
        d = dt.date(yy, mm, dd)
        if d.toordinal() != jan1_ord + i:
            raise ValueError(f"block structure: date {d} is not calendar position {i + 1} of {year}")
        if d.weekday() + 1 != dow:
            raise ValueError(f"block structure: calendar mismatch at {d} (row dow {dow})")
    n_blocks = 52
    block_val = np.zeros((n_blocks, 7), dtype=np.float64)
    for k in range(n_blocks):
        seen: list[int] = []
        for j in range(7):
            r = rows_sorted[7 * k + j]
            dow = r[3]
            seen.append(dow)
            block_val[k, dow - 1] = float(r[4])
        if sorted(seen) != list(range(1, 8)):
            raise ValueError(f"block {k} of {year} does not contain each weekday once: {seen}")
    leftover_row = rows_sorted[364]
    trailing_dow = leftover_row[3]
    leftover_value = float(leftover_row[4])
    counts = {d: 0 for d in range(1, 8)}
    for r in rows_sorted:
        counts[r[3]] += 1
    expected_counts = {d: (53 if d == trailing_dow else 52) for d in range(1, 8)}
    if counts != expected_counts:
        raise ValueError(f"block structure {year}: weekday counts {counts} != {expected_counts} (trailing dow {trailing_dow})")
    return {
        "year": int(year),
        "n_blocks": n_blocks,
        "block_length": 7,
        "n_complete_block_days": 364,
        "leftover_days": 1,
        "leftover_date": f"{year:04d}-{leftover_row[1]:02d}-{leftover_row[2]:02d}",
        "trailing_dow": int(trailing_dow),
        "trailing_weekday": DOW_NAMES[trailing_dow],
        "leftover_value": leftover_value,
        "weekday_counts_by_dow": {str(d): int(c) for d, c in counts.items()},
        "block_val_shape": [n_blocks, 7],
        "every_block_has_all_seven_weekdays_once": True,
        "first_block_first_date": f"{year:04d}-{rows_sorted[0][1]:02d}-{rows_sorted[0][2]:02d}",
        "last_full_block_last_date": f"{year:04d}-{rows_sorted[363][1]:02d}-{rows_sorted[363][2]:02d}",
    }


def block_level_resample(
    by_year_rows: dict[int, list[Row]],
    years: tuple[int, int],
    seed: int = SEED,
    n_draws: int = B,
) -> dict[str, Any]:
    """Seven-day-block bootstrap: resample complete blocks within each year.

    Order: fresh rng per method; for y in years (2010, 2014), for dow 1..7,
    rng.integers(0, 52, size=(B, 52)) -> sampled block sums; the trailing weekday
    gets the fixed leftover Dec 31 value added and denominator 53, all others 52.
    """
    rng = np.random.default_rng(seed)
    y0, y1 = years
    mboot: dict[tuple[int, int], np.ndarray] = {}
    n_by: dict[tuple[int, int], int] = {}
    infos: dict[str, Any] = {}
    for y in years:
        info = _block_structure(y, by_year_rows[y])
        infos[str(y)] = info
        bv = np.zeros((52, 7), dtype=np.float64)
        rows_sorted = sorted(by_year_rows[y], key=lambda r: (r[1], r[2]))
        for k in range(52):
            for j in range(7):
                r = rows_sorted[7 * k + j]
                bv[k, r[3] - 1] = float(r[4])
        trailing = info["trailing_dow"]
        leftover_val = info["leftover_value"]
        counts = {int(d): int(c) for d, c in info["weekday_counts_by_dow"].items()}
        for dow in range(1, 8):
            arr = bv[:, dow - 1]
            idx = rng.integers(0, 52, size=(n_draws, 52))
            sampled_sum = arr[idx].sum(axis=1)
            num = 53 if dow == trailing else 52
            if num != counts[dow]:
                raise ValueError(f"block resample {y} dow {dow}: num {num} != count {counts[dow]}")
            n_by[(y, dow)] = num
            mboot[(y, dow)] = (sampled_sum + (leftover_val if dow == trailing else 0.0)) / num

    points_dow: dict[int, float] = {}
    draws: dict[tuple[str, str], np.ndarray] = {}
    rows0 = sorted(by_year_rows[y0], key=lambda r: (r[1], r[2]))
    rows1 = sorted(by_year_rows[y1], key=lambda r: (r[1], r[2]))
    for dow in range(1, 8):
        m0 = float(np.mean(np.asarray([r[4] for r in rows0 if r[3] == dow], dtype=np.float64)))
        m1 = float(np.mean(np.asarray([r[4] for r in rows1 if r[3] == dow], dtype=np.float64)))
        points_dow[dow] = float(100.0 * (m1 - m0) / m0)
        draws[("weekday", str(dow))] = 100.0 * (mboot[(y1, dow)] - mboot[(y0, dow)]) / mboot[(y0, dow)]

    points_group: dict[str, float] = {}
    m_group_y: dict[str, dict[int, np.ndarray]] = {}
    group_counts: dict[str, dict[str, int]] = {}
    for g, ds in GROUP_DOWS.items():
        num0 = sum(n_by[(y0, d)] for d in ds)
        num1 = sum(n_by[(y1, d)] for d in ds)
        obs_num0 = sum(1 for r in rows0 if r[3] in ds)
        obs_num1 = sum(1 for r in rows1 if r[3] in ds)
        if num0 != obs_num0 or num1 != obs_num1:
            raise ValueError(f"block group counts mismatch {g}: resampled {num0}/{num1} vs observed {obs_num0}/{obs_num1}")
        group_counts[g] = {"n0": int(num0), "n1": int(num1)}
        m0 = sum(mboot[(y0, d)] * n_by[(y0, d)] for d in ds) / num0
        m1 = sum(mboot[(y1, d)] * n_by[(y1, d)] for d in ds) / num1
        m_group_y[g] = {y0: m0, y1: m1}
        draws[("group", g)] = 100.0 * (m1 - m0) / m0
        obs0 = sum(r[4] for r in rows0 if r[3] in ds) / obs_num0
        obs1 = sum(r[4] for r in rows1 if r[3] in ds) / obs_num1
        points_group[g] = float(100.0 * (obs1 - obs0) / obs0)

    G_draws: dict[int, np.ndarray] = {}
    for y in years:
        Wd = m_group_y["weekday"][y]
        Ed = m_group_y["weekend"][y]
        G_draws[y] = 100.0 * (Wd - Ed) / Wd
    draws[("gap", "gap_change_points")] = G_draws[y0] - G_draws[y1]
    draws[("gap", "gap_rise_points")] = G_draws[y1] - G_draws[y0]

    W0 = float(np.mean([r[4] for r in rows0 if r[3] in WEEKDAYS]))
    E0 = float(np.mean([r[4] for r in rows0 if r[3] in WEEKEND]))
    W1 = float(np.mean([r[4] for r in rows1 if r[3] in WEEKDAYS]))
    E1 = float(np.mean([r[4] for r in rows1 if r[3] in WEEKEND]))
    G0 = 100.0 * (W0 - E0) / W0
    G1 = 100.0 * (W1 - E1) / W1
    logger.info(
        f"block-level resample done: seed={seed}, B={n_draws}, years={years}, "
        f"trailing dows={[infos[str(y)]['trailing_dow'] for y in years]}, gap_change_point={G0 - G1:.4f}"
    )
    return {
        "method": "seven_day_block",
        "years": [int(y0), int(y1)],
        "seed": int(seed),
        "B": int(n_draws),
        "n_by_year_dow": {str(y): {str(d): int(n_by[(y, d)]) for d in range(1, 8)} for y in years},
        "block_info": infos,
        "mboot": mboot,
        "points_dow": points_dow,
        "points_group": points_group,
        "group_counts": group_counts,
        "gap_point_G_by_year": {str(y0): float(G0), str(y1): float(G1)},
        "gap_change_points": float(G0 - G1),
        "gap_rise_points": float(G1 - G0),
        "draws": draws,
        "rng_note": "fresh numpy.random.default_rng(seed); rng.integers(0, 52, size=(B, 52)) in order year0, year1 then dow 1..7",
    }


def summarize_draws(draws: np.ndarray, point: float | None = None) -> dict[str, Any]:
    """Report median, 95% percentile interval, bootstrap SE (ddof=1) and tail probabilities."""
    arr = np.asarray(draws, dtype=np.float64)
    finite = bool(np.isfinite(arr).all())
    n = int(arr.size)
    if n == 0:
        raise ValueError("summarize_draws: empty draws")
    lo, hi = np.percentile(arr, [2.5, 97.5])
    out: dict[str, Any] = {
        "n_draws": n,
        "finite": finite,
        "nan_count": int(np.isnan(arr).sum()) if finite else int(np.isnan(arr).sum()),
        "median": float(np.median(arr)),
        "ci_low_95": float(lo),
        "ci_high_95": float(hi),
        "bootstrap_se": float(np.std(arr, ddof=1)),
        "prob_gt_zero": float(np.mean(arr > 0.0)),
        "prob_lt_zero": float(np.mean(arr < 0.0)),
        "prob_le_minus_2pct": float(np.mean(arr <= -2.0)),
        "prob_ge_plus_2pct": float(np.mean(arr >= 2.0)),
        "prob_ge_plus_1pt": float(np.mean(arr >= 1.0)),
        "draw_min": float(np.min(arr)),
        "draw_max": float(np.max(arr)),
    }
    if point is not None:
        out["point_estimate"] = float(point)
        out["point_in_interval"] = bool(lo <= point <= hi)
    return out


def collect_stats(res: dict[str, Any], point_estimates: dict[Any, float] | None = None) -> dict[str, Any]:
    """Summarize every weekday, group and gap draw plus attach point estimates."""
    stats: dict[str, Any] = {"weekday": {}, "group": {}, "gap": {}}
    pd = res["points_dow"] if point_estimates is None else point_estimates.get("weekday", res["points_dow"])
    pg = res["points_group"] if point_estimates is None else point_estimates.get("group", res["points_group"])
    for dow in range(1, 8):
        s = summarize_draws(res["draws"][("weekday", str(dow))], pd[dow])
        s["dow"] = int(dow)
        s["weekday"] = DOW_NAMES[dow]
        s["n_dates_year0"] = int(res["n_by_year_dow"][str(res["years"][0])][str(dow)])
        s["n_dates_year1"] = int(res["n_by_year_dow"][str(res["years"][1])][str(dow)])
        stats["weekday"][str(dow)] = s
    for g, ds in GROUP_DOWS.items():
        s = summarize_draws(res["draws"][("group", g)], pg[g])
        s["group"] = g
        s["dows"] = list(ds)
        if "group_counts" in res:
            s["n_dates_year0"] = int(res["group_counts"][g]["n0"])
            s["n_dates_year1"] = int(res["group_counts"][g]["n1"])
        else:
            s["n_dates_year0"] = int(sum(int(res["n_by_year_dow"][str(res["years"][0])][str(d)]) for d in ds))
            s["n_dates_year1"] = int(sum(int(res["n_by_year_dow"][str(res["years"][1])][str(d)]) for d in ds))
        stats["group"][g] = s
    for key in ("gap_change_points", "gap_rise_points"):
        pt = float(res[key])
        s = summarize_draws(res["draws"][("gap", key)], pt)
        s["gap_key"] = key
        s["unit"] = "percentage points (G_pct difference)"
        stats["gap"][key] = s
    return stats


def _make_toy_rows(year: int, dow_values: dict[int, float]) -> list[Row]:
    """365-day calendar rows with constant births per weekday (dow_values)."""
    rows: list[Row] = []
    d = dt.date(year, 1, 1)
    end = dt.date(year, 12, 31)
    while d <= end:
        dow = d.weekday() + 1
        rows.append((year, d.month, d.day, dow, dow_values[dow]))
        d += dt.timedelta(days=1)
    if len(rows) != 365:
        raise ValueError(f"toy rows for {year}: {len(rows)} != 365")
    return rows


def _toy_expected_groups(rows_by_year: dict[int, list[Row]], values_by_year: dict[int, dict[int, float]]) -> dict[str, Any]:
    """Direct weighted group percent changes and gap fall for constant-by-weekday toy rows.

    Group combined means weight weekday means by actual date counts in each year, so
    even a constant-by-weekday toy has small nonzero group composition shifts because
    2010 has 53 Fridays while 2014 has 53 Wednesdays.
    """
    y0, y1 = sorted(rows_by_year.keys())
    counts: dict[int, dict[int, int]] = {}
    for y, rows in rows_by_year.items():
        c = {d: 0 for d in range(1, 8)}
        for r in rows:
            c[r[3]] += 1
        counts[y] = c

    def group_mean(y: int, ds: list[int]) -> float:
        c = counts[y]
        vals = values_by_year[y]
        num = sum(c[d] for d in ds)
        return sum(vals[d] * c[d] for d in ds) / num

    points_group: dict[str, float] = {}
    for g, ds in GROUP_DOWS.items():
        m0 = group_mean(y0, ds)
        m1 = group_mean(y1, ds)
        points_group[g] = float(100.0 * (m1 - m0) / m0)

    W0 = group_mean(y0, WEEKDAYS)
    E0 = group_mean(y0, WEEKEND)
    W1 = group_mean(y1, WEEKDAYS)
    E1 = group_mean(y1, WEEKEND)
    G0 = 100.0 * (W0 - E0) / W0
    G1 = 100.0 * (W1 - E1) / W1
    return {
        "points_by_group": points_group,
        "gap_change_points": float(G0 - G1),
        "G_by_year": {str(y0): float(G0), str(y1): float(G1)},
        "weighted_means_by_group": {
            g: {"year0": group_mean(y0, ds), "year1": group_mean(y1, ds)} for g, ds in GROUP_DOWS.items()
        },
    }


def run_toy_tests(seed: int = SEED, n_draws_toy: int = 20) -> dict[str, Any]:
    """Synthetic unit tests for both bootstrap functions before touching real data.

    Toy A: constant births by weekday with distinct weekday values (Monday..Sunday
          1000,1100,1200,1300,1400,500,400); any resample collapses to the point.
    Toy B: year 2014 Tuesday decreased 1100->1078 (-2.0%), Saturday raised 500->525 (+5.0%);
          signs and collapsed intervals must match the deterministic expectations.
    """
    base_values = {1: 1000.0, 2: 1100.0, 3: 1200.0, 4: 1300.0, 5: 1400.0, 6: 500.0, 7: 400.0}
    toy_constant = {2010: _make_toy_rows(2010, base_values), 2014: _make_toy_rows(2014, base_values)}
    altered_2014 = dict(base_values)
    altered_2014[2] = 1078.0   # Tuesday -2.0%
    altered_2014[6] = 525.0    # Saturday +5.0%
    toy_altered = {2010: _make_toy_rows(2010, base_values), 2014: _make_toy_rows(2014, altered_2014)}
    expected_const = _toy_expected_groups(toy_constant, {2010: base_values, 2014: base_values})
    expected_altered = _toy_expected_groups(toy_altered, {2010: base_values, 2014: altered_2014})

    TOL = 1e-9
    out: dict[str, Any] = {
        "toy_seed": int(seed),
        "toy_draws": int(n_draws_toy),
        "constant_values_by_dow": {str(d): float(v) for d, v in base_values.items()},
        "altered_2014_values_by_dow": {str(d): float(v) for d, v in altered_2014.items()},
        "expected_altered_pct_changes_by_dow": {"2": -2.0, "6": 5.0},
        "day_level": {},
        "block_level": {},
        "all_passed": False,
    }

    def _collapse_check(draws: dict[tuple[str, str], np.ndarray], points: dict[str, Any], tol: float = TOL) -> dict[str, Any]:
        """Verify every weekday/group percent-change draw collapses to its point value."""
        max_dev = 0.0
        shapes_ok = True
        keys_checked = 0
        for dow in range(1, 8):
            arr = draws[("weekday", str(dow))]
            shapes_ok &= (arr.shape == (n_draws_toy,))
            p = points["weekday"][str(dow)] if isinstance(points["weekday"], dict) else points["points_dow"][dow]
            dev = float(np.max(np.abs(arr - p)))
            max_dev = max(max_dev, dev)
            keys_checked += 1
        for g in GROUP_DOWS:
            arr = draws[("group", g)]
            shapes_ok &= (arr.shape == (n_draws_toy,))
            p = points["group"][g] if isinstance(points["group"], dict) else points["points_group"][g]
            dev = float(np.max(np.abs(arr - p)))
            max_dev = max(max_dev, dev)
            keys_checked += 1
        return {"keys_checked": keys_checked, "shapes_(20,)": bool(shapes_ok), "max_abs_deviation_from_point": max_dev,
                "collapse_within_1e-9": bool(max_dev <= tol)}

    def _shape_and_leak_check(res: dict[str, Any], expected_values: dict[int, float], years: tuple[int, int]) -> dict[str, Any]:
        shape_ok = True
        mean_dev_max = 0.0
        std_max = 0.0
        leak_detected = False
        seen_means: dict[int, float] = {}
        for y in years:
            for dow in range(1, 8):
                arr = res["mboot"][(y, dow)]
                shape_ok &= (arr.shape == (n_draws_toy,))
                m = float(np.mean(arr))
                s = float(np.std(arr))
                mean_dev_max = max(mean_dev_max, abs(m - expected_values[dow]))
                std_max = max(std_max, s)
                seen_means[dow] = m
        # distinct weekday values must be reproduced exactly (no cross-weekday leakage)
        distinct_ok = len(set(round(v, 9) for v in seen_means.values())) == 7
        return {
            "shapes_(20,)": bool(shape_ok), "mboot_mean_abs_dev_max": mean_dev_max,
            "mboot_resample_std_max": std_max, "means_equal_expected": bool(mean_dev_max <= TOL),
            "distinct_weekday_means_preserved_no_leak": bool(distinct_ok),
            "mboot_means_by_dow": {str(d): float(seen_means[d]) for d in range(1, 8)},
        }

    # ---------------- Toy A: constant by weekday (day level) ----------------
    resA_day = day_level_resample(toy_constant, (2010, 2014), seed=seed, n_draws=n_draws_toy)
    ptsA_day = {"weekday": {str(d): float(resA_day["points_dow"][d]) for d in range(1, 8)},
                "group": dict(resA_day["points_group"])}
    collA = _collapse_check(resA_day["draws"], ptsA_day)
    leakA = _shape_and_leak_check(resA_day, base_values, (2010, 2014))
    gapA_dev = float(np.max(np.abs(resA_day["draws"][("gap", "gap_change_points")] - resA_day["gap_change_points"])))
    gapA_point_dev = abs(resA_day["gap_change_points"] - expected_const["gap_change_points"])
    groupA_match = all(abs(resA_day["points_group"][g] - expected_const["points_by_group"][g]) <= TOL
                       for g in GROUP_DOWS)
    gapA_ok = bool(gapA_dev <= TOL and gapA_point_dev <= TOL)
    dayA_pass = bool(collA["collapse_within_1e-9"] and collA["shapes_(20,)"] and leakA["means_equal_expected"]
                     and leakA["shapes_(20,)"] and leakA["distinct_weekday_means_preserved_no_leak"] and gapA_ok
                     and all(abs(resA_day["points_dow"][d]) <= TOL for d in range(1, 8))
                     and groupA_match)
    out["day_level"]["constant_toy"] = {
        "resampling_order": resA_day["years"], "draws": n_draws_toy,
        "dow_point_estimates_all_zero_expected": True,
        "group_points_composition_weighted_expected": expected_const["points_by_group"],
        "percent_change_collapse": collA,
        "mboot_no_leak": leakA,
        "gap_change_collapse_to_expected": gapA_ok,
        "gap_change_expected": expected_const["gap_change_points"],
        "gap_change_observed": float(resA_day["gap_change_points"]),
        "gap_change_draw_collapse_max_dev": gapA_dev,
        "group_points": {g: float(v) for g, v in resA_day["points_group"].items()},
        "passed": dayA_pass,
    }

    # ---------------- Toy B: Tuesday -2%, Saturday +5% (day level) ----------------
    resB_day = day_level_resample(toy_altered, (2010, 2014), seed=seed, n_draws=n_draws_toy)
    ptsB_day = {"weekday": {str(d): float(resB_day["points_dow"][d]) for d in range(1, 8)},
                "group": dict(resB_day["points_group"])}
    collB = _collapse_check(resB_day["draws"], ptsB_day)
    # For year 2010 the mboot means should equal base_values; for year 2014 altered_2014.
    leakB2010 = _shape_and_leak_check({**resB_day, "mboot": {k: v for k, v in resB_day["mboot"].items() if k[0] == 2010}},
                              base_values, (2010,))
    leakB2014 = _shape_and_leak_check({**resB_day, "mboot": {k: v for k, v in resB_day["mboot"].items() if k[0] == 2014}},
                              altered_2014, (2014,))
    pB = ptsB_day["weekday"]
    # Composition-weighted group signs for this toy: Tue -2% is inside TTh and WTh (both
    # group point changes negative, small for WTh); Sat +5% is inside weekend (>0);
    # MonFri and weekday are slightly negative from the 53-Friday vs 53-Wednesday weighting;
    # gap fall is positive. All group points must equal independently computed expected values.
    signs_day = {
        "Tue_lt_0": pB["2"] < -TOL,
        "Sat_gt_0": pB["6"] > TOL,
        "Tue_equals_minus2": abs(pB["2"] - (-2.0)) <= TOL,
        "Sat_equals_plus5": abs(pB["6"] - 5.0) <= TOL,
        "other_weekdays_zero": all(abs(pB[str(d)]) <= TOL for d in (1, 3, 4, 5, 7)),
        "TTh_lt_0": ptsB_day["group"]["TTh"] < -TOL,
        "WTh_lt_0": ptsB_day["group"]["WTh"] < -TOL,
        "weekend_gt_0": ptsB_day["group"]["weekend"] > TOL,
        "MonFri_lt_0": ptsB_day["group"]["MonFri"] < -TOL,
        "weekday_lt_0": ptsB_day["group"]["weekday"] < -TOL,
        "gap_fall_gt_0": resB_day["gap_change_points"] > TOL,
        "group_points_match_independent_weighted_expected": all(
            abs(ptsB_day["group"][g] - expected_altered["points_by_group"][g]) <= TOL for g in GROUP_DOWS),
        "gap_fall_matches_independent_weighted_expected": abs(
            resB_day["gap_change_points"] - expected_altered["gap_change_points"]) <= TOL,
    }
    gapB_collapse = float(np.max(np.abs(resB_day["draws"][("gap", "gap_change_points")] - resB_day["gap_change_points"])))
    dayB_pass = bool(collB["collapse_within_1e-9"] and collB["shapes_(20,)"] and leakB2010["means_equal_expected"]
                     and leakB2014["means_equal_expected"] and leakB2014["distinct_weekday_means_preserved_no_leak"]
                     and all(signs_day.values()) and gapB_collapse <= TOL)
    out["day_level"]["altered_toy"] = {
        "points_by_weekday": {str(d): float(pB[str(d)]) for d in range(1, 8)},
        "points_by_group": {g: float(v) for g, v in ptsB_day["group"].items()},
        "expected_group_points_independent": expected_altered["points_by_group"],
        "gap_change_points": float(resB_day["gap_change_points"]),
        "expected_gap_change_independent": expected_altered["gap_change_points"],
        "percent_change_collapse": collB,
        "mboot_2010_matches_base": bool(leakB2010["means_equal_expected"] and leakB2010["distinct_weekday_means_preserved_no_leak"]),
        "mboot_2014_matches_altered": bool(leakB2014["means_equal_expected"] and leakB2014["distinct_weekday_means_preserved_no_leak"]),
        "sign_checks": signs_day,
        "gap_fall_draw_collapse_max_dev": gapB_collapse,
        "passed": dayB_pass,
    }

    # ---------------- Toy A: constant by weekday (seven-day block) ----------------
    resA_block = block_level_resample(toy_constant, (2010, 2014), seed=seed, n_draws=n_draws_toy)
    ptsA_block = {"weekday": {str(d): float(resA_block["points_dow"][d]) for d in range(1, 8)},
                  "group": dict(resA_block["points_group"])}
    collAb = _collapse_check(resA_block["draws"], ptsA_block)
    leakAb = _shape_and_leak_check(resA_block, base_values, (2010, 2014))
    infoAb = resA_block["block_info"]
    trailing_ok = bool(infoAb["2010"]["trailing_dow"] == 5 and infoAb["2010"]["trailing_weekday"] == "Friday"
                       and infoAb["2014"]["trailing_dow"] == 3 and infoAb["2014"]["trailing_weekday"] == "Wednesday")
    blocks_ok = bool(all(infoAb[str(y)]["every_block_has_all_seven_weekdays_once"]
                        and infoAb[str(y)]["n_blocks"] == 52 and infoAb[str(y)]["block_val_shape"] == [52, 7]
                        for y in (2010, 2014)))
    # group combined means equal the expected observed weighted means (m_group equals direct mean)
    group_mean_ok = True
    for g, ds in GROUP_DOWS.items():
        cnt = {d: int(infoAb["2010"]["weekday_counts_by_dow"][str(d)]) for d in ds}
        obs0 = sum(base_values[d] * cnt[d] for d in ds) / sum(cnt.values())
        cnt1 = {d: int(infoAb["2014"]["weekday_counts_by_dow"][str(d)]) for d in ds}
        obs1 = sum(base_values[d] * cnt1[d] for d in ds) / sum(cnt1.values())
        exp_p = 100.0 * (obs1 - obs0) / obs0
        group_mean_ok &= abs(ptsA_block["group"][g] - exp_p) <= TOL
    gapAb_dev = float(np.max(np.abs(resA_block["draws"][("gap", "gap_change_points")] - resA_block["gap_change_points"])))
    gapAb_ok = bool(gapAb_dev <= TOL and abs(resA_block["gap_change_points"] - expected_const["gap_change_points"]) <= TOL)
    groupA_block_match = all(abs(ptsA_block["group"][g] - expected_const["points_by_group"][g]) <= TOL for g in GROUP_DOWS)
    blockA_pass = bool(collAb["collapse_within_1e-9"] and collAb["shapes_(20,)"] and leakAb["means_equal_expected"]
                       and leakAb["shapes_(20,)"] and leakAb["distinct_weekday_means_preserved_no_leak"]
                       and trailing_ok and blocks_ok and group_mean_ok and gapAb_ok and groupA_block_match)
    out["block_level"]["constant_toy"] = {
        "trailing_dow_2010": infoAb["2010"]["trailing_dow"],
        "trailing_weekday_2010": infoAb["2010"]["trailing_weekday"],
        "trailing_dow_2014": infoAb["2014"]["trailing_dow"],
        "trailing_weekday_2014": infoAb["2014"]["trailing_weekday"],
        "trailing_dows_identified_correctly": trailing_ok,
        "n_blocks_52_shape_52x7_each_block_all_seven_weekdays": blocks_ok,
        "group_combined_mean_equals_weighted_direct_mean": bool(group_mean_ok),
        "group_points_composition_weighted_expected": expected_const["points_by_group"],
        "group_points_match_independent_weighted_expected": bool(groupA_block_match),
        "percent_change_collapse": collAb,
        "mboot_no_leak": leakAb,
        "gap_change_collapse_to_expected": gapAb_ok,
        "gap_change_expected": expected_const["gap_change_points"],
        "gap_change_observed": float(resA_block["gap_change_points"]),
        "gap_change_draw_collapse_max_dev": gapAb_dev,
        "passed": blockA_pass,
    }

    # ---------------- Toy B: Tuesday -2%, Saturday +5% (seven-day block) ----------------
    resB_block = block_level_resample(toy_altered, (2010, 2014), seed=seed, n_draws=n_draws_toy)
    ptsB_block = {"weekday": {str(d): float(resB_block["points_dow"][d]) for d in range(1, 8)},
                  "group": dict(resB_block["points_group"])}
    collBb = _collapse_check(resB_block["draws"], ptsB_block)
    leakBb2010 = _shape_and_leak_check({**resB_block, "mboot": {k: v for k, v in resB_block["mboot"].items() if k[0] == 2010}},
                                       base_values, (2010,))
    leakBb2014 = _shape_and_leak_check({**resB_block, "mboot": {k: v for k, v in resB_block["mboot"].items() if k[0] == 2014}},
                                       altered_2014, (2014,))
    pBb = ptsB_block["weekday"]
    signs_block = {
        "Tue_equals_minus2": abs(pBb["2"] - (-2.0)) <= TOL,
        "Sat_equals_plus5": abs(pBb["6"] - 5.0) <= TOL,
        "other_weekdays_zero": all(abs(pBb[str(d)]) <= TOL for d in (1, 3, 4, 5, 7)),
        "TTh_lt_0": ptsB_block["group"]["TTh"] < -TOL,
        "WTh_lt_0": ptsB_block["group"]["WTh"] < -TOL,
        "weekend_gt_0": ptsB_block["group"]["weekend"] > TOL,
        "MonFri_lt_0": ptsB_block["group"]["MonFri"] < -TOL,
        "weekday_lt_0": ptsB_block["group"]["weekday"] < -TOL,
        "gap_fall_gt_0": resB_block["gap_change_points"] > TOL,
        "group_points_match_independent_weighted_expected": all(
            abs(ptsB_block["group"][g] - expected_altered["points_by_group"][g]) <= TOL for g in GROUP_DOWS),
        "gap_fall_matches_independent_weighted_expected": abs(
            resB_block["gap_change_points"] - expected_altered["gap_change_points"]) <= TOL,
    }
    infoBb = resB_block["block_info"]
    trailingBb_ok = bool(infoBb["2014"]["trailing_dow"] == 3 and infoBb["2010"]["trailing_dow"] == 5)
    gapBb_collapse = float(np.max(np.abs(resB_block["draws"][("gap", "gap_change_points")] - resB_block["gap_change_points"])))
    blockB_pass = bool(collBb["collapse_within_1e-9"] and collBb["shapes_(20,)"] and leakBb2010["means_equal_expected"]
                       and leakBb2014["means_equal_expected"] and leakBb2014["distinct_weekday_means_preserved_no_leak"]
                       and all(signs_block.values()) and trailingBb_ok and gapBb_collapse <= TOL)
    out["block_level"]["altered_toy"] = {
        "points_by_weekday": {str(d): float(pBb[str(d)]) for d in range(1, 8)},
        "points_by_group": {g: float(v) for g, v in ptsB_block["group"].items()},
        "expected_group_points_independent": expected_altered["points_by_group"],
        "gap_change_points": float(resB_block["gap_change_points"]),
        "expected_gap_change_independent": expected_altered["gap_change_points"],
        "percent_change_collapse": collBb,
        "mboot_2010_matches_base": bool(leakBb2010["means_equal_expected"]),
        "mboot_2014_matches_altered": bool(leakBb2014["means_equal_expected"]),
        "sign_checks": signs_block,
        "trailing_dows_identified_correctly": trailingBb_ok,
        "gap_fall_draw_collapse_max_dev": gapBb_collapse,
        "passed": blockB_pass,
    }

    out["all_passed"] = bool(dayA_pass and dayB_pass and blockA_pass and blockB_pass)
    logger.info(f"Toy bootstrap unit tests all_passed={out['all_passed']} "
                f"(constant day={dayA_pass}, altered day={dayB_pass}, constant block={blockA_pass}, altered block={blockB_pass})")
    return out
