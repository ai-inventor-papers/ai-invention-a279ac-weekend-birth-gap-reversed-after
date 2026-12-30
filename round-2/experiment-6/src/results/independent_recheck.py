#!/usr/bin/env python3
"""Independent audit of the weekday-specific-fall results.

Different code path from src/run_weekday_specific.py:
  * raw 2009/2014 births read directly from the SSA CSV with the stdlib csv module;
  * all point formulas recomputed with plain floats;
  * bootstrap arrays read from results/bootstrap_draws.npz with a small stdlib
    zipfile/struct NPZ reader (no numpy/pandas);
  * 95% percentile endpoints, medians, SE(ddof=1), zero flags and fractions
    recomputed manually (linear-interpolation percentile);
  * the literal verdict rule re-applied independently;
  * every compared value is checked against parent JSON outputs.

Only stdlib imports are used. No absolute server paths are written into the
JSON; paths in output are relative to the output root.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

DOW_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
             5: "Friday", 6: "Saturday", 7: "Sunday"}
DAY_LIST = [1, 2, 3, 4, 5, 6, 7]
GROUP_DOWS = {
    "TTh": [2, 3, 4],
    "MonFri": [1, 5],
    "weekend": [6, 7],
    "weekday": [1, 2, 3, 4, 5],
}
THRESHOLD = -1.0
PCT_LOW, PCT_HIGH = 2.5, 97.5

TOL_POINT = 1e-7       # absolute, raw point values
TOL_SUMMARY = 1e-8     # absolute, percentile/median/SE/fraction summaries
TOL_META = 0.0         # exact integers

SSA_FILE = "US_births_2000-2014_SSA.csv"


# --------------------------------------------------------------------------
# small stdlib NPZ reader
# --------------------------------------------------------------------------

def read_npz(path: Path) -> dict[str, dict[str, Any]]:
    """Read a numpy .npz (zip of .npy) into {name: {'shape': tuple, 'values': list}}.

    Supports little-endian float64/int64 arrays, C order, versions 1.0/2.0/3.0.
    """
    out: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            if not member.endswith(".npy"):
                continue
            raw = zf.read(member)
            if raw[:6] != b"\x93NUMPY":
                raise ValueError(f"bad .npy magic in {member}")
            major = raw[6]
            if major == 1:
                hlen = struct.unpack("<H", raw[8:10])[0]
                hstart = 10
            elif major in (2, 3):
                hlen = struct.unpack("<I", raw[8:12])[0]
                hstart = 12
            else:
                raise ValueError(f"unsupported .npy version {major} in {member}")
            header_text = raw[hstart:hstart + hlen].decode("latin1")
            header = ast.literal_eval(header_text)
            descr = header["descr"]
            fortran = header["fortran_order"]
            shape = tuple(int(x) for x in header["shape"])
            if fortran:
                raise ValueError(f"fortran_order True not supported in {member}")
            data = raw[hstart + hlen:]
            n = 1
            for x in shape:
                n *= x
            if descr in ("<f8", "f8", "=f8"):
                fmt = f"<{n}d"
                vals = list(struct.unpack(fmt, data)) if n else []
            elif descr in ("<i8", "i8", "=i8"):
                fmt = f"<{n}q"
                vals = list(struct.unpack(fmt, data)) if n else []
            elif descr in ("<i4", "i4", "=i4"):
                fmt = f"<{n}i"
                vals = list(struct.unpack(fmt, data)) if n else []
            else:
                raise ValueError(f"unsupported dtype {descr} in {member}")
            out[member[:-4]] = {"shape": shape, "values": vals}
    return out


def column(arr: dict[str, Any], col: int) -> list[float]:
    """Extract one column from a 2-D (rows, cols) array stored flat in C order."""
    shape = arr["shape"]
    if len(shape) != 2:
        raise ValueError(f"column() needs 2-D array, got shape {shape}")
    rows, cols = shape
    v = arr["values"]
    return [float(v[r * cols + col]) for r in range(rows)]


def row_of(arr: dict[str, Any], row: int) -> list[float]:
    """Extract one row from a 2-D array stored flat in C order."""
    shape = arr["shape"]
    if len(shape) != 2:
        raise ValueError(f"row_of() needs 2-D array, got shape {shape}")
    rows, cols = shape
    if not (0 <= row < rows):
        raise IndexError(f"row {row} out of range {rows}")
    v = arr["values"]
    return [float(v[row * cols + c]) for c in range(cols)]


def scalar_of(arr: dict[str, Any]) -> int:
    """Extract a scalar integer array value."""
    if arr["shape"] != ():
        raise ValueError(f"scalar_of() needs shape (), got {arr['shape']}")
    if len(arr["values"]) != 1:
        raise ValueError("scalar array has unexpected payload")
    return int(arr["values"][0])


# --------------------------------------------------------------------------
# raw SSA recomputation (stdlib csv + plain floats)
# --------------------------------------------------------------------------

def load_ssa_piece(data_dir: Path) -> dict[int, dict[int, list[float]]]:
    """births_by_year_by_dow: {2009: {1: [..], ...}, 2014: {...}} in calendar order."""
    path = data_dir / SSA_FILE
    rows2009: dict[int, list[tuple[str, float]]] = {d: [] for d in DAY_LIST}
    rows2014: dict[int, list[tuple[str, float]]] = {d: [] for d in DAY_LIST}
    seen: dict[int, set[str]] = {2009: set(), 2014: set()}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            y = int(rec["year"])
            if y not in (2009, 2014):
                continue
            d = int(rec["day_of_week"])
            m = int(rec["month"])
            dom = int(rec["date_of_month"])
            births = float(rec["births"])
            iso = f"{y:04d}-{m:02d}-{dom:02d}"
            if iso in seen[y]:
                raise ValueError(f"duplicate date {iso}")
            seen[y].add(iso)
            rows2009[d].append((iso, births)) if y == 2009 else rows2014[d].append((iso, births))
    out: dict[int, dict[int, list[float]]] = {}
    for y, by_dow in ((2009, rows2009), (2014, rows2014)):
        if len(seen[y]) != 365:
            raise ValueError(f"{y}: expected 365 dates, got {len(seen[y])}")
        yr: dict[int, list[float]] = {}
        for d in DAY_LIST:
            ordered = sorted(by_dow[d], key=lambda item: item[0])  # ascending ISO date
            yr[d] = [b for _, b in ordered]
        out[y] = yr
    return out


def dow_summary(vals: list[float]) -> tuple[int, float, float]:
    n = len(vals)
    total = math.fsum(vals)
    mean = total / n
    return n, total, mean


def recompute_point(raw: dict[int, dict[int, list[float]]]) -> dict[str, Any]:
    """All point estimates for 2009->2014 from raw births only."""
    n = {y: {d: len(raw[y][d]) for d in DAY_LIST} for y in (2009, 2014)}
    total = {y: math.fsum(b for d in DAY_LIST for b in raw[y][d]) for y in (2009, 2014)}
    # per-year mean total (sum over all dates) recomputed explicitly
    total2 = {y: math.fsum(b for d in DAY_LIST for b in raw[y][d]) for y in (2009, 2014)}
    if total != total2:
        raise ValueError("total mismatch")
    m09 = {d: dow_summary(raw[2009][d])[2] for d in DAY_LIST}
    m14 = {d: dow_summary(raw[2014][d])[2] for d in DAY_LIST}
    p_d = {d: 100.0 * (m14[d] - m09[d]) / m09[d] for d in DAY_LIST}
    p_total = 100.0 * (total[2014] / total[2009] - 1.0)
    k = total[2014] / total[2009]
    e_d = {d: p_d[d] - p_total for d in DAY_LIST}

    # date-weighted group means using actual calendar counts per dow and year
    def group_mean(y: int, dows: list[int]) -> float:
        num = math.fsum(n[y][d] * (m09[d] if y == 2009 else m14[d]) for d in dows)
        den = sum(n[y][d] for d in dows)
        return num / den

    groups: dict[str, dict[str, float]] = {}
    for g, dows in GROUP_DOWS.items():
        M09 = group_mean(2009, dows)
        M14 = group_mean(2014, dows)
        p_group = 100.0 * (M14 / M09 - 1.0)
        births09 = math.fsum(b for d in dows for b in raw[2009][d])
        births14 = math.fsum(b for d in dows for b in raw[2014][d])
        groups[g] = {
            "M2009": M09, "M2014": M14, "p_group": p_group,
            "n_dates_2009": sum(n[2009][d] for d in dows),
            "n_dates_2014": sum(n[2014][d] for d in dows),
            "births_2009": births09, "births_2014": births14,
        }
    W09 = groups["weekday"]["M2009"]
    W14 = groups["weekday"]["M2014"]
    E09 = groups["weekend"]["M2009"]
    E14 = groups["weekend"]["M2014"]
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
        "n_by_dow": {"2009": {DOW_NAMES[d]: n[2009][d] for d in DAY_LIST},
                     "2014": {DOW_NAMES[d]: n[2014][d] for d in DAY_LIST}},
        "total_2009": total[2009], "total_2014": total[2014],
        "m_2009": {DOW_NAMES[d]: m09[d] for d in DAY_LIST},
        "m_2014": {DOW_NAMES[d]: m14[d] for d in DAY_LIST},
        "p_d": {DOW_NAMES[d]: p_d[d] for d in DAY_LIST},
        "e_d": {DOW_NAMES[d]: e_d[d] for d in DAY_LIST},
        "p_total": p_total, "k": k,
        "groups": groups,
        "p_TTh": groups["TTh"]["p_group"],
        "p_MonFri": groups["MonFri"]["p_group"],
        "p_weekend": groups["weekend"]["p_group"],
        "p_weekday": groups["weekday"]["p_group"],
        "D": groups["TTh"]["p_group"] - groups["MonFri"]["p_group"],
        "W_2009": W09, "E_2009": E09, "W_2014": W14, "E_2014": E14,
        "G_2009": G09, "G_2014": G14, "delta": delta,
        "G_E": G_E, "C_E": C_E, "G_W": G_W, "C_W": C_W,
        "interaction": interaction, "share_E": share_E, "share_W": share_W,
        "recovery": recovery,
    }


# --------------------------------------------------------------------------
# manual bootstrap summaries
# --------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile (same definition as numpy.percentile default)."""
    a = sorted(values)
    n = len(a)
    if n == 0:
        raise ValueError("empty sample")
    if n == 1:
        return float(a[0])
    rank = (p / 100.0) * (n - 1)
    lo_idx = int(math.floor(rank))
    hi_idx = min(lo_idx + 1, n - 1)
    frac = rank - lo_idx
    return float(a[lo_idx] + frac * (a[hi_idx] - a[lo_idx]))


def mean_of(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def se_ddof1(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    mu = mean_of(values)
    ss = math.fsum((x - mu) * (x - mu) for x in values)
    return math.sqrt(ss / (n - 1))


def finite_frac(values: list[float]) -> tuple[int, int]:
    nan = sum(1 for x in values if math.isnan(x))
    inf = sum(1 for x in values if math.isinf(x))
    return nan, inf


def manual_summary(values: list[float]) -> dict[str, Any]:
    """Median/percentiles/SE/flags recomputed with stdlib arithmetic only."""
    vals = [float(x) for x in values]
    n = len(vals)
    nan, inf = finite_frac(vals)
    lo = percentile(vals, PCT_LOW)
    hi = percentile(vals, PCT_HIGH)
    med = percentile(vals, 50.0)
    se = se_ddof1(vals)
    neg = sum(1 for x in vals if x < 0) / n
    pos = sum(1 for x in vals if x > 0) / n
    return {
        "n_draws": n,
        "nan_count": nan,
        "inf_count": inf,
        "median_raw": med, "lo_raw": lo, "hi_raw": hi, "se_raw": se,
        "frac_negative_raw": neg, "frac_positive_raw": pos,
        "contains_zero": bool(lo <= 0.0 <= hi),
        "excludes_zero": not bool(lo <= 0.0 <= hi),
        "below_zero": bool(hi < 0.0),
        "above_zero": bool(lo > 0.0),
        "quantile_order_ok": bool(lo <= med <= hi),
        "all_finite": bool(nan == 0 and inf == 0),
    }


NUMERIC_SUMMARY_FIELDS = ("median_raw", "lo_raw", "hi_raw", "se_raw",
                          "frac_negative_raw", "frac_positive_raw")
FLAG_SUMMARY_FIELDS = ("n_draws", "nan_count", "inf_count", "contains_zero",
                       "excludes_zero", "below_zero", "above_zero",
                       "quantile_order_ok", "all_finite")


def compare_summary(name: str, values: list[float], parent: dict[str, Any]) -> dict[str, Any]:
    got = manual_summary(values)
    numeric_max = 0.0
    for key in NUMERIC_SUMMARY_FIELDS:
        a = float(got[key])
        b = float(parent.get(key))
        d = abs(a - b)
        if math.isnan(d):
            numeric_max = float("inf") if not (math.isnan(a) and math.isnan(b)) else numeric_max
        else:
            numeric_max = max(numeric_max, d)
    flags_equal = all(got[k] == parent.get(k) for k in FLAG_SUMMARY_FIELDS)
    ok = flags_equal and numeric_max <= TOL_SUMMARY and math.isfinite(numeric_max)
    if not math.isfinite(numeric_max):
        numeric_max = 0.0
        ok = False
    return {
        "name": name,
        "kind": "summary",
        "pass": bool(ok),
        "abs_diff": float(numeric_max),
        "tolerance": TOL_SUMMARY,
        "flags_equal": bool(flags_equal),
        "computed": got,
        "parent": {k: parent.get(k) for k in NUMERIC_SUMMARY_FIELDS + FLAG_SUMMARY_FIELDS},
        "detail": (f"numeric_max_abs_diff={numeric_max:.3e}, flags_equal={flags_equal}"),
    }


def apply_literal_rule(D_point: float, day_lo: float, day_hi: float,
                       block_lo: float, block_hi: float) -> dict[str, Any]:
    """Re-implement the pre-registered clause order independently."""
    d_le = bool(D_point <= THRESHOLD)
    day_below = bool(day_hi < 0.0)
    block_below = bool(block_hi < 0.0)
    day_zero = bool(day_lo <= 0.0 <= day_hi)
    block_zero = bool(block_lo <= 0.0 <= block_hi)
    disagree = bool(day_below != block_below or day_zero != block_zero)
    both_exclude = bool(not day_zero and not block_zero)
    above_excl = bool((day_lo > 0.0 or block_lo > 0.0) and both_exclude)
    if d_le and day_below and block_below:
        return {"label": "weekday_specific_fall", "clause_id": "clause_1"}
    if day_zero and block_zero:
        return {"label": "uniform_weekday_fall", "clause_id": "clause_2"}
    if disagree:
        return {"label": "cannot_tell", "clause_id": "clause_3a"}
    if both_exclude and not d_le:
        return {"label": "cannot_tell", "clause_id": "clause_3b"}
    if above_excl and not (d_le and day_below and block_below):
        return {"label": "cannot_tell", "clause_id": "clause_3c"}
    return {"label": "cannot_tell", "clause_id": "clause_4"}


# --------------------------------------------------------------------------
# checks container
# --------------------------------------------------------------------------

def pcheck(name: str, computed: Any, parent: Any, tol: float, kind: str) -> dict[str, Any]:
    """Point check: numeric equality within absolute tol, or exact for strings/ints."""
    if isinstance(computed, bool) or isinstance(parent, bool) or isinstance(computed, str) or isinstance(parent, str):
        ok = computed == parent
        d = 0.0 if ok else 1.0
        return {"name": name, "kind": kind, "pass": bool(ok), "abs_diff": d,
                "tolerance": 0.0, "computed": computed, "parent": parent}
    try:
        a = float(computed)
        b = float(parent)
    except (TypeError, ValueError):
        ok = computed == parent
        return {"name": name, "kind": kind, "pass": bool(ok), "abs_diff": 0.0 if ok else 1.0,
                "tolerance": 0.0, "computed": str(computed), "parent": str(parent)}
    d = abs(a - b)
    if math.isnan(d):
        d = 0.0
        ok = False
    else:
        ok = d <= tol
    return {"name": name, "kind": kind, "pass": bool(ok), "abs_diff": float(d),
            "tolerance": float(tol), "computed": a, "parent": b}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    # numeric diffs only; categorical mismatch contributes 1.0
    diffs = [float(c.get("abs_diff", 0.0)) for c in checks if math.isfinite(float(c.get("abs_diff", 0.0)))]
    all_pass = all(bool(c["pass"]) for c in checks)
    worst = max(checks, key=lambda c: float(c.get("abs_diff", 0.0))) if checks else None
    return {
        "n_checks": len(checks),
        "n_pass": sum(1 for c in checks if c["pass"]),
        "all_pass": bool(all_pass),
        "max_abs_diff": float(max(diffs)) if diffs else 0.0,
        "max_abs_diff_check": worst["name"] if worst is not None else None,
        "max_abs_diff_tolerance": float(worst.get("tolerance", 0.0)) if worst is not None else None,
    }


def run(root: Path, data_dir: Path) -> dict[str, Any]:
    results = root / "results"
    raw = load_ssa_piece(data_dir)
    pt = recompute_point(raw)

    boot = load_json(results / "bootstrap_summary.json")
    dsum = load_json(results / "D_summary.json")
    placebo = load_json(results / "placebo_trials.json")
    npz = read_npz(results / "bootstrap_draws.npz")

    checks: list[dict[str, Any]] = []

    # raw contract checks (small, exact)
    checks.append(pcheck("raw_2009_dates_recomputed", sum(pt["n_by_dow"]["2009"].values()),
                         365, 0.0, "raw_contract"))
    checks.append(pcheck("raw_2014_dates_recomputed", sum(pt["n_by_dow"]["2014"].values()),
                         365, 0.0, "raw_contract"))
    # exact expected calendar counts from the protocol's own table;
    # parent point_json does not carry dow counts, so check against protocol counts.
    exp_n_2009 = {"Monday": 52, "Tuesday": 52, "Wednesday": 52, "Thursday": 52 + 1,
                  "Friday": 52, "Saturday": 52, "Sunday": 52}
    exp_n_2014 = {"Monday": 52, "Tuesday": 52, "Wednesday": 52 + 1, "Thursday": 52,
                  "Friday": 52, "Saturday": 52, "Sunday": 52}
    checks.append(pcheck("raw_2009_dow_counts_protocol", pt["n_by_dow"]["2009"], exp_n_2009, 0.0, "raw_contract"))
    checks.append(pcheck("raw_2014_dow_counts_protocol", pt["n_by_dow"]["2014"], exp_n_2014, 0.0, "raw_contract"))

    # --- point comparisons against bootstrap_summary.point_estimates and D_summary
    pi = boot["point_estimates"]
    checks.append(pcheck("point_total_2009", pt["total_2009"], pi["total_2009"], 0.0, "point"))
    checks.append(pcheck("point_total_2014", pt["total_2014"], pi["total_2014"], 0.0, "point"))
    for d in DAY_LIST:
        nm = DOW_NAMES[d]
        checks.append(pcheck(f"point_m_2009_{nm}", pt["m_2009"][nm], pi["m_2009"][nm], TOL_POINT, "point"))
        checks.append(pcheck(f"point_m_2014_{nm}", pt["m_2014"][nm], pi["m_2014"][nm], TOL_POINT, "point"))
        checks.append(pcheck(f"point_p_d_{nm}", pt["p_d"][nm], pi["p_d_raw"][nm], TOL_POINT, "point"))
        checks.append(pcheck(f"point_e_d_{nm}", pt["e_d"][nm], pi["e_d_raw"][nm], TOL_POINT, "point"))
    checks.append(pcheck("point_p_total", pt["p_total"], pi["p_total_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_k", pt["k"], pi["k_raw"], TOL_POINT, "point"))
    for g in GROUP_DOWS:
        pg = pi["groups"][g]
        checks.append(pcheck(f"point_group_{g}_M2009", pt["groups"][g]["M2009"], pg["M2009_raw"], TOL_POINT, "point"))
        checks.append(pcheck(f"point_group_{g}_M2014", pt["groups"][g]["M2014"], pg["M2014_raw"], TOL_POINT, "point"))
        checks.append(pcheck(f"point_group_{g}_p", pt["groups"][g]["p_group"], pg["p_group_raw"], TOL_POINT, "point"))
        checks.append(pcheck(f"point_group_{g}_n_dates_2009", pt["groups"][g]["n_dates_2009"],
                             pg["n_dates_2009"], 0.0, "point"))
        checks.append(pcheck(f"point_group_{g}_n_dates_2014", pt["groups"][g]["n_dates_2014"],
                             pg["n_dates_2014"], 0.0, "point"))
        checks.append(pcheck(f"point_group_{g}_births_2009", pt["groups"][g]["births_2009"],
                             pg["births_2009"], 0.0, "point"))
        checks.append(pcheck(f"point_group_{g}_births_2014", pt["groups"][g]["births_2014"],
                             pg["births_2014"], 0.0, "point"))
    checks.append(pcheck("point_p_TTh", pt["p_TTh"], pi["p_TTh_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_MonFri", pt["p_MonFri"], pi["p_MonFri_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_weekend", pt["p_weekend"], pi["p_weekend_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_weekday", pt["p_weekday"], pi["p_weekday_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_D_vs_bootstrap_summary", pt["D"], pi["D_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_D_vs_D_summary", pt["D"], dsum["D_point_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_TTh_vs_D_summary", pt["p_TTh"], dsum["p_TTh_point_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_MonFri_vs_D_summary", pt["p_MonFri"], dsum["p_MonFri_point_raw"], TOL_POINT, "point"))
    checks.append(pcheck("point_p_total_vs_D_summary", pt["p_total"], dsum["p_total_point_raw"], TOL_POINT, "point"))
    for key, parent_key in (("W_2009", "W2009_raw"), ("E_2009", "E2009_raw"),
                            ("W_2014", "W2014_raw"), ("E_2014", "E2014_raw"),
                            ("G_2009", "G2009_raw"), ("G_2014", "G2014_raw"), ("delta", "delta_raw")):
        checks.append(pcheck(f"point_{key}", pt[key], pi[parent_key], TOL_POINT, "point"))
    for key, parent_key in (("G_E", "G_E_raw"), ("C_E", "C_E_raw"), ("G_W", "G_W_raw"),
                            ("C_W", "C_W_raw"), ("interaction", "interaction_raw"),
                            ("share_E", "share_E_raw"), ("share_W", "share_W_raw"),
                            ("recovery", "recovery_raw")):
        checks.append(pcheck(f"point_{key}", pt[key], pi[parent_key], TOL_POINT, "point"))

    # --- bootstrap summaries from the npz arrays, compared with parent JSON
    scalar_keys = ["D", "p_TTh", "p_MonFri", "p_weekend", "p_weekday", "p_total",
                   "delta", "G_2009", "G_2014", "C_E", "C_W", "interaction",
                   "share_E", "share_W", "recovery"]
    for stratum in ("day_level", "seven_day_block"):
        prefix = "day_" if stratum == "day_level" else "block_"
        parent_stratum = boot[stratum]
        for key in scalar_keys:
            arr = npz[f"{prefix}{key}"]
            if arr["shape"] != (boot["protocol"]["B"],):
                checks.append(pcheck(f"summary_shape_{stratum}_{key}", list(arr["shape"]),
                                     [boot["protocol"]["B"]], 0.0, "summary_shape"))
                continue
            checks.append(compare_summary(f"{stratum}_D" if key == "D" else f"{stratum}_{key}",
                                         arr["values"], parent_stratum[key]))
        p_d_arr = npz[f"{prefix}p_d"]
        e_d_arr = npz[f"{prefix}e_d"]
        if p_d_arr["shape"] != (boot["protocol"]["B"], 7) or e_d_arr["shape"] != (boot["protocol"]["B"], 7):
            checks.append(pcheck(f"summary_shape_{stratum}_p_d_e_d", p_d_arr["shape"], [boot["protocol"]["B"], 7], 0.0, "summary_shape"))
        else:
            for j, d in enumerate(DAY_LIST):
                nm = DOW_NAMES[d]
                checks.append(compare_summary(f"{stratum}_p_d_{nm}", column(p_d_arr, j),
                                              parent_stratum[f"p_d_{nm}"]))
                checks.append(compare_summary(f"{stratum}_e_d_{nm}", column(e_d_arr, j),
                                              parent_stratum[f"e_d_{nm}"]))
        # stored draw count and zero NaN/inf repeated per checks via summary flags above
        # cross-check npz mean m_draw equals first-level arrays relation for sanity
        for key in ("m_2009", "m_2014", "W_2009", "E_2009", "W_2014", "E_2014",
                    "total_2009", "total_2014"):
            arr = npz[f"{prefix}{key}"]
            expect = [boot["protocol"]["B"], 7] if key in ("m_2009", "m_2014") else [boot["protocol"]["B"]]
            if list(arr["shape"]) != expect:
                checks.append(pcheck(f"summary_shape_{stratum}_{key}", list(arr["shape"]),
                                     expect, 0.0, "summary_shape"))

    # --- independent verdict application
    day_D = npz["day_D"]["values"]
    block_D = npz["block_D"]["values"]
    day_lo = percentile(day_D, PCT_LOW)
    day_hi = percentile(day_D, PCT_HIGH)
    block_lo = percentile(block_D, PCT_LOW)
    block_hi = percentile(block_D, PCT_HIGH)
    got_v = apply_literal_rule(pt["D"], day_lo, day_hi, block_lo, block_hi)
    parent_v = dsum["verdict"]
    checks.append(pcheck("verdict_label_independent", got_v["label"],
                         parent_v.get("effective_verdict"), 0.0, "verdict"))
    checks.append(pcheck("verdict_clause_id_independent", got_v["clause_id"],
                         parent_v.get("verdict_clause_id"), 0.0, "verdict"))
    for flag_name in ("d_le_minus1", "day_below_zero", "block_below_zero",
                      "day_contains_zero", "block_contains_zero",
                      "both_contain_zero", "strata_disagree"):
        pv = parent_v.get("booleans", {})
        computed_flag = {
            "d_le_minus1": pt["D"] <= THRESHOLD,
            "day_below_zero": day_hi < 0.0,
            "block_below_zero": block_hi < 0.0,
            "day_contains_zero": day_lo <= 0.0 <= day_hi,
            "block_contains_zero": block_lo <= 0.0 <= block_hi,
            "both_contain_zero": (day_lo <= 0.0 <= day_hi) and (block_lo <= 0.0 <= block_hi),
            "strata_disagree": ((day_hi < 0.0) != (block_hi < 0.0)) or
                               ((day_lo <= 0.0 <= day_hi) != (block_lo <= 0.0 <= block_hi)),
        }[flag_name]
        if flag_name == "both_contain_zero":
            parent_flag = (pv.get("day_contains_zero") and pv.get("block_contains_zero"))
        else:
            parent_flag = pv.get(flag_name)
        checks.append(pcheck(f"verdict_flag_{flag_name}", bool(computed_flag),
                             parent_flag if parent_flag is not None else None, 0.0, "verdict_flag"))

    # --- placebo arrays
    trials = placebo.get("trials", [])
    checks.append(pcheck("placebo_trial_count", len(trials), len(placebo.get("summary", {}).get("seeds", [])), 0.0, "placebo"))
    pday = npz.get("placebo_D_day")
    pblk = npz.get("placebo_D_block")
    ppts = npz.get("placebo_Dp_point")
    if pday is None or pblk is None or ppts is None or pday["shape"] != (len(trials), boot["protocol"]["B"]):
        raise ValueError("placebo arrays missing or unexpected shape")
    for i, t in enumerate(trials):
        checks.append(compare_summary(f"placebo_{t['seed']}_day_D",
                                      row_of(pday, i), t["day_level"]["D"]))
        checks.append(compare_summary(f"placebo_{t['seed']}_block_D",
                                      row_of(pblk, i), t["seven_day_block"]["D"]))
        checks.append(pcheck(f"placebo_{t['seed']}_Dp_point",
                             ppts["values"][i], t["point"]["D_p_raw"], TOL_POINT, "placebo_point"))

    # --- npz metadata scalars
    checks.append(pcheck("npz_meta_seed", scalar_of(npz["meta_seed"]),
                         boot["protocol"]["seed"], 0.0, "meta"))
    checks.append(pcheck("npz_meta_B", scalar_of(npz["meta_B"]),
                         boot["protocol"]["B"], 0.0, "meta"))

    summary = summarize_checks(checks)
    out = {
        "script": "results/independent_recheck.py",
        "method": (
            "stdlib-only audit: raw SSA CSV recomputation for point values; small stdlib "
            "zipfile/struct NPZ reader; manual linear-interpolation percentiles, median, "
            "SE(ddof=1), zero flags and fractions; independent literal verdict rule"
        ),
        "inputs": {
            "raw_csv": SSA_FILE,
            "parent_outputs": ["results/bootstrap_summary.json", "results/D_summary.json",
                               "results/placebo_trials.json", "results/bootstrap_draws.npz"],
            "uses_numpy_or_pandas": False,
        },
        "tolerances": {
            "point_raw_abs": TOL_POINT,
            "summary_abs": TOL_SUMMARY,
            "integer_meta_and_counts_exact": TOL_META,
        },
        "checks": checks,
        "n_checks": summary["n_checks"],
        "n_pass": summary["n_pass"],
        "all_pass": summary["all_pass"],
        "max_abs_diff": summary["max_abs_diff"],
        "max_abs_diff_check": summary["max_abs_diff_check"],
        "max_abs_diff_tolerance": summary["max_abs_diff_tolerance"],
        "tolerance_point_raw": TOL_POINT,
        "tolerance_summary_abs": TOL_SUMMARY,
        "note": (
            "point tolerance 1e-7 absolute (float64 recomputation vs parent); summary "
            "tolerance 1e-8 absolute; exact integer/meta counts and categorical flags "
            "compared for equality (abs_diff 0 or 1 for categorical mismatches); "
            "manual percentile uses rank=p/100*(n-1) linear interpolation"
        ),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="independent stdlib audit of weekday-specific-fall results")
    ap.add_argument("--root", default=".", help="output root containing results/")
    ap.add_argument("--data-dir", default=None, help="directory with raw SSA CSV (default <script>/../data)")
    args = ap.parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    root = Path(args.root).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else (script_dir.parent / "data").resolve()
    if not (root / "results").is_dir():
        raise FileNotFoundError(f"missing results directory under root {root}")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"missing data directory {data_dir}")
    obj = run(root, data_dir)
    out_path = root / "results" / "independent_recheck.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"independent recheck: checks={obj['n_checks']} pass={obj['n_pass']} "
          f"all_pass={obj['all_pass']} max_abs_diff={obj['max_abs_diff']:.3e} "
          f"worst={obj['max_abs_diff_check']}")
    return 0 if obj["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
