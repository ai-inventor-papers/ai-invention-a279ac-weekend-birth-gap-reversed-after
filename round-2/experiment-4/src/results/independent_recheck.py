#!/usr/bin/env python3
"""Independent audit of the 2009-anchored weekday/weekend birth-gap results.

Reads the staged raw CDC/SSA CSVs directly, imports no modules from src/, rebuilds the
harmonized 1994-2014 series, recomputes the 2009->2014 primary point estimates and both
bootstrap strata with separate code (identical pre-registered RNG order: seed 12345 per method,
day-level y then dow 1..7; five 52-block shared draws per year), and compares every numeric field,
draw-bundle digest and verdict boolean with the canonical results/*.json files. The same is done for
the 2010->2014 comparison baseline. Writes results_dir/independent_recheck.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE = Path(__file__).resolve().parent.parent
DOW_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
WEEKDAYS = [1, 2, 3, 4, 5]
WEEKEND = [6, 7]
GROUP_DOWS = {"TTh": [2, 3, 4], "WTh": [3, 4], "weekend": [6, 7], "MonFri": [1, 5], "weekday": [1, 2, 3, 4, 5]}
HEADER = ["year", "month", "date_of_month", "day_of_week", "births"]
CDC_FILE = "US_births_1994-2003_CDC_NCHS.csv"
SSA_FILE = "US_births_2000-2014_SSA.csv"
STAT_NUMERIC = [
    "median", "ci_low_95", "ci_high_95", "bootstrap_se", "bootstrap_se_ddof1", "bootstrap_se_ddof0",
    "prob_gt_zero", "prob_lt_zero", "prob_le_zero", "prob_ge_zero", "prob_le_minus_2pct",
    "prob_ge_plus_2pct", "prob_ge_plus_1pt", "prob_le_minus_1pt", "draw_min", "draw_max", "point_estimate",
]


def read_raw(path: Path) -> tuple[list[dict[str, Any]], bytes, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows: list[dict[str, Any]] = []
    reader = csv.reader(raw.decode("utf-8").splitlines())
    head = next(reader)
    if head != HEADER:
        raise ValueError(f"{path.name}: header {head} != {HEADER}")
    seen: set[str] = set()
    for idx, fields in enumerate(reader, start=1):
        if len(fields) != 5:
            raise ValueError(f"{path.name} row {idx}: expected 5 fields")
        y, m, d, dow, births = (int(x.strip()) for x in fields)
        cal = dt.date(y, m, d)
        if dow != cal.weekday() + 1:
            raise ValueError(f"{path.name} {cal.isoformat()}: dow {dow} != calendar {cal.weekday() + 1}")
        iso = cal.isoformat()
        if iso in seen:
            raise ValueError(f"{path.name}: duplicate date {iso}")
        seen.add(iso)
        rows.append({"year": y, "month": m, "day": d, "dow": dow, "births": births, "iso": iso})
    return rows, len(raw), digest


def harmonize(cdc_rows: list[dict[str, Any]], ssa_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chosen = [r for r in cdc_rows if r["year"] <= 1999] + [r for r in ssa_rows if r["year"] >= 2000]
    by_iso = {r["iso"]: r for r in chosen}
    if len(by_iso) != len(chosen):
        raise ValueError("duplicate dates across harmonized slices")
    ids = sorted(by_iso)
    if len(ids) != 7670 or ids[0] != "1994-01-01" or ids[-1] != "2014-12-31":
        raise ValueError(f"harmonized range/count wrong: {len(ids)} {ids[0]}..{ids[-1]}")
    fp = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return [by_iso[i] for i in ids], {"n_dates": len(ids), "fingerprint": fp,
                                      "cdc_rows_used": len([r for r in cdc_rows if r["year"] <= 1999]),
                                      "ssa_rows_used": len([r for r in ssa_rows if r["year"] >= 2000])}


def rows_of_year(harm_rows: list[dict[str, Any]], year: int) -> list[dict[str, Any]]:
    out = sorted((r for r in harm_rows if r["year"] == year), key=lambda r: (r["month"], r["day"]))
    if len(out) != 365:
        raise ValueError(f"year {year}: {len(out)} rows != 365 (non-leap expected)")
    return out


def basic_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {d: sum(1 for r in rows if r["dow"] == d) for d in range(1, 8)}
    totals = {d: sum(int(r["births"]) for r in rows if r["dow"] == d) for d in range(1, 8)}
    means = {d: totals[d] / counts[d] for d in range(1, 8)}
    n_wk = sum(counts[d] for d in WEEKDAYS)
    n_we = sum(counts[d] for d in WEEKEND)
    t_wk = sum(totals[d] for d in WEEKDAYS)
    t_we = sum(totals[d] for d in WEEKEND)
    total = t_wk + t_we
    W = t_wk / n_wk
    E = t_we / n_we
    G = 100.0 * (W - E) / W
    return {"counts": counts, "totals": totals, "means": means, "n_weekdays": n_wk, "n_weekends": n_we,
            "weekday_total": t_wk, "weekend_total": t_we, "total_births": total, "W": W, "E": E, "G_pct": G}


def group_stats(st: dict[str, Any], dows: list[int]) -> dict[str, Any]:
    n = sum(int(st["counts"][d]) for d in dows)
    total = sum(int(st["totals"][d]) for d in dows)
    return {"n_dates": n, "total": total, "mean": total / n}


def gap_val(W: float, E: float) -> float:
    return 100.0 * (W - E) / W


def recompute_point(rows_by_year: dict[int, list[dict[str, Any]]], base: int, end: int) -> dict[str, Any]:
    sb = basic_stats(rows_by_year[base])
    se = basic_stats(rows_by_year[end])
    weekday_rows: dict[str, dict[str, Any]] = {}
    for d in range(1, 8):
        m0, m1 = sb["means"][d], se["means"][d]
        weekday_rows[str(d)] = {
            "weekday": DOW_NAMES[d], "dow": d,
            "n_dates_base": int(sb["counts"][d]), "n_dates_end": int(se["counts"][d]),
            "total_base": int(sb["totals"][d]), "total_end": int(se["totals"][d]),
            "mean_base": float(m0), "mean_end": float(m1),
            "pct_change": float(100.0 * (m1 - m0) / m0),
        }
    group_rows: dict[str, dict[str, Any]] = {}
    for g, dows in GROUP_DOWS.items():
        g0, g1 = group_stats(sb, dows), group_stats(se, dows)
        group_rows[g] = {"group": g, "dows": list(dows),
                         "n_dates_base": int(g0["n_dates"]), "n_dates_end": int(g1["n_dates"]),
                         "total_base": int(g0["total"]), "total_end": int(g1["total"]),
                         "mean_base": float(g0["mean"]), "mean_end": float(g1["mean"]),
                         "pct_change": float(100.0 * (g1["mean"] - g0["mean"]) / g0["mean"])}
    Wb, Eb, We, Ee = float(sb["W"]), float(sb["E"]), float(se["W"]), float(se["E"])
    Gb, Ge = gap_val(Wb, Eb), gap_val(We, Ee)
    delta = Ge - Gb
    GE, GW = gap_val(Wb, Ee), gap_val(We, Eb)
    CE, CW = GE - Gb, GW - Gb
    sum_c = CE + CW
    inter = delta - sum_c
    share_e = CE / delta if delta != 0 else None
    share_w = CW / delta if delta != 0 else None
    recov = sum_c / delta if delta != 0 else None
    decomp = {"G_base_pct": float(Gb), "G_end_pct": float(Ge), "delta_pp": float(delta),
              "gap_fall_magnitude_pp": float(-delta), "G_E_pct": float(GE), "G_W_pct": float(GW),
              "C_E_pp": float(CE), "C_W_pp": float(CW), "sum_C_pp": float(sum_c),
              "interaction_pp": float(inter), "share_E": share_e, "share_W": share_w,
              "recovery": recov, "shares_defined": bool(delta != 0)}
    K = float(se["total_births"]) / float(sb["total_births"])
    Wprop, Eprop = K * Wb, K * Eb
    Gprop = gap_val(Wprop, Eprop)
    numeric_residual = Gprop - Gb
    uniform = {"K_total_ratio": float(K), "W_prop": float(Wprop), "E_prop": float(Eprop),
               "G_prop_pct": float(Gprop), "G_base_pct": float(Gb), "delta_prop_pp": 0.0,
               "delta_prop_numeric_residual": float(numeric_residual)}
    D = float(group_rows["TTh"]["pct_change"]) - float(group_rows["MonFri"]["pct_change"])
    pooled = {
        "W_base": Wb, "E_base": Eb, "G_base_pct": float(Gb), "W_end": We, "E_end": Ee,
        "G_end_pct": float(Ge), "delta_gap_pp": float(delta), "gap_fall_magnitude_pp": float(-delta),
        "weekday_mean_pct_change": float(100.0 * (We / Wb - 1.0)),
        "weekend_mean_pct_change": float(100.0 * (Ee / Eb - 1.0)),
        "total_births_base": int(sb["total_births"]), "total_births_end": int(se["total_births"]),
        "total_births_change_count": int(se["total_births"] - sb["total_births"]),
        "total_births_pct_change": float(100.0 * (se["total_births"] / sb["total_births"] - 1.0)),
        "weekday_total_base": int(sb["weekday_total"]), "weekday_total_end": int(se["weekday_total"]),
        "weekday_total_change_count": int(se["weekday_total"] - sb["weekday_total"]),
        "weekday_total_pct_change": float(100.0 * (se["weekday_total"] / sb["weekday_total"] - 1.0)),
        "weekend_total_base": int(sb["weekend_total"]), "weekend_total_end": int(se["weekend_total"]),
        "weekend_total_change_count": int(se["weekend_total"] - sb["weekend_total"]),
        "weekend_total_pct_change": float(100.0 * (se["weekend_total"] / sb["weekend_total"] - 1.0)),
        "weekday_dates_base": int(sb["n_weekdays"]), "weekend_dates_base": int(sb["n_weekends"]),
        "weekday_dates_end": int(se["n_weekdays"]), "weekend_dates_end": int(se["n_weekends"]),
        "weekday_counts_by_dow_base": {str(d): int(sb["counts"][d]) for d in range(1, 8)},
        "weekday_counts_by_dow_end": {str(d): int(se["counts"][d]) for d in range(1, 8)},
    }
    years_stats = {str(base): {"means_by_dow": {str(d): float(sb["means"][d]) for d in range(1, 8)},
                               "totals_by_dow": {str(d): int(sb["totals"][d]) for d in range(1, 8)},
                               "counts_by_dow": {str(d): int(sb["counts"][d]) for d in range(1, 8)},
                               "W": float(sb["W"]), "E": float(sb["E"]), "G_pct": float(sb["G_pct"]),
                               "total_births": int(sb["total_births"]), "weekend_total": int(sb["weekend_total"]),
                               "weekday_total": int(sb["weekday_total"]), "n_weekdays": int(sb["n_weekdays"]),
                               "n_weekends": int(sb["n_weekends"])},
                   str(end): {"means_by_dow": {str(d): float(se["means"][d]) for d in range(1, 8)},
                              "totals_by_dow": {str(d): int(se["totals"][d]) for d in range(1, 8)},
                              "counts_by_dow": {str(d): int(se["counts"][d]) for d in range(1, 8)},
                              "W": float(se["W"]), "E": float(se["E"]), "G_pct": float(se["G_pct"]),
                              "total_births": int(se["total_births"]), "weekend_total": int(se["weekend_total"]),
                              "weekday_total": int(se["weekday_total"]), "n_weekdays": int(se["n_weekdays"]),
                              "n_weekends": int(se["n_weekends"])}}
    return {"base_year": base, "end_year": end, "years_stats": years_stats,
            "weekday_rows": weekday_rows, "group_rows": group_rows, "pooled": pooled,
            "decomposition": decomp, "uniform_baseline": uniform, "D_point": float(D),
            "abs_D_point": float(abs(D))}


def _group_draw(mb: dict[tuple[int, int], np.ndarray], counts: dict[int, dict[int, int]],
                y: int, dows: list[int], B: int) -> np.ndarray:
    total_dates = sum(int(counts[y][d]) for d in dows)
    out = np.zeros(B, dtype=np.float64)
    for d in dows:
        out = out + mb[(y, d)] * float(counts[y][d])
    return out / float(total_dates)


def make_bundle(mb: dict[tuple[int, int], np.ndarray], counts: dict[int, dict[int, int]],
                base: int, end: int, B: int) -> dict[str, np.ndarray]:
    y0, y1 = base, end
    draws: dict[str, np.ndarray] = {}
    for d in range(1, 8):
        m0, m1 = mb[(y0, d)], mb[(y1, d)]
        draws[f"weekday_{d}"] = 100.0 * (m1 - m0) / m0
    gy: dict[str, dict[int, np.ndarray]] = {}
    for g, dows in GROUP_DOWS.items():
        g0 = _group_draw(mb, counts, y0, dows, B)
        g1 = _group_draw(mb, counts, y1, dows, B)
        gy[g] = {y0: g0, y1: g1}
        draws[f"group_{g}"] = 100.0 * (g1 - g0) / g0
    W0, E0 = gy["weekday"][y0], gy["weekend"][y0]
    W1, E1 = gy["weekday"][y1], gy["weekend"][y1]
    G0 = 100.0 * (W0 - E0) / W0
    G1 = 100.0 * (W1 - E1) / W1
    delta = G1 - G0
    GE = 100.0 * (W0 - E1) / W0
    GW = 100.0 * (W1 - E0) / W1
    CE = GE - G0
    CW = GW - G0
    sumC = CE + CW
    inter = delta - sumC
    draws.update({"gap_G_base": G0, "gap_G_end": G1, "gap_delta": delta, "gap_fall": G0 - G1,
                  "dec_G_E": GE, "dec_G_W": GW, "dec_C_E": CE, "dec_C_W": CW,
                  "dec_sum_C": sumC, "dec_interaction": inter,
                  "dec_share_E": CE / delta, "dec_share_W": CW / delta, "dec_recovery": sumC / delta,
                  "D": draws["group_TTh"] - draws["group_MonFri"],
                  "delta_prop": np.zeros(B, dtype=np.float64)})
    return draws


def day_layout(rows_by_year: dict[int, list[dict[str, Any]]], base: int, end: int, B: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mb: dict[tuple[int, int], np.ndarray] = {}
    counts: dict[int, dict[int, int]] = {}
    n_by_dow: dict[str, dict[str, int]] = {}
    for y in (base, end):
        rs = rows_by_year[y]
        cts = {d: sum(1 for r in rs if r["dow"] == d) for d in range(1, 8)}
        counts[y] = cts
        n_by_dow[str(y)] = {}
        for dow in range(1, 8):
            arr = np.array([float(r["births"]) for r in rs if r["dow"] == dow], dtype=np.float64)
            n = int(arr.size)
            if n != cts[dow]:
                raise ValueError(f"day layout {y} dow {dow}: array size {n} != count {cts[dow]}")
            n_by_dow[str(y)][str(dow)] = n
            idx = rng.integers(0, n, size=(B, n))
            mb[(y, dow)] = arr[idx].mean(axis=1)
    return {"mboot": mb, "counts": counts, "n_by_dow": n_by_dow}


def block_layout(rows_by_year: dict[int, list[dict[str, Any]]], base: int, end: int, B: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mb: dict[tuple[int, int], np.ndarray] = {}
    counts: dict[int, dict[int, int]] = {}
    info: dict[str, Any] = {}
    for y in (base, end):
        rs = rows_by_year[y]
        blocks = np.zeros((52, 7), dtype=np.float64)
        for k in range(52):
            seen = []
            for j in range(7):
                r = rs[7 * k + j]
                seen.append(r["dow"])
                blocks[k, r["dow"] - 1] = float(r["births"])
            if sorted(seen) != list(range(1, 8)):
                raise ValueError(f"block {k} of {y} does not contain dow 1..7 once")
        if rs[0]["iso"] != f"{y}-01-01" or rs[364]["iso"] != f"{y}-12-31":
            raise ValueError(f"block year {y}: first/last date is not Jan1/Dec31")
        trailing = int(rs[364]["dow"])
        expected = {d: (53 if d == trailing else 52) for d in range(1, 8)}
        actual = {d: sum(1 for r in rs if r["dow"] == d) for d in range(1, 8)}
        if actual != expected:
            raise ValueError(f"block year {y}: dow counts {actual} != expected {expected}")
        info[str(y)] = {"n_blocks": 52, "leftover_iso": rs[364]["iso"], "leftover_dow": trailing,
                        "first_block_first_date": rs[0]["iso"], "last_full_block_last_date": rs[363]["iso"]}
        idx = rng.integers(0, 52, size=(B, 52))
        for dow in range(1, 8):
            sampled = blocks[:, dow - 1][idx]
            mb[(y, dow)] = sampled.mean(axis=1)
        counts[y] = {d: 52 for d in range(1, 8)}
    return {"mboot": mb, "counts": counts, "block_infos": info}


def digest_draws(draws: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(draws):
        h.update(key.encode("utf-8"))
        h.update(np.ascontiguousarray(draws[key], dtype=np.float64).tobytes())
    return h.hexdigest()


def summarize(arr: np.ndarray, point: float | None, statistic: str) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float64)
    n = int(arr.size)
    finite = np.isfinite(arr)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    se1 = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se0 = float(np.std(arr, ddof=0))
    out: dict[str, Any] = {
        "statistic": statistic, "n_draws": n, "finite": bool(finite.all()),
        "finite_count": int(finite.sum()), "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()), "median": float(np.median(arr)),
        "ci_low_95": float(lo), "ci_high_95": float(hi),
        "bootstrap_se": se1, "bootstrap_se_ddof1": se1, "bootstrap_se_ddof0": se0,
        "prob_gt_zero": float(np.mean(arr > 0.0)), "prob_lt_zero": float(np.mean(arr < 0.0)),
        "prob_le_zero": float(np.mean(arr <= 0.0)), "prob_ge_zero": float(np.mean(arr >= 0.0)),
        "prob_le_minus_2pct": float(np.mean(arr <= -2.0)), "prob_ge_plus_2pct": float(np.mean(arr >= 2.0)),
        "prob_ge_plus_1pt": float(np.mean(arr >= 1.0)), "prob_le_minus_1pt": float(np.mean(arr <= -1.0)),
        "draw_min": float(np.min(arr)), "draw_max": float(np.max(arr)),
    }
    if point is not None:
        out["point_estimate"] = float(point)
        out["point_in_interval"] = bool(float(lo) <= float(point) <= float(hi))
    return out


def point_for_key(key: str, point: dict[str, Any]) -> float | None:
    if key.startswith("weekday_"):
        return float(point["weekday_rows"][str(int(key.split("_")[1]))]["pct_change"])
    if key.startswith("group_"):
        return float(point["group_rows"][key.split("_", 1)[1]]["pct_change"])
    table = {"gap_G_base": float(point["pooled"]["G_base_pct"]), "gap_G_end": float(point["pooled"]["G_end_pct"]),
             "gap_delta": float(point["pooled"]["delta_gap_pp"]), "gap_fall": float(point["pooled"]["gap_fall_magnitude_pp"]),
             "dec_G_E": float(point["decomposition"]["G_E_pct"]), "dec_G_W": float(point["decomposition"]["G_W_pct"]),
             "dec_C_E": float(point["decomposition"]["C_E_pp"]), "dec_C_W": float(point["decomposition"]["C_W_pp"]),
             "dec_sum_C": float(point["decomposition"]["sum_C_pp"]),
             "dec_interaction": float(point["decomposition"]["interaction_pp"]),
             "dec_share_E": float(point["decomposition"]["share_E"]) if point["decomposition"]["share_E"] is not None else None,
             "dec_share_W": float(point["decomposition"]["share_W"]) if point["decomposition"]["share_W"] is not None else None,
             "dec_recovery": float(point["decomposition"]["recovery"]) if point["decomposition"]["recovery"] is not None else None,
             "D": float(point["D_point"]), "delta_prop": float(point["uniform_baseline"]["delta_prop_pp"])}
    return table.get(key)


def summarize_bundle(draws: dict[str, np.ndarray], point: dict[str, Any]) -> dict[str, Any]:
    wd = {str(d): summarize(draws[f"weekday_{d}"], point_for_key(f"weekday_{d}", point), f"weekday_{d}_percent_change") for d in range(1, 8)}
    gr = {g: summarize(draws[f"group_{g}"], point_for_key(f"group_{g}", point), f"group_{g}_percent_change") for g in GROUP_DOWS}
    gp = {k: summarize(draws[k], point_for_key(k, point), k) for k in ("gap_G_base", "gap_G_end", "gap_delta", "gap_fall")}
    dc = {k: summarize(draws[k], point_for_key(k, point), k) for k in ("dec_G_E", "dec_G_W", "dec_C_E", "dec_C_W",
                                                                      "dec_sum_C", "dec_interaction", "dec_share_E",
                                                                      "dec_share_W", "dec_recovery")}
    return {"weekday": wd, "group": gr, "gap": gp, "decomposition": dc,
            "D": summarize(draws["D"], point_for_key("D", point), "D_tth_minus_monfri"),
            "uniform_proportional_delta": summarize(draws["delta_prop"], point_for_key("delta_prop", point),
                                                    "delta_prop_uniform_proportional_decline")}


def evaluate_local(point: dict[str, Any], stats: dict[str, Any]) -> tuple[dict[str, bool], str]:
    p = {d: float(point["weekday_rows"][str(d)]["pct_change"]) for d in range(1, 8)}
    pg = {g: float(point["group_rows"][g]["pct_change"]) for g in GROUP_DOWS}
    Dp = float(point["D_point"])
    tth, wk = stats["group"]["TTh"], stats["group"]["weekend"]
    dstat = stats["D"]
    delta_ci = stats["gap"]["gap_delta"]
    dec = point["decomposition"]
    gap_fall = float(point["pooled"]["gap_fall_magnitude_pp"])
    bands = (p[2] <= -2.0 and p[3] <= -2.0 and p[4] <= -2.0 and p[6] >= 2.0 and p[7] >= 2.0
             and abs(p[1]) <= 0.5 and abs(p[5]) <= 0.5)
    exp_int = bool(float(tth["ci_high_95"]) < 0.0 and float(wk["ci_low_95"]) > 0.0)
    exp = bool(bands and exp_int)
    all_neg = all(p[d] < 0.0 for d in range(1, 6))
    wk_pts = p[6] < 2.0 and p[7] < 2.0
    wk_low, wk_high = float(wk["ci_low_95"]), float(wk["ci_high_95"])
    wk_holds = wk_low <= 0.0
    alt_below = wk_high <= 0.0
    alt_strict = wk_low <= 0.0 <= wk_high
    sep = Dp <= -1.0
    absd = abs(Dp) >= 1.0
    dlo, dhi = float(dstat["ci_low_95"]), float(dstat["ci_high_95"])
    dinc = dlo <= 0.0 <= dhi
    dneg = dhi < 0.0
    absd_ci = dlo > 0.0 or dhi < 0.0
    wk_only = all_neg and wk_pts and wk_holds and sep
    uniform = all_neg and dinc
    wk_le = abs(pg["weekend"]) <= 1.0
    wk_lt = abs(pg["weekend"]) < 1.0
    no_mat = wk_le
    if exp:
        verdict = "expected_weekday_redistribution"
    elif wk_only:
        verdict = "weekday_only_fall"
    elif uniform:
        verdict = "uniform_weekday_fall"
    elif no_mat:
        verdict = "no_material_difference"
    else:
        verdict = "cannot_tell"
    t_diag = all(float(stats["weekday"][str(d)]["ci_high_95"]) <= -0.5 for d in (2, 3, 4))
    s_diag = all(float(stats["weekday"][str(d)]["ci_low_95"]) >= 0.0 for d in (6, 7))
    strict = bool(t_diag and s_diag)
    gap1 = gap_fall >= 1.0
    dci_ex = dhi < 0.0 or dlo > 0.0
    share_ok = (dec["share_W"] is not None) and float(dec["share_W"]) >= 0.90
    boos = {
        "bands_expected": bool(bands), "expected_intervals": exp_int,
        "expected_weekday_redistribution": exp, "all_five_weekday_negative": bool(all_neg),
        "weekend_points_under_plus2": bool(wk_pts), "weekend_ci_holds_zero_or_below": bool(wk_holds),
        "alt_entirely_below": bool(alt_below), "alt_strict_includes_zero": bool(alt_strict),
        "tth_monfri_separated": bool(sep), "abs_D_ge_1": bool(absd),
        "D_ci_includes_zero": bool(dinc), "D_ci_entirely_negative": bool(dneg),
        "abs_D_ci_excludes_zero": bool(absd_ci), "weekday_only_fall": bool(wk_only),
        "uniform_weekday_fall": bool(uniform), "weekend_change_within_1pct": bool(wk_le),
        "weekend_change_strictly_within_1pct": bool(wk_lt), "no_material_difference": bool(no_mat),
        "strict_band_guard_diagnostic": strict, "gap_fall_at_least_1pt_diagnostic": bool(gap1),
        "gap_delta_ci_excludes_zero_diagnostic": bool(dci_ex),
        "weekday_only_share_at_least_0_90_diagnostic": int(share_ok),
    }
    return boos, verdict


def sign_class(stats: dict[str, Any], kind: str, key: str) -> str:
    if kind == "weekday":
        s = stats["weekday"][str(key)]
    elif kind == "group":
        s = stats["group"][key]
    else:
        s = stats["D"]
    lo, hi = float(s["ci_low_95"]), float(s["ci_high_95"])
    if hi < 0.0:
        return "entirely_negative"
    if lo > 0.0:
        return "entirely_positive"
    return "includes_or_touches_zero"


def combine_local(point: dict[str, Any], d_stats: dict[str, Any], b_stats: dict[str, Any]) -> dict[str, Any]:
    dboos, dver = evaluate_local(point, d_stats)
    bboos, bver = evaluate_local(point, b_stats)
    same = bver == dver
    sign = bool(float(b_stats["group"]["weekend"]["ci_low_95"]) <= 0.0
                and float(b_stats["D"]["ci_high_95"]) < 0.0
                and float(b_stats["group"]["TTh"]["ci_high_95"]) < 0.0)
    ok = bool(same or (dver == "weekday_only_fall" and sign))
    sens = not ok
    disagree = bver != dver
    eff = dver if ok else "cannot_tell"
    if dver != "weekday_only_fall" and bver != dver and not same:
        eff = "cannot_tell"
        sens = True
    dh = {"weekend_low_le0": bool(float(d_stats["group"]["weekend"]["ci_low_95"]) <= 0.0),
          "D_high_lt0": bool(float(d_stats["D"]["ci_high_95"]) < 0.0),
          "TTh_high_lt0": bool(float(d_stats["group"]["TTh"]["ci_high_95"]) < 0.0)}
    bh = {"weekend_low_le0": bool(float(b_stats["group"]["weekend"]["ci_low_95"]) <= 0.0),
          "D_high_lt0": bool(float(b_stats["D"]["ci_high_95"]) < 0.0),
          "TTh_high_lt0": bool(float(b_stats["group"]["TTh"]["ci_high_95"]) < 0.0)}
    classes_all = [sign_class(d_stats, "weekday", d) == sign_class(b_stats, "weekday", d) for d in range(1, 8)]
    classes_all += [sign_class(d_stats, "group", g) == sign_class(b_stats, "group", g) for g in GROUP_DOWS]
    classes_all.append(sign_class(d_stats, "D", "D") == sign_class(b_stats, "D", "D"))
    return {
        "day_booleans": dboos, "block_booleans": bboos,
        "verdict_day_level": dver, "verdict_block": bver,
        "block_confirms_same_branch": bool(same), "block_sign_level_confirms_weekday_only_fall": bool(sign),
        "block_confirms_boolean": bool(ok), "block_confirms": bool(ok),
        "block_sign_level_confirms": bool(sign),
        "block_sign_level_criteria": {"block_weekend_group_ci_low_95_le_0": bh["weekend_low_le0"],
                                      "block_D_ci_high_95_lt_0": bh["D_high_lt0"],
                                      "block_TTh_group_ci_high_95_lt_0": bh["TTh_high_lt0"]},
        "day_block_signs_agree": bool(dh == bh), "all_interval_sign_classes_agree": bool(all(classes_all)),
        "verdict_sensitivity_dependent": bool(sens), "block_disagreement": bool(disagree),
        "effective_verdict": eff,
    }


def max_numeric_diff(rec: Any, target: Any, keys: list[str]) -> tuple[float, int]:
    worst = 0.0
    count = 0
    for k in keys:
        a = rec.get(k)
        b = target.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None:
            raise ValueError(f"numeric key {k}: recomputed={a}, target={b}")
        af, bf = float(a), float(b)
        if math.isfinite(af) and math.isfinite(bf):
            worst = max(worst, abs(af - bf))
            count += 1
    return worst, count


def compare_stats(rec_stats: dict[str, Any], target_stats: dict[str, Any]) -> tuple[float, int, list[dict[str, Any]]]:
    worst, count, misses = 0.0, 0, []
    rec_groups = {"weekday": [str(d) for d in range(1, 8)], "group": list(GROUP_DOWS),
                  "gap": ["gap_G_base", "gap_G_end", "gap_delta", "gap_fall"],
                  "decomposition": ["dec_G_E", "dec_G_W", "dec_C_E", "dec_C_W", "dec_sum_C",
                                    "dec_interaction", "dec_share_E", "dec_share_W", "dec_recovery"],
                  "D": [None], "uniform_proportional_delta": [None]}
    for grp, subs in rec_groups.items():
        target_sub = target_stats[grp]
        rec_sub = rec_stats[grp]
        if grp in ("weekday", "group", "gap", "decomposition"):
            keys = subs if grp != "weekday" else subs
            pairs = [(k, rec_sub[k], target_sub[k]) for k in keys]
        else:
            pairs = [(grp, rec_sub, target_sub)]
        for label, rs, ts in pairs:
            for k in STAT_NUMERIC:
                a = rs.get(k)
                b = ts.get(k)
                if a is None and b is None:
                    continue
                if a is None or b is None:
                    raise ValueError(f"stat {grp}/{label}/{k}: recomputed={a}, target={b}")
                d = abs(float(a) - float(b))
                worst = max(worst, d)
                count += 1
                if d > 1e-9:
                    misses.append({"path": f"{grp}/{label}/{k}", "recomputed": float(a), "target": float(b), "abs_diff": d})
    return worst, count, misses


def build_pair_audit(harm_rows: list[dict[str, Any]], base: int, end: int, target_pair: dict[str, Any],
                     target_verdict: dict[str, Any], B: int, seed: int) -> dict[str, Any]:
    rows_by_year = {base: rows_of_year(harm_rows, base), end: rows_of_year(harm_rows, end)}
    pt = recompute_point(rows_by_year, base, end)
    day_mb = day_layout(rows_by_year, base, end, B, seed)
    day_draws = make_bundle(day_mb["mboot"], day_mb["counts"], base, end, B)
    day_stats = summarize_bundle(day_draws, pt)
    block_mb = block_layout(rows_by_year, base, end, B, seed)
    block_draws = make_bundle(block_mb["mboot"], block_mb["counts"], base, end, B)
    block_stats = summarize_bundle(block_draws, pt)
    comb = combine_local(pt, day_stats, block_stats)

    # Point diffs
    pcount = 0
    pworst = 0.0
    target_pt = target_pair["point_analysis"]
    for d in range(1, 8):
        for k in ("mean_base", "mean_end", "pct_change", "n_dates_base", "n_dates_end", "total_base", "total_end"):
            a, b = pt["weekday_rows"][str(d)][k], target_pt["weekday_rows"][str(d)][k]
            pworst = max(pworst, abs(float(a) - float(b)))
            pcount += 1
    for g in GROUP_DOWS:
        for k in ("mean_base", "mean_end", "pct_change", "n_dates_base", "n_dates_end", "total_base", "total_end"):
            a, b = pt["group_rows"][g][k], target_pt["group_rows"][g][k]
            pworst = max(pworst, abs(float(a) - float(b)))
            pcount += 1
    for k, v in pt["pooled"].items():
        tv = target_pt["pooled"][k]
        if isinstance(v, dict):
            for kk in ("1", "2", "3", "4", "5", "6", "7"):
                pworst = max(pworst, abs(float(v[kk]) - float(tv[kk])))
                pcount += 1
        else:
            pworst = max(pworst, abs(float(v) - float(tv)))
            pcount += 1
    for k, v in pt["decomposition"].items():
        if isinstance(v, bool) or v is None or isinstance(v, dict):
            continue
        pworst = max(pworst, abs(float(v) - float(target_pt["decomposition"][k])))
        pcount += 1
    for k in ("K_total_ratio", "W_prop", "E_prop", "G_prop_pct", "G_base_pct", "delta_prop_pp",
              "delta_prop_numeric_residual"):
        pworst = max(pworst, abs(float(pt["uniform_baseline"][k]) - float(target_pt["uniform_baseline"][k])))
        pcount += 1
    pworst = max(pworst, abs(float(pt["D_point"]) - float(target_pt["D_point"])))
    pcount += 1
    # years_stats core fields
    for y in (str(base), str(end)):
        for d in range(1, 8):
            pworst = max(pworst, abs(float(pt["years_stats"][y]["means_by_dow"][str(d)]) - float(target_pt["years_stats"][y]["means_by_dow"][str(d)])))
            pcount += 1
        for k in ("W", "E", "G_pct", "total_births", "weekend_total", "weekday_total"):
            pworst = max(pworst, abs(float(pt["years_stats"][y][k]) - float(target_pt["years_stats"][y][k])))
            pcount += 1

    day_worst, day_count, day_misses = compare_stats(day_stats, target_pair["day_level"]["stats"])
    block_worst, block_count, block_misses = compare_stats(block_stats, target_pair["block_level"]["stats"])

    dig_matches = {
        "day": digest_draws(day_draws) == target_pair["day_level"]["draw_bundle_digest_sha256"],
        "block": digest_draws(block_draws) == target_pair["block_level"]["draw_bundle_digest_sha256"],
    }
    dig_recomputed = {"day": digest_draws(day_draws), "block": digest_draws(block_draws)}

    # Boolean comparisons (day booleans, block booleans, combined verdict/confirmation fields).
    mismatches: list[dict[str, Any]] = []
    compared = 0
    stored_day = target_verdict["day_level"]["booleans"]
    stored_block = target_verdict["block_level"]["booleans"]
    for key, val in comb["day_booleans"].items():
        compared += 1
        if key in stored_day and bool(stored_day[key]) != bool(val):
            mismatches.append({"scope": "day_booleans", "key": key, "recomputed": bool(val), "stored": bool(stored_day[key])})
    for key, val in comb["block_booleans"].items():
        compared += 1
        if key in stored_block and bool(stored_block[key]) != bool(val):
            mismatches.append({"scope": "block_booleans", "key": key, "recomputed": bool(val), "stored": bool(stored_block[key])})
    target_conf = target_verdict["confirmation"]
    top_fields = {
        "verdict_day_level": comb["verdict_day_level"], "verdict_block": comb["verdict_block"],
        "block_confirms_same_branch": comb["block_confirms_same_branch"],
        "block_sign_level_confirms_weekday_only_fall": comb["block_sign_level_confirms_weekday_only_fall"],
        "block_confirms_boolean": comb["block_confirms_boolean"],
        "block_sign_level_criteria": comb["block_sign_level_criteria"],
        "day_block_signs_agree": comb["day_block_signs_agree"],
        "all_interval_sign_classes_agree": comb["all_interval_sign_classes_agree"],
        "verdict_sensitivity_dependent": comb["verdict_sensitivity_dependent"],
        "block_disagreement": comb["block_disagreement"],
        "effective_verdict": comb["effective_verdict"],
    }
    for key, val in top_fields.items():
        compared += 1
        if isinstance(val, dict):
            for kk, vv in val.items():
                stored = target_conf["block_sign_level_criteria"].get(kk)
                if stored is None or bool(stored) != bool(vv):
                    mismatches.append({"scope": "confirmation", "key": f"block_sign_level_criteria.{kk}", "recomputed": bool(vv), "stored": stored})
        else:
            if "verdict_" in key or key == "effective_verdict":
                stored = target_verdict[key]
            else:
                stored = target_conf[key]
            equal = (stored == val) if isinstance(val, str) else (bool(stored) == bool(val))
            if not equal:
                mismatches.append({"scope": "confirmation", "key": key, "recomputed": val, "stored": stored})
    return {
        "point_max_abs_diff": pworst, "point_fields_compared": pcount,
        "day_stats_max_abs_diff": day_worst, "day_stats_fields_compared": day_count, "day_stats_misses": day_misses,
        "block_stats_max_abs_diff": block_worst, "block_stats_fields_compared": block_count, "block_stats_misses": block_misses,
        "digests": {"recomputed": dig_recomputed, "match": dig_matches},
        "booleans_compared": compared, "boolean_mismatches": mismatches,
        "verdict_effective_recomputed": comb["effective_verdict"],
        "verdict_effective_matches": comb["effective_verdict"] == target_verdict["effective_verdict"],
        "block_confirms_recomputed": comb["block_confirms_boolean"],
        "verdict_day_recomputed": comb["verdict_day_level"],
        "verdict_block_recomputed": comb["verdict_block"],
    }


def _rel_to_workspace(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent raw-CSV recheck of 2009-anchored birth-gap results")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    cdc_rows, cdc_bytes, cdc_sha = read_raw(data_dir / CDC_FILE)
    ssa_rows, ssa_bytes, ssa_sha = read_raw(data_dir / SSA_FILE)
    harm_rows, harm_info = harmonize(cdc_rows, ssa_rows)
    counts_2009 = len(rows_of_year(harm_rows, 2009))
    counts_2010 = len(rows_of_year(harm_rows, 2010))
    counts_2014 = len(rows_of_year(harm_rows, 2014))

    results = json.loads((results_dir / "experiment_results.json").read_text())
    verdicts = json.loads((results_dir / "verdict.json").read_text())
    primary_target = results["primary"]
    baseline_target = results["baseline"]
    B = int(primary_target["bootstrap_draws"])
    seed = int(primary_target["seed"])
    B_base = int(baseline_target["bootstrap_draws"])
    seed_base = int(baseline_target["seed"])
    if B_base != B or seed_base != seed:
        raise ValueError("primary and baseline bootstrap settings differ; expected same seed/B")

    pa = build_pair_audit(harm_rows, 2009, 2014, primary_target, verdicts["primary"], B, seed)
    ba = build_pair_audit(harm_rows, 2010, 2014, baseline_target, verdicts["comparison_baseline"], B, seed)

    cats = {
        "point_primary": float(pa["point_max_abs_diff"]),
        "day_stats_primary": float(pa["day_stats_max_abs_diff"]),
        "block_stats_primary": float(pa["block_stats_max_abs_diff"]),
        "point_baseline": float(ba["point_max_abs_diff"]),
        "day_stats_baseline": float(ba["day_stats_max_abs_diff"]),
        "block_stats_baseline": float(ba["block_stats_max_abs_diff"]),
    }
    overall = max(cats.values())
    digests = {
        "primary_day": {"recomputed": pa["digests"]["recomputed"]["day"],
                        "results": primary_target["day_level"]["draw_bundle_digest_sha256"],
                        "match": bool(pa["digests"]["match"]["day"])},
        "primary_block": {"recomputed": pa["digests"]["recomputed"]["block"],
                          "results": primary_target["block_level"]["draw_bundle_digest_sha256"],
                          "match": bool(pa["digests"]["match"]["block"])},
        "baseline_day": {"recomputed": ba["digests"]["recomputed"]["day"],
                         "results": baseline_target["day_level"]["draw_bundle_digest_sha256"],
                         "match": bool(ba["digests"]["match"]["day"])},
        "baseline_block": {"recomputed": ba["digests"]["recomputed"]["block"],
                           "results": baseline_target["block_level"]["draw_bundle_digest_sha256"],
                           "match": bool(ba["digests"]["match"]["block"])},
    }
    all_mismatches = pa["boolean_mismatches"] + [dict(m, scope="baseline_" + str(m.get("scope"))) for m in ba["boolean_mismatches"]]
    booleans_equal = len(all_mismatches) == 0
    n_booleans_compared = pa["booleans_compared"] + ba["booleans_compared"]
    out = {
        "script": "results/independent_recheck.py",
        "no_main_code_imports": True,
        "imports": ["argparse", "csv", "datetime", "hashlib", "json", "math", "pathlib", "sys", "numpy"],
        "note": ("Self-contained audit: reads raw CSVs directly, rebuilds harmonized series and point estimates, "
                 "reruns day-level and seven-day-block shared trimmed arrays with independent code using the same "
                 "pre-registered RNG order (seed 12345 per method; B from canonical results), then compares numeric "
                 "fields, digests and verdict booleans against canonical results/ JSON. No src.* imports."),
        "raw_files": {
            "cdc": {"filename": CDC_FILE, "bytes": int(cdc_bytes), "sha256": cdc_sha, "rows": len(cdc_rows)},
            "ssa": {"filename": SSA_FILE, "bytes": int(ssa_bytes), "sha256": ssa_sha, "rows": len(ssa_rows)},
            "harmonized": {**harm_info, "cdc_rows_used": int(harm_info["cdc_rows_used"]),
                            "ssa_rows_used": int(harm_info["ssa_rows_used"])},
        },
        "raw_csv_recount": {"cdc_rows": len(cdc_rows), "ssa_rows": len(ssa_rows),
                            "harmonized_dates": int(harm_info["n_dates"]), "harmonized_fingerprint": harm_info["fingerprint"],
                            "primary_2009_dates": counts_2009, "primary_2010_dates": counts_2010, "primary_2014_dates": counts_2014},
        "bootstrap_settings": {"seed": seed, "bootstrap_draws": B, "dawn_note": "same seed/B for primary 2009->2014 and baseline 2010->2014",
                               "day_rng_order": "for y in (base,end): dow 1..7, rng.integers(0,n,size=(B,n)), arr[idx].mean(axis=1)",
                               "block_rng_order": "for y in (base,end): one rng.integers(0,52,size=(B,52)) shared across dow columns; blocks from Jan1..Dec30, Dec31 dropped"},
        "max_abs_diff_by_category": cats,
        "overall_max_abs_diff": float(overall),
        "tolerance": 1e-9,
        "n_numeric_fields_compared": int(pa["point_fields_compared"] + pa["day_stats_fields_compared"] + pa["block_stats_fields_compared"]
                                         + ba["point_fields_compared"] + ba["day_stats_fields_compared"] + ba["block_stats_fields_compared"]),
        "numeric_field_counts_by_pair": {
            "primary": {"point": pa["point_fields_compared"], "day_stats": pa["day_stats_fields_compared"],
                        "block_stats": pa["block_stats_fields_compared"]},
            "baseline": {"point": ba["point_fields_compared"], "day_stats": ba["day_stats_fields_compared"],
                         "block_stats": ba["block_stats_fields_compared"]},
        },
        "numeric_misses_over_1e_9": pa["day_stats_misses"] + pa["block_stats_misses"] + ba["day_stats_misses"] + ba["block_stats_misses"],
        "booleans_equal": bool(booleans_equal),
        "boolean_mismatches": all_mismatches,
        "n_booleans_compared": int(n_booleans_compared),
        "verdict_effective_recomputed": pa["verdict_effective_recomputed"],
        "verdict_effective_matches_results": bool(pa["verdict_effective_matches"]),
        "baseline_verdict_effective_recomputed": ba["verdict_effective_recomputed"],
        "baseline_verdict_effective_matches_results": bool(ba["verdict_effective_matches"]),
        "verdict_day_recomputed": pa["verdict_day_recomputed"],
        "verdict_block_recomputed": pa["verdict_block_recomputed"],
        "baseline_verdict_day_recomputed": ba["verdict_day_recomputed"],
        "baseline_verdict_block_recomputed": ba["verdict_block_recomputed"],
        "draw_bundle_digests": digests,
        "all_digests_match": bool(all(v["match"] for v in digests.values())),
        "all_numeric_within_tolerance": bool(overall <= 1e-9),
        "target_files_read": ["experiment_results.json", "verdict.json"],
        "result_path": _rel_to_workspace(results_dir / "independent_recheck.json"),
    }
    (results_dir / "independent_recheck.json").write_text(json.dumps(out, indent=2, sort_keys=False) + "\n")
    print(json.dumps({"overall_max_abs_diff": out["overall_max_abs_diff"], "booleans_equal": out["booleans_equal"],
                      "all_digests_match": out["all_digests_match"], "n_numeric_fields_compared": out["n_numeric_fields_compared"],
                      "verdict_effective_recomputed": out["verdict_effective_recomputed"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
