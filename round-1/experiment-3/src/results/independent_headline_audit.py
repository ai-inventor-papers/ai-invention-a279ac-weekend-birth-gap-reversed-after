"""Independent re-derivation of headline numbers from raw CSV rows and raw bootstrap draws.

This script deliberately does not import or call the artifact's birthgap_* modules.
It reads the two raw tables with csv, recomputes the 730-date point decomposition,
annual 1994/2014 context, trimmed-block and holiday variants, and recomputes
bootstrap quantiles and draw values from results/bootstrap_draws.npz.
It also runs a shuffled-births placebo for the verdict rule and checks the scope
claims made in the prose summary and README.
Run from anywhere: python results/independent_headline_audit.py
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CDC_PATH = DATA / "US_births_1994-2003_CDC_NCHS.csv"
SSA_PATH = DATA / "US_births_2000-2014_SSA.csv"
EXPECTED_SHA = {
    CDC_PATH.name: "2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011",
    SSA_PATH.name: "67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910",
}
EXPECTED_BYTES = {CDC_PATH.name: 64494, SSA_PATH.name: 96748}
STAT_PP = ["G2010", "G2014", "delta", "G_E", "G_W", "C_E", "C_W", "sum_C", "interaction", "G_prop", "delta_prop"]
STAT_FRAC = ["share_E", "share_W", "recovery"]
STAT_ALL = STAT_PP + STAT_FRAC
CORE_CORE_PP = ["delta", "C_E", "C_W", "sum_C", "interaction"]


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["year", "month", "date_of_month", "day_of_week", "births"], reader.fieldnames
        rows = []
        for rec in reader:
            rows.append({
                "year": int(rec["year"]),
                "month": int(rec["month"]),
                "day": int(rec["date_of_month"]),
                "dow": int(rec["day_of_week"]),
                "births": int(rec["births"]),
                "date": dt.date(int(rec["year"]), int(rec["month"]), int(rec["date_of_month"])),
            })
        return rows


def year_stats(rows: list[dict], year: int) -> dict:
    ys = [r for r in rows if r["year"] == year]
    wd = [r["births"] for r in ys if r["dow"] <= 5]
    we = [r["births"] for r in ys if r["dow"] >= 6]
    n_wd, n_we = len(wd), len(we)
    tot_wd, tot_we = sum(wd), sum(we)
    W, E = tot_wd / n_wd, tot_we / n_we
    return {
        "year": year, "n_dates": len(ys), "n_wd": n_wd, "n_we": n_we,
        "tot_wd": tot_wd, "tot_we": tot_we, "total": tot_wd + tot_we,
        "W": W, "E": E, "G": 100.0 * (1.0 - E / W),
    }


def decompose(w10: float, e10: float, w14: float, e14: float) -> dict:
    g10 = 100.0 * (1.0 - e10 / w10)
    g14 = 100.0 * (1.0 - e14 / w14)
    delta = g14 - g10
    ge = 100.0 * (1.0 - e14 / w10)          # weekday mean held at 2010
    gw = 100.0 * (1.0 - e10 / w14)          # weekend mean held at 2010
    ce, cw = ge - g10, gw - g10
    sumc = ce + cw
    inter = delta - sumc
    total = g14 - ge - gw + g10
    inter_alg = 100.0 * (e14 - e10) * (1.0 / w10 - 1.0 / w14)
    return {
        "G2010": g10, "G2014": g14, "delta": delta, "G_E": ge, "G_W": gw,
        "C_E": ce, "C_W": cw, "sum_C": sumc, "interaction": inter,
        "interaction_algebra": inter_alg, "share_E": ce / delta,
        "share_W": cw / delta, "recovery": sumc / delta,
        "G_prop": g10, "delta_prop": 0.0,
    }


def bootstrap_arrays(wd10, we10, wd14, we14, b: int, seed: int):
    rng = np.random.default_rng(seed)
    g10 = np.empty(b); g14 = np.empty(b); ge = np.empty(b); gw = np.empty(b)
    for k in range(b):
        w10 = float(wd10[rng.integers(0, len(wd10), len(wd10))].mean())
        e10 = float(we10[rng.integers(0, len(we10), len(we10))].mean())
        w14 = float(wd14[rng.integers(0, len(wd14), len(wd14))].mean())
        e14 = float(we14[rng.integers(0, len(we14), len(we14))].mean())
        g10[k] = 100.0 * (1.0 - e10 / w10)
        g14[k] = 100.0 * (1.0 - e14 / w14)
        ge[k] = 100.0 * (1.0 - e14 / w10)
        gw[k] = 100.0 * (1.0 - e10 / w14)
    ce, cw = ge - g10, gw - g10
    delta = g14 - g10
    return {
        "G2010": g10, "G2014": g14, "delta": delta, "G_E": ge, "G_W": gw,
        "C_E": ce, "C_W": cw, "sum_C": ce + cw, "interaction": delta - (ce + cw),
        "share_E": ce / delta, "share_W": cw / delta, "recovery": (ce + cw) / delta,
        "G_prop": g10, "delta_prop": np.zeros(b),
    }


def ci_summary(arr: np.ndarray) -> dict:
    return {
        "median": round(float(np.quantile(arr, 0.5)), 2),
        "lo": round(float(np.quantile(arr, 0.025)), 2),
        "hi": round(float(np.quantile(arr, 0.975)), 2),
        "frac_negative": round(float(np.mean(arr < 0.0)), 4),
        "ci_excludes_zero": bool(float(np.quantile(arr, 0.975)) < 0.0 or float(np.quantile(arr, 0.025)) > 0.0),
    }


def verdict_label(point: dict, ci: dict) -> dict:
    delta, ce, cw, rec = point["delta"], point["C_E"], point["C_W"], point["recovery"]
    ci_ce, ci_cw = ci["C_E"], ci["C_W"]
    no_material = abs(delta) < 1.0
    both_expected = (
        ce < 0 and cw < 0 and abs(ce) >= 0.5 and abs(cw) >= 0.5
        and ci_ce["hi"] < 0.0 and ci_cw["hi"] < 0.0 and rec >= 0.80
    )
    one_interval_zero = (ci_ce["lo"] <= 0.0 <= ci_ce["hi"]) or (ci_cw["lo"] <= 0.0 <= ci_cw["hi"])
    one_side_whole = abs(ce) >= abs(delta) or abs(cw) >= abs(delta)
    if no_material:
        label = "no material difference"
    elif both_expected:
        label = "both sides contribute as expected"
    elif one_side_whole:
        label = "the other way (one side alone accounts for the whole fall)"
    elif one_interval_zero:
        label = "cannot tell; literal other-way flag recorded"
    else:
        label = "cannot tell; criteria not met"
    return {"label": label, "booleans": {"no_material": no_material, "both_expected": both_expected,
                                         "one_interval_zero": one_interval_zero, "one_side_whole": one_side_whole}}


def main() -> None:
    out = {"audit_definition": "independent recomputation from raw CSV rows and bootstrap draws; no birthgap_* imports"}
    # Raw files: bytes, SHA-256, rows, calendar mismatches
    cdc = read_rows(CDC_PATH)
    ssa = read_rows(SSA_PATH)
    raw = {}
    for path, rows in [(CDC_PATH, cdc), (SSA_PATH, ssa)]:
        blob = path.read_bytes()
        raw[path.name] = {
            "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            "rows": len(rows), "bytes_match": len(blob) == EXPECTED_BYTES[path.name],
            "sha_match": hashlib.sha256(blob).hexdigest() == EXPECTED_SHA[path.name],
            "calendar_mismatches": sum(1 for r in rows if r["date"].weekday() + 1 != r["dow"]),
            "duplicate_dates": len(rows) - len({r["date"] for r in rows}),
        }
    out["raw_files"] = raw
    mismatch_total = sum(v["calendar_mismatches"] for v in raw.values())
    dup_total = sum(v["duplicate_dates"] for v in raw.values())
    # Harmonized series = CDC years <=1999 + SSA years >=2000
    harm = [r for r in cdc if r["year"] <= 1999] + [r for r in ssa if r["year"] >= 2000]
    harm_dates = {r["date"] for r in harm}
    overlap_cdc = {r["date"] for r in cdc if 2000 <= r["year"] <= 2003}
    overlap_ssa = {r["date"] for r in ssa if 2000 <= r["year"] <= 2003}
    overlap = sorted(overlap_cdc & overlap_ssa)
    out["harmonized"] = {
        "n_rows": len(harm), "n_unique_dates": len(harm_dates),
        "min_date": min(harm_dates).isoformat(), "max_date": max(harm_dates).isoformat(),
        "overlap_n_dates": len(overlap),
    }
    # Piece rows: all 2010 and 2014 SSA rows
    piece = [r for r in ssa if r["year"] in (2010, 2014)]
    ys10 = year_stats(piece, 2010); ys14 = year_stats(piece, 2014)
    pt = decompose(ys10["W"], ys10["E"], ys14["W"], ys14["E"])
    # Extra headline quantities
    weekday_mean_change = ys14["W"] - ys10["W"]
    weekend_mean_change = ys14["E"] - ys10["E"]
    weekday_mean_pct = 100.0 * weekday_mean_change / ys10["W"]
    weekend_mean_pct = 100.0 * weekend_mean_change / ys10["E"]
    total_pct = 100.0 * (ys14["total"] / ys10["total"] - 1.0)
    weekday_total_change = ys14["tot_wd"] - ys10["tot_wd"]
    weekend_total_change = ys14["tot_we"] - ys10["tot_we"]
    total_change = ys14["total"] - ys10["total"]
    shares = {"weekend_2010_pct": 100.0 * ys10["tot_we"] / ys10["total"],
              "weekend_2014_pct": 100.0 * ys14["tot_we"] / ys14["total"]}
    K = ys14["total"] / ys10["total"]
    g_prop_explicit = 100.0 * (1.0 - (K * ys10["E"]) / (K * ys10["W"]))
    abs_fall_equiv = abs(pt["delta"]) * ys10["W"] / 100.0
    out["piece"] = {
        "n_rows": len(piece), "n_years": sorted({r["year"] for r in piece}),
        "row_count_by_year": {int(y): sum(r["year"] == y for r in piece) for y in (2010, 2014)},
        "weekday_weekend_dates_by_year": {y: [ys10["n_wd"], ys10["n_we"]] if y == 2010 else [ys14["n_wd"], ys14["n_we"]] for y in (2010, 2014)},
        "year_stats_2010": {k: ys10[k] for k in ("W", "E", "G", "tot_wd", "tot_we", "total", "n_wd", "n_we")},
        "year_stats_2014": {k: ys14[k] for k in ("W", "E", "G", "tot_wd", "tot_we", "total", "n_wd", "n_we")},
        "point": pt,
        "changes": {
            "weekday_mean_change": weekday_mean_change, "weekday_mean_pct": weekday_mean_pct,
            "weekend_mean_change": weekend_mean_change, "weekend_mean_pct": weekend_mean_pct,
            "weekday_total_change": weekday_total_change, "weekend_total_change": weekend_total_change,
            "total_change": total_change, "total_change_pct": total_pct,
            "weekend_birth_shares": shares, "abs_fall_per_weekday_date_equivalent": abs_fall_equiv,
            "uniform_proportional_K": K, "uniform_proportional_explicit_G": g_prop_explicit,
            "uniform_proportional_explicit_delta": g_prop_explicit - pt["G2010"],
        },
    }
    # Identity residuals
    out["identity_max_abs_residual"] = {
        "C_E_vs_G_E-G2010": abs(pt["C_E"] - (pt["G_E"] - pt["G2010"])),
        "C_W_vs_G_W-G2010": abs(pt["C_W"] - (pt["G_W"] - pt["G2010"])),
        "delta_vs_C_E+C_W+interaction": abs(pt["delta"] - (pt["C_E"] + pt["C_W"] + pt["interaction"])),
        "interaction_vs_alternate_expression": abs(pt["interaction"] - pt["interaction_algebra"]),
    }
    # Annual context from harmonized source rows: 1994 CDC, 2010 SSA, 2014 SSA
    y94 = year_stats([r for r in harm if r["year"] == 1994], 1994)
    y10 = year_stats([r for r in harm if r["year"] == 2010], 2010)
    y14 = year_stats([r for r in harm if r["year"] == 2014], 2014)
    annual = {
        "G1994": y94["G"], "G2010": y10["G"], "G2014": y14["G"],
        "W1994": y94["W"], "E1994": y94["E"], "total1994": y94["total"],
        "change_1994_to_2010": y10["G"] - y94["G"],
        "change_1994_to_2014": y14["G"] - y94["G"],
        "change_2010_to_2014": y14["G"] - y10["G"],
    }
    out["annual_context"] = annual
    # Trimmed block-window point recomputation: first 364 dates/year, drop Dec 31
    trim_rows = []
    dropped = []
    for year in (2010, 2014):
        yr = sorted([r for r in ssa if r["year"] == year], key=lambda r: r["date"])
        trim_rows.extend(yr[:364]); dropped.append({"year": year, "date": yr[-1]["date"].isoformat(), "dow": yr[-1]["dow"], "births": yr[-1]["births"]})
    t10 = year_stats(trim_rows, 2010); t14 = year_stats(trim_rows, 2014)
    pt_trim = decompose(t10["W"], t10["E"], t14["W"], t14["E"])
    pt_trim["G_prop"] = pt_trim["G2010"]; pt_trim["delta_prop"] = 0.0
    diffs_pp = {k: pt_trim[k] - pt[k] for k in STAT_PP}
    diffs_frac = {k: pt_trim[k] - pt[k] for k in STAT_FRAC}
    core_abs = {k: abs(diffs_pp[k]) for k in CORE_CORE_PP}
    all_abs = {k: abs(diffs_pp[k]) for k in STAT_PP}
    frac_abs = {k: abs(diffs_frac[k]) for k in STAT_FRAC}
    max_core = max(core_abs, key=core_abs.get); max_all = max(all_abs, key=all_abs.get); max_frac = max(frac_abs, key=frac_abs.get)
    out["trimmed_window"] = {
        "dropped": dropped, "trimmed_n_wd_n_we": {"2010": [t10["n_wd"], t10["n_we"]], "2014": [t14["n_wd"], t14["n_we"]]},
        "max_core_pp_shift": {"key": max_core, "abs": core_abs[max_core]},
        "max_all_pp_shift": {"key": max_all, "abs": all_abs[max_all]},
        "max_fraction_shift": {"key": max_frac, "abs": frac_abs[max_frac]},
    }
    # Holiday exclusion variants
    HOL = {
        2010: {(1, 1), (5, 31), (7, 4), (9, 6), (11, 25), (12, 25)},
        2014: {(1, 1), (5, 26), (7, 4), (9, 1), (11, 27), (12, 25)},
    }
    def is_holiday(r):
        return (r["month"], r["day"]) in HOL[r["year"]]
    kept_all = [r for r in piece if not is_holiday(r)]
    kept_wdhol = [r for r in piece if not (is_holiday(r) and r["dow"] <= 5)]
    ha10, ha14 = year_stats(kept_all, 2010), year_stats(kept_all, 2014)
    pta = decompose(ha10["W"], ha10["E"], ha14["W"], ha14["E"])
    hw10, hw14 = year_stats(kept_wdhol, 2010), year_stats(kept_wdhol, 2014)
    ptw = decompose(hw10["W"], hw10["E"], hw14["W"], hw14["E"])
    out["holiday_variants"] = {
        "all_holiday_removed_counts_2010": {"removed_wd": sum(is_holiday(r) and r["dow"] <= 5 for r in piece if r["year"] == 2010),
                                          "removed_we": sum(is_holiday(r) and r["dow"] >= 6 for r in piece if r["year"] == 2010),
                                          "kept_wd": ha10["n_wd"], "kept_we": ha10["n_we"]},
        "all_holiday_removed_counts_2014": {"removed_wd": sum(is_holiday(r) and r["dow"] <= 5 for r in piece if r["year"] == 2014),
                                          "removed_we": sum(is_holiday(r) and r["dow"] >= 6 for r in piece if r["year"] == 2014),
                                          "kept_wd": ha14["n_wd"], "kept_we": ha14["n_we"]},
        "all_holiday_point": {"delta": pta["delta"], "C_E": pta["C_E"], "C_W": pta["C_W"], "sum_C": pta["sum_C"], "recovery": pta["recovery"]},
        "weekday_holiday_only_point": {"delta": ptw["delta"], "C_E": ptw["C_E"], "C_W": ptw["C_W"], "sum_C": ptw["sum_C"], "recovery": ptw["recovery"]},
    }
    # Contextual arithmetic constants quoted in the brief / README
    hosp09, hosp14, weekend_rise = 32596, 58743, weekend_total_change
    gain = hosp14 - hosp09
    out["contextual_arithmetic"] = {
        "hosp09": hosp09, "hosp14": hosp14, "gain": gain,
        "gain_pct": 100.0 * gain / hosp09,
        "weekend_rise_raw": weekend_rise,
        "gain_over_weekend_rise_pct": 100.0 * gain / weekend_rise,
        "uniform_two_sevenths_count": gain * 2.0 / 7.0,
        "uniform_two_sevenths_share_of_rise_pct": 100.0 * (gain * 2.0 / 7.0) / weekend_rise,
        "at_2014_weekend_share_count": gain * shares["weekend_2014_pct"] / 100.0,
        "at_2014_weekend_share_share_of_rise_pct": 100.0 * (gain * shares["weekend_2014_pct"] / 100.0) / weekend_rise,
        "note": "rare-event counts are published totals not in the daily CSV; only arithmetic is checked",
    }
    # Bootstrap draws: recompute stats from resampled means independently and compare stored arrays; quantiles.
    z = np.load(RESULTS / "bootstrap_draws.npz", allow_pickle=False)
    bs = {}
    all_finite = True
    nan_ratio_count = 0
    max_abs_draw_diff = {}
    for sens in ("day_level", "seven_day_block"):
        res_w10 = z[f"{sens}__resampled_W10"]; res_e10 = z[f"{sens}__resampled_E10"]
        res_w14 = z[f"{sens}__resampled_W14"]; res_e14 = z[f"{sens}__resampled_E14"]
        g10 = 100.0 * (1.0 - res_e10 / res_w10)
        g14 = 100.0 * (1.0 - res_e14 / res_w14)
        ge = 100.0 * (1.0 - res_e14 / res_w10)
        gw = 100.0 * (1.0 - res_e10 / res_w14)
        delta = g14 - g10
        ce = ge - g10
        cw = gw - g10
        sumc = ce + cw
        rec = {
            "G2010": g10, "G2014": g14, "delta": delta, "G_E": ge, "G_W": gw,
            "C_E": ce, "C_W": cw, "sum_C": sumc, "interaction": delta - sumc,
            "share_E": ce / delta, "share_W": cw / delta, "recovery": sumc / delta,
            "G_prop": g10, "delta_prop": np.zeros(len(res_w10)),
        }
        max_diff = {}
        for key in STAT_ALL:
            stored = z[f"{sens}__{key}"]
            diff = float(np.max(np.abs(stored - rec[key]))) if np.all(np.isfinite(stored)) and np.all(np.isfinite(rec[key])) else float("inf")
            max_diff[key] = diff
        alt = float(np.max(np.abs(z[f"{sens}__interaction_algebra"] - (100.0 * (res_e14 - res_e10) * (1.0 / res_w10 - 1.0 / res_w14)))))
        max_diff["interaction_algebra"] = alt
        # finite / NaN-ratio audit
        nan_count_sens = 0
        resamples_nonzero = bool(np.all(res_w10 != 0) and np.all(res_e10 != 0) and np.all(res_w14 != 0) and np.all(res_e14 != 0))
        for key in STAT_ALL:
            arr = rec[key]
            if not np.all(np.isfinite(arr)):
                nan_count_sens += int(np.sum(~np.isfinite(arr)))
                all_finite = False
        if not resamples_nonzero:
            nan_ratio_count += 1
        ci = {key: ci_summary(rec[key]) for key in STAT_ALL}
        bs[sens] = {"draws": len(rec["delta"]), "nan_nonfinite_in_recomputed_stats": nan_count_sens,
                    "resampled_mean_zero_any": not resamples_nonzero,
                    "max_abs_difference_from_stored_draws": max_diff,
                    "ci_rounded_2dp": ci}
    out["bootstrap_audit"] = {
        "all_recomputed_draw_stats_finite": all_finite,
        "nan_ratio_denominator_events": nan_ratio_count,
        "max_abs_draw_difference_over_stats": max(max(d["max_abs_difference_from_stored_draws"].values()) for d in bs.values()),
        "sens": bs,
    }
    # Verdict from recomputed point + recomputed day/block CI; apply literal rule.
    dayv = verdict_label(pt, bs["day_level"]["ci_rounded_2dp"])
    blockv = verdict_label(pt, bs["seven_day_block"]["ci_rounded_2dp"])
    out["verdict_audit"] = {
        "day_level": dayv, "seven_day_block": blockv,
        "labels_agree": dayv["label"] == blockv["label"],
        "headline_expected_label": "both sides contribute as expected",
        "matches_expected": dayv["label"] == "both sides contribute as expected" and blockv["label"] == "both sides contribute as expected",
    }
    # Scope claims checked over every value they speak about
    ci_day = bs["day_level"]["ci_rounded_2dp"]; ci_blk = bs["seven_day_block"]["ci_rounded_2dp"]
    claim_ci_zero = all(ci_day[k]["hi"] < 0 for k in ("C_E", "C_W", "delta", "sum_C")) and all(ci_blk[k]["hi"] < 0 for k in ("C_E", "C_W", "delta", "sum_C"))
    claim_ci_two_contrib_delta = all(ci_day[k]["hi"] < 0 for k in ("C_E", "C_W", "delta")) and all(ci_blk[k]["hi"] < 0 for k in ("C_E", "C_W", "delta"))
    # checks log statuses, one warning etc
    checks_log = json.loads((RESULTS / "checks.json").read_text())
    recs = checks_log["records"]
    status_counts = {s: sum(1 for r in recs if r.get("status") == s) for s in ("PASS", "WARN", "SKIP", "FAIL")}
    warns = [r for r in recs if r.get("status") == "WARN"]
    out["claims"] = {
        "raw_contract_zero_mismatch_zero_dup_and_hashes": mismatch_total == 0 and dup_total == 0 and all(v["bytes_match"] and v["sha_match"] for v in raw.values()) and raw[CDC_PATH.name]["rows"] == 3652 and raw[SSA_PATH.name]["rows"] == 5479,
        "harmonized_7670_unique_cover_1994_to_2014": len(harm) == 7670 and len(harm_dates) == 7670 and min(harm_dates).isoformat() == "1994-01-01" and max(harm_dates).isoformat() == "2014-12-31",
        "overlap_1461": len(overlap) == 1461,
        "piece_730_ssa_261_104_each": len(piece) == 730 and all(r["year"] in (2010, 2014) for r in piece) and {2010: (ys10["n_wd"], ys10["n_we"]), 2014: (ys14["n_wd"], ys14["n_we"])} == {2010: (261, 104), 2014: (261, 104)},
        "gap_38_88_to_35_55_fall_3_33": round(pt["G2010"], 2) == 38.88 and round(pt["G2014"], 2) == 35.55 and round(pt["delta"], 2) == -3.33 and pt["delta"] < 0,
        "contributions_and_interaction_rounded": round(pt["C_E"], 2) == -1.94 and round(pt["C_W"], 2) == -1.35 and round(pt["interaction"], 2) == -0.04 and round(pt["sum_C"], 2) == -3.29,
        "means_3_17_rise_and_2_17_fall": round(weekend_mean_pct, 2) == 3.17 and round(weekday_mean_pct, 2) == -2.17 and round(ys10["E"], 1) == 7637.9 and round(ys14["E"], 1) == 7880.0 and round(ys10["W"], 1) == 12496.7 and round(ys14["W"], 1) == 12226.1,
        "total_births_fall_1_12": round(total_pct, 2) == -1.12 and ys10["total"] == 4055975 and ys14["total"] == 4010532,
        "uniform_proportional_leaves_gap_unchanged": abs(g_prop_explicit - pt["G2010"]) < 1e-9 and abs((g_prop_explicit - pt["G2010"]) - pt["delta_prop"]) < 1e-12,
        "bootstrap_intervals_exclude_zero_contributions_and_gap_change": claim_ci_two_contrib_delta,
        "bootstrap_contributions_sum_and_gap_change_all_exclude_zero_both_sensitivities": claim_ci_zero,
        "verdict_expected_and_matches_literal_rule": out["verdict_audit"]["matches_expected"] and not dayv["booleans"]["one_interval_zero"] and not dayv["booleans"]["one_side_whole"] and not dayv["booleans"]["no_material"],
        "annual_1994_gap_26_63_rise_8_92_to_2014_and_rise_12_25_to_2010": round(y94["G"], 2) == 26.63 and round(annual["change_1994_to_2014"], 2) == 8.92 and round(annual["change_1994_to_2010"], 2) == 12.25 and round(y94["W"], 1) == 11728.0 and round(y94["E"], 1) == 8604.6,
        "weekend_share_19_58_to_20_43": round(shares["weekend_2010_pct"], 2) == 19.58 and round(shares["weekend_2014_pct"], 2) == 20.43,
        "absolute_fall_416_50_unrounded": round(abs_fall_equiv, 4) == 416.5012,
        "trim_core_below_0_05_all_warn_0_053_fraction_below_0_01": max(core_abs.values()) < 0.05 and round(all_abs[max_all], 5) == 0.05324 and max(frac_abs.values()) < 0.01,
        "holiday_point_deltas_3_02_all_and_3_17_weekday_only": round(pta["delta"], 2) == -3.02 and round(ptw["delta"], 2) == -3.17 and round(pta["C_E"], 2) == -1.78 and round(pta["C_W"], 2) == -1.21,
        "holiday_all_kept_counts_359_each_257_102_and_255_104": (ha10["n_dates"], ha10["n_wd"], ha10["n_we"], ha14["n_dates"], ha14["n_wd"], ha14["n_we"]) == (359, 257, 102, 359, 255, 104),
        "holiday_removed_six_each_2010_4wd_2we_2014_6wd": out["holiday_variants"]["all_holiday_removed_counts_2010"] == {"removed_wd": 4, "removed_we": 2, "kept_wd": 257, "kept_we": 102} and out["holiday_variants"]["all_holiday_removed_counts_2014"] == {"removed_wd": 6, "removed_we": 0, "kept_wd": 255, "kept_we": 104},
        "contextual_gain_26147_80_2pct_and_similar_to_weekend_rise": gain == 26147 and round(out["contextual_arithmetic"]["gain_pct"], 1) == 80.2 and weekend_rise == 25179 and abs(out["contextual_arithmetic"]["gain_over_weekend_rise_pct"] - 103.844) < 0.01,
        "checks_all_hard_pass_and_summary_counts": status_counts == {"PASS": 225, "WARN": 1, "SKIP": 3, "FAIL": 0} and checks_log["summary"]["any_hard_failure"] is False and len(warns) == 1,
        "sole_warning_is_trimmed_all_pp_shift": len(warns) == 1 and warns[0]["check"] == "trimmed_window_all_pp_quantity_changes" and warns[0]["stage"] == "stage5_bootstrap",
        "all_recomputed_draw_stats_finite_zero_zero_denoms": out["bootstrap_audit"]["all_recomputed_draw_stats_finite"] and out["bootstrap_audit"]["nan_ratio_denominator_events"] == 0,
        "stored_draw_stats_match_recomputed_from_resampled_means": out["bootstrap_audit"]["max_abs_draw_difference_over_stats"] < 1e-9,
    }
    # Check rounded bootstrap endpoints against prose/README ranges (every displayed interval value)
    expected_ci_rounded = {
        "day_level_C_E": (-1.94, -3.16, -0.67), "day_level_C_W": (-1.35, -2.17, -0.55), "day_level_delta": (-3.35, -4.84, -1.86),
        "block_C_E": (-1.94, -2.94, -0.97), "block_C_W": (-1.37, -2.30, -0.53), "block_delta": (-3.38, -4.26, -2.61),
        "day_G_E": (36.95, 35.83, 38.03), "day_G_W": (37.54, 36.46, 38.61),
        "block_G_E": (36.98, 36.14, 37.79), "block_G_W": (37.53, 36.50, 38.59),
    }
    refs = {
        "day_level_C_E": ci_day["C_E"], "day_level_C_W": ci_day["C_W"], "day_level_delta": ci_day["delta"],
        "block_C_E": ci_blk["C_E"], "block_C_W": ci_blk["C_W"], "block_delta": ci_blk["delta"],
        "day_G_E": ci_day["G_E"], "day_G_W": ci_day["G_W"],
        "block_G_E": ci_blk["G_E"], "block_G_W": ci_blk["G_W"],
    }
    ci_match = {name: (refs[name]["median"], refs[name]["lo"], refs[name]["hi"]) == vals for name, vals in expected_ci_rounded.items()}
    out["ci_range_matches_expected_rounded_values"] = {"expected": {k: list(v) for k, v in expected_ci_rounded.items()},
                                                         "computed": {k: [v["median"], v["lo"], v["hi"]] for k, v in refs.items()},
                                                         "all_match": all(ci_match.values()), "per_row": ci_match}
    # Shuffled-birth placebo: permute births within each year, then run the same point+bootstrap rule
    rng = np.random.default_rng(20261230)
    shuffled_piece = []
    for year in (2010, 2014):
        yr = sorted([r for r in ssa if r["year"] == year], key=lambda r: r["date"])
        vals = np.array([r["births"] for r in yr], dtype=float)
        perm = rng.permutation(vals)
        for r, b in zip(yr, perm):
            nr = dict(r); nr["births"] = int(b); shuffled_piece.append(nr)
    ps10 = year_stats(shuffled_piece, 2010); ps14 = year_stats(shuffled_piece, 2014)
    ppt = decompose(ps10["W"], ps10["E"], ps14["W"], ps14["E"])
    pwd10 = np.array([r["births"] for r in shuffled_piece if r["year"] == 2010 and r["dow"] <= 5], dtype=float)
    pwe10 = np.array([r["births"] for r in shuffled_piece if r["year"] == 2010 and r["dow"] >= 6], dtype=float)
    pwd14 = np.array([r["births"] for r in shuffled_piece if r["year"] == 2014 and r["dow"] <= 5], dtype=float)
    pwe14 = np.array([r["births"] for r in shuffled_piece if r["year"] == 2014 and r["dow"] >= 6], dtype=float)
    pd = bootstrap_arrays(pwd10, pwe10, pwd14, pwe14, 2000, 12345)
    ps_ci = {k: ci_summary(pd[k]) for k in ("C_E", "C_W", "delta")}
    pv = verdict_label(ppt, {**ps_ci, "C_E": ps_ci["C_E"], "C_W": ps_ci["C_W"], "delta": ps_ci["delta"]})
    out["placebo_shuffled_births_within_year"] = {
        "permutation_seed": 20261230, "bootstrap_seed": 12345, "bootstrap_B": 2000,
        "point": {k: ppt[k] for k in ("G2010", "G2014", "delta", "G_E", "G_W", "C_E", "C_W", "sum_C", "interaction", "recovery")},
        "ci": ps_ci, "verdict": pv,
        "placebo_both_expected": pv["booleans"]["both_expected"],
        "passes_expected_direction_test": pv["label"] == "both sides contribute as expected",
        "placebo_failure_confirmed": pv["label"] != "both sides contribute as expected",
    }
    # Claim summary booleans top-level pass
    fail_keys = [k for k, ok in out["claims"].items() if not ok]
    out["claim_failures"] = fail_keys
    out["audit_pass_claims"] = len(fail_keys) == 0
    out["audit_pass_ci"] = out["ci_range_matches_expected_rounded_values"]["all_match"]
    out["audit_pass_placebo_fails"] = out["placebo_shuffled_births_within_year"]["placebo_failure_confirmed"]
    out["audit_overall_pass"] = out["audit_pass_claims"] and out["audit_pass_ci"] and out["audit_pass_placebo_fails"]
    out_path = RESULTS / "independent_headline_audit.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"claims_pass": out["audit_pass_claims"], "ci_pass": out["audit_pass_ci"],
                      "placebo_fails_expected": out["audit_pass_placebo_fails"], "overall": out["audit_overall_pass"],
                      "claim_failures": fail_keys, "out": str(out_path.name)}, indent=2))


if __name__ == "__main__":
    main()
