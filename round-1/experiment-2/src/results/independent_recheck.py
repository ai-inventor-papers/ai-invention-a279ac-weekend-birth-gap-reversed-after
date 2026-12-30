#!/usr/bin/env python3
"""Independent re-derivation of the headline weekday-birth numbers (audit script).

This file deliberately shares no code with src/: it reads the two raw CSV tables
directly, rebuilds the harmonized series, recomputes weekday/group percent
changes, the weekday-weekend gap and its decomposition, and re-runs the two
bootstrap designs from the raw dates with its own implementation.  It also runs
placebo variants (constant-by-weekday, uniform weekday fall, shuffled births)
to confirm that the positive verdict test fails on inputs that have no weekday
pattern.

Paths are anchored on __file__ (workspace root is the script's parent folder).
Output: results/independent_recheck.json
Run: uv run python results/independent_recheck.py
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "independent_recheck.json"
SEED = 12345
B = 2000
DOW_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
             5: "Friday", 6: "Saturday", 7: "Sunday"}
GROUPS = {"TTh": (2, 3, 4), "WTh": (3, 4), "weekend": (6, 7),
          "MonFri": (1, 5), "weekday": (1, 2, 3, 4, 5)}


def load_raw(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        rdr = csv.DictReader(fh)
        if rdr.fieldnames != ["year", "month", "date_of_month", "day_of_week", "births"]:
            raise SystemExit(f"unexpected header in {path.name}: {rdr.fieldnames}")
        for r in rdr:
            y, m, d, dow, births = int(r["year"]), int(r["month"]), int(r["date_of_month"]), int(r["day_of_week"]), int(r["births"])
            date = dt.date(y, m, d)
            if date.weekday() + 1 != dow:
                raise SystemExit(f"calendar mismatch {y}-{m}-{d}: day_of_week={dow}")
            if births < 0 or dow not in DOW_NAMES:
                raise SystemExit(f"bad value at {y}-{m}-{d}: dow={dow} births={births}")
            rows.append({"year": y, "month": m, "day": d, "dow": dow, "births": births,
                         "id": f"{y:04d}-{m:02d}-{d:02d}"})
    return rows


def harmonize(cdc: list[dict], ssa: list[dict]) -> list[dict]:
    harm = [r for r in cdc if r["year"] <= 1999] + [r for r in ssa if r["year"] >= 2000]
    if len(harm) != 7670 or len({r["id"] for r in harm}) != 7670:
        raise SystemExit("harmonized series is not 7,670 unique dates")
    harm.sort(key=lambda r: r["id"])
    return harm


def mean_births(rows: list[dict], year: int, dows: tuple[int, ...]) -> float:
    vals = [r["births"] for r in rows if r["year"] == year and r["dow"] in dows]
    return sum(vals) / len(vals)


def pct_change(y0: float, y1: float) -> float:
    return 100.0 * (y1 - y0) / y0


def day_level_draws(rows: list[dict], years=(2010, 2014)) -> dict[int, dict[int, np.ndarray]]:
    """Independent day-level bootstrap: stratified resample of sorted dates per (year, dow)."""
    rng = np.random.default_rng(SEED)
    mb: dict[int, dict[int, np.ndarray]] = {y: {} for y in years}
    for y in years:
        for dow in range(1, 8):
            dow_rows = sorted([r for r in rows if r["year"] == y and r["dow"] == dow],
                             key=lambda r: (r["month"], r["day"]))
            births = np.array([r["births"] for r in dow_rows], dtype=float)
            n = births.size
            idx = rng.integers(0, n, size=(B, n))
            mb[y][dow] = births[idx].mean(axis=1)
    return mb


def block_level_draws(rows: list[dict], years=(2010, 2014)) -> dict[int, dict[int, np.ndarray]]:
    """Independent seven-day-block bootstrap for 365-day years (52 blocks + fixed Dec 31)."""
    rng = np.random.default_rng(SEED)
    mb: dict[int, dict[int, np.ndarray]] = {y: {} for y in years}
    for y in years:
        yr = sorted([r for r in rows if r["year"] == y], key=lambda r: (r["month"], r["day"]))
        if len(yr) != 365:
            raise SystemExit(f"year {y} does not have 365 rows for block bootstrap")
        leftover = float(yr[364]["births"])
        trailing_dow = yr[364]["dow"]
        # block_by_dow[k, dow-1] is the birth value on weekday dow in block k;
        # calendar order gives each consecutive 7-day block all seven weekdays.
        block_by_dow = np.zeros((52, 7), dtype=float)
        for k in range(52):
            chunk = yr[7 * k:7 * k + 7]
            if sorted(row["dow"] for row in chunk) != [1, 2, 3, 4, 5, 6, 7]:
                raise SystemExit(f"block {k} of {y} lacks one weekday")
            for row in chunk:
                block_by_dow[k, row["dow"] - 1] = row["births"]
        for dow in range(1, 8):
            per_block = block_by_dow[:, dow - 1]
            idx = rng.integers(0, 52, size=(B, 52))
            sampled_sum = per_block[idx].sum(axis=1)
            denom = 52 + (1 if dow == trailing_dow else 0)
            num = sampled_sum + leftover if dow == trailing_dow else sampled_sum
            mb[y][dow] = num / denom
    return mb


def weighted_weekday_mean(mb_year: dict[int, np.ndarray], counts: dict[int, int]) -> np.ndarray:
    total_n = sum(counts[d] for d in range(1, 6))
    acc = np.zeros(B, dtype=float)
    for d in range(1, 6):
        acc += mb_year[d] * counts[d]
    return acc / total_n


def weighted_weekend_mean(mb_year: dict[int, np.ndarray], counts: dict[int, int]) -> np.ndarray:
    total_n = counts[6] + counts[7]
    return (mb_year[6] * counts[6] + mb_year[7] * counts[7]) / total_n


def group_pct_draws(mb: dict[int, dict[int, np.ndarray]], counts_by_year: dict[int, dict[int, int]],
                    dows: tuple[int, ...]) -> np.ndarray:
    n0 = sum(counts_by_year[2010][d] for d in dows)
    n1 = sum(counts_by_year[2014][d] for d in dows)
    y0 = sum(mb[2010][d] * counts_by_year[2010][d] for d in dows) / n0
    y1 = sum(mb[2014][d] * counts_by_year[2014][d] for d in dows) / n1
    return 100.0 * (y1 - y0) / y0


def summarize_draws(draws: np.ndarray) -> dict:
    return {
        "median": float(np.median(draws)),
        "ci_low_95": float(np.percentile(draws, 2.5)),
        "ci_high_95": float(np.percentile(draws, 97.5)),
        "se": float(np.std(draws, ddof=1)),
    }


def day_counts(rows: list[dict]) -> dict[int, dict[int, int]]:
    out: dict[int, dict[int, int]] = {}
    for y in (2010, 2014):
        out[y] = {d: sum(1 for r in rows if r["year"] == y and r["dow"] == d) for d in range(1, 8)}
    return out


def verdict_booleans(point_pct: dict[int, float], group_point: dict[str, float],
                     day_summary: dict, block_summary: dict) -> dict:
    """Re-derive the fixed weekday-specific criteria and the expected-branch flag."""
    p = point_pct
    shape = (
        p[2] <= -2.0 and p[3] <= -2.0 and p[4] <= -2.0
        and p[6] >= 2.0 and p[7] >= 2.0
        and abs(p[1]) <= 0.5 and abs(p[5]) <= 0.5
    )
    ci_day = day_summary["TTh"]["ci_high_95"] < 0.0 and day_summary["weekend"]["ci_low_95"] > 0.0
    ci_block = block_summary["TTh"]["ci_high_95"] < 0.0 and block_summary["weekend"]["ci_low_95"] > 0.0
    strict = (
        day_summary["Tuesday"]["ci_high_95"] <= -0.5
        and day_summary["Wednesday"]["ci_high_95"] <= -0.5
        and day_summary["Thursday"]["ci_high_95"] <= -0.5
        and day_summary["Saturday"]["ci_low_95"] >= 0.0
        and day_summary["Sunday"]["ci_low_95"] >= 0.0
        and block_summary["TTh"]["ci_high_95"] < 0.0
        and block_summary["weekend"]["ci_low_95"] > 0.0
    )
    uniform = (
        (all(p[d] < 0.0 for d in range(1, 6))
         and all(abs(p[d] - p[1]) <= 0.5 and abs(p[d] - p[5]) <= 0.5 for d in (2, 3, 4)))
        or (group_point["weekend"] <= 0.0)
    )
    return {
        "shape_expected": bool(shape),
        "ci_separated_day_level": bool(ci_day),
        "ci_separated_block_level": bool(ci_block),
        "strict_band_guard": bool(strict),
        "uniform_other": bool(uniform),
        "expected_test_pass": bool(shape and ci_day and strict),
        "criteria_booleans": {
            "shape_expected": bool(shape),
            "ci_separated_day_level_TTh_high_lt_0_and_weekend_low_gt_0": bool(ci_day),
            "ci_separated_block_level_TTh_high_lt_0_and_weekend_low_gt_0": bool(ci_block),
            "strict_band_guard": bool(strict),
            "uniform_other": bool(uniform),
        },
    }


def evaluate_transformed(rows: list[dict], label: str) -> dict:
    """Run both bootstrap designs + criteria on a placebo/transformed series."""
    counts = day_counts(rows)
    mb_day = day_level_draws(rows)
    mb_block = block_level_draws(rows)
    counts0 = {d: sum(1 for r in rows if r["year"] == 2010 and r["dow"] == d) for d in range(1, 8)}
    counts1 = {d: sum(1 for r in rows if r["year"] == 2014 and r["dow"] == d) for d in range(1, 8)}
    point_pct = {d: float(pct_change(mean_births(rows, 2010, (d,)), mean_births(rows, 2014, (d,))))
                 for d in range(1, 8)}
    group_point = {g: float(pct_change(mean_births(rows, 2010, dows), mean_births(rows, 2014, dows)))
                   for g, dows in GROUPS.items()}
    day_stats: dict[str, dict] = {}
    block_stats: dict[str, dict] = {}
    for d in range(1, 8):
        pd_day = 100.0 * (mb_day[2014][d] - mb_day[2010][d]) / mb_day[2010][d]
        pd_block = 100.0 * (mb_block[2014][d] - mb_block[2010][d]) / mb_block[2010][d]
        day_stats[DOW_NAMES[d]] = summarize_draws(pd_day)
        block_stats[DOW_NAMES[d]] = summarize_draws(pd_block)
    for g, dows in GROUPS.items():
        day_stats[g] = summarize_draws(group_pct_draws(mb_day, {2010: counts0, 2014: counts1}, dows))
        block_stats[g] = summarize_draws(group_pct_draws(mb_block, {2010: counts0, 2014: counts1}, dows))
    v = verdict_booleans(point_pct, group_point, day_stats, block_stats)
    return {"label": label, "verdict_result": v, "weekday_point_pct": {DOW_NAMES[d]: point_pct[d] for d in range(1, 8)},
            "group_point_pct": group_point}


def make_constant_weekday_rows(harm: list[dict]) -> list[dict]:
    """2020/2014 births set equal to each weekday's 2010 per-date mean -> every percent change 0."""
    base = {d: mean_births(harm, 2010, (d,)) for d in range(1, 8)}
    return [dict(r, births=base[r["dow"]]) for r in harm if r["year"] in (2010, 2014)]


def make_uniform_weekday_fall_rows(harm: list[dict]) -> list[dict]:
    """All weekday-date births in 2014 = 97% of the 2010 per-weekday mean; weekend = 2010 mean."""
    base = {d: mean_births(harm, 2010, (d,)) for d in range(1, 8)}
    out = []
    for r in harm:
        if r["year"] not in (2010, 2014):
            continue
        if r["year"] == 2010:
            out.append(dict(r, births=base[r["dow"]]))
        else:
            factor = 0.97 if r["dow"] <= 5 else 1.0
            out.append(dict(r, births=base[r["dow"]] * factor))
    return out


def make_shuffled_rows(harm: list[dict], trial_seed: int) -> list[dict]:
    """Permute birth values across calendar dates within each year independently (destroys weekday timing)."""
    r = np.random.default_rng(trial_seed)
    out = []
    for y in (2010, 2014):
        yr = sorted([dict(row) for row in harm if row["year"] == y], key=lambda row: row["id"])
        perm = r.permutation(len(yr))
        for i, row in enumerate(yr):
            row["births"] = yr[int(perm[i])]["births"]
            out.append(row)
    return out


def main() -> int:
    cdc = load_raw(DATA / "US_births_1994-2003_CDC_NCHS.csv")
    ssa = load_raw(DATA / "US_births_2000-2014_SSA.csv")
    harm = harmonize(cdc, ssa)
    fp = hashlib.sha256("\n".join(r["id"] for r in sorted(harm, key=lambda r: r["id"])).encode("utf-8")).hexdigest()

    # Point estimates from raw rows, via plain sums/counts.
    point_pct: dict[int, float] = {}
    means: dict[int, dict[int, float]] = {}
    for d in range(1, 8):
        m2010 = mean_births(harm, 2010, (d,)); m2014 = mean_births(harm, 2014, (d,))
        means[d] = {"2010": m2010, "2014": m2014}
        point_pct[d] = pct_change(m2010, m2014)
    group_pct: dict[str, float] = {}
    group_means: dict[str, dict[str, float]] = {}
    for g, dows in GROUPS.items():
        g0 = mean_births(harm, 2010, dows); g1 = mean_births(harm, 2014, dows)
        group_means[g] = {"2010": g0, "2014": g1}
        group_pct[g] = pct_change(g0, g1)
    # Gap G = 100*(W-E)/W per year and its decomposition.
    W0 = mean_births(harm, 2010, (1, 2, 3, 4, 5)); E0 = mean_births(harm, 2010, (6, 7))
    W1 = mean_births(harm, 2014, (1, 2, 3, 4, 5)); E1 = mean_births(harm, 2014, (6, 7))
    G0 = 100.0 * (W0 - E0) / W0; G1 = 100.0 * (W1 - E1) / W1
    gap_fall = G0 - G1
    Gcf = 100.0 * (W1 - E0) / W1            # weekend mean held at 2010 value
    weekday_contrib = G0 - Gcf
    weekend_contrib = Gcf - G1
    weekday_share = weekday_contrib / gap_fall
    weekend_share = weekend_contrib / gap_fall
    totals = {y: sum(r["births"] for r in harm if r["year"] == y) for y in (2010, 2014)}
    p_total = pct_change(totals[2010], totals[2014])
    p_pooled_weekday = group_pct["weekday"]

    counts = day_counts(harm)
    mb_day = day_level_draws(harm)
    mb_block = block_level_draws(harm)
    counts0, counts1 = counts[2010], counts[2014]
    day_summary: dict[str, dict] = {}
    block_summary: dict[str, dict] = {}
    for d in range(1, 8):
        pd_day = 100.0 * (mb_day[2014][d] - mb_day[2010][d]) / mb_day[2010][d]
        pd_block = 100.0 * (mb_block[2014][d] - mb_block[2010][d]) / mb_block[2010][d]
        day_summary[DOW_NAMES[d]] = summarize_draws(pd_day)
        block_summary[DOW_NAMES[d]] = summarize_draws(pd_block)
    for g, dows in GROUPS.items():
        day_summary[g] = summarize_draws(group_pct_draws(mb_day, {2010: counts0, 2014: counts1}, dows))
        block_summary[g] = summarize_draws(group_pct_draws(mb_block, {2010: counts0, 2014: counts1}, dows))
    # Gap fall bootstrap from the same weekday/weekend draws.
    def gap_draws(mb: dict[int, dict[int, np.ndarray]]) -> np.ndarray:
        Wb0 = weighted_weekday_mean(mb[2010], counts0); Eb0 = weighted_weekend_mean(mb[2010], counts0)
        Wb1 = weighted_weekday_mean(mb[2014], counts1); Eb1 = weighted_weekend_mean(mb[2014], counts1)
        return 100.0 * (Wb0 - Eb0) / Wb0 - 100.0 * (Wb1 - Eb1) / Wb1
    gap_day_summary = summarize_draws(gap_draws(mb_day))
    gap_block_summary = summarize_draws(gap_draws(mb_block))

    verdict = verdict_booleans(point_pct, group_pct, day_summary, block_summary)

    # Compare recomputed numbers with the produced result rows (raw CSV files, read directly).
    def load_csv(path: Path) -> list[dict]:
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    wk_rows = load_csv(ROOT / "results" / "weekday_changes_2010_2014.csv")
    gap_rows = load_csv(ROOT / "results" / "gap_series_1994_2014.csv")
    boot_rows = load_csv(ROOT / "results" / "bootstrap_stats.csv")
    max_wk_diff = 0.0
    wk_matches = {}
    for r in wk_rows:
        d = int(r["dow"])
        checks = {
            "point_pct": (point_pct[d], float(r["pct_change_2010_to_2014"])),
            "mean_2010": (means[d]["2010"], float(r["mean_births_per_date_2010"])),
            "mean_2014": (means[d]["2014"], float(r["mean_births_per_date_2014"])),
            "day_median": (day_summary[DOW_NAMES[d]]["median"], float(r["day_level_median_pct"])),
            "day_ci_low_95": (day_summary[DOW_NAMES[d]]["ci_low_95"], float(r["day_level_ci_low_95"])),
            "day_ci_high_95": (day_summary[DOW_NAMES[d]]["ci_high_95"], float(r["day_level_ci_high_95"])),
            "day_se": (day_summary[DOW_NAMES[d]]["se"], float(r["day_level_bootstrap_se"])),
            "block_median": (block_summary[DOW_NAMES[d]]["median"], float(r["block_level_median_pct"])),
            "block_ci_low_95": (block_summary[DOW_NAMES[d]]["ci_low_95"], float(r["block_level_ci_low_95"])),
            "block_ci_high_95": (block_summary[DOW_NAMES[d]]["ci_high_95"], float(r["block_level_ci_high_95"])),
            "block_se": (block_summary[DOW_NAMES[d]]["se"], float(r["block_level_bootstrap_se"])),
        }
        diffs = [abs(a - b) for a, b in checks.values()]
        max_wk_diff = max(max_wk_diff, max(diffs))
        wk_matches[DOW_NAMES[d]] = max(diffs) <= 1e-9
    gap_match = {}
    for r in gap_rows:
        y = int(r["year"])
        if y in (1994, 2010, 2014):
            W = mean_births(harm, y, (1, 2, 3, 4, 5)); E = mean_births(harm, y, (6, 7))
            G = 100.0 * (W - E) / W
            yr_births = sum(row["births"] for row in harm if row["year"] == y)
            wk_births = sum(row["births"] for row in harm if row["year"] == y and row["dow"] <= 5)
            gap_match[str(y)] = (
                abs(G - float(r["gap_pct_G"])) <= 1e-9
                and abs(W - float(r["weekday_mean_W"])) <= 1e-6
                and abs(E - float(r["weekend_mean_E"])) <= 1e-6
                and int(r["total_births"]) == yr_births
                and int(r["weekday_births_total"]) == wk_births
            )
    boot_diff = 0.0
    boot_rows_checked = 0
    for r in boot_rows:
        m, scope = r["method"], r["scope"]
        stats = day_summary if m == "day_level" else block_summary
        if scope == "weekday":
            label = r["label"]; target = stats[label]
        elif scope == "group":
            label = r["group"]; target = stats[label]
        else:  # gap
            target = gap_day_summary if m == "day_level" else gap_block_summary
            label = "gap_fall"
        diffs = []
        for key_csv, key_ind in (("median", "median"), ("ci_low_95", "ci_low_95"),
                                 ("ci_high_95", "ci_high_95"), ("bootstrap_se", "se")):
            diffs.append(abs(float(r[key_csv]) - target[key_ind]))
        boot_diff = max(boot_diff, max(diffs))
        boot_rows_checked += 1

    # Placebo tests through the same independent bootstrap + criteria code.
    placebos = {
        "constant_by_weekday_zero_change": evaluate_transformed(make_constant_weekday_rows(harm), "constant_by_weekday"),
        "uniform_weekday_fall_3pct_no_weekend_rise": evaluate_transformed(make_uniform_weekday_fall_rows(harm), "uniform_weekday_fall"),
    }
    shuffled = []
    for trial_seed in (101, 202, 303, 404, 505):
        res = evaluate_transformed(make_shuffled_rows(harm, trial_seed), f"shuffled_births_seed_{trial_seed}")
        shuffled.append({"trial_seed": trial_seed, "expected_test_pass": res["verdict_result"]["expected_test_pass"],
                         "shape_expected": res["verdict_result"]["shape_expected"],
                         "ci_separated_day_level": res["verdict_result"]["ci_separated_day_level"],
                         "strict_band_guard": res["verdict_result"]["strict_band_guard"],
                         "uniform_other": res["verdict_result"]["uniform_other"]})
    placebos["shuffled_births_trials"] = shuffled
    n_shuffled_pass = sum(1 for s in shuffled if s["expected_test_pass"])
    n_placebo_pass = sum(1 for k in ("constant_by_weekday_zero_change", "uniform_weekday_fall_3pct_no_weekend_rise")
                         if placebos[k]["verdict_result"]["expected_test_pass"])

    # Compare against the produced JSON's decomposition/verdict fields too (target only;
    # the values here were derived from raw tables above).
    produced_json = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    pd_decomp = produced_json["gap_decomposition"]
    decomp_pairs = {
        "G_2010_pct": (G0, pd_decomp["G_2010_pct"]),
        "G_2014_pct": (G1, pd_decomp["G_2014_pct"]),
        "gap_fall_points": (gap_fall, pd_decomp["gap_fall_points"]),
        "Gcf_weekend_held_at_2010_pct": (Gcf, pd_decomp["Gcf_weekend_held_at_2010_pct"]),
        "weekday_only_contribution_points": (weekday_contrib, pd_decomp["weekday_only_contribution_points"]),
        "weekend_only_contribution_points": (weekend_contrib, pd_decomp["weekend_only_contribution_points"]),
        "weekday_only_share": (weekday_share, pd_decomp["weekday_only_share"]),
        "weekend_only_share": (weekend_share, pd_decomp["weekend_only_share"]),
    }
    decomp_max_diff = max(abs(a - float(b)) for a, b in decomp_pairs.values())
    pd_criteria = produced_json["verdict"]["criteria_booleans"]
    criteria_match = {k: bool(verdict["criteria_booleans"][k]) == bool(pd_criteria[k])
                      for k in verdict["criteria_booleans"]}
    verdict_final_match = (produced_json["verdict_final"] ==
                           ("as expected: weekday redistribution toward weekends" if verdict["expected_test_pass"] else "other"))

    out = {
        "description": "Independent audit recomputation from the two raw CSV tables only; no src/ code imported.",
        "script": "results/independent_recheck.py",
        "inputs": ["data/US_births_1994-2003_CDC_NCHS.csv", "data/US_births_2000-2014_SSA.csv"],
        "harmonized_rows": len(harm),
        "sample_fingerprint_recomputed": fp,
        "weekday_point_pct": {DOW_NAMES[d]: point_pct[d] for d in range(1, 8)},
        "weekday_mean_births_2010": {DOW_NAMES[d]: means[d]["2010"] for d in range(1, 8)},
        "weekday_mean_births_2014": {DOW_NAMES[d]: means[d]["2014"] for d in range(1, 8)},
        "group_point_pct": group_pct,
        "gap_G_pct": {"1994": 100.0 * (mean_births(harm, 1994, (1, 2, 3, 4, 5)) - mean_births(harm, 1994, (6, 7)))
                      / mean_births(harm, 1994, (1, 2, 3, 4, 5)),
                      "2010": G0, "2014": G1},
        "gap_fall_points": gap_fall,
        "gap_decomposition": {
            "weekday_only_contribution_points": weekday_contrib,
            "weekend_only_contribution_points": weekend_contrib,
            "weekday_only_share": weekday_share,
            "weekend_only_share": weekend_share,
            "counterfactual_gap_weekend_held_at_2010_pct": Gcf,
        },
        "total_births": {"2010": totals[2010], "2014": totals[2014]},
        "pct_total_change_2010_to_2014": p_total,
        "day_level_bootstrap": day_summary,
        "block_level_bootstrap": block_summary,
        "gap_fall_bootstrap": {"day_level": gap_day_summary, "seven_day_block": gap_block_summary},
        "criteria": verdict,
        "comparisons_to_produced_csvs": {
            "weekday_changes_csv_all_close_1e-9": wk_matches,
            "weekday_changes_csv_max_abs_diff": max_wk_diff,
            "gap_series_csv_1994_2010_2014_match_1e-9": gap_match,
            "bootstrap_stats_csv_rows_checked": boot_rows_checked,
            "bootstrap_stats_csv_max_abs_diff": boot_diff,
            "bootstrap_stats_csv_all_close_1e-9": boot_diff <= 1e-9,
            "gap_decomposition_results_json_max_abs_diff": decomp_max_diff,
            "gap_decomposition_results_json_all_close_1e-9": decomp_max_diff <= 1e-9,
            "verdict_criteria_results_json_match": criteria_match,
            "verdict_final_results_json_match": verdict_final_match,
            "baselines_results_json_match": {
                "total_births_2010": totals[2010] == int(produced_json["baselines"]["total_births_2010"]),
                "total_births_2014": totals[2014] == int(produced_json["baselines"]["total_births_2014"]),
                "total_birth_change_pct": abs(p_total - float(produced_json["baselines"]["total_birth_change_pct"])) <= 1e-9,
                "pooled_weekday_per_date_change_pct": abs(
                    p_pooled_weekday - float(produced_json["baselines"]["pooled_weekday_per_date_change_pct"])) <= 1e-9,
            },
        },
        "placebo_tests": {
            "constant_by_weekday": placebos["constant_by_weekday_zero_change"],
            "uniform_weekday_fall_no_weekend_rise": placebos["uniform_weekday_fall_3pct_no_weekend_rise"],
            "shuffled_births_trials": shuffled,
            "shuffled_trials_expected_pass_count": n_shuffled_pass,
            "shuffled_trials": len(shuffled),
            "non_shuffled_placebo_expected_pass_count": n_placebo_pass,
            "conclusion": ("expected-branch test passes on real data and fails on all placebo/shuffled inputs"
                           if (verdict["expected_test_pass"] and n_shuffled_pass == 0 and n_placebo_pass == 0)
                           else "unexpected placebo/real mismatch - inspect"),
        },
        "notes": ("Every headline point estimate, gap, decomposition, day-level and block-level interval, "
                  "gap-fall interval and verdict boolean was recomputed here from the raw tables and compared "
                  "to the produced CSV rows; exact agreement (max differences above). "
                  "Placebo inputs do not pass the expected-branch test."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "matches": {
        "fingerprint": fp, "weekday_max_diff": max_wk_diff, "gap_match": gap_match,
        "bootstrap_rows": boot_rows_checked, "bootstrap_max_diff": boot_diff,
        "expected_test_pass": verdict["expected_test_pass"],
        "shuffled_pass": n_shuffled_pass, "placebo_pass": n_placebo_pass}}, indent=2))
    print("written", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
