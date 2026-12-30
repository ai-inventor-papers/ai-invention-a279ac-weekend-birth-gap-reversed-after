#!/usr/bin/env python3
"""Independent audit of the headline numbers. Reads raw data and raw draw CSVs only,
uses a separate code path (csv/sum/statistics + normal equations), and never imports birthgap."""
import csv, json, math, re, statistics, subprocess, sys
from collections import Counter
from datetime import date, timedelta, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def pct(sorted_vals, p):
    n = len(sorted_vals); pos = (n - 1) * p / 100.0
    i = math.floor(pos); frac = pos - i
    if i + 1 >= n:
        return float(sorted_vals[-1])
    return float(sorted_vals[i]) + frac * (float(sorted_vals[i + 1]) - float(sorted_vals[i]))

def stats(vals):
    v = sorted(float(x) for x in vals); n = len(v)
    return {"n": n, "median": float(statistics.median(v)), "lo": pct(v, 2.5), "hi": pct(v, 97.5)}

def annual_g(rows):
    by = {}
    for r in rows:
        y = int(r["year"]); by.setdefault(y, []).append((int(r["day_of_week"]), float(r["births"])))
    out = {}
    for y, rs in by.items():
        w = [b for d, b in rs if 1 <= d <= 5]; e = [b for d, b in rs if 6 <= d <= 7]
        W = statistics.fmean(w); E = statistics.fmean(e)
        out[y] = {"n_w": len(w), "n_e": len(e), "total": sum(b for _, b in rs),
                  "W": W, "E": E, "G": 100.0 * (W - E) / W}
    return out

def solve_normal(A, y):
    # Normal equations via a different solver than fit modules' lstsq.
    beta = np.linalg.solve(A.T @ A, A.T @ y)
    resid = y - A @ beta
    sse = float(np.sum(resid * resid)); tss = float(np.sum((y - statistics.fmean(y)) ** 2))
    return beta, sse, (1.0 - sse / tss) if tss > 1e-12 else None

def aicc(n, k, sse):
    return None if (sse is None or sse <= 0) else n * math.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)

def fit_all(g, years):
    t = np.array(years, dtype=float); u = t - 2002.5; y = np.asarray(g, dtype=float)
    b1, sse1, r21 = solve_normal(np.column_stack([np.ones(21), u]), y)
    bq, sseq, r2q = solve_normal(np.column_stack([np.ones(21), u, u * u]), y)
    a, b, q = map(float, bq); vertex = (2002.5 - b / (2 * q)) if abs(q) > 1e-12 else float("nan")
    best = None
    for c in range(1996, 2014):
        v = t - c; A = np.column_stack([np.ones(21), v * (t <= c), v * (t > c)])
        bb, sb, sb2 = solve_normal(A, y); b2 = float(bb[2]); sb1 = float(bb[1])
        if best is None or sb < best["sse"]:
            best = {"c": c, "level": float(bb[0]), "sse": sb, "r2": sb2, "slope_before": sb1, "slope_after": b2, "aicc": aicc(21, 4, sb)}
    t5 = t[16:21]; u5 = t5 - 2012.0; y5 = y[16:21]
    bp, ssep, r2p = solve_normal(np.column_stack([np.ones(5), u5]), y5)
    return {"straight": {"slope": float(b1[1]), "sse": sse1, "r2": r21, "aicc": aicc(21, 2, sse1)},
            "quadratic": {"a": a, "b": b, "q": q, "concave": bool(q < 0), "vertex": vertex,
                          "fitted_vertex": (float(a + b * (vertex - 2002.5) + q * (vertex - 2002.5) ** 2) if math.isfinite(vertex) else None),
                          "sse": sseq, "r2": r2q, "aicc": aicc(21, 3, sseq)},
            "broken": best, "post2010": {"slope": float(bp[1]), "intercept": float(bp[0]),
                                         "sse": ssep, "r2": r2p}}

def scheme_from_draws(path):
    rows = read_csv(path)
    col = lambda k: [float(r[k]) for r in rows]
    peak, vertex, post, fall = col("peak_year"), col("vertex_year"), col("post2010_slope"), col("fall")
    conc, brk, negmass, slafter = col("concave"), col("breakpoint_year"), col("slope_after_negative_mass"), col("slope_after")
    n = len(rows)
    peak_cnt = Counter(int(round(x)) for x in peak)
    brk_cnt = Counter(int(round(x)) for x in brk)
    modal_brk, modal_freq = brk_cnt.most_common(1)[0]
    brks = sorted(brk)
    out = {
        "n_draws": n,
        "p_peak_2009_2010": sum(x in (2009.0, 2010.0) for x in peak) / n,
        "p_peak_2009": peak_cnt.get(2009, 0) / n,
        "p_peak_2010": peak_cnt.get(2010, 0) / n,
        "vertex": stats(vertex), "concave_fraction": sum(x == 1.0 for x in conc) / n,
        "slope_post2010": stats(post), "fall_2010_2014": stats(fall),
        "p_b2_negative": statistics.fmean(negmass),
        "fraction_rows_slope_after_negative": sum(x < 0 for x in slafter) / n,
        "breakpoint_modal": modal_brk, "breakpoint_modal_freq": modal_freq / n,
        "breakpoint_ci": (int(round(pct(brks, 2.5))), int(round(pct(brks, 97.5))), int(round(statistics.median(brks)))),
    }
    return out

def verdict(point, boot):
    g09, g10, g14 = point["g2009"], point["g2010"], point["g2014"]; b2 = point["b2"]
    Fp = g10 - g14
    A = boot["p_peak_2009_2010"] >= 0.5
    B = (boot["vertex"]["lo"] <= 2010.0 and boot["vertex"]["hi"] >= 2009.0) and (boot["concave_fraction"] >= 0.5)
    C = boot["slope_post2010"]["hi"] < 0.0
    D = Fp >= 1.0 and boot["fall_2010_2014"]["lo"] > 0.0
    E = b2 < 0.0 and boot["p_b2_negative"] >= 0.5
    X = {"X1": g14 >= max(g09, g10), "X2": boot["slope_post2010"]["lo"] >= 0.0,
         "X3": b2 >= 0.0, "X4": boot["fall_2010_2014"]["hi"] <= 0.0}
    flags = {"A": A, "B": B, "C": C, "D": D, "E": E, **X}
    if any(X.values()): verdict_s = "contradicted"
    elif A and B and C and D and E: verdict_s = "reversal_supported"
    elif Fp < 1.0: verdict_s = "no_material_difference"
    else: verdict_s = "cannot_tell"
    return flags, verdict_s

# ---- raw source tables ----
cdc = read_csv(ROOT / "data" / "US_births_1994-2003_CDC_NCHS.csv")
ssa = read_csv(ROOT / "data" / "US_births_2000-2014_SSA.csv")
harm = [r for r in cdc if int(r["year"]) <= 1999] + ssa
all_dates = {(int(r["year"]), int(r["month"]), int(r["date_of_month"]), int(r["day_of_week"])) for r in harm}
exp = set()
d = date(1994, 1, 1); end = date(2014, 12, 31)
while d <= end:
    exp.add((d.year, d.month, d.day, d.isoweekday())); d += timedelta(days=1)
weekday_mismatch = sum(datetime(int(r["year"]), int(r["month"]), int(r["date_of_month"])).isoweekday() != int(r["day_of_week"]) for r in harm)
neg = sum(int(r["births"]) < 0 for r in harm)
integrity = {"harm_rows": len(harm), "cdc_1994_1999_rows": sum(int(r["year"]) <= 1999 for r in cdc),
             "ssa_rows": len(ssa), "distinct_dates": len(all_dates), "expected_dates": len(exp),
             "missing_dates": len(exp - all_dates), "extra_dates": len(all_dates - exp),
             "weekday_mismatch": weekday_mismatch, "negative_births": neg}

A = annual_g(harm)
years = list(range(1994, 2015)); g = [A[y]["G"] for y in years]
endpoints = {"G1994": g[0], "G2009": g[15], "G2010": g[16], "G2014": g[20],
             "fall_2010_2014": g[16] - g[20], "rise_1994_2010": g[16] - g[0],
             "rise_1994_2014": g[20] - g[0], "diff_2009_2010": g[16] - g[15]}

# calibration directly from source rows
cdcA, ssaA = annual_g(cdc), annual_g(ssa)
calib_years = [2000, 2001, 2002, 2003]
calib_diffs = [abs(cdcA[y]["G"] - ssaA[y]["G"]) for y in calib_years]
overlap_rows = sum(int(r["year"]) in calib_years for r in cdc)

fit = fit_all(g, years)
point = {"g2009": g[15], "g2010": g[16], "g2014": g[20], "b2": fit["broken"]["slope_after"]}

# ---- raw bootstrap draws ----
schemes = {s: scheme_from_draws(RES / f"bootstrap_draws_{s}.csv") for s in ("day", "block", "block_alt")}
vresults = {}
for s, b in schemes.items():
    flags, vs = verdict(point, b)
    vresults[s] = {"flags": flags, "verdict": vs}

# ---- anchor records ----
anch = json.load(open(RES / "anchor_checks.json"))
anc_status = Counter(a["status"] for a in anch)
discrep_names = [a["name"] for a in anch if a["status"] == "discrepancy"]
unexpected = sum((not a["pass"]) and a["status"] != "discrepancy" for a in anch)
anchors = {"records": len(anch), "status_counts": dict(anc_status), "discrepancy_names": discrep_names,
           "unexpected_failures": unexpected}

# ---- synthetic verdict cases and unit-test count (run from the published code) ----
expr = "import json; from birthgap.verdict import synthetic_cases; print(json.dumps(synthetic_cases()))"
proc = subprocess.run([sys.executable, "-c", expr], cwd=str(ROOT), capture_output=True, text=True, check=True)
cases = json.loads(proc.stdout)
syn_rows = []
for cs in cases:
    po = cs["point"]; bo = cs["boot"]
    b2 = {"p_peak_2009_2010": bo["p_peak_2009_2010"],
          "vertex": {"lo": bo["vertex"]["ci_2.5"], "hi": bo["vertex"]["ci_97.5"]},
          "concave_fraction": bo["concave_fraction"],
          "slope_post2010": {"lo": bo["slope_post2010"]["ci_2.5"], "hi": bo["slope_post2010"]["ci_97.5"]},
          "fall_2010_2014": {"lo": bo["fall_2010_2014"]["ci_2.5"], "hi": bo["fall_2010_2014"]["ci_97.5"]},
          "p_b2_negative": bo["p_b2_negative"]}
    pnt = {"g2009": po["g2009"], "g2010": po["g2010"], "g2014": po["g2014"], "b2": po["b2_point"]}
    _, got = verdict(pnt, b2)
    syn_rows.append({"name": cs["name"], "expected": cs["expected"], "got": got, "pass": got == cs["expected"]})
syn_pass = sum(r["pass"] for r in syn_rows)
tproc = subprocess.run([sys.executable, "-m", "unittest", "tests.test_verdict", "tests.test_pipeline"],
                       cwd=str(ROOT), capture_output=True, text=True, check=True)
ran = re.search(r"Ran (\d+) tests", tproc.stderr)
ran_tests = int(ran.group(1)) if ran else None
unit_ok = "OK" in tproc.stderr or "OK" in tproc.stdout

synthetic = {"cases": len(cases), "passed": syn_pass, "details": syn_rows}
unit_tests = {"ran": ran_tests, "ok": unit_ok}

# ---- placebo: same verdict rule on constant and shuffled annual series (point-only uncertainty) ----
def degenerate_boot(y):
    gv = np.asarray(y, dtype=float); fits = fit_all(gv, years)
    v = float(fits["quadratic"]["vertex"])
    post = float(fits["post2010"]["slope"]); b2 = float(fits["broken"]["slope_after"])
    top = float(max(gv)); top_years = [years[i] for i in range(21) if gv[i] == top]
    ppeak = 1.0 if any(t in (2009, 2010) for t in top_years) else 0.0
    return {
        "p_peak_2009_2010": ppeak,
        "vertex": {"n": 1, "median": v, "lo": v, "hi": v},
        "concave_fraction": 1.0 if fits["quadratic"]["concave"] else 0.0,
        "slope_post2010": {"n": 1, "median": post, "lo": post, "hi": post},
        "fall_2010_2014": {"n": 1, "median": float(gv[16] - gv[20]), "lo": float(gv[16] - gv[20]), "hi": float(gv[16] - gv[20])},
        "p_b2_negative": 1.0 if b2 < 0.0 else 0.0,
    }

def degenerate(point_y, y):
    p = {"g2009": float(y[15]), "g2010": float(y[16]), "g2014": float(y[20]), "b2": float(fit_all(y, years)["broken"]["slope_after"])}
    return verdict(p, degenerate_boot(y))

const_y = [30.0] * 21
const_flags, const_v = degenerate({"g2009": 30, "g2010": 30, "g2014": 30}, const_y)
rng = np.random.default_rng(2009)
shuffled = list(rng.permutation(np.asarray(g)))
sh_flags, sh_v = degenerate({}, shuffled)
# scan 200 fixed permutations to quantify accidental support
support_counts = Counter()
for k in range(200):
    yp = np.random.default_rng(1000 + k).permutation(np.asarray(g))
    _, vv = degenerate({}, yp)
    support_counts[vv] += 1

out = {
    "audit": "independent_recheck",
    "inputs": ["data/US_births_1994-2003_CDC_NCHS.csv", "data/US_births_2000-2014_SSA.csv",
               "results/bootstrap_draws_day.csv", "results/bootstrap_draws_block.csv",
               "results/bootstrap_draws_block_alt.csv", "results/anchor_checks.json"],
    "method": "csv + statistics means; OLS solved from normal equations; rescans raw draw columns; own percentile code",
    "integrity": integrity,
    "overlap_rows": overlap_rows,
    "calibration_abs_diff_pp": {"min": min(calib_diffs), "max": max(calib_diffs), "years": calib_years,
                                 "values": calib_diffs},
    "endpoints": endpoints,
    "point_fits": fit,
    "verdicts": vresults,
    "schemes": schemes,
    "anchors": anchors,
    "synthetic_verdict_cases": synthetic,
    "unit_tests": unit_tests,
    "placebo": {"constant_verdict": const_v, "constant_flags": const_flags,
                "shuffled_seed": 2009, "shuffled_verdict": sh_v, "shuffled_flags": sh_flags,
                "shuffle_scan_200_counts": dict(support_counts)},
}
(RES / "independent_recheck.json").write_text(json.dumps(out, indent=2, sort_keys=True))

# assertions of headline claims (rounded as stated in docs)
ok = []
def chk(label, cond, got=None):
    ok.append({"label": label, "ok": bool(cond), "got": got})
    if not cond: raise AssertionError(f"FAILED {label}: {got}")

chk("rows 2,191+5,479=7,670 and full coverage", integrity["harm_rows"] == 7670 and integrity["cdc_1994_1999_rows"] == 2191 and integrity["ssa_rows"] == 5479 and integrity["missing_dates"] == 0 and integrity["extra_dates"] == 0 and integrity["weekday_mismatch"] == 0, integrity)
chk("overlap 1,461 dates", overlap_rows == 1461, overlap_rows)
chk("calibration min 0.1610 max 0.2800", abs(min(calib_diffs) - 0.1610) < 0.0005 and abs(max(calib_diffs) - 0.2800) < 0.0005, (min(calib_diffs), max(calib_diffs)))
chk("G 26.63, 38.88, 38.88, 35.55 and fall 3.33, rise 12.25", round(endpoints["G1994"], 2) == 26.63 and round(endpoints["G2009"], 2) == 38.88 and round(endpoints["G2010"], 2) == 38.88 and round(endpoints["G2014"], 2) == 35.55 and round(endpoints["fall_2010_2014"], 2) == 3.33 and round(endpoints["rise_1994_2010"], 2) == 12.25, endpoints)
chk("straight slope 0.594 SSE 82.71", round(fit["straight"]["slope"], 3) == 0.594 and round(fit["straight"]["sse"], 2) == 82.71, fit["straight"])
chk("quadratic concave vertex 2009.45 SSE 15.975", fit["quadratic"]["concave"] and round(fit["quadratic"]["vertex"], 2) == 2009.45 and round(fit["quadratic"]["sse"], 3) == 15.975, fit["quadratic"])
chk("broken break 2007 SSE 6.089", fit["broken"]["c"] == 2007 and round(fit["broken"]["sse"], 3) == 6.089, fit["broken"])
chk("broken slopes +1.010 and -0.419", round(fit["broken"]["slope_before"], 3) == 1.010 and round(fit["broken"]["slope_after"], 3) == -0.419, fit["broken"])
chk("post2010 slope -0.867 SSE 0.093", round(fit["post2010"]["slope"], 3) == -0.867 and round(fit["post2010"]["sse"], 3) == 0.093, fit["post2010"])
# README AICc/R2 claims
chk("R2/AICc straight .767/33.45", round(fit["straight"]["r2"], 3) == 0.767 and round(fit["straight"]["aicc"], 2) == 33.45, fit["straight"])
chk("R2/AICc quadratic .955/1.67", round(fit["quadratic"]["r2"], 3) == 0.955 and round(fit["quadratic"]["aicc"], 2) == 1.67, fit["quadratic"])
chk("R2/AICc broken .983/-15.50", round(fit["broken"]["r2"], 3) == 0.983 and round(fit["broken"]["aicc"], 2) == -15.50, fit["broken"])
chk("post2010 R2 .988", round(fit["post2010"]["r2"], 3) == 0.988, fit["post2010"])
d = schemes["day"]
chk("day P peak .716, .347/.370", round(d["p_peak_2009_2010"], 3) == 0.716 and abs(d["p_peak_2009"] - 0.347) < 0.0006 and abs(d["p_peak_2010"] - 0.370) < 0.0006, d)
chk("day vertex median 2009.48 CI [2008.68,2010.35]", round(d["vertex"]["median"], 2) == 2009.48 and round(d["vertex"]["lo"], 2) == 2008.68 and round(d["vertex"]["hi"], 2) == 2010.35, d["vertex"])
chk("day post slope median -0.865 CI [-1.211,-0.522]", round(d["slope_post2010"]["median"], 3) == -0.865 and round(d["slope_post2010"]["lo"], 3) == -1.211 and round(d["slope_post2010"]["hi"], 3) == -0.522, d["slope_post2010"])
chk("day fall median 3.32 CI [1.88,4.83]", round(d["fall_2010_2014"]["median"], 2) == 3.32 and round(d["fall_2010_2014"]["lo"], 2) == 1.88 and round(d["fall_2010_2014"]["hi"], 2) == 4.83, d["fall_2010_2014"])
chk("day all concave and every negative post-break", d["concave_fraction"] == 1.0 and d["fraction_rows_slope_after_negative"] == 1.0 and d["p_b2_negative"] == 1.0, (d["concave_fraction"], d["fraction_rows_slope_after_negative"]))
chk("day modal break 2007 freq .331, CI [2006,2009]", d["breakpoint_modal"] == 2007 and round(d["breakpoint_modal_freq"], 3) == 0.331 and d["breakpoint_ci"][:2] == (2006, 2009), d["breakpoint_ci"])
b = schemes["block"]
chk("block P peak .936", abs(b["p_peak_2009_2010"] - 0.936) < 0.0006, b["p_peak_2009_2010"])
chk("block vertex 2009.45 [2009.00,2009.96]", round(b["vertex"]["median"], 2) == 2009.45 and round(b["vertex"]["lo"], 2) == 2009.00 and round(b["vertex"]["hi"], 2) == 2009.96, b["vertex"])
chk("block post slope -0.864 [-1.075,-0.668]", round(b["slope_post2010"]["median"], 3) == -0.864 and round(b["slope_post2010"]["lo"], 3) == -1.075 and round(b["slope_post2010"]["hi"], 3) == -0.668, b["slope_post2010"])
chk("block fall 3.32 [2.52,4.21]", round(b["fall_2010_2014"]["median"], 2) == 3.32 and round(b["fall_2010_2014"]["lo"], 2) == 2.52 and round(b["fall_2010_2014"]["hi"], 2) == 4.21, b["fall_2010_2014"])
chk("block concave 1, P b2neg 1, modal 2007 .492", b["concave_fraction"] == 1.0 and b["p_b2_negative"] == 1.0 and b["breakpoint_modal"] == 2007 and abs(b["breakpoint_modal_freq"] - 0.492) < 0.0006, b)
a = schemes["block_alt"]
chk("block_alt P peak .935, concave 1, P b2neg 1", abs(a["p_peak_2009_2010"] - 0.935) < 0.0006 and a["concave_fraction"] == 1.0 and a["p_b2_negative"] == 1.0, a)
chk("all schemes all A-E true, no X, reversal_supported", all(v["verdict"] == "reversal_supported" and all(v["flags"][k] for k in "ABCDE") and not any(v["flags"][k] for k in ("X1", "X2", "X3", "X4")) for v in vresults.values()), vresults)
chk("anchors 85, 82 pass, 3 discrepancy, 0 unexpected", anchors["records"] == 85 and anchors["status_counts"].get("pass") == 82 and anchors["status_counts"].get("discrepancy") == 3 and anchors["unexpected_failures"] == 0 and all("sd" in n.lower() or "2010" in n for n in discrep_names), anchors)
chk("synthetic verdict cases 8/8 pass", synthetic["cases"] == 8 and syn_pass == 8, synthetic)
chk("unit tests 22 pass", ran_tests == 22 and unit_ok, unit_tests)
chk("placebo constant fails reversal_supported", const_v != "reversal_supported", const_v)
chk("placebo shuffled fails reversal_supported", sh_v != "reversal_supported", sh_v)

out["checks"] = ok
out["all_checks_passed"] = all(x["ok"] for x in ok)
(RES / "independent_recheck.json").write_text(json.dumps(out, indent=2, sort_keys=True))
print(json.dumps({"all_checks_passed": out["all_checks_passed"], "n_checks": len(ok), "verdicts": {s: v["verdict"] for s, v in vresults.items()}, "placebo": {"const": const_v, "shuffled": sh_v, "scan": dict(support_counts)}, "day": {k: d[k] for k in ["p_peak_2009_2010", "vertex", "slope_post2010", "fall_2010_2014", "compute"] if k != "compute"}, "broken_c": fit["broken"]["c"]}, default=str))
