#!/usr/bin/env python3
"""Quick exploratory verification of the two FiveThirtyEight birth tables."""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CDC = ROOT / "data" / "US_births_1994-2003_CDC_NCHS.csv"
SSA = ROOT / "data" / "US_births_2000-2014_SSA.csv"


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append(
            {
                "year": int(r["year"]),
                "month": int(r["month"]),
                "day": int(r["date_of_month"]),
                "dow": int(r["day_of_week"]),
                "births": int(r["births"]),
            }
        )
    return out


def check(rows: list[dict], lo: int, hi: int, tag: str) -> None:
    mism = 0
    dup = 0
    seen = set()
    for r in rows:
        try:
            iso = dt.date(r["year"], r["month"], r["day"]).isoweekday()
        except ValueError:
            iso = None
        if iso != r["dow"]:
            mism += 1
        key = (r["year"], r["month"], r["day"])
        if key in seen:
            dup += 1
        seen.add(key)
    ndays = sum(
        (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1 for y in range(lo, hi + 1)
    )
    print(f"{tag}: rows={len(rows)} expected_days={ndays} mism={mism} dup={dup} missing={ndays-len(seen)}")


def annual(rows: list[dict], years: range, dow_col: bool = False) -> dict[int, dict]:
    out = {}
    for y in years:
        yr = [r for r in rows if r["year"] == y]
        wd = [r["births"] for r in yr if r["dow"] in (1, 2, 3, 4, 5)]
        wk = [r["births"] for r in yr if r["dow"] in (6, 7)]
        W = float(np.mean(wd))
        E = float(np.mean(wk))
        G = 100.0 * (W - E) / W
        sd_w = float(np.std(wd, ddof=1))
        sd_e = float(np.std(wk, ddof=1))
        se = float(np.sqrt(sd_w**2 / len(wd) + sd_e**2 / len(wk)))
        out[y] = dict(
            n_dates=len(yr), n_w=len(wd), n_e=len(wk),
            total=sum(r["births"] for r in yr),
            wd_total=sum(wd), wk_total=sum(wk),
            W=W, E=E, G=G, sd_w=sd_w, sd_e=sd_e, se=se,
        )
    return out


def ols(X: np.ndarray, y: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sse = float(np.sum(resid**2))
    r2 = 1 - sse / float(np.sum((y - y.mean())**2))
    return beta, sse, r2


def main() -> None:
    cdc = load(CDC)
    ssa = load(SSA)
    check(cdc, 1994, 2003, "CDC")
    check(ssa, 2000, 2014, "SSA")
    cdck = {(r["year"], r["month"], r["day"]) for r in cdc}
    ssak = {(r["year"], r["month"], r["day"]) for r in ssa}
    print("overlap 2000-2003:", len(cdck & ssak))

    H = [r for r in cdc if 1994 <= r["year"] <= 1999] + [r for r in ssa if 2000 <= r["year"] <= 2014]
    check(H, 1994, 2014, "H")
    print("H rows:", len(H), "CDC94-99:", sum(1 for r in cdc if r["year"] <= 1999))

    a = annual(H, range(1994, 2015))
    for y in (1994, 2000, 2009, 2010, 2014):
        d = a[y]
        print(f"{y}: n_w={d['n_w']} n_e={d['n_e']} W={d['W']:.4f} E={d['E']:.4f} "
              f"G={d['G']:.6f} sd_w={d['sd_w']:.3f} sd_e={d['sd_e']:.3f} se={d['se']:.3f} "
              f"total={d['total']} wd_tot={d['wd_total']} wk_tot={d['wk_total']}")
    print("G1994 W rounding:", round(a[1994]['W'], 1), round(a[1994]['E'], 1), round(a[1994]['G'], 2))
    print("E ratio 2010->2014:", (a[2014]['E'] / a[2010]['E'] - 1) * 100)
    print("total ratio 2010->2014:", (a[2014]['total'] / a[2010]['total'] - 1) * 100)

    t = np.arange(1994, 2015, dtype=float)
    g = np.array([a[y]["G"] for y in range(1994, 2015)], dtype=float)
    u = t - 2002.5
    # straight
    X = np.column_stack([np.ones(len(t)), u])
    beta, sse, r2 = ols(X, g)
    print("straight beta (int, slope):", beta, "SSE", sse, "R2", r2)
    # quadratic
    Xq = np.column_stack([np.ones(len(t)), u, u**2])
    bq, sq, r2q = ols(Xq, g)
    q = bq[2]
    vertex = 2002.5 - bq[1] / (2 * q)
    print("quad beta:", bq, "vertex", vertex, "SSE", sq, "concave", q < 0)
    # broken line
    best = None
    cands = []
    for c in range(1996, 2014):
        v = t - c
        Xb = np.column_stack([np.ones(len(t)), v * (t <= c), v * (t > c)])
        bb, sb, _ = ols(Xb, g)
        cands.append((c, bb, sb))
        if best is None or sb < best[2]:
            best = (c, bb, sb)
    print("broken best:", best[0], "beta", best[1], "SSE", best[2])
    print("broken top 5:", sorted(cands, key=lambda x: x[2])[:5])
    # post-2010 slope, t 2010..2014
    t5 = np.array([2010, 2011, 2012, 2013, 2014], dtype=float)
    g5 = np.array([a[y]["G"] for y in range(2010, 2015)])
    X5 = np.column_stack([np.ones(len(t5)), t5 - 2012])
    b5, s5, _ = ols(X5, g5)
    print("post2010 slope", b5[1], "SSE", s5)
    # endpoints
    print("d94_2010", a[2010]["G"] - a[1994]["G"])
    print("d09_2010", a[2010]["G"] - a[2009]["G"])
    print("d10_2014", a[2014]["G"] - a[2010]["G"])
    print("d94_2014", a[2014]["G"] - a[1994]["G"])
    print("fall 2010->2014", a[2010]["G"] - a[2014]["G"])

    # calibration CDC vs SSA 2000-2003
    for y in range(2000, 2004):
        gc = annual([r for r in cdc if r["year"] == y], range(y, y + 1))[y]["G"]
        gs = annual([r for r in ssa if r["year"] == y], range(y, y + 1))[y]["G"]
        print(f"calib {y}: G_cdc={gc:.4f} G_ssa={gs:.4f} |diff|={abs(gc-gs):.4f}")

    # weekday-specific context: weekday per-date means by weekday 2010 vs 2014
    for dw in range(1, 8):
        m10 = np.mean([r["births"] for r in H if r["year"] == 2010 and r["dow"] == dw])
        m14 = np.mean([r["births"] for r in H if r["year"] == 2014 and r["dow"] == dw])
        print(f"day {dw}: 2010 mean {m10:.1f} 2014 mean {m14:.1f} change {(m14/m10-1)*100:.2f}%")


if __name__ == "__main__":
    main()
