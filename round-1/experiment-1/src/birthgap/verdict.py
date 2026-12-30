"""Verdict rules and scheme combination (deterministic; no runtime fields)."""

from __future__ import annotations

from typing import Any

FLAG_LETTERS = ("A", "B", "C", "D", "E")
CONTRADICTION_LETTERS = ("X1", "X2", "X3", "X4")

DECISION_PRIORITY = [
    "X1-X4 present -> contradicted",
    "all A-E -> reversal_supported",
    "Fp < 1.0 -> no_material_difference",
    "else -> cannot_tell",
]

THRESHOLDS = {
    "p_peak_min": 0.5,
    "concave_fraction_min": 0.5,
    "vertex_window": [2009, 2010],
    "slope_hi_max": 0.0,
    "Fp_min": 1.0,
    "fall_lo_min": 0.0,
    "p_b2neg_min": 0.5,
}

WEEKDAY_SPECIFIC_CLAUSE = {
    "evaluated": False,
    "belongs_to": "separate weekday-specific analysis",
    "conditions_not_evaluated": [
        "Tue-Thu weekday per-date means each fall >=2% with combined Tue-Thu interval below 0",
        "Sat and Sun rise >=2% with combined weekend interval above 0",
        "Mon and Fri point changes within +/-0.5% of their 2010 per-date means",
    ],
}


def _ci_pair(stat: dict) -> tuple:
    lo = stat.get("ci_2.5") if stat is not None else None
    hi = stat.get("ci_97.5") if stat is not None else None
    lo = float(lo) if lo is not None else None
    hi = float(hi) if hi is not None else None
    return lo, hi


def verdict_rule(point: dict, boot: dict) -> dict:
    """Exact verdict rule from docs/build_spec.md.

    point keys: g2009, g2010, g2014, b2_point (optional others)
    boot keys: p_peak_2009_2010, vertex{ci_2.5,ci_97.5}, concave_fraction,
               slope_post2010{ci_2.5,ci_97.5}, fall_2010_2014{ci_2.5,ci_97.5},
               p_b2_negative
    """
    g2009 = float(point["g2009"])
    g2010 = float(point["g2010"])
    g2014 = float(point["g2014"])
    b2_point = point.get("b2_point", None)
    b2_point = float(b2_point) if b2_point is not None else None

    Fp = float(g2010 - g2014)

    p_peak = float(boot["p_peak_2009_2010"])
    vertex_ci_lo, vertex_ci_hi = _ci_pair(boot["vertex"])
    concave_fraction = float(boot["concave_fraction"])
    slope_lo, slope_hi = _ci_pair(boot["slope_post2010"])
    fall_lo, fall_hi = _ci_pair(boot["fall_2010_2014"])
    p_b2neg = boot.get("p_b2_negative", None)
    p_b2neg = float(p_b2neg) if p_b2neg is not None else None

    # Support flags A-E
    A = bool(p_peak >= 0.5)
    B = bool(
        (vertex_ci_lo is not None and vertex_ci_hi is not None)
        and (vertex_ci_lo <= 2010.0 and vertex_ci_hi >= 2009.0)
        and (concave_fraction >= 0.5)
    )
    C = bool(slope_hi is not None and slope_hi < 0.0)
    D = bool(
        (Fp >= 1.0)
        and (fall_lo is not None and fall_lo > 0.0)
    )
    E = bool(
        (b2_point is not None and b2_point < 0.0)
        and (p_b2neg is not None and p_b2neg >= 0.5)
    )

    # Contradiction flags X1-X4
    X1 = bool(g2014 >= max(g2009, g2010))
    X2 = bool(slope_lo is not None and slope_lo >= 0.0)
    X3 = bool(b2_point is not None and b2_point >= 0.0)
    X4 = bool(fall_hi is not None and fall_hi <= 0.0)

    flags = {
        "A": A, "B": B, "C": C, "D": D, "E": E,
        "X1": X1, "X2": X2, "X3": X3, "X4": X4,
    }

    if X1 or X2 or X3 or X4:
        verdict = "contradicted"
    elif A and B and C and D and E:
        verdict = "reversal_supported"
    elif Fp < 1.0:
        verdict = "no_material_difference"
    else:
        verdict = "cannot_tell"

    return {
        "verdict": verdict,
        "flags": flags,
        "all_support_flags": bool(A and B and C and D and E),
        "any_contradiction_flag": bool(X1 or X2 or X3 or X4),
        "Fp": Fp,
        "p_peak": p_peak,
    }


def _flags_dict(flags: dict) -> dict:
    return {k: bool(flags[k]) for k in list(FLAG_LETTERS) + list(CONTRADICTION_LETTERS)}


def _evidence(boot: dict, b2_point) -> dict:
    return {
        "p_peak_2009_2010": float(boot["p_peak_2009_2010"]),
        "p_peak_2009": float(boot["p_peak_2009"]),
        "p_peak_2010": float(boot["p_peak_2010"]),
        "vertex": {
            "median": boot["vertex"].get("median"),
            "ci_2.5": boot["vertex"].get("ci_2.5"),
            "ci_97.5": boot["vertex"].get("ci_97.5"),
        },
        "slope_post2010": {
            "median": boot["slope_post2010"].get("median"),
            "ci_2.5": boot["slope_post2010"].get("ci_2.5"),
            "ci_97.5": boot["slope_post2010"].get("ci_97.5"),
        },
        "slope_before": {
            "median": boot["slope_before"].get("median"),
            "ci_2.5": boot["slope_before"].get("ci_2.5"),
            "ci_97.5": boot["slope_before"].get("ci_97.5"),
        },
        "slope_after": {
            "median": boot["slope_after"].get("median"),
            "ci_2.5": boot["slope_after"].get("ci_2.5"),
            "ci_97.5": boot["slope_after"].get("ci_97.5"),
        },
        "fall_2010_2014": {
            "median": boot["fall_2010_2014"].get("median") if "fall_2010_2014" in boot else boot["fall"].get("median"),
            "ci_2.5": boot["fall_2010_2014"].get("ci_2.5") if "fall_2010_2014" in boot else boot["fall"].get("ci_2.5"),
            "ci_97.5": boot["fall_2010_2014"].get("ci_97.5") if "fall_2010_2014" in boot else boot["fall"].get("ci_97.5"),
        },
        "harmonic_2010": boot.get("harmonic_2010", {}),
        "harmonic_2014": boot.get("harmonic_2014", {}),
        "g1994": boot.get("g1994", {}),
        "g2009": boot.get("g2009", {}),
        "concave_fraction": float(boot["concave_fraction"]),
        "p_b2_negative": boot.get("p_b2_negative", None),
        "b2_point": b2_point,
    }


def combine_schemes(point: dict, day_summary: dict, block_summary: dict, block_alt_summary: dict) -> dict:
    """Combine day-level verdict with block-level robustness input and block_alt diagnostic.

    Exact combination rules follow docs/build_spec.md (verdict output schema shown there).
    block_alt is diagnostic only and never changes the final verdict.
    """
    day_r = verdict_rule(point, day_summary)
    block_r = verdict_rule(point, block_summary)
    alt_r = verdict_rule(point, block_alt_summary)

    day_v = day_r["verdict"]
    block_v = block_r["verdict"]
    alt_v = alt_r["verdict"]

    block_flags = block_r["flags"]
    block_all_support = all(block_flags[k] for k in FLAG_LETTERS)
    block_failed = [k for k in FLAG_LETTERS if not block_flags[k]]

    block_sensitivity_disagreement = False
    downgrade_reason = None

    if day_v == "reversal_supported":
        if block_all_support:
            final = "reversal_supported"
            block_sensitivity_disagreement = False
        else:
            final = "cannot_tell"
            block_sensitivity_disagreement = True
            downgrade_reason = (
                "day-level reversal_supported downgraded: block-level failed flag(s) "
                + ", ".join(block_failed)
            )
    elif day_v == "contradicted":
        if block_v == "contradicted":
            final = "contradicted"
            block_sensitivity_disagreement = False
        else:
            block_sensitivity_disagreement = True
            x1_point = day_r["flags"]["X1"]
            x3_point = day_r["flags"]["X3"]
            if x1_point or x3_point:
                final = "contradicted"
                downgrade_reason = (
                    f"day-level contradicted retained despite block-level verdict {block_v}: "
                    f"point-level hard contradiction holds (X1={x1_point}, X3={x3_point})"
                )
            else:
                final = "cannot_tell"
                downgrade_reason = (
                    f"day-level contradicted downgraded to cannot_tell: block-level verdict {block_v} "
                    f"and no point-level hard contradiction (X1=False, X3=False)"
                )
    elif day_v == "no_material_difference":
        if block_v == day_v:
            final = "no_material_difference"
            block_sensitivity_disagreement = False
        else:
            final = "cannot_tell"
            block_sensitivity_disagreement = True
            downgrade_reason = (
                f"day-level no_material_difference downgraded to cannot_tell: "
                f"block-level verdict {block_v} differs"
            )
    else:  # day-level cannot_tell
        final = "cannot_tell"
        block_sensitivity_disagreement = bool(block_v != day_v)
        if block_sensitivity_disagreement:
            downgrade_reason = (
                f"day-level cannot_tell retained conservatively; block-level verdict {block_v} differs"
            )

    alt_agrees_with_day = bool(alt_v == day_v)
    alt_all_support = bool(all(alt_r["flags"][k] for k in FLAG_LETTERS))
    block_alt_disagreement = bool(not alt_agrees_with_day)

    g2009 = float(point["g2009"])
    g2010 = float(point["g2010"])
    g2014 = float(point["g2014"])
    b2_point = point.get("b2_point", None)
    b2_point = float(b2_point) if b2_point is not None else None
    Fp = float(g2010 - g2014)
    peak_window_max = float(point.get("peak_point_window_max", max(g2009, g2010)))
    peak_point_year = point.get("peak_point_year", None)
    if peak_point_year is None:
        peak_point_year = 2010 if g2010 >= g2009 else 2009
    g1994 = point.get("g1994", None)
    g1994 = float(g1994) if g1994 is not None else None

    probabilities = {}
    for scheme_name, summ in (("day", day_summary), ("block", block_summary), ("block_alt", block_alt_summary)):
        probabilities[f"p_peak_2009_2010_{scheme_name}"] = float(summ["p_peak_2009_2010"])
        probabilities[f"p_peak_2009_{scheme_name}"] = float(summ["p_peak_2009"])
        probabilities[f"p_peak_2010_{scheme_name}"] = float(summ["p_peak_2010"])
        probabilities[f"p_b2_negative_{scheme_name}"] = (
            float(summ["p_b2_negative"]) if summ.get("p_b2_negative") is not None else None
        )
        probabilities[f"concave_fraction_{scheme_name}"] = float(summ["concave_fraction"])

    diagnostics = {
        "peak_elsewhere": {
            "day": day_summary.get("peak_elsewhere_diagnostic"),
            "block": block_summary.get("peak_elsewhere_diagnostic"),
            "block_alt": block_alt_summary.get("peak_elsewhere_diagnostic"),
        },
        "tie_draws": {
            "day": day_summary.get("tie_draws"),
            "block": block_summary.get("tie_draws"),
            "block_alt": block_alt_summary.get("tie_draws"),
        },
        "nan_counts": {
            "day": day_summary.get("nan_counts"),
            "block": block_summary.get("nan_counts"),
            "block_alt": block_alt_summary.get("nan_counts"),
        },
    }

    return {
        "verdict": final,
        "verdict_day_level": day_v,
        "verdict_block_level": block_v,
        "verdict_block_alt_level": alt_v,
        "block_sensitivity_disagreement": bool(block_sensitivity_disagreement),
        "block_alt_disagreement": bool(block_alt_disagreement),
        "block_alt_agrees_with_day": bool(alt_agrees_with_day),
        "block_alt_all_support_flags": bool(alt_all_support),
        "downgrade_reason": downgrade_reason,
        "decision_priority": list(DECISION_PRIORITY),
        "flags_day": _flags_dict(day_r["flags"]),
        "flags_block": _flags_dict(block_r["flags"]),
        "flags_block_alt": _flags_dict(alt_r["flags"]),
        "point_quantities": {
            "g1994": g1994,
            "g2009": g2009,
            "g2010": g2010,
            "g2014": g2014,
            "Fp": Fp,
            "peak_point_window_max": peak_window_max,
            "peak_point_year": int(peak_point_year),
            "b2_point": b2_point,
        },
        "probabilities": probabilities,
        "evidence": {
            "day": _evidence(day_summary, b2_point),
            "block": _evidence(block_summary, b2_point),
            "block_alt": _evidence(block_alt_summary, b2_point),
        },
        "thresholds": dict(THRESHOLDS),
        "diagnostics": diagnostics,
        "weekday_specific_clause": dict(WEEKDAY_SPECIFIC_CLAUSE),
        "context_weekday_means_note": "descriptive context only; verdict clause not evaluated",
    }


# ---------------------------------------------------------------------------
# Synthetic cases (shared by method.py's T3 self-test and tests/test_verdict.py)
# ---------------------------------------------------------------------------
def _boot(
    p_peak=0.716,
    vertex_ci=(2008.682, 2010.352),
    concave_fraction=1.0,
    slope_ci=(-1.211, -0.522),
    fall_ci=(1.880, 4.827),
    p_b2neg=1.0,
    p_peak_2009=0.3465,
    p_peak_2010=0.3695,
) -> dict:
    return {
        "p_peak_2009_2010": float(p_peak),
        "p_peak_2009": float(p_peak_2009),
        "p_peak_2010": float(p_peak_2010),
        "vertex": {"n": 2000, "median": (vertex_ci[0] + vertex_ci[1]) / 2.0,
                   "ci_2.5": float(vertex_ci[0]), "ci_97.5": float(vertex_ci[1])},
        "concave_fraction": float(concave_fraction),
        "slope_post2010": {"n": 2000, "median": (slope_ci[0] + slope_ci[1]) / 2.0,
                           "ci_2.5": float(slope_ci[0]), "ci_97.5": float(slope_ci[1])},
        "slope_before": {"n": 2000, "median": 1.0, "ci_2.5": 0.8, "ci_97.5": 1.2},
        "slope_after": {"n": 2000, "median": -0.49, "ci_2.5": -0.8, "ci_97.5": -0.2},
        "fall_2010_2014": {"n": 2000, "median": (fall_ci[0] + fall_ci[1]) / 2.0,
                           "ci_2.5": float(fall_ci[0]), "ci_97.5": float(fall_ci[1])},
        "harmonic_2010": {"n": 2000, "median": 38.9, "ci_2.5": 38.7, "ci_97.5": 39.1},
        "harmonic_2014": {"n": 2000, "median": 35.6, "ci_2.5": 35.4, "ci_97.5": 35.8},
        "g1994": {"n": 2000, "median": 26.6, "ci_2.5": 26.4, "ci_97.5": 26.8},
        "g2009": {"n": 2000, "median": 38.86, "ci_2.5": 38.6, "ci_97.5": 39.1},
        "p_b2_negative": float(p_b2neg),
        "concave_fraction": float(concave_fraction),
    }


def _point(g1994=26.631983, g2009=38.877026, g2010=38.881005, g2014=35.548115, b2_point=-0.419379) -> dict:
    return {
        "g1994": float(g1994),
        "g2009": float(g2009),
        "g2010": float(g2010),
        "g2014": float(g2014),
        "b2_point": float(b2_point),
    }


def synthetic_cases() -> list[dict]:
    """Synthetic verdict unit cases (8 cases incl. contradiction priority ordering)."""
    cases = []

    # 1. all A-E true, no X flags -> reversal_supported
    cases.append({
        "name": "reversal_supported_all_flags",
        "point": _point(),
        "boot": _boot(),
        "expected": "reversal_supported",
        "note": "base supporting case: A,B,C,D,E all true; X1-X4 all false",
    })

    # 2. X1 true while A-E all true -> contradicted (priority over reversal_supported)
    cases.append({
        "name": "contradicted_X1_priority_over_support",
        "point": _point(g2014=39.0),
        "boot": _boot(),
        "expected": "contradicted",
        "note": "g2014 >= max(g2009,g2010): X1 true even though A-E all true",
    })

    # 3. X3 at boundary b2_point == 0.0 -> contradicted
    cases.append({
        "name": "contradicted_X3_b2_point_zero_boundary",
        "point": _point(b2_point=0.0),
        "boot": _boot(p_b2neg=0.6),
        "expected": "contradicted",
        "note": "X3 = b2_point >= 0.0 (boundary); E false because b2_point not < 0",
    })

    # 4. X4 boundary fall_hi == 0.0 -> contradicted
    cases.append({
        "name": "contradicted_X4_fall_ci_hi_zero_boundary",
        "point": _point(),
        "boot": _boot(fall_ci=(-5.0, 0.0)),
        "expected": "contradicted",
        "note": "X4 = fall_hi <= 0.0 (boundary); D false because fall_lo <= 0",
    })

    # 5. X2 boundary slope_lo == 0.0 -> contradicted
    cases.append({
        "name": "contradicted_X2_slope_lo_zero_boundary",
        "point": _point(),
        "boot": _boot(slope_ci=(0.0, 0.4)),
        "expected": "contradicted",
        "note": "X2 = slope_lo >= 0.0 (boundary); C false because slope_hi not < 0",
    })

    # 6. crossing slope CI with negative point slope -> cannot_tell (ambiguity rule)
    cases.append({
        "name": "cannot_tell_crossing_slope_ci",
        "point": _point(),
        "boot": _boot(slope_ci=(-0.1, 0.5)),
        "expected": "cannot_tell",
        "note": "C false (slope_hi not < 0), X2 false (slope_lo < 0), A,B,D,E true, Fp>=1",
    })

    # 7. Fp < 1 with no contradiction flags -> no_material_difference
    cases.append({
        "name": "no_material_difference_Fp_below_one",
        "point": _point(g2009=37.5, g2010=38.0, g2014=37.5, b2_point=-0.3),
        "boot": _boot(p_peak=0.6, slope_ci=(-1.0, -0.2), fall_ci=(0.2, 1.5)),
        "expected": "no_material_difference",
        "note": "Fp=0.5<1; g2014<max(g2009,g2010) so X1 false; no X flags; all A-E not all true (D fails)",
    })

    # 8. contradiction priority over no_material_difference (X1 true and Fp<1)
    cases.append({
        "name": "contradicted_priority_over_no_material_difference",
        "point": _point(g2009=38.4, g2010=38.5, g2014=39.0, b2_point=-0.3),
        "boot": _boot(p_peak=0.6, slope_ci=(-1.0, -0.2), fall_ci=(0.2, 1.5)),
        "expected": "contradicted",
        "note": "Fp<1 would give no_material_difference, but X1 true -> contradicted first",
    })

    return cases


def run_synthetic_verdict_tests() -> dict:
    """Run the synthetic verdict cases; returns counts and per-case results."""
    cases = synthetic_cases()
    details = []
    passed = 0
    failed = []
    for case in cases:
        got = verdict_rule(case["point"], case["boot"])["verdict"]
        exp = case["expected"]
        ok = got == exp
        if ok:
            passed += 1
        else:
            failed.append(case["name"])
        details.append({"name": case["name"], "expected": exp, "got": got, "pass": bool(ok)})
    return {
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "details": details,
    }
