"""Reader-facing formatting helpers shared by worked-example builders."""

from __future__ import annotations

from typing import Any


def pct(x: float, nd: int = 2) -> str:
    return f"{float(x):+.{nd}f}%"


def sign_pct(x: float, nd: int = 2) -> str:
    v = float(x)
    if v == 0.0:
        return "0.00%"
    return f"{v:+.{nd}f}%"


def pt(x: float, nd: int = 2) -> str:
    """Percentage-point value with sign, two decimals by default."""
    return f"{float(x):+.{nd}f} pp"


def plain_pt(x: float, nd: int = 2) -> str:
    return f"{float(x):.{nd}f} pp"


def ci(lo: float, hi: float, nd: int = 2) -> str:
    return f"[{float(lo):.{nd}f}, {float(hi):.{nd}f}] pp"


def ci_signed(lo: float, hi: float, nd: int = 2) -> str:
    return f"[{float(lo):+.{nd}f}, {float(hi):+.{nd}f}] pp"


def interval_brief(st: dict[str, Any], *, include_median: bool = True, include_se: bool = True,
                   include_probs: bool = True, include_point_in: bool = True) -> str:
    parts = [f"95% percentile interval [{float(st['ci_low_95']):.2f}, {float(st['ci_high_95']):.2f}] pp"]
    if include_median:
        parts.append(f"draw median {float(st['median']):+.2f}%")
    if include_se:
        parts.append(f"bootstrap SE {float(st['bootstrap_se']):.2f} pp")
    if include_probs:
        parts.append(f"P(change>0)={float(st['prob_gt_zero']):.3f}, P(change<0)={float(st['prob_lt_zero']):.3f}")
    if include_point_in:
        parts.append(f"point estimate inside interval: {'yes' if bool(st['point_in_interval']) else 'no'}")
    return "; ".join(parts)


def mean1(x: float) -> str:
    return f"{float(x):.1f}"


def gap2(x: float) -> str:
    return f"{float(x):.2f}%"


def gap_raw(x: float) -> str:
    return f"{float(x):.6f}%"


def bool_word(x: Any) -> str:
    if x is None:
        return "not_applicable"
    return "true" if bool(x) else "false"


def bool_word_plain(x: Any) -> str:
    return "true" if bool(x) else "false"


def verdict_phrase(v: str) -> str:
    """Keep the pre-registered label verbatim in examples; prose writers paraphrase separately."""
    return str(v)


def dows_text(dows: list[int]) -> str:
    return "{" + ",".join(str(int(d)) for d in dows) + "}"
