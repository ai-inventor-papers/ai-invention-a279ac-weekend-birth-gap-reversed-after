"""Shared check-row builder and summary helpers for the audit/check gates."""

from __future__ import annotations

from typing import Any


def ck(name: str, value: Any, limit: Any, passed: bool, note: str = "", kind: str = "gate") -> dict[str, Any]:
    """One check row: observed value, comparison limit/target, pass flag, explanatory note."""
    return {
        "name": str(name),
        "kind": str(kind),
        "value": value,
        "limit": limit,
        "pass": bool(passed),
        "note": str(note),
    }


def numeric_close(value: float, target: float, tolerance: float) -> tuple[float, float, bool]:
    diff = abs(float(value) - float(target))
    return float(diff), float(tolerance), bool(diff <= tolerance)


def summarize_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [c["name"] for c in checks if not c["pass"]]
    passed = [c["name"] for c in checks if c["pass"]]
    kinds: dict[str, dict[str, int]] = {}
    for c in checks:
        k = c.get("kind", "gate")
        bucket = kinds.setdefault(k, {"total": 0, "passed": 0, "failed": 0})
        bucket["total"] += 1
        bucket["passed" if c["pass"] else "failed"] += 1
    return {
        "n_checks": len(checks),
        "n_passed": len(passed),
        "n_failed": len(failed),
        "failed_names": failed,
        "passed_names": passed,
        "by_kind": kinds,
        "all_pass": bool(len(failed) == 0),
    }
