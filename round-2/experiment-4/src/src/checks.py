"""Assemble every data, reference, toy, gate, placebo, determinism and audit check."""

from __future__ import annotations

from typing import Any

from src.checks_common import summarize_checks
from src.checks_data import contract_checks, holiday_checks
from src.checks_gates import (
    finite_draw_count_checks,
    full_scale_gate_checks,
    recheck_checks,
    uniform_baseline_and_observed_volume_checks,
)
from src.checks_ref import baseline_reference_checks, primary_reference_checks
from src.checks_toy import (
    determinism_checks,
    placebo_checks,
    toy_arithmetic_checks,
    toy_boot_checks,
)


def run_all_checks(cdc: Any, ssa: Any, harm: dict[str, Any],
                   rows_by_year: dict[int, list[Any]], overlap: dict[str, Any],
                   annual_rows: list[dict[str, Any]], contrast: dict[str, Any],
                   holiday_profiles: dict[int, dict[str, Any]],
                   holiday_changes_09_14: dict[str, Any],
                   holiday_changes_10_14: dict[str, Any],
                   primary: dict[str, Any], baseline: dict[str, Any],
                   recheck: dict[str, Any] | None) -> dict[str, Any]:
    """Return {'checks': [...], 'summary': {...}} in a stable category order."""
    checks: list[dict[str, Any]] = []
    checks.extend(contract_checks(cdc, ssa, harm, rows_by_year, overlap, annual_rows, contrast))
    checks.extend(primary_reference_checks(primary, baseline))
    checks.extend(baseline_reference_checks(baseline))
    checks.extend(holiday_checks(holiday_profiles, holiday_changes_09_14, holiday_changes_10_14))
    checks.extend(toy_arithmetic_checks())
    checks.extend(toy_boot_checks())
    checks.extend(placebo_checks(rows_by_year, n_draws=int(primary["bootstrap_draws"])))
    checks.extend(determinism_checks(primary, rows_by_year))
    checks.extend(finite_draw_count_checks(primary, target_draws=2000))
    checks.extend(full_scale_gate_checks(primary))
    checks.extend(uniform_baseline_and_observed_volume_checks(primary))
    if recheck is not None:
        checks.extend(recheck_checks(recheck))
    summary = summarize_checks(checks)
    return {"checks": checks, "summary": summary}
