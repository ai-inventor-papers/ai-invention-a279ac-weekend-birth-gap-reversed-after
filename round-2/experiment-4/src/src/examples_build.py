"""Assemble and validate the 54 worked examples for exp_gen_sol_out."""

from __future__ import annotations

import re
from typing import Any

from src.examples_core import build_weekday_examples, build_group_examples, build_pooled_example
from src.examples_advanced import build_decomposition_example, build_verdict_example
from src.examples_context import (
    build_annual_examples, build_calibration_examples,
    build_holiday_examples, build_contrast_examples,
)

ALLOWED_FIXED = {"input", "output"}
KEY_RE = re.compile(r"^(metadata_[a-zA-Z_][a-zA-Z0-9_]*|predict_[a-zA-Z_][a-zA-Z0-9_]*)$")
PLACEHOLDER_RE = re.compile(r"placeholder|todo|tbd|fixme|to be filled|lorem ipsum|\.\.\.", re.IGNORECASE)


def build_examples(primary: dict[str, Any], baseline: dict[str, Any], annual_rows: list[dict[str, Any]],
                   overlap: dict[str, Any], holiday_profiles: dict[int, dict[str, Any]],
                   holiday_changes: dict[str, Any], contrast: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    examples.extend(build_weekday_examples(primary, baseline))         # 7
    examples.extend(build_group_examples(primary, baseline))         # 5
    examples.append(build_pooled_example(primary, baseline))         # 1
    examples.append(build_decomposition_example(primary, baseline))  # 1
    examples.append(build_verdict_example(primary, baseline))        # 1
    examples.extend(build_annual_examples(annual_rows))              # 21
    examples.extend(build_calibration_examples(overlap))             # 4
    examples.extend(build_holiday_examples(holiday_profiles, holiday_changes, baseline))  # 7
    examples.extend(build_contrast_examples(contrast, baseline))     # 7
    validate_examples(examples)
    return examples


def validate_examples(examples: list[dict[str, Any]]) -> None:
    if len(examples) != 54:
        raise ValueError(f"worked examples count {len(examples)} != 54")
    kinds: dict[str, int] = {}
    for i, ex in enumerate(examples):
        if not isinstance(ex, dict):
            raise ValueError(f"example {i} is not an object")
        for key, val in ex.items():
            if key not in ALLOWED_FIXED and not KEY_RE.match(key):
                raise ValueError(f"example {i}: schema-disallowed key {key}")
            if isinstance(val, str):
                if not val.strip():
                    raise ValueError(f"example {i}: empty string for {key}")
                m = PLACEHOLDER_RE.search(val)
                if m:
                    raise ValueError(f"example {i}: placeholder-like token {m.group(0)!r} in {key}")
            else:
                # metadata may carry structured values; nested strings are checked recursively
                def scan_strings(obj: Any) -> None:
                    if isinstance(obj, str):
                        if PLACEHOLDER_RE.search(obj):
                            raise ValueError(f"example {i}: placeholder-like token in metadata {key}")
                    elif isinstance(obj, dict):
                        for v in obj.values():
                            scan_strings(v)
                    elif isinstance(obj, list):
                        for v in obj:
                            scan_strings(v)
                scan_strings(val)
        for req in ("input", "output"):
            if req not in ex:
                raise ValueError(f"example {i}: missing required {req}")
        for pred in ("predict_our_method", "predict_baseline_comparison"):
            if pred not in ex or not isinstance(ex[pred], str) or not ex[pred].strip():
                raise ValueError(f"example {i}: missing/empty {pred}")
        kind = str(ex.get("metadata_kind", ""))
        kinds[kind] = kinds.get(kind, 0) + 1
    expected_kinds = {
        "weekday_percent_change_and_interval": 7,
        "group_pooled_percent_change_and_interval": 5,
        "pooled_gap_uniform_proportional_baseline_and_anchor_contrast": 1,
        "gap_arithmetic_decomposition_base_to_end": 1,
        "verdict_decision_rule_booleans_and_effective_category": 1,
        "annual_descriptive_series_row": 21,
        "overlap_harmonization_calibration_row": 4,
        "holiday_excluded_descriptive_weekday_row": 7,
        "year_contrast_gap_tie_2009_to_2010_row": 7,
    }
    if kinds != expected_kinds:
        raise ValueError(f"example kind counts {kinds} != expected {expected_kinds}")
