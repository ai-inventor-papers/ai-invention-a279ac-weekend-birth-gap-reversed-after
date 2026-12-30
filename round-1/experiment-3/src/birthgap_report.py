#!/usr/bin/env python3
"""Output-shaping helpers: JSON sanitising, rounding/report strings, CSV row
builders, and the exp_gen_sol_out schema contract used by full_method_out.json.

Nothing here computes statistics; it only shapes numbers that the core/data
modules already produced.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from birthgap_core import STAT_KEYS, STAT_DESCRIPTIONS, STAT_UNITS

DEFAULT_PRECISION_NOTE = (
    "Raw float values are stored in JSON/NPZ; display strings and CSV floats below "
    "follow the protocol convention (means/SDs 1 decimal, totals integers, G and "
    "contributions 2 decimals, percent changes 2 decimals, bootstrap medians and "
    "95% bounds 2 decimals)."
)


# ---------------------------------------------------------------------------
# JSON sanitising and strict writing
# ---------------------------------------------------------------------------

def _nonfinite_count(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, Mapping):
        return sum(_nonfinite_count(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_nonfinite_count(v) for v in obj)
    return 0


def to_jsonable(obj: Any) -> Any:
    """Convert numpy types and non-finite floats to strict JSON-safe values.

    Non-finite floats become None (JSON has no NaN/Inf). Counts of such values
    are reported elsewhere (bootstrap nan_counts); callers should check required
    scalars are finite before relying on them.
    """
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.size > 64:  # large arrays are stored in NPZ, not JSON
            return {"__array__": True, "shape": list(obj.shape), "dtype": str(obj.dtype)}
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    return obj


def write_json(path: Path, obj: Any, *, indent: int = 2) -> int:
    """Write strict JSON (allow_nan=False). Returns bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(obj), indent=indent, allow_nan=False, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    return len(text.encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Rounding / report strings
# ---------------------------------------------------------------------------

def r(value: float | None, decimals: int) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), decimals)


def pct(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}%"


def pp(value: float, decimals: int = 2, signed: bool = True) -> str:
    if signed:
        return f"{value:+.{decimals}f} pp"
    return f"{value:.{decimals}f} pp"


def ci_str(lo: float, hi: float, decimals: int = 2) -> str:
    return f"[{lo:.{decimals}f}, {hi:.{decimals}f}]"


# ---------------------------------------------------------------------------
# CSV row builders
# ---------------------------------------------------------------------------

def year_means_rows(year_stats: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year in sorted(year_stats):
        st = year_stats[year]
        rows.append({
            "year": int(year),
            "n_weekday_dates": int(st["n_weekday_dates"]),
            "weekday_total": int(st["weekday_total"]),
            "W": float(st["W"]),
            "weekday_sd": float(st["weekday_sd"]),
            "weekday_sd_ddof1": float(st["weekday_sd_ddof1"]),
            "weekday_se": float(st["weekday_se"]),
            "n_weekend_dates": int(st["n_weekend_dates"]),
            "weekend_total": int(st["weekend_total"]),
            "E": float(st["E"]),
            "weekend_sd": float(st["weekend_sd"]),
            "weekend_sd_ddof1": float(st["weekend_sd_ddof1"]),
            "weekend_se": float(st["weekend_se"]),
            "se_mean_difference": float(st["se_mean_difference"]),
            "total_births": int(st["total_births"]),
            "G": float(st["G"]),
            "source": ",".join(st["source"]),
        })
    return rows


def decomposition_rows(
    point: Mapping[str, float],
    day_summary: Mapping[str, Any],
    block_summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """One row per statistic: point, day-level median/lo/hi, block median/lo/hi."""
    rows: list[dict[str, Any]] = []
    for key in STAT_KEYS:
        d = day_summary["stats"].get(key, {}) or {}
        b = block_summary["stats"].get(key, {}) or {}
        rows.append({
            "statistic": key,
            "description": STAT_DESCRIPTIONS[key],
            "unit": STAT_UNITS[key],
            "point": float(point[key]) if point.get(key) is not None and math.isfinite(float(point[key])) else None,
            "day_level_median": d.get("median"),
            "day_level_lo95": d.get("lo_95"),
            "day_level_hi95": d.get("hi_95"),
            "block_level_median": b.get("median"),
            "block_level_lo95": b.get("lo_95"),
            "block_level_hi95": b.get("hi_95"),
            "day_level_B": day_summary.get("B"),
            "block_level_B": block_summary.get("B"),
            "bootstrap_seed": day_summary.get("seed"),
        })
    return rows


# ---------------------------------------------------------------------------
# exp_gen_sol_out schema shape
# ---------------------------------------------------------------------------

def build_exp_gen_sol_out(
    metadata: Mapping[str, Any],
    dataset_name: str,
    examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Top-level object accepted by the exp_gen_sol_out schema.

    Schema: required 'datasets' (minItems 1); optional 'metadata' with free
    additionalProperties; each dataset item {'dataset': str, 'examples': [..]}
    with additionalProperties false; each example has required string 'input' and
    'output', and optional string 'predict_*' / any 'metadata_*' fields.
    """
    ds_examples = []
    for ex in examples:
        clean: dict[str, Any] = {}
        for k, v in ex.items():
            if k in ("input", "output"):
                clean[k] = str(v)
            elif k.startswith("predict_") or k.startswith("metadata_"):
                if isinstance(v, str):
                    clean[k] = v
                else:
                    clean[k] = json.dumps(to_jsonable(v), allow_nan=False, ensure_ascii=False)
            else:
                raise ValueError(f"example key {k!r} is not allowed by exp_gen_sol_out")
        ds_examples.append(clean)
    return {
        "metadata": dict(metadata),
        "datasets": [{"dataset": dataset_name, "examples": ds_examples}],
    }


def validate_exp_gen_sol_shape(data: Any) -> list[str]:
    """Local equivalent of the exp_gen_sol_out schema checks (returns [] if valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["top level is not an object"]
    allowed_top = {"metadata", "datasets"}
    extra = set(data.keys()) - allowed_top
    if extra:
        errors.append(f"top-level additional properties not allowed: {sorted(extra)}")
    if "datasets" not in data:
        errors.append("missing required top-level 'datasets'")
        return errors
    if "metadata" in data and not isinstance(data["metadata"], dict):
        errors.append("metadata must be an object")
    datasets = data["datasets"]
    if not isinstance(datasets, list) or len(datasets) < 1:
        errors.append("datasets must be a non-empty list")
        return errors
    for i, ds in enumerate(datasets):
        if not isinstance(ds, dict):
            errors.append(f"datasets[{i}] not an object")
            continue
        ds_extra = set(ds.keys()) - {"dataset", "examples"}
        if ds_extra:
            errors.append(f"datasets[{i}] additional properties not allowed: {sorted(ds_extra)}")
        if not isinstance(ds.get("dataset"), str) or not ds.get("dataset"):
            errors.append(f"datasets[{i}].dataset must be a non-empty string")
        exs = ds.get("examples")
        if not isinstance(exs, list) or len(exs) < 1:
            errors.append(f"datasets[{i}].examples must be a non-empty list")
            continue
        for j, ex in enumerate(exs):
            if not isinstance(ex, dict):
                errors.append(f"datasets[{i}].examples[{j}] not an object")
                continue
            for req in ("input", "output"):
                if req not in ex:
                    errors.append(f"datasets[{i}].examples[{j}] missing {req}")
                elif not isinstance(ex[req], str) or not ex[req].strip():
                    errors.append(f"datasets[{i}].examples[{j}].{req} must be a non-empty string")
            for k in ex:
                if k in ("input", "output"):
                    continue
                if not (k.startswith("predict_") or k.startswith("metadata_")):
                    errors.append(f"datasets[{i}].examples[{j}] key {k!r} not allowed")
                elif k.startswith("metadata_") and isinstance(ex[k], str) and not ex[k].strip():
                    errors.append(f"datasets[{i}].examples[{j}].{k} is an empty string")
            if not any(k.startswith("predict_") for k in ex):
                errors.append(f"datasets[{i}].examples[{j}] has no predict_* field")
            else:
                for k in ex:
                    if k.startswith("predict_") and (not isinstance(ex[k], str) or not ex[k].strip()):
                        errors.append(f"datasets[{i}].examples[{j}].{k} must be a non-empty string")
    return errors


# ---------------------------------------------------------------------------
# Prose loading (writer-authored text lives in prose.json)
# ---------------------------------------------------------------------------

PROSE_KEYS = ("summary", "interpretation", "figure_caption", "figure_title",
              "waterfall_title", "forest_title", "chart_ylabel", "chart_xlabel",
              "chart_series_label", "waterfall_categories", "forest_categories",
              "forest_error_label", "forest_sides")


def load_prose(path: Path | None) -> dict[str, Any]:
    """Load writer-authored prose. Missing file/keys are reported by the caller;
    numeric/structured fields stay code-owned, only text keys are taken here."""
    if path is None:
        return {"present": False}
    if not path.exists():
        return {"present": False}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"prose file is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("prose file must be a JSON object")
    out: dict[str, Any] = {"present": True}
    for key in PROSE_KEYS:
        val = obj.get(key)
        if val is None:
            continue
        if key in ("waterfall_categories", "forest_categories", "forest_sides"):
            if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
                raise ValueError(f"prose key {key} must be a list of non-empty strings")
            out[key] = [str(x) for x in val]
        else:
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"prose key {key} must be a non-empty string")
            out[key] = str(val)
    return out
