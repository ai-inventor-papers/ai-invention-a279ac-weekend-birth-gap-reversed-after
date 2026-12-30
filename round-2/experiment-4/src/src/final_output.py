"""Build the exp_gen_sol_out full_method_out.json (metadata + 54 worked examples)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import (
    B, BASE_YEAR, CDC_URL, COMPARISON_BASE_YEAR, COMPARISON_END_YEAR,
    END_YEAR, HOLIDAY_RULES_TEXT, REPORTING_PRECISION, SEED, SSA_URL,
    THRESHOLDS, VERDICT_LABELS,
)
from src.examples_build import build_examples
from src.results_export import write_json

DATASET_NAME = (
    "USA daily births 1994-2014 harmonized CDC_NCHS/SSA series; anchor comparison "
    "2009->2014 with 2010->2014 comparison baseline"
)

FIXED_KEYS = {"input", "output"}
KEY_RE = re.compile(r"^(metadata_[a-zA-Z_][a-zA-Z0-9_]*|predict_[a-zA-Z_][a-zA-Z0-9_]*)$")


def _file_entry(path: Path, workspace: Path) -> dict[str, Any]:
    try:
        rel = path.resolve().relative_to(workspace.resolve()).as_posix()
    except ValueError:
        rel = path.name
    raw = path.read_bytes()
    return {
        "path": rel,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _deviation_records(checks: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in checks.get("checks", []):
        if not c.get("pass", False):
            out.append({
                "name": str(c.get("name")),
                "kind": str(c.get("kind")),
                "observed": c.get("value"),
                "expected_limit": c.get("limit"),
                "note": str(c.get("note", "")),
            })
    return out


def _artifact_entries(result_dir: Path, workspace: Path,
                      extras: list[Path] | None = None) -> list[dict[str, Any]]:
    paths: list[Path] = []
    if result_dir.exists():
        for p in sorted(result_dir.iterdir()):
            if p.is_file() and "__pycache__" not in p.parts:
                paths.append(p)
    for p in (workspace / "README.md", workspace / ".aii" / "manifest.yaml",
              workspace / "prose_fields.json", workspace / "pyproject.toml",
              workspace / "uv.lock", workspace / "reproducibility.md", workspace / "method.py"):
        if p.exists():
            paths.append(p)
    if extras:
        for p in extras:
            if Path(p).exists():
                paths.append(Path(p))
    seen: set[str] = set()
    entries = []
    for p in paths:
        e = _file_entry(Path(p), workspace)
        if e["path"] in seen:
            continue
        seen.add(e["path"])
        entries.append(e)
    return entries


def load_prose(prose_path: Path, *, mode: str) -> dict[str, Any]:
    if prose_path.exists():
        data = json.loads(prose_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("prose_fields.json must be a JSON object")
        return {str(k): v for k, v in data.items()}
    if mode == "smoke":
        return {}
    raise FileNotFoundError(f"reader-facing prose file missing: {prose_path}")


def build_full_output(results_dir: Path, workspace: Path, primary: dict[str, Any],
                      baseline: dict[str, Any], annual_rows: list[dict[str, Any]],
                      overlap: dict[str, Any], holiday_profiles: dict[int, dict[str, Any]],
                      holiday_changes: dict[str, Any], contrast: dict[str, Any],
                      checks: dict[str, Any], recheck: dict[str, Any], core_info: dict[str, Any],
                      prose: dict[str, Any], *, mode: str = "full",
                      figure_spec: dict[str, Any] | None = None,
                      runtime_seconds: float | None = None,
                      reproduction_command: str = "uv run method.py") -> dict[str, Any]:
    """Assemble the final exp_gen_sol_out payload without registering the file itself."""
    examples = build_examples(primary, baseline, annual_rows, overlap, holiday_profiles,
                              holiday_changes, contrast)
    if len(examples) != 54:
        raise ValueError(f"examples count {len(examples)} != 54")

    reporting_path = results_dir / "reporting_values.json"
    reporting = json.loads(reporting_path.read_text(encoding="utf-8")) if reporting_path.exists() else {}
    provenance_path = results_dir / "data_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}

    artifacts = _artifact_entries(results_dir, workspace, extras=None)
    figure_paths = []
    for ext in ("png", "pdf"):
        p = results_dir / f"fig_weekday_changes_2009_2014.{ext}"
        if p.exists():
            figure_paths.append(_file_entry(p, workspace))
    spec_path = results_dir / "fig_weekday_changes_2009_2014.json"
    if spec_path.exists():
        figure_paths.append(_file_entry(spec_path, workspace))

    verdict_primary = primary["verdict"]["effective_verdict"]
    verdict_baseline = baseline["verdict"]["effective_verdict"]
    failed = _deviation_records(checks)
    summary = dict(checks.get("summary", {}))

    metadata: dict[str, Any] = {
        "format": "exp_gen_sol_out",
        "method_name": (
            "2009-anchor weekday/weekend birth-gap re-anchoring: day-level stratified date bootstrap "
            "primary (seed 12345, B=2000) + seven-day-block whole-shared trimmed confirmation; "
            "unchanged thresholds; arithmetic decomposition and uniform proportional-decline baseline; "
            "side-by-side 2010-anchor comparison baseline"
        ),
        "experiment": {
            "artifact_plan_id": "gen_plan_experiment_1_idx1",
            "title": "Starting the birth gap comparison at 2009",
            "question": (
                "Starting the comparison from the 2009 peak year instead of 2010, did the post-peak U.S. "
                "birth gap fall through a weekday-only drop concentrated on Tuesday through Thursday, "
                "with weekend births staying flat?"
            ),
            "answer_verdict_2009_anchor": verdict_primary,
            "comparison_baseline_verdict_2010_anchor": verdict_baseline,
            "block_confirms_boolean": bool(primary["verdict"]["block_confirms_boolean"]),
            "verdict_sensitivity_dependent": bool(primary["verdict"]["verdict_sensitivity_dependent"]),
        },
        "parameters": {
            "seed": SEED, "bootstrap_draws_full": B, "bootstrap_draws_this_run": int(primary["bootstrap_draws"]),
            "base_year": BASE_YEAR, "end_year": END_YEAR,
            "comparison_baseline_years": [COMPARISON_BASE_YEAR, COMPARISON_END_YEAR],
            "primary_method": "day_level",
            "block_confirmation_method": "seven_day_block_whole_shared_trimmed",
            "thresholds": THRESHOLDS,
            "verdict_labels": VERDICT_LABELS,
            "reporting_precision": REPORTING_PRECISION,
            "holiday_rules_text": HOLIDAY_RULES_TEXT,
            "mode": mode,
        },
        "data": {
            "data_urls": {"CDC_NCHS": CDC_URL, "SSA": SSA_URL},
            "staged_files": provenance.get("staged_files", {}),
            "harmonized_fingerprint": core_info.get("harmonized_fingerprint"),
            "sample_fingerprint": core_info["piece_fingerprints"]["2009+2014"],
            "sample_fingerprint_definition": (
                "SHA-256 over sorted ISO date IDs 2009-01-01..2009-12-31 and 2014-01-01..2014-12-31 "
                "joined by newline, no trailing newline (730 dates)"
            ),
            "piece_fingerprints": core_info["piece_fingerprints"],
            "harmonization": "CDC_NCHS rows year<=1999 (2,191) + SSA rows year>=2000 (5,479) = 7,670 dates, "
                              "1994-01-01..2014-12-31; CDC-SSA 2000-2003 overlap is calibration only",
            "staged_csv_sha256": provenance.get("staged_files", {}),
            "provenance_note": provenance.get("provenance_note"),
        },
        "headline_reporting_values": reporting,
        "artifacts": artifacts,
        "figures": figure_paths,
        "checks": {
            "summary": summary,
            "failed_or_deviating_checks_recorded_honestly": failed,
            "all_planned_checks_path": "results/checks.json" if (results_dir / "checks.json").exists() else None,
            "note": (
                "Checks are recorded with pass/fail explicitly; expected deviations are the 2009 quoted-means "
                "transcription mismatch and the shuffled placebo seed 303 weekday-only trigger (and its aggregate). "
                "No check is silently suppressed; failures are listed in deviations/failed_or_deviating_checks_recorded_honestly."
            ),
        },
        "deviations": failed,
        "independent_recheck": {
            "path": "results/independent_recheck.json" if (results_dir / "independent_recheck.json").exists() else None,
            "summary": {k: recheck.get(k) for k in (
                "overall_max_abs_diff", "booleans_equal", "all_digests_match",
                "n_numeric_fields_compared", "max_abs_diff_by_category")} if recheck else {},
            "note": "independent_recheck.py reads raw CSVs directly with stdlib+numpy, imports no src code, recomputes all points/strata/D and compares.",
        },
        "runtime_seconds": float(runtime_seconds) if runtime_seconds is not None else None,
        "reproduction_command": reproduction_command,
        "full_run_once_note": (
            "Full B=2000 run executed once from the staged data; determinism repeats inside the builder and "
            "recheck are byte-identical; smoke B=20 output is separate under scratch/smoke and never the full output."
        ),
        "schema_notes": (
            "exp_gen_sol_out: top-level metadata optional, datasets array with one dataset object; each example "
            "has input/output plus predict_* and metadata_* keys only (schema additionalProperties=false)."
        ),
        "upload_ignore_regexes": [
            r"(^|/)smoke/",
            r"(^|/)scratch/",
            r"(^|/)__pycache__/",
            r"(^|/)\.venv/",
            r"(^|/)logs/",
            r"(^|/)\.repl_agent\.ptylog$",
            r"(^|/)\.aii_claude_session\.json$",
        ],
    }
    if prose:
        metadata["prose"] = prose
        for key in ("description", "summary", "interpretation", "figure_caption", "limits", "readme_summary"):
            if key in prose:
                metadata[key] = prose[key]
        if "figure_caption" in prose:
            metadata["figure_caption"] = prose["figure_caption"]
    metadata["figure_spec"] = figure_spec or None

    payload = {
        "metadata": metadata,
        "datasets": [{"dataset": DATASET_NAME, "examples": examples}],
    }
    validate_payload(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> None:
    """Local structural validation mirroring exp_gen_sol_out's strict example key rules."""
    if not isinstance(payload, dict):
        raise ValueError("payload not object")
    if "datasets" not in payload:
        raise ValueError("missing datasets")
    ds = payload["datasets"]
    if not isinstance(ds, list) or len(ds) != 1:
        raise ValueError("datasets must be a one-element list")
    d = ds[0]
    if set(d.keys()) != {"dataset", "examples"}:
        raise ValueError("dataset object keys invalid")
    if not isinstance(d["dataset"], str) or not d["dataset"].strip():
        raise ValueError("empty dataset name")
    exs = d["examples"]
    if not isinstance(exs, list) or len(exs) != 54:
        raise ValueError(f"examples count {len(exs) if isinstance(exs, list) else 'non-list'} != 54")
    for i, ex in enumerate(exs):
        if not isinstance(ex, dict):
            raise ValueError(f"example {i} not object")
        if "input" not in ex or "output" not in ex:
            raise ValueError(f"example {i} missing input/output")
        for k, v in ex.items():
            if k not in FIXED_KEYS and not KEY_RE.match(k):
                raise ValueError(f"example {i} invalid key {k}")
            if isinstance(v, str) and not v.strip():
                raise ValueError(f"example {i} empty string {k}")
        if not ex.get("predict_our_method") or not ex.get("predict_baseline_comparison"):
            raise ValueError(f"example {i} missing prediction strings")


def write_full_output(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)
