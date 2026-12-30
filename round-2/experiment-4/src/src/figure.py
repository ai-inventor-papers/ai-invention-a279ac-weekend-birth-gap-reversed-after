"""Render the weekday-change forest figure via aii-fig-gen chart_gen (JSON spec -> PDF+PNG)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from src.config import DOW_NAMES
from src.results_export import write_json

CHART_GEN = Path("/ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py")


def figure_spec(primary: dict[str, Any]) -> dict[str, Any]:
    """7 categories (Mon..Sun): primary day-level weekday percent-change point + asymmetric 95% interval."""
    pt = primary["point_analysis"]
    stats = primary["day_level"]["stats"]
    cats: list[str] = []
    vals: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for d in range(1, 8):
        cats.append(DOW_NAMES[d])
        vals.append(float(pt["weekday_rows"][str(d)]["pct_change"]))
        lows.append(float(stats["weekday"][str(d)]["ci_low_95"]))
        highs.append(float(stats["weekday"][str(d)]["ci_high_95"]))
    return {
        "type": "forest",
        "null_line": 0.0,
        "title": "2009-anchor weekday per-date birth changes, 2009 to 2014",
        "xlabel": "Percent change in births per weekday date (2009 to 2014)",
        "annotate": True,
        "fmt": ".2f",
        "sides": ["fell", "rose"],
        "error_label": "95% day-level interval (percentage points)",
        "categories": cats,
        "series": [
            {
                "label": "2009-anchor primary weekday change",
                "values": vals,
                "low": lows,
                "high": highs,
            }
        ],
    }


def make_figure(results_dir: Path, primary: dict[str, Any], *, timeout: int = 180) -> dict[str, Any]:
    """Write the figure spec under results_dir and render fig_weekday_changes_2009_2014.{pdf,png}."""
    results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    spec = figure_spec(primary)
    spec_path = results_dir / "fig_weekday_changes_2009_2014.json"
    write_json(spec_path, spec)
    out_prefix = results_dir / "fig_weekday_changes_2009_2014"
    if not CHART_GEN.exists():
        raise FileNotFoundError(f"chart_gen not found at {CHART_GEN}")
    cmd = [sys.executable, str(CHART_GEN), "--spec", str(spec_path), "--out", str(out_prefix)]
    proc = subprocess.run(cmd, cwd=str(results_dir), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"chart_gen failed rc={proc.returncode}: stdout={proc.stdout[-2000:]} stderr={proc.stderr[-2000:]}"
        )
    out_files = [str(out_prefix) + ext for ext in (".pdf", ".png") if Path(str(out_prefix) + ext).exists()]
    if not any(str(out_prefix) + ".pdf" == f for f in out_files):
        raise RuntimeError(f"chart_gen did not produce expected PDF; outputs={out_files}")
    return {
        "spec_path": str(spec_path), "spec": spec,
        "outputs": out_files, "stdout_tail": proc.stdout[-1000:], "stderr_tail": proc.stderr[-1000:],
    }
