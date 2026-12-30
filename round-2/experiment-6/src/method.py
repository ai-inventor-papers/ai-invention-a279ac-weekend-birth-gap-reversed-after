#!/usr/bin/env python3
"""Entry point for the weekday-specific-vs-uniform weekday birth fall piece.

Runs src/run_weekday_specific.py main(); full run writes results/* and
full_method_out.json in this workspace (B=2000, seed=12345). Smoke/test run:

    uv run method.py --smoke            # writes only smoke/ (B=20)
    uv run method.py --out-root smoke --B 20

Optional figure rendering uses AII_FIG_SKILL_DIR pointing at the aii-fig-gen
charts folder (scripts/chart_gen.py); if unset the PNG/PDF are skipped and the
spec remains in results/figure_spec.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKDIR = Path(__file__).resolve().parent
SRC_DIR = WORKDIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_weekday_specific import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
