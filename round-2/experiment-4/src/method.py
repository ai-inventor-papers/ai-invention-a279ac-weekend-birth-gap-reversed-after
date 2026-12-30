#!/usr/bin/env python3
"""Full reproduction CLI for the 2009-anchor weekday/weekend birth-gap experiment.

Run from the workspace root:

    uv run method.py                 # full B=2000 run once -> full_method_out.json + results/
    uv run method.py --mode smoke --no-figure --out scratch/smoke/full_method_out.json \
        --results-dir scratch/smoke/results  # small B=20 schema smoke, never the full output

Sequence: load/validate CDC+SSA, harmonize, build anchors and annual/overlap/holiday
descriptive rows, fit both anchor comparisons (primary 2009->2014 with diagnostics and
the comparison baseline 2010->2014), write results/, run results/independent_recheck.py
as a separate raw-CSV process, run every checks/gates/toy/holiday/placebo/audit check,
render the forest figure via aii-fig-gen, and write the exp_gen_sol_out full output.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.analyze import analyze_pair
from src.config import B, B_TOY, COMPARISON_END_YEAR, END_YEAR, SEED
from src.core import contrast_pair
from src.data_io import annual_series, harmonize, load_both_tables, overlap_calibration, year_rows
from src.examples_build import build_examples
from src.final_output import build_full_output, load_prose, write_full_output
from src.figure import CHART_GEN, figure_spec, make_figure
from src.holidays import holiday_exclusion_profile, holiday_weekday_changes
from src.checks import run_all_checks
from src.results_bundle import write_core_results
from src.results_export import write_json

WORKSPACE = Path(__file__).resolve().parent


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the 2009-anchor weekday/weekend birth-gap experiment")
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--data-dir", default=str(WORKSPACE / "data"))
    ap.add_argument("--out", default=None, help="full_method_out JSON path (default full_method_out.json)")
    ap.add_argument("--results-dir", default=None, help="raw results directory (default results/)")
    ap.add_argument("--n-draws", type=int, default=None, help="override bootstrap draws (full default B=2000; smoke default 20)")
    ap.add_argument("--prose-file", default=str(WORKSPACE / "prose_fields.json"))
    ap.add_argument("--no-figure", action="store_true", help="skip the optional forest figure (smoke uses this)")
    ap.add_argument("--recheck-script", default=str(WORKSPACE / "results" / "independent_recheck.py"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    mode = args.mode
    data_dir = Path(args.data_dir).resolve()
    if args.results_dir is None:
        results_dir = (WORKSPACE / "scratch" / "smoke" / "results") if mode == "smoke" else (WORKSPACE / "results")
    else:
        results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = (WORKSPACE / results_dir).resolve()
    if args.out is None:
        out_path = (WORKSPACE / "scratch" / "smoke" / "full_method_out.json") if mode == "smoke" else (WORKSPACE / "full_method_out.json")
    else:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = (WORKSPACE / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    n_draws = args.n_draws if args.n_draws is not None else (B_TOY if mode == "smoke" else B)
    start = time.perf_counter()
    print(f"[method] mode={mode} n_draws={n_draws} seed={SEED} data_dir={data_dir} results_dir={results_dir}", flush=True)

    # 1. Load/validate raw tables, harmonize CDC<=1999 + SSA>=2000, build descriptive rows.
    cdc, ssa = load_both_tables(data_dir)
    harm = harmonize(cdc, ssa)
    annual_rows = annual_series(harm)
    overlap = overlap_calibration(cdc, ssa)
    rows_by_year: dict[int, list[Any]] = {
        int(y): year_rows(harm, int(y)) for y in (2009, 2010, int(END_YEAR))
    }
    holiday_profiles = holiday_exclusion_profile({
        2009: rows_by_year[2009], 2010: rows_by_year[2010], 2014: rows_by_year[2014],
    })
    hc09 = holiday_weekday_changes({2009: rows_by_year[2009], 2014: rows_by_year[2014]}, 2009, 2014)
    hc10 = holiday_weekday_changes({2010: rows_by_year[2010], 2014: rows_by_year[2014]}, 2010, 2014)
    holiday_changes = {"2009_2014": hc09, "2010_2014": hc10}
    contrast = contrast_pair(rows_by_year, 2009, 2010)

    # 2. Primary 2009-anchor analysis (day-level primary + whole-block shared trimmed confirmation + diagnostics)
    primary = analyze_pair(rows_by_year, 2009, int(END_YEAR), with_diagnostics=True, n_draws=n_draws, seed=SEED)
    # 3. Side-by-side 2010-anchor comparison baseline, same formulas/thresholds/seed/B
    baseline = analyze_pair(rows_by_year, 2010, int(COMPARISON_END_YEAR), with_diagnostics=True, n_draws=n_draws, seed=SEED)

    # 4. Write all raw results files.
    core_info = write_core_results(results_dir, rows_by_year, cdc, ssa, harm, annual_rows, overlap,
                                   holiday_profiles, primary, baseline, contrast)
    print(f"[method] core results written: {len(core_info['files_written'])} files; verdict={primary['verdict']['effective_verdict']}, baseline={baseline['verdict']['effective_verdict']}", flush=True)

    # 5. Independent recheck as a separate raw-CSV process (no src imports).
    recheck_script = Path(args.recheck_script)
    if not recheck_script.is_absolute():
        recheck_script = (WORKSPACE / recheck_script).resolve()
    cmd = [sys.executable, str(recheck_script), "--data-dir", str(data_dir), "--results-dir", str(results_dir)]
    proc = subprocess.run(cmd, cwd=str(WORKSPACE), capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        print(f"[method] independent_recheck failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
        return 2
    recheck_path = results_dir / "independent_recheck.json"
    recheck = json.loads(recheck_path.read_text(encoding="utf-8"))
    print(f"[method] independent recheck: overall_max_abs_diff={recheck.get('overall_max_abs_diff')} booleans_equal={recheck.get('booleans_equal')} all_digests_match={recheck.get('all_digests_match')}", flush=True)

    # 6. Every planned check/gate/toy/holiday/placebo/determinism/audit check.
    checks_obj = run_all_checks(cdc, ssa, harm, rows_by_year, overlap, annual_rows, contrast,
                                holiday_profiles, hc09, hc10, primary, baseline, recheck)
    write_json(results_dir / "checks.json", checks_obj)
    summ = checks_obj["summary"]
    print(f"[method] checks: n={summ['n_checks']} passed={summ['n_passed']} failed={summ['n_failed']} failed_names={summ['failed_names']}", flush=True)

    # 7. Optional figure via aii-fig-gen chart_gen (PDF + PNG from a JSON spec).
    fig_info = None
    if not args.no_figure:
        fig_info = make_figure(results_dir, primary)
        print(f"[method] figure rendered: {fig_info['outputs']}", flush=True)

    # 8. Reader-facing prose from the writer's prose_fields.json, then full_method_out.
    prose_path = Path(args.prose_file)
    if not prose_path.is_absolute():
        prose_path = (WORKSPACE / prose_path).resolve()
    prose = load_prose(prose_path, mode=mode)

    fig_spec = None
    spec_path = results_dir / "fig_weekday_changes_2009_2014.json"
    if spec_path.exists():
        fig_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    else:
        fig_spec = figure_spec(primary) if mode == "full" else None

    runtime = time.perf_counter() - start
    payload = build_full_output(
        results_dir, WORKSPACE, primary, baseline, annual_rows, overlap, holiday_profiles,
        holiday_changes, contrast, checks_obj, recheck, core_info, prose,
        mode=mode, figure_spec=fig_spec, runtime_seconds=runtime,
        reproduction_command="uv run method.py",
    )
    write_full_output(out_path, payload)
    print(
        f"[method] wrote {out_path} ({out_path.stat().st_size} bytes): datasets=1 examples={len(payload['datasets'][0]['examples'])} "
        f"runtime={runtime:.1f}s full_sha256={core_info['piece_fingerprints']['2009+2014']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
