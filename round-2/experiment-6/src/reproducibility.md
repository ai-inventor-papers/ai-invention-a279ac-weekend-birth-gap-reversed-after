# Reproducing the weekday-specific-fall artifact

## Getting the artifact

The workspace is published as one folder of a public GitHub repository. Clone the repository and change into the artifact folder that contains this file, `method.py`, `data/`, and `results/`:

```bash
git clone <published-repository-url>
cd <folder-containing-this-artifact>
```

`method.py` anchors the workspace on `Path(__file__)`, so every path used by the code is relative to that folder. The two raw tables and all outputs needed for this artifact are shipped in the folder; no download is required for the normal run.

## System and environment

The run used an Ubuntu/Debian x86-64 Linux container with a CPU-only allocation of 2 vCPUs and 16 GB RAM; no GPU was present and no VRAM was used. Python was 3.12.14 and the `uv` launcher was 0.6.14. No apt packages were installed in this run; the base system already had a POSIX shell, `bash`, `coreutils` (including `sha256sum`), and `python3`. On a fresh Ubuntu machine, ensure a Python 3.12 interpreter; if needed, the standard apt packages are `python3.12`, `python3.12-venv`, and `curl` (only for the optional raw-table re-fetch). The script sets BLAS threads to 2 before importing numpy, uses `MPLBACKEND=Agg` for the optional chart, and caps the process at 3600 seconds CPU time and 4 GB virtual memory under the 16 GB cgroup limit.

Environment variables and keys: the optional chart uses `AII_FIG_SKILL_DIR` (by name only; point it at a local `aii-fig-gen/charts` folder). No API keys, model downloads, or LLM calls were used; the analysis is CPU-only numpy/pandas computation.

Create the environment and install the exact versions recorded in `pyproject.toml` and `uv.lock` (the versions below are those actually installed and frozen):

```bash
uv venv .venv --python=3.12
uv pip install --python .venv/bin/python \
  contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 \
  loguru==0.8.0 matplotlib==3.11.2 numpy==2.6.0 packaging==26.4 \
  pandas==2.3.3 pillow==13.0.0 pyparsing==3.3.4 python-dateutil==4.0.0 \
  pytz==2026.6 tzdata==2026.6
uv lock
```

The initial run installed the direct packages with `uv pip install --python .venv/bin/python numpy pandas matplotlib loguru`, which resolved to exactly those frozen versions; the pinned command above was then run to audit the 14 installed packages. Python 3.12.14 was used (`requires-python = ">=3.12,<3.13"`).

## Data

No data download occurred on the final run. `data/US_births_1994-2003_CDC_NCHS.csv` (3,652 data rows, 64,494 bytes, SHA-256 `2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011`) and `data/US_births_2000-2014_SSA.csv` (5,479 data rows, 96,748 bytes, SHA-256 `67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910`) were present as byte-identical staged copies and were verified on every run. Verify them with:

```bash
sha256sum data/US_births_1994-2003_CDC_NCHS.csv data/US_births_2000-2014_SSA.csv
```

The canonical source names and URLs are recorded in `results/data_provenance.json`; the CDC/NCHS table is the FiveThirtyEight `US_births_1994-2003_CDC_NCHS.csv` file and the SSA table is `US_births_2000-2014_SSA.csv`. If either table is absent from a fresh checkout, the method's fallback downloads the canonical raw FiveThirtyEight URL first, then the jsDelivr mirror, and checks the same byte count and hash; the raw tables themselves are small and are kept in the repository, so restoring them from a delete is not needed. The harmonised analysis series is CDC 1994-1999 plus SSA 2000-2014, 7,670 dates; the CDC-SSA overlap 2000-2003 has 1,461 dates and is calibration only.

## Commands run, in order

The seeds and settings are fixed: primary seed 12345, `B=2000`, bootstrap percentiles 2.5 and 97.5 (linear interpolation), SE `ddof=1`, toy bootstrap `B=20`; placebo seeds 101, 202, 303, 404, 505 with `B=2000`; alternative seed 12346 with `B=2000`; smoke `B=20` seed 12345. The optional figure needs `AII_FIG_SKILL_DIR` set to the local aii-fig-gen charts folder; without it the PNG/PDF are skipped while the spec JSON remains.

From the artifact folder:

```bash
# 1. Smoke test: B=20, seed 12345, toy B=20; writes only smoke/ (test-only evidence)
uv run method.py --smoke

# 2. Full protocol analysis without writing the payload file: B=2000, seed 12345
uv run method.py --skip-payload

# 3. Final full protocol run: B=2000, seed 12345; reads results/reader_text.json,
#    writes results/ and the single payload full_method_out.json
uv run method.py

# 4. Regenerate the three-example mini and truncated preview payloads beside the full one
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input full_method_out.json

# 5. Validate the payload against the exp_gen_sol_out schema
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py \
  --format exp_gen_sol_out --file full_method_out.json
```

Actual timings from the final verification session on the CPU-only 2-vCPU container after the wording correction: smoke `--smoke` `8.67 s` (run complete `8.67 s`, recorded smoke payload runtime `8.64 s`); final equivalent smoke `--out-root smoke --B 20` `8.51 s` (run complete `8.51 s`, recorded smoke payload runtime `8.44 s`, wall-clock `10 s`); full without payload `9.16 s` (wall-clock `10 s`); final full with payload `10.58 s` (run complete `10.58 s`, recorded full payload runtime `10.56 s`, wall-clock `11 s`). The optional chart render is included in those run times (about 5 seconds when `AII_FIG_SKILL_DIR` is set). The smoke output shipped here is from the last equivalent smoke run; the root results and payload are from the last full run.

Optional slide-card figure (new figure for the run-card slide, not the paper figure):

```bash
.venv/bin/python /ai-inventor/.claude/skills/aii-fig-gen/charts/scripts/chart_gen.py \
  --card --spec card/figure_spec.json --out card/figure
```

The independent audit script is invoked by the pipeline as a separate process with `--root <artifact folder> --data-dir data`; to run it manually from the artifact folder:

```bash
.venv/bin/python results/independent_recheck.py --root . --data-dir data
```

It writes `results/independent_recheck.json`; the final run reports all 173 comparisons passing with maximum absolute difference `4.44e-16`.

## What the reader should get

The final payload `full_method_out.json` has top-level `metadata` and `datasets`; `metadata.results` holds all structured evidence, 34 worked examples are in `datasets`, and reader-facing prose comes from `results/reader_text.json`. The verdict is `weekday_specific_fall`: the contrast D = combined Tuesday–Thursday percent change minus combined Monday-and-Friday percent change from the 2009 base is `-3.28` percentage points; the day-level 95% interval is `-5.94` to `-0.68`, the seven-day-block interval is `-5.37` to `-1.48`; both upper endpoints are below zero and D is at most the pre-registered `-1.0` point. Combined Tuesday–Thursday change is `-6.57%`, Monday-and-Friday `-3.29%`; the weekday–weekend gap is `38.88%` in 2009 and `35.55%` in 2014, a change of `-3.33` points. The uniform proportional-decline baseline predicts D zero, excess zero and unchanged gap (`38.88%`); the observed contrast and gap change depart from it. Five shuffled-birth placebo trials produced no weekday-specific verdict, with four matching the both-strata-zero pattern and one recorded anomaly (seed 202: day interval contains zero, block interval slightly above zero, strata disagree); the aggregate flags are `all_five_both_zero=false`, `inconclusive=true`. The alternative-seed sensitivity run leaves the verdict unchanged.

Key structured outputs:

- `results/D_summary.json`, `results/D_summary.csv`: contrast point, both strata summaries, verdict inputs.
- `results/bootstrap_summary.json`, `results/bootstrap_draws.npz`: 2,000-draw summaries (55 arrays) for both strata and placebo trials.
- `results/verdict.json`: literal rule text and clause flags.
- `results/year_means_2009_2014.csv`, `results/weekday_changes_2009_2014.csv`, `results/group_changes_2009_2014.csv`: per-weekday means, percent changes, excess values, and group changes.
- `results/placebo_trials.csv`, `results/placebo_trials.json`: all five trials and aggregate flags.
- `results/uniform_baseline.csv`, `results/uniform_baseline.json`: predicted versus observed values.
- `results/annual_gap_series_1994_2014.csv`: 21-row long-run context (1994 gap 26.63%, 2009 38.88%, 2010 38.88%, 2014 35.55%, net 1994-2014 change `+8.92` points); no long-run verdict.
- `results/trimmed_window_diagnostics.csv`, `results/trimmed_window_diagnostics.json`: Dec 31 drop diagnostic shifts (contrast `0.053`, weekday excess `0.159`, weekday percent change `0.178` points).
- `results/identity_checks.json`: naive birth-share residuals (`-0.001356` and `+0.061838` points) from the Wednesday/Thursday date-count swap and corrected exact identity.
- `results/reproducibility_rerun.json`: same-seed rerun identical across 34 arrays, max difference zero.
- `results/alt_seed_sensitivity.json`: seed 12346 verdict unchanged; day interval `-5.91` to `-0.79`, block `-5.43` to `-1.29`.
- `results/reference_checks.csv`, `results/reporting_values.json`, `results/checks.json`, `results/checks.csv`: reference anchors, rounded display values, and 193 check records (185 PASS, 8 WARN, 0 FAIL, 0 SKIP).
- `results/figure_spec.json`, `results/figure_plotted_values.json`, `results/figure_interval_diagnostics.json`, `results/weekday_excess_and_D.png`, `results/weekday_excess_and_D.pdf`: paper forest figure spec, 16 plotted rows, and rendered PNG/PDF.
- `card/figure_spec.json`, `card/figure.png`, `card/figure.pdf`: slide-card forest figure.
- `mini_method_out.json` and `preview_method_out.json`: three-example mini and string-truncated preview payloads; `smoke/full_method_out.json` is test-only B=20 evidence and is not protocol evidence.

The eight WARN records are the two naive identity residuals, three trimmed-window threshold shifts, one placebo-trial near-zero anomaly (seed 202), and two aggregate placebo flags (`all_five_both_zero=false`, `inconclusive=true`); no hard check failed. The smoke run (B=20) has 194 records (185 PASS, 9 WARN, 0 FAIL, 0 SKIP) and is kept separate in `smoke/`; it never replaces the full protocol result.

The full payload and both mini/preview payloads validate against `exp_gen_sol_out` (34 examples in the full payload, 3 in the mini and preview); the full payload is about 231 KB, well below the 100 MB output-file limit; no split files are needed.
