"""Pipeline invariants: harmonization, anchors, model fits, block reproduction, smoke bootstrap."""

import datetime
import unittest

import numpy as np

from birthgap import bootstrap, config as cfg, data, figure, models, report


def _provenance(cdc_rows, ssa_rows):
    """Minimal provenance dict matching data.ensure_data's fields + harmonization."""
    files = []
    for filename, rows in ((cfg.CDC_FILENAME, cdc_rows), (cfg.SSA_FILENAME, ssa_rows)):
        path = cfg.DATA_DIR / filename
        sha = data.sha256_file(path)
        files.append(
            {
                "filename": filename,
                "header": cfg.HEADER,
                "bytes": path.stat().st_size,
                "sha256": sha,
                "sha256_matches_expected": sha == cfg.EXPECTED[filename]["sha256"],
                "data_rows": len(rows),
                "mirror_used": "tests-local-file",
            }
        )
    hm = data.harmonization_info(data.harmonize(cdc_rows, ssa_rows), cdc_rows, ssa_rows)
    return {"files": files, "harmonization": hm}, hm


class PipelineInvariantsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cdc_rows = data.parse_csv(cfg.DATA_DIR / cfg.CDC_FILENAME)
        cls.ssa_rows = data.parse_csv(cfg.DATA_DIR / cfg.SSA_FILENAME)
        cls.v_cdc = data.validate_table(cls.cdc_rows, 1994, 2003, "CDC")
        cls.v_ssa = data.validate_table(cls.ssa_rows, 2000, 2014, "SSA")
        cls.H = data.harmonize(cls.cdc_rows, cls.ssa_rows)
        cls.prov, cls.harmonization = _provenance(cls.cdc_rows, cls.ssa_rows)
        cls.annual = data.annual_series(cls.H)
        cls.by_year = {int(d["year"]): d for d in cls.annual}
        cls.calibration = data.overlap_calibration(cls.cdc_rows, cls.ssa_rows)
        cls.weekday_context = data.weekday_context(cls.H)
        cls.point_fits = models.compute_point_fits(cls.annual, cls.weekday_context, cls.calibration, cls.prov)
        cls.anchors = list(cls.point_fits["anchors_check"].values())
        cls.prepared = data.prepare_bootstrap_inputs(cls.H)
        cls.block_once = data.block_once_reproduce(cls.prepared, cls.annual)
        cls.smoke_rows, cls.smoke_G = bootstrap.run_day_bootstrap(cls.prepared, 50, cfg.SEED)
        cls.smoke_summary = bootstrap.summarize_draws(cls.smoke_rows, cfg.YEARS, "day", cls.smoke_G, seed=cfg.SEED)

    # ---------------- data / harmonization ----------------
    def test_data_table_validation_and_harmonization(self):
        self.assertEqual(self.v_cdc["rows"], 3652)
        self.assertEqual(self.v_ssa["rows"], 5479)
        self.assertEqual(self.v_cdc["expected_calendar_dates"], 3652)
        self.assertEqual(self.v_ssa["expected_calendar_dates"], 5479)
        self.assertEqual(self.v_cdc["calendar_mismatches"], 0)
        self.assertEqual(self.v_ssa["calendar_mismatches"], 0)
        self.assertEqual(self.v_cdc["duplicate_dates"], 0)
        self.assertEqual(self.v_ssa["duplicate_dates"], 0)
        self.assertEqual(self.v_cdc["missing_calendar_dates"], 0)
        self.assertEqual(self.v_ssa["missing_calendar_dates"], 0)
        self.assertEqual(self.v_cdc["negative_births"], 0)
        self.assertEqual(self.v_ssa["negative_births"], 0)
        hm = self.harmonization
        self.assertEqual(hm["rows"], 7670)
        self.assertEqual(hm["expected_calendar_dates"], 7670)
        self.assertEqual(hm["cdc_part_rows_1994_1999"], 2191)
        self.assertEqual(hm["ssa_part_rows_2000_2014"], 5479)
        self.assertEqual(hm["overlap_rows_2000_2003"], 1461)
        self.assertEqual(hm["years"], 21)
        self.assertEqual(hm["calendar_mismatches_primary"], 0)
        self.assertEqual(hm["calendar_mismatches_column"], 0)
        self.assertFalse(hm["fallback_active"])
        self.assertEqual(hm["duplicate_dates"], 0)
        self.assertEqual(hm["missing_calendar_dates"], 0)
        self.assertEqual(hm["first_date"], "1994-01-01")
        self.assertEqual(hm["last_date"], "2014-12-31")
        self.assertEqual(hm["invalid_date_count"], 0)
        self.assertEqual(len(self.H), 7670)

    # ---------------- annual anchors / calibration ----------------
    def test_annual_anchors_and_sd_discrepancy(self):
        a94 = self.by_year[1994]
        self.assertEqual(a94["n_weekday"], 260)
        self.assertEqual(a94["n_weekend"], 105)
        self.assertAlmostEqual(a94["W"], 11728.0115, delta=1.0)
        self.assertAlmostEqual(a94["E"], 8604.6095, delta=1.0)
        self.assertAlmostEqual(a94["G"], 26.631983, delta=0.02)
        self.assertAlmostEqual(a94["sd_weekday"], 725.844, delta=0.5)
        self.assertAlmostEqual(a94["sd_weekend"], 496.336, delta=0.5)
        self.assertEqual(a94["n_dates"], 365)

        a09 = self.by_year[2009]
        self.assertAlmostEqual(a09["G"], 38.877026, delta=0.02)
        self.assertEqual(a09["n_dates"], 365)

        a10 = self.by_year[2010]
        self.assertEqual(a10["n_dates"], 365)
        self.assertEqual(a10["n_weekday"], 261)
        self.assertEqual(a10["n_weekend"], 104)
        self.assertAlmostEqual(a10["W"], 12496.6973, delta=1.0)
        self.assertAlmostEqual(a10["E"], 7637.8558, delta=1.0)
        self.assertAlmostEqual(a10["G"], 38.881005, delta=0.02)
        self.assertAlmostEqual(a10["total_births"], 4055975, delta=500)
        # ddof=1 primary (plan formula) - differs from plan-quoted refs, reported not fixed
        self.assertAlmostEqual(a10["sd_weekday"], 969.964, delta=0.01)
        self.assertAlmostEqual(a10["sd_weekend"], 588.884, delta=0.01)
        self.assertAlmostEqual(a10["se_diff"], 83.302, delta=0.01)
        # ddof=0 population columns match the plan-quoted 968.1/586.0/83.0
        self.assertAlmostEqual(a10["sd_weekday_pop"], 968.1045, delta=0.01)
        self.assertAlmostEqual(a10["sd_weekend_pop"], 586.0457, delta=0.01)
        self.assertAlmostEqual(a10["se_diff_pop"], 83.0259, delta=0.01)
        self.assertAlmostEqual(a10["sd_weekday_pop"], 968.1, delta=0.5)
        self.assertAlmostEqual(a10["sd_weekend_pop"], 586.0, delta=0.5)
        self.assertAlmostEqual(a10["se_diff_pop"], 83.0, delta=0.5)
        # sanity of SE identity sqrt(sdw^2/nw + sde^2/ne)
        se_calc = (a10["sd_weekday"] ** 2 / a10["n_weekday"] + a10["sd_weekend"] ** 2 / a10["n_weekend"]) ** 0.5
        self.assertAlmostEqual(a10["se_diff"], se_calc, delta=1e-9)
        self.assertEqual(a10["sd_weekday_pop"], a10["sd_weekday"] * ((a10["n_weekday"] - 1) / a10["n_weekday"]) ** 0.5)

        a14 = self.by_year[2014]
        self.assertEqual(a14["n_weekday"], 261)
        self.assertEqual(a14["n_weekend"], 104)
        self.assertAlmostEqual(a14["W"], 12226.1149, delta=1.0)
        self.assertAlmostEqual(a14["E"], 7879.9615, delta=1.0)
        self.assertAlmostEqual(a14["G"], 35.548115, delta=0.02)
        self.assertAlmostEqual(a14["total_births"], 4010532, delta=500)
        self.assertEqual(a14["n_dates"], 365)
        self.assertEqual(sum(d["n_dates"] for d in self.annual), 7670)

    def test_calibration_overlap_abs_diff(self):
        got = [float(r["abs_diff"]) for r in self.calibration]
        expected = [0.160984, 0.208417, 0.279989, 0.273964]
        self.assertEqual([int(r["year"]) for r in self.calibration], [2000, 2001, 2002, 2003])
        self.assertEqual(len(got), 4)
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, delta=0.001 + 1e-9)
            self.assertGreaterEqual(g, 0.16)
            self.assertLessEqual(g, 0.28)
        # exact recomputed values as observed in exploration (tighter internal check)
        for g, e in zip(got, [0.1609840305, 0.2084167502, 0.2799887771, 0.2739636906]):
            self.assertAlmostEqual(g, e, delta=1e-9)

    def test_weekday_context_2010_2014_pct_change(self):
        wc = self.weekday_context
        self.assertAlmostEqual(wc["weekend_mean"]["mean_2010"], 7637.8558, delta=1.0)
        self.assertAlmostEqual(wc["weekend_mean"]["mean_2014"], 7879.9615, delta=1.0)
        self.assertAlmostEqual(wc["weekend_mean"]["pct_change"], 3.1698, delta=0.05)
        self.assertAlmostEqual(wc["totals"]["total_2010"], 4055975, delta=500)
        self.assertAlmostEqual(wc["totals"]["total_2014"], 4010532, delta=500)
        self.assertAlmostEqual(wc["totals"]["pct_change"], -1.1204, delta=0.05)
        ref = {1: 0.44, 2: -2.37, 3: -4.69, 4: -3.85, 5: -0.10, 6: 3.36, 7: 2.96}
        for dow, val in ref.items():
            got = wc["per_weekday_2010_2014"][str(dow)]["pct_change"]
            self.assertAlmostEqual(got, val, delta=0.05)
        self.assertIn("not evaluated", wc["weekday_clause_note"].lower())

    # ---------------- model fits / anchors ----------------
    def test_point_fits_exact_values(self):
        pf = self.point_fits
        st = pf["straight_line"]
        self.assertAlmostEqual(st["intercept_u_pp"], 33.37260253, delta=2e-5)
        self.assertAlmostEqual(st["slope_pp_per_year"], 0.59417033, delta=5e-6)
        self.assertAlmostEqual(st["SSE"], 82.71106877, delta=2e-5)
        self.assertAlmostEqual(st["R2"], 0.76671577, delta=2e-5)
        self.assertEqual(st["k"], 2)

        qd = pf["quadratic"]
        self.assertEqual(qd["k"], 3)
        self.assertAlmostEqual(qd["intercept_u_pp"], 35.249796, delta=1e-5)
        self.assertAlmostEqual(qd["linear_b"], 0.75779978, delta=1e-7)
        self.assertAlmostEqual(qd["quadratic_q"], -0.05454315, delta=1e-7)
        self.assertEqual(qd["concave"], True)
        self.assertAlmostEqual(qd["vertex_year"], 2009.44679133, delta=1e-5)
        # explicit formula a + b*u_v + q*u_v^2 with u_v = vertex - 2002.5
        self.assertAlmostEqual(qd["fitted_at_vertex_pp"], 37.88193449, delta=1e-5)
        self.assertAlmostEqual(qd["SSE"], 15.97488637, delta=1e-5)
        self.assertAlmostEqual(qd["R2"], 0.95494328, delta=1e-5)

        bd = pf["broken_line"]
        self.assertEqual(bd["best_c"], 2007)
        self.assertEqual(bd["tied_c"], [2007])
        self.assertEqual(bd["k"], 4)
        self.assertAlmostEqual(bd["level_at_break_pp"], 39.19963472, delta=2e-5)
        self.assertAlmostEqual(bd["slope_before_pp_per_year"], 1.00998559, delta=5e-6)
        self.assertAlmostEqual(bd["slope_after_pp_per_year"], -0.41937936, delta=5e-6)
        self.assertAlmostEqual(bd["SSE"], 6.08922171, delta=2e-5)
        c_by_c = {int(r["c"]): r for r in bd["candidate_fits"]}
        self.assertAlmostEqual(c_by_c[2008]["SSE"], 6.40850951, delta=1e-5)
        self.assertAlmostEqual(c_by_c[2006]["SSE"], 7.19551405, delta=1e-5)
        self.assertAlmostEqual(c_by_c[2009]["SSE"], 7.81237078, delta=1e-5)
        self.assertLess(c_by_c[2007]["SSE"], c_by_c[2008]["SSE"])
        self.assertEqual(len(bd["candidate_fits"]), 18)
        self.assertEqual(len(bd["skipped_c"]), 0)

        post = pf["post_2010_slope"]
        self.assertEqual(post["n"], 5)
        self.assertEqual(post["k"], 2)
        self.assertAlmostEqual(post["slope_pp_per_year"], -0.8668110176, delta=1e-6)
        self.assertAlmostEqual(post["SSE"], 0.0927583947, delta=1e-6)
        self.assertAlmostEqual(post["intercept_at_2012_pp"], 37.26433634, delta=1e-5)

        ed = pf["endpoint_differences"]
        expected_ed = {
            "d_1994_to_2009": 12.245043280052,
            "d_1994_to_2010": 12.249022526883,
            "d_2009_to_2010": 0.003979246830,
            "d_2009_to_2014": -3.328911036190,
            "d_2010_to_2014": -3.332890283020,
            "d_1994_to_2014": 8.916132243863,
            "fall_2010_to_2014_pp": 3.332890283020,
        }
        for k, val in expected_ed.items():
            self.assertAlmostEqual(ed[k], val, delta=1e-9)
        self.assertAlmostEqual(ed["d_2010_to_2014"], self.by_year[2014]["G"] - self.by_year[2010]["G"], delta=1e-12)
        self.assertAlmostEqual(ed["fall_2010_to_2014_pp"], self.by_year[2010]["G"] - self.by_year[2014]["G"], delta=1e-12)

        q = pf["point_quantities_for_verdict"]
        self.assertAlmostEqual(q["g2009"], 38.877026, delta=1e-6)
        self.assertAlmostEqual(q["g2010"], 38.881005, delta=1e-6)
        self.assertAlmostEqual(q["g2014"], 35.548115, delta=1e-6)
        self.assertAlmostEqual(q["g1994"], 26.631983, delta=1e-6)
        self.assertAlmostEqual(q["Fp"], 3.3328902830, delta=1e-9)
        self.assertAlmostEqual(q["b2_point"], -0.41937936, delta=1e-7)
        self.assertEqual(pf["peak_point"]["point_peak_year"], 2010)
        self.assertAlmostEqual(q["peak_point_window_max"], 38.881005, delta=1e-6)

    def test_anchor_checks_all_non_discrepancy_pass(self):
        anchors = self.anchors
        self.assertGreater(len(anchors), 60)
        non_disc = [a for a in anchors if a["status"] != "discrepancy"]
        failed_non_disc = [a["name"] for a in non_disc if not a["pass"]]
        self.assertEqual(failed_non_disc, [])
        disc = [a for a in anchors if a["status"] == "discrepancy"]
        names = {a["name"] for a in disc}
        acceptable = {
            "anchor_2010_sd_weekday_plan_quoted_ref_vs_ddof1_primary",
            "anchor_2010_sd_weekend_plan_quoted_ref_vs_ddof1_primary",
            "anchor_2010_se_diff_plan_quoted_ref_vs_ddof1_primary",
        }
        self.assertEqual(names, acceptable)
        # SD ddof0 comparison anchors pass and match quoted refs
        for n in (
            "anchor_2010_sd_weekday_plan_quoted_ref_vs_ddof0_pop",
            "anchor_2010_sd_weekend_plan_quoted_ref_vs_ddof0_pop",
            "anchor_2010_se_diff_plan_quoted_ref_vs_ddof0_pop",
            "anchor_2010_sd_weekday_ddof1",
            "anchor_2010_sd_weekend_ddof1",
            "anchor_2010_se_diff_ddof1",
        ):
            self.assertTrue(self.point_fits["anchors_check"][n]["pass"], n)
        # quadratic values follow the explicit formulas (R2 and fitted-at-vertex)
        self.assertAlmostEqual(self.point_fits["quadratic"]["R2"], 0.9549432849, delta=1e-9)
        self.assertAlmostEqual(self.point_fits["quadratic"]["fitted_at_vertex_pp"], 37.8819344857, delta=1e-9)

    # ---------------- block bootstrap reproduction / structure ----------------
    def test_block_once_reproduction_and_structure(self):
        bo = self.block_once
        b7 = bo["block7"]
        alt = bo["block_alt"]
        # all 53 blocks concatenated once per year reproduces point annual G exactly
        self.assertTrue(b7["pass"])
        self.assertLessEqual(b7["max_abs_diff"], 1e-9)
        self.assertEqual(set(int(v) for v in bo["block7"]["blocks_per_year"].values()), {53})
        self.assertEqual(set(int(v) for v in bo["block7"]["full_blocks_per_year"].values()), {52})
        self.assertEqual(bo["blocks_per_year"], 53)
        self.assertEqual(bo["full_blocks_per_year"], 52)
        for y in cfg.YEARS:
            self.assertIn(int(bo["partial_block_days_per_year"][str(y)]), (1, 2))
        # structure assertions: full blocks dow 1..7 once; partial dow values valid
        for y in cfg.YEARS:
            py = self.prepared["block7"]["blocks"][y]
            self.assertEqual(len(py), 53)
            for blk in py[:52]:
                self.assertEqual(sorted(int(d) for d in blk["dow"]), list(range(1, 8)))
            self.assertTrue(len(py[52]["dow"]) in (1, 2))
        # block_alt covers complete Mon-Sun weeks only; covered-series reproduction exact
        self.assertTrue(alt["pass_alt_covered_series"])
        self.assertLessEqual(alt["max_abs_diff_vs_alt_covered_series"], 1e-9)
        self.assertGreaterEqual(alt["min_weeks"], 51)
        self.assertLessEqual(alt["max_weeks"], 52)
        self.assertGreaterEqual(alt["max_dropped_days"], 1)
        self.assertLessEqual(alt["max_dropped_days"], 9)
        # full-year comparison is informational and nonzero because edge days are dropped by design
        self.assertGreater(alt["max_abs_diff_vs_full_year_annual_g_informational"], 0.0)
        self.assertLess(alt["max_abs_diff_vs_full_year_annual_g_informational"], 0.2)
        # alt structure: weeks start first Monday, dow coverage 1..7 once, 5 weekdays + 2 weekends
        for y in cfg.YEARS:
            st = self.prepared["block_alt"]["structure"][y]
            self.assertEqual(len(self.prepared["block_alt"]["blocks"][y]), int(st["weeks"]))
            self.assertIn(st["weeks"], (51, 52))
            for blk in self.prepared["block_alt"]["blocks"][y]:
                self.assertEqual(sorted(int(d) for d in blk["dow"]), list(range(1, 8)))
            # first day is Monday; rows consecutive calendar days wholly inside the year
            self.assertEqual(datetime.date.fromisoformat(st["first_monday_date"]).isoweekday(), 1)
            year_dates = [
                f"{r['year']:04d}-{r['month']:02d}-{r['date_of_month']:02d}"
                for r in self.H if r["year"] == y
            ]
            self.assertIn(st["first_monday_date"], year_dates)

    # ---------------- smoke day bootstrap B=50 ----------------
    def test_smoke_day_bootstrap_invariants(self):
        rows = self.smoke_rows
        s = self.smoke_summary
        self.assertEqual(len(rows), 50)
        # row fields all present in DRAW_COLUMNS (draw added by run function)
        for col in cfg.DRAW_COLUMNS:
            self.assertIn(col, rows[0])
        self.assertEqual(rows[0]["draw"], 0)
        self.assertEqual(rows[49]["draw"], 49)
        for r in rows:
            self.assertEqual(r["g2010"], r["harmonic_2010"])
            self.assertEqual(r["g2014"], r["harmonic_2014"])
            if r["harmonic_2010"] == r["harmonic_2010"] and r["harmonic_2014"] == r["harmonic_2014"]:
                # fall = g2010 - g2014 unless non-finite
                self.assertAlmostEqual(r["fall"], r["g2010"] - r["g2014"], delta=1e-9)
            expected_concave = 1 if (np.isfinite(r["q_c"]) and float(r["q_c"]) < 0.0) else 0
            self.assertEqual(int(r["concave"]), expected_concave)
        # fractional tie mass sums
        self.assertAlmostEqual(s["peak_mass_sum"], 1.0, delta=1e-12)
        self.assertAlmostEqual(s["breakpoint_frequency_mass_sum"], 1.0, delta=1e-12)
        self.assertAlmostEqual(sum(s["p_peak_by_year"].values()), 1.0, delta=1e-12)
        self.assertAlmostEqual(sum(s["breakpoint_frequency"].values()), 1.0, delta=1e-12)
        self.assertAlmostEqual(
            s["p_peak_2009_2010"], s["p_peak_2009"] + s["p_peak_2010"], delta=1e-12
        )
        self.assertGreaterEqual(s["p_peak_2009_2010"], 0.5)
        self.assertTrue(0.0 <= s["concave_fraction"] <= 1.0)
        self.assertGreaterEqual(s["p_b2_negative"], 0.5)
        # nan_counts: all 14 tracked fields documented; only vertex_year may be non-finite (convex draws)
        for f in bootstrap.NAN_TRACKED_FIELDS:
            self.assertIn(f, s["nan_counts"])
        for f, cnt in s["nan_counts"].items():
            if f == "vertex_year":
                self.assertEqual(cnt, int(s["convex_draws"]))
                self.assertEqual(cnt, 50 - int(s["concave_draws"]))
            else:
                self.assertEqual(cnt, 0, f"unexpected non-finite {f}: {cnt}")
        # per-year G CI structure
        self.assertEqual(len(s["per_year_g_ci"]), 21)
        for y in cfg.YEARS:
            d = s["per_year_g_ci"][str(y)]
            self.assertLessEqual(d["ci_2.5"], d["ci_97.5"])
            if d["median"] is not None:
                self.assertTrue(np.isfinite(d["median"]))
        self.assertEqual(s["metadata"]["scheme"], "day")
        self.assertEqual(s["metadata"]["B"], 50)
        self.assertEqual(s["metadata"]["seed"], cfg.SEED)
        self.assertEqual(s["metadata"]["numpy_version"], np.__version__)
        self.assertEqual(s["metadata"]["rng_order"], bootstrap.RNG_ORDER_DAY)

    def test_peak_tie_fractional_mass_and_smallest_tie(self):
        # Real annual G vector with 2010 (index 16) set exactly equal to 2009 (index 15): a 2-way peak tie.
        g = [float(d["G"]) for d in self.annual]
        self.assertEqual(2010, cfg.YEARS[16])
        self.assertEqual(2009, cfg.YEARS[15])
        g[16] = g[15]
        row = bootstrap.fit_draw(g)
        self.assertEqual(row["peak_ties"], 2)
        self.assertEqual(row["peak_tie_years"], "2009;2010")
        self.assertEqual(row["peak_year"], 2009)  # smallest tied year recorded
        summary = bootstrap.summarize_draws([row], cfg.YEARS, "day", g_matrix=None, seed=cfg.SEED)
        self.assertAlmostEqual(summary["p_peak_by_year"]["2009"], 0.5, delta=1e-12)
        self.assertAlmostEqual(summary["p_peak_by_year"]["2010"], 0.5, delta=1e-12)
        self.assertAlmostEqual(summary["p_peak_by_year"]["2014"], 0.0, delta=1e-12)
        self.assertAlmostEqual(summary["p_peak_2009_2010"], 1.0, delta=1e-12)
        self.assertAlmostEqual(summary["peak_mass_sum"], 1.0, delta=1e-12)
        self.assertEqual(summary["tie_draws"]["peak_tie_draws"], 1)
        # g_matrix None: per-year CIs absent (None); summary remains JSON-safe dict
        self.assertIsNone(summary["per_year_g_ci"])
        self.assertFalse(summary["metadata"]["g_matrix_provided"])

    def test_day_bootstrap_same_seed_determinism_B50(self):
        rows2, G2 = bootstrap.run_day_bootstrap(self.prepared, 50, cfg.SEED)
        summary2 = bootstrap.summarize_draws(rows2, cfg.YEARS, "day", G2, seed=cfg.SEED)
        self.assertEqual(data.canonical_json({"day": summary2}), data.canonical_json({"day": self.smoke_summary}))
        self.assertEqual(rows2[49]["draw"], 49)
        np.testing.assert_allclose(np.asarray(G2), np.asarray(self.smoke_G), rtol=0, atol=0)

    # ---------------- figure spec / auto texts (pure functions) ----------------
    def test_figure_spec_and_auto_texts_pure(self):
        spec = figure.gap_series_spec(self.annual, self.point_fits, self.smoke_summary)
        self.assertEqual(spec["type"], "line")
        self.assertIn("1994-2014", spec["title"])
        self.assertEqual(spec["series"][0]["label"], "Observed gap G")
        self.assertEqual(len(spec["series"]), 5)
        self.assertEqual(len(spec["series"][0]["values"]), 21)
        self.assertEqual(len(spec["series"][1]["values"]), 21)
        self.assertEqual(len(spec["series"][2]["values"]), 21)
        self.assertEqual(len(spec["series"][3]["values"]), 21)
        self.assertEqual(len(spec["series"][4]["values"]), 21)
        self.assertIn("Shaded band", spec["error_label"])
        # points at endpoints match observed G and line models
        self.assertAlmostEqual(spec["series"][0]["values"][0], self.by_year[1994]["G"], delta=1e-9)
        self.assertAlmostEqual(spec["series"][0]["values"][20], self.by_year[2014]["G"], delta=1e-9)
        # JSON-safe with strict allow_nan=False
        import json

        text = json.dumps(data.json_safe(spec), allow_nan=False, sort_keys=True)
        self.assertGreater(len(text), 100)

        boot_obj = {
            "schemes": {"day": self.smoke_summary, "block": self.smoke_summary, "block_alt": self.smoke_summary},
            "draws": 50,
            "seed": cfg.SEED,
        }
        verdict_doc = {
            "verdict": "cannot_tell",
            "verdict_day_level": "cannot_tell",
            "verdict_block_level": "cannot_tell",
            "verdict_block_alt_level": "cannot_tell",
        }
        texts = report.resolve_texts(
            self.point_fits, boot_obj, verdict_doc,
            path=cfg.DOCS_DIR / "absent_for_auto_fallback_test.json",
        )
        self.assertTrue(texts["summary"].strip())
        self.assertTrue(texts["answer"].strip())
        self.assertIn("verdict=cannot_tell", texts["summary"])
        self.assertIn("Weekday-specific clause not evaluated", texts["answer"])
        self.assertIsInstance(texts["report_preface"], str)
        self.assertIsInstance(texts["report_notes"], str)
        self.assertEqual(
            set(texts),
            {
                "summary", "answer", "report_title", "dataset_name",
                "report_preface", "report_notes",
                "figure_title", "figure_xlabel", "figure_ylabel", "figure_error_label",
                "observed_label", "bootstrap_label", "straight_label",
                "quadratic_label", "broken_label", "text_source",
            },
        )


if __name__ == "__main__":
    unittest.main()
