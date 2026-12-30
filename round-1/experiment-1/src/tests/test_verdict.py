"""Verdict-rule unit tests: synthetic cases, boundary flags, scheme combination."""

import unittest

from birthgap import verdict as v


class VerdictRuleTests(unittest.TestCase):
    def test_all_synthetic_cases_pass(self):
        res = v.run_synthetic_verdict_tests()
        self.assertEqual(res["total"], len(v.synthetic_cases()))
        self.assertEqual(res["passed"], res["total"])
        self.assertEqual(res["failed"], [])
        for d in res["details"]:
            self.assertEqual(d["expected"], d["got"])

    def test_base_case_flags_all_support_no_contradiction(self):
        case = v.synthetic_cases()[0]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertEqual(out["verdict"], "reversal_supported")
        self.assertTrue(out["all_support_flags"])
        self.assertFalse(out["any_contradiction_flag"])
        self.assertEqual(set(out["flags"]), set(v.FLAG_LETTERS + v.CONTRADICTION_LETTERS))
        for k in v.FLAG_LETTERS:
            self.assertTrue(out["flags"][k])
        for k in v.CONTRADICTION_LETTERS:
            self.assertFalse(out["flags"][k])
        self.assertAlmostEqual(out["Fp"], 38.881005 - 35.548115, places=12)
        self.assertAlmostEqual(out["p_peak"], 0.716, places=12)

    def test_boundary_contradiction_flags(self):
        # X1: g2014 == max(g2009,g2010)
        case = v.synthetic_cases()[1]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertTrue(out["flags"]["X1"])
        self.assertEqual(out["verdict"], "contradicted")
        # X3: b2_point == 0.0
        case = v.synthetic_cases()[2]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertTrue(out["flags"]["X3"])
        self.assertFalse(out["flags"]["E"])
        self.assertEqual(out["verdict"], "contradicted")
        # X4: fall_hi == 0.0
        case = v.synthetic_cases()[3]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertTrue(out["flags"]["X4"])
        self.assertFalse(out["flags"]["D"])
        # X2: slope_lo == 0.0
        case = v.synthetic_cases()[4]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertTrue(out["flags"]["X2"])
        self.assertFalse(out["flags"]["C"])


class CombineSchemesTests(unittest.TestCase):
    def _point(self, **kw):
        return v._point(**kw)

    @staticmethod
    def _summary(boot):
        """Copy a synthetic _boot dict and add keys accessed by combine_schemes."""
        s = dict(boot)
        s.setdefault("peak_elsewhere_diagnostic", None)
        s.setdefault("tie_draws", {"peak_tie_draws": 0, "breakpoint_tie_draws": 0})
        s.setdefault("nan_counts", {})
        return s

    def test_base_reversal_with_agreeing_block_and_alt(self):
        p = self._point()
        d = self._summary(v._boot())
        b = self._summary(v._boot())
        a = self._summary(v._boot())
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict"], "reversal_supported")
        self.assertEqual(out["verdict_day_level"], "reversal_supported")
        self.assertEqual(out["verdict_block_level"], "reversal_supported")
        self.assertEqual(out["verdict_block_alt_level"], "reversal_supported")
        self.assertFalse(out["block_sensitivity_disagreement"])
        self.assertFalse(out["block_alt_disagreement"])
        self.assertIsNone(out["downgrade_reason"])
        self.assertFalse(out["weekday_specific_clause"]["evaluated"])
        self.assertAlmostEqual(out["point_quantities"]["Fp"], 3.332890, places=6)
        self.assertEqual(out["point_quantities"]["peak_point_year"], 2010)

    def test_day_supported_downgraded_when_block_flag_fails(self):
        p = self._point()
        d = self._summary(v._boot())
        # block D fails (fall_lo <= 0), no X flags: block verdict -> cannot_tell
        b = self._summary(v._boot(fall_ci=(-0.2, 0.5)))
        a = self._summary(v._boot())
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_day_level"], "reversal_supported")
        self.assertEqual(out["verdict_block_level"], "cannot_tell")
        self.assertEqual(out["verdict"], "cannot_tell")
        self.assertTrue(out["block_sensitivity_disagreement"])
        self.assertIn("downgraded", out["downgrade_reason"])
        self.assertIn("block-level failed flag(s)", out["downgrade_reason"])
        self.assertIn("D", out["downgrade_reason"])
        self.assertFalse(out["flags_block"]["D"])

    def test_block_alt_diagnostic_never_changes_final_verdict(self):
        p = self._point()
        d = self._summary(v._boot())
        b = self._summary(v._boot())
        # alt contradicted (X1 via alt not possible with point fixed; use point g2014? alt uses same point)
        # Instead force alt verdict differing via X2? point fixed g2014 35.548 < max, X1 false.
        # alt boot with slope_lo >=0 -> alt contradicted X2; final from day+block stays reversal_supported.
        a = self._summary(v._boot(slope_ci=(0.0, 0.4)))
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_block_alt_level"], "contradicted")
        self.assertEqual(out["verdict"], "reversal_supported")
        self.assertFalse(out["block_sensitivity_disagreement"])
        self.assertTrue(out["block_alt_disagreement"])
        self.assertFalse(out["block_alt_agrees_with_day"])
        self.assertEqual(out["flags_block_alt"]["X2"], True)

    def test_point_hard_contradiction_holds_in_all_schemes(self):
        # X1 depends only on point values; every scheme's rule sees X1 true.
        p = self._point(g2014=39.0)
        d = self._summary(v._boot())
        b = self._summary(v._boot())
        a = self._summary(v._boot())
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_day_level"], "contradicted")
        self.assertEqual(out["verdict_block_level"], "contradicted")
        self.assertEqual(out["verdict_block_alt_level"], "contradicted")
        self.assertEqual(out["verdict"], "contradicted")
        self.assertFalse(out["block_sensitivity_disagreement"])
        self.assertIsNone(out["downgrade_reason"])
        self.assertTrue(out["flags_day"]["X1"])
        self.assertTrue(out["flags_block"]["X1"])
        self.assertFalse(out["flags_day"]["X3"])

    def test_day_contradicted_by_boot_flag_downgraded_when_block_supports(self):
        # day X4 (fall_hi <= 0) via boot; block all support; final cannot_tell downgraded.
        p = self._point()
        d = self._summary(v._boot(fall_ci=(-5.0, 0.0)))
        b = self._summary(v._boot())
        a = self._summary(v._boot())
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_day_level"], "contradicted")
        self.assertEqual(out["verdict_block_level"], "reversal_supported")
        self.assertEqual(out["verdict"], "cannot_tell")
        self.assertTrue(out["block_sensitivity_disagreement"])
        self.assertIn("downgraded to cannot_tell", out["downgrade_reason"])
        self.assertIn("X1=False, X3=False", out["downgrade_reason"])

    def test_day_contradicted_downgraded_without_hard_point_flag(self):
        p = self._point()
        # day X2 only (slope_lo >= 0); block all support -> block verdict reversal_supported
        d = self._summary(v._boot(slope_ci=(0.0, 0.4)))
        b = self._summary(v._boot())
        a = self._summary(v._boot())
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_day_level"], "contradicted")
        self.assertEqual(out["verdict_block_level"], "reversal_supported")
        self.assertEqual(out["verdict"], "cannot_tell")
        self.assertTrue(out["block_sensitivity_disagreement"])
        self.assertIn("downgraded to cannot_tell", out["downgrade_reason"])
        self.assertIn("X1=False, X3=False", out["downgrade_reason"])

    def test_day_no_material_difference_disagreement(self):
        # Fp < 1; day no_material_difference; block contradicted via X2 -> cannot_tell
        p = self._point(g2009=37.5, g2010=38.0, g2014=37.5, b2_point=-0.3)
        d = self._summary(v._boot(p_peak=0.6, slope_ci=(-1.0, -0.2), fall_ci=(0.2, 1.5)))
        b = self._summary(v._boot(slope_ci=(0.0, 0.4)))
        a = d
        out = v.combine_schemes(p, d, b, a)
        self.assertEqual(out["verdict_day_level"], "no_material_difference")
        self.assertEqual(out["verdict_block_level"], "contradicted")
        self.assertEqual(out["verdict"], "cannot_tell")
        self.assertTrue(out["block_sensitivity_disagreement"])
        self.assertIn("no_material_difference downgraded to cannot_tell", out["downgrade_reason"])

    def test_contradiction_priority_over_no_material_difference(self):
        case = v.synthetic_cases()[7]
        out = v.verdict_rule(case["point"], case["boot"])
        self.assertEqual(out["verdict"], "contradicted")
        self.assertTrue(out["flags"]["X1"])


if __name__ == "__main__":
    unittest.main()
