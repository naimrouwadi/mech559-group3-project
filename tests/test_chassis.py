"""Tests for the final chassis model. Run from the repository root:

    python -m unittest discover -s tests -v
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calculations" / "chassis"))
import chassis as model  # noqa: E402

warnings.filterwarnings("ignore")


class FinalDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = model.REFERENCE_DESIGN_MM
        cls.result = model.evaluate_design(cls.x)

    def test_mass_matches_objective_formula(self):
        w, h, t, L, B = self.x / 1000
        area = w * h - (w - 2 * t) * (h - 2 * t)
        added_support = max(0.0, 0.100 - h)
        mass = 2710 * area * (2 * L + 4 * B) + 6.0 + 4 * 2710 * area * added_support
        self.assertAlmostEqual(self.result["metrics"]["frame_mass_kg"], mass, places=9)

    def test_all_thirteen_requirements_pass(self):
        activity = model.constraint_activity(self.x)
        self.assertFalse(activity.Status.eq("Violated").any())
        self.assertEqual(self.result["metrics"]["operating_cases"], 90)

    def test_active_set(self):
        activity = model.constraint_activity(self.x)
        active = set(activity.loc[activity.Status.eq("Active"), "Constraint"])
        self.assertEqual(active, {"g1", "g13", "t lower", "L lower"})

    def test_every_caster_keeps_the_contact_reserve(self):
        reserve = model.BASELINE_INPUTS["chassis"]["minimum_caster_load_N"]
        self.assertGreaterEqual(self.result["metrics"]["min_wheel_normal_N"], reserve - 1e-6)

    def test_independent_load_rebuild_agrees(self):
        _, _, summary = model.build_evidence(SimpleNamespace(calculate=model.calculate), model.config_for(self.x))
        self.assertTrue(summary["all_checks_passed"])
        self.assertEqual(summary["independently_rebuilt_member_cases"], 540)
        self.assertEqual(summary["independent_corner_checks"], 360)


class Optimization(unittest.TestCase):
    def test_solver_returns_the_stored_design_from_another_start(self):
        x, runs, _ = model.solve_optimization(starts=[model.STARTS[2]], verbose=False)
        self.assertTrue(runs.accepted.all())
        np.testing.assert_allclose(x, model.REFERENCE_DESIGN_MM, atol=1e-3)

    def test_larger_reserve_gives_a_heavier_wider_chassis(self):
        inputs = deepcopy(model.BASELINE_INPUTS)
        inputs["chassis"]["minimum_caster_load_N"] = 200.0
        x, runs, _ = model.solve_optimization(starts=[model.STARTS[2]], inputs=inputs, verbose=False)
        self.assertGreater(runs.mass_kg.iloc[0], self.reference_mass())
        self.assertGreater(x[4], model.REFERENCE_DESIGN_MM[4])

    @staticmethod
    def reference_mass():
        return model.evaluate_design(model.REFERENCE_DESIGN_MM)["metrics"]["frame_mass_kg"]


if __name__ == "__main__":
    unittest.main()
