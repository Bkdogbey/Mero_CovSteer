"""Regression checks for saved values reported in the final project.

Run: python -m unittest discover -s tests -v
These tests validate archived data/plot construction, not fresh optimization.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "width_sweep.json"
ROUTES = ROOT / "results" / "routes.json"


class SavedResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DATA.read_text())
        cls.rows = {round(row["width"], 3): row for row in cls.data["upper"]}

    def test_widths_and_route_data(self):
        self.assertEqual(len(self.rows), 11)
        self.assertEqual(len(json.loads(ROUTES.read_text())), 4)
        for route in json.loads(ROUTES.read_text()).values():
            self.assertEqual(len(route), 20)
            self.assertTrue(set(route) <= set("1234"))

    def test_saved_cost_decomposition(self):
        self.assertAlmostEqual(self.data["lower"]["J"],
                               self.data["lower"]["J_mean"] + self.data["lower"]["J_cov"],
                               places=7)
        for row in self.rows.values():
            if not row["feasible"]:
                self.assertIsNone(row["J"])
                continue
            self.assertAlmostEqual(row["J"], row["J_mean"] + row["J_cov"], places=7)
            self.assertIsInstance(row["pairs_in_slit"], int)
            self.assertGreater(row["peak_vx"], 0)

    def test_report_route_switch(self):
        self.assertAlmostEqual(self.data["lower"]["J"], 139.0843850604, places=6)
        self.assertLess(self.rows[0.25]["J"], self.data["lower"]["J"])
        self.assertGreater(self.rows[0.225]["J"], self.data["lower"]["J"])
        self.assertAlmostEqual(self.rows[0.25]["J"], 118.7722038306, places=6)
        self.assertAlmostEqual(self.rows[0.225]["J"], 199.7412958746, places=6)
        self.assertEqual(self.rows[0.25]["pairs_in_slit"], 3)
        self.assertEqual(self.rows[0.225]["pairs_in_slit"], 2)
        self.assertFalse(self.rows[0.15]["feasible"])

    def test_report_figure_can_be_constructed(self):
        import matplotlib
        matplotlib.use("Agg")
        from scripts.sweep_figure import make_figure
        fig = make_figure(self.data)
        self.assertEqual(len(fig.axes), 3)  # Two panels plus second y-axis
        import matplotlib.pyplot as plt
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
