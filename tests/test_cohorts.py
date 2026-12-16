import unittest

import numpy as np

from src.cohorts import fit_remaining_time, terminal_features
from src.dgp import simulate_multiterminal_system


class CohortFeaturesTest(unittest.TestCase):
    def test_restricted_expectation_conditions_on_elapsed_time(self):
        expected = fit_remaining_time(np.array([10., 20., 40.]), np.array([True, True, False]), 40)
        np.testing.assert_allclose(expected([0., 15., 25., 50.]), [70 / 3, 30., 40., 50.])

    def test_future_gate_out_does_not_change_observable_features(self):
        hours = 200
        origin = 90
        a, _, _, ops = simulate_multiterminal_system(hours, 42)
        revised = a.copy()
        future = revised["gate_out"] > origin + 1
        revised.loc[future, "gate_out"] += 4
        revised.loc[future, "ttt_min"] += 240
        origins = np.array([origin])
        load = ops["A_load"].to_numpy()
        original, _, _ = terminal_features(a, origins, hours, load, 50, (0, 1, 2, 3))
        amended, _, _ = terminal_features(revised, origins, hours, load, 50, (0, 1, 2, 3))
        for representation in ("gate_out", "in_progress", "cohort_nowcast"):
            np.testing.assert_allclose(original[representation], amended[representation])
        self.assertFalse(np.array_equal(original["oracle"], amended["oracle"]))
