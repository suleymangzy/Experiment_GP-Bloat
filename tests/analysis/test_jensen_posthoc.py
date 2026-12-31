import unittest

import numpy as np
import pandas as pd

from gpfc.analysis.jensen_posthoc import jensen_gap, mixup_pairs, summarize


class JensenAnalysisTests(unittest.TestCase):
    def test_jensen_uses_max_per_sample_then_mean(self):
        pred = np.array([0.0, 2.0])
        partners = np.array([[1, 0], [1, 0]])
        lambdas = np.full((2, 2), 0.5)
        mixed = np.array([[2.0, 3.0], [4.0, 2.0]])
        self.assertEqual(jensen_gap(pred, mixed, partners, lambdas), 6.5)

    def test_pairs_are_reproducible_and_never_self_pairs(self):
        partners, lambdas = mixup_pairs("data", 2, 6)
        again, other_lambdas = mixup_pairs("data", 2, 6)
        np.testing.assert_array_equal(partners, again)
        np.testing.assert_array_equal(lambdas, other_lambdas)
        self.assertTrue(np.all(partners != np.arange(6)))
        self.assertFalse(np.array_equal(partners, mixup_pairs("data", 3, 6)[0]))

    def test_correlations_and_median_ranks(self):
        rows = [{"dataset": "d", "method": str(method), "seed": seed,
                 "jensen_gap": float(method), "test_r2": float(7 - method),
                 "generalization_gap": float(method)}
                for method in range(8) for seed in range(5)]
        correlations, ranks = summarize(pd.DataFrame(rows))
        self.assertAlmostEqual(correlations.loc[0, "spearman_rho"], -1.0)
        self.assertAlmostEqual(correlations.loc[1, "spearman_rho"], 1.0)
        first = ranks[ranks["method"] == "0"].iloc[0]
        self.assertEqual(first["jensen_gap_rank"], 1)
        self.assertEqual(first["test_r2_rank"], 1)
        self.assertEqual(first["generalization_gap_rank"], 1)


if __name__ == "__main__":
    unittest.main()
