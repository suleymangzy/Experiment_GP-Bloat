import unittest

import numpy as np
import pandas as pd

from shm_repro.select_reduced import select_reduced


class ReducedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({
            "dataset": [f"set_{i:03d}" for i in range(98)],
            "n_instances": np.repeat(np.arange(49) + 10, 2),
            "n_features": [3] * 98,
        })

    def test_strata_and_reproducibility(self):
        selected = select_reduced(self.catalog, 0)
        pd.testing.assert_frame_equal(selected, select_reduced(self.catalog, 0))
        self.assertEqual(selected.groupby("stratum").size().tolist(), [5, 5, 5, 5])
        self.assertEqual(len(selected["dataset"].unique()), 20)
        ordered = self.catalog.sort_values(["n_instances", "dataset"]).reset_index(drop=True)
        for stratum, positions in enumerate(np.array_split(np.arange(98), 4), 1):
            expected = set(ordered.iloc[positions]["dataset"])
            actual = set(selected.loc[selected.stratum == stratum, "dataset"])
            self.assertTrue(actual <= expected)

    def test_invalid_catalog_rejected(self):
        with self.assertRaises(ValueError):
            select_reduced(self.catalog.iloc[:-1])
        bad = self.catalog.copy()
        bad.loc[0, "n_instances"] = 0
        with self.assertRaises(ValueError):
            select_reduced(bad)


if __name__ == "__main__":
    unittest.main()
