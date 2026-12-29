import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from shm_repro.datasets import EXPECTED_COUNT, load_catalog, load_config, main, select_datasets


class DatasetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame([
            ("small", 1999, 2, "regression"),
            ("boundary", 2000, 3, "regression"),
            ("large", 2001, 4, "regression"),
            ("classification", 100, 2, "classification"),
        ], columns=["dataset", "n_instances", "n_features", "task"])

    def test_strict_boundary_and_regression_catalog(self):
        selected = select_datasets(self.metadata, ["small", "boundary", "large"])
        self.assertEqual(selected["dataset"].tolist(), ["small"])
        self.assertEqual(selected["n_instances"].tolist(), [1999])

    def test_missing_and_duplicate_metadata_are_errors(self):
        with self.assertRaisesRegex(ValueError, "Missing regression metadata"):
            select_datasets(self.metadata, ["missing"])
        duplicated = pd.concat([self.metadata, self.metadata.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "Duplicate regression metadata"):
            select_datasets(duplicated, ["small"])

    def test_invalid_instance_counts_are_errors(self):
        for value in (None, 0, 1.5):
            metadata = self.metadata.copy()
            metadata["n_instances"] = metadata["n_instances"].astype(object)
            metadata.loc[0, "n_instances"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_datasets(metadata, ["small"])

    def test_config_selects_metadata_path_and_rejects_unknown_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("datasets:\n  metadata_path: alternative.tsv\n",
                            encoding="utf-8")
            self.assertEqual(load_config(path), "alternative.tsv")
            path.write_text("datasets:\n  metadata_path: null\n  typo: true\n",
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_count_mismatch_saves_unmodified_list_and_stops(self):
        selected = select_datasets(self.metadata, ["small", "boundary", "large"])
        with TemporaryDirectory() as directory:
            output = Path(directory) / "datasets.csv"
            with patch("sys.argv", ["datasets", "--output", str(output)]), \
                 patch("shm_repro.datasets.load_config", return_value=None), \
                 patch("shm_repro.datasets.load_catalog", return_value=selected):
                with self.assertRaisesRegex(SystemExit, "Expected 98 datasets"):
                    main()
            pd.testing.assert_frame_equal(pd.read_csv(output), selected)

    def test_pinned_catalog_matches_expected_count(self):
        selected = load_catalog()
        self.assertEqual(len(selected), EXPECTED_COUNT)
        self.assertTrue((selected["n_instances"] < 2000).all())
        self.assertFalse(selected["dataset"].duplicated().any())


if __name__ == "__main__":
    unittest.main()
