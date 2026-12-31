import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from gpfc.analysis.figures import load_inputs


class FigureInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "experiment.yaml"
        self.config_path.write_text(yaml.safe_dump({
            "datasets": {"group": ["dataset"]},
            "methods": ["SHM-GP"], "reference": "RidgeCV",
            "seeds": [0, 1], "generations": 2,
        }), encoding="utf-8")
        tables = self.root / "tables"
        tables.mkdir()
        self.runs = pd.DataFrame([
            {"dataset": "dataset", "method": method, "seed": seed,
             "test_r2": 0.5, "avg_tree_size": 3.0 if method == "SHM-GP" else None,
             "independent_jensen_gap": 0.1}
            for method in ("SHM-GP", "RidgeCV") for seed in (0, 1)
        ])
        self.runs.to_csv(tables / "run_level_metrics.csv", index=False)

    def test_complete_input_includes_all_configured_runs(self):
        _, _, _, _, raw = load_inputs(self.root, self.config_path)
        self.assertEqual(len(raw), 4)

    def test_duplicate_run_is_rejected(self):
        self.runs.iloc[[0, 0, 2, 3]].to_csv(
            self.root / "tables" / "run_level_metrics.csv", index=False
        )
        with self.assertRaisesRegex(ValueError, "complete configured experiment"):
            load_inputs(self.root, self.config_path)

    def test_nonfinite_independent_jensen_is_rejected(self):
        self.runs.loc[0, "independent_jensen_gap"] = float("nan")
        self.runs.to_csv(self.root / "tables" / "run_level_metrics.csv", index=False)
        with self.assertRaisesRegex(ValueError, "independent Jensen"):
            load_inputs(self.root, self.config_path)


if __name__ == "__main__":
    unittest.main()
