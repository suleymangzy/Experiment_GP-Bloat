import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from scripts.make_figures import load_inputs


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
        raw = self.root / "raw"
        raw.mkdir()
        self.runs = pd.DataFrame([
            {"dataset": "dataset", "method": method, "seed": seed,
             "test_r2": 0.5, "avg_tree_size": 3.0 if method == "SHM-GP" else None}
            for method in ("SHM-GP", "RidgeCV") for seed in (0, 1)
        ])
        self.runs.to_csv(raw / "runs.csv", index=False)
        for seed in (0, 1):
            folder = raw / "runs" / "dataset" / "SHM-GP" / f"seed_{seed:02d}"
            folder.mkdir(parents=True)
            pd.DataFrame({"generation": [0, 1, 2],
                          "mean_tree_size_after": [3.0, 2.0, 1.0]}).to_csv(
                folder / "generation_curves.csv", index=False
            )

    def test_complete_input_includes_all_generations(self):
        _, _, _, _, raw, curves = load_inputs(self.root, self.config_path)
        self.assertEqual(len(raw), 4)
        self.assertEqual(len(curves), 6)

    def test_duplicate_run_is_rejected(self):
        self.runs.iloc[[0, 0, 2, 3]].to_csv(self.root / "raw" / "runs.csv", index=False)
        with self.assertRaisesRegex(ValueError, "complete configured experiment"):
            load_inputs(self.root, self.config_path)

    def test_incomplete_generation_curve_is_rejected(self):
        path = self.root / "raw" / "runs" / "dataset" / "SHM-GP" / "seed_00"
        pd.DataFrame({"generation": [0, 2], "mean_tree_size_after": [3.0, 1.0]}).to_csv(
            path / "generation_curves.csv", index=False
        )
        with self.assertRaisesRegex(ValueError, "Invalid generation curve"):
            load_inputs(self.root, self.config_path)


if __name__ == "__main__":
    unittest.main()
