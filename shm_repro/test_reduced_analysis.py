import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from shm_repro.reduced_analysis import analyze, paired_test


class AnalysisTests(unittest.TestCase):
    def test_signed_rank_effect_direction_and_all_zero(self):
        p, effect, result = paired_test(np.arange(1, 11))
        self.assertAlmostEqual(p, 0.001953125)
        self.assertEqual((effect, result), (1.0, "+"))
        p, effect, result = paired_test(-np.arange(1, 11))
        self.assertAlmostEqual(p, 0.001953125)
        self.assertEqual((effect, result), (-1.0, "-"))
        self.assertEqual(paired_test(np.zeros(10)), (1.0, 0.0, "~"))

    def test_complete_pairs_and_failed_runs_are_not_silently_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            pd.DataFrame([{"stratum": 1, "dataset": "example", "n_instances": 40,
                           "n_features": 2}]).to_csv(base / "datasets.csv", index=False)
            (base / "speed_probe").mkdir()
            (base / "speed_probe" / "measurement.json").write_text(json.dumps({
                "speedup": 2, "selected_workers": 4, "estimated_400_wall_seconds": 4000,
            }), encoding="utf-8")
            outcomes = []
            for seed in range(10):
                for method in ("SHM-GP", "DepthLimit"):
                    output = base / "runs" / "example" / method / f"seed_{seed:02d}"
                    output.mkdir(parents=True)
                    shm = method == "SHM-GP"
                    summary = {"dataset": "example", "method": method, "seed": seed,
                               "population_size": 1000, "generations": 100, "elite_count": 10,
                               "split_sha256": str(seed), "train_r2": 0.7,
                               "test_r2": 0.8 if shm else 0.6,
                               "mean_tree_size": 2 if shm else 4, "total_nodes": 20,
                               "elapsed_seconds": 2, "peak_process_working_set_bytes": 100}
                    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                    (output / "checkpoint.json").write_text('{"complete":true}', encoding="utf-8")
                    pd.DataFrame({"generation": range(101),
                                  "mean_tree_size_after": [2 if shm else 4] * 101}).to_csv(
                                      output / "generation_curves.csv", index=False)
                    outcomes.append({"dataset": "example", "method": method, "seed": seed,
                                     "exit_code": 0, "log": ""})
            raw, failures, table, overall = analyze(base, outcomes)
            self.assertEqual(len(raw), 20)
            self.assertTrue(failures.empty)
            self.assertEqual(table["result"].tolist(), ["+", "+"])
            self.assertEqual(overall["datasets"].tolist(), [1, 1])
            self.assertTrue((base / "boyut_nesil_egrileri.png").exists())
            outcomes[0]["exit_code"] = 3
            _, failures, table, overall = analyze(base, outcomes)
            self.assertEqual(len(failures), 1)
            self.assertEqual(table["paired_seeds"].tolist(), [9, 9])
            self.assertEqual(table["result"].tolist(), ["eksik", "eksik"])
            self.assertEqual(overall["datasets"].tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()
