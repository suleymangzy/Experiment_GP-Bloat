import unittest
from pathlib import Path

import yaml

from gpfc.experiment.run_single import main


ROOT = Path(__file__).resolve().parents[2]


class ProtocolConfigTests(unittest.TestCase):
    def test_planned_datasets_methods_and_budget(self):
        config = yaml.safe_load(
            (ROOT / "configs" / "main.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(config["datasets"], {
            "linear_reference_competitive": [
                "547_no2", "294_satellite_image", "1028_SWD", "574_house_16H",
            ],
            "nonlinear": [
                "197_cpu_act", "nikuradse_2", "201_pol", "first_principles_supernovae_zr",
            ],
        })
        self.assertEqual(config["methods"], [
            "SHM-GP", "DepthLimit", "DTS", "Tarpeian", "PAP", "alpha-MOGP", "TS-S", "DSA",
            "VJM-GP", "VJM-GP+Cache",
        ])
        self.assertEqual(config["evaluation_cache_entries"], 2048)
        self.assertEqual(config["vjm"]["tree_cache_entries"], 32768)
        self.assertEqual(config["seeds"], list(range(5)))
        self.assertEqual((config["population_size"], config["generations"], config["elites"]),
                         (200, 100, 2))
        self.assertEqual(config["offspring_rounds_per_pair"], 10)

    def test_direct_benchmark_entry_point_is_disabled(self):
        with self.assertRaisesRegex(SystemExit, "gpfc.experiment.run_all"):
            main()


if __name__ == "__main__":
    unittest.main()
