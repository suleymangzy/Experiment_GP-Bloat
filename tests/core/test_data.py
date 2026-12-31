import importlib
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import train_test_split

from gpfc.core.data import fetch_pmlb_data, load_dataset, split_dataset


PILOT_COMMIT = "a61f9f6761acc51781b513010abe5a512cd19b76"
DATASETS = (
    "547_no2", "294_satellite_image", "1028_SWD", "574_house_16H",
    "197_cpu_act", "nikuradse_2", "201_pol", "first_principles_supernovae_zr",
)


class DatasetTests(unittest.TestCase):
    def test_training_size_boundary_and_clipped_inverse(self):
        for n in (199, 200, 201):
            with self.subTest(n=n):
                X = np.arange(n * 2, dtype=float).reshape(n, 2)
                y = np.arange(n, dtype=float)
                data = split_dataset(X, y, 4)
                self.assertEqual(len(data.y_train), 100 if n >= 200 else n // 2)
                np.testing.assert_array_equal(
                    data.test_predictions([-1e6, 1e6]), [data.y_min, data.y_max]
                )

    def test_scalers_are_fitted_only_on_training_rows(self):
        X = np.arange(600, dtype=float).reshape(200, 3)
        y = np.arange(200, dtype=float)
        _, test = train_test_split(np.arange(len(y)), train_size=100, random_state=3)
        original = split_dataset(X, y, 3)
        X[test] += 1e6
        y[test] -= 1e6
        changed = split_dataset(X, y, 3)
        np.testing.assert_array_equal(original.X_train, changed.X_train)
        np.testing.assert_array_equal(original.y_train, changed.y_train)
        np.testing.assert_array_equal(original.y_scaler.mean_, changed.y_scaler.mean_)
        self.assertEqual((original.y_min, original.y_max), (changed.y_min, changed.y_max))

    def test_nonfinite_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            split_dataset([[1], [float("nan")]], [1, 2], 0)


@unittest.skipUnless(os.environ.get("VJM_PILOT_REFERENCE"),
                     "Set VJM_PILOT_REFERENCE to the pinned pilot checkout")
class PilotParityTests(unittest.TestCase):
    def test_all_datasets_and_seeds_match_pilot(self):
        checkout = Path(os.environ["VJM_PILOT_REFERENCE"])
        revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        self.assertEqual(revision, PILOT_COMMIT)
        sys.path.insert(0, str(checkout))
        try:
            pilot = importlib.import_module("vjm_pilot.data")
            for name in DATASETS:
                X, y = pilot.fetch_pmlb_data(name)
                our_X, our_y = fetch_pmlb_data(name)
                np.testing.assert_array_equal(our_X, X)
                np.testing.assert_array_equal(our_y, y)
                with patch.object(pilot, "fetch_pmlb_data", return_value=(X, y)), \
                     patch("gpfc.core.data.fetch_pmlb_data", return_value=(our_X, our_y)):
                    for seed in range(5):
                        with self.subTest(dataset=name, seed=seed):
                            expected = pilot.load_dataset(name, seed)
                            actual = load_dataset(name, seed)
                            for field in ("X_train", "X_test", "y_train", "y_test",
                                          "X_train_raw", "y_train_raw"):
                                np.testing.assert_array_equal(
                                    getattr(actual, field), getattr(expected, field)
                                )
                            self.assertEqual((actual.y_min, actual.y_max),
                                             (expected.y_min, expected.y_max))
                            sample = np.array([-1000.0, -0.5, 0.0, 0.5, 1000.0])
                            np.testing.assert_array_equal(actual.test_predictions(sample),
                                                          expected.test_predictions(sample))
        finally:
            sys.path.remove(str(checkout))


if __name__ == "__main__":
    unittest.main()
