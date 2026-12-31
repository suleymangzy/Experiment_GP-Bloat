import unittest

import numpy as np

from gpfc.analysis.jensen_independent import independent_jensen_gap, independent_mixup


class IndependentJensenTests(unittest.TestCase):
    def test_mixup_is_deterministic_and_follows_specified_rng_order(self):
        X_train = np.arange(24, dtype=float).reshape(8, 3)
        actual = independent_mixup(X_train, 4)
        rng = np.random.default_rng(12345 + 4)
        indices = np.arange(len(X_train))
        partners = np.stack([
            (indices + rng.integers(1, len(X_train), len(X_train))) % len(X_train)
            for _ in range(10)
        ])
        lambdas = rng.beta(10, 10, (10, len(X_train)))
        mixed = (
            lambdas[:, :, None] * X_train[None, :, :]
            + (1 - lambdas[:, :, None]) * X_train[partners]
        )
        for first, second in zip(actual, (partners, lambdas, mixed)):
            np.testing.assert_array_equal(first, second)
        for first, second in zip(actual, independent_mixup(X_train, 4)):
            np.testing.assert_array_equal(first, second)

    def test_mixup_does_not_depend_on_test_features(self):
        X = np.arange(45, dtype=float).reshape(15, 3)
        train_indices = np.arange(10)
        test_indices = np.arange(10, 15)
        changed_test = X.copy()
        changed_test[test_indices] += 10000
        first = independent_mixup(X[train_indices], 2)
        second = independent_mixup(changed_test[train_indices], 2)
        for first_value, second_value in zip(first, second):
            np.testing.assert_array_equal(first_value, second_value)

    def test_gap_scales_predictions_and_uses_max_then_mean(self):
        predictions = np.array([0.0, 2.0])
        partners = np.array([[1, 0], [1, 0]])
        lambdas = np.full((2, 2), 0.5)
        mixed_predictions = np.array([[2.0, 3.0], [4.0, 2.0]])
        expected = np.mean(np.max(
            ((mixed_predictions - (
                lambdas * predictions[None, :]
                + (1 - lambdas) * predictions[partners]
            )) / 2.0) ** 2,
            axis=0,
        ))
        self.assertEqual(
            independent_jensen_gap(
                predictions, mixed_predictions, partners, lambdas, target_std=2.0,
            ),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
