import unittest

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from data import load_dataset, make_split
from gp_core import ALPHAS, FeatureScaler, LooRidge, TreeCache, evaluate, new_counters
from methods import cpp_coefficient


class CovariantParsimonyTests(unittest.TestCase):
    def test_penalizes_size_only_when_larger_programs_have_lower_error(self):
        sizes = np.array([1.0, 2.0, 3.0, 4.0])
        improving = np.array([4.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(cpp_coefficient(sizes, improving), 1.0)
        self.assertEqual(cpp_coefficient(sizes, improving[::-1]), 0.0)
        self.assertEqual(cpp_coefficient(np.full(4, 5.0), improving), 0.0)


class OptimizationTests(unittest.TestCase):
    def test_ridge_predictions_match_sklearn_on_no2(self):
        x, y = load_dataset("547_no2")
        split = make_split(x, y, 0)
        rng = np.random.default_rng(42)
        matrices = [
            (split.x_train, split.x_test),
            (np.column_stack((split.x_train[:, :3], split.x_train[:, 0],
                              np.ones(len(split.y_train)))),
             np.column_stack((split.x_test[:, :3], split.x_test[:, 0],
                              np.ones(len(split.y_test))))),
            (rng.normal(size=(len(split.y_train), 10)),
             rng.normal(size=(len(split.y_test), 10))),
        ]
        for train, test in matrices:
            scaler = StandardScaler().fit(train)
            train, test = scaler.transform(train), scaler.transform(test)
            expected = RidgeCV(alphas=ALPHAS).fit(train, split.y_train)
            actual = LooRidge().fit(train, split.y_train)
            self.assertEqual(expected.alpha_, actual.alpha_)
            for matrix in (train, test):
                np.testing.assert_allclose(actual.predict(matrix), expected.predict(matrix),
                                           rtol=0, atol=1e-6)

    def test_cache_preserves_values_and_counters(self):
        x = np.array([[1e8, -2.0], [1.0, 3.0], [0.0, -4.0]])
        subtree = ("*", ("x", 0), ("x", 0))
        trees = [("+", subtree, ("sin", subtree)), subtree, ("x", 1)]
        expected, actual = new_counters(), new_counters()
        cache = TreeCache(x)
        for tree in trees * 2:
            np.testing.assert_array_equal(evaluate(tree, x, actual, cache),
                                          evaluate(tree, x, expected))
        self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            evaluate(trees[0], x.copy(), actual, cache)

    def test_scaler_matches_sklearn_on_degenerate_features(self):
        rng = np.random.default_rng(42)
        x = np.column_stack((rng.normal(size=400), np.ones(400),
                             1e6 + rng.normal(size=400) * 1e-8))
        expected = StandardScaler().fit(x)
        actual = FeatureScaler().fit(x)
        np.testing.assert_array_equal(actual.mean_, expected.mean_)
        np.testing.assert_array_equal(actual.scale_, expected.scale_)
        np.testing.assert_array_equal(actual.transform(x), expected.transform(x))


if __name__ == "__main__":
    unittest.main()
