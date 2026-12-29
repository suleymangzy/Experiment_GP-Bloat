import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from shm_gp.ridge import (
    RidgeConfig, constructed_features, fit_individual, fit_ridge_loocv,
    load_ridge_config, select_best_individual,
)
from shm_gp.trees import load_tree_config

ROOT = Path(__file__).resolve().parents[1]


class RidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(24, 3))
        self.x[:, 2] = 7
        self.y = 3 * self.x[:, 0] - 2 * self.x[:, 1] + rng.normal(size=24) * 0.3
        self.individual = (("x", 0), ("x", 1), ("x", 2),
                           ("mul", ("x", 0), ("x", 1)))
        self.ridge_config = load_ridge_config(ROOT / "configs" / "experiment.yaml")
        self.tree_config = load_tree_config(ROOT / "configs" / "experiment.yaml")

    def test_closed_form_loocv_matches_brute_force_for_each_alpha(self):
        rng = np.random.default_rng(91)
        for rows, columns in ((18, 3), (6, 9)):
            features = rng.normal(size=(rows, columns))
            features[:, -1] = 1
            target = rng.normal(size=rows)
            for alpha in self.ridge_config.alphas:
                with self.subTest(rows=rows, columns=columns, alpha=alpha):
                    result = fit_ridge_loocv(features, target, [alpha])
                    predictions = []
                    for i in range(rows):
                        mask = np.arange(rows) != i
                        model = Ridge(alpha=alpha).fit(features[mask], target[mask])
                        predictions.append(model.predict(features[i:i + 1])[0])
                    errors = (target - predictions) ** 2
                    np.testing.assert_allclose(result.loocv_squared_errors, errors,
                                               rtol=1e-10, atol=1e-11)
                    full = Ridge(alpha=alpha).fit(features, target)
                    np.testing.assert_allclose(result.predict(features), full.predict(features),
                                               rtol=1e-11, atol=1e-11)

    def test_selected_alpha_and_error_vector_match_brute_force(self):
        model = fit_individual(self.individual, self.x, self.y,
                               self.ridge_config, self.tree_config)
        features = constructed_features(self.individual, model.input_scaler.transform(self.x),
                                        self.tree_config.sqrt_mode)
        features = model.feature_scaler.transform(features)
        target = model.target_scaler.transform(self.y.reshape(-1, 1)).ravel()
        all_errors = []
        for alpha in self.ridge_config.alphas:
            predictions = []
            for i in range(len(target)):
                mask = np.arange(len(target)) != i
                fold = Ridge(alpha=alpha).fit(features[mask], target[mask])
                predictions.append(fold.predict(features[i:i + 1])[0])
            all_errors.append((target - predictions) ** 2)
        index = int(np.argmin(np.mean(all_errors, axis=1)))
        self.assertEqual(model.ridge.alpha, self.ridge_config.alphas[index])
        np.testing.assert_allclose(model.ridge.loocv_squared_errors, all_errors[index],
                                   rtol=1e-10, atol=1e-11)

    def test_test_data_changes_cannot_affect_training(self):
        x_train, x_test = self.x[:18], self.x[18:].copy()
        y_train, y_test = self.y[:18], self.y[18:].copy()
        first = fit_individual(self.individual, x_train, y_train,
                               self.ridge_config, self.tree_config)
        first.predict(x_test)
        x_test[:] = 1e4
        y_test[:] = -1e4
        second = fit_individual(self.individual, x_train, y_train,
                                self.ridge_config, self.tree_config)
        second.predict(x_test)
        np.testing.assert_array_equal(first.input_scaler.mean_, x_train.mean(axis=0))
        np.testing.assert_array_equal(first.target_scaler.mean_, [y_train.mean()])
        np.testing.assert_array_equal(first.input_scaler.mean_, second.input_scaler.mean_)
        np.testing.assert_array_equal(first.target_scaler.mean_, second.target_scaler.mean_)
        np.testing.assert_array_equal(first.feature_scaler.mean_, second.feature_scaler.mean_)
        np.testing.assert_array_equal(first.ridge.coefficients, second.ridge.coefficients)
        np.testing.assert_array_equal(first.ridge.loocv_squared_errors,
                                      second.ridge.loocv_squared_errors)
        np.testing.assert_array_equal(first.predict(x_train), second.predict(x_train))
        self.assertEqual(first.ridge.alpha, second.ridge.alpha)

    def test_constant_columns_and_constant_target(self):
        x = np.ones((8, 2)) * 5
        y = np.full(8, 13.)
        individual = (("x", 0), ("const", 2.0))
        model = fit_individual(individual, x, y, self.ridge_config, self.tree_config)
        np.testing.assert_array_equal(model.input_scaler.scale_, [1., 1.])
        np.testing.assert_array_equal(model.feature_scaler.scale_, [1., 1.])
        np.testing.assert_array_equal(model.predict(x), y)
        np.testing.assert_array_equal(model.ridge.loocv_squared_errors, np.zeros(8))
        self.assertEqual(model.ridge.alpha, self.ridge_config.alphas[0])

    def test_constructed_features_are_scaled_using_training_values(self):
        individual = (("mul", ("x", 0), ("x", 0)),
                      ("sub", ("x", 1), ("x", 1)))
        train = self.x[:18]
        model = fit_individual(individual, train, self.y[:18],
                               self.ridge_config, self.tree_config)
        features = constructed_features(individual, model.input_scaler.transform(train),
                                        self.tree_config.sqrt_mode)
        np.testing.assert_allclose(model.feature_scaler.mean_, features.mean(axis=0))
        self.assertEqual(model.feature_scaler.scale_[1], 1)
        scaled = model.feature_scaler.transform(features)
        np.testing.assert_allclose(scaled.mean(axis=0), [0, 0], atol=1e-14)
        np.testing.assert_allclose(scaled[:, 0].std(), 1)
        np.testing.assert_array_equal(scaled[:, 1], np.zeros(len(train)))

    def test_nonfinite_or_overflowing_tree_fails_before_fit(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                fit_individual((("const", value),), self.x, self.y,
                               self.ridge_config, self.tree_config)
        overflowing = (("mul", ("const", 1e308), ("const", 1e308)),)
        with self.assertRaises(FloatingPointError):
            fit_individual(overflowing, self.x, self.y, self.ridge_config, self.tree_config)

    def test_configured_alphas_and_optional_constructed_scaling(self):
        config = RidgeConfig((0.25, 2.5), False)
        model = fit_individual(self.individual, self.x, self.y, config, self.tree_config)
        self.assertIsNone(model.feature_scaler)
        self.assertIn(model.ridge.alpha, config.alphas)
        features = constructed_features(self.individual, model.input_scaler.transform(self.x),
                                        self.tree_config.sqrt_mode)
        target = model.target_scaler.transform(self.y.reshape(-1, 1)).ravel()
        expected = Ridge(alpha=model.ridge.alpha).fit(features, target)
        predictions = model.target_scaler.inverse_transform(
            expected.predict(features).reshape(-1, 1)
        ).ravel()
        np.testing.assert_allclose(model.predict(self.x), predictions, rtol=1e-11, atol=1e-11)

    def test_determinism_and_lowest_loocv_model_selection(self):
        one = fit_individual((("x", 0),), self.x, self.y,
                             self.ridge_config, self.tree_config)
        full = fit_individual(self.individual, self.x, self.y,
                              self.ridge_config, self.tree_config)
        repeat = fit_individual(self.individual, self.x, self.y,
                                self.ridge_config, self.tree_config)
        np.testing.assert_array_equal(full.ridge.loocv_squared_errors,
                                      repeat.ridge.loocv_squared_errors)
        np.testing.assert_array_equal(full.predict(self.x), repeat.predict(self.x))
        self.assertLess(full.ridge.mean_loocv_mse, one.ridge.mean_loocv_mse)
        self.assertIs(select_best_individual([one, full, repeat]), full)
        with self.assertRaises(ValueError):
            select_best_individual([])

    def test_invalid_inputs_and_config_fail_explicitly(self):
        with self.assertRaises(ValueError):
            RidgeConfig((0.1, 0), True)
        with self.assertRaises(ValueError):
            fit_individual((), self.x, self.y, self.ridge_config, self.tree_config)
        with self.assertRaises(ValueError):
            fit_individual(self.individual, self.x, self.y[:-1],
                           self.ridge_config, self.tree_config)
        with self.assertRaises(ValueError):
            fit_ridge_loocv(np.ones((1, 2)), np.ones(1), [1.0])


if __name__ == "__main__":
    unittest.main()
