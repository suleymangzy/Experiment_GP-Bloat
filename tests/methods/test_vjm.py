import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from gpfc.analysis.statistics import summarize
from gpfc.experiment.run_single import run
from gpfc.analysis.jensen_common import calculate_common_jensen, common_jensen_gap
from gpfc.core.data import split_indices
from gpfc.core.evolution import STANDARD_METHODS, VJM_METHODS
from gpfc.core.ridge import load_ridge_config
from gpfc.experiment.run_all import (
    DEFAULT_CONFIG, load_config, prepare_vicinal_datasets, run_ridge,
)
from gpfc.core.selection import load_mad_scope, load_semantic_config
from gpfc.core.trees import load_tree_config
from gpfc.methods.vicinal import load_vicinal, synthesize, vicinal_rng
from gpfc.methods.vjm import run_vjm


ROOT = Path(__file__).resolve().parents[2]


class VJMTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(DEFAULT_CONFIG)
        self.tree = load_tree_config(DEFAULT_CONFIG)
        self.ridge = load_ridge_config(DEFAULT_CONFIG)
        self.semantic = load_semantic_config(DEFAULT_CONFIG)
        self.mad_scope = load_mad_scope(DEFAULT_CONFIG)
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(24, 3))
        self.y = self.X[:, 0] + self.X[:, 1] ** 2
        self.train, self.test = split_indices(len(self.y), 4)
        self.x_scaler = StandardScaler().fit(self.X[self.train])
        self.y_scaler = StandardScaler().fit(self.y[self.train, None])
        self.X_scaled = self.x_scaler.transform(self.X[self.train])
        self.y_scaled = self.y_scaler.transform(self.y[self.train, None]).ravel()
        data = synthesize(self.X_scaled, self.y_scaled, vicinal_rng(4), 4)
        self.vicinal = replace(
            data,
            split_sha256=hashlib.sha256(
                np.asarray(self.train, dtype="<i8").tobytes()
                + np.asarray(self.test, dtype="<i8").tobytes()
            ).hexdigest(),
        )

    def test_vicinal_cv_preprocessing_is_inside_each_fold(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(12, 3))
        y = rng.normal(size=12)
        with patch("gpfc.methods.vicinal.cross_val_score", return_value=np.full(5, 0.6)) as cv:
            synthesize(X, y, np.random.default_rng(5), 5)
        estimator = cv.call_args.args[0]
        self.assertIsInstance(estimator, TransformedTargetRegressor)
        self.assertIsInstance(estimator.regressor.named_steps["standardscaler"], StandardScaler)
        self.assertIsInstance(estimator.transformer, StandardScaler)
        self.assertEqual(cv.call_args.kwargs["n_jobs"], 1)

    def test_test_rows_do_not_change_precomputed_vicinal_data(self):
        config = dict(self.config, datasets={"synthetic": ["toy"]}, seeds=[0])
        rng = np.random.default_rng(17)
        X = rng.normal(size=(30, 3))
        y = X[:, 0] - 0.3 * X[:, 1] ** 2
        _, test = split_indices(len(y), 0)
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / "first", Path(directory) / "changed"]
            for index, root in enumerate(roots):
                data_dir = root / "raw" / "datasets"
                data_dir.mkdir(parents=True)
                changed_X, changed_y = X.copy(), y.copy()
                if index:
                    changed_X[test] += 100
                    changed_y[test] -= 75
                np.savez_compressed(data_dir / "toy.npz", X=changed_X, y=changed_y)
                prepare_vicinal_datasets(config, root / "raw", DEFAULT_CONFIG, "toy", 0)
            first = load_vicinal(roots[0] / "raw" / "vicinal" / "toy" / "seed_00.npz")
            changed = load_vicinal(roots[1] / "raw" / "vicinal" / "toy" / "seed_00.npz")
        np.testing.assert_array_equal(first.X, changed.X)
        np.testing.assert_array_equal(first.partners, changed.partners)
        np.testing.assert_array_equal(first.lambdas, changed.lambdas)
        self.assertEqual(first.cv_r2, changed.cv_r2)
        self.assertEqual(first.tau, changed.tau)
        self.assertEqual(first.mu, changed.mu)

    def test_tree_cache_preserves_vjm_results_and_reports_hits(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            outputs = {}
            for method in VJM_METHODS:
                outputs[method] = run_vjm(
                    self.X, self.y, "synthetic", 4, 8, 3, self.tree, self.ridge,
                    self.mad_scope, method, self.vicinal, 32768, 2048,
                    Path(directory) / method, method, {}, {}, progress=False,
                )[1]
            resumed_dir = Path(directory) / "resumed"
            self.assertIsNone(run_vjm(
                self.X, self.y, "synthetic", 4, 8, 3, self.tree, self.ridge,
                self.mad_scope, "VJM-GP+Cache", self.vicinal, 32768, 2048,
                resumed_dir, "resume", {}, {}, stop_after_generation=0, progress=False,
            ))
            resumed = run_vjm(
                self.X, self.y, "synthetic", 4, 8, 3, self.tree, self.ridge,
                self.mad_scope, "VJM-GP+Cache", self.vicinal, 32768, 2048,
                resumed_dir, "resume", {}, {}, progress=False,
            )[1]
        plain, cached = outputs["VJM-GP"], outputs["VJM-GP+Cache"]
        self.assertEqual(plain["test_r2"], cached["test_r2"])
        self.assertEqual(plain["train_r2"], cached["train_r2"])
        self.assertEqual(plain["best_individual"], cached["best_individual"])
        self.assertEqual(plain["tree_cache_hits"], 0)
        self.assertGreater(cached["tree_cache_hits"], 0)
        self.assertEqual(cached["tree_cache_entries"], 32768)
        self.assertEqual(cached["individual_cache_entries"], 2048)
        self.assertEqual(cached["test_r2"], resumed["test_r2"])
        self.assertEqual(cached["best_individual"], resumed["best_individual"])

    def test_common_jensen_formula(self):
        predictions = np.asarray([0.0, 1.0])
        mixed = np.asarray([[0.5, 0.25], [0.75, 0.5]])
        partners = np.asarray([[1, 0], [1, 0]])
        lambdas = np.asarray([[0.5, 0.25], [0.25, 0.5]])
        self.assertEqual(common_jensen_gap(predictions, mixed, partners, lambdas), 0.0)

    def test_common_jensen_covers_all_eleven_final_models(self):
        config = dict(self.config, datasets={"synthetic": ["toy"]}, seeds=[0],
                      population_size=8, generations=2, elites=2)
        rng = np.random.default_rng(22)
        X = rng.normal(size=(30, 3))
        y = X[:, 0] + 0.2 * X[:, 1] ** 2
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            raw = root / "raw"
            data_dir = raw / "datasets"
            data_dir.mkdir(parents=True)
            data_path = data_dir / "toy.npz"
            np.savez_compressed(data_path, X=X, y=y)
            prepare_vicinal_datasets(config, raw, config_path, "toy", 0)
            for method in STANDARD_METHODS:
                run(
                    X, y, "toy", 0, 8, 2, 2, self.tree, self.ridge, self.semantic,
                    self.mad_scope, method, 2048,
                    raw / "runs" / "toy" / method / "seed_00",
                    f"legacy-{method}", config, {},
                    progress=False,
                )
            vicinal = load_vicinal(raw / "vicinal" / "toy" / "seed_00.npz")
            for method in VJM_METHODS:
                run_vjm(
                    X, y, "toy", 0, 8, 2, self.tree, self.ridge, self.mad_scope,
                    method, vicinal, 32768, 2048,
                    raw / "runs" / "toy" / method / "seed_00",
                    f"new-{method}", config, {}, progress=False,
                )
            run_ridge(
                X, y, "toy", 0, raw / "runs" / "toy" / "RidgeCV" / "seed_00",
                "ridge", {}, self.ridge.alphas, config,
            )
            result = calculate_common_jensen(config, raw, config_path)
        self.assertEqual(len(result), 11)
        self.assertTrue(np.isfinite(result["common_jensen_gap"]).all())
        self.assertEqual(set(result["method"]), set(config["methods"] + ["RidgeCV"]))


if __name__ == "__main__":
    unittest.main()
