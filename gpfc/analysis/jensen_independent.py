"""Compute Jensen gaps on deterministic mixup points independent of VJM."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from gpfc.experiment.run_single import tuples
from gpfc.core.data import split_dataset, split_indices
from gpfc.core.ridge import fit_individual, load_ridge_config
from gpfc.experiment.run_all import datasets
from gpfc.core.trees import load_tree_config


MIXUP_COUNT = 10
R2_ATOL = 1e-10


def independent_mixup(X_train, seed):
    X_train = np.asarray(X_train, dtype=float)
    if (X_train.ndim != 2 or len(X_train) < 2 or X_train.shape[1] < 1
            or not np.isfinite(X_train).all()):
        raise ValueError("Independent mixup requires at least two finite training rows")
    rng = np.random.default_rng(12345 + seed)
    n = len(X_train)
    indices = np.arange(n)
    partners = np.stack([
        (indices + rng.integers(1, n, n)) % n for _ in range(MIXUP_COUNT)
    ])
    lambdas = rng.beta(10, 10, (MIXUP_COUNT, n))
    mixed = (
        lambdas[:, :, None] * X_train[None, :, :]
        + (1 - lambdas[:, :, None]) * X_train[partners]
    )
    return partners, lambdas, mixed


def independent_jensen_gap(predictions, mixed_predictions, partners, lambdas,
                           target_std):
    predictions = np.asarray(predictions, dtype=float)
    mixed_predictions = np.asarray(mixed_predictions, dtype=float)
    partners = np.asarray(partners, dtype=int)
    lambdas = np.asarray(lambdas, dtype=float)
    if (predictions.ndim != 1 or partners.ndim != 2 or partners.shape != lambdas.shape
            or partners.shape != mixed_predictions.shape
            or partners.shape[1] != len(predictions) or np.any(partners < 0)
            or np.any(partners >= len(predictions)) or not np.isfinite(predictions).all()
            or not np.isfinite(mixed_predictions).all() or not np.isfinite(lambdas).all()
            or not np.isfinite(target_std) or target_std <= 0):
        raise ValueError("Incompatible independent Jensen inputs")
    scaled = predictions / target_std
    scaled_mixed = mixed_predictions / target_std
    interpolation = (
        lambdas * scaled[None, :] + (1 - lambdas) * scaled[partners]
    )
    result = float(np.mean(np.max((scaled_mixed - interpolation) ** 2, axis=0)))
    if not np.isfinite(result):
        raise FloatingPointError("Independent Jensen gap is not finite")
    return result


def _validate_run(path, dataset, method, seed):
    checkpoint = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if (not checkpoint["complete"] or checkpoint["summary"] != summary
            or checkpoint["fingerprint"] != summary["run_fingerprint"]
            or (summary["dataset"], summary["method"], summary["seed"])
            != (dataset, method, seed)):
        raise ValueError(f"Incomplete or mismatched run checkpoint: {path}")
    return summary


def _check_r2(predictions, actual, summary, label, y_min, y_max):
    score = float(r2_score(actual, np.clip(predictions, y_min, y_max)))
    expected = float(summary[label + "_r2"])
    if not np.isfinite(score) or abs(score - expected) > R2_ATOL:
        raise ValueError(f"{summary['method']} {label} R² reconstruction mismatch")


def calculate_independent_jensen(config, raw_dir, config_path=None):
    raw_dir = Path(raw_dir)
    config_path = (Path(__file__).resolve().parents[2] / "configs" / "main.yaml"
                   if config_path is None else Path(config_path))
    tree_config = load_tree_config(config_path)
    ridge_config = load_ridge_config(config_path)
    methods = [method for method in config["methods"] if method != "VJM-GP+Cache"]
    methods.append(config["reference"])
    rows = []
    for dataset, group in datasets(config):
        data_path = raw_dir / "datasets" / f"{dataset}.npz"
        with np.load(data_path, allow_pickle=False) as archive:
            X, y = archive["X"], archive["y"]
        for seed in config["seeds"]:
            data = split_dataset(X, y, seed, dataset)
            _, test_indices = split_indices(len(y), seed)
            partners, lambdas, X_mixed_raw = independent_mixup(data.X_train_raw, seed)
            x_scaler = StandardScaler().fit(data.X_train_raw)
            X_mixed = X_mixed_raw.reshape(-1, X.shape[1])
            y_std = float(np.std(data.y_train_raw, ddof=0))
            if not np.isfinite(y_std) or y_std <= 0:
                raise ValueError(f"{dataset} seed {seed}: training target has zero variance")

            for method in methods:
                run_path = raw_dir / "runs" / dataset / method / f"seed_{seed:02d}"
                summary = _validate_run(run_path, dataset, method, seed)
                if method == config["reference"]:
                    model = RidgeCV(
                        alphas=ridge_config.alphas, cv=LeaveOneOut(),
                        scoring="neg_mean_squared_error",
                    ).fit(data.X_train, data.y_train)

                    def predict(X_raw):
                        standardized = model.predict(x_scaler.transform(X_raw))
                        return data.y_scaler.inverse_transform(
                            standardized.reshape(-1, 1)
                        ).ravel()
                else:
                    individual = tuples(summary["best_individual"])
                    model = fit_individual(
                        individual, data.X_train_raw, data.y_train_raw,
                        ridge_config, tree_config,
                    )

                    def predict(X_raw):
                        return model.predict(X_raw)

                train_predictions = predict(data.X_train_raw)
                test_predictions = predict(X[test_indices])
                _check_r2(train_predictions, data.y_train_raw, summary, "train",
                          data.y_min, data.y_max)
                _check_r2(test_predictions, y[test_indices], summary, "test",
                          data.y_min, data.y_max)
                mixed_predictions = predict(X_mixed).reshape(partners.shape)
                rows.append({
                    "dataset": dataset,
                    "group": group,
                    "seed": seed,
                    "method": method,
                    "independent_jensen_gap": independent_jensen_gap(
                        train_predictions, mixed_predictions, partners, lambdas, y_std,
                    ),
                })
    expected = len(datasets(config)) * len(config["seeds"]) * len(methods)
    if len(rows) != expected:
        raise ValueError("Independent Jensen analysis missed a method/run pair")
    return pd.DataFrame(rows)
