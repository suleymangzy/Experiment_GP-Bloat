"""Common-vicinal Jensen gaps for all final models in the experiment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from gpfc.experiment.run_single import tuples
from gpfc.core.data import split_dataset, split_indices
from gpfc.core.ridge import constructed_features, fit_individual, load_ridge_config
from gpfc.experiment.run_all import _split_fingerprint, _vicinal_fingerprint, datasets
from gpfc.core.trees import load_tree_config
from gpfc.methods.vicinal import load_vicinal
from gpfc.methods.vjm import VJM_METHODS, VJMEvaluator


JENSEN_ATOL = 1e-10


def common_jensen_gap(predictions, mixed_predictions, partners, lambdas):
    predictions = np.asarray(predictions, dtype=float)
    mixed_predictions = np.asarray(mixed_predictions, dtype=float)
    partners = np.asarray(partners, dtype=int)
    lambdas = np.asarray(lambdas, dtype=float)
    if (predictions.ndim != 1 or partners.ndim != 2 or partners.shape != lambdas.shape
            or partners.shape != mixed_predictions.shape or partners.shape[1] != len(predictions)
            or np.any(partners < 0) or np.any(partners >= len(predictions))
            or not np.isfinite(predictions).all() or not np.isfinite(mixed_predictions).all()
            or not np.isfinite(lambdas).all()):
        raise ValueError("Incompatible common Jensen inputs")
    interpolation = (
        lambdas * predictions[None, :] + (1 - lambdas) * predictions[partners]
    )
    result = float(np.mean(np.max((mixed_predictions - interpolation) ** 2, axis=0)))
    if not np.isfinite(result):
        raise FloatingPointError("Common Jensen gap is not finite")
    return result


def _validate_checkpoint(path, dataset, method, seed):
    checkpoint = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if (not checkpoint["complete"] or checkpoint["summary"] != summary
            or checkpoint["fingerprint"] != summary["run_fingerprint"]
            or (summary["dataset"], summary["method"], summary["seed"])
            != (dataset, method, seed)):
        raise ValueError(f"Incomplete or mismatched run checkpoint: {path}")
    return summary


def _check_r2(model_predictions, data, summary, label):
    if label == "train":
        actual = data.y_train_raw
        indices = data.X_train_raw
    else:
        actual = data.y_test
        indices = data.X_test
    predictions = np.asarray(model_predictions(indices), dtype=float)
    clipped = np.clip(predictions, data.y_min, data.y_max)
    from sklearn.metrics import r2_score

    score = float(r2_score(actual, clipped))
    expected = float(summary[label + "_r2"])
    if not np.isfinite(score) or abs(score - expected) > JENSEN_ATOL:
        raise ValueError(f"{summary['method']} {label} R² reconstruction mismatch")


def calculate_common_jensen(config, raw_dir, config_path=None):
    raw_dir = Path(raw_dir)
    config_path = (Path(__file__).resolve().parents[2] / "configs" / "main.yaml"
                   if config_path is None else Path(config_path))
    tree_config = load_tree_config(config_path)
    ridge_config = load_ridge_config(config_path)
    rows = []
    methods = config["methods"] + [config["reference"]]
    for dataset, group in datasets(config):
        data_path = raw_dir / "datasets" / f"{dataset}.npz"
        with np.load(data_path, allow_pickle=False) as archive:
            X, y = archive["X"], archive["y"]
        for seed in config["seeds"]:
            data = split_dataset(X, y, seed, dataset)
            _, test_indices = split_indices(len(y), seed)
            x_scaler = StandardScaler().fit(data.X_train_raw)
            vicinal_path = raw_dir / "vicinal" / dataset / f"seed_{seed:02d}.npz"
            split_hash = _split_fingerprint(X, seed)
            vicinal = load_vicinal(
                vicinal_path,
                _vicinal_fingerprint(config_path, data_path, seed, split_hash),
            )
            if vicinal.split_sha256 == "":
                raise ValueError(f"Vicinal data is missing its split fingerprint: {vicinal_path}")
            Xvic_scaled = vicinal.X
            for method in methods:
                run_path = raw_dir / "runs" / dataset / method / f"seed_{seed:02d}"
                summary = _validate_checkpoint(run_path, dataset, method, seed)
                individual = tuples(summary["best_individual"]) if method != "RidgeCV" else None
                if method in VJM_METHODS:
                    X_train_scaled = data.X_train
                    y_train_scaled = data.y_train
                    evaluator = VJMEvaluator(
                        X_train_scaled, y_train_scaled, vicinal.X, vicinal,
                        tree_config, ridge_config, False,
                    )
                    evaluator.set_scalers(x_scaler, data.y_scaler)
                    model = evaluator.evaluate_one(individual).fit
                    train_scaled = model.predict_standardized_scaled(X_train_scaled)
                    predict_vicinal = model.predict_standardized_scaled(Xvic_scaled)
                    train_raw = model.predict(data.X_train_raw)
                    test_raw = data.y_scaler.inverse_transform(
                        model.predict_standardized_scaled(data.X_test).reshape(-1, 1)
                    ).ravel()
                    _check_r2(lambda _: train_raw, data, summary, "train")
                    _check_r2(lambda _: test_raw, data, summary, "test")
                elif method == "RidgeCV":
                    estimator = RidgeCV(
                        alphas=ridge_config.alphas, cv=LeaveOneOut(),
                        scoring="neg_mean_squared_error",
                    ).fit(data.X_train, data.y_train)
                    train_scaled = estimator.predict(data.X_train)
                    predict_vicinal = estimator.predict(Xvic_scaled)
                    train_raw = data.y_scaler.inverse_transform(
                        train_scaled.reshape(-1, 1)
                    ).ravel()
                    test_raw = data.y_scaler.inverse_transform(
                        estimator.predict(data.X_test).reshape(-1, 1)
                    ).ravel()
                    _check_r2(lambda _: train_raw, data, summary, "train")
                    _check_r2(lambda _: test_raw, data, summary, "test")
                else:
                    model = fit_individual(
                        individual, data.X_train_raw, data.y_train_raw,
                        ridge_config, tree_config,
                    )
                    train_raw = model.predict(data.X_train_raw)
                    test_raw = model.predict(X[test_indices])
                    train_features = constructed_features(
                        individual, data.X_train, tree_config.sqrt_mode
                    )
                    vicinal_features = constructed_features(
                        individual, Xvic_scaled, tree_config.sqrt_mode
                    )
                    if model.feature_scaler is not None:
                        train_features = model.feature_scaler.transform(train_features)
                        vicinal_features = model.feature_scaler.transform(vicinal_features)
                    train_scaled = model.ridge.predict(train_features)
                    predict_vicinal = model.ridge.predict(vicinal_features)
                    _check_r2(lambda _: train_raw, data, summary, "train")
                    _check_r2(lambda _: test_raw, data, summary, "test")
                vicinal_predictions = np.asarray(predict_vicinal).reshape(
                    vicinal.partners.shape
                )
                rows.append({
                    "dataset": dataset,
                    "group": group,
                    "seed": seed,
                    "method": method,
                    "common_jensen_gap": common_jensen_gap(
                        train_scaled, vicinal_predictions,
                        vicinal.partners, vicinal.lambdas,
                    ),
                })
    expected_count = len(datasets(config)) * len(config["seeds"]) * len(methods)
    if len(rows) != expected_count:
        raise ValueError("Common Jensen analysis did not produce every method/run pair")
    return pd.DataFrame(rows)
