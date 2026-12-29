"""Outer-training-only preprocessing and closed-form Ridge LOOCV."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler

from shm_repro.trees import evaluate


@dataclass(frozen=True)
class RidgeConfig:
    alphas: tuple
    standardize_constructed_features: bool

    def __post_init__(self):
        if not self.alphas or any(
            isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not np.isfinite(alpha) or alpha <= 0
            for alpha in self.alphas
        ):
            raise ValueError("alphas must be a nonempty sequence of positive finite numbers")
        if type(self.standardize_constructed_features) is not bool:
            raise ValueError("standardize_constructed_features must be boolean")


def load_ridge_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("ridge"), dict):
        raise ValueError("Missing ridge configuration")
    values = config["ridge"].copy()
    if not isinstance(values.get("alphas"), list):
        raise ValueError("alphas must be a list")
    values["alphas"] = tuple(values["alphas"])
    try:
        return RidgeConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid ridge configuration: {error}") from error


@dataclass(frozen=True)
class RidgeFit:
    alpha: float
    coefficients: np.ndarray
    intercept: float
    loocv_squared_errors: np.ndarray

    @property
    def mean_loocv_mse(self):
        return float(np.mean(self.loocv_squared_errors))

    def predict(self, x):
        return x @ self.coefficients + self.intercept


def fit_ridge_loocv(x, y, alphas):
    """Fit Ridge with unpenalized intercept; x and y are already preprocessed."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1
            or y.ndim != 1 or len(y) != len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Ridge requires finite 2D features and matching 1D targets")
    config = RidgeConfig(tuple(alphas), True)
    alpha_array = np.asarray(config.alphas, dtype=float)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    centered_x, centered_y = x - x_mean, y - y_mean
    u, s, vt = np.linalg.svd(centered_x, full_matrices=False)
    projection = u.T @ centered_y
    squared_s = s * s
    weights = squared_s[:, None] / (squared_s[:, None] + alpha_array)
    residuals = centered_y[:, None] - u @ (weights * projection[:, None])
    leverage = 1.0 / len(y) + (u * u) @ weights
    denominator = 1.0 - leverage
    if np.any(denominator <= 16 * np.finfo(float).eps):
        raise FloatingPointError("Ridge LOOCV leverage is too close to one")
    errors = (residuals / denominator) ** 2
    if not np.isfinite(errors).all():
        raise FloatingPointError("Ridge LOOCV produced non-finite errors")
    index = int(np.argmin(errors.mean(axis=0)))
    alpha = float(alpha_array[index])
    coefficients = vt.T @ (s / (squared_s + alpha) * projection)
    intercept = float(y_mean - x_mean @ coefficients)
    return RidgeFit(alpha, coefficients, intercept, errors[:, index].copy())


def constructed_features(individual, x, sqrt_mode):
    if not individual:
        raise ValueError("An individual must contain at least one tree")
    return np.column_stack([evaluate(tree, x, sqrt_mode) for tree in individual])


@dataclass(frozen=True)
class FittedIndividual:
    individual: tuple
    input_scaler: StandardScaler
    target_scaler: StandardScaler
    feature_scaler: StandardScaler | None
    ridge: RidgeFit
    sqrt_mode: str

    def predict(self, x):
        scaled_x = self.input_scaler.transform(x)
        features = constructed_features(self.individual, scaled_x, self.sqrt_mode)
        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)
        prediction = self.ridge.predict(features)
        return self.target_scaler.inverse_transform(prediction.reshape(-1, 1)).ravel()


def fit_individual(individual, x_train, y_train, ridge_config, tree_config):
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if (x_train.ndim != 2 or x_train.shape[0] < 2 or x_train.shape[1] < 1
            or y_train.ndim != 1 or len(y_train) != len(x_train)
            or not np.isfinite(x_train).all() or not np.isfinite(y_train).all()):
        raise ValueError("Training data must contain finite features and matching targets")
    input_scaler = StandardScaler().fit(x_train)
    target_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    scaled_x = input_scaler.transform(x_train)
    scaled_y = target_scaler.transform(y_train.reshape(-1, 1)).ravel()
    features = constructed_features(individual, scaled_x, tree_config.sqrt_mode)
    feature_scaler = None
    if ridge_config.standardize_constructed_features:
        feature_scaler = StandardScaler().fit(features)
        features = feature_scaler.transform(features)
    ridge = fit_ridge_loocv(features, scaled_y, ridge_config.alphas)
    return FittedIndividual(tuple(individual), input_scaler, target_scaler, feature_scaler,
                            ridge, tree_config.sqrt_mode)


def select_best_individual(fitted_individuals):
    if not fitted_individuals:
        raise ValueError("Cannot select from an empty collection")
    return min(fitted_individuals, key=lambda model: model.ridge.mean_loocv_mse)
