"""Pilot-compatible data loading and outer train/test preparation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pmlb import fetch_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PMLB_REVISION = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
EXTENDED_PMLB_DATASETS = frozenset({
    "auto_insurance_losses", "auto_insurance_price", "first_principles_absorption",
    "first_principles_bode", "first_principles_hubble", "first_principles_ideal_gas",
    "first_principles_kepler", "first_principles_leavitt", "first_principles_newton",
    "first_principles_planck", "first_principles_rydberg", "first_principles_schechter",
    "first_principles_supernovae_zg", "first_principles_supernovae_zr",
    "first_principles_tully_fisher", "nikuradse_1", "nikuradse_2", "solar_flare",
})


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    y_scaler: StandardScaler
    y_min: float
    y_max: float
    X_train_raw: np.ndarray
    y_train_raw: np.ndarray

    def test_predictions(self, standardized_predictions):
        standardized = np.asarray(standardized_predictions).reshape(-1, 1)
        original = self.y_scaler.inverse_transform(standardized).ravel()
        return np.clip(original, self.y_min, self.y_max)


def fetch_pmlb_data(name):
    if name in EXTENDED_PMLB_DATASETS:
        base = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/{PMLB_REVISION}"
        frame = pd.read_csv(f"{base}/datasets/{name}/{name}.tsv.gz",
                            sep="\t", compression="gzip").dropna()
        return frame.drop(columns="target").to_numpy(), frame["target"].to_numpy()
    return fetch_data(name, return_X_y=True)


def split_indices(n_samples, seed):
    train_size = 100 if n_samples >= 200 else n_samples // 2
    return train_test_split(np.arange(n_samples), train_size=train_size, random_state=seed)


def split_dataset(X, y, seed, name="dataset"):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: data contains nonfinite values")
    train, test = split_indices(len(y), seed)
    X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    return Dataset(
        X_train=x_scaler.transform(X_train),
        X_test=x_scaler.transform(X_test),
        y_train=y_scaler.transform(y_train.reshape(-1, 1)).ravel(),
        y_test=y_test,
        y_scaler=y_scaler,
        y_min=float(y_train.min()),
        y_max=float(y_train.max()),
        X_train_raw=X_train,
        y_train_raw=y_train,
    )


def load_dataset(name, seed):
    return split_dataset(*fetch_pmlb_data(name), seed, name)
