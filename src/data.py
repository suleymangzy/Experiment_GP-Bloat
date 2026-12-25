"""Dataset loading and reproducible train/test partitioning."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from pmlb import fetch_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "192_vineyard", "210_cloud", "228_elusage", "505_tecator",
    "547_no2", "666_rmftsa_ladata", "1027_ESL", "1028_SWD",
)


@dataclass
class Split:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    split_hash: str


def load_dataset(name):
    frame = fetch_data(name, local_cache_dir=str(ROOT / "data_cache"))
    if "target" not in frame or len(frame) > 2000:
        raise ValueError(f"{name}: missing target or exceeds 2000 samples")
    x = frame.drop(columns="target").to_numpy(dtype=np.float64)
    y = frame["target"].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite dataset values")
    return x, y


def make_split(x, y, seed):
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed, shuffle=True
    )
    digest = sha256()
    for indices in (train, test):
        digest.update(np.asarray([len(indices)], dtype="<i8").tobytes())
        digest.update(np.asarray(indices, dtype="<i8").tobytes())
    scaler = StandardScaler().fit(x[train])
    return Split(scaler.transform(x[train]), scaler.transform(x[test]),
                 y[train].copy(), y[test].copy(), digest.hexdigest())
