"""Build the thesis dataset list from the pinned PMLB catalog."""

import argparse
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pmlb
import yaml

PMLB_VERSION = "1.0.1.post3"
EXPECTED_COUNT = 98
MAX_INSTANCES_EXCLUSIVE = 2000
ROOT = Path(__file__).resolve().parents[1]


def select_datasets(metadata, regression_names):
    required = {"dataset", "n_instances", "n_features", "task"}
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")
    if len(regression_names) != len(set(regression_names)):
        raise ValueError("Duplicate names in regression catalog")
    regression = metadata[metadata["dataset"].isin(regression_names)].copy()
    if regression["dataset"].duplicated().any():
        raise ValueError("Duplicate regression metadata entries")
    missing = set(regression_names) - set(regression["dataset"])
    if missing:
        raise ValueError(f"Missing regression metadata: {sorted(missing)}")
    if not regression["task"].eq("regression").all():
        raise ValueError("A regression catalog entry has a different task")
    for column in ("n_instances", "n_features"):
        values = pd.to_numeric(regression[column], errors="raise")
        if values.isna().any() or (values <= 0).any() or (values % 1 != 0).any():
            raise ValueError(f"Invalid {column} in regression metadata")
        regression[column] = values.astype("int64")
    selected = regression.loc[
        regression["n_instances"] < MAX_INSTANCES_EXCLUSIVE,
        ["dataset", "n_instances", "n_features"],
    ]
    return selected.sort_values("dataset", kind="stable").reset_index(drop=True)


def load_config(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or "datasets" not in config or (
        set(config) - {"datasets", "representation", "lexicase", "ridge", "shm"}
    ):
        raise ValueError("Config must contain datasets and only known sections")
    datasets = config["datasets"]
    if not isinstance(datasets, dict) or set(datasets) != {"metadata_path"}:
        raise ValueError("datasets must contain only metadata_path")
    metadata_path = datasets["metadata_path"]
    if metadata_path is not None and (
        not isinstance(metadata_path, str) or not metadata_path.strip()
    ):
        raise ValueError("metadata_path must be null or a nonempty path")
    return metadata_path


def load_catalog(metadata_path=None):
    installed = version("pmlb")
    if installed != PMLB_VERSION:
        raise RuntimeError(f"Expected pmlb=={PMLB_VERSION}, found {installed}")
    path = (ROOT / metadata_path if metadata_path is not None
            else Path(pmlb.__file__).parent / "all_summary_stats.tsv")
    metadata = pd.read_csv(path, sep="\t")
    return select_datasets(metadata, pmlb.regression_dataset_names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets.csv")
    args = parser.parse_args()
    selected = load_catalog(load_config(args.config))
    selected.to_csv(args.output, index=False, lineterminator="\n")
    print(f"PMLB {PMLB_VERSION}: {len(selected)} datasets with fewer than "
          f"{MAX_INSTANCES_EXCLUSIVE} instances; saved to {args.output}")
    if len(selected) != EXPECTED_COUNT:
        raise SystemExit(f"Expected {EXPECTED_COUNT} datasets; stopping without "
                         "altering the selected list.")


if __name__ == "__main__":
    main()
