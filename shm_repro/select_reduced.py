"""Select a reproducible, size-stratified subset without using outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shm_repro.datasets import ROOT


def select_reduced(catalog, seed=0):
    required = {"dataset", "n_instances", "n_features"}
    if not required.issubset(catalog.columns) or len(catalog) != 98:
        raise ValueError("Expected the 98-dataset catalog with instance and feature counts")
    if catalog["dataset"].isna().any() or catalog["dataset"].duplicated().any():
        raise ValueError("Dataset names must be nonempty and unique")
    for column in ("n_instances", "n_features"):
        numeric = pd.to_numeric(catalog[column], errors="raise")
        if numeric.isna().any() or (numeric <= 0).any() or (numeric % 1 != 0).any():
            raise ValueError(f"Invalid {column}")
    ordered = catalog.loc[:, ["dataset", "n_instances", "n_features"]].sort_values(
        ["n_instances", "dataset"], kind="stable"
    ).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    selected = []
    for number, positions in enumerate(np.array_split(np.arange(len(ordered)), 4), start=1):
        chosen = np.sort(rng.choice(positions, size=5, replace=False))
        group = ordered.iloc[chosen].copy()
        group.insert(0, "stratum", number)
        selected.append(group)
    return pd.concat(selected, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "datasets.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results_thesis" / "reduced_replication" / "datasets.csv")
    args = parser.parse_args()
    result = select_reduced(pd.read_csv(args.catalog), args.seed)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, lineterminator="\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
