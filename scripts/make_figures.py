"""Generate the three V2.1 analysis figures from derived run summaries."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
CACHE_DUPLICATE = "VJM-GP+Cache"


def load_inputs(results, config_path):
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    datasets = [name for names in config["datasets"].values() for name in names]
    methods = config["methods"]
    reference = config["reference"]
    seeds = config["seeds"]
    raw = pd.read_csv(results / "raw" / "runs.csv")
    keys = ["dataset", "method", "seed"]
    expected = {(dataset, method, seed) for dataset in datasets
                for method in methods + [reference] for seed in seeds}
    if len(raw) != len(expected) or set(raw[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("runs.csv does not contain the complete configured experiment")
    if not np.isfinite(raw["test_r2"]).all():
        raise ValueError("runs.csv contains a nonfinite test R2")
    gp = raw[raw["method"].isin(methods)]
    if not np.isfinite(gp["avg_tree_size"]).all() or (gp["avg_tree_size"] <= 0).any():
        raise ValueError("runs.csv contains an invalid GP tree size")
    independent = raw[raw["method"] != CACHE_DUPLICATE]["independent_jensen_gap"]
    if not np.isfinite(independent).all():
        raise ValueError("runs.csv contains an invalid independent Jensen gap")
    return config, datasets, methods, reference, raw


def dataset_axes():
    return plt.subplots(4, 2, figsize=(15, 17))


def save_figures(results, datasets, methods, reference, raw):
    if len(datasets) != 8 or len(methods) != 10:
        raise ValueError("The figure layout requires eight datasets and ten configured GP methods")
    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    performance_methods = [method for method in methods if method != CACHE_DUPLICATE]
    colors = dict(zip(performance_methods + [reference], plt.get_cmap("tab10").colors))
    colors[CACHE_DUPLICATE] = colors["VJM-GP"]
    summary = raw.groupby(["dataset", "method"], sort=False).agg(
        test_median=("test_r2", "median"), test_min=("test_r2", "min"),
        test_max=("test_r2", "max"), tree_median=("avg_tree_size", "median"),
        jensen_median=("independent_jensen_gap", "median"),
        jensen_min=("independent_jensen_gap", "min"),
        jensen_max=("independent_jensen_gap", "max"),
    )

    fig, axes = dataset_axes()
    order = methods + [reference]
    for ax, dataset in zip(axes.flat, datasets):
        for index, method in enumerate(order):
            row = summary.loc[(dataset, method)]
            ax.errorbar(
                row.test_median, index,
                xerr=[[row.test_median - row.test_min], [row.test_max - row.test_median]],
                fmt="x" if method == CACHE_DUPLICATE else "o",
                color=colors[method], capsize=3, markersize=4,
            )
        ax.set_yticks(range(len(order)), order)
        ax.invert_yaxis()
        ax.set_title(dataset)
        ax.set_xlabel("Test R²")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Test R²: beş tohumun medyanı ve aralığı", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output / "test_r2.png", dpi=160)
    plt.close(fig)

    fig, axes = dataset_axes()
    for ax, dataset in zip(axes.flat, datasets):
        for method in performance_methods:
            row = summary.loc[(dataset, method)]
            ax.scatter(row.tree_median, row.test_median, color=colors[method], s=45)
        ax.set_title(dataset)
        ax.set_xlabel("Ortalama ağaç boyutu (düğüm)")
        ax.set_ylabel("Test R²")
        ax.grid(alpha=0.25)
    handles = [
        Line2D([0], [0], marker="o", color=colors[method], linestyle="None", label=method)
        for method in performance_methods
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4)
    fig.suptitle("Boyut ve test R²: veri kümesi başına tohum medyanları", fontsize=16)
    fig.tight_layout(rect=(0, 0.065, 1, 0.97))
    fig.savefig(output / "size_vs_test_r2.png", dpi=160)
    plt.close(fig)

    jensen_methods = performance_methods + [reference]
    fig, axes = dataset_axes()
    for ax, dataset in zip(axes.flat, datasets):
        for index, method in enumerate(jensen_methods):
            row = summary.loc[(dataset, method)]
            ax.errorbar(
                row.jensen_median, index,
                xerr=[[row.jensen_median - row.jensen_min],
                      [row.jensen_max - row.jensen_median]],
                fmt="o", color=colors[method], capsize=3, markersize=4,
            )
        ax.set_yticks(range(len(jensen_methods)), jensen_methods)
        ax.invert_yaxis()
        ax.set_title(dataset)
        ax.set_xlabel("Bağımsız Jensen açığı")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Bağımsız Jensen açığı: beş tohumun medyanı ve aralığı", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output / "jensen_gap.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results_v2_1")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    args = parser.parse_args()
    if args.results.resolve() != (ROOT / "results_v2_1").resolve():
        raise ValueError("Figure output must use results_v2_1")
    _, datasets, methods, reference, raw = load_inputs(args.results, args.config)
    save_figures(args.results, datasets, methods, reference, raw)


if __name__ == "__main__":
    main()
