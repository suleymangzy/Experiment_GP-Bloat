"""Aggregate complete runs and perform the preregistered exploratory analysis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from shm_gp.benchmark import ROOT, atomic_write
from shm_gp.runner import DEFAULT_CONFIG, datasets, load_config, make_jobs


RAW_COLUMNS = [
    "dataset", "group", "seed", "method", "train_r2", "test_r2", "gap",
    "avg_tree_size", "total_nodes", "time_s", "peak_mb",
]


def load_runs(config, raw_dir, config_path):
    rows = []
    data_hashes = {}
    for job in make_jobs(config, raw_dir, config_path):
        output = job["output"]
        checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if (not checkpoint["complete"] or checkpoint["fingerprint"] != summary["run_fingerprint"]
                or checkpoint["summary"] != summary):
            raise ValueError(f"Incomplete or mismatched checkpoint: {output}")
        if (summary["dataset"], summary["method"], summary["seed"]) != (
                job["dataset"], job["method"], job["seed"]):
            raise ValueError(f"Run identity mismatch: {output}")
        if summary["config"] != config:
            raise ValueError(f"Run configuration mismatch: {output}")
        name = job["dataset"]
        if name not in data_hashes:
            data_path = Path(raw_dir) / "datasets" / f"{name}.npz"
            data_hashes[name] = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if summary["versions"]["dataset_sha256"] != data_hashes[name]:
            raise ValueError(f"Run dataset fingerprint mismatch: {output}")
        row = {
            "dataset": job["dataset"], "group": job["group"], "seed": job["seed"],
            "method": job["method"], "train_r2": summary["train_r2"],
            "test_r2": summary["test_r2"], "gap": summary["gap"],
            "avg_tree_size": summary["mean_tree_size"], "total_nodes": summary["total_nodes"],
            "time_s": summary["elapsed_seconds"],
            "peak_mb": summary["peak_process_working_set_bytes"] / (1024 ** 2),
        }
        required = ("train_r2", "test_r2", "gap", "time_s", "peak_mb")
        if any(not np.isfinite(row[key]) for key in required):
            raise ValueError(f"Nonfinite run metric: {output}")
        if not np.isclose(row["gap"], row["train_r2"] - row["test_r2"]):
            raise ValueError(f"Inconsistent generalization gap: {output}")
        if job["method"] != config["reference"] and (
                not np.isfinite(row["avg_tree_size"]) or not np.isfinite(row["total_nodes"])
                or row["avg_tree_size"] <= 0 or row["total_nodes"] <= 0):
            raise ValueError(f"Missing GP size metric: {output}")
        rows.append(row)
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def holm(p_values):
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid p values")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(
        values[order] * np.arange(len(values), 0, -1)
    ))
    return adjusted


def signed_rank(differences):
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or not len(differences) or not np.isfinite(differences).all():
        raise ValueError("Differences must be a nonempty finite vector")
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 1.0, 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    effect = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
    p_value = float(wilcoxon(differences, zero_method="wilcox", correction=False,
                             alternative="two-sided", method="auto").pvalue)
    if not np.isfinite(p_value):
        raise ValueError("Wilcoxon returned a nonfinite p value")
    return p_value, effect


def summarize(raw, config):
    metrics = ["train_r2", "test_r2", "gap", "avg_tree_size", "total_nodes", "time_s", "peak_mb"]
    keys = ["dataset", "group", "method", "seed"]
    expected = {(dataset, group, method, seed)
                for dataset, group in datasets(config)
                for method in config["methods"] + [config["reference"]]
                for seed in config["seeds"]}
    actual = set(raw[keys].itertuples(index=False, name=None))
    if len(raw) != len(expected) or actual != expected:
        raise ValueError("Each dataset and method must have all seeds exactly once")
    summary = raw.groupby(["dataset", "group", "method"], as_index=False)[metrics].agg(
        ["median", "min", "max"]
    ).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    baseline = raw.loc[raw["method"] == "SHM-GP", ["dataset", "seed"] + metrics]
    paired = raw.merge(baseline, on=["dataset", "seed"], suffixes=("", "_shm"),
                       validate="many_to_one")
    for metric in metrics:
        paired[metric + "_difference"] = paired[metric] - paired[metric + "_shm"]
    paired = paired[["dataset", "group", "seed", "method"] +
                    [metric + "_difference" for metric in metrics]]

    gp = summary[summary["method"].isin(config["methods"])]
    friedman_rows, ranking_rows, test_frames = [], [], []
    for metric, direction in (("test_r2", -1), ("avg_tree_size", 1)):
        matrix = gp.pivot(index="dataset", columns="method", values=metric + "_median")
        matrix = matrix.loc[:, config["methods"]]
        if len(matrix) < 2 or not np.isfinite(matrix.to_numpy()).all():
            raise ValueError(f"Insufficient complete dataset medians for {metric}")
        values = matrix.to_numpy()
        all_tied = np.all(values == values[:, :1])
        if all_tied:
            statistic, p_value, effect, status = None, None, None, "undefined_all_tied"
        else:
            statistic, p_value = friedmanchisquare(*(matrix[method].to_numpy() for method in matrix))
            if not np.isfinite(statistic) or not np.isfinite(p_value):
                raise ValueError(f"Friedman test is undefined for {metric}")
            effect = statistic / (len(matrix) * (len(matrix.columns) - 1))
            status = "ok"
        friedman_rows.append({
            "metric": metric, "datasets": len(matrix), "methods": len(matrix.columns),
            "statistic": statistic, "p_value": p_value, "kendall_w": effect, "status": status,
        })
        ranks = np.array([rankdata(direction * row, method="average")
                          for row in matrix.to_numpy()])
        ranking_rows.extend({"metric": metric, "method": method, "mean_rank": mean_rank}
                            for method, mean_rank in zip(matrix.columns, ranks.mean(axis=0)))
        comparisons = []
        for method in config["methods"]:
            if method == "SHM-GP":
                continue
            p, effect = signed_rank(matrix[method].to_numpy() - matrix["SHM-GP"].to_numpy())
            comparisons.append({"metric": metric, "method": method, "p_value": p,
                                "rank_biserial": effect})
        frame = pd.DataFrame(comparisons)
        frame["p_holm"] = holm(frame["p_value"])
        test_frames.append(frame)
    friedman = pd.DataFrame(friedman_rows)
    rankings = pd.DataFrame(ranking_rows)
    tests = pd.concat(test_frames, ignore_index=True)
    group = summary.groupby(["group", "method"], as_index=False)["test_r2_median"].agg(
        ["median", "min", "max"]
    ).reset_index()
    ridge = paired.loc[paired["method"] == config["reference"]].copy()
    return summary, paired, group, friedman, rankings, tests, ridge


def save_table(path, frame):
    atomic_write(path, frame.to_csv(index=False, lineterminator="\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = load_config(args.config)
    raw = load_runs(config, args.results / "raw", args.config)
    tables = summarize(raw, config)
    output = args.results / "tables"
    output.mkdir(parents=True, exist_ok=True)
    save_table(args.results / "raw" / "runs.csv", raw)
    names = ("dataset_summary", "paired_differences", "group_descriptive",
             "friedman", "ranks", "wilcoxon_holm", "ridge_comparison")
    for name, frame in zip(names, tables):
        save_table(output / f"{name}.csv", frame)


if __name__ == "__main__":
    main()
