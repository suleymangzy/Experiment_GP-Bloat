"""Aggregate complete runs and perform the preregistered exploratory analysis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from shm_gp.benchmark import ROOT, atomic_write
from shm_gp.common_jensen import calculate_common_jensen
from shm_gp.runner import (
    DEFAULT_CONFIG, DEFAULT_RESULTS, datasets, ensure_v2_results_path, load_config, make_jobs,
)


RAW_COLUMNS = [
    "dataset", "group", "seed", "method", "train_r2", "test_r2", "train_test_gap",
    "avg_tree_size", "total_nodes", "time_s", "peak_mb",
    "cache_hit_rate_pct", "cache_speedup_pct",
]
ANALYSIS_METRICS = (
    "test_r2", "train_test_gap", "avg_tree_size", "total_nodes",
    "common_jensen_gap", "time_s",
)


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
            "test_r2": summary["test_r2"], "train_test_gap": summary["gap"],
            "avg_tree_size": summary["mean_tree_size"], "total_nodes": summary["total_nodes"],
            "time_s": summary["elapsed_seconds"],
            "peak_mb": summary["peak_process_working_set_bytes"] / (1024 ** 2),
            "cache_hit_rate_pct": summary.get("tree_cache_hit_rate_pct"),
            "cache_speedup_pct": None,
        }
        required = ("train_r2", "test_r2", "train_test_gap", "time_s", "peak_mb")
        if any(not np.isfinite(row[key]) for key in required):
            raise ValueError(f"Nonfinite run metric: {output}")
        if not np.isclose(row["train_test_gap"], row["train_r2"] - row["test_r2"]):
            raise ValueError(f"Inconsistent generalization gap: {output}")
        if job["method"] != config["reference"] and (
                not np.isfinite(row["avg_tree_size"]) or not np.isfinite(row["total_nodes"])
                or row["avg_tree_size"] <= 0 or row["total_nodes"] <= 0):
            raise ValueError(f"Missing GP size metric: {output}")
        if job["method"] == "VJM-GP+Cache" and (
                row["cache_hit_rate_pct"] is None
                or not np.isfinite(row["cache_hit_rate_pct"])
                or not 0 <= row["cache_hit_rate_pct"] <= 100):
            raise ValueError(f"Missing VJM tree-cache hit rate: {output}")
        rows.append(row)
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _append_cache_speedup(raw):
    speed = raw.loc[raw["method"].isin(("VJM-GP", "VJM-GP+Cache")),
                    ["dataset", "seed", "method", "time_s"]]
    wide = speed.pivot(index=["dataset", "seed"], columns="method", values="time_s")
    if set(wide.columns) != {"VJM-GP", "VJM-GP+Cache"} or wide.isna().any().any():
        raise ValueError("Both VJM methods must have matching timed runs")
    if np.any(wide["VJM-GP"] <= 0):
        raise ValueError("VJM-GP elapsed times must be positive")
    speedup = ((wide["VJM-GP"] - wide["VJM-GP+Cache"]) / wide["VJM-GP"] * 100)
    speedup = speedup.rename("cache_speedup_pct").reset_index()
    mask = raw["method"] == "VJM-GP+Cache"
    values = raw.loc[mask, ["dataset", "seed"]].merge(
        speedup, on=["dataset", "seed"], validate="one_to_one"
    )
    raw.loc[mask, "cache_speedup_pct"] = values["cache_speedup_pct"].to_numpy()
    return raw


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
    if ("common_jensen_gap" not in raw
            or not np.isfinite(raw["common_jensen_gap"].to_numpy(dtype=float)).all()):
        raise ValueError("Every method/run must have a finite common Jensen gap")
    metrics = ["train_r2", *ANALYSIS_METRICS, "peak_mb"]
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
    friedman_rows, ranking_rows = [], []
    for metric, direction in (("test_r2", -1), ("avg_tree_size", 1),
                              ("common_jensen_gap", 1), ("time_s", 1)):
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
    tests = []

    def compare(family, baseline, comparator, metric, wide):
        p_value, effect = signed_rank(wide[comparator] - wide[baseline])
        tests.append({
            "family": family, "baseline": baseline, "comparator": comparator,
            "metric": metric, "n_datasets": len(wide), "p_value": p_value,
            "rank_biserial": effect,
        })

    vjm_metrics = ("test_r2", "avg_tree_size", "common_jensen_gap", "time_s")
    shm_metrics = ("test_r2", "avg_tree_size", "common_jensen_gap", "time_s")
    for metric in vjm_metrics:
        methods = [method for method in config["methods"] + [config["reference"]]
                   if method != "VJM-GP" and not (
                       metric == "avg_tree_size" and method == config["reference"])]
        values = summary.pivot(index="dataset", columns="method", values=metric + "_median")
        for method in methods:
            compare("VJM-GP_vs_others", "VJM-GP", method, metric, values)
    gp_methods = config["methods"]
    for metric in shm_metrics:
        values = summary.pivot(index="dataset", columns="method", values=metric + "_median")
        for method in gp_methods:
            if method != "SHM-GP":
                compare("SHM-GP_vs_GP", "SHM-GP", method, metric, values)

    paired_vjm = raw.loc[raw["method"].isin(("VJM-GP", "VJM-GP+Cache"))].pivot(
        index=["dataset", "seed"], columns="method", values="test_r2"
    )
    bitwise_equal = bool(np.array_equal(
        paired_vjm["VJM-GP"].to_numpy(), paired_vjm["VJM-GP+Cache"].to_numpy()
    ))
    if not bitwise_equal:
        raise ValueError("VJM-GP and VJM-GP+Cache test_r2 values are not bitwise equal")
    for metric in ("time_s", "test_r2"):
        values = summary.loc[summary["method"].isin(("VJM-GP", "VJM-GP+Cache"))].pivot(
            index="dataset", columns="method", values=metric + "_median"
        )
        compare("VJM-GP_vs_Cache", "VJM-GP", "VJM-GP+Cache", metric, values)

    tests = pd.DataFrame(tests)
    tests["bitwise_equal"] = None
    tests.loc[
        (tests["family"] == "VJM-GP_vs_Cache") & (tests["metric"] == "test_r2"),
        "bitwise_equal",
    ] = bitwise_equal
    tests["p_holm"] = tests.groupby(["family", "metric"])["p_value"].transform(
        lambda values: holm(values.to_numpy())
    )
    tests["mean_cache_speedup_pct"] = None
    speedup = raw.loc[raw["method"] == "VJM-GP+Cache", "cache_speedup_pct"].mean()
    tests.loc[tests["family"] == "VJM-GP_vs_Cache", "mean_cache_speedup_pct"] = speedup
    friedman = pd.DataFrame(friedman_rows)
    rankings = pd.DataFrame(ranking_rows)
    group = raw.groupby(["group", "method"], as_index=False)[list(ANALYSIS_METRICS)].agg(
        ["median", "min", "max"]
    ).reset_index()
    ridge = paired.loc[paired["method"] == config["reference"]].copy()
    return summary, paired, group, friedman, rankings, tests, ridge


def save_table(path, frame):
    atomic_write(path, frame.to_csv(index=False, lineterminator="\n"))


def render_report(raw, summary, friedman, rankings, tests):
    methods = sorted(raw["method"].unique())
    method_table = summary.groupby("method", as_index=False)[
        ["test_r2_median", "train_test_gap_median", "common_jensen_gap_median", "time_s_median"]
    ].mean().set_index("method").reindex(methods)
    lines = [
        "# V2 ana deney raporu",
        "",
        f"Tamamlanan koşu sayısı: **{len(raw)}**; yöntem sayısı: **{len(methods)}**.",
        "",
        "Aşağıdaki değerler veri kümesi içindeki tohum medyanlarının yöntemler "
        "üzerinden ortalamasıdır; ham koşu sonuçları `raw/runs.csv` içindedir.",
        "",
        "| Yöntem | Test R² | Eğitim-test farkı | Ortak Jensen açığı | Süre (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, row in method_table.iterrows():
        lines.append(
            f"| {method} | {row['test_r2_median']:.6g} | "
            f"{row['train_test_gap_median']:.6g} | "
            f"{row['common_jensen_gap_median']:.6g} | {row['time_s_median']:.6g} |"
        )
    lines.extend(["", "## Friedman testleri", "",
                  "| Ölçüt | GP yöntemi | χ² | p | Kendall W | Durum |",
                  "|---|---:|---:|---:|---:|---|"])
    for _, row in friedman.iterrows():
        statistic = "" if pd.isna(row["statistic"]) else f"{row['statistic']:.6g}"
        p_value = "" if pd.isna(row["p_value"]) else f"{row['p_value']:.6g}"
        effect = "" if pd.isna(row["kendall_w"]) else f"{row['kendall_w']:.6g}"
        lines.append(
            f"| {row['metric']} | {row['methods']} | {statistic} | {p_value} | "
            f"{effect} | {row['status']} |"
        )
    lines.extend(["", "## GP kesitinde ortalama sıralar", "",
                  "| Ölçüt | Yöntem | Ortalama sıra |",
                  "|---|---|---:|"])
    for _, row in rankings.iterrows():
        lines.append(f"| {row['metric']} | {row['method']} | {row['mean_rank']:.6g} |")
    vjm_cache = raw[raw["method"] == "VJM-GP+Cache"]
    exact = tests.loc[
        (tests["family"] == "VJM-GP_vs_Cache") & (tests["metric"] == "test_r2"),
        "bitwise_equal",
    ]
    lines.extend([
        "",
        "## Önbellek ve ikili testler",
        "",
        f"VJM-GP+Cache ortalama ağaç cache isabet oranı: "
        f"{vjm_cache['cache_hit_rate_pct'].mean():.3f}%; "
        f"VJM-GP'ye göre ortalama hızlanma: "
        f"{vjm_cache['cache_speedup_pct'].mean():.3f}%.",
        f"VJM-GP / VJM-GP+Cache test R² bit-eşitliği: "
        f"**{bool(exact.iloc[0]) if len(exact) else False}**.",
        "",
        f"Holm düzeltmesinden sonra p < 0,05 olan karşılaştırma sayısı: "
        f"{int((tests['p_holm'] < 0.05).sum())} / {len(tests)}.",
        "İstatistiksel karşılaştırmalar keşifseldir; anlamlılık yokluğu "
        "eşdeğerlik veya genellemenin korunduğu anlamına gelmez.",
        "",
        "Tüm tablolar `tables/` altında; tasarım ve sınırlılıklar "
        "`../docs/PROTOCOL.md` içindedir.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    ensure_v2_results_path(args.results)
    config = load_config(args.config)
    raw = load_runs(config, args.results / "raw", args.config)
    jensen = calculate_common_jensen(config, args.results / "raw", args.config)
    raw = raw.merge(jensen, on=["dataset", "group", "seed", "method"],
                    validate="one_to_one")
    raw = _append_cache_speedup(raw)
    tables = summarize(raw, config)
    output = args.results / "tables"
    output.mkdir(parents=True, exist_ok=True)
    save_table(args.results / "raw" / "runs.csv", raw)
    names = ("dataset_summary", "paired_differences", "group_descriptive",
             "friedman", "ranks", "wilcoxon_holm", "ridge_comparison")
    for name, frame in zip(names, tables):
        save_table(output / f"{name}.csv", frame)
    atomic_write(
        args.results / "REPORT_V2.md",
        render_report(raw, tables[0], tables[3], tables[4], tables[5]),
    )


if __name__ == "__main__":
    main()
