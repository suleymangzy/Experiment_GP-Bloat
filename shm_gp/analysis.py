"""Aggregate complete runs and perform the preregistered exploratory analysis."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from shm_gp.benchmark import ROOT, atomic_write
from shm_gp.common_jensen import calculate_common_jensen
from shm_gp.independent_jensen import calculate_independent_jensen
from shm_gp.runner import (
    DEFAULT_CONFIG, DEFAULT_RESULTS, datasets, load_config, make_jobs,
)


RAW_COLUMNS = [
    "dataset", "group", "seed", "method", "train_r2", "test_r2", "train_test_gap",
    "avg_tree_size", "total_nodes", "time_s", "peak_mb",
    "cache_hit_rate_pct", "cache_time_reduction_pct", "cache_speed_ratio",
]
ANALYSIS_METRICS = (
    "test_r2", "train_test_gap", "avg_tree_size", "total_nodes",
    "common_jensen_gap", "independent_jensen_gap", "time_s", "peak_mb",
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
            "cache_time_reduction_pct": None,
            "cache_speed_ratio": None,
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


def _append_cache_metrics(raw):
    speed = raw.loc[raw["method"].isin(("VJM-GP", "VJM-GP+Cache")),
                    ["dataset", "seed", "method", "time_s"]]
    wide = speed.pivot(index=["dataset", "seed"], columns="method", values="time_s")
    if set(wide.columns) != {"VJM-GP", "VJM-GP+Cache"} or wide.isna().any().any():
        raise ValueError("Both VJM methods must have matching timed runs")
    if np.any(wide.to_numpy() <= 0):
        raise ValueError("VJM elapsed times must be positive")
    values = pd.DataFrame({
        "cache_time_reduction_pct": 100 * (
            1 - wide["VJM-GP+Cache"] / wide["VJM-GP"]
        ),
        "cache_speed_ratio": wide["VJM-GP"] / wide["VJM-GP+Cache"],
    }).reset_index()
    mask = raw["method"] == "VJM-GP+Cache"
    values = raw.loc[mask, ["dataset", "seed"]].merge(
        values, on=["dataset", "seed"], validate="one_to_one"
    )
    raw.loc[mask, ["cache_time_reduction_pct", "cache_speed_ratio"]] = values[
        ["cache_time_reduction_pct", "cache_speed_ratio"]
    ].to_numpy()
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
    metrics = ["train_r2", *ANALYSIS_METRICS]
    keys = ["dataset", "group", "method", "seed"]
    expected = {(dataset, group, method, seed)
                for dataset, group in datasets(config)
                for method in config["methods"] + [config["reference"]]
                for seed in config["seeds"]}
    actual = set(raw[keys].itertuples(index=False, name=None))
    if len(raw) != len(expected) or actual != expected:
        raise ValueError("Each dataset and method must have all seeds exactly once")
    independent_methods = [
        method for method in config["methods"] if method != "VJM-GP+Cache"
    ] + [config["reference"]]
    independent = raw.loc[raw["method"].isin(independent_methods), "independent_jensen_gap"]
    if len(independent) != len(raw) - len(config["seeds"]) * len(datasets(config)) or (
            not np.isfinite(independent.to_numpy(dtype=float)).all()):
        raise ValueError("Independent Jensen gaps must cover every nonduplicate method/run")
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

    gp_methods = [method for method in config["methods"] if method != "VJM-GP+Cache"]
    all_gp_methods = config["methods"]
    friedman_rows, ranking_rows = [], []
    for metric, direction in (
            ("test_r2", -1), ("train_test_gap", 1), ("avg_tree_size", 1),
            ("common_jensen_gap", 1), ("independent_jensen_gap", 1),
            ("time_s", 1), ("peak_mb", 1)):
        methods = all_gp_methods if metric in ("time_s", "peak_mb") else gp_methods
        matrix = summary.pivot(index="dataset", columns="method", values=metric + "_median")
        matrix = matrix.loc[:, methods]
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
            "metric": metric, "n_datasets": len(wide),
            "n_runs": len(wide) * len(config["seeds"]), "p_value": p_value,
            "rank_biserial": effect,
        })

    vjm_metrics = (
        "test_r2", "train_test_gap", "avg_tree_size", "common_jensen_gap",
        "independent_jensen_gap", "time_s", "peak_mb",
    )
    shm_metrics = vjm_metrics
    for metric in vjm_metrics:
        methods = [method for method in independent_methods
                   if method != "VJM-GP" and not (
                       metric == "avg_tree_size" and method == config["reference"])]
        values = summary.pivot(index="dataset", columns="method", values=metric + "_median")
        for method in methods:
            compare("VJM-GP_vs_others", "VJM-GP", method, metric, values)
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
    expected_pairs = len(datasets(config)) * len(config["seeds"])
    if len(paired_vjm) != expected_pairs:
        raise ValueError("VJM methods must have all paired runs")
    tests.append({
        "family": "VJM-GP_vs_Cache", "baseline": "VJM-GP",
        "comparator": "VJM-GP+Cache", "metric": "test_r2",
        "n_datasets": len(datasets(config)), "n_runs": expected_pairs,
        "p_value": np.nan, "rank_biserial": np.nan,
    })
    for metric in ("time_s", "peak_mb"):
        values = summary.loc[
            summary["method"].isin(("VJM-GP", "VJM-GP+Cache"))
        ].pivot(
            index="dataset", columns="method", values=metric + "_median"
        )
        compare("VJM-GP_vs_Cache", "VJM-GP", "VJM-GP+Cache", metric, values)

    tests = pd.DataFrame(tests)
    tests["bitwise_equal"] = None
    tests.loc[
        (tests["family"] == "VJM-GP_vs_Cache") & (tests["metric"] == "test_r2"),
        "bitwise_equal",
    ] = bitwise_equal
    tests["p_holm"] = np.nan
    valid_tests = tests.loc[tests["p_value"].notna()]
    tests.loc[valid_tests.index, "p_holm"] = valid_tests.groupby(
        ["family", "metric"]
    )["p_value"].transform(lambda values: holm(values.to_numpy()))
    friedman = pd.DataFrame(friedman_rows)
    rankings = pd.DataFrame(ranking_rows)
    group = raw.groupby(["group", "method"], as_index=False)[list(ANALYSIS_METRICS)].agg(
        ["median", "min", "max"]
    ).reset_index()
    ridge = paired.loc[paired["method"] == config["reference"]].copy()
    return summary, paired, group, friedman, rankings, tests, ridge


def save_table(path, frame):
    atomic_write(path, frame.to_csv(index=False, lineterminator="\n"))


def render_report(raw, summary, friedman, rankings, tests, analysis_commit):
    methods = sorted(raw["method"].unique())
    method_table = summary.groupby("method", as_index=False)[
        ["test_r2_median", "train_test_gap_median", "avg_tree_size_median",
         "common_jensen_gap_median", "independent_jensen_gap_median",
         "time_s_median", "peak_mb_median"]
    ].mean().set_index("method").reindex(methods)
    test_ranks = rankings.loc[rankings["metric"] == "test_r2"].set_index("method")["mean_rank"]
    size_ranks = rankings.loc[
        rankings["metric"] == "avg_tree_size"
    ].set_index("method")["mean_rank"]
    lines = [
        "# V2.1 analiz raporu",
        "",
        f"Analiz kodu commit kimliği: `{analysis_commit}`.",
        "",
        f"Tamamlanan koşu sayısı: **{len(raw)}**; yöntem sayısı: **{len(methods)}**.",
        "",
        "Tablodaki ölçümler, her veri kümesindeki beş tohumun medyanlarının "
        "sekiz veri kümesi üzerinden ortalamasıdır. `VJM-GP+Cache` aynı modeli "
        "ürettiğinden performans sıralamalarına ve performans testlerine "
        "katılmamıştır; bağımsız Jensen değeri bu yöntem için hesaplanmamıştır.",
        "",
        "| Yöntem | Test R² | R² sırası | Eğitim-test farkı | Ortak Jensen | Bağımsız Jensen | Ağaç boyutu | Boyut sırası | Süre (s) | Tepe bellek (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in method_table.iterrows():
        test_rank = test_ranks.get(method)
        size_rank = size_ranks.get(method)
        fmt = lambda value: "—" if pd.isna(value) else f"{value:.6g}"
        lines.append(
            f"| {method} | {fmt(row['test_r2_median'])} | {fmt(test_rank)} | "
            f"{fmt(row['train_test_gap_median'])} | "
            f"{fmt(row['common_jensen_gap_median'])} | "
            f"{fmt(row['independent_jensen_gap_median'])} | "
            f"{fmt(row['avg_tree_size_median'])} | {fmt(size_rank)} | "
            f"{fmt(row['time_s_median'])} | {fmt(row['peak_mb_median'])} |"
        )

    by_dataset = summary.pivot(index="dataset", columns="method", values=[
        "test_r2_median", "train_test_gap_median", "avg_tree_size_median",
        "common_jensen_gap_median", "independent_jensen_gap_median",
    ])
    lines.extend([
        "",
        "## SHM-GP ve VJM-GP: veri kümesi bazında",
        "",
        "| Veri kümesi | Test R² (SHM−VJM) | Eğitim-test farkı (SHM−VJM) | Ağaç boyutu (SHM−VJM) | Ortak Jensen (SHM−VJM) | Bağımsız Jensen (SHM−VJM) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for dataset in by_dataset.index:
        differences = [
            by_dataset.loc[dataset, (metric, "SHM-GP")]
            - by_dataset.loc[dataset, (metric, "VJM-GP")]
            for metric in (
                "test_r2_median", "train_test_gap_median", "avg_tree_size_median",
                "common_jensen_gap_median", "independent_jensen_gap_median",
            )
        ]
        lines.append(
            f"| {dataset} | " + " | ".join(f"{value:.6g}" for value in differences) + " |"
        )

    shm_vjm_metrics = (
        "test_r2", "train_test_gap", "avg_tree_size",
        "common_jensen_gap", "independent_jensen_gap",
    )
    metric_labels = {
        "test_r2": "Test R²",
        "train_test_gap": "Eğitim-test farkı",
        "avg_tree_size": "Ağaç boyutu",
        "common_jensen_gap": "Ortak Jensen",
        "independent_jensen_gap": "Bağımsız Jensen",
    }
    shm_vjm_tests = tests[
        (tests["family"] == "SHM-GP_vs_GP")
        & (tests["comparator"] == "VJM-GP")
        & tests["metric"].isin(shm_vjm_metrics)
    ].set_index("metric")
    lines.extend([
        "",
        "## SHM-GP - VJM-GP Wilcoxon karşılaştırmaları",
        "",
        "Aşağıdaki p değerleri sekiz veri kümesinin tohum medyanları üzerinden "
        "hesaplandı. Her ölçütün Holm ailesi, SHM-GP'nin önbellekli kopya hariç "
        "diğer sekiz GP yöntemiyle karşılaştırmalarını içerir.",
        "",
        "| Ölçüt | Veri kümesi sayısı | Ham p | Holm p |",
        "|---|---:|---:|---:|",
    ])
    for metric in shm_vjm_metrics:
        row = shm_vjm_tests.loc[metric]
        lines.append(
            f"| {metric_labels[metric]} | {int(row['n_datasets'])} | "
            f"{row['p_value']:.6g} | {row['p_holm']:.6g} |"
        )

    lines.extend([
        "",
        "## Friedman testleri ve ortalama sıralar",
        "",
        "| Ölçüt | GP yöntemi sayısı | χ² | p | Kendall W | Durum |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for _, row in friedman.iterrows():
        statistic = "" if pd.isna(row["statistic"]) else f"{row['statistic']:.6g}"
        p_value = "" if pd.isna(row["p_value"]) else f"{row['p_value']:.6g}"
        effect = "" if pd.isna(row["kendall_w"]) else f"{row['kendall_w']:.6g}"
        lines.append(
            f"| {row['metric']} | {row['methods']} | {statistic} | {p_value} | "
            f"{effect} | {row['status']} |"
        )
    lines.extend(["", "| Ölçüt | Yöntem | Ortalama sıra |", "|---|---|---:|"])
    for _, row in rankings.iterrows():
        lines.append(f"| {row['metric']} | {row['method']} | {row['mean_rank']:.6g} |")

    cache = raw[raw["method"] == "VJM-GP+Cache"]
    exact = tests.loc[
        (tests["family"] == "VJM-GP_vs_Cache") & (tests["metric"] == "test_r2"),
        "bitwise_equal",
    ]
    lines.extend([
        "",
        "## Süre, bellek ve eşleşmiş önbellek karşılaştırması",
        "",
        "40 eşleşmiş koşunun süre ve bellek değerleri betimseldir; Wilcoxon "
        "testleri her veri kümesindeki beş tohumun medyanları üzerinden sekiz "
        "eşleşmeyle yapılır.",
        "",
        "| 40 koşunun betimsel ortalaması | VJM-GP | VJM-GP+Cache |",
        "|---|---:|---:|",
        f"| Süre (s) | {raw.loc[raw['method'] == 'VJM-GP', 'time_s'].mean():.6g} | "
        f"{cache['time_s'].mean():.6g} |",
        f"| Tepe bellek (MB) | {raw.loc[raw['method'] == 'VJM-GP', 'peak_mb'].mean():.6g} | "
        f"{cache['peak_mb'].mean():.6g} |",
        "",
        f"40 koşudaki betimsel ortalama süre azalışı "
        f"`100 × (1 − t_cache / t_vjm)` = "
        f"{cache['cache_time_reduction_pct'].mean():.3f}%; hız oranı "
        f"`t_vjm / t_cache` = {cache['cache_speed_ratio'].mean():.3f}.",
        f"40 eşleşmede test R² bit-eşitliği: "
        f"**{bool(exact.iloc[0]) if len(exact) else False}**.",
        "",
        "Süre ve tepe bellek için VJM-GP ile VJM-GP+Cache eşleştirilmiş "
        "Wilcoxon-Holm sonuçları (sekiz veri kümesi medyanı):",
        "",
        "| Ölçüt | Veri kümesi sayısı | Ham p | Holm p |",
        "|---|---:|---:|---:|",
    ])
    cache_tests = tests[
        (tests["family"] == "VJM-GP_vs_Cache") & tests["metric"].isin(["time_s", "peak_mb"])
    ]
    for _, row in cache_tests.iterrows():
        lines.append(
            f"| {row['metric']} | {int(row['n_datasets'])} | {row['p_value']:.6g} | "
            f"{row['p_holm']:.6g} |"
        )

    lines.extend([
        "",
        "## Sınırlılıklar",
        "",
        "- Hipotez, aynı kümelerdeki önceki sonuçlar görüldükten sonra kuruldu.",
        "- Doğrusal olmayan kümeler pilot deneyde taramayla seçildi; pilot süreleri "
        "bu deneyin süre sonuçlarına katılmadı.",
        "- Ablasyon olmadığı için gözlenen farklar Jensen terimine bağlanamaz.",
        "- SHM+VJM hibrit yöntemi sınanmadı.",
        "- Sekiz veri kümesiyle istatistiksel güç düşüktür; testler keşifseldir.",
        "- İstatistiksel bulgular nedensellik veya Jensen açığının kapandığı "
        "sonucunu göstermez.",
        "",
        "Tablolar `tables/`, şekiller `figures/` altındadır. Tasarım ve "
        "sonuçlar görüldükten sonra eklenen değişiklikler "
        "`../docs/PROTOCOL.md` içinde açıklanmıştır.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results_v2_1")
    args = parser.parse_args()
    source = args.results.resolve()
    output_root = args.output.resolve()
    if source == output_root or output_root != (ROOT / "results_v2_1").resolve():
        raise ValueError("Analysis output must be separate and use results_v2_1")
    config = load_config(args.config)
    raw = load_runs(config, source / "raw", args.config)
    jensen = calculate_common_jensen(config, source / "raw", args.config)
    raw = raw.merge(jensen, on=["dataset", "group", "seed", "method"],
                    validate="one_to_one")
    independent_jensen = calculate_independent_jensen(config, source / "raw", args.config)
    raw = raw.merge(
        independent_jensen, on=["dataset", "group", "seed", "method"],
        how="left", validate="one_to_one",
    )
    raw = _append_cache_metrics(raw)
    tables = summarize(raw, config)
    analysis_commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    output = output_root / "tables"
    output.mkdir(parents=True, exist_ok=True)
    output_raw = output_root / "raw"
    output_raw.mkdir(parents=True, exist_ok=True)
    save_table(output_raw / "runs.csv", raw)
    names = ("dataset_summary", "paired_differences", "group_descriptive",
             "friedman", "ranks", "wilcoxon_holm", "ridge_comparison")
    for name, frame in zip(names, tables):
        save_table(output / f"{name}.csv", frame)
    atomic_write(
        output_root / "REPORT.md",
        render_report(raw, tables[0], tables[3], tables[4], tables[5], analysis_commit),
    )


if __name__ == "__main__":
    main()
