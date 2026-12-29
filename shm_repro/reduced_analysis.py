"""Summarize paired results according to the preregistered analysis plan."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from shm_repro.benchmark import atomic_write

METHODS = ("SHM-GP", "DepthLimit")


def paired_test(differences):
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or len(differences) == 0 or not np.isfinite(differences).all():
        raise ValueError("Paired differences must be a nonempty finite vector")
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 1.0, 0.0, "~"
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    effect = (positive - negative) / (positive + negative)
    p_value = float(wilcoxon(differences, zero_method="wilcox",
                             alternative="two-sided", method="auto").pvalue)
    symbol = ("+" if effect > 0 else "-") if p_value < 0.05 and effect != 0 else "~"
    return p_value, effect, symbol


def load_run(base, dataset, method, seed, exit_code):
    output = Path(base) / "runs" / dataset / method / f"seed_{seed:02d}"
    if exit_code is None:
        raise ValueError("Koşunun tamamlanma durumu kaydedilmedi")
    if exit_code != 0:
        raise ValueError(f"Süreç hata koduyla bitti: {exit_code}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    if not checkpoint["complete"] or (
        summary["dataset"], summary["method"], summary["seed"],
        summary["population_size"], summary["generations"], summary["elite_count"]
    ) != (dataset, method, seed, 1000, 100, 10):
        raise ValueError("Checkpoint veya koşu parametreleri uyuşmuyor")
    curve = pd.read_csv(output / "generation_curves.csv")
    if curve["generation"].tolist() != list(range(101)):
        raise ValueError("Nesil eğrisi eksik veya sırasız")
    for field in ("train_r2", "test_r2", "mean_tree_size", "elapsed_seconds",
                  "peak_process_working_set_bytes"):
        if not np.isfinite(summary[field]):
            raise ValueError(f"Sonlu olmayan ölçüm: {field}")
    return summary, curve


def analyze(base, outcomes):
    base = Path(base)
    selection = pd.read_csv(base / "datasets.csv")
    statuses = {(item["dataset"], item["method"], item["seed"]): item
                for item in outcomes}
    rows, curves = [], []
    for item in selection.itertuples(index=False):
        for seed in range(10):
            for method in METHODS:
                status = statuses.get((item.dataset, method, seed), {})
                row = {"stratum": item.stratum, "dataset": item.dataset,
                       "n_instances": item.n_instances, "n_features": item.n_features,
                       "seed": seed, "method": method, "status": "ok",
                       "failure": "", "log": status.get("log", ""), "split_sha256": "",
                       "train_r2": np.nan, "test_r2": np.nan, "mean_tree_size": np.nan,
                       "total_nodes": np.nan, "elapsed_seconds": np.nan,
                       "peak_process_working_set_bytes": np.nan}
                try:
                    summary, curve = load_run(base, item.dataset, method, seed,
                                              status.get("exit_code"))
                    for field in ("split_sha256", "train_r2", "test_r2", "mean_tree_size",
                                  "total_nodes", "elapsed_seconds",
                                  "peak_process_working_set_bytes"):
                        row[field] = summary[field]
                    curve = curve.assign(dataset=item.dataset, method=method, seed=seed)
                    curves.append(curve)
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                    row.update(status="failed", failure=str(error))
                rows.append(row)
    raw = pd.DataFrame(rows)
    for dataset in selection["dataset"]:
        for seed in range(10):
            mask = (raw["dataset"] == dataset) & (raw["seed"] == seed)
            pair = raw.loc[mask]
            if len(pair) == 2 and pair["status"].eq("ok").all():
                if pair["split_sha256"].nunique() != 1:
                    raw.loc[mask, "status"] = "failed"
                    raw.loc[mask, "failure"] = "Eşleştirilmiş bölme özetleri farklı"
    raw.to_csv(base / "ham_kosular.csv", index=False, lineterminator="\n")
    failures = raw.loc[raw.status != "ok",
                       ["dataset", "method", "seed", "status", "failure", "log"]]
    failures.to_csv(base / "basarisiz_kosular.csv", index=False, lineterminator="\n")
    curve_columns = ["dataset", "method", "seed", "generation", "mean_tree_size_after"]
    if curves:
        curve_data = pd.concat(curves, ignore_index=True)
        valid = raw.loc[raw.status == "ok", ["dataset", "method", "seed"]]
        curve_data = curve_data.merge(valid, on=["dataset", "method", "seed"], how="inner")
        curve_data[curve_columns].to_csv(base / "ham_nesil_boyutlari.csv", index=False,
                                         lineterminator="\n")
    else:
        curve_data = pd.DataFrame(columns=curve_columns)
        curve_data.to_csv(base / "ham_nesil_boyutlari.csv", index=False, lineterminator="\n")

    tables, global_diffs = [], {"test_r2": [], "mean_tree_size": []}
    for dataset in selection["dataset"]:
        subset = raw[(raw["dataset"] == dataset) & (raw["status"] == "ok")]
        for metric in ("test_r2", "mean_tree_size"):
            paired = subset.pivot(index="seed", columns="method", values=metric)
            if not set(METHODS).issubset(paired.columns):
                paired = pd.DataFrame(columns=METHODS)
            else:
                paired = paired.loc[:, list(METHODS)].dropna()
            entry = {"dataset": dataset, "metric": metric, "paired_seeds": len(paired),
                     "shm_median": np.nan, "depth_median": np.nan, "p_value": np.nan,
                     "rank_biserial": np.nan, "result": "eksik"}
            if len(paired) == 10:
                a, b = paired["SHM-GP"].to_numpy(), paired["DepthLimit"].to_numpy()
                differences = a - b if metric == "test_r2" else b - a
                entry["p_value"], entry["rank_biserial"], entry["result"] = paired_test(differences)
                entry["shm_median"], entry["depth_median"] = float(np.median(a)), float(np.median(b))
                global_diffs[metric].append(entry["shm_median"] - entry["depth_median"]
                                            if metric == "test_r2"
                                            else entry["depth_median"] - entry["shm_median"])
            tables.append(entry)
    dataset_table = pd.DataFrame(tables)
    dataset_table.to_csv(base / "kume_wilcoxon.csv", index=False, lineterminator="\n")
    overall = []
    for metric, differences in global_diffs.items():
        result = {"metric": metric, "datasets": len(differences), "p_value": np.nan,
                  "rank_biserial": np.nan, "result": "hesaplanamadi"}
        if differences:
            result["p_value"], result["rank_biserial"], result["result"] = paired_test(differences)
        overall.append(result)
    overall = pd.DataFrame(overall)
    overall.to_csv(base / "genel_wilcoxon.csv", index=False, lineterminator="\n")

    if not curve_data.empty:
        median = curve_data.groupby(["dataset", "method", "generation"], as_index=False)[
            "mean_tree_size_after"].median()
        median.to_csv(base / "medyan_nesil_boyutlari.csv", index=False, lineterminator="\n")
        plot_curves(base, selection, median)
    write_report(base, raw, failures, dataset_table, overall)
    return raw, failures, dataset_table, overall


def plot_curves(base, selection, curve_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 4, figsize=(18, 18), sharex=True)
    for axis, dataset in zip(axes.flat, selection["dataset"]):
        for method in METHODS:
            group = curve_data[(curve_data.dataset == dataset) & (curve_data.method == method)]
            if not group.empty:
                axis.plot(group.generation, group.mean_tree_size_after, label=method)
        axis.set_title(dataset, fontsize=8)
        axis.set_xlabel("Nesil")
        axis.set_ylabel("Medyan ortalama ağaç boyutu")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, .97))
    figure.savefig(base / "boyut_nesil_egrileri.png", dpi=150)
    plt.close(figure)


def write_report(base, raw, failures, dataset_table, overall):
    probe = json.loads((base / "speed_probe" / "measurement.json").read_text(encoding="utf-8"))
    lines = [
        "# Küçültülmüş tekrar raporu", "",
        f"Tamamlanan koşu: {int((raw.status == 'ok').sum())}/400. "
        f"Başarısız veya eksik: {len(failures)}.", "",
        f"Ön ölçümde hızlanma: {probe['speedup']:.2f}×; "
        f"seçilen süreç sayısı: {probe['selected_workers']}; "
        f"400 koşu için kaba tahmin: {probe['estimated_400_wall_seconds'] / 3600:.2f} saat.", "",
        "Katmanlı seçim, eşleştirme ve istatistikler önceden kaydedilmiş "
        "`ANALIZ_PLANI.md` dosyasına göredir. Tam 10 eşleşme bulunmayan kümelerin "
        "küme testi yapılmaz; genel testte yalnız tam kümeler kullanılır.", "",
        "| Ölçüt | + | ~ | - | Eksik | Genel küme sayısı | Genel p | Sıra-çift serisi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for metric in ("test_r2", "mean_tree_size"):
        counts = dataset_table[dataset_table.metric == metric]["result"].value_counts()
        row = overall[overall.metric == metric].iloc[0]
        p = f"{row.p_value:.6g}" if np.isfinite(row.p_value) else "hesaplanamadı"
        effect = f"{row.rank_biserial:.4f}" if np.isfinite(row.rank_biserial) else "hesaplanamadı"
        lines.append(f"| {metric} | {counts.get('+', 0)} | {counts.get('~', 0)} | "
                     f"{counts.get('-', 0)} | {counts.get('eksik', 0)} | "
                     f"{row.datasets} | {p} | {effect} |")
    lines.extend(["", "Pozitif işaret ve pozitif etki SHM-GP lehinedir; çoklu "
                  "karşılaştırma düzeltmesi yapılmamıştır.", "",
                  "Tezdeki SHM–DepthLimit referansları test R² için 13/80/5, "
                  "boyut için 98/0/0'dır; farklı küme ve tohum sayıları nedeniyle "
                  "bunlar yalnız referanstır.", "",
                  "Ham koşular, başarısızlıklar, tablolar ve eğri verileri bu "
                  "dizindeki CSV dosyalarındadır. Başarısız checkpoint ve günlükler "
                  "ilgili koşu dizinlerinde korunur.", ""])
    if probe.get("serial_retries"):
        lines.extend(["Ön ölçümde başarısız seri koşular checkpoint'ten tekrar "
                      "denenmiştir; ilk hata ve günlükleri `speed_probe` altında korunur. "
                      "Seri ölçüm duraklama arasını dışlayan etkin sürelerin toplamıdır.", ""])
    atomic_write(base / "RAPOR.md", "\n".join(lines))
