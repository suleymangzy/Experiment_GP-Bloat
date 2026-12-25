"""Özet tabloları ve istatistiksel raporlar.

Bu modül deney sonuçlarını etkilemez; bu nedenle checkpoint kod özetine dahil edilmez
ve `python src/report.py` ile koşular yinelenmeden yeniden çalıştırılabilir.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from data import DATASETS, ROOT
from methods import METHODS

METRICS = {
    "test_r2": "Test R2",
    "overfit_gap": "Aşırı Uyum Farkı",
    "total_nodes": "Toplam Düğüm",
    "max_depth": "Azami Derinlik",
    "bloat_index_final": "Vanneschi Bloat İndeksi",
    "runtime_sec": "Çalışma Süresi (sn)",
}
# Raw-Ridge ağaç kullanmadığı için yapısal ölçütlerin karşılaştırmasına girmez.
STRUCTURAL = ("total_nodes", "max_depth", "bloat_index_final")
BASELINE = "Standard-GP"
ALPHA = 0.05


def compared_methods(metric):
    return [m for m in METHODS if not (metric in STRUCTURAL and m == "Raw-Ridge")]


def holm(pvalues):
    n = len(pvalues)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(n)
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (n - rank) * pvalues[i]))
        adjusted[i] = previous
    return adjusted


def paired_p(a, b):
    return 1.0 if np.array_equal(a, b) else float(wilcoxon(a, b).pvalue)


def a12(a, b):
    d = np.asarray(a)[:, None] - np.asarray(b)[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def stats(raw, output):
    lines = ["# Veri kümesi bloklu eşleştirilmiş istatistiksel testler", "",
             "Bağımsız bloklar veri kümeleridir; her hücre 15 tohumun medyanıdır. Holm düzeltmesi her",
             "ölçüt içinde tüm yöntem çiftlerine uygulanır. Test R2 için büyük, diğer ölçütler için küçük",
             "değer daha iyi sıralanır. A12 = P(ilk > ikinci) + 0.5 P(beraberlik). Raw-Ridge ağaç",
             "kullanmadığından yapısal ölçütlerin karşılaştırmasına dahil edilmez.", ""]
    for metric, label in METRICS.items():
        methods = compared_methods(metric)
        block = raw[raw.method.isin(methods)].pivot_table(
            index="dataset", columns="method", values=metric, aggfunc="median").reindex(columns=methods)
        if block.isna().any().any():
            raise ValueError(f"Incomplete blocks for {metric}")
        values = block.to_numpy()
        rank_values = -values if metric == "test_r2" else values
        ranks = np.array([rankdata(row, method="average") for row in rank_values]).mean(axis=0)
        stat, p = friedmanchisquare(*(values[:, i] for i in range(len(methods))))
        pairs, pvals, effects = [], [], []
        for i, j in itertools.combinations(range(len(methods)), 2):
            pairs.append((methods[i], methods[j]))
            pvals.append(paired_p(values[:, i], values[:, j]))
            effects.append(a12(values[:, i], values[:, j]))
        floor = min(1.0, len(pairs) * 2.0 ** (1 - len(block)))
        lines += [f"## {label} (`{metric}`)", "",
                  f"Blok sayısı: {len(block)}; Friedman ki-kare: {stat:.12g}; p-değeri: {p:.12g}", "",
                  f"{len(block)} blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri {floor:.4g}'dir"
                  + (f"; hiçbir çift α={ALPHA} düzeyine ulaşamaz." if floor > ALPHA else "."), "",
                  "| Yöntem | Ortalama sıra |", "|---|---:|"]
        lines += [f"| {m} | {r:.12g} |" for m, r in zip(methods, ranks)]
        lines += ["", "| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |",
                  "|---|---|---:|---:|---:|"]
        for (a, b), pv, adj, effect in zip(pairs, pvals, holm(pvals), effects):
            lines.append(f"| {a} | {b} | {pv:.12g} | {adj:.12g} | {effect:.12g} |")
        lines.append("")
    (output / "stat_tests.md").write_text("\n".join(lines), encoding="utf-8")


def per_dataset_tests(raw):
    """Seed-paired comparisons against Standard-GP within each dataset."""
    rows = []
    for metric in ("test_r2", "overfit_gap", "total_nodes"):
        others = [m for m in compared_methods(metric) if m != BASELINE]
        table = raw.pivot_table(index=["dataset", "seed"], columns="method", values=metric)
        family = []
        for dataset, method in itertools.product(DATASETS, others):
            if dataset not in table.index.get_level_values("dataset"):
                continue
            a = table.loc[dataset, method].to_numpy()
            b = table.loc[dataset, BASELINE].to_numpy()
            family.append(dict(metric=metric, dataset=dataset, method=method,
                               median_difference=float(np.median(a - b)),
                               p=paired_p(a, b), a12=a12(a, b)))
        adjusted = holm([r["p"] for r in family])
        for row, adj in zip(family, adjusted):
            row["holm_p"] = adj
            difference = row["median_difference"]
            if adj >= ALPHA or difference == 0:
                row["outcome"] = "≈"
            else:
                improved = difference > 0 if metric == "test_r2" else difference < 0
                row["outcome"] = "+" if improved else "−"
        rows.extend(family)
    return pd.DataFrame(rows)


def write_per_dataset_tests(raw, output):
    tests = per_dataset_tests(raw)
    lines = ["# Veri kümesi içinde tohum eşleştirmeli karşılaştırmalar", "",
             f"Referans: {BASELINE}. Her veri kümesinde 15 tohum eşleştirilir (iki taraflı Wilcoxon);",
             "Holm düzeltmesi her ölçüt içindeki tüm (veri kümesi, yöntem) karşılaştırmalarına uygulanır.",
             f"`+`: referanstan anlamlı biçimde iyi, `−`: anlamlı biçimde kötü, `≈`: α={ALPHA} düzeyinde fark yok.",
             "Tohumlar aynı veri kümesinin örtüşen yeniden bölmeleri olduğundan p-değerleri yalnızca o veri",
             "kümesine koşullu, betimleyici kanıttır; yeni veri kümelerine genellenmez.", ""]
    for metric, group in tests.groupby("metric", sort=False):
        outcome = group.pivot(index="dataset", columns="method", values="outcome")
        effect = group.pivot(index="dataset", columns="method", values="a12")
        methods = [m for m in METHODS if m in outcome.columns]
        datasets = [d for d in DATASETS if d in outcome.index]
        lines += [f"## {METRICS[metric]} (`{metric}`)", "",
                  "Hücre: sonuç işareti (A12)", "",
                  "| Veri kümesi | " + " | ".join(methods) + " |",
                  "|---|" + ":---:|" * len(methods)]
        lines += [f"| {d} | " + " | ".join(f"{outcome.loc[d, m]} ({effect.loc[d, m]:.2f})"
                                          for m in methods) + " |" for d in datasets]
        totals = [f"{(outcome[m] == '+').sum()}/{(outcome[m] == '≈').sum()}/{(outcome[m] == '−').sum()}"
                  for m in methods]
        lines += ["| **+ / ≈ / −** | " + " | ".join(totals) + " |", ""]
    (output / "per_dataset_tests.md").write_text("\n".join(lines), encoding="utf-8")


def overview(raw):
    """Run-level medians; node ratio is paired with Standard-GP by dataset and seed."""
    nodes = raw.pivot_table(index=["dataset", "seed"], columns="method", values="total_nodes")
    table = raw.groupby("method")[list(METRICS)].median().reindex(METHODS)
    table["node_ratio"] = nodes.div(nodes[BASELINE], axis=0).median().reindex(METHODS)
    table.loc["Raw-Ridge", ["total_nodes", "max_depth", "node_ratio"]] = np.nan
    return table


def format_cell(values, style):
    values = values.dropna()
    if values.empty:
        return "—"
    if style == "median":
        return f"{values.median():.3g} [{values.quantile(.25):.3g}, {values.quantile(.75):.3g}]"
    return f"{values.mean():.3g} ± {values.std(ddof=1):.3g}"


def summary_frame(raw, metric, style="median"):
    datasets = [d for d in DATASETS if d in raw.dataset.unique()]
    methods = compared_methods(metric)
    grouped = {key: group[metric] for key, group in raw.groupby(["dataset", "method"])}
    return pd.DataFrame([[format_cell(grouped[d, m], style) for m in methods] for d in datasets],
                        index=pd.Index(datasets, name="Veri kümesi"), columns=methods)


def markdown_table(frame):
    lines = ["| " + " | ".join([frame.index.name, *frame.columns]) + " |",
             "|---|" + "---:|" * len(frame.columns)]
    lines += ["| " + " | ".join([str(i), *row]) + " |" for i, row in zip(frame.index, frame.to_numpy())]
    return lines


def latex_escape(text):
    return text.replace("_", r"\_").replace("±", r"$\pm$").replace("—", "--")


def summaries(raw, output):
    md = ["# Özet tablolar", "",
          "Her hücre 15 tohum üzerinden hesaplanır. Ana tablolar medyan [Q1, Q3] değerlerini verir;",
          "aykırı değerlere duyarlı ortalama ± örnek standart sapma ekte sunulur. Raw-Ridge yapısal",
          "tablolarda yer almaz.", ""]
    tex = ["% Hücreler: medyan [Q1, Q3], 15 tohum."]
    for metric, label in METRICS.items():
        frame = summary_frame(raw, metric)
        md += [f"## {label}", "", *markdown_table(frame), ""]
        tex += [rf"% {label}", r"\begin{table}[ht]", r"\centering", r"\scriptsize",
                rf"\caption{{{latex_escape(label)}: medyan [Q1, Q3]}}",
                r"\begin{tabular}{l" + "r" * len(frame.columns) + "}", r"\hline",
                " & ".join(map(latex_escape, [frame.index.name, *frame.columns])) + r" \\", r"\hline"]
        tex += [" & ".join(map(latex_escape, [str(i), *row])) + r" \\"
                for i, row in zip(frame.index, frame.to_numpy())]
        tex += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    md += ["# Ek: ortalama ± standart sapma", ""]
    for metric, label in METRICS.items():
        md += [f"## {label} (ortalama)", "", *markdown_table(summary_frame(raw, metric, "mean")), ""]
    (output / "summary_table.md").write_text("\n".join(md), encoding="utf-8")
    (output / "summary_table.tex").write_text("\n".join(tex), encoding="utf-8")


def write_reports(raw, output):
    summaries(raw, output)
    stats(raw, output)
    write_per_dataset_tests(raw, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    target = ROOT / "results" / "smoke" if args.smoke else ROOT / "results"
    write_reports(pd.read_csv(target / "raw_results.csv", float_precision="round_trip"), target)
