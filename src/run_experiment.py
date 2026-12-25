"""Reproducible benchmark entry point; smoke output is isolated."""
import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from threadpoolctl import threadpool_limits

from data import DATASETS, ROOT, load_dataset, make_split
from methods import METHODS, held_out, run

METRICS = {
    "test_r2": "Test R2", "total_nodes": "Toplam Düğüm",
    "max_depth": "Azami Derinlik",
    "bloat_index_final": "Vanneschi Bloat İndeksi",
    "overfit_gap": "Aşırı Uyum Farkı", "runtime_sec": "Çalışma Süresi (sn)",
}
SUMMARY_METRICS = ("test_r2", "overfit_gap", "total_nodes", "max_depth",
                   "bloat_index_final", "runtime_sec")


def task(dataset, x, y, seed, method, pop_size, generations):
    with threadpool_limits(limits=1):
        split = make_split(x, y, seed)
        start = time.perf_counter()
        result = run(method, split.x_train, split.y_train, seed, pop_size, generations)
        elapsed = time.perf_counter() - start
        row = dict(dataset=dataset, method=method, seed=seed, split_hash=split.split_hash,
                   runtime_sec=elapsed, pop_size=pop_size, generations=generations)
        row.update(held_out(result, method, split.x_train, split.y_train, split.x_test, split.y_test))
        c = result["counters"]
        row.update(clip_rate=c["clipped"] / max(c["values"], 1),
                   cpp_positive_generations=c["cpp_positive"],
                   pareto_multiple_generations=c["pareto_multiple"],
                   hoist_count=c["hoist"], dedup_count=c["dedup"])
        curves = [dict(dataset=dataset, method=method, seed=seed, **curve)
                  for curve in result["curves"]]
        print(f"completed {dataset} {method} seed={seed} ({elapsed:.1f}s)", flush=True)
        return row, curves


def holm(pvalues):
    n = len(pvalues)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(n)
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (n - rank) * pvalues[i]))
        adjusted[i] = previous
    return adjusted


def stats(raw, output):
    lines = ["# Eşleştirilmiş veri kümesi-blok istatistiksel testleri", "",
             "Bağımsız bloklar veri kümesi medyanlarıdır. Holm düzeltmesi her ölçüt için ayrı ayrı",
             "uygulanır. Sıralamalar: en yüksek test R2 en iyidir; diğer tüm ölçütlerde en düşük değer",
             "en iyidir. A12 = P(ilk > ikinci) + 0.5 P(beraberlik); tüm bloklar arası çiftler kullanılır.",
             "Raw-Ridge'in bloat indeksi yoktur ve bu ölçütün dışında tutulur.", ""]
    for metric, label in METRICS.items():
        methods = [m for m in METHODS if not (metric == "bloat_index_final" and m == "Raw-Ridge")]
        block = raw[raw.method.isin(methods)].pivot_table(
            index="dataset", columns="method", values=metric, aggfunc="median").reindex(columns=methods)
        if block.isna().any().any():
            raise ValueError(f"Incomplete blocks for {metric}")
        values = block.to_numpy()
        rank_values = -values if metric == "test_r2" else values
        ranks = np.array([rankdata(row, method="average") for row in rank_values]).mean(axis=0)
        stat, p = friedmanchisquare(*(values[:, i] for i in range(len(methods))))
        lines += [f"## {label} (`{metric}`)", "",
                  f"Blok sayısı: {len(block)}; Friedman ki-kare: {stat:.12g}; p-değeri: {p:.12g}", "",
                  "| Yöntem | Ortalama sıra |", "|---|---:|"]
        lines += [f"| {m} | {r:.12g} |" for m, r in zip(methods, ranks)]
        lines += ["", "| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |",
                  "|---|---|---:|---:|---:|"]
        pairs, pvals, effects = [], [], []
        for i, j in itertools.combinations(range(len(methods)), 2):
            a, b = values[:, i], values[:, j]
            pval = 1.0 if np.array_equal(a, b) else float(wilcoxon(a, b).pvalue)
            d = a[:, None] - b[None, :]
            effects.append(float(np.mean(d > 0) + 0.5 * np.mean(d == 0)))
            pairs.append((methods[i], methods[j]))
            pvals.append(pval)
        for (a, b), pv, adj, effect in zip(pairs, pvals, holm(pvals), effects):
            lines.append(f"| {a} | {b} | {pv:.12g} | {adj:.12g} | {effect:.12g} |")
        lines.append("")
    (output / "stat_tests.md").write_text("\n".join(lines), encoding="utf-8")


def summaries(raw, output):
    header = ["Veri kümesi", "Yöntem"] + [METRICS.get(m, "Azami Derinlik") for m in SUMMARY_METRICS]
    rows = []
    for (dataset, method), group in raw.groupby(["dataset", "method"], sort=True):
        row = [dataset, method]
        for col in SUMMARY_METRICS:
            s = group[col].dropna()
            if s.empty:
                row.append("N/A")
            else:
                row.append(f"{s.mean():.4g} +/- {s.std(ddof=1):.4g}; {s.median():.4g} ({s.quantile(.25):.4g}, {s.quantile(.75):.4g})")
        rows.append(row)
    md = ["# Sonuçlar", "", "Hücrelerde sırasıyla ortalama +/- standart sapma ve medyan (Q1, Q3) gösterilir.", "",
          "| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    md.extend("| " + " | ".join(r) + " |" for r in rows)
    (output / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    def esc(s):
        return s.replace("_", r"\_").replace("+/-", r"$\pm$")
    tex = [r"\begin{tabular}{ll" + "r" * len(SUMMARY_METRICS) + "}", r"\hline",
           " & ".join(map(esc, header)) + r" \\", r"\hline"]
    tex.extend(" & ".join(map(esc, row)) + r" \\" for row in rows)
    tex += [r"\hline", r"\end{tabular}"]
    (output / "summary_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, default=15, help="number of seeds starting at zero")
    parser.add_argument("--pop-size", type=int, default=200)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    if args.smoke:
        args.seeds, args.pop_size, args.generations = 2, 20, 10
    if args.seeds < 1 or args.pop_size < 3 or args.generations < 1 or args.n_jobs == 0:
        parser.error("seeds >= 1, population >= 3, generations >= 1, n-jobs != 0 required")
    output = ROOT / "results" / "smoke" if args.smoke else ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS[:2] if args.smoke else DATASETS
    loaded = {name: load_dataset(name) for name in datasets}
    for name, (x, _) in loaded.items():
        print(f"{name}: n_samples={len(x)}, n_features={x.shape[1]}", flush=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    code_hash = hashlib.sha256()
    for filename in ("data.py", "gp_core.py", "methods.py", "metrics.py", "run_experiment.py"):
        code_hash.update((ROOT / "src" / filename).read_bytes())
    code_hash = code_hash.hexdigest()
    results, pending = [], []
    for name in datasets:
        x, y = loaded[name]
        digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        for seed in range(args.seeds):
            for method in METHODS:
                path = checkpoint_dir / f"{name}--{method}--{seed}.json"
                if path.exists():
                    checkpoint = json.loads(path.read_text(encoding="utf-8"))
                    if (checkpoint["data_hash"] != digest or checkpoint["code_hash"] != code_hash
                            or checkpoint["pop_size"] != args.pop_size
                            or checkpoint["generations"] != args.generations):
                        raise ValueError(f"Checkpoint configuration mismatch: {path}")
                    results.append((checkpoint["row"], checkpoint["curves"]))
                else:
                    pending.append((name, x, y, seed, method, digest, path))
    jobs = (delayed(task)(name, x, y, seed, method, args.pop_size, args.generations)
            for name, x, y, seed, method, _, _ in pending)
    lookup = {(name, method, seed): (digest, path)
              for name, _, _, seed, method, digest, path in pending}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for row, curves in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(jobs):
            digest, path = lookup[(row["dataset"], row["method"], row["seed"])]
            if np.isnan(row["bloat_index_final"]):
                row["bloat_index_final"] = None
            checkpoint = dict(data_hash=digest, code_hash=code_hash,
                              pop_size=args.pop_size, generations=args.generations,
                              row=row, curves=curves)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(checkpoint, allow_nan=False), encoding="utf-8")
            os.replace(temp, path)
            results.append((row, curves))
    raw = pd.DataFrame([r for r, _ in results])
    curves = pd.DataFrame([c for _, cs in results for c in cs])
    raw.sort_values(["dataset", "method", "seed"], inplace=True, ignore_index=True)
    curves.sort_values(["dataset", "method", "seed", "generation"], inplace=True, ignore_index=True)
    raw.to_csv(output / "raw_results.csv", index=False, float_format="%.17g")
    curves.to_csv(output / "generation_curves.csv", index=False, float_format="%.17g")
    summaries(raw, output)
    stats(raw, output)
    print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    main()
