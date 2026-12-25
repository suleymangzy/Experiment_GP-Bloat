"""Independent checks. Exits nonzero on any failure."""
import itertools
import re
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from threadpoolctl import threadpool_limits

from data import DATASETS, ROOT, load_dataset, make_split
from methods import METHODS, held_out, run

OUT = ROOT / "results"


def load_raw():
    return pd.read_csv(OUT / "raw_results.csv", float_precision="round_trip")


def integrity():
    df = load_raw()
    expected = set(itertools.product(DATASETS, METHODS, range(15)))
    got = list(zip(df.dataset, df.method, df.seed))
    assert len(got) == 720 and len(set(got)) == 720 and set(got) == expected, f"rows={len(got)}, unique={len(set(got))}"
    assert (df.pop_size == 200).all() and (df.generations == 100).all(), "Not the full budget"
    numeric = df.select_dtypes(include=[np.number]).copy()
    missing = df.method == "Raw-Ridge"
    assert df.loc[missing, "bloat_index_final"].isna().all()
    assert df.loc[~missing, "bloat_index_final"].notna().all()
    numeric.loc[missing, "bloat_index_final"] = 0
    assert np.isfinite(numeric.to_numpy()).all(), "Unexpected NaN or Inf"
    err = np.max(np.abs(df.overfit_gap - (df.train_r2 - df.test_r2)))
    assert err <= 1e-12, f"gap error={err}"
    return f"720 unique full-budget rows; maximum gap error {err:.3g}; 120 baseline bloat values correctly N/A."


def fairness():
    df = load_raw()
    groups = df.groupby(["dataset", "seed"])
    hashes = groups.split_hash.nunique()
    counts = groups.method.nunique()
    assert len(hashes) == 120 and (hashes == 1).all() and (counts == 6).all(), "Missing or inconsistent split groups"
    for (name, seed), group in groups:
        x, y = load_dataset(name)
        assert group.split_hash.iloc[0] == make_split(x, y, int(seed)).split_hash
    return "120 dataset/seed groups, each with six methods and one independently reconstructed split hash."


def canary():
    x, y = load_dataset("547_no2")
    split = make_split(x, y, 0)
    rng = np.random.default_rng(8642)
    xt = split.x_test + rng.normal(0, 1e6, split.x_test.shape)
    yt = split.y_test + rng.normal(0, 1e6, split.y_test.shape)
    maxdiff = 0.0
    for method in METHODS:
        a = run(method, split.x_train, split.y_train, 0, 20, 5)
        b = run(method, split.x_train, split.y_train, 0, 20, 5)
        ra = held_out(a, method, split.x_train, split.y_train, split.x_test, split.y_test)
        rb = held_out(b, method, split.x_train, split.y_train, xt, yt)
        diffs = [abs(ra[k] - rb[k]) for k in ("train_r2", "total_nodes", "max_depth")]
        maxdiff = max(maxdiff, *diffs)
        assert max(diffs) == 0, f"{method}: differences={diffs}"
    return f"Six methods; maximum training/structure difference {maxdiff:g}."


def permutation():
    x, y = load_dataset("547_no2")
    split = make_split(x, y, 0)
    permuted = np.random.default_rng(2718).permutation(split.y_train)
    scores = {}
    for method in METHODS:
        result = run(method, split.x_train, permuted, 0, 20, 5)
        row = held_out(result, method, split.x_train, permuted, split.x_test, split.y_test)
        scores[method] = row["test_r2"]
    assert all(v <= 0.10 for v in scores.values()), f"Permutation scores: {scores}"
    return f"Maximum held-out R2={max(scores.values()):.6g}; scores={scores}"


def synthetic():
    rng = np.random.default_rng(12345)
    x = rng.normal(size=(300, 2))
    y = x[:, 0] ** 2 + 2 * x[:, 1]
    split = make_split(x, y, 0)
    scores = {}
    for method in METHODS[1:]:
        result = run(method, split.x_train, split.y_train, 0, 80, 25)
        scores[method] = held_out(result, method, split.x_train, split.y_train,
                                   split.x_test, split.y_test)["test_r2"]
    assert all(v >= 0.90 for v in scores.values()), f"Synthetic scores: {scores}"
    return f"Minimum held-out R2={min(scores.values()):.6g}; scores={scores}"


def differentiation():
    df = load_raw()
    depth_rows = df[df.method == "DepthLimit-GP"]
    violations = int((depth_rows.max_depth > 6).sum())
    assert len(depth_rows) == 120 and violations == 0, f"depth rows={len(depth_rows)} violations={violations}"
    observed = {}
    for method, col in (("CPP-GP", "cpp_positive_generations"),
                        ("NSGA2-GP", "pareto_multiple_generations"),
                        ("SHM-GP", "hoist_count"), ("SHM-GP", "dedup_count")):
        observed[col] = int(df.loc[df.method == method, col].sum())
        assert observed[col] > 0, f"{col}={observed[col]}"
    return f"120 depth-limited runs, violations={violations}; counter totals={observed}."


def determinism():
    df = load_raw()
    full = df[(df.method != "Raw-Ridge") & (df.pop_size == 200) & (df.generations == 100)]
    assert len(full) == 600, f"Expected 600 full GP runs, got {len(full)}"
    picked = full.iloc[np.random.default_rng(214).choice(len(full), 2, replace=False)]
    maxdiff = 0.0
    labels = []
    for _, row in picked.iterrows():
        x, y = load_dataset(row.dataset)
        split = make_split(x, y, int(row.seed))
        result = run(row.method, split.x_train, split.y_train, int(row.seed), 200, 100)
        actual = held_out(result, row.method, split.x_train, split.y_train, split.x_test, split.y_test)
        for key in ("train_r2", "test_r2", "total_nodes", "max_depth"):
            diff = abs(actual[key] - row[key])
            maxdiff = max(maxdiff, diff)
            assert diff <= 1e-12, f"{row.dataset}, {row.method}, {key}: {diff}"
        labels.append(f"{row.dataset}/{row.method}/{row.seed}")
    return f"Two full runs {labels}; max difference={maxdiff:.3g}."


def statistical_audit():
    df = load_raw()
    text = (OUT / "stat_tests.md").read_text(encoding="utf-8")
    metrics = ["test_r2", "total_nodes", "bloat_index_final", "overfit_gap", "runtime_sec"]
    worst = 0.0
    count = 0
    for metric in metrics:
        section = text.split(f"(`{metric}`)", 1)[1].split("\n## ", 1)[0]
        methods = [m for m in METHODS if metric != "bloat_index_final" or m != "Raw-Ridge"]
        block = df[df.method.isin(methods)].groupby(["dataset", "method"])[metric].median().unstack().reindex(columns=methods)
        assert len(block) == 8 and block.notna().all().all(), f"bad blocks for {metric}"
        vals = block.to_numpy()
        ranks = np.mean([rankdata(-row if metric == "test_r2" else row) for row in vals], axis=0)
        lines = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("|")]
        ranks_reported = {cells[0].strip(): float(cells[1]) for cells in lines
                          if len(cells) == 2 and cells[0].strip() in methods}
        for m, rank in zip(methods, ranks):
            worst = max(worst, abs(rank - ranks_reported[m]))
            count += 1
        pvals, pairs = [], []
        for i, j in itertools.combinations(range(len(methods)), 2):
            a, b = vals[:, i], vals[:, j]
            pvals.append(1.0 if np.array_equal(a, b) else float(wilcoxon(a, b).pvalue))
            pairs.append((methods[i], methods[j]))
        adjusted = []
        for i, p in enumerate(pvals):
            adjusted.append(min(1.0, max((len(pvals) - sum(q < t for q in pvals)) * t
                                          for t in pvals if t <= p)))
        reported = {(c[0].strip(), c[1].strip()): float(c[3]) for c in lines
                    if len(c) == 5 and c[0].strip() in methods and c[1].strip() in methods}
        for pair, p in zip(pairs, adjusted):
            worst = max(worst, abs(p - reported[pair]))
            count += 1
    assert worst <= 1e-6, f"maximum audit discrepancy={worst}"
    return f"{count} rank and adjusted-p comparisons; maximum absolute discrepancy={worst:.3g}."


TESTS = [("Bütünlük", integrity), ("Veri Bölmesi Adaleti", fairness),
         ("Sızıntı A: Canary Değişikliği", canary),
         ("Sızıntı B: Hedef Permütasyonu", permutation),
         ("Uygulama Tutarlılığı", synthetic),
         ("Yöntem Farklılaştırma ve Sayaçlar", differentiation),
         ("Deterministiklik", determinism), ("Bağımsız İstatistiksel Denetim", statistical_audit)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Doğrulama raporu", "",
             "Raw-Ridge bloat indeksi tanımsızdır; 120 eksik değeri izin verilen tek eksik sayısal değer grubudur.", ""]
    failures = 0
    with threadpool_limits(limits=1):
        for name, test in TESTS:
            try:
                evidence = test()
                status = "BAŞARILI"
            except Exception as exc:
                status = "BAŞARISIZ"
                failures += 1
                evidence = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            print(f"{status}: {name}: {evidence}", flush=True)
            lines += [f"## {name}: {status}", "", str(evidence), ""]
            (OUT / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
