"""Bağımsız doğrulamalar; başarısızlıkta sıfırdan farklı kodla çıkar."""
import itertools
import json
import re
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.model_selection import train_test_split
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
    assert len(got) == 720 and len(set(got)) == 720 and set(got) == expected, f"satır={len(got)}, benzersiz={len(set(got))}"
    assert (df.pop_size == 200).all() and (df.generations == 100).all(), "Tam deney bütçesi kullanılmamış"
    numeric = df.select_dtypes(include=[np.number]).copy()
    missing = df.method == "Raw-Ridge"
    assert df.loc[missing, "bloat_index_final"].isna().all()
    assert df.loc[~missing, "bloat_index_final"].notna().all()
    numeric.loc[missing, "bloat_index_final"] = 0
    assert np.isfinite(numeric.to_numpy()).all(), "Beklenmeyen NaN veya Inf"
    err = np.max(np.abs(df.overfit_gap - (df.train_r2 - df.test_r2)))
    assert err <= 1e-12, f"fark hatası={err}"
    return f"Tam bütçeli 720 benzersiz satır; en büyük fark hatası {err:.3g}; temel yöntemin 120 bloat değeri beklendiği gibi tanımsız."


def fairness():
    df = load_raw()
    groups = df.groupby(["dataset", "seed"])
    hashes = groups.split_hash.nunique()
    counts = groups.method.nunique()
    assert len(hashes) == 120 and (hashes == 1).all() and (counts == 6).all(), "Eksik veya tutarsız bölme grupları"
    for (name, seed), group in groups:
        x, y = load_dataset(name)
        assert group.split_hash.iloc[0] == make_split(x, y, int(seed)).split_hash
    return "120 veri kümesi/tohum grubu; her birinde altı yöntem ve bağımsız olarak yeniden hesaplanan tek bölme özeti var."


def canary():
    # Ham test satırları bölmeden önce bozulur; böylece ölçekleme sızıntısı da yakalanır.
    x, y = load_dataset("547_no2")
    _, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0, shuffle=True)
    rng = np.random.default_rng(8642)
    xp, yp = x.copy(), y.copy()
    xp[test] += rng.normal(0, 1e6, xp[test].shape)
    yp[test] += rng.normal(0, 1e6, yp[test].shape)
    clean, dirty = make_split(x, y, 0), make_split(xp, yp, 0)
    assert clean.split_hash == dirty.split_hash
    assert not np.array_equal(clean.x_test, dirty.x_test), "Kanarya test verisine ulaşmadı"
    assert (np.array_equal(clean.x_train, dirty.x_train)
            and np.array_equal(clean.y_train, dirty.y_train)), "Eğitim verisi test satırlarına bağlı"
    for method in METHODS:
        a = run(method, clean.x_train, clean.y_train, 0, 20, 5)
        b = run(method, dirty.x_train, dirty.y_train, 0, 20, 5)
        if method == "Raw-Ridge":
            same = np.array_equal(a["model"].coef_, b["model"].coef_)
        else:
            same = a["individual"] == b["individual"] and a["curves"] == b["curves"]
        assert same and a["train_r2"] == b["train_r2"], f"{method}: model test verisinden etkilendi"
    return ("Bölmeden önce bozulan test satırları eğitim matrisini değiştirmedi; altı yöntemin "
            "modeli, eğitim R2'si ve nesil eğrileri birebir aynı.")


def permutation():
    x, y = load_dataset("547_no2")
    split = make_split(x, y, 0)
    permuted = np.random.default_rng(2718).permutation(split.y_train)
    scores = {}
    for method in METHODS:
        result = run(method, split.x_train, permuted, 0, 20, 5)
        row = held_out(result, method, split.x_train, permuted, split.x_test, split.y_test)
        scores[method] = row["test_r2"]
    assert all(v <= 0.10 for v in scores.values()), f"Permütasyon puanları: {scores}"
    return f"En yüksek test R2={max(scores.values()):.6g}; puanlar={scores}"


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
    assert all(v >= 0.90 for v in scores.values()), f"Sentetik veri puanları: {scores}"
    return f"En düşük test R2={min(scores.values()):.6g}; puanlar={scores}"


def differentiation():
    df = load_raw()
    depth_rows = df[df.method == "DepthLimit-GP"]
    violations = int((depth_rows.max_depth > 6).sum())
    assert len(depth_rows) == 120 and violations == 0, f"derinlik satırları={len(depth_rows)}, ihlaller={violations}"
    observed = {}
    for method, col in (("CPP-GP", "cpp_positive_generations"),
                        ("NSGA2-GP", "pareto_multiple_generations"),
                        ("SHM-GP", "hoist_count"), ("SHM-GP", "dedup_count")):
        observed[col] = int(df.loc[df.method == method, col].sum())
        assert observed[col] > 0, f"{col}={observed[col]}"
    standard = df[df.method == "Standard-GP"].set_index(["dataset", "seed"])
    limited = depth_rows.set_index(["dataset", "seed"])
    columns = ["train_r2", "test_r2", "total_nodes", "max_depth"]
    differing = int(standard[columns].ne(limited[columns]).any(axis=1).sum())
    assert differing > 0, "Standard-GP ve DepthLimit-GP hiç ayrışmadı"
    return (f"120 derinlik sınırlı koşu, ihlal={violations}; "
            f"tam bütçeli {differing}/120 çift ayrıştı; sayaç toplamları={observed}.")


def determinism():
    df = load_raw()
    full = df[(df.method != "Raw-Ridge") & (df.pop_size == 200) & (df.generations == 100)]
    assert len(full) == 600, f"600 tam GP koşusu bekleniyordu; {len(full)} bulundu"
    picked = full.iloc[np.random.default_rng(214).choice(len(full), 2, replace=False)]
    maxdiff = 0.0
    labels = []
    for _, row in picked.iterrows():
        x, y = load_dataset(row.dataset)
        split = make_split(x, y, int(row.seed))
        result = run(row.method, split.x_train, split.y_train, int(row.seed), 200, 100)
        actual = held_out(result, row.method, split.x_train, split.y_train, split.x_test, split.y_test)
        counters = result["counters"]
        actual.update(clip_rate=counters["clipped"] / max(counters["values"], 1),
                      cpp_positive_generations=counters["cpp_positive"],
                      pareto_multiple_generations=counters["pareto_multiple"],
                      hoist_count=counters["hoist"], dedup_count=counters["dedup"])
        for key in ("train_r2", "test_r2", "overfit_gap", "test_rmse", "total_nodes",
                    "avg_tree_size", "n_trees", "avg_depth", "max_depth", "bloat_index_final",
                    "clip_rate", "cpp_positive_generations", "pareto_multiple_generations",
                    "hoist_count", "dedup_count"):
            diff = abs(actual[key] - row[key])
            maxdiff = max(maxdiff, diff)
            assert diff <= 1e-12, f"{row.dataset}, {row.method}, {key}: {diff}"
        checkpoint = OUT / "checkpoints" / f"{row.dataset}--{row.method}--{row.seed}.json"
        expected_curves = json.loads(checkpoint.read_text(encoding="utf-8"))["curves"]
        assert len(expected_curves) == len(result["curves"]) == 101
        for expected, curve in zip(expected_curves, result["curves"]):
            for key, value in curve.items():
                diff = abs(value - expected[key])
                maxdiff = max(maxdiff, diff)
                assert diff <= 1e-12, f"{row.dataset}, {row.method}, nesil {curve['generation']}, {key}: {diff}"
        labels.append(f"{row.dataset}/{row.method}/{row.seed}")
    return f"İki tam koşu {labels}; en büyük fark={maxdiff:.3g}."


def statistical_audit():
    df = load_raw()
    text = (OUT / "stat_tests.md").read_text(encoding="utf-8")
    metrics = ["test_r2", "total_nodes", "max_depth", "bloat_index_final", "overfit_gap", "runtime_sec"]
    worst = 0.0
    count = 0
    for metric in metrics:
        section = text.split(f"(`{metric}`)", 1)[1].split("\n## ", 1)[0]
        structural = metric in ("total_nodes", "max_depth", "bloat_index_final")
        methods = [m for m in METHODS if not (structural and m == "Raw-Ridge")]
        block = df[df.method.isin(methods)].groupby(["dataset", "method"])[metric].median().unstack().reindex(columns=methods)
        assert len(block) == 8 and block.notna().all().all(), f"{metric} için geçersiz bloklar"
        vals = block.to_numpy()
        match = re.search(r"Friedman ki-kare: ([^;]+); p-değeri: ([^\s]+)", section)
        assert match, f"{metric} için Friedman sonucu eksik"
        statistic, friedman_p = friedmanchisquare(*(vals[:, i] for i in range(len(methods))))
        assert np.isfinite(statistic) and np.isfinite(friedman_p), f"{metric} için Friedman sonucu tanımsız"
        for expected, actual in zip((statistic, friedman_p), map(float, match.groups())):
            worst = max(worst, abs(expected - actual))
            count += 1
        ranks = np.mean([rankdata(-row if metric == "test_r2" else row) for row in vals], axis=0)
        lines = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("|")]
        ranks_reported = {cells[0].strip(): float(cells[1]) for cells in lines
                          if len(cells) == 2 and cells[0].strip() in methods}
        for m, rank in zip(methods, ranks):
            worst = max(worst, abs(rank - ranks_reported[m]))
            count += 1
        pvals, pairs, effects = [], [], []
        for i, j in itertools.combinations(range(len(methods)), 2):
            a, b = vals[:, i], vals[:, j]
            pvals.append(1.0 if np.array_equal(a, b) else float(wilcoxon(a, b).pvalue))
            pairs.append((methods[i], methods[j]))
            differences = a[:, None] - b[None, :]
            effects.append(float(np.mean(differences > 0) + 0.5 * np.mean(differences == 0)))
        adjusted = []
        for i, p in enumerate(pvals):
            adjusted.append(min(1.0, max((len(pvals) - sum(q < t for q in pvals)) * t
                                          for t in pvals if t <= p)))
        reported = {(c[0].strip(), c[1].strip()): tuple(map(float, c[2:5])) for c in lines
                    if len(c) == 5 and c[0].strip() in methods and c[1].strip() in methods}
        for pair, p, adj, effect in zip(pairs, pvals, adjusted, effects):
            for expected, actual in zip((p, adj, effect), reported[pair]):
                worst = max(worst, abs(expected - actual))
                count += 1
    assert worst <= 1e-6, f"en büyük denetim farkı={worst}"
    return f"{count} Friedman, sıra, Wilcoxon, Holm ve A12 karşılaştırması; en büyük mutlak fark={worst:.3g}."


TESTS = [("Bütünlük", integrity), ("Bölme adaleti", fairness),
         ("Sızıntı A: kanarya değişikliği", canary),
         ("Sızıntı B: hedef permütasyonu", permutation),
         ("Uygulama tutarlılığı: sentetik veri", synthetic),
         ("Yöntem ayrışması ve sayaçlar", differentiation),
         ("Bit düzeyinde determinizm", determinism), ("Bağımsız istatistiksel denetim", statistical_audit)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Doğrulama raporu", "",
             "Raw-Ridge bloat indeksi tanımsızdır; 120 eksik değeri izin verilen tek eksik sayısal değer grubudur.",
             "", "| Kontrol | Sonuç | Kanıt |", "|---|---|---|"]
    failures = 0
    with threadpool_limits(limits=1):
        for name, test in TESTS:
            try:
                evidence = test()
                status = "PASS"
            except Exception as exc:
                status = "FAIL"
                failures += 1
                evidence = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            print(f"{status}: {name}: {evidence}", flush=True)
            lines.append(f"| {name} | {status} | {str(evidence).replace('|', '&#124;')} |")
            (OUT / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines += ["", f"**{len(TESTS) - failures}/{len(TESTS)} PASS**"]
    (OUT / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
