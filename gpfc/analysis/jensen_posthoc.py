"""Kesifsel Jensen analizi; deney evrimini yeniden calistirmaz.

Kaynak: suleymangzy/vjm-gp-pilot, a61f9f6761acc51781b513010abe5a512cd19b76:
vjm_pilot/vjm_gp.py:27-38, vjm_pilot/objectives.py:31-36,
vjm_pilot/config.py:16-18, vjm_pilot/vicinal.py:22-81.
Pilot olcusu, her egitim ornegi icin K karisimin karesel Jensen farkinin
maksimumunun ornekler uzerindeki ortalamasidir. K=10.

Onceden belirlenmis analiz: Sekiz GP yonteminin 320 checkpoint'indeki secili
agaclar yeniden fit edilir ve butun test R2 degerleri 1e-10 mutlak toleransla
dogrulanmadan Jensen hesaplanmaz. RidgeCV dahil edilmez. Her kume/tohum icin
ayri deterministik RNG (SHA256 ile kume adi ve tohum), her egitim ornegi icin
kendisi disinda esit olasilikli 10 es ve Beta(10,10) lambda uretir; tum
yontemler ayni ciftleri kullanir. Bu basit ornekleme pilotun etikete dayali
es secimi ve manifold elemesinin yeniden uretimi degildir. Pilotun sonlu mu
elemesi egitim etiketlerini kullanir; burada eleme uygulanmaz.

Mixup ham girdi uzayindadir (egitimde fit edilmis affine StandardScaler ile
standartlastirilmis uzayda mixup ile esdeger); Jensen icin model tahminleri
egitim hedefi standardizasyonu uzayinda ve kirpmasizdir. R2 dogrulamasinda
ise tahminler ana deneydeki gibi ham hedefin egitim min/max araligina kirpilir.
Kume ici Spearman korelasyonlari 40 yontem-tohum gozlemini birlestirir;
bagimli eslesmeler sebebiyle yalniz betimleyicidir, p-degeri verilmez.
Yontem siralari kume icinde bes tohum medyanlarindan hesaplanir: Jensen ve
egitim-test farki dusukten yuksege, test R2 yuksekten dusuge; esitliklerde
ortalama sira. Sonuclar yalniz results/jensen_posthoc altina yazilir.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from gpfc.experiment.run_single import ROOT, tuples
from gpfc.core.data import split_indices
from gpfc.core.ridge import fit_individual, load_ridge_config
from gpfc.experiment.run_all import DEFAULT_CONFIG, datasets, load_config, validate_main_design
from gpfc.core.trees import load_tree_config


K = 10
R2_ATOL = 1e-10
PILOT_COMMIT = "a61f9f6761acc51781b513010abe5a512cd19b76"


def mixup_pairs(dataset, seed, n):
    if n < 2:
        raise ValueError("Mixup en az iki egitim ornegi gerektirir")
    key = f"jensen-analysis-v1:{dataset}:{seed}".encode("utf-8")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))
    rows = np.arange(n)[None, :]
    partners = rng.integers(0, n - 1, size=(K, n))
    partners += partners >= rows
    return partners, rng.beta(10.0, 10.0, size=(K, n))


def jensen_gap(predictions, mixed_predictions, partners, lambdas):
    """Pilot objectives.py:31-36: ortalama(ornek basina maksimum kare fark)."""
    predictions = np.asarray(predictions)
    mixed_predictions = np.asarray(mixed_predictions)
    partners = np.asarray(partners)
    lambdas = np.asarray(lambdas)
    if (predictions.ndim != 1 or partners.ndim != 2
            or partners.shape != lambdas.shape or partners.shape != mixed_predictions.shape
            or partners.shape[1] != len(predictions)
            or np.any(partners < 0) or np.any(partners >= len(predictions))):
        raise ValueError("Uyumsuz Jensen girdileri")
    mixture = lambdas * predictions[None, :] + (1 - lambdas) * predictions[partners]
    result = float(np.mean(np.max((mixed_predictions - mixture) ** 2, axis=0)))
    if not np.isfinite(result):
        raise FloatingPointError("Jensen sonucu sonlu degil")
    return result


def reconstruct_all(config, raw):
    ridge_config = load_ridge_config(DEFAULT_CONFIG)
    tree_config = load_tree_config(DEFAULT_CONFIG)
    models = []
    for dataset, group in datasets(config):
        data_path = raw / "datasets" / f"{dataset}.npz"
        data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
        with np.load(data_path, allow_pickle=False) as archive:
            X, y = archive["X"], archive["y"]
        for seed in config["seeds"]:
            train, test = split_indices(len(y), seed)
            split_hash = hashlib.sha256(
                np.asarray(train, dtype="<i8").tobytes()
                + np.asarray(test, dtype="<i8").tobytes()
            ).hexdigest()
            for method in config["methods"]:
                path = raw / "runs" / dataset / method / f"seed_{seed:02d}"
                checkpoint = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
                summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                if (not checkpoint["complete"] or checkpoint["summary"] != summary
                        or checkpoint["fingerprint"] != summary["run_fingerprint"]
                        or summary["config"] != config
                        or (summary["dataset"], summary["seed"], summary["method"])
                        != (dataset, seed, method)
                        or summary["versions"]["dataset_sha256"] != data_hash
                        or summary["split_sha256"] != split_hash
                        or not np.isfinite(summary["gap"])
                        or abs(summary["gap"] - (summary["train_r2"] - summary["test_r2"]))
                        > R2_ATOL):
                    raise ValueError(f"Checkpoint, veri veya bolme uyusmazligi: {path}")
                model = fit_individual(tuples(summary["best_individual"]), X[train], y[train],
                                       ridge_config, tree_config)
                low, high = y[train].min(), y[train].max()
                for label, indices in (("train", train), ("test", test)):
                    predicted = np.clip(model.predict(X[indices]), low, high)
                    actual = float(r2_score(y[indices], predicted))
                    recorded = summary[f"{label}_r2"]
                    if (not np.isfinite(actual) or not np.isfinite(recorded)
                            or abs(actual - recorded) > R2_ATOL):
                        raise ValueError(f"{path}: {label} R2 uyusmazligi: "
                                         f"{actual!r} != {recorded!r}")
                models.append((dataset, group, seed, method, model, X[train], summary))
    if len(models) != 320:
        raise ValueError(f"320 GP modeli bekleniyordu, bulunan: {len(models)}")
    return models


def calculate(models):
    pairs = {}
    rows = []
    for dataset, group, seed, method, model, x, summary in models:
        key = (dataset, seed)
        if key not in pairs:
            pairs[key] = mixup_pairs(dataset, seed, len(x))
        partners, lambdas = pairs[key]
        mixed = lambdas[:, :, None] * x[None, :, :] + (1 - lambdas[:, :, None]) * x[partners]
        pred = model.target_scaler.transform(model.predict(x).reshape(-1, 1)).ravel()
        vic = model.target_scaler.transform(
            model.predict(mixed.reshape(-1, x.shape[1])).reshape(-1, 1)
        ).reshape(partners.shape)
        rows.append({"dataset": dataset, "group": group, "seed": seed, "method": method,
                     "jensen_gap": jensen_gap(pred, vic, partners, lambdas),
                     "train_r2": summary["train_r2"], "test_r2": summary["test_r2"],
                     "generalization_gap": summary["gap"]})
    return pd.DataFrame(rows)


def summarize(frame):
    correlations = []
    for dataset, subset in frame.groupby("dataset", sort=True):
        if len(subset) != 40:
            raise ValueError(f"{dataset}: 40 gozlem bekleniyor")
        for metric in ("test_r2", "generalization_gap"):
            a, b = subset["jensen_gap"], subset[metric]
            defined = a.nunique() > 1 and b.nunique() > 1
            rho = float(spearmanr(a, b).statistic) if defined else np.nan
            correlations.append({"dataset": dataset, "metric": metric, "n": len(subset),
                                 "spearman_rho": rho,
                                 "status": "ok" if defined else "undefined_constant"})
    medians = frame.groupby(["dataset", "method"], as_index=False)[
        ["jensen_gap", "test_r2", "generalization_gap"]
    ].median()
    for metric, direction in (("jensen_gap", 1), ("test_r2", -1),
                              ("generalization_gap", 1)):
        medians[metric + "_rank"] = medians.groupby("dataset")[metric].transform(
            lambda values: rankdata(direction * values, method="average")
        )
    return pd.DataFrame(correlations), medians


def main():
    config = load_config(DEFAULT_CONFIG)
    validate_main_design(config)
    with threadpool_limits(limits=1):
        models = reconstruct_all(config, ROOT / "results" / "raw")
        print("320 modelin egitim ve test R2 degerleri dogrulandi.", flush=True)
        frame = calculate(models)
        correlations, ranks = summarize(frame)
    output = ROOT / "results" / "jensen"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "runs.csv", index=False, lineterminator="\n")
    correlations.to_csv(output / "correlations.csv", index=False, lineterminator="\n")
    ranks.to_csv(output / "method_ranks.csv", index=False, lineterminator="\n")
    print(f"Kesifsel sonuclar: {output}", flush=True)


if __name__ == "__main__":
    main()
