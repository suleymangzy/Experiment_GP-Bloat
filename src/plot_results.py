"""Deney sonuçlarından tek renkli şekiller üret."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata

from data import DATASETS, ROOT
from methods import METHODS

COLORS = ("#000000", "#333333", "#666666", "#999999", "#000000", "#666666")
STYLES = ("-", "--", "-.", ":", "--", "-.")
MARKERS = ("o", "s", "^", "D", "x", "o")
plt.rcParams.update({"figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
                     "savefig.facecolor": "#FFFFFF", "text.color": "#000000",
                     "axes.labelcolor": "#000000", "xtick.color": "#000000",
                     "ytick.color": "#000000", "axes.edgecolor": "#000000",
                     "font.size": 9})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    # Kenar yumuşatmayı istenen gri tonlama paletine indir.
    image = Image.open(path).convert("L")
    array = np.asarray(image, dtype=np.int16)
    palette = np.array([0, 51, 102, 153, 255], dtype=np.int16)
    quantized = palette[np.argmin(abs(array[..., None] - palette), axis=2)].astype(np.uint8)
    Image.fromarray(quantized, mode="L").save(path, dpi=(300, 300))


def line(ax, data, method, index):
    ax.plot(data.index, data.values, color=COLORS[index], linestyle=STYLES[index],
            marker=MARKERS[index], markevery=max(1, len(data) // 8),
            markersize=3, linewidth=1.2, label=method)


def generate(output):
    raw = pd.read_csv(output / "raw_results.csv")
    curves = pd.read_csv(output / "generation_curves.csv")
    dest = output / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in DATASETS if d in curves.dataset.unique()]

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), squeeze=False)
    for ax, dataset in zip(axes.flat, datasets):
        subset = curves[curves.dataset == dataset]
        for i, method in enumerate(METHODS[1:], 1):
            series = subset[subset.method == method].groupby("generation").mean_total_nodes.mean()
            line(ax, series, method, i)
        ax.set_title(dataset)
        ax.set_xlabel("Nesil")
        ax.set_ylabel("Ortalama toplam düğüm")
    for ax in list(axes.flat)[len(datasets):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=6)
    save(fig, dest / "fig1_bloat_trajectories.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, method in enumerate(METHODS[1:], 1):
        series = curves[curves.method == method].groupby("generation").vanneschi_bloat_index.mean()
        line(ax, series, method, i)
    ax.set_yscale("symlog", linthresh=1)
    ax.set(xlabel="Nesil", ylabel="Vanneschi bloat indeksi (symlog)")
    ax.legend()
    save(fig, dest / "fig2_vanneschi_bloat_index.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, method in enumerate(METHODS[1:], 1):
        group = raw[raw.method == method]
        ax.errorbar(group.total_nodes.mean(), group.test_r2.mean(),
                    xerr=group.total_nodes.std(), yerr=group.test_r2.std(),
                    color=COLORS[i], marker=MARKERS[i], linestyle="none",
                    capsize=3, label=method)
    ax.axhline(raw[raw.method == "Raw-Ridge"].test_r2.mean(), color="#000000",
               linestyle="--", label="Raw-Ridge")
    ax.set(xlabel="Ortalama toplam düğüm (hata çubukları: SS)",
           ylabel="Ortalama test R2 (hata çubukları: SS)")
    ax.legend()
    save(fig, dest / "fig3_accuracy_vs_size_pareto.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric, title in zip(axes, ("test_r2", "total_nodes"), ("Test R2", "Toplam düğüm")):
        blocks = raw.pivot_table(index="dataset", columns="method", values=metric,
                                 aggfunc="median").reindex(columns=METHODS)
        values = blocks.to_numpy()
        ranks = np.array([rankdata(-row if metric == "test_r2" else row) for row in values]).mean(axis=0)
        ax.barh(METHODS, ranks, color=[COLORS[i] for i in range(len(METHODS))],
                edgecolor="#000000")
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Ortalama Friedman sırası (küçük daha iyi)")
    save(fig, dest / "fig4_friedman_ranks.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    means = raw.groupby("method").runtime_sec.mean().reindex(METHODS)
    ax.barh(METHODS, means, color=COLORS, edgecolor="#000000")
    ax.invert_yaxis()
    ax.set_xlabel("Koşu başına ortalama duvar saati süresi (sn)")
    save(fig, dest / "fig5_runtime_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    generate(ROOT / "results" / "smoke" if args.smoke else ROOT / "results")
