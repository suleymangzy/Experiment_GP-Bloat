"""Deney sonuçlarından tek renkli (gri tonlamalı) şekiller üret."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata

from data import DATASETS, ROOT
from methods import METHODS
from report import METRICS, compared_methods

COLORS = dict(zip(METHODS, ("#000000", "#000000", "#666666", "#999999", "#333333", "#666666")))
STYLES = dict(zip(METHODS, ("--", "-", "--", "-.", ":", "-")))
MARKERS = dict(zip(METHODS, ("*", "o", "s", "^", "D", "x")))
GP_METHODS = METHODS[1:]
plt.rcParams.update({"figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
                     "savefig.facecolor": "#FFFFFF", "text.color": "#000000",
                     "axes.labelcolor": "#000000", "xtick.color": "#000000",
                     "ytick.color": "#000000", "axes.edgecolor": "#000000",
                     "font.size": 9})


def save(fig, path):
    fig.savefig(path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)
    # Kenar yumuşatmayı istenen gri tonlama paletine indir.
    image = Image.open(path).convert("L")
    array = np.asarray(image, dtype=np.int16)
    palette = np.array([0, 51, 102, 153, 255], dtype=np.int16)
    quantized = palette[np.argmin(abs(array[..., None] - palette), axis=2)].astype(np.uint8)
    Image.fromarray(quantized, mode="L").save(path, dpi=(300, 300))


def line(ax, data, method):
    ax.plot(data.index, data.values, color=COLORS[method], linestyle=STYLES[method],
            marker=MARKERS[method], markevery=max(1, len(data) // 8),
            markersize=4, linewidth=1.3, label=method)


def dataset_grid(datasets):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), squeeze=False)
    for ax in list(axes.flat)[len(datasets):]:
        ax.set_visible(False)
    for ax, dataset in zip(axes.flat, datasets):
        ax.set_title(dataset)
    return fig, axes


def shared_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, -0.04))


def bloat_trajectories(curves, datasets, path):
    fig, axes = dataset_grid(datasets)
    for ax, dataset in zip(axes.flat, datasets):
        subset = curves[curves.dataset == dataset]
        for method in GP_METHODS:
            line(ax, subset[subset.method == method].groupby("generation").mean_total_nodes.median(), method)
        ax.set_yscale("log")
        ax.set_xlabel("Nesil")
    for ax in axes[:, 0]:
        ax.set_ylabel("Popülasyon ortalama düğüm sayısı")
    fig.tight_layout()
    shared_legend(fig, axes.flat[0])
    save(fig, path)


def bloat_index_curve(curves, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method in GP_METHODS:
        line(ax, curves[curves.method == method].groupby("generation").vanneschi_bloat_index.median(), method)
    ax.axhline(0, color="#000000", linewidth=0.6)
    ax.set_yscale("symlog", linthresh=1)
    ax.set(xlabel="Nesil", ylabel="Vanneschi bloat indeksi, medyan (symlog)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, path)


def accuracy_vs_size(raw, datasets, path):
    fig, axes = dataset_grid(datasets)
    for ax, dataset in zip(axes.flat, datasets):
        subset = raw[raw.dataset == dataset]
        for method in GP_METHODS:
            group = subset[subset.method == method]
            nodes, r2 = group.total_nodes.quantile([.25, .5, .75]), group.test_r2.quantile([.25, .5, .75])
            ax.errorbar(nodes[.5], r2[.5], xerr=[[nodes[.5] - nodes[.25]], [nodes[.75] - nodes[.5]]],
                        yerr=[[r2[.5] - r2[.25]], [r2[.75] - r2[.5]]], color=COLORS[method],
                        marker=MARKERS[method], markersize=6, linestyle="none", capsize=3,
                        elinewidth=0.8, label=method)
        ax.axhline(subset[subset.method == "Raw-Ridge"].test_r2.median(), color="#000000",
                   linestyle="--", linewidth=0.9, label="Raw-Ridge")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Toplam düğüm (log)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test R2")
    fig.tight_layout()
    shared_legend(fig, axes.flat[0])
    save(fig, path)


def friedman_ranks(raw, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, metric in zip(axes.flat, ("test_r2", "overfit_gap", "total_nodes", "bloat_index_final")):
        methods = compared_methods(metric)
        values = raw.pivot_table(index="dataset", columns="method", values=metric,
                                 aggfunc="median").reindex(columns=methods).to_numpy()
        ranks = np.mean([rankdata(-row if metric == "test_r2" else row) for row in values], axis=0)
        bars = ax.barh(methods, ranks, color=[COLORS[m] for m in methods], edgecolor="#000000")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xlim(0, len(methods) + 0.6)
        ax.invert_yaxis()
        ax.set_title(METRICS[metric])
        ax.set_xlabel("Ortalama Friedman sırası (küçük daha iyi)")
    fig.tight_layout()
    save(fig, path)


def runtime_distribution(raw, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [raw[raw.method == m].runtime_sec.to_numpy() for m in METHODS]
    ax.boxplot(data, vert=False, tick_labels=METHODS, medianprops=dict(color="#000000", linewidth=2),
               flierprops=dict(marker=".", markersize=3))
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Koşu süresi (sn, log ölçek)")
    fig.tight_layout()
    save(fig, path)


def generate(output):
    raw = pd.read_csv(output / "raw_results.csv")
    curves = pd.read_csv(output / "generation_curves.csv")
    dest = output / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in DATASETS if d in curves.dataset.unique()]
    bloat_trajectories(curves, datasets, dest / "fig1_bloat_trajectories.png")
    bloat_index_curve(curves, dest / "fig2_vanneschi_bloat_index.png")
    accuracy_vs_size(raw, datasets, dest / "fig3_accuracy_vs_size_pareto.png")
    friedman_ranks(raw, dest / "fig4_friedman_ranks.png")
    runtime_distribution(raw, dest / "fig5_runtime_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    generate(ROOT / "results" / "smoke" if args.smoke else ROOT / "results")
