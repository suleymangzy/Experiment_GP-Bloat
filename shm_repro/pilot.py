"""Run a small, explicitly non-replication SHM integration pilot."""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from shm_repro.datasets import ROOT, load_catalog, load_config
from shm_repro.ridge import load_ridge_config, select_best_individual
from shm_repro.semantic import (
    SemanticCounters, epsilon_lexicase, load_mad_scope, load_semantic_config,
    prepare_for_selection,
)
from shm_repro.trees import initialize_population, load_tree_config, size, vary_pair


def mean_individual_tree_size(population):
    return float(np.mean([np.mean([size(tree) for tree in individual])
                          for individual in population]))


def run_pilot(x, y, seed, population_size, generations, elites, tree_config,
              ridge_config, semantic_config, mad_scope):
    if population_size < 2 or generations < 1 or not 0 <= elites < population_size:
        raise ValueError("Invalid pilot population, generation, or elite count")
    indices = np.arange(len(y))
    train, test = train_test_split(indices, test_size=0.2, random_state=seed, shuffle=True)
    x_train, y_train = x[train], y[train]
    rng = np.random.default_rng(seed)
    population = initialize_population(rng, population_size, x.shape[1], tree_config)
    counters = SemanticCounters()
    curves = []
    for generation in range(generations + 1):
        before_size = mean_individual_tree_size(population)
        fitted = prepare_for_selection(population, x_train, y_train, ridge_config, tree_config,
                                       semantic_config, counters)
        population = [model.individual for model in fitted]
        best = select_best_individual(fitted)
        curves.append({
            "generation": generation,
            "mean_tree_size_before": before_size,
            "mean_tree_size_after": mean_individual_tree_size(population),
            "mean_trees_per_individual": float(np.mean([len(ind) for ind in population])),
            "best_train_loocv_mse": best.ridge.mean_loocv_mse,
            **asdict(counters),
        })
        if generation == generations:
            break
        losses = np.stack([model.ridge.loocv_squared_errors for model in fitted])
        elite_indices = sorted(range(len(fitted)),
                               key=lambda i: fitted[i].ridge.mean_loocv_mse)[:elites]
        offspring = [population[i] for i in elite_indices]
        while len(offspring) < population_size:
            a = population[epsilon_lexicase(losses, rng, mad_scope)]
            b = population[epsilon_lexicase(losses, rng, mad_scope)]
            children = vary_pair(a, b, rng, x.shape[1], tree_config)
            offspring.extend(children[:population_size - len(offspring)])
        population = offspring
    split_hash = hashlib.sha256(
        np.asarray(train, dtype="<i8").tobytes() + np.asarray(test, dtype="<i8").tobytes()
    ).hexdigest()
    summary = {
        "label": "pilot_not_thesis_replication",
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "elite_count": elites,
        "training_samples": len(train),
        "test_samples": len(test),
        "split_sha256": split_hash,
        "test_r2": float(r2_score(y[test], best.predict(x[test]))),
        "counters": asdict(counters),
    }
    return curves, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="192_vineyard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--elites", type=int, default=2)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results_thesis" / "pilot_stage4")
    args = parser.parse_args()
    selected = load_catalog(load_config(args.config))
    dataset = selected[selected["dataset"] == args.dataset]
    if len(dataset) != 1:
        raise ValueError(f"Dataset not in selected PMLB catalog: {args.dataset}")
    path = ROOT / "data_cache" / args.dataset / f"{args.dataset}.tsv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Pilot requires a cached dataset: {path}")
    frame = pd.read_csv(path, sep="\t", compression="gzip")
    if ("target" not in frame or len(frame) != int(dataset["n_instances"].iloc[0])
            or frame.shape[1] - 1 != int(dataset["n_features"].iloc[0])):
        raise ValueError("Cached dataset does not match PMLB metadata")
    x = frame.drop(columns="target").to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Pilot dataset contains non-finite values")
    for name in ("generation_curves.csv", "summary.json"):
        if (args.output / name).exists():
            raise FileExistsError(f"Refusing to overwrite pilot output: {args.output / name}")
    start = time.perf_counter()
    curves, summary = run_pilot(
        x, y, args.seed, args.population, args.generations, args.elites,
        load_tree_config(args.config), load_ridge_config(args.config),
        load_semantic_config(args.config), load_mad_scope(args.config),
    )
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    summary.update(dataset=args.dataset, data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   elapsed_seconds=time.perf_counter() - start, config=config)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "generation_curves.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=curves[0].keys())
        writer.writeheader()
        writer.writerows(curves)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"curves": curves, "summary": summary}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
