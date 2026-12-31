"""Run a small, explicitly non-replication SHM integration pilot."""

import hashlib
from dataclasses import asdict

import numpy as np
from sklearn.metrics import r2_score

from gpfc.core.data import split_indices
from gpfc.core.ridge import select_best_individual
from gpfc.core.selection import (
    SemanticCounters, epsilon_lexicase, prepare_for_selection,
)
from gpfc.core.trees import initialize_population, size, vary_pair


def mean_individual_tree_size(population):
    return float(np.mean([np.mean([size(tree) for tree in individual])
                          for individual in population]))


def run_pilot(x, y, seed, population_size, generations, elites, tree_config,
              ridge_config, semantic_config, mad_scope):
    if population_size < 2 or generations < 1 or not 0 <= elites < population_size:
        raise ValueError("Invalid pilot population, generation, or elite count")
    train, test = split_indices(len(y), seed)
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
            "dsa_changed_trees": 0,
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
        "test_r2": float(r2_score(y[test], np.clip(best.predict(x[test]),
                                                   y_train.min(), y_train.max()))),
        "counters": asdict(counters),
    }
    return curves, summary
