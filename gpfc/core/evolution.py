"""Shared evolution machinery for SHM-GP and DepthLimit."""

from collections import OrderedDict
from dataclasses import asdict
import pickle

import numpy as np

from gpfc.core.ridge import fit_individual
from gpfc.methods.size_control import (double_tournament, prune_and_plant, statistics_tournament,
                            tarpeian_filter)
from gpfc.core.selection import LexicaseSelector, SemanticCounters, prepare_for_selection
from gpfc.core.trees import size, vary_pair

STANDARD_METHODS = (
    "SHM-GP", "DepthLimit", "DTS", "Tarpeian", "PAP", "alpha-MOGP", "TS-S", "DSA",
)
VJM_METHODS = ("VJM-GP", "VJM-GP+Cache")
METHODS = STANDARD_METHODS + VJM_METHODS


class PopulationEvaluator:
    """Cache deterministic individual evaluations within one training split."""

    def __init__(self, x_train, y_train, ridge_config, tree_config,
                 semantic_config, method, max_entries=0):
        if method not in STANDARD_METHODS:
            raise ValueError(f"Unknown method: {method}")
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        self.x_train = x_train
        self.y_train = y_train
        self.ridge_config = ridge_config
        self.tree_config = tree_config
        self.semantic_config = semantic_config
        self.method = method
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    def evaluate(self, population, counters):
        if not population:
            raise ValueError("Population must not be empty")
        models = []
        for individual in population:
            key = pickle.dumps(individual, protocol=4) if self.max_entries else None
            if key is not None and key in self.entries:
                model, delta = self.entries.pop(key)
                self.entries[key] = (model, delta)
                self.hits += 1
            else:
                self.misses += 1
                own = SemanticCounters()
                if self.method == "SHM-GP":
                    model = prepare_for_selection(
                        [individual], self.x_train, self.y_train, self.ridge_config,
                        self.tree_config, self.semantic_config, own,
                    )[0]
                else:
                    model = fit_individual(individual, self.x_train, self.y_train,
                                           self.ridge_config, self.tree_config)
                delta = asdict(own)
                if self.max_entries:
                    self.entries[key] = (model, delta)
                    if len(self.entries) > self.max_entries:
                        self.entries.popitem(last=False)
            for name, value in delta.items():
                setattr(counters, name, getattr(counters, name) + value)
            models.append(model)
        return models


def mean_tree_size(population):
    return float(np.mean([np.mean([size(tree) for tree in individual])
                          for individual in population]))


def next_population(fitted, population_size, elite_count, rng, n_features,
                    tree_config, mad_scope, method="SHM-GP"):
    if len(fitted) != population_size:
        raise ValueError("Fitted population size mismatch")
    if not 0 <= elite_count < population_size:
        raise ValueError("Invalid elite count")
    population = [model.individual for model in fitted]
    losses = np.stack([model.ridge.loocv_squared_errors for model in fitted])
    selector = LexicaseSelector(losses, mad_scope)
    elite_indices = sorted(range(population_size),
                           key=lambda i: fitted[i].ridge.mean_loocv_mse)[:elite_count]
    offspring = [population[i] for i in elite_indices]

    def select():
        if method == "DTS":
            return double_tournament(fitted, rng)
        if method == "TS-S":
            return statistics_tournament(fitted, rng)
        return selector.select(rng)

    while len(offspring) < population_size:
        candidates = []
        needed = population_size - len(offspring)
        while len(candidates) < needed:
            a = population[select()]
            b = population[select()]
            children = vary_pair(a, b, rng, n_features, tree_config)
            if method == "PAP" and rng.random() < 0.5:
                children = prune_and_plant(children, rng, n_features)
            candidates.extend(children)
        candidates = candidates[:needed]
        if method == "Tarpeian":
            candidates = tarpeian_filter(candidates, rng)
        offspring.extend(candidates)
    return offspring
