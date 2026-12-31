"""Selection operators used by the bloat-control methods."""

import logging

import numpy as np
from deap import base, tools
from scipy.stats import wilcoxon

from gpfc.core.trees import ARITY, depth, evaluate, paths, random_tree, replace, size, subtree


LOGGER = logging.getLogger(__name__)


def individual_size(model):
    return sum(size(tree) for tree in model.individual)


def tarpeian_filter(offspring, rng, rate=0.3):
    if not offspring or not 0 <= rate <= 1:
        raise ValueError("Invalid Tarpeian offspring or rate")
    sizes = [sum(size(tree) for tree in individual) for individual in offspring]
    average = float(np.mean(sizes))
    return [individual for individual, nodes in zip(offspring, sizes)
            if nodes <= average or rng.random() >= rate]


def prune_and_plant(offspring, rng, n_features):
    if not offspring or n_features < 1:
        raise ValueError("Invalid prune-and-plant offspring or feature count")
    result = []
    for individual in offspring:
        pruned, planted = [], []
        for tree in individual:
            eligible = [path for path in paths(tree)
                        if path and subtree(tree, path)[0] in ARITY]
            if not eligible:
                pruned.append(tree)
                planted.append(tree)
                continue
            selected = eligible[int(rng.integers(len(eligible)))]
            planted.append(subtree(tree, selected))
            terminal = ("x", int(rng.integers(n_features)))
            pruned.append(replace(tree, selected, terminal))
        result.extend((tuple(pruned), tuple(planted)))
    return result


def approximate_subtrees(offspring, scaled_x, rng, tree_config):
    if not offspring:
        raise ValueError("DSA requires nonempty offspring")
    average = float(np.mean([size(tree) for individual in offspring for tree in individual]))
    result = []
    changes = 0
    for individual in offspring:
        trees = []
        for tree in individual:
            updated = tree
            if size(tree) > average:
                options = list(paths(tree))
                selected = options[int(rng.integers(len(options)))]
                original = subtree(tree, selected)
                if size(original) > 3:
                    replacement = None
                    for _ in range(1000):
                        trial = random_tree(
                            rng, scaled_x.shape[1], tree_config.mutation_min_depth,
                            tree_config.mutation_max_depth, tree_config.mutation_method,
                            grow_terminal_probability=tree_config.grow_terminal_probability,
                        )
                        if size(trial) + 2 < size(original):
                            replacement = trial
                            break
                    if replacement is None:
                        LOGGER.warning("DSA could not generate a smaller subtree in 1000 attempts")
                    else:
                        old_values = evaluate(original, scaled_x, tree_config.sqrt_mode)
                        new_values = evaluate(replacement, scaled_x, tree_config.sqrt_mode)
                        with np.errstate(over="raise", divide="raise", invalid="raise"):
                            denominator = float(np.dot(new_values, new_values))
                            if denominator == 0:
                                LOGGER.warning("DSA replacement has zero semantics; tree unchanged")
                            else:
                                coefficient = float(np.dot(new_values, old_values) / denominator)
                                if not np.isfinite(coefficient):
                                    raise FloatingPointError("DSA coefficient is nonfinite")
                                candidate = replace(
                                    tree, selected, ("mul", ("const", coefficient), replacement)
                                )
                                if depth(candidate) <= tree_config.max_depth:
                                    updated = candidate
                                    changes += 1
            trees.append(updated)
        result.append(tuple(trees))
    return result, changes


class _AlphaFitness(base.Fitness):
    weights = (-1.0, -1.0)


class _AlphaCandidate:
    def __init__(self, model, objectives):
        self.model = model
        self.fitness = _AlphaFitness(objectives)


def alpha_environmental_selection(parents, offspring, state, elite_count=2, step=90):
    if not parents or not 0 <= elite_count <= len(parents):
        raise ValueError("Invalid alpha-MOGP population or elite count")
    models = list(parents) + list(offspring)
    if len(models) < len(parents):
        raise ValueError("Insufficient alpha-MOGP candidates")
    alpha = float(state["alpha"])
    sizes = [individual_size(model) for model in models]
    parent_sizes = sizes[:len(parents)]
    previous_min = state.get("min_size")
    previous_max = state.get("max_size")
    low = min(parent_sizes) if previous_min is None else min(previous_min, *parent_sizes)
    high = max(parent_sizes) if previous_max is None else max(previous_max, *parent_sizes)
    largest = max(sizes)
    candidates = [
        _AlphaCandidate(model, (model.ridge.mean_loocv_mse,
                                nodes / largest + alpha * model.ridge.mean_loocv_mse))
        for model, nodes in zip(models, sizes)
    ]
    front = tools.sortNondominated(candidates, len(candidates), first_front_only=True)[0]
    elites = sorted(candidates[:len(parents)],
                    key=lambda item: item.model.ridge.mean_loocv_mse)[:elite_count]
    elite_ids = {id(item) for item in elites}
    remaining = [item for item in candidates if id(item) not in elite_ids]
    chosen = elites + tools.selNSGA2(remaining, len(parents) - elite_count)
    if high != low:
        angle = np.degrees(np.arctan(alpha))
        front_mean = np.mean([individual_size(item.model) for item in front])
        angle += (high + low - 2 * front_mean) * step / (high - low)
        alpha = float(np.tan(np.radians(np.clip(angle, 0, 90))))
    return [item.model for item in chosen], {
        "alpha": alpha, "min_size": low, "max_size": high,
    }


def double_tournament(models, rng, tournament_size=7, parsimony=1.4):
    if not models or tournament_size < 1 or not 1 <= parsimony <= 2:
        raise ValueError("Invalid double tournament parameters")

    def fitness_tournament():
        candidates = rng.integers(len(models), size=tournament_size)
        return min(candidates, key=lambda i: models[i].ridge.mean_loocv_mse)

    first, second = fitness_tournament(), fitness_tournament()
    a, b = individual_size(models[first]), individual_size(models[second])
    if a == b:
        return int(first if rng.random() < 0.5 else second)
    smaller, larger = (first, second) if a < b else (second, first)
    return int(smaller if rng.random() < parsimony / 2 else larger)


def statistics_tournament(models, rng, tournament_size=7):
    if not models or tournament_size < 1:
        raise ValueError("Invalid statistics tournament parameters")
    current = int(rng.integers(len(models)))
    for _ in range(tournament_size):
        candidate = int(rng.integers(len(models)))
        a = models[current]
        b = models[candidate]
        errors_a = np.asarray(a.ridge.loocv_squared_errors)
        errors_b = np.asarray(b.ridge.loocv_squared_errors)
        if np.array_equal(errors_a, errors_b):
            continue
        if wilcoxon(errors_a, errors_b).pvalue < 0.05:
            if b.ridge.mean_loocv_mse < a.ridge.mean_loocv_mse:
                current = candidate
        elif individual_size(b) < individual_size(a):
            current = candidate
    return current
