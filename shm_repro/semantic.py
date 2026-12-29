"""Semantic hoist, training-only pruning, and automatic epsilon-lexicase."""

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import yaml

from shm_repro.ridge import fit_individual
from shm_repro.trees import ARITY, evaluate, paths, replace, size, subtree


@dataclass(frozen=True)
class SemanticConfig:
    check_duplicates: bool
    hash_mode: str
    underfilled_policy: str
    empty_policy: str
    equivalent_prune: bool
    constant_prune: bool
    absolute_tolerance: float
    relative_tolerance: float
    pruning_order: str
    reevaluation: str

    def __post_init__(self):
        for key in ("check_duplicates", "equivalent_prune", "constant_prune"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        for key, allowed in (
            ("hash_mode", {"structural", "semantic"}),
            ("underfilled_policy", {"keep", "raise"}),
            ("empty_policy", {"keep_original", "raise"}),
            ("pruning_order", {"before_hoist", "after_hoist"}),
            ("reevaluation", {"on_change", "always"}),
        ):
            if getattr(self, key) not in allowed:
                raise ValueError(f"Invalid {key}")
        for key in ("absolute_tolerance", "relative_tolerance"):
            value = getattr(self, key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative")


@dataclass
class SemanticCounters:
    hoist_calls: int = 0
    hoist_changed: int = 0
    underfilled: int = 0
    empty: int = 0
    duplicate_skips: int = 0
    equivalent_prunes: int = 0
    constant_prunes: int = 0
    reevaluations: int = 0


def load_semantic_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("shm"), dict):
        raise ValueError("Missing shm configuration")
    try:
        return SemanticConfig(**config["shm"])
    except TypeError as error:
        raise ValueError(f"Invalid shm configuration: {error}") from error


def load_mad_scope(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    section = config.get("lexicase") if isinstance(config, dict) else None
    if not isinstance(section, dict) or set(section) != {"mad_scope"}:
        raise ValueError("Invalid lexicase configuration")
    scope = section["mad_scope"]
    if scope not in {"population", "candidates"}:
        raise ValueError("Invalid lexicase mad_scope")
    return scope


def semantic_hoist(individual, x_train, y_train, config, counters, sqrt_mode="absolute",
                   expected_tree_count=None, use_cache=True):
    if not individual:
        raise ValueError("Cannot hoist an empty individual")
    if expected_tree_count is None:
        expected_tree_count = len(individual)
    if type(expected_tree_count) is not int or expected_tree_count < len(individual):
        raise ValueError("Invalid expected tree count")
    target = np.asarray(y_train, dtype=float)
    if target.ndim != 1 or len(target) == 0 or len(target) != len(x_train) or not np.isfinite(target).all():
        raise ValueError("Hoist target must be finite and match training samples")

    def direction(values):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            centered = values - values.mean()
            scale = np.max(np.abs(centered))
            if not np.isfinite(scale):
                raise FloatingPointError("Non-finite semantic centering")
            if scale == 0:
                return None
            scaled = centered / scale
            return scaled / np.linalg.norm(scaled)

    target_direction = direction(target)
    candidates = []
    scores = {}
    for tree in individual:
        tree_candidates = []
        for path in paths(tree):
            candidate = subtree(tree, path)
            cache_key = pickle.dumps(candidate, protocol=4) if use_cache else None
            if cache_key is not None and cache_key in scores:
                score, key = scores[cache_key]
            else:
                values = evaluate(candidate, x_train, sqrt_mode)
                candidate_direction = direction(values)
                score = (abs(float(np.dot(candidate_direction, target_direction)))
                         if candidate_direction is not None and target_direction is not None else 0.0)
                if not np.isfinite(score):
                    raise FloatingPointError("Non-finite semantic similarity")
                key = candidate if config.hash_mode == "structural" else values.tobytes()
                if cache_key is not None:
                    scores[cache_key] = (score, key)
            tree_candidates.append((candidate, score, key))
        candidates.append(tree_candidates)
    counters.hoist_calls += 1
    selected, seen = [], set()
    while len(selected) < len(individual):
        success = False
        for tree_candidates in candidates:
            best, best_score, best_key = None, 0.0, None
            for candidate, score, key in tree_candidates:
                if score > best_score:
                    if config.check_duplicates and key in seen:
                        counters.duplicate_skips += 1
                        continue
                    best, best_score, best_key = candidate, score, key
            if best is not None:
                selected.append(best)
                seen.add(best_key)
                success = True
            if len(selected) == len(individual):
                break
        if not success:
            break
    if not selected:
        counters.empty += 1
        if config.empty_policy == "raise":
            raise ValueError("Hoist found no positive-scoring subtree")
        return individual
    if len(selected) < expected_tree_count:
        counters.underfilled += 1
        if config.underfilled_policy == "raise":
            raise ValueError("Hoist returned fewer trees than its input")
    result = tuple(selected)
    counters.hoist_changed += int(result != individual)
    return result


def simplify_tree(tree, x_train, config, counters, sqrt_mode="absolute", use_cache=True):
    values_cache = {}

    def values(node):
        key = pickle.dumps(node, protocol=4) if use_cache else None
        if key is not None and key in values_cache:
            return values_cache[key]
        result = evaluate(node, x_train, sqrt_mode)
        if key is not None:
            values_cache[key] = result
        return result

    original_values = values(tree)
    if len(original_values) == 0:
        raise ValueError("Pruning requires nonempty training samples")

    def close(a, b):
        return np.allclose(a, b, atol=config.absolute_tolerance,
                           rtol=config.relative_tolerance)

    while True:
        changed = False
        for path in sorted(paths(tree), key=len, reverse=True):
            node = subtree(tree, path)
            if node[0] not in ARITY:
                continue
            node_values = values(node)
            options = []
            if config.constant_prune and close(node_values, node_values[0]):
                options.append((("const", float(node_values[0])), "constant_prunes"))
            if config.equivalent_prune:
                for child in node[1:]:
                    if close(node_values, values(child)):
                        options.append((child, "equivalent_prunes"))
            for candidate, counter in options:
                if size(candidate) >= size(node):
                    continue
                updated = replace(tree, path, candidate)
                if close(values(updated), original_values):
                    tree = updated
                    setattr(counters, counter, getattr(counters, counter) + 1)
                    changed = True
                    break
            if changed:
                break
        if not changed:
            return tree


def prepare_for_selection(population, x_train, y_train, ridge_config, tree_config,
                          semantic_config, counters):
    if not population:
        raise ValueError("Population must not be empty")
    prepared = []
    for individual in population:
        initial = fit_individual(individual, x_train, y_train, ridge_config, tree_config)
        scaled_x = initial.input_scaler.transform(x_train)
        scaled_y = initial.target_scaler.transform(np.asarray(y_train).reshape(-1, 1)).ravel()

        def prune(trees):
            return tuple(simplify_tree(tree, scaled_x, semantic_config, counters,
                                       tree_config.sqrt_mode) for tree in trees)

        working = individual
        if semantic_config.pruning_order == "before_hoist":
            working = prune(working)
        working = semantic_hoist(working, scaled_x, scaled_y, semantic_config, counters,
                                 tree_config.sqrt_mode, tree_config.trees_per_individual)
        if semantic_config.pruning_order == "after_hoist":
            working = prune(working)
        if working != individual or semantic_config.reevaluation == "always":
            initial = fit_individual(working, x_train, y_train, ridge_config, tree_config)
            counters.reevaluations += 1
        prepared.append(initial)
    return prepared


def epsilon_lexicase(losses, rng, mad_scope="population"):
    return LexicaseSelector(losses, mad_scope).select(rng)


class LexicaseSelector:
    """Reuse population MADs only while the loss matrix remains unchanged."""

    def __init__(self, losses, mad_scope="population"):
        losses = np.array(losses, dtype=float, copy=True)
        if (losses.ndim != 2 or not losses.shape[0] or not losses.shape[1]
                or not np.isfinite(losses).all() or np.any(losses < 0)):
            raise ValueError("Losses must be a nonempty finite nonnegative 2D array")
        if mad_scope not in {"population", "candidates"}:
            raise ValueError("Invalid mad_scope")
        self.losses = losses
        self.mad_scope = mad_scope
        self.population_mads = {}

    def select(self, rng):
        return _epsilon_lexicase(self.losses, rng, self.mad_scope, self.population_mads)


def _epsilon_lexicase(losses, rng, mad_scope, population_mads):
    def median(values):
        ordered = np.sort(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        lower, upper = ordered[middle - 1], ordered[middle]
        return lower + (upper - lower) / 2

    candidates = np.arange(losses.shape[0])
    for case in rng.permutation(losses.shape[1]):
        if mad_scope == "population" and case in population_mads:
            mad = population_mads[case]
        else:
            values = losses[:, case] if mad_scope == "population" else losses[candidates, case]
            center = median(values)
            mad = median(np.abs(values - center))
            if mad_scope == "population":
                population_mads[case] = mad
        best = np.min(losses[candidates, case])
        if mad <= np.finfo(float).max - best:
            candidates = candidates[losses[candidates, case] <= best + mad]
        if len(candidates) == 1:
            break
    return int(candidates[int(rng.integers(len(candidates)))])
