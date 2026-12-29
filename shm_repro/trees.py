"""Immutable expression trees and multi-tree genetic operators."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ARITY = {
    "add": 2, "sub": 2, "mul": 2, "aq": 2, "sin": 1,
    "cos": 1, "sqrt": 1, "max": 2, "min": 2, "negative": 1,
}


@dataclass(frozen=True)
class TreeConfig:
    trees_per_individual: int
    initial_min_depth: int
    initial_max_depth: int
    max_depth: int
    grow_terminal_probability: float | None
    sqrt_mode: str
    depth_limit_policy: str
    probability_application: str
    crossover_probability: float
    crossover_include_root: bool
    mutation_probability: float
    mutation_method: str
    mutation_min_depth: int
    mutation_max_depth: int

    def __post_init__(self):
        for key in ("trees_per_individual", "initial_min_depth", "initial_max_depth",
                    "max_depth", "mutation_min_depth", "mutation_max_depth"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if self.trees_per_individual < 1:
            raise ValueError("trees_per_individual must be positive")
        if not (0 <= self.initial_min_depth <= self.initial_max_depth <= self.max_depth):
            raise ValueError("Invalid initial depth range")
        if not (0 <= self.mutation_min_depth <= self.mutation_max_depth <= self.max_depth):
            raise ValueError("Invalid mutation depth range")
        if self.sqrt_mode not in {"absolute", "clip_zero", "strict"}:
            raise ValueError("Invalid sqrt_mode")
        if self.depth_limit_policy not in {"keep_parent", "raise"}:
            raise ValueError("Invalid depth_limit_policy")
        if self.probability_application not in {"per_round", "per_pair"}:
            raise ValueError("Invalid probability_application")
        if type(self.crossover_include_root) is not bool:
            raise ValueError("crossover_include_root must be boolean")
        if self.mutation_method not in {"full", "grow"}:
            raise ValueError("Invalid mutation_method")
        if self.grow_terminal_probability is not None:
            value = self.grow_terminal_probability
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError("grow_terminal_probability must be null or in [0, 1]")
        for key in ("crossover_probability", "mutation_probability"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be in [0, 1]")


def load_tree_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("representation"), dict):
        raise ValueError("Missing representation configuration")
    try:
        return TreeConfig(**config["representation"])
    except TypeError as error:
        raise ValueError(f"Invalid representation configuration: {error}") from error


def paths(tree, prefix=()):
    yield prefix
    if tree[0] in ARITY:
        for index, child in enumerate(tree[1:], 1):
            yield from paths(child, prefix + (index,))


def subtree(tree, path):
    for index in path:
        tree = tree[index]
    return tree


def replace(tree, path, replacement):
    if not path:
        return replacement
    index = path[0]
    return tree[:index] + (replace(tree[index], path[1:], replacement),) + tree[index + 1:]


def size(tree):
    return sum(1 for _ in paths(tree))


def depth(tree):
    return max(map(len, paths(tree)))


def evaluate(tree, x, sqrt_mode="absolute"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("x must be a finite two-dimensional array")
    if sqrt_mode not in {"absolute", "clip_zero", "strict"}:
        raise ValueError("Invalid sqrt_mode")

    def visit(node):
        op = node[0]
        if op == "x":
            if len(node) != 2 or type(node[1]) is not int or not 0 <= node[1] < x.shape[1]:
                raise ValueError(f"Invalid feature terminal: {node}")
            return x[:, node[1]]
        if op == "const":
            if len(node) != 2 or not np.isfinite(node[1]):
                raise ValueError(f"Invalid constant terminal: {node}")
            return np.full(len(x), node[1], dtype=float)
        if op not in ARITY or len(node) != ARITY[op] + 1:
            raise ValueError(f"Invalid operator or arity: {op}")
        args = [visit(child) for child in node[1:]]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            if op == "add":
                result = args[0] + args[1]
            elif op == "sub":
                result = args[0] - args[1]
            elif op == "mul":
                result = args[0] * args[1]
            elif op == "aq":
                result = args[0] / np.hypot(1.0, args[1])
            elif op == "sin":
                result = np.sin(args[0])
            elif op == "cos":
                result = np.cos(args[0])
            elif op == "sqrt":
                value = (np.abs(args[0]) if sqrt_mode == "absolute" else
                         np.maximum(args[0], 0) if sqrt_mode == "clip_zero" else args[0])
                result = np.sqrt(value)
            elif op == "max":
                result = np.maximum(args[0], args[1])
            elif op == "min":
                result = np.minimum(args[0], args[1])
            else:
                result = -args[0]
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Non-finite result from {op}")
        return result

    return visit(tree)


def random_tree(rng, n_features, min_depth, max_depth, method, *, target_depth=None,
                grow_terminal_probability=None):
    if type(n_features) is not int or n_features < 1:
        raise ValueError("n_features must be a positive integer")
    if not (0 <= min_depth <= max_depth) or method not in {"full", "grow"}:
        raise ValueError("Invalid tree generation parameters")
    if target_depth is not None and not min_depth <= target_depth <= max_depth:
        raise ValueError("target_depth is outside the generation range")
    target = (int(rng.integers(min_depth, max_depth + 1))
              if target_depth is None else target_depth)
    terminal_probability = (n_features / (n_features + len(ARITY))
                            if grow_terminal_probability is None else grow_terminal_probability)
    if not 0 <= terminal_probability <= 1:
        raise ValueError("Invalid grow terminal probability")
    operators = tuple(ARITY)

    def generate(level):
        if level == target or (method == "grow" and level >= min_depth
                               and rng.random() < terminal_probability):
            return ("x", int(rng.integers(n_features)))
        op = operators[int(rng.integers(len(operators)))]
        return (op,) + tuple(generate(level + 1) for _ in range(ARITY[op]))

    return generate(0)


def initialize_population(rng, population_size, n_features, config):
    if type(population_size) is not int or population_size < 1:
        raise ValueError("population_size must be a positive integer")
    strata = [(d, mode) for d in range(config.initial_min_depth, config.initial_max_depth + 1)
              for mode in ("full", "grow")]
    count = population_size * config.trees_per_individual
    assignments = [strata[i % len(strata)] for i in range(count)]
    rng.shuffle(assignments)
    trees = [random_tree(rng, n_features, config.initial_min_depth, d, mode, target_depth=d,
                         grow_terminal_probability=config.grow_terminal_probability)
             for d, mode in assignments]
    m = config.trees_per_individual
    return [tuple(trees[i:i + m]) for i in range(0, count, m)]


def crossover_once(a, b, rng, include_root=False):
    i, j = int(rng.integers(len(a))), int(rng.integers(len(b)))
    start = 0 if include_root else 1
    left, right = list(paths(a[i]))[start:], list(paths(b[j]))[start:]
    if not left or not right:
        return a, b
    p, q = left[int(rng.integers(len(left)))], right[int(rng.integers(len(right)))]
    x, y = subtree(a[i], p), subtree(b[j], q)
    return (a[:i] + (replace(a[i], p, y),) + a[i + 1:],
            b[:j] + (replace(b[j], q, x),) + b[j + 1:])


def mutate_once(individual, rng, n_features, config):
    i = int(rng.integers(len(individual)))
    available = list(paths(individual[i]))
    point = available[int(rng.integers(len(available)))]
    new_tree = random_tree(rng, n_features, config.mutation_min_depth,
                           config.mutation_max_depth, config.mutation_method,
                           grow_terminal_probability=config.grow_terminal_probability)
    return individual[:i] + (replace(individual[i], point, new_tree),) + individual[i + 1:]


def enforce_depth(candidate, parent, config):
    if any(depth(tree) > config.max_depth for tree in candidate):
        if config.depth_limit_policy == "raise":
            raise ValueError("Offspring exceeds maximum depth")
        return parent
    return candidate


def vary_pair(parent_a, parent_b, rng, n_features, config):
    m = config.trees_per_individual
    if not (0 < len(parent_a) <= m and 0 < len(parent_b) <= m):
        raise ValueError("Each parent must have between one and the configured number of trees")
    if any(depth(tree) > config.max_depth for tree in parent_a + parent_b):
        raise ValueError("Parent exceeds maximum depth")
    a, b = parent_a, parent_b
    per_round = config.probability_application == "per_round"
    if not per_round:
        cross = rng.random() < config.crossover_probability
        mutation_a = rng.random() < config.mutation_probability
        mutation_b = rng.random() < config.mutation_probability
    for _ in range(m):
        if (rng.random() < config.crossover_probability) if per_round else cross:
            new_a, new_b = crossover_once(a, b, rng, include_root=config.crossover_include_root)
            a = enforce_depth(new_a, parent_a, config)
            b = enforce_depth(new_b, parent_b, config)
    for which in range(2):
        for _ in range(m):
            mutate = (rng.random() < config.mutation_probability) if per_round else (
                mutation_a if which == 0 else mutation_b
            )
            if mutate:
                if which == 0:
                    a = enforce_depth(mutate_once(a, rng, n_features, config), parent_a, config)
                else:
                    b = enforce_depth(mutate_once(b, rng, n_features, config), parent_b, config)
    return a, b
