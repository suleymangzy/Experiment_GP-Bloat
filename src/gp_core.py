"""Immutable expression trees and train-only Ridge evaluation."""
from collections import Counter

import numpy as np

ALPHAS = np.logspace(-3, 2, 6)
OPS = {"+": 2, "-": 2, "*": 2, "aq": 2,
       "sin": 1, "cos": 1, "sqrt": 1, "neg": 1}
CLIP = 1e6


def random_tree(rng, n_features, depth, full):
    if depth <= 1 or (not full and rng.random() < 0.3):
        return ("x", int(rng.integers(n_features)))
    op = rng.choice(list(OPS))
    return (op,) + tuple(random_tree(rng, n_features, depth - 1, full)
                         for _ in range(OPS[op]))


def paths(tree, prefix=()):
    yield prefix
    if tree[0] != "x":
        for i, child in enumerate(tree[1:], 1):
            yield from paths(child, prefix + (i,))


def at(tree, path):
    for i in path:
        tree = tree[i]
    return tree


def replace(tree, path, subtree):
    if not path:
        return subtree
    i = path[0]
    children = list(tree)
    children[i] = replace(children[i], path[1:], subtree)
    return tuple(children)


def size(tree):
    return 1 if tree[0] == "x" else 1 + sum(size(t) for t in tree[1:])


def depth(tree):
    return 1 if tree[0] == "x" else 1 + max(depth(t) for t in tree[1:])


class TreeCache:
    """Cache tied to a single training matrix and evolution run."""

    def __init__(self, x):
        self.x = x
        self.entries = {}


def evaluate(tree, x, counters, cache=None):
    if cache is not None:
        if cache.x is not x:
            raise ValueError("Tree cache belongs to a different input matrix")
        if tree in cache.entries:
            value, values, clipped = cache.entries[tree]
            counters["values"] += values
            counters["clipped"] += clipped
            return value
        old_values, old_clipped = counters["values"], counters["clipped"]
    op = tree[0]
    if op == "x":
        value = x[:, tree[1]]
    else:
        args = [evaluate(t, x, counters, cache) for t in tree[1:]]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if op == "+":
                value = args[0] + args[1]
            elif op == "-":
                value = args[0] - args[1]
            elif op == "*":
                value = args[0] * args[1]
            elif op == "aq":
                value = args[0] / np.hypot(1.0, args[1])
            elif op == "sin":
                value = np.sin(args[0])
            elif op == "cos":
                value = np.cos(args[0])
            elif op == "sqrt":
                value = np.sqrt(np.abs(args[0]))
            elif op == "neg":
                value = -args[0]
            else:
                raise ValueError(op)
    counters["values"] += value.size
    counters["clipped"] += int(np.count_nonzero(~np.isfinite(value) | (np.abs(value) > CLIP)))
    value = np.clip(np.nan_to_num(value, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)
    if cache is not None:
        cache.entries[tree] = (value, counters["values"] - old_values,
                               counters["clipped"] - old_clipped)
    return value


def features(individual, x, counters, cache=None):
    return np.column_stack([evaluate(tree, x, counters, cache) for tree in individual])


class LooRidge:
    """Dense single-target ridge with unpenalized intercept and exact LOO selection."""

    def fit(self, x, y):
        self.x_mean_ = x.mean(axis=0)
        self.y_mean_ = y.mean()
        centered = x - self.x_mean_
        target = y - self.y_mean_
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        projection = u.T @ target
        weights = s[:, None] ** 2 / (s[:, None] ** 2 + ALPHAS)
        residuals = target[:, None] - u @ (weights * projection[:, None])
        leverage = 1.0 / len(y) + (u * u) @ weights
        errors = np.mean((residuals / (1.0 - leverage)) ** 2, axis=0)
        self.alpha_ = ALPHAS[np.argmin(errors)]
        self.coef_ = vt.T @ (s / (s * s + self.alpha_) * projection)
        self.intercept_ = self.y_mean_ - self.x_mean_ @ self.coef_
        return self

    def predict(self, x):
        return x @ self.coef_ + self.intercept_


class FeatureScaler:
    """StandardScaler's dense, finite, single-batch calculation."""

    def fit(self, x):
        n = len(x)
        self.mean_ = np.sum(x, axis=0) / n
        centered = x - self.mean_
        correction = np.sum(centered, axis=0)
        variance = (np.sum(centered ** 2, axis=0) - correction ** 2 / n) / n
        eps = np.finfo(np.float64).eps
        constant = variance <= n * eps * variance + (n * self.mean_ * eps) ** 2
        self.scale_ = np.sqrt(variance)
        self.scale_[constant] = 1.0
        return self

    def transform(self, x):
        return (x - self.mean_) / self.scale_


def fit(individual, x, y, counters, cache=None):
    z = features(individual, x, counters, cache)
    scaler = FeatureScaler().fit(z)
    scaled = scaler.transform(z)
    model = LooRidge().fit(scaled, y)
    predictions = model.predict(scaled)
    squared_error = np.sum((y - predictions) ** 2)
    total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - squared_error / total if total else float(squared_error == 0)
    return scaler, model, float(np.sqrt(squared_error / len(y))), float(r2)


def predict(individual, x, scaler, model, counters):
    return model.predict(scaler.transform(features(individual, x, counters)))


def new_counters():
    return Counter(values=0, clipped=0, cpp_positive=0, pareto_multiple=0,
                   hoist=0, dedup=0)
