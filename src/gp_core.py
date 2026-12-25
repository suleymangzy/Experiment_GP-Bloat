"""Immutable expression trees and train-only Ridge evaluation."""
from collections import Counter

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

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


def evaluate(tree, x, counters):
    op = tree[0]
    if op == "x":
        value = x[:, tree[1]]
    else:
        args = [evaluate(t, x, counters) for t in tree[1:]]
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
    return np.clip(np.nan_to_num(value, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)


def features(individual, x, counters):
    return np.column_stack([evaluate(tree, x, counters) for tree in individual])


def fit(individual, x, y, counters):
    z = features(individual, x, counters)
    scaler = StandardScaler().fit(z)
    model = RidgeCV(alphas=ALPHAS).fit(scaler.transform(z), y)
    predictions = model.predict(scaler.transform(z))
    return scaler, model, float(np.sqrt(mean_squared_error(y, predictions))), float(r2_score(y, predictions))


def predict(individual, x, scaler, model, counters):
    return model.predict(scaler.transform(features(individual, x, counters)))


def new_counters():
    return Counter(values=0, clipped=0, cpp_positive=0, pareto_multiple=0,
                   hoist=0, dedup=0)
