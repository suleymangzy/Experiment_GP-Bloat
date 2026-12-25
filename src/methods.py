"""The six methods, sharing one evolutionary implementation."""
from hashlib import sha256

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

from gp_core import (ALPHAS, TreeCache, at, depth, evaluate, fit, new_counters, paths,
                     predict, random_tree, replace, size)
from metrics import bloat_index, structure

METHODS = ("Raw-Ridge", "Standard-GP", "DepthLimit-GP", "CPP-GP",
           "NSGA2-GP", "SHM-GP")


def fronts_and_crowding(rmse, sizes):
    """Nondominated fronts and Deb crowding distances, including ties."""
    n = len(rmse)
    less_rmse = rmse[:, None] <= rmse[None, :]
    less_size = sizes[:, None] <= sizes[None, :]
    strict = (rmse[:, None] < rmse[None, :]) | (sizes[:, None] < sizes[None, :])
    dominance = less_rmse & less_size & strict
    dominates = [np.flatnonzero(row).tolist() for row in dominance]
    dominated = dominance.sum(axis=0)
    front = list(np.flatnonzero(dominated == 0))
    fronts, ranks = [], np.empty(n, dtype=int)
    crowd = np.zeros(n)
    while front:
        ranks[front] = len(fronts)
        fronts.append(front)
        for values in (rmse, sizes):
            ordered = sorted(front, key=lambda i: values[i])
            lo, hi = values[ordered[0]], values[ordered[-1]]
            if hi > lo:
                crowd[ordered[0]] = crowd[ordered[-1]] = np.inf
                for k in range(1, len(ordered) - 1):
                    crowd[ordered[k]] += (values[ordered[k + 1]] - values[ordered[k - 1]]) / (hi - lo)
        following = []
        for i in front:
            for j in dominates[i]:
                dominated[j] -= 1
                if dominated[j] == 0:
                    following.append(j)
        front = following
    return fronts, ranks, crowd


def cpp_coefficient(sizes, rmses):
    """One-sided Poli-McPhee covariant parsimony coefficient for error minimization.

    With fitness f = -RMSE (maximized), c = Cov(size, f) / Var(size). Negative
    values, which would reward growth, are clipped to zero.
    """
    covariance = np.mean((sizes - sizes.mean()) * (rmses - rmses.mean()))
    return max(0.0, float(-covariance / (np.var(sizes) + 1e-12)))


def semantic_hash(tree, x, counters, cache=None):
    return sha256(evaluate(tree, x, counters, cache).astype("<f8").tobytes()).digest()


def deduplicate(individual, x, counters, cache=None):
    seen, unique = set(), []
    for tree in individual:
        key = semantic_hash(tree, x, counters, cache)
        if key in seen:
            counters["dedup"] += 1
        else:
            seen.add(key)
            unique.append(tree)
    return tuple(unique)


def mutate(individual, method, rng, x, y, counters, cache=None):
    trees = list(individual)
    i = int(rng.integers(len(trees)))
    tree = trees[i]
    choices = list(paths(tree))
    point = choices[int(rng.integers(len(choices)))]
    if method == "SHM-GP":
        target = at(tree, point)
        candidates = list(paths(target))[1:]
        if candidates:
            centered_y = y - y.mean()
            norm_y = np.linalg.norm(centered_y)
            scored = []
            for p in candidates:
                subtree = at(target, p)
                z = evaluate(subtree, x, counters, cache)
                z = z - z.mean()
                denom = np.linalg.norm(z) * norm_y
                score = abs(float(np.dot(z, centered_y) / denom)) if denom else 0.0
                scored.append((-score, size(subtree), p))
            chosen = at(target, min(scored)[2])
            candidate = replace(tree, point, chosen)
            counters["hoist"] += 1
            hashes = {semantic_hash(t, x, counters, cache) for j, t in enumerate(trees) if j != i}
            if semantic_hash(candidate, x, counters, cache) in hashes:
                counters["dedup"] += 1
                return individual
            trees[i] = candidate
            return tuple(trees)
    subtree = random_tree(rng, x.shape[1], int(rng.integers(1, 4)), False)
    trees[i] = replace(tree, point, subtree)
    return tuple(trees)


def crossover(a, b, rng):
    trees = list(a)
    i, j = int(rng.integers(len(a))), int(rng.integers(len(b)))
    p, q = list(paths(a[i])), list(paths(b[j]))
    trees[i] = replace(a[i], p[int(rng.integers(len(p)))],
                       at(b[j], q[int(rng.integers(len(q)))]))
    return tuple(trees)


def run(method, x_train, y_train, seed, pop_size, generations):
    """Evolve without receiving any held-out features or targets."""
    rng = np.random.default_rng(seed)
    counters = new_counters()
    if method == "Raw-Ridge":
        model = RidgeCV(alphas=ALPHAS).fit(x_train, y_train)
        pred = model.predict(x_train)
        return dict(model=model, train_r2=float(r2_score(y_train, pred)),
                    counters=counters, snapshots=[], curves=[])
    tree_cache = TreeCache(x_train)
    limit = 6 if method == "DepthLimit-GP" else 17
    population = []
    for i in range(pop_size):
        d = 2 + (i // 2) % 5
        n_trees = int(rng.integers(1, 11))
        individual = tuple(random_tree(rng, x_train.shape[1], d, i % 2 == 0)
                           for _ in range(n_trees))
        population.append(deduplicate(individual, x_train, counters, tree_cache)
                          if method == "SHM-GP" else individual)
    cache = {}

    def assess(pop):
        rmses, scores, sizes = [], [], []
        for individual in pop:
            if individual not in cache:
                scaler, model, rmse, r2 = fit(individual, x_train, y_train, counters, tree_cache)
                cache[individual] = (rmse, r2)
            rmse, r2 = cache[individual]
            rmses.append(rmse)
            scores.append(r2)
            sizes.append(sum(size(t) for t in individual))
        return np.array(rmses), np.array(scores), np.array(sizes, dtype=float)

    snapshots, curves = [], []
    s0 = f0 = None
    for gen in range(generations + 1):
        rmses, scores, sizes = assess(population)
        mean_s, mean_f = float(sizes.mean()), float(rmses.mean())
        if gen == 0:
            s0, f0 = mean_s, mean_f
        bi = bloat_index(s0, f0, mean_s, mean_f)
        c = cpp_coefficient(sizes, rmses) if method == "CPP-GP" else 0.0
        if c > 0:
            counters["cpp_positive"] += 1
        penalized = rmses + c * sizes
        if method == "NSGA2-GP":
            fronts, ranks, crowd = fronts_and_crowding(rmses, sizes)
            counters["pareto_multiple"] += int(len(fronts[0]) > 1)
            best = min(fronts[0], key=lambda i: (rmses[i], sizes[i], i))
        else:
            best = int(np.argmin(penalized))
        curve_best = int(np.argmax(scores))
        snapshots.append(population[curve_best])
        curves.append(dict(generation=gen, best_train_r2=float(scores[curve_best]),
                           mean_total_nodes=mean_s,
                           mean_depth=float(np.mean([structure(v)["avg_depth"] for v in population])),
                           vanneschi_bloat_index=bi))
        if gen == generations:
            break

        def tournament():
            candidates = rng.integers(len(population), size=7)
            if method == "NSGA2-GP":
                return min(candidates, key=lambda i: (ranks[i], -crowd[i], i))
            return min(candidates, key=lambda i: (penalized[i], i))

        offspring = []
        target = pop_size if method == "NSGA2-GP" else pop_size - 2
        while len(offspring) < target:
            parent = population[tournament()]
            if rng.random() < 0.8:
                child = crossover(parent, population[tournament()], rng)
            else:
                child = mutate(parent, method, rng, x_train, y_train, counters, tree_cache)
            if any(depth(t) > limit for t in child):
                child = parent
            if method == "SHM-GP":
                child = deduplicate(child, x_train, counters, tree_cache)
            offspring.append(child)
        if method == "NSGA2-GP":
            combined = population + offspring
            cr, _, cs = assess(combined)
            fs, _, cd = fronts_and_crowding(cr, cs)
            selected = []
            for front in fs:
                selected.extend(sorted(front, key=lambda i: (-cd[i], i))[:pop_size - len(selected)])
                if len(selected) == pop_size:
                    break
            population = [combined[i] for i in selected]
        else:
            elites = sorted(range(pop_size), key=lambda i: (penalized[i], i))[:2]
            population = [population[i] for i in elites] + offspring

    individual = population[best]
    scaler, model, _, train_r2 = fit(individual, x_train, y_train, counters, tree_cache)
    return dict(individual=individual, scaler=scaler, model=model, train_r2=train_r2,
                counters=counters, snapshots=snapshots, curves=curves, tree_cache=tree_cache)


def held_out(result, method, x_train, y_train, x_test, y_test):
    """Evaluate only after evolution has finished."""
    counters = result["counters"]
    if method == "Raw-Ridge":
        pred = result["model"].predict(x_test)
        struct = dict(total_nodes=0, avg_tree_size=0.0, n_trees=0, avg_depth=0.0, max_depth=0)
        bi = np.nan
    else:
        pred = predict(result["individual"], x_test, result["scaler"], result["model"], counters)
        struct = structure(result["individual"])
        bi = result["curves"][-1]["vanneschi_bloat_index"]
        for snapshot, curve in zip(result["snapshots"], result["curves"]):
            scaler, model, _, _ = fit(snapshot, x_train, y_train, counters, result["tree_cache"])
            curve["best_test_r2"] = float(r2_score(y_test, predict(snapshot, x_test, scaler, model, counters)))
    test_r2 = float(r2_score(y_test, pred))
    return dict(train_r2=result["train_r2"], test_r2=test_r2,
                overfit_gap=result["train_r2"] - test_r2,
                test_rmse=float(np.sqrt(mean_squared_error(y_test, pred))),
                bloat_index_final=bi, **struct)
