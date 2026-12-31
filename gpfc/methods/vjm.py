"""VJM-GP evolution using the experiment's shared tree and Ridge machinery."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from gpfc.experiment.run_single import atomic_write, peak_memory_bytes, tuples
from gpfc.core.data import split_indices
from gpfc.core.evolution import mean_tree_size
from gpfc.core.ridge import RidgeFit, constructed_features, fit_ridge_loocv
from gpfc.core.selection import LexicaseSelector
from gpfc.core.trees import evaluate, initialize_population, size, vary_pair


VJM_METHODS = ("VJM-GP", "VJM-GP+Cache")
INDIVIDUAL_CACHE_ENTRIES = 2048
TREE_CACHE_ENTRIES = 32768


@dataclass(frozen=True)
class VJMFitted:
    individual: tuple
    input_scaler: StandardScaler
    target_scaler: StandardScaler
    feature_scaler: StandardScaler | None
    ridge: RidgeFit
    sqrt_mode: str

    def predict_standardized_scaled(self, X_scaled):
        features = constructed_features(self.individual, X_scaled, self.sqrt_mode)
        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)
        return self.ridge.predict(features)

    def predict_standardized(self, X):
        return self.predict_standardized_scaled(self.input_scaler.transform(X))

    def predict(self, X):
        standardized = self.predict_standardized(X)
        return self.target_scaler.inverse_transform(standardized.reshape(-1, 1)).ravel()


@dataclass
class VJMIndividual:
    trees: tuple
    fit: VJMFitted | None
    o1: float
    o2: float


class TreeEvaluationCache:
    """Run-local LRU for one training split and its fixed vicinal data."""

    def __init__(self, X, Xvic, sqrt_mode, enabled, max_entries=TREE_CACHE_ENTRIES):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Tree cache capacity must be a positive integer")
        self.X = X
        self.Xvic = Xvic
        self.sqrt_mode = sqrt_mode
        self.enabled = enabled
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.t_train_s = 0.0
        self.t_vicinal_s = 0.0

    def evaluate(self, tree):
        if self.enabled and tree in self.entries:
            self.hits += 1
            result = self.entries.pop(tree)
            self.entries[tree] = result
            return result
        self.misses += 1
        started = time.perf_counter()
        train = evaluate(tree, self.X, self.sqrt_mode)
        self.t_train_s += time.perf_counter() - started
        started = time.perf_counter()
        vicinal = evaluate(tree, self.Xvic, self.sqrt_mode)
        self.t_vicinal_s += time.perf_counter() - started
        train.flags.writeable = False
        vicinal.flags.writeable = False
        result = (train, vicinal)
        if self.enabled:
            self.entries[tree] = result
            if len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
        return result

    @property
    def hit_rate_pct(self):
        total = self.hits + self.misses
        return 100.0 * self.hits / total if total else 0.0


class VJMEvaluator:
    def __init__(self, X, y, Xvic, vicinal, tree_config, ridge_config,
                 use_tree_cache, tree_cache_entries=TREE_CACHE_ENTRIES,
                 individual_cache_entries=INDIVIDUAL_CACHE_ENTRIES):
        self.X = X
        self.y = y
        self.Xvic = Xvic
        self.vicinal = vicinal
        self.tree_config = tree_config
        self.ridge_config = ridge_config
        self.individual_cache_entries = individual_cache_entries
        self.individual_entries = OrderedDict()
        self.individual_hits = 0
        self.individual_misses = 0
        self.tree_cache = TreeEvaluationCache(
            X, Xvic, tree_config.sqrt_mode, use_tree_cache, tree_cache_entries,
        )

    def evaluate_one(self, trees):
        key = pickle.dumps(trees, protocol=4) if self.individual_cache_entries else None
        if key is not None and key in self.individual_entries:
            self.individual_hits += 1
            result = self.individual_entries.pop(key)
            self.individual_entries[key] = result
            return result
        self.individual_misses += 1
        values = [self.tree_cache.evaluate(tree) for tree in trees]
        phi = np.column_stack([item[0] for item in values])
        phi_vicinal = np.column_stack([item[1] for item in values])
        feature_scaler = None
        if self.ridge_config.standardize_constructed_features:
            feature_scaler = StandardScaler().fit(phi)
            phi = feature_scaler.transform(phi)
            phi_vicinal = feature_scaler.transform(phi_vicinal)
        ridge = fit_ridge_loocv(phi, self.y, self.ridge_config.alphas)
        pred_train = ridge.predict(phi)
        pred_vicinal = ridge.predict(phi_vicinal).reshape(self.vicinal.partners.shape)
        interpolated = (
            self.vicinal.lambdas * pred_train[None, :]
            + (1 - self.vicinal.lambdas) * pred_train[self.vicinal.partners]
        )
        o2 = float(np.mean(np.max((pred_vicinal - interpolated) ** 2, axis=0)))
        o1 = ridge.mean_loocv_mse
        if not np.isfinite(o1) or not np.isfinite(o2):
            raise FloatingPointError("VJM objectives must be finite")
        fitted = VJMFitted(
            tuple(trees), self.input_scaler, self.target_scaler, feature_scaler,
            ridge, self.tree_config.sqrt_mode,
        )
        result = VJMIndividual(tuple(trees), fitted, o1, o2)
        if key is not None:
            self.individual_entries[key] = result
            if len(self.individual_entries) > self.individual_cache_entries:
                self.individual_entries.popitem(last=False)
        return result

    def evaluate(self, population):
        return [self.evaluate_one(trees) for trees in population]

    def set_scalers(self, input_scaler, target_scaler):
        self.input_scaler = input_scaler
        self.target_scaler = target_scaler


def nondominated_fronts(values):
    values = np.asarray(values, dtype=float)
    dominates = (values[:, None, :] <= values[None, :, :]).all(axis=2)
    dominates &= (values[:, None, :] < values[None, :, :]).any(axis=2)
    count = dominates.sum(axis=0)
    fronts = []
    current = np.flatnonzero(count == 0)
    while len(current):
        fronts.append(current)
        count[current] = -1
        count -= dominates[current].sum(axis=0)
        current = np.flatnonzero(count == 0)
    return fronts


def crowding(values, front):
    distances = np.zeros(len(front))
    if len(front) <= 2:
        distances[:] = np.inf
        return distances
    for axis in range(values.shape[1]):
        order = np.argsort(values[front, axis], kind="stable")
        sorted_values = values[front[order], axis]
        span = sorted_values[-1] - sorted_values[0]
        if span == 0:
            continue
        distances[order[0]] = distances[order[-1]] = np.inf
        distances[order[1:-1]] += (sorted_values[2:] - sorted_values[:-2]) / span
    return distances


def nsga2(values, size):
    values = np.asarray(values, dtype=float)
    result = []
    for front in nondominated_fronts(values):
        if len(result) + len(front) <= size:
            result.extend(front.tolist())
        else:
            order = np.argsort(-crowding(values, front), kind="stable")
            result.extend(front[order[:size - len(result)]].tolist())
            break
    return result


def _update_archive(archive, candidates):
    unique = {}
    for individual in (*archive, *candidates):
        unique.setdefault((individual.o1, individual.o2), individual)
    pool = list(unique.values())
    values = np.asarray([(item.o1, item.o2) for item in pool])
    return [pool[index] for index in nondominated_fronts(values)[0]]


def _tree_counts(population):
    nodes = [size(tree) for individual in population for tree in individual]
    return float(np.mean(nodes)), int(sum(nodes))


def _read_checkpoint(path, run_fingerprint):
    if not path.exists():
        return None
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint.get("fingerprint") != run_fingerprint:
        raise ValueError("Checkpoint does not match code, data, configuration or run parameters")
    if "complete" not in checkpoint or "next_generation" not in checkpoint:
        raise ValueError("Malformed VJM checkpoint")
    if checkpoint["complete"] and (
            checkpoint.get("summary", {}).get("run_fingerprint") != run_fingerprint):
        raise ValueError("Completed VJM checkpoint has a mismatched summary")
    return checkpoint


def run_vjm(X, y, dataset, seed, population_size, generations, tree_config,
            ridge_config, mad_scope, method, vicinal, tree_cache_entries,
            individual_cache_entries, output, run_fingerprint, config, versions,
            stop_after_generation=None, progress=True):
    if method not in VJM_METHODS or population_size < 2 or generations < 1:
        raise ValueError("Invalid VJM method or population/generation budget")
    if (tree_cache_entries != TREE_CACHE_ENTRIES
            or individual_cache_entries != INDIVIDUAL_CACHE_ENTRIES):
        raise ValueError("VJM cache capacities must match the preregistered design")
    if mad_scope != "population":
        raise ValueError("VJM requires population-scope automatic epsilon-lexicase")
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if (X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 10
            or X.shape[1] < 1 or not np.isfinite(X).all() or not np.isfinite(y).all()):
        raise ValueError("VJM requires matching finite data with at least ten rows")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.json"
    train, test = split_indices(len(y), seed)
    split_sha256 = hashlib.sha256(
        np.asarray(train, dtype="<i8").tobytes() + np.asarray(test, dtype="<i8").tobytes()
    ).hexdigest()
    x_train_raw, y_train_raw = X[train], y[train]
    x_scaler = StandardScaler().fit(x_train_raw)
    y_scaler = StandardScaler().fit(y_train_raw.reshape(-1, 1))
    x_train = x_scaler.transform(x_train_raw)
    y_train = y_scaler.transform(y_train_raw.reshape(-1, 1)).ravel()
    if len(train) < 5:
        raise ValueError("VJM requires at least five outer-training samples")
    expected_tau, expected_mu = ((1, 0.05) if vicinal.cv_r2 >= 0.5 else (10, np.inf))
    if (vicinal.split_sha256 != split_sha256 or vicinal.X.shape != (10 * len(train), X.shape[1])
            or vicinal.partners.shape != (10, len(train))
            or vicinal.lambdas.shape != (10, len(train))
            or not np.isfinite(vicinal.X).all()
            or np.any((vicinal.lambdas < 0) | (vicinal.lambdas > 1))
            or vicinal.tau != expected_tau or vicinal.mu != expected_mu
            or not np.isfinite(vicinal.cv_r2)):
        raise ValueError("Vicinal data does not match the run's training split")
    evaluator = VJMEvaluator(
        x_train, y_train, vicinal.X, vicinal, tree_config, ridge_config,
        method == "VJM-GP+Cache", tree_cache_entries, individual_cache_entries,
    )
    evaluator.set_scalers(x_scaler, y_scaler)
    clock = time.perf_counter()
    checkpoint = _read_checkpoint(checkpoint_path, run_fingerprint)
    if checkpoint is None and (
            (output / "summary.json").exists()
            or (output / "generation_curves.csv").exists()):
        raise FileExistsError("Output exists without a VJM checkpoint")
    rng = np.random.default_rng(seed)
    if checkpoint is None:
        population = initialize_population(rng, population_size, X.shape[1], tree_config)
        archive = []
        curves = []
        start_generation = 0
        elapsed_before = 0.0
        prior_tree_hits = prior_tree_misses = 0
        prior_individual_hits = prior_individual_misses = 0
        complete = False
    else:
        if checkpoint["complete"]:
            summary = checkpoint["summary"]
            _write_vjm_outputs(output, checkpoint["curves"], summary)
            return checkpoint["curves"], summary
        population = [tuples(item) for item in checkpoint["population"]]
        archive = [
            VJMIndividual(tuples(item["trees"]), None, item["o1"], item["o2"])
            for item in checkpoint["archive"]
        ]
        rng.bit_generator.state = checkpoint["rng_state"]
        curves = checkpoint["curves"]
        start_generation = checkpoint["next_generation"]
        elapsed_before = checkpoint["elapsed_seconds"]
        prior_tree_hits = checkpoint["tree_cache_hits"]
        prior_tree_misses = checkpoint["tree_cache_misses"]
        prior_individual_hits = checkpoint["individual_cache_hits"]
        prior_individual_misses = checkpoint["individual_cache_misses"]
        complete = False

    if checkpoint is not None:
        fitted = evaluator.evaluate(population)
        evaluator.tree_cache.hits += prior_tree_hits
        evaluator.tree_cache.misses += prior_tree_misses
        evaluator.individual_hits += prior_individual_hits
        evaluator.individual_misses += prior_individual_misses
    else:
        fitted = None

    for generation in range(start_generation, generations + 1):
        if fitted is None:
            fitted = evaluator.evaluate(population)
        population = [item.trees for item in fitted]
        errors = np.stack([item.fit.ridge.loocv_squared_errors for item in fitted])
        selector = LexicaseSelector(errors, mad_scope)
        best_o1 = min(item.o1 for item in fitted)
        best_o2 = min(item.o2 for item in fitted)
        archive = _update_archive(archive, fitted)
        complete = generation == generations
        if complete:
            break

        offspring = []
        while len(offspring) < population_size:
            parent_a = population[selector.select(rng)]
            parent_b = population[selector.select(rng)]
            children = vary_pair(parent_a, parent_b, rng, X.shape[1], tree_config)
            offspring.extend(children[:population_size - len(offspring)])
        offspring_fitted = evaluator.evaluate(offspring)
        candidates = fitted + offspring_fitted
        archive = _update_archive(archive, candidates)
        selected = nsga2([(item.o1, item.o2) for item in candidates], population_size)
        fitted = [candidates[index] for index in selected]
        population = [item.trees for item in fitted]
        curves.append({
            "generation": generation,
            "mean_tree_size_before": mean_tree_size(population),
            "mean_tree_size_after": mean_tree_size(population),
            "best_o1": best_o1,
            "best_o2": best_o2,
            "archive_size": len(archive),
            "tree_cache_hits": evaluator.tree_cache.hits,
            "tree_cache_misses": evaluator.tree_cache.misses,
            "individual_cache_hits": evaluator.individual_hits,
            "individual_cache_misses": evaluator.individual_misses,
        })
        state = {
            "fingerprint": run_fingerprint,
            "complete": False,
            "next_generation": generation + 1,
            "population": population,
            "archive": [
                {"trees": item.trees, "o1": item.o1, "o2": item.o2} for item in archive
            ],
            "rng_state": rng.bit_generator.state,
            "curves": curves,
            "elapsed_seconds": elapsed_before + time.perf_counter() - clock,
            "tree_cache_hits": evaluator.tree_cache.hits,
            "tree_cache_misses": evaluator.tree_cache.misses,
            "individual_cache_hits": evaluator.individual_hits,
            "individual_cache_misses": evaluator.individual_misses,
        }
        atomic_write(checkpoint_path, json.dumps(state, allow_nan=False))
        if progress:
            print(f"{dataset} {method}: generation {generation + 1}/{generations}, "
                  f"{state['elapsed_seconds']:.1f}s", flush=True)
        if stop_after_generation is not None and generation >= stop_after_generation:
            return None

    if not complete:
        raise RuntimeError("Checkpoint generation exceeds configured budget")
    best = min(archive, key=lambda item: item.o1 + vicinal.tau * item.o2)
    if best.fit is None:
        best = evaluator.evaluate_one(best.trees)
    train_predictions = np.clip(best.fit.predict(X[train]), y_train_raw.min(), y_train_raw.max())
    test_predictions = np.clip(best.fit.predict(X[test]), y_train_raw.min(), y_train_raw.max())
    avg_tree_size, total_nodes = _tree_counts([best.trees])
    elapsed = elapsed_before + time.perf_counter() - clock + vicinal.preparation_time_s
    summary = {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "training_samples": len(train),
        "test_samples": len(test),
        "split_sha256": split_sha256,
        "run_fingerprint": run_fingerprint,
        "elapsed_seconds": elapsed,
        "training_elapsed_seconds": elapsed - vicinal.preparation_time_s,
        "vicinal_preparation_time_s": vicinal.preparation_time_s,
        "peak_process_working_set_bytes": peak_memory_bytes(),
        "train_r2": float(r2_score(y[train], train_predictions)),
        "test_r2": float(r2_score(y[test], test_predictions)),
        "mean_tree_size": avg_tree_size,
        "total_nodes": total_nodes,
        "best_individual": best.trees,
        "best_o1": best.o1,
        "best_o2": best.o2,
        "tau": vicinal.tau,
        "mu": vicinal.mu if np.isfinite(vicinal.mu) else "infinity",
        "vicinal_cv_r2": vicinal.cv_r2,
        "vicinal_forced_acceptances": vicinal.forced_acceptances,
        "test_predictions": test_predictions.tolist(),
        "tree_cache_entries": tree_cache_entries,
        "tree_cache_hits": evaluator.tree_cache.hits,
        "tree_cache_misses": evaluator.tree_cache.misses,
        "tree_cache_hit_rate_pct": evaluator.tree_cache.hit_rate_pct,
        "individual_cache_entries": individual_cache_entries,
        "individual_cache_hits": evaluator.individual_hits,
        "individual_cache_misses": evaluator.individual_misses,
        "versions": versions,
        "config": config,
    }
    summary["gap"] = summary["train_r2"] - summary["test_r2"]
    curves.append({
        "generation": generations,
        "mean_tree_size_before": mean_tree_size(population),
        "mean_tree_size_after": mean_tree_size(population),
        "best_o1": best.o1,
        "best_o2": best.o2,
        "archive_size": len(archive),
        "tree_cache_hits": evaluator.tree_cache.hits,
        "tree_cache_misses": evaluator.tree_cache.misses,
        "individual_cache_hits": evaluator.individual_hits,
        "individual_cache_misses": evaluator.individual_misses,
    })
    state = {
        "fingerprint": run_fingerprint,
        "complete": True,
        "next_generation": generations + 1,
        "population": population,
        "archive": [
            {"trees": item.trees, "o1": item.o1, "o2": item.o2} for item in archive
        ],
        "rng_state": rng.bit_generator.state,
        "curves": curves,
        "elapsed_seconds": elapsed,
        "tree_cache_hits": evaluator.tree_cache.hits,
        "tree_cache_misses": evaluator.tree_cache.misses,
        "individual_cache_hits": evaluator.individual_hits,
        "individual_cache_misses": evaluator.individual_misses,
        "summary": summary,
    }
    atomic_write(checkpoint_path, json.dumps(state, allow_nan=False))
    _write_vjm_outputs(output, curves, summary)
    return curves, summary


def _write_vjm_outputs(output, curves, summary):
    import csv
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=curves[0].keys())
    writer.writeheader()
    writer.writerows(curves)
    atomic_write(output / "generation_curves.csv", buffer.getvalue())
    atomic_write(output / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
