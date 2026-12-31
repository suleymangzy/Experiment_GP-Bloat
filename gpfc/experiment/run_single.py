"""Checkpointed GP evolution and output persistence."""

import csv
import ctypes
import hashlib
import io
import json
import logging
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import deap
import scipy
import sklearn
import threadpoolctl
import yaml
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from gpfc.core.data import split_indices
from gpfc.core.evolution import (
    STANDARD_METHODS, PopulationEvaluator, mean_tree_size, next_population,
)
from gpfc.methods.size_control import alpha_environmental_selection, approximate_subtrees
from gpfc.core.ridge import select_best_individual
from gpfc.core.selection import SemanticCounters
from gpfc.core.trees import initialize_population, size


LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
REPLACE_ATTEMPTS = 5
INITIAL_RETRY_DELAY = 0.5


def peak_memory_bytes():
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                           ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def atomic_write(path, text):
    path = Path(path)
    binary = isinstance(text, bytes)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=path.parent, **options,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as file:
        temporary = Path(file.name)
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                LOGGER.error("Atomic replace failed; original and temporary file preserved: %s",
                             temporary)
                raise
            delay = INITIAL_RETRY_DELAY * (2 ** attempt)
            LOGGER.warning("Atomic replace denied; retry %d/%d in %.1f seconds: %s",
                           attempt + 1, REPLACE_ATTEMPTS - 1, delay, temporary)
            time.sleep(delay)


def fingerprint(config_path, data_path, parameters):
    digest = hashlib.sha256()
    for path in (
        config_path, data_path, Path(__file__),
        ROOT / "gpfc" / "core" / "data.py",
        ROOT / "gpfc" / "core" / "evolution.py",
        ROOT / "gpfc" / "methods" / "size_control.py",
        ROOT / "gpfc" / "experiment" / "run_all.py",
        ROOT / "gpfc" / "core" / "trees.py",
        ROOT / "gpfc" / "core" / "ridge.py",
        ROOT / "gpfc" / "core" / "selection.py",
        ROOT / "gpfc" / "methods" / "vjm.py",
        ROOT / "gpfc" / "methods" / "vicinal.py",
    ):
        digest.update(path.read_bytes())
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "scipy": scipy.__version__, "deap": deap.__version__,
                "pyyaml": yaml.__version__, "threadpoolctl": threadpoolctl.__version__,
                "platform": platform.platform(),
                "blas": [{key: item.get(key) for key in ("internal_api", "version", "architecture")}
                         for item in threadpoolctl.threadpool_info()]}
    digest.update(json.dumps({"parameters": parameters, "versions": versions},
                             sort_keys=True).encode("utf-8"))
    return digest.hexdigest(), versions


def tuples(value):
    return tuple(tuples(item) for item in value) if isinstance(value, list) else value


def run(x, y, dataset, seed, population_size, generations, elites, tree_config,
        ridge_config, semantic_config, mad_scope, method, cache_entries, output,
        run_fingerprint, config, versions, stop_after_generation=None, progress=True):
    if method not in STANDARD_METHODS or population_size < 2 or generations < 1:
        raise ValueError("Invalid method or population/generation budget")
    if not 0 <= elites < population_size or cache_entries < 0:
        raise ValueError("Invalid elite count or cache size")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) < 3
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Dataset must contain finite features and targets")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.json"
    train, test = split_indices(len(y), seed)
    split_hash = hashlib.sha256(
        np.asarray(train, dtype="<i8").tobytes() + np.asarray(test, dtype="<i8").tobytes()
    ).hexdigest()
    evaluator = PopulationEvaluator(x[train], y[train], ridge_config, tree_config,
                                    semantic_config, method, cache_entries)
    clock = time.perf_counter()
    rng = np.random.default_rng(seed)
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint["fingerprint"] != run_fingerprint:
            raise ValueError("Checkpoint does not match code, data, configuration or run parameters")
        if checkpoint["complete"]:
            write_outputs(output, checkpoint["curves"], checkpoint["summary"])
            return checkpoint["curves"], checkpoint["summary"]
        population = [tuples(item) for item in checkpoint["population"]]
        rng.bit_generator.state = checkpoint["rng_state"]
        counters = SemanticCounters(**checkpoint["counters"])
        curves = checkpoint["curves"]
        start_generation = checkpoint["next_generation"]
        elapsed_before = checkpoint["elapsed_seconds"]
        peak_before = checkpoint["peak_memory_bytes"]
        method_state = checkpoint["method_state"]
    else:
        if (output / "summary.json").exists() or (output / "generation_curves.csv").exists():
            raise FileExistsError("Output exists without a checkpoint")
        population = initialize_population(rng, population_size, x.shape[1], tree_config)
        counters, curves, start_generation = SemanticCounters(), [], 0
        elapsed_before, peak_before = 0.0, 0
        method_state = {"alpha": 0.0, "min_size": None, "max_size": None}

    for generation in range(start_generation, generations + 1):
        before_size = mean_tree_size(population)
        fitted = evaluator.evaluate(population, counters)
        population = [model.individual for model in fitted]
        best = select_best_individual(fitted)
        curves.append({
            "generation": generation,
            "mean_tree_size_before": before_size,
            "mean_tree_size_after": mean_tree_size(population),
            "mean_trees_per_individual": float(np.mean([len(ind) for ind in population])),
            "best_train_loocv_mse": best.ridge.mean_loocv_mse,
            "dsa_changed_trees": 0,
            **asdict(counters),
        })
        complete = generation == generations
        if not complete:
            children = next_population(fitted, population_size, elites, rng, x.shape[1],
                                       tree_config, mad_scope, method)
            if method == "DSA":
                scaled_x = StandardScaler().fit_transform(x[train])
                children[elites:], changes = approximate_subtrees(
                    children[elites:], scaled_x, rng, tree_config
                )
                curves[-1]["dsa_changed_trees"] = changes
            if method == "alpha-MOGP":
                child_models = evaluator.evaluate(children[elites:], counters)
                chosen, method_state = alpha_environmental_selection(
                    fitted, child_models, method_state, elite_count=elites
                )
                population = [model.individual for model in chosen]
            else:
                population = children
        elapsed = elapsed_before + time.perf_counter() - clock
        peak = max(peak_before, peak_memory_bytes())
        summary = None
        if complete:
            predictions = np.clip(best.predict(x[test]), y[train].min(), y[train].max())
            train_predictions = np.clip(best.predict(x[train]), y[train].min(), y[train].max())
            summary = {
                "label": ("configured_comparison"
                          if (population_size, generations, elites) == (200, 100, 2)
                          else "pilot_not_thesis_replication"),
                "dataset": dataset, "method": method, "seed": seed,
                "population_size": population_size, "generations": generations,
                "evaluated_populations": generations + 1, "elite_count": elites,
                "training_samples": len(train), "test_samples": len(test),
                "split_sha256": split_hash, "run_fingerprint": run_fingerprint,
                "elapsed_seconds": elapsed, "peak_process_working_set_bytes": peak,
                "train_r2": float(r2_score(y[train], train_predictions)),
                "test_r2": float(r2_score(y[test], predictions)),
                "mean_tree_size": float(np.mean([size(tree) for tree in best.individual])),
                "total_nodes": sum(size(tree) for tree in best.individual),
                "best_individual": json.loads(json.dumps(best.individual)),
                "best_loocv_squared_errors": best.ridge.loocv_squared_errors.tolist(),
                "test_predictions": predictions.tolist(), "counters": asdict(counters),
                "cache_entries": cache_entries, "versions": versions, "config": config,
            }
            summary["gap"] = summary["train_r2"] - summary["test_r2"]
        checkpoint = {
            "fingerprint": run_fingerprint, "complete": complete,
            "next_generation": generation + 1, "population": population,
            "rng_state": rng.bit_generator.state, "counters": asdict(counters),
            "method_state": method_state,
            "curves": curves, "elapsed_seconds": elapsed, "peak_memory_bytes": peak,
            "summary": summary,
        }
        atomic_write(checkpoint_path, json.dumps(checkpoint, allow_nan=False))
        if complete:
            checkpoint["elapsed_seconds"] = elapsed_before + time.perf_counter() - clock
            checkpoint["peak_memory_bytes"] = max(peak, peak_memory_bytes())
            summary["elapsed_seconds"] = checkpoint["elapsed_seconds"]
            summary["peak_process_working_set_bytes"] = checkpoint["peak_memory_bytes"]
            atomic_write(checkpoint_path, json.dumps(checkpoint, allow_nan=False))
        if progress:
            print(f"{dataset} {method}: generation {generation}/{generations}, "
                  f"{elapsed:.1f}s, peak {peak / 1024**2:.1f} MiB", flush=True)
        if complete:
            write_outputs(output, curves, summary)
            return curves, summary
        if stop_after_generation is not None and generation >= stop_after_generation:
            return None
    raise RuntimeError("Checkpoint generation exceeds configured budget")


def write_outputs(output, curves, summary):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=curves[0].keys())
    writer.writeheader()
    writer.writerows(curves)
    atomic_write(output / "generation_curves.csv", buffer.getvalue())
    atomic_write(output / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    raise SystemExit("Use python -m gpfc.experiment.run_all instead of the benchmark module directly.")


if __name__ == "__main__":
    main()
