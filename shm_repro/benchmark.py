"""Checkpointed full-budget SHM-GP and DepthLimit timing runs."""

import argparse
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
import sklearn
import threadpoolctl
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from shm_repro.datasets import ROOT, load_catalog, load_config
from shm_repro.engine import METHODS, PopulationEvaluator, mean_tree_size, next_population
from shm_repro.ridge import load_ridge_config, select_best_individual
from shm_repro.semantic import SemanticCounters, load_mad_scope, load_semantic_config
from shm_repro.trees import initialize_population, load_tree_config, size


LOGGER = logging.getLogger(__name__)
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
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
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
    for path in (config_path, data_path, Path(__file__), ROOT / "shm_repro" / "engine.py",
                 ROOT / "shm_repro" / "datasets.py", ROOT / "shm_repro" / "trees.py",
                 ROOT / "shm_repro" / "ridge.py", ROOT / "shm_repro" / "semantic.py"):
        digest.update(path.read_bytes())
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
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
    if method not in METHODS or population_size < 2 or generations < 1:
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
    train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                   random_state=seed, shuffle=True)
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
    else:
        if (output / "summary.json").exists() or (output / "generation_curves.csv").exists():
            raise FileExistsError("Output exists without a checkpoint")
        population = initialize_population(rng, population_size, x.shape[1], tree_config)
        counters, curves, start_generation = SemanticCounters(), [], 0
        elapsed_before, peak_before = 0.0, 0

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
            **asdict(counters),
        })
        complete = generation == generations
        if not complete:
            population = next_population(fitted, population_size, elites, rng, x.shape[1],
                                         tree_config, mad_scope)
        elapsed = elapsed_before + time.perf_counter() - clock
        peak = max(peak_before, peak_memory_bytes())
        summary = None
        if complete:
            predictions = best.predict(x[test])
            summary = {
                "label": ("full_budget_timing_not_full_replication"
                          if (population_size, generations, elites) == (1000, 100, 10)
                          else "pilot_not_thesis_replication"),
                "dataset": dataset, "method": method, "seed": seed,
                "population_size": population_size, "generations": generations,
                "evaluated_populations": generations + 1, "elite_count": elites,
                "training_samples": len(train), "test_samples": len(test),
                "split_sha256": split_hash, "run_fingerprint": run_fingerprint,
                "elapsed_seconds": elapsed, "peak_process_working_set_bytes": peak,
                "train_r2": float(r2_score(y[train], best.predict(x[train]))),
                "test_r2": float(r2_score(y[test], predictions)),
                "mean_tree_size": float(np.mean([size(tree) for tree in best.individual])),
                "total_nodes": sum(size(tree) for tree in best.individual),
                "best_individual": json.loads(json.dumps(best.individual)),
                "best_loocv_squared_errors": best.ridge.loocv_squared_errors.tolist(),
                "test_predictions": predictions.tolist(), "counters": asdict(counters),
                "cache_entries": cache_entries, "versions": versions, "config": config,
            }
        checkpoint = {
            "fingerprint": run_fingerprint, "complete": complete,
            "next_generation": generation + 1, "population": population,
            "rng_state": rng.bit_generator.state, "counters": asdict(counters),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--elites", type=int, default=10)
    parser.add_argument("--cache-entries", type=int, default=2048)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results_thesis" / "datasets_cache")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selected = load_catalog(load_config(args.config))
    dataset = selected[selected["dataset"] == args.dataset]
    if len(dataset) != 1:
        raise ValueError(f"Dataset not in selected PMLB catalog: {args.dataset}")
    path = args.data_dir / args.dataset / f"{args.dataset}.tsv.gz"
    frame = pd.read_csv(path, sep="\t", compression="gzip")
    if ("target" not in frame or len(frame) != int(dataset["n_instances"].iloc[0])
            or frame.shape[1] - 1 != int(dataset["n_features"].iloc[0])):
        raise ValueError("Cached dataset does not match PMLB metadata")
    x = frame.drop(columns="target").to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=float)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    parameters = {"dataset": args.dataset, "method": args.method, "seed": args.seed,
                  "population": args.population, "generations": args.generations,
                  "elites": args.elites, "cache_entries": args.cache_entries, "blas_threads": 1}
    run_fingerprint, versions = fingerprint(args.config, path, parameters)
    output = args.output or ROOT / "results_thesis" / "timing" / args.dataset / args.method
    with threadpool_limits(limits=1):
        run(x, y, args.dataset, args.seed, args.population, args.generations, args.elites,
            load_tree_config(args.config), load_ridge_config(args.config),
            load_semantic_config(args.config), load_mad_scope(args.config), args.method,
            args.cache_entries, output, run_fingerprint, config, versions)


if __name__ == "__main__":
    main()
