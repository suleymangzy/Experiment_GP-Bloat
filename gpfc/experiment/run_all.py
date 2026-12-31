"""Schedule checkpointed GP and RidgeCV runs for the configured experiment."""

import argparse
import hashlib
import io
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import yaml
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from threadpoolctl import threadpool_limits

from gpfc.experiment.run_single import ROOT, atomic_write, fingerprint, peak_memory_bytes, run
from gpfc.core.data import fetch_pmlb_data, split_dataset, split_indices
from gpfc.core.evolution import METHODS, VJM_METHODS
from gpfc.core.ridge import load_ridge_config
from gpfc.experiment.scheduler import run_batch
from gpfc.core.selection import load_mad_scope, load_semantic_config
from gpfc.core.trees import load_tree_config
from gpfc.methods.vicinal import load_vicinal, save_vicinal, synthesize, vicinal_rng
from gpfc.methods.vjm import run_vjm


DEFAULT_CONFIG = ROOT / "configs" / "main.yaml"
DEFAULT_RESULTS = ROOT / "results" / "vjm_comparison"
DATASET_GROUPS = {
    "linear_reference_competitive": [
        "547_no2", "294_satellite_image", "1028_SWD", "574_house_16H",
    ],
    "nonlinear": [
        "197_cpu_act", "nikuradse_2", "201_pol", "first_principles_supernovae_zr",
    ],
}


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be a mapping")
    groups = config["datasets"]
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Dataset groups must be a nonempty mapping")
    names = [name for group in groups.values() for name in group]
    if not names or len(names) != len(set(names)):
        raise ValueError("Dataset names must be nonempty and unique")
    if config["methods"] != list(METHODS):
        raise ValueError("Configured GP methods do not match implemented methods")
    if config["reference"] != "RidgeCV":
        raise ValueError("Unsupported reference method")
    expected = {
        "DTS": {"tournament_size": 7, "parsimony": 1.4},
        "Tarpeian": {"rate": 0.3}, "PAP": {"rate": 0.5},
        "alpha-MOGP": {"initial_alpha": 0, "step": 90},
        "TS-S": {"tournament_size": 7},
    }
    if config["method_parameters"] != expected or config["offspring_rounds_per_pair"] != 10:
        raise ValueError("Unsupported method settings or offspring round count")
    if config["representation"]["trees_per_individual"] != 10:
        raise ValueError("The current operators require ten trees and ten rounds")
    if config["selection"] != "automatic_epsilon_lexicase" or config["gsg"] is not False:
        raise ValueError("Unsupported selection or GSG setting")
    if config["functions"] != [
            "Add", "Sub", "Mul", "AQ", "Sin", "Cos", "SqrtAbs", "Max", "Min", "Negative"]:
        raise ValueError("Configured functions do not match the GP operators")
    if config["ridge_cv"] != "LOOCV" or config["ridge"]["alphas"] != [0.1, 1.0, 10.0]:
        raise ValueError("Unsupported Ridge CV or alpha settings")
    if config.get("evaluation_cache_entries") != 2048:
        raise ValueError("The shared individual-evaluation cache must contain 2048 entries")
    if config.get("vjm") != {
            "vicinal_neighbors": 10, "label_gamma": 0.5, "tree_cache_entries": 32768,
    }:
        raise ValueError("Unsupported VJM data or tree-cache settings")
    return config


def validate_main_design(config):
    if (config["datasets"] != DATASET_GROUPS or config["seeds"] != list(range(5))
            or (config["population_size"], config["generations"], config["elites"])
            != (200, 100, 2)):
        raise ValueError("The batch runner requires the preregistered dataset and budget design")
    tree = config["representation"]
    required = {
        "initial_min_depth": 0, "initial_max_depth": 6, "max_depth": 10,
        "sqrt_mode": "absolute", "probability_application": "per_round",
        "crossover_probability": 0.9, "mutation_probability": 0.1,
    }
    if any(tree.get(key) != value for key, value in required.items()):
        raise ValueError("The batch runner requires the preregistered tree design")


def datasets(config):
    return [(name, group) for group, names in config["datasets"].items() for name in names]


def ensure_vjm_results_path(path):
    protected = (ROOT / "results").resolve()
    if Path(path).resolve() == protected:
        raise ValueError("The original results directory is read-only for this experiment")


def cache_dataset(name, data_dir):
    path = Path(data_dir) / f"{name}.npz"
    if not path.exists():
        X, y = fetch_pmlb_data(name)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, X=np.asarray(X), y=np.asarray(y))
        atomic_write(path, buffer.getvalue())
    return path


def make_jobs(config, raw_dir, config_path, selected_dataset=None,
              selected_seed=None, selected_method=None):
    names = dict(datasets(config))
    methods = config["methods"] + [config["reference"]]
    if selected_dataset is not None and selected_dataset not in names:
        raise ValueError("Unknown dataset")
    if selected_seed is not None and selected_seed not in config["seeds"]:
        raise ValueError("Unknown seed")
    if selected_method is not None and selected_method not in methods:
        raise ValueError("Unknown method")
    return [
        {"dataset": dataset, "group": group, "seed": seed, "method": method,
         "output": Path(raw_dir) / "runs" / dataset / method / f"seed_{seed:02d}",
         "config": Path(config_path),
         **({"vicinal_data": Path(raw_dir) / "vicinal" / dataset
             / f"seed_{seed:02d}.npz"} if method in VJM_METHODS else {})}
        for seed in config["seeds"] if selected_seed is None or seed == selected_seed
        for dataset, group in datasets(config)
        if selected_dataset is None or dataset == selected_dataset
        for method in methods if selected_method is None or method == selected_method
    ]


def run_ridge(X, y, dataset, seed, output, digest, versions, alphas, config):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint["fingerprint"] != digest or not checkpoint["complete"]:
            raise ValueError("Ridge checkpoint does not match the run")
        atomic_write(output / "summary.json", json.dumps(checkpoint["summary"], indent=2))
        return checkpoint["summary"]
    if (output / "summary.json").exists():
        raise FileExistsError("Ridge summary exists without a checkpoint")
    start = time.perf_counter()
    data = split_dataset(X, y, seed, dataset)
    estimator = RidgeCV(alphas=alphas, cv=LeaveOneOut(), scoring="neg_mean_squared_error")
    estimator.fit(data.X_train, data.y_train)
    train_predictions = data.test_predictions(estimator.predict(data.X_train))
    test_predictions = data.test_predictions(estimator.predict(data.X_test))
    train_r2 = float(r2_score(data.y_train_raw, train_predictions))
    test_r2 = float(r2_score(data.y_test, test_predictions))
    summary = {
        "dataset": dataset, "method": "RidgeCV", "seed": seed,
        "train_r2": train_r2, "test_r2": test_r2, "gap": train_r2 - test_r2,
        "mean_tree_size": None, "total_nodes": None,
        "elapsed_seconds": time.perf_counter() - start,
        "peak_process_working_set_bytes": peak_memory_bytes(),
        "alpha": float(estimator.alpha_), "run_fingerprint": digest, "versions": versions,
        "config": config,
    }
    checkpoint = {"fingerprint": digest, "complete": True, "summary": summary}
    atomic_write(checkpoint_path, json.dumps(checkpoint, allow_nan=False))
    atomic_write(output / "summary.json", json.dumps(summary, indent=2, allow_nan=False))
    return summary


def _split_fingerprint(X, seed):
    train, test = split_indices(len(X), seed)
    return hashlib.sha256(
        np.asarray(train, dtype="<i8").tobytes() + np.asarray(test, dtype="<i8").tobytes()
    ).hexdigest()


def _vicinal_fingerprint(config_path, data_path, seed, split_sha256):
    digest = hashlib.sha256()
    data_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    for path in (
        Path(config_path), Path(data_path),
        ROOT / "gpfc" / "methods" / "vicinal.py",
        ROOT / "gpfc" / "core" / "data.py",
    ):
        digest.update(path.read_bytes())
    digest.update(f"{seed}:{split_sha256}:{data_hash}".encode("utf-8"))
    return digest.hexdigest()


def prepare_vicinal_datasets(config, raw_dir, config_path, selected_dataset=None,
                             selected_seed=None):
    raw_dir = Path(raw_dir)
    dataset_names = {name for name, _ in datasets(config)}
    if selected_dataset is not None and selected_dataset not in dataset_names:
        raise ValueError("Unknown dataset")
    if selected_seed is not None and selected_seed not in config["seeds"]:
        raise ValueError("Unknown seed")
    for dataset, _ in datasets(config):
        if selected_dataset is not None and dataset != selected_dataset:
            continue
        data_path = raw_dir / "datasets" / f"{dataset}.npz"
        with np.load(data_path, allow_pickle=False) as archive:
            X, y = archive["X"], archive["y"]
        for seed in config["seeds"]:
            if selected_seed is not None and seed != selected_seed:
                continue
            split_hash = _split_fingerprint(X, seed)
            fingerprint_value = _vicinal_fingerprint(
                config_path, data_path, seed, split_hash
            )
            output = raw_dir / "vicinal" / dataset / f"seed_{seed:02d}.npz"
            if output.exists():
                load_vicinal(output, fingerprint_value)
                continue
            data = split_dataset(X, y, seed, dataset)
            started = time.perf_counter()
            vicinal = synthesize(
                data.X_train, data.y_train, vicinal_rng(seed), seed,
                config["vjm"]["vicinal_neighbors"], config["vjm"]["label_gamma"],
                cv_X=data.X_train_raw, cv_y=data.y_train_raw,
            )
            vicinal = replace(
                vicinal,
                preparation_time_s=time.perf_counter() - started,
                split_sha256=split_hash,
            )
            save_vicinal(output, vicinal, fingerprint_value)


def run_worker(dataset, method, seed, config_path, data_dir, output, vicinal_path=None):
    config = load_config(config_path)
    make_jobs(config, Path(output).parent, config_path, dataset, seed, method)
    path = Path(data_dir) / f"{dataset}.npz"
    with np.load(path, allow_pickle=False) as archive:
        X, y = archive["X"], archive["y"]
    parameters = {
        "dataset": dataset, "method": method, "seed": seed,
        "population": config["population_size"], "generations": config["generations"],
        "elites": config["elites"], "blas_threads": 1,
        "individual_cache_entries": config["evaluation_cache_entries"],
        "tree_cache_entries": config["vjm"]["tree_cache_entries"],
    }
    digest, versions = fingerprint(config_path, path, parameters)
    versions["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with threadpool_limits(limits=1):
        if method == "RidgeCV":
            return run_ridge(X, y, dataset, seed, output, digest, versions,
                             load_ridge_config(config_path).alphas, config)
        if method in VJM_METHODS:
            path = Path(vicinal_path) if vicinal_path is not None else (
                Path(data_dir).parent / "vicinal" / dataset / f"seed_{seed:02d}.npz"
            )
            split_hash = _split_fingerprint(X, seed)
            vicinal = load_vicinal(
                path, _vicinal_fingerprint(config_path, Path(data_dir) / f"{dataset}.npz",
                                          seed, split_hash)
            )
            return run_vjm(
                X, y, dataset, seed, config["population_size"], config["generations"],
                load_tree_config(config_path), load_ridge_config(config_path),
                load_mad_scope(config_path), method, vicinal,
                config["vjm"]["tree_cache_entries"], config["evaluation_cache_entries"],
                output, digest, config, versions,
            )
        return run(X, y, dataset, seed, config["population_size"], config["generations"],
                   config["elites"], load_tree_config(config_path),
                   load_ridge_config(config_path), load_semantic_config(config_path),
                   load_mad_scope(config_path), method,
                   config["evaluation_cache_entries"], output, digest, config, versions)


def require_committed_plan():
    subprocess.run(["git", "cat-file", "-e", "HEAD:docs/PROTOCOL.md"],
                   cwd=ROOT, check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "docs/PROTOCOL.md"],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dataset")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vicinal-data", type=Path)
    args = parser.parse_args()
    ensure_vjm_results_path(args.results)
    if args.worker:
        if any(value is None for value in (args.dataset, args.seed, args.method,
                                            args.data_dir, args.output)):
            parser.error("Worker requires dataset, seed, method, data directory and output")
        run_worker(args.dataset, args.method, args.seed, args.config, args.data_dir,
                   args.output, args.vicinal_data)
        return
    if args.workers < 1:
        parser.error("workers must be positive")
    require_committed_plan()
    config = load_config(args.config)
    validate_main_design(config)
    raw = args.results / "raw"
    data_dir = raw / "datasets"
    log_dir = args.results / "logs"
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(config, raw, args.config.resolve(), args.dataset, args.seed, args.method)
    for name in dict.fromkeys(job["dataset"] for job in jobs):
        cache_dataset(name, data_dir)
    if args.method is None or args.method in VJM_METHODS:
        prepare_vicinal_datasets(config, raw, args.config.resolve(),
                                 args.dataset, args.seed)
    outcome = run_batch(jobs, args.workers, data_dir,
                        event_log=log_dir / "events.jsonl",
                        min_available_bytes=int(psutil.virtual_memory().total * 0.2))
    failures = [item for item in outcome["results"] if item["exit_code"] != 0]
    if failures:
        raise SystemExit(f"{len(failures)} runs failed; checkpoints and logs were preserved")


if __name__ == "__main__":
    main()
