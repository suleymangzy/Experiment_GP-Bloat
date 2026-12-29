"""Resume and analyze the preregistered 400-run reduced replication."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import psutil

from shm_repro.benchmark import atomic_write
from shm_repro.datasets import ROOT
from shm_repro.reduced_analysis import analyze
from shm_repro.scheduler import run_batch
from shm_repro.speed_probe import BASE, METHODS


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(base, selection):
    files = {}
    for row in selection.itertuples(index=False):
        path = base / "datasets_cache" / row.dataset / f"{row.dataset}.tsv.gz"
        files[row.dataset] = file_hash(path)
    code = {}
    for name in ("benchmark.py", "engine.py", "trees.py", "ridge.py", "semantic.py",
                 "datasets.py", "scheduler.py", "speed_probe.py", "reduced_analysis.py",
                 "reduced_experiment.py"):
        code[name] = file_hash(ROOT / "shm_repro" / name)
    return {
        "selection_sha256": file_hash(base / "datasets.csv"),
        "analysis_plan_sha256": file_hash(base / "ANALIZ_PLANI.md"),
        "config_sha256": file_hash(ROOT / "config.yaml"),
        "requirements_sha256": file_hash(ROOT / "shm_repro" / "requirements.txt"),
        "speed_measurement_sha256": file_hash(base / "speed_probe" / "measurement.json"),
        "data_sha256": files,
        "code_sha256": code,
    }


def make_jobs(base, selection):
    return [
        {"dataset": dataset, "method": method, "seed": seed,
         "output": base / "runs" / dataset / method / f"seed_{seed:02d}"}
        for dataset in selection["dataset"]
        for seed in range(10)
        for method in METHODS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    base = args.base.resolve()
    selection = pd.read_csv(base / "datasets.csv")
    if len(selection) != 20 or selection["dataset"].duplicated().any():
        raise ValueError("Expected 20 distinct preregistered datasets")
    measurement = json.loads((base / "speed_probe" / "measurement.json").read_text(
        encoding="utf-8"))
    if measurement["status"] != "complete" or not measurement["outputs_match"]:
        raise ValueError("A valid completed speed measurement is required")
    workers = measurement["selected_workers"]
    if workers not in (1, 2, 4):
        raise ValueError("Invalid measured worker count")
    current = manifest(base, selection)
    manifest_path = base / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current != old:
            raise ValueError("Data, selection, configuration or experiment code changed")
    else:
        atomic_write(manifest_path, json.dumps(current, indent=2, allow_nan=False) + "\n")
    batch = run_batch(make_jobs(base, selection), workers, base / "datasets_cache",
                      event_log=base / "kosu_olaylari.jsonl",
                      min_available_bytes=int(psutil.virtual_memory().total * 0.2))
    batch_file = base / f"batch_{time.time_ns()}.json"
    atomic_write(batch_file, json.dumps(batch, indent=2, allow_nan=False) + "\n")
    _, failures, _, _ = analyze(base, batch["results"])
    if not failures.empty:
        raise SystemExit(f"{len(failures)} runs failed or were incomplete; see basarisiz_kosular.csv")
    print(f"Completed 400 runs; results: {base}", flush=True)


if __name__ == "__main__":
    main()
