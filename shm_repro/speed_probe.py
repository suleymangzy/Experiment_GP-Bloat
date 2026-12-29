"""Measure identical full-budget workloads sequentially and in parallel."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import psutil

from shm_repro.benchmark import atomic_write
from shm_repro.datasets import ROOT
from shm_repro.scheduler import run_batch

BASE = ROOT / "results_thesis" / "reduced_replication"
METHODS = ("SHM-GP", "DepthLimit")


def selected_workloads(selection):
    if len(selection) != 20 or selection.groupby("stratum").size().to_dict() != {
            1: 5, 2: 5, 3: 5, 4: 5}:
        raise ValueError("Expected the preregistered 20-dataset selection")
    extremes = []
    for stratum in (1, 4):
        group = selection[selection["stratum"] == stratum].sort_values(
            ["n_instances", "dataset"], kind="stable"
        )
        extremes.append(group.iloc[0]["dataset"])
    return [(dataset, method) for dataset in extremes for method in METHODS]


def jobs_for(workloads, root):
    return [{"dataset": dataset, "method": method, "seed": 0,
             "output": root / dataset / method / "seed_00"} for dataset, method in workloads]


def parallel_worker_count(memory):
    return 2 if memory.available < 0.2 * memory.total else 4


def load_summary(job):
    output = Path(job["output"])
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if not checkpoint["complete"] or (
        summary["dataset"], summary["method"], summary["seed"],
        summary["population_size"], summary["generations"], summary["elite_count"]
    ) != (job["dataset"], job["method"], job["seed"], 1000, 100, 10):
        raise ValueError(f"Incomplete or mismatched run: {output}")
    return summary


def same_results(serial_jobs, parallel_jobs):
    keys = ("split_sha256", "best_individual", "best_loocv_squared_errors",
            "test_predictions", "train_r2", "test_r2", "mean_tree_size", "total_nodes",
            "counters")
    for a, b in zip(serial_jobs, parallel_jobs):
        left, right = load_summary(a), load_summary(b)
        if any(left[key] != right[key] for key in keys):
            return False
        if ((Path(a["output"]) / "generation_curves.csv").read_bytes()
                != (Path(b["output"]) / "generation_curves.csv").read_bytes()):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--resume-serial-attempt", type=int)
    args = parser.parse_args()
    base = args.base.resolve()
    probe_dir = base / "speed_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    final = probe_dir / "measurement.json"
    if final.exists():
        raise FileExistsError("Speed measurement already exists; preserve it")
    workloads = selected_workloads(pd.read_csv(base / "datasets.csv"))
    attempts = [int(p.name.split("_")[1]) for p in probe_dir.glob("attempt_*")
                if p.is_dir() and p.name.split("_")[-1].isdigit()]
    data_dir = base / "datasets_cache"
    if args.resume_serial_attempt is None:
        attempt = probe_dir / f"attempt_{max(attempts, default=0) + 1:03d}"
        attempt.mkdir()
    else:
        attempt = probe_dir / f"attempt_{args.resume_serial_attempt:03d}"
        if not attempt.is_dir():
            raise FileNotFoundError(f"Speed attempt not found: {attempt}")
    serial_jobs = jobs_for(workloads, attempt / "serial")
    parallel_jobs = jobs_for(workloads, attempt / "parallel")
    if args.resume_serial_attempt is None:
        result = {"workloads": workloads, "attempt": str(attempt), "status": "in_progress"}
        atomic_write(attempt / "status.json", json.dumps(result, indent=2))
        serial = run_batch(serial_jobs, 1, data_dir)
    else:
        result = json.loads((attempt / "status.json").read_text(encoding="utf-8"))
        if result["status"] != "serial_failed" or result["workloads"] != [
                list(workload) for workload in workloads]:
            raise ValueError("Only a matching failed sequential attempt can be resumed")
        previous = result["serial"]
        failed = {(row["dataset"], row["method"], row["seed"])
                  for row in previous["results"] if row["exit_code"] != 0}
        retry_jobs = [job for job in serial_jobs
                      if (job["dataset"], job["method"], job["seed"]) in failed]
        if not retry_jobs:
            raise ValueError("No failed sequential jobs to resume")
        history = attempt / f"serial_failure_{len(result.get('serial_retries', [])) + 1:03d}.json"
        atomic_write(history, json.dumps(result, indent=2, allow_nan=False) + "\n")
        retry = run_batch(retry_jobs, 1, data_dir)
        result.setdefault("serial_retries", []).append(retry)
        latest = {(row["dataset"], row["method"], row["seed"]): row
                  for row in previous["results"]}
        latest.update({(row["dataset"], row["method"], row["seed"]): row
                       for row in retry["results"]})
        serial = dict(previous)
        serial["results"] = list(latest.values())
        serial["wall_seconds"] += retry["wall_seconds"]
        serial["peak_sampled_tree_rss_bytes"] = max(
            previous["peak_sampled_tree_rss_bytes"], retry["peak_sampled_tree_rss_bytes"])
        serial["min_available_bytes"] = min(previous["min_available_bytes"],
                                            retry["min_available_bytes"])
    result["serial"] = serial
    atomic_write(attempt / "status.json", json.dumps(result, indent=2))
    if any(item["exit_code"] != 0 for item in serial["results"]):
        result["status"] = "serial_failed"
        atomic_write(attempt / "status.json", json.dumps(result, indent=2))
        raise RuntimeError(f"Sequential speed probe failed; see {attempt}")
    initial_memory = psutil.virtual_memory()
    probe_workers = parallel_worker_count(initial_memory)
    result["parallel_start_available_bytes"] = initial_memory.available
    result["parallel_start_total_bytes"] = initial_memory.total
    result["parallel_workers"] = probe_workers
    print(f"Parallel probe: {probe_workers} workers; "
          f"available memory {100 * initial_memory.available / initial_memory.total:.1f}%",
          flush=True)
    parallel = run_batch(parallel_jobs, probe_workers, data_dir)
    result["parallel"] = parallel
    atomic_write(attempt / "status.json", json.dumps(result, indent=2))
    if any(item["exit_code"] != 0 for item in parallel["results"]):
        result["status"] = "parallel_failed"
        atomic_write(attempt / "status.json", json.dumps(result, indent=2))
        raise RuntimeError(f"Parallel speed probe failed; see {attempt}")
    matches = same_results(serial_jobs, parallel_jobs)
    speedup = serial["wall_seconds"] / parallel["wall_seconds"]
    memory_ok = (parallel["peak_sampled_tree_rss_bytes"] <= 0.5 * parallel["total_physical_bytes"]
                 and parallel["min_available_bytes"] >= 0.2 * parallel["total_physical_bytes"])
    if not matches:
        result.update(status="output_mismatch", outputs_match=False)
        atomic_write(attempt / "status.json", json.dumps(result, indent=2))
        raise RuntimeError(f"Sequential and parallel results differ; see {attempt}")
    workers = probe_workers if speedup >= 1.2 and memory_ok else 1
    assumed_speedup = speedup if workers > 1 else 1.0
    result.update(status="complete", outputs_match=True, speedup=speedup,
                  memory_ok=memory_ok, selected_workers=workers,
                  estimated_400_wall_seconds=serial["wall_seconds"] * 100 / assumed_speedup)
    for job in serial_jobs:
        destination = base / "runs" / job["dataset"] / job["method"] / "seed_00"
        if destination.exists():
            existing = dict(job, output=destination)
            if not same_results([job], [existing]):
                raise FileExistsError(f"Existing run differs; refusing overwrite: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(job["output"], destination)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    atomic_write(attempt / "status.json", text)
    atomic_write(final, text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
