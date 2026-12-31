"""Run independent, checkpointed benchmark processes with sampled memory."""

import os
import json
import subprocess
import sys
import time
import uuid
from collections import deque
from pathlib import Path

import psutil


def parallel_worker_count(memory):
    return 2 if memory.available < 0.2 * memory.total else 4


def command(job, data_dir):
    result = [
        sys.executable, "-m", "gpfc.experiment.run_all", "--worker",
        "--dataset", job["dataset"], "--method", job["method"],
        "--seed", str(job["seed"]), "--output", str(job["output"]),
        "--data-dir", str(data_dir),
    ]
    if "config" in job:
        result.extend(("--config", str(job["config"])))
    if "vicinal_data" in job:
        result.extend(("--vicinal-data", str(job["vicinal_data"])))
    return result


def process_tree_rss(pid):
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
        total = 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                pass
        return total
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return 0


def run_batch(jobs, workers, data_dir, poll_seconds=0.5, command_factory=command,
              event_log=None, min_available_bytes=0):
    if workers < 1 or poll_seconds <= 0 or min_available_bytes < 0:
        raise ValueError("Invalid worker count or polling interval")
    outputs = [str(Path(job["output"]).resolve()) for job in jobs]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Each job must have a separate output directory")
    pending = deque(jobs)
    active = {}
    results = []
    memory = psutil.virtual_memory()
    total_memory, minimum_available = memory.total, memory.available
    peak_rss = 0
    started = time.perf_counter()
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    try:
        while pending or active:
            while pending and len(active) < workers:
                available = psutil.virtual_memory().available
                if available < min_available_bytes:
                    if not active:
                        raise RuntimeError("Available system memory is below the safety threshold")
                    break
                job = pending.popleft()
                output = Path(job["output"])
                output.mkdir(parents=True, exist_ok=True)
                log = output / f"attempt-{uuid.uuid4().hex}.log"
                stream = log.open("x", encoding="utf-8")
                try:
                    process = subprocess.Popen(command_factory(job, data_dir), stdout=stream,
                                               stderr=subprocess.STDOUT, env=env)
                except BaseException:
                    stream.close()
                    raise
                active[process.pid] = (process, stream, job, log)
                print(f"START {job['dataset']} {job['method']} seed={job['seed']} pid={process.pid}",
                      flush=True)
            peak_rss = max(peak_rss, sum(process_tree_rss(pid) for pid in active))
            minimum_available = min(minimum_available, psutil.virtual_memory().available)
            finished = [pid for pid, (process, _, _, _) in active.items()
                        if process.poll() is not None]
            for pid in finished:
                process, stream, job, log = active.pop(pid)
                stream.close()
                event = {"dataset": job["dataset"], "method": job["method"],
                         "seed": job["seed"], "output": str(job["output"]),
                         "exit_code": process.returncode, "log": str(log)}
                results.append(event)
                if event_log is not None:
                    with Path(event_log).open("a", encoding="utf-8") as file:
                        file.write(json.dumps(event, allow_nan=False) + "\n")
                        file.flush()
                        os.fsync(file.fileno())
                print(f"END {job['dataset']} {job['method']} seed={job['seed']} "
                      f"exit={process.returncode}", flush=True)
            if active:
                time.sleep(poll_seconds)
    finally:
        for process, stream, _, _ in active.values():
            try:
                root = psutil.Process(process.pid)
                for child in root.children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                root.terminate()
            except psutil.NoSuchProcess:
                pass
            process.wait()
            stream.close()
    return {
        "wall_seconds": time.perf_counter() - started,
        "peak_sampled_tree_rss_bytes": peak_rss,
        "min_available_bytes": minimum_available,
        "total_physical_bytes": total_memory,
        "poll_seconds": poll_seconds,
        "workers": workers,
        "results": results,
    }
