"""Reproducible benchmark entry point; smoke output is isolated."""
import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from data import DATASETS, ROOT, load_dataset, make_split
from methods import METHODS, held_out, run
from report import write_reports


def task(dataset, x, y, seed, method, pop_size, generations):
    with threadpool_limits(limits=1):
        split = make_split(x, y, seed)
        start = time.perf_counter()
        result = run(method, split.x_train, split.y_train, seed, pop_size, generations)
        elapsed = time.perf_counter() - start
        row = dict(dataset=dataset, method=method, seed=seed, split_hash=split.split_hash,
                   runtime_sec=elapsed, pop_size=pop_size, generations=generations)
        row.update(held_out(result, method, split.x_train, split.y_train, split.x_test, split.y_test))
        c = result["counters"]
        row.update(clip_rate=c["clipped"] / max(c["values"], 1),
                   cpp_positive_generations=c["cpp_positive"],
                   pareto_multiple_generations=c["pareto_multiple"],
                   hoist_count=c["hoist"], dedup_count=c["dedup"])
        curves = [dict(dataset=dataset, method=method, seed=seed, **curve)
                  for curve in result["curves"]]
        print(f"completed {dataset} {method} seed={seed} ({elapsed:.1f}s)", flush=True)
        return row, curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, default=15, help="number of seeds starting at zero")
    parser.add_argument("--pop-size", type=int, default=200)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    if args.smoke:
        args.seeds, args.pop_size, args.generations = 2, 20, 10
    if args.seeds < 1 or args.pop_size < 3 or args.generations < 1 or args.n_jobs == 0:
        parser.error("seeds >= 1, population >= 3, generations >= 1, n-jobs != 0 required")
    output = ROOT / "results" / "smoke" if args.smoke else ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS[:2] if args.smoke else DATASETS
    loaded = {name: load_dataset(name) for name in datasets}
    for name, (x, _) in loaded.items():
        print(f"{name}: n_samples={len(x)}, n_features={x.shape[1]}", flush=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    code_hash = hashlib.sha256()
    for filename in ("data.py", "gp_core.py", "methods.py", "metrics.py", "run_experiment.py"):
        # Line endings are normalized so that Git checkouts on any platform agree.
        code_hash.update((ROOT / "src" / filename).read_bytes().replace(b"\r\n", b"\n"))
    code_hash = code_hash.hexdigest()
    results, pending = [], []
    for name in datasets:
        x, y = loaded[name]
        digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        for seed in range(args.seeds):
            for method in METHODS:
                path = checkpoint_dir / f"{name}--{method}--{seed}.json"
                if path.exists():
                    checkpoint = json.loads(path.read_text(encoding="utf-8"))
                    if (checkpoint["data_hash"] != digest or checkpoint["code_hash"] != code_hash
                            or checkpoint["pop_size"] != args.pop_size
                            or checkpoint["generations"] != args.generations):
                        raise ValueError(f"Checkpoint configuration mismatch: {path}")
                    results.append((checkpoint["row"], checkpoint["curves"]))
                else:
                    pending.append((name, x, y, seed, method, digest, path))
    jobs = (delayed(task)(name, x, y, seed, method, args.pop_size, args.generations)
            for name, x, y, seed, method, _, _ in pending)
    lookup = {(name, method, seed): (digest, path)
              for name, _, _, seed, method, digest, path in pending}
    start = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for row, curves in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(jobs):
            digest, path = lookup[(row["dataset"], row["method"], row["seed"])]
            if np.isnan(row["bloat_index_final"]):
                row["bloat_index_final"] = None
            checkpoint = dict(data_hash=digest, code_hash=code_hash,
                              pop_size=args.pop_size, generations=args.generations,
                              row=row, curves=curves)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(checkpoint, allow_nan=False), encoding="utf-8")
            os.replace(temp, path)
            results.append((row, curves))
    raw = pd.DataFrame([r for r, _ in results])
    curves = pd.DataFrame([c for _, cs in results for c in cs])
    raw.sort_values(["dataset", "method", "seed"], inplace=True, ignore_index=True)
    curves.sort_values(["dataset", "method", "seed", "generation"], inplace=True, ignore_index=True)
    raw.to_csv(output / "raw_results.csv", index=False, float_format="%.17g")
    curves.to_csv(output / "generation_curves.csv", index=False, float_format="%.17g")
    write_reports(raw, output)
    if pending:
        metadata = dict(finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        wall_time_sec=round(time.perf_counter() - start, 2),
                        executed_runs=len(pending), resumed_runs=len(results) - len(pending),
                        n_jobs=args.n_jobs, logical_cpus=os.cpu_count(),
                        python=platform.python_version(), platform=platform.platform(),
                        code_hash=code_hash)
        (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                  encoding="utf-8")
    print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    main()
