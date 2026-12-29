import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from shm_repro.scheduler import run_batch
from shm_repro.speed_probe import parallel_worker_count, selected_workloads


class SchedulerTests(unittest.TestCase):
    def test_stratified_extreme_workloads(self):
        frame = pd.DataFrame([
            (s, f"d{s}{i}", s * 100 + i, 3) for s in range(1, 5) for i in range(5)
        ], columns=["stratum", "dataset", "n_instances", "n_features"])
        self.assertEqual(selected_workloads(frame), [
            ("d10", "SHM-GP"), ("d10", "DepthLimit"),
            ("d40", "SHM-GP"), ("d40", "DepthLimit"),
        ])

    def test_records_success_and_failure_with_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            jobs = [{"dataset": "ok", "method": "SHM-GP", "seed": 0, "output": root / "ok"},
                    {"dataset": "bad", "method": "DepthLimit", "seed": 0, "output": root / "bad"}]

            def fake_command(job, _):
                return [sys.executable, "-c",
                        f"import sys,time; print('started'); time.sleep(.1); "
                        f"sys.exit({0 if job['dataset'] == 'ok' else 3})"]

            event_log = root / "events.jsonl"
            result = run_batch(jobs, 2, root, poll_seconds=.02, command_factory=fake_command,
                               event_log=event_log)
            statuses = {row["dataset"]: row for row in result["results"]}
            self.assertEqual(statuses["ok"]["exit_code"], 0)
            self.assertEqual(statuses["bad"]["exit_code"], 3)
            self.assertGreater(result["peak_sampled_tree_rss_bytes"], 0)
            for item in statuses.values():
                self.assertIn("started", Path(item["log"]).read_text(encoding="utf-8"))
            self.assertEqual(len(event_log.read_text(encoding="utf-8").splitlines()), 2)

    def test_duplicate_output_is_rejected(self):
        job = {"dataset": "a", "method": "SHM-GP", "seed": 0, "output": Path("same")}
        with self.assertRaisesRegex(ValueError, "separate"):
            run_batch([job, job], 2, Path("."))

    def test_low_memory_prevents_process_launch(self):
        job = {"dataset": "a", "method": "SHM-GP", "seed": 0, "output": Path("same")}
        with patch("shm_repro.scheduler.psutil.virtual_memory",
                   return_value=SimpleNamespace(total=1000, available=50)):
            with self.assertRaisesRegex(RuntimeError, "memory"):
                run_batch([job], 1, Path("."), min_available_bytes=200)

    def test_preflight_reduces_workers_below_twenty_percent(self):
        self.assertEqual(parallel_worker_count(SimpleNamespace(total=1000, available=199)), 2)
        self.assertEqual(parallel_worker_count(SimpleNamespace(total=1000, available=200)), 4)


if __name__ == "__main__":
    unittest.main()
