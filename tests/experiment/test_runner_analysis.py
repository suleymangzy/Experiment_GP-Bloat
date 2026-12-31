import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from gpfc.analysis.statistics import (
    _append_cache_metrics, holm, load_runs, render_report, signed_rank, summarize,
)
from gpfc.experiment.run_all import (DEFAULT_CONFIG, cache_dataset, datasets, load_config, make_jobs,
                           run_worker, validate_main_design)
from gpfc.experiment.scheduler import run_batch


class RunnerAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(DEFAULT_CONFIG)

    def analysis_rows(self):
        rows = []
        methods = self.config["methods"] + ["RidgeCV"]
        for dataset_index, (dataset, group) in enumerate(datasets(self.config)):
            for seed in self.config["seeds"]:
                for method_index, method in enumerate(methods):
                    score = 0.9 - method_index * 0.02 + dataset_index * 0.001 + seed * 0.0001
                    if method == "VJM-GP+Cache":
                        score = (
                            0.9 - methods.index("VJM-GP") * 0.02
                            + dataset_index * 0.001 + seed * 0.0001
                        )
                    metric_index = methods.index("VJM-GP") if method == "VJM-GP+Cache" else method_index
                    gap = 0.05 + metric_index * 0.001
                    rows.append({
                        "dataset": dataset, "group": group, "seed": seed, "method": method,
                        "train_r2": score + gap, "test_r2": score,
                        "train_test_gap": gap,
                        "avg_tree_size": None if method == "RidgeCV" else 4 + metric_index,
                        "total_nodes": None if method == "RidgeCV" else 40 + metric_index,
                        "common_jensen_gap": 0.1 + metric_index + dataset_index / 100,
                        "independent_jensen_gap": (
                            np.nan if method == "VJM-GP+Cache"
                            else 0.2 + method_index + dataset_index / 100
                        ),
                        "time_s": 1.0 + method_index, "peak_mb": 10.0 + method_index,
                        "cache_time_reduction_pct": None,
                        "cache_speed_ratio": None,
                    })
        return pd.DataFrame(rows)

    def test_seed_first_jobs_include_ridge_separately(self):
        jobs = make_jobs(self.config, Path("raw"), DEFAULT_CONFIG)
        self.assertEqual(len(jobs), 440)
        self.assertEqual([job["seed"] for job in jobs], sorted(job["seed"] for job in jobs))
        self.assertEqual(sum(job["method"] == "RidgeCV" for job in jobs), 40)
        self.assertEqual(len([job for job in jobs if job["seed"] == 0]), 88)

    def test_batch_design_rejects_unregistered_budget(self):
        validate_main_design(self.config)
        changed = dict(self.config, population_size=201)
        with self.assertRaisesRegex(ValueError, "preregistered"):
            validate_main_design(changed)

    def test_missing_run_is_not_aggregated_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_runs(self.config, Path(directory), DEFAULT_CONFIG)

    def test_dataset_cache_does_not_replace_existing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            X, y = np.arange(12).reshape(6, 2), np.arange(6)
            with patch("gpfc.experiment.run_all.fetch_pmlb_data", return_value=(X, y)) as fetch:
                first = cache_dataset("example", directory)
                second = cache_dataset("example", directory)
            self.assertEqual(first, second)
            fetch.assert_called_once_with("example")
            with np.load(first, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["X"], X)
                np.testing.assert_array_equal(archive["y"], y)

    def test_analysis_rejects_changed_cached_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(self.config, datasets={"group": ["547_no2"]}, seeds=[0])
            data_dir = root / "datasets"
            data_dir.mkdir()
            data_path = data_dir / "547_no2.npz"
            data_path.write_bytes(b"original")
            data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
            for job in make_jobs(config, root, DEFAULT_CONFIG):
                output = job["output"]
                output.mkdir(parents=True)
                is_ridge = job["method"] == "RidgeCV"
                summary = {
                    "dataset": job["dataset"], "method": job["method"], "seed": job["seed"],
                    "train_r2": 0.8, "test_r2": 0.7, "gap": 0.1,
                    "mean_tree_size": None if is_ridge else 4,
                    "total_nodes": None if is_ridge else 40,
                    "elapsed_seconds": 1, "peak_process_working_set_bytes": 100,
                    "tree_cache_hit_rate_pct": 50 if job["method"] == "VJM-GP+Cache" else 0,
                    "run_fingerprint": "fingerprint", "config": config,
                    "versions": {"dataset_sha256": data_hash},
                }
                checkpoint = {"fingerprint": "fingerprint", "complete": True, "summary": summary}
                (output / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
                (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            self.assertEqual(len(load_runs(config, root, DEFAULT_CONFIG)), 11)
            data_path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
                load_runs(config, root, DEFAULT_CONFIG)

    def test_ridge_checkpoint_and_data_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            rng = np.random.default_rng(42)
            X = rng.normal(size=(24, 2))
            y = X[:, 0] + X[:, 1]
            data_path = data_dir / "547_no2.npz"
            np.savez_compressed(data_path, X=X, y=y)
            output = root / "ridge"
            first = run_worker("547_no2", "RidgeCV", 0, DEFAULT_CONFIG, data_dir, output)
            again = run_worker("547_no2", "RidgeCV", 0, DEFAULT_CONFIG, data_dir, output)
            self.assertEqual(first, again)
            self.assertIn(first["alpha"], (0.1, 1.0, 10.0))
            np.savez_compressed(data_path, X=X, y=y + 1)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                run_worker("547_no2", "RidgeCV", 0, DEFAULT_CONFIG, data_dir, output)

    def test_exploratory_statistics_and_holm_minimum(self):
        rows = self.analysis_rows()
        summary, paired, group, friedman, ranks, tests, ridge = summarize(
            rows, self.config
        )
        self.assertEqual(len(summary), 88)
        self.assertEqual(len(paired), 440)
        self.assertEqual(len(group), 22)
        self.assertEqual(len(ridge), 40)
        np.testing.assert_allclose(friedman["kendall_w"], 1.0)
        np.testing.assert_allclose(ranks.loc[ranks.method == "SHM-GP", "mean_rank"], 1.0)
        self.assertTrue(tests.loc[tests["p_holm"].notna(), "p_holm"].between(0, 1).all())
        self.assertTrue(tests.loc[
            (tests.family == "VJM-GP_vs_Cache") & (tests.metric == "test_r2"),
            "bitwise_equal",
        ].iloc[0])
        self.assertTrue((tests.loc[
            (tests.family == "SHM-GP_vs_GP") & (tests.metric == "test_r2"),
            "rank_biserial",
        ] == -1).all())
        self.assertEqual(signed_rank(np.zeros(8)), (1.0, 0.0))
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        incomplete = rows.copy()
        incomplete = incomplete[incomplete.dataset != datasets(self.config)[0][0]]
        with self.assertRaisesRegex(ValueError, "all seeds"):
            summarize(incomplete, self.config)
        tied = rows.copy()
        tied.loc[tied.method != "RidgeCV", "avg_tree_size"] = 4
        _, _, _, tied_friedman, _, tied_tests, _ = summarize(tied, self.config)
        size_friedman = tied_friedman[tied_friedman.metric == "avg_tree_size"].iloc[0]
        self.assertEqual(size_friedman["status"], "undefined_all_tied")
        self.assertTrue(pd.isna(size_friedman["p_value"]))
        self.assertTrue((tied_tests.loc[tied_tests.metric == "avg_tree_size", "p_holm"] == 1).all())

    def test_cache_duplicate_is_excluded_from_performance_statistics(self):
        summary, _, _, friedman, ranks, tests, _ = summarize(
            self.analysis_rows(), self.config
        )
        for metric in (
                "test_r2", "train_test_gap", "avg_tree_size",
                "common_jensen_gap", "independent_jensen_gap"):
            self.assertNotIn("VJM-GP+Cache", set(ranks.loc[
                ranks["metric"] == metric, "method"
            ]))
            row = friedman.loc[friedman["metric"] == metric].iloc[0]
            self.assertEqual(row["methods"], 9)
        self.assertIn("VJM-GP+Cache", set(ranks.loc[
            ranks["metric"] == "time_s", "method"
        ]))
        self.assertIn("VJM-GP+Cache", set(ranks.loc[
            ranks["metric"] == "peak_mb", "method"
        ]))
        vjm_family = tests[tests["family"] == "VJM-GP_vs_others"]
        self.assertNotIn("VJM-GP+Cache", set(vjm_family["comparator"]))
        self.assertEqual(len(vjm_family[vjm_family["metric"] == "test_r2"]), 9)
        cache_tests = tests[tests["family"] == "VJM-GP_vs_Cache"]
        self.assertEqual(set(cache_tests["metric"]), {"test_r2", "time_s", "peak_mb"})
        self.assertTrue((cache_tests["n_datasets"] == 8).all())
        self.assertTrue((cache_tests["n_runs"] == 40).all())
        self.assertEqual(len(summary), 88)

    def test_cache_resource_tests_use_dataset_medians(self):
        rows = self.analysis_rows()
        summary, _, _, _, _, tests, _ = summarize(rows, self.config)
        for metric in ("time_s", "peak_mb"):
            values = summary.loc[
                summary["method"].isin(("VJM-GP", "VJM-GP+Cache"))
            ].pivot(index="dataset", columns="method", values=metric + "_median")
            expected_p, expected_effect = signed_rank(
                values["VJM-GP+Cache"] - values["VJM-GP"]
            )
            actual = tests.loc[
                (tests["family"] == "VJM-GP_vs_Cache") & (tests["metric"] == metric)
            ].iloc[0]
            self.assertEqual(actual["n_datasets"], 8)
            self.assertEqual(actual["n_runs"], 40)
            self.assertAlmostEqual(actual["p_value"], expected_p)
            self.assertAlmostEqual(actual["rank_biserial"], expected_effect)

    def test_holm_matches_manual_step_down_adjustment(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]).tolist(), [0.03, 0.06, 0.06])

    def test_cache_time_reduction_and_speed_ratio_are_distinct(self):
        rows = _append_cache_metrics(self.analysis_rows())
        pair = rows[rows["method"].isin(["VJM-GP", "VJM-GP+Cache"])]
        wide = pair.pivot(index=["dataset", "seed"], columns="method", values="time_s")
        cached = rows[rows["method"] == "VJM-GP+Cache"].iloc[0]
        key = (cached["dataset"], cached["seed"])
        self.assertAlmostEqual(
            cached["cache_time_reduction_pct"],
            100 * (1 - wide.loc[key, "VJM-GP+Cache"] / wide.loc[key, "VJM-GP"]),
        )
        self.assertAlmostEqual(
            cached["cache_speed_ratio"],
            wide.loc[key, "VJM-GP"] / wide.loc[key, "VJM-GP+Cache"],
        )

    def test_report_includes_eleven_methods_and_required_limitations(self):
        rows = _append_cache_metrics(self.analysis_rows())
        summary, _, _, friedman, ranks, tests, _ = summarize(rows, self.config)
        report = render_report(rows, summary, friedman, ranks, tests, "abc1234")
        self.assertIn("`abc1234`", report)
        self.assertIn("| RidgeCV |", report)
        self.assertIn("| VJM-GP+Cache |", report)
        self.assertIn("## Sınırlılıklar", report)
        self.assertIn("Ablasyon olmadığı için", report)
        self.assertIn("Sekiz veri kümesiyle istatistiksel güç düşüktür", report)
        self.assertIn("## SHM-GP - VJM-GP Wilcoxon karşılaştırmaları", report)
        self.assertIn("Her ölçütün Holm ailesi", report)
        self.assertIn("| Ham p | Holm p |", report)
        self.assertIn("40 eşleşmiş koşunun süre ve bellek değerleri betimseldir", report)

    def test_scheduler_runs_synthetic_gp_and_reference_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(self.config)
            config["population_size"] = 4
            config["generations"] = 1
            config["elites"] = 1
            config["representation"] = dict(config["representation"], initial_max_depth=1)
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            data_dir = root / "data"
            data_dir.mkdir()
            rng = np.random.default_rng(42)
            X = rng.normal(size=(24, 2))
            y = X[:, 0] + X[:, 1]
            np.savez_compressed(data_dir / "547_no2.npz", X=X, y=y)
            jobs = [
                {"dataset": "547_no2", "seed": 0, "method": method,
                 "output": root / method, "config": config_path}
                for method in ("DepthLimit", "RidgeCV")
            ]
            outcome = run_batch(jobs, 2, data_dir, poll_seconds=0.05)
            for item in outcome["results"]:
                self.assertEqual(item["exit_code"], 0, Path(item["log"]).read_text())
                self.assertTrue((Path(item["output"]) / "summary.json").is_file())
            self.assertEqual(len(outcome["results"]), 2)


if __name__ == "__main__":
    unittest.main()
