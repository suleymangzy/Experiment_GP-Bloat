import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
from threadpoolctl import threadpool_limits

from shm_gp.benchmark import ROOT, atomic_write, fingerprint, peak_memory_bytes, run, tuples
from shm_gp.data import split_indices
from shm_gp.engine import METHODS, PopulationEvaluator
from shm_gp.methods import alpha_environmental_selection, approximate_subtrees
from shm_gp.pilot import run_pilot
from shm_gp.ridge import load_ridge_config, select_best_individual
from shm_gp.semantic import (LexicaseSelector, SemanticCounters, epsilon_lexicase,
                                load_mad_scope, load_semantic_config, semantic_hoist,
                                simplify_tree)
from shm_gp.trees import load_tree_config


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        config_path = ROOT / "configs" / "experiment.yaml"
        self.tree = load_tree_config(config_path)
        self.ridge = load_ridge_config(config_path)
        self.semantic = load_semantic_config(config_path)
        self.mad_scope = load_mad_scope(config_path)
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(24, 3))
        self.y = self.x[:, 0] + self.x[:, 1] ** 2
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def execute(self, output, method="SHM-GP", cache=0, stop=None, fingerprint="test"):
        return run(self.x, self.y, "synthetic", 4, 8, 3, 2, self.tree, self.ridge,
                   self.semantic, self.mad_scope, method, cache, Path(self.temp.name) / output,
                   fingerprint, {}, {}, stop_after_generation=stop, progress=False)

    def test_atomic_write_retries_transient_permission_errors(self):
        destination = Path(self.temp.name) / "checkpoint.json"
        destination.write_text("original", encoding="utf-8")
        real_replace = os.replace
        failures = [True, True]

        def replace(source, target):
            if failures:
                failures.pop()
                raise PermissionError("locked")
            return real_replace(source, target)

        with patch("shm_gp.benchmark.os.replace", side_effect=replace) as replace_mock, \
             patch("shm_gp.benchmark.time.sleep") as sleep, \
             self.assertLogs("shm_gp.benchmark", level="WARNING") as logs:
            atomic_write(destination, "updated")
        self.assertEqual(destination.read_text(encoding="utf-8"), "updated")
        self.assertEqual(replace_mock.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(0.5), call(1.0)])
        self.assertEqual(len(logs.output), 2)
        self.assertEqual(list(destination.parent.glob("checkpoint.json.*.tmp")), [])

    def test_atomic_write_preserves_old_and_temporary_files_on_exhaustion(self):
        destination = Path(self.temp.name) / "checkpoint.json"
        destination.write_text("original", encoding="utf-8")
        with patch("shm_gp.benchmark.os.replace", side_effect=PermissionError("locked")) as replace, \
             patch("shm_gp.benchmark.time.sleep") as sleep, \
             self.assertLogs("shm_gp.benchmark", level="WARNING") as logs:
            with self.assertRaises(PermissionError):
                atomic_write(destination, "new checkpoint")
        self.assertEqual(replace.call_count, 5)
        self.assertEqual(sleep.call_args_list, [call(0.5), call(1.0), call(2.0), call(4.0)])
        self.assertEqual(len(logs.output), 5)
        self.assertEqual(destination.read_text(encoding="utf-8"), "original")
        temporary = list(destination.parent.glob("checkpoint.json.*.tmp"))
        self.assertEqual(len(temporary), 1)
        self.assertEqual(temporary[0].read_text(encoding="utf-8"), "new checkpoint")

    def test_fingerprint_tracks_configuration_and_data(self):
        config = Path(self.temp.name) / "config.yaml"
        data = Path(self.temp.name) / "data.tsv"
        config.write_text("config", encoding="utf-8")
        data.write_text("data", encoding="utf-8")
        initial, versions = fingerprint(config, data, {"seed": 0})
        self.assertIn("pandas", versions)
        data.write_text("different", encoding="utf-8")
        changed, _ = fingerprint(config, data, {"seed": 0})
        self.assertNotEqual(initial, changed)

    def test_cached_matches_original_pilot_and_uncached(self):
        baseline_best = []

        def capture_best(models):
            best = select_best_individual(models)
            baseline_best.append(best)
            return best

        with threadpool_limits(limits=1):
            with patch("shm_gp.semantic.semantic_hoist",
                       side_effect=lambda *a, **k: semantic_hoist(*a, **k, use_cache=False)), \
                 patch("shm_gp.semantic.simplify_tree",
                       side_effect=lambda *a, **k: simplify_tree(*a, **k, use_cache=False)), \
                 patch("shm_gp.pilot.select_best_individual", side_effect=capture_best):
                expected_curves, expected = run_pilot(
                    self.x, self.y, 4, 8, 3, 2, self.tree, self.ridge, self.semantic, self.mad_scope
                )
            curves, summary = self.execute("cached", cache=64)
            plain_curves, plain = self.execute("plain")
        self.assertEqual(expected_curves, curves)
        self.assertEqual(plain_curves, curves)
        self.assertEqual(expected["counters"], summary["counters"])
        self.assertEqual(expected["split_sha256"], summary["split_sha256"])
        self.assertEqual(expected["test_r2"], summary["test_r2"])
        self.assertEqual(summary["label"], "pilot_not_thesis_replication")
        self.assertEqual(list(baseline_best[-1].ridge.loocv_squared_errors),
                         summary["best_loocv_squared_errors"])
        self.assertEqual(baseline_best[-1].individual, tuples(summary["best_individual"]))
        train, test = split_indices(len(self.y), 4)
        np.testing.assert_array_equal(np.clip(baseline_best[-1].predict(self.x[test]),
                                              self.y[train].min(), self.y[train].max()),
                                      summary["test_predictions"])
        for field in ("best_individual", "best_loocv_squared_errors", "test_predictions",
                      "train_r2", "test_r2", "counters"):
            self.assertEqual(summary[field], plain[field])

    def test_duplicate_cache_replays_counters_and_depthlimit_never_hoists(self):
        individual = (("x", 0),) * self.tree.trees_per_individual
        counter = SemanticCounters()
        evaluator = PopulationEvaluator(self.x, self.y, self.ridge, self.tree,
                                        self.semantic, "SHM-GP", 4)
        cached = evaluator.evaluate([individual, individual], counter)
        plain_counter = SemanticCounters()
        plain = PopulationEvaluator(self.x, self.y, self.ridge, self.tree, self.semantic,
                                    "SHM-GP").evaluate([individual, individual], plain_counter)
        self.assertEqual(evaluator.hits, 1)
        self.assertEqual(asdict(counter), asdict(plain_counter))
        for a, b in zip(cached, plain):
            self.assertEqual(a.individual, b.individual)
            np.testing.assert_array_equal(a.ridge.loocv_squared_errors, b.ridge.loocv_squared_errors)
        depth_counter = SemanticCounters()
        with patch("shm_gp.engine.prepare_for_selection", side_effect=AssertionError):
            models = PopulationEvaluator(self.x, self.y, self.ridge, self.tree, self.semantic,
                                         "DepthLimit", 4).evaluate([individual], depth_counter)
        self.assertEqual(models[0].individual, individual)
        self.assertEqual(asdict(depth_counter), asdict(SemanticCounters()))

    def test_lexicase_mad_cache_preserves_selection_and_rng(self):
        losses = np.random.default_rng(7).random((20, 13))
        for scope in ("population", "candidates"):
            old_rng, new_rng = np.random.default_rng(8), np.random.default_rng(8)
            selector = LexicaseSelector(losses, scope)
            old = [epsilon_lexicase(losses, old_rng, scope) for _ in range(100)]
            new = [selector.select(new_rng) for _ in range(100)]
            self.assertEqual(old, new)
            self.assertEqual(old_rng.bit_generator.state, new_rng.bit_generator.state)

    def test_checkpoint_resume_and_fingerprint(self):
        with threadpool_limits(limits=1):
            for method in METHODS:
                uninterrupted = self.execute(method + "_whole", method, cache=32)
                self.assertIsNone(self.execute(method + "_resumed", method, cache=32, stop=0))
                with self.assertRaisesRegex(ValueError, "Checkpoint"):
                    self.execute(method + "_resumed", method, cache=32, fingerprint="different")
                real_replace = os.replace
                failures = [True, True]

                def replace(source, target):
                    if failures:
                        failures.pop()
                        raise PermissionError("locked")
                    return real_replace(source, target)

                with patch("shm_gp.benchmark.os.replace", side_effect=replace), \
                     patch("shm_gp.benchmark.time.sleep"), \
                     self.assertLogs("shm_gp.benchmark", level="WARNING"):
                    resumed = self.execute(method + "_resumed", method, cache=32)
                self.assertEqual(uninterrupted[0], resumed[0])
                for field in ("best_individual", "best_loocv_squared_errors", "test_predictions",
                              "train_r2", "test_r2", "counters", "split_sha256"):
                    self.assertEqual(uninterrupted[1][field], resumed[1][field])
                again = self.execute(method + "_resumed", method, cache=32)
                self.assertEqual(resumed, again)
        self.assertGreater(peak_memory_bytes(), 0)

    def test_test_rows_cannot_change_training_or_evolution(self):
        x_changed, y_changed = self.x.copy(), self.y.copy()
        _, test = split_indices(len(self.y), 4)
        x_changed[test] += 7
        y_changed[test] += 5
        with threadpool_limits(limits=1):
            for method in METHODS:
                with self.subTest(method=method):
                    original = self.execute("leak-original-" + method, method, cache=32)
                    changed = run(
                        x_changed, y_changed, "synthetic", 4, 8, 3, 2, self.tree,
                        self.ridge, self.semantic, self.mad_scope, method, 32,
                        Path(self.temp.name) / ("leak-modified-" + method),
                        "changed-input", {}, {}, progress=False,
                    )
                    self.assertEqual(original[0], changed[0])
                    self.assertEqual(original[1]["best_individual"], changed[1]["best_individual"])
                    self.assertEqual(original[1]["train_r2"], changed[1]["train_r2"])

    def test_dsa_is_invoked_during_evolution(self):
        with patch("shm_gp.benchmark.approximate_subtrees",
                   wraps=approximate_subtrees) as approximation, threadpool_limits(limits=1):
            self.execute("dsa-active", "DSA", cache=32)
        self.assertEqual(approximation.call_count, 3)

    def test_alpha_environmental_selection_is_invoked(self):
        with patch("shm_gp.benchmark.alpha_environmental_selection",
                   wraps=alpha_environmental_selection) as selection, threadpool_limits(limits=1):
            self.execute("alpha-active", "alpha-MOGP", cache=32)
        self.assertEqual(selection.call_count, 3)


if __name__ == "__main__":
    unittest.main()
