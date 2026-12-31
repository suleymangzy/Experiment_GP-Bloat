import os
import tempfile
import unittest
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
from threadpoolctl import threadpool_limits

from gpfc.experiment.run_single import ROOT, atomic_write, fingerprint, peak_memory_bytes, run, tuples
from gpfc.core.data import split_indices
from gpfc.core.evolution import STANDARD_METHODS, PopulationEvaluator
from gpfc.methods.size_control import alpha_environmental_selection, approximate_subtrees
from gpfc.experiment.pilot import run_pilot
from gpfc.core.ridge import load_ridge_config, select_best_individual
from gpfc.core.selection import (LexicaseSelector, SemanticCounters, epsilon_lexicase,
                                load_mad_scope, load_semantic_config, semantic_hoist,
                                simplify_tree)
from gpfc.core.trees import load_tree_config


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        config_path = ROOT / "configs" / "main.yaml"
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

        with patch("gpfc.experiment.run_single.os.replace", side_effect=replace) as replace_mock, \
             patch("gpfc.experiment.run_single.time.sleep") as sleep, \
             self.assertLogs("gpfc.experiment.run_single", level="WARNING") as logs:
            atomic_write(destination, "updated")
        self.assertEqual(destination.read_text(encoding="utf-8"), "updated")
        self.assertEqual(replace_mock.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(0.5), call(1.0)])
        self.assertEqual(len(logs.output), 2)
        self.assertEqual(list(destination.parent.glob("checkpoint.json.*.tmp")), [])

    def test_atomic_write_preserves_old_and_temporary_files_on_exhaustion(self):
        destination = Path(self.temp.name) / "checkpoint.json"
        destination.write_text("original", encoding="utf-8")
        with patch("gpfc.experiment.run_single.os.replace", side_effect=PermissionError("locked")) as replace, \
             patch("gpfc.experiment.run_single.time.sleep") as sleep, \
             self.assertLogs("gpfc.experiment.run_single", level="WARNING") as logs:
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
            with patch("gpfc.core.selection.semantic_hoist",
                       side_effect=lambda *a, **k: semantic_hoist(*a, **k, use_cache=False)), \
                 patch("gpfc.core.selection.simplify_tree",
                       side_effect=lambda *a, **k: simplify_tree(*a, **k, use_cache=False)), \
                 patch("gpfc.experiment.pilot.select_best_individual", side_effect=capture_best):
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
        with patch("gpfc.core.evolution.prepare_for_selection", side_effect=AssertionError):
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
            for method in STANDARD_METHODS:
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

                with patch("gpfc.experiment.run_single.os.replace", side_effect=replace), \
                     patch("gpfc.experiment.run_single.time.sleep"), \
                     self.assertLogs("gpfc.experiment.run_single", level="WARNING"):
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
            for method in STANDARD_METHODS:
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

    def assert_tree_equal(self, actual, expected):
        if isinstance(expected, list):
            self.assertIsInstance(actual, list)
            self.assertEqual(len(actual), len(expected))
            if len(expected) == 2 and expected[0] == "const":
                self.assertEqual(actual[0], "const")
                self.assertIsInstance(actual[1], (int, float))
                self.assertLessEqual(abs(actual[1] - expected[1]), 1e-12)
            else:
                for actual_child, expected_child in zip(actual, expected):
                    self.assert_tree_equal(actual_child, expected_child)
        else:
            self.assertEqual(actual, expected)

    def test_tree_comparison_tolerates_only_constant_roundoff(self):
        expected = ["add", ["const", 0.5], ["x", 0]]
        self.assert_tree_equal(["add", ["const", 0.5 + 5e-13], ["x", 0]], expected)
        for actual in (
            ["add", ["const", 0.5 + 2e-12], ["x", 0]],
            ["sub", ["const", 0.5], ["x", 0]],
            ["add", ["const", 0.5], ["x", 1]],
            ["add", ["const", 0.5]],
        ):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                self.assert_tree_equal(actual, expected)

    def test_existing_methods_keep_pre_vjm_rng_and_results(self):
        expected_dsa_tree = [
            ["mul", ["x", 0], ["x", 1]],
            ["sub", ["negative", ["const", 0.32542107320335145]],
             ["add", ["max", ["mul", ["max", ["mul", ["x", 0], ["x", 2]], ["x", 1]],
                              ["sub", ["negative", ["x", 2]], ["x", 2]]],
                      ["add", ["sub", ["sub", ["x", 1], ["x", 2]], ["x", 0]],
                       ["min", ["x", 2], ["mul", ["const", 0.6054927413602503],
                        ["aq", ["aq", ["x", 2], ["x", 0]], ["mul", ["x", 2], ["x", 2]]]]]]],
              ["x", 2]]],
            ["sub", ["cos", ["aq",
             ["min", ["sub", ["cos", ["x", 2]], ["sqrt", ["x", 0]]],
              ["min", ["max", ["x", 2], ["x", 2]], ["min", ["x", 0], ["x", 0]]]],
             ["aq", ["negative", ["min", ["x", 1], ["x", 2]]],
              ["negative", ["sub", ["x", 2], ["x", 0]]]]]],
             ["max", ["add", ["negative", ["max", ["sub", ["x", 2], ["x", 2]],
                                                      ["sub", ["x", 0], ["x", 0]]]],
                      ["min", ["sub", ["mul", ["x", 0], ["x", 1]], ["add", ["x", 0], ["x", 1]]],
                       ["min", ["sqrt", ["x", 0]], ["cos", ["x", 1]]]]],
              ["aq", ["max", ["max", ["aq", ["x", 1], ["x", 2]], ["mul", ["x", 1], ["x", 2]]],
                      ["negative", ["cos", ["x", 2]]]], ["cos", ["negative", ["cos", ["x", 2]]]]]]],
            ["x", 0],
            ["aq", ["mul", ["const", 0.4484164907668193], ["mul", ["x", 0], ["x", 0]]],
             ["min", ["aq", ["x", 0], ["x", 0]], ["x", 2]]],
            ["mul", ["mul", ["sqrt", ["negative", ["x", 2]]],
                     ["sin", ["add", ["sqrt", ["mul", ["const", -0.0350492270391875], ["x", 0]]],
                              ["x", 0]]]],
             ["cos", ["mul", ["const", 0.7415826613547377], ["x", 2]]]],
            ["x", 2],
            ["aq", ["negative", ["x", 2]], ["mul", ["min", ["x", 1], ["x", 0]],
                                               ["min", ["x", 2], ["x", 0]]]],
            ["x", 0],
            ["mul", ["aq", ["x", 2], ["x", 2]], ["mul", ["x", 1], ["x", 2]]],
        ]
        expected = {
            "SHM-GP": (0.9968084928248199, 3.3, "16281725ef7f39c5ddc7db61f055a436c3b4c73eb0d94bb8c15cf1670b9f17cc"),
            "DepthLimit": (0.4688214108716735, 16.6, "adf767a5bee80add404947653640d08642bd0300df1e00ac71354c2b5c361fa9"),
            "DTS": (0.9485289621619535, 15.7, "dc21c3d36a17ae1248e0f5d79580eb5da2e46e3388fa6b51512c7eee36929380"),
            "Tarpeian": (0.9717057210539664, 16.5, "329db2864bcc5dc6b5104450735801431dc25314e75b14e9eb5174829b3e9a81"),
            "PAP": (0.9798344454971196, 14.4, "071f20a86b9f8b060a2cbd950cb7355a321df87c25423fd07e54d6339b4000f8"),
            "alpha-MOGP": (0.9066518949633233, 14.6, "a55bedd7d32ad614926116a05d2208376092d25a398ef9b0caff996ed9faf88d"),
            "TS-S": (-0.35839995232857436, 5.0, "c3292d85439e848ce6dc58c8b3cdf678dd8e1dfd4b3eda5ee5ec6471172be620"),
            "DSA": (0.10735782525601645, 14.7, None),
        }
        with threadpool_limits(limits=1):
            for method in STANDARD_METHODS:
                with self.subTest(method=method):
                    _, summary = self.execute("legacy-" + method, method, cache=64)
                    score, mean_size, tree_hash = expected[method]
                    self.assertTrue(np.isclose(summary["test_r2"], score, atol=1e-12, rtol=0))
                    self.assertTrue(np.isclose(
                        summary["mean_tree_size"], mean_size, atol=1e-12, rtol=0
                    ))
                    if method == "DSA":
                        self.assert_tree_equal(summary["best_individual"], expected_dsa_tree)
                    else:
                        actual_hash = hashlib.sha256(json.dumps(
                            summary["best_individual"], separators=(",", ":")
                        ).encode()).hexdigest()
                        self.assertEqual(actual_hash, tree_hash)

    def test_dsa_is_invoked_during_evolution(self):
        with patch("gpfc.experiment.run_single.approximate_subtrees",
                   wraps=approximate_subtrees) as approximation, threadpool_limits(limits=1):
            self.execute("dsa-active", "DSA", cache=32)
        self.assertEqual(approximation.call_count, 3)

    def test_alpha_environmental_selection_is_invoked(self):
        with patch("gpfc.experiment.run_single.alpha_environmental_selection",
                   wraps=alpha_environmental_selection) as selection, threadpool_limits(limits=1):
            self.execute("alpha-active", "alpha-MOGP", cache=32)
        self.assertEqual(selection.call_count, 3)


if __name__ == "__main__":
    unittest.main()
