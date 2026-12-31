import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from shm_gp.ridge import fit_individual, load_ridge_config
from shm_gp.pilot import run_pilot
from shm_gp.semantic import (
    SemanticCounters, epsilon_lexicase, load_mad_scope, load_semantic_config,
    prepare_for_selection, semantic_hoist, simplify_tree,
)
from shm_gp.trees import evaluate, load_tree_config, vary_pair

ROOT = Path(__file__).resolve().parents[1]


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.config = load_semantic_config(ROOT / "configs" / "experiment.yaml")
        self.trees = load_tree_config(ROOT / "configs" / "experiment.yaml")
        self.ridge = load_ridge_config(ROOT / "configs" / "experiment.yaml")
        self.x = np.array([[-2., 0.], [-1., 1.], [0., 0.], [1., 2.], [2., 1.]])
        self.y = self.x[:, 0] ** 2
        self.square = ("mul", ("x", 0), ("x", 0))

    def test_hand_calculated_hoist_and_duplicate_skip(self):
        first = ("aq", self.square, ("x", 1))
        second = ("add", self.square, ("negative", self.square))
        counters = SemanticCounters()
        result = semantic_hoist((first, second), self.x, self.y, self.config, counters)
        self.assertEqual(result, (self.square, ("negative", self.square)))
        self.assertGreater(counters.duplicate_skips, 0)
        self.assertEqual(counters.hoist_calls, 1)

    def test_short_and_empty_results_are_counted(self):
        counters = SemanticCounters()
        duplicate = (("x", 0), ("x", 0))
        result = semantic_hoist(duplicate, self.x, self.x[:, 0], self.config, counters)
        self.assertEqual(result, (("x", 0),))
        self.assertEqual(counters.underfilled, 1)
        self.assertEqual(counters.empty, 0)
        result = semantic_hoist(duplicate, self.x, np.ones(5), self.config, counters)
        self.assertEqual(result, duplicate)
        self.assertEqual(counters.empty, 1)
        self.assertEqual(counters.underfilled, 1)
        with self.assertRaises(ValueError):
            semantic_hoist(duplicate, self.x, np.ones(5),
                           replace(self.config, empty_policy="raise"), SemanticCounters())
        small = SemanticCounters()
        semantic_hoist((("x", 0),), self.x, self.x[:, 0], self.config, small,
                       expected_tree_count=10)
        self.assertEqual(small.underfilled, 1)

    def test_structural_and_semantic_duplicate_modes(self):
        x = ("x", 0)
        different_structure = ("add", x, ("const", 0.0))
        individual = (x, different_structure)
        structural = semantic_hoist(individual, self.x, self.x[:, 0],
                                    self.config, SemanticCounters())
        semantic = semantic_hoist(individual, self.x, self.x[:, 0],
                                  replace(self.config, hash_mode="semantic"),
                                  SemanticCounters())
        self.assertEqual(len(structural), 2)
        self.assertEqual(len(semantic), 1)

    def test_pruning_preserves_training_semantics_and_counts_strategies(self):
        x = ("x", 0)
        zero = ("sub", ("x", 1), ("x", 1))
        tree = ("add", x, zero)
        counters = SemanticCounters()
        result = simplify_tree(tree, self.x, self.config, counters)
        np.testing.assert_allclose(evaluate(result, self.x), evaluate(tree, self.x),
                                   atol=1e-8, rtol=0)
        self.assertEqual(result, x)
        self.assertGreater(counters.constant_prunes, 0)
        self.assertGreater(counters.equivalent_prunes, 0)
        self.assertEqual(simplify_tree(tree, self.x,
                                       replace(self.config, constant_prune=False,
                                               equivalent_prune=False),
                                       SemanticCounters()), tree)

    def test_pruning_checks_entire_tree_against_tolerance(self):
        tree = ("mul", ("const", 1000.0),
                ("add", ("x", 0), ("const", 5e-9)))
        result = simplify_tree(tree, self.x, self.config, SemanticCounters())
        self.assertEqual(result, tree)
        near = ("add", ("x", 0), ("const", 5e-9))
        pruned = simplify_tree(near, self.x, self.config, SemanticCounters())
        self.assertEqual(pruned, ("x", 0))
        np.testing.assert_allclose(evaluate(pruned, self.x), evaluate(near, self.x),
                                   rtol=0, atol=1e-8)

    def test_changed_individual_is_reevaluated_before_selection(self):
        original = (("aq", self.square, ("x", 1)),)
        counters = SemanticCounters()
        prepared = prepare_for_selection([original], self.x, self.y, self.ridge,
                                         self.trees, self.config, counters)[0]
        self.assertNotEqual(prepared.individual, original)
        self.assertEqual(counters.reevaluations, 1)
        expected = fit_individual(prepared.individual, self.x, self.y, self.ridge, self.trees)
        np.testing.assert_allclose(prepared.ridge.loocv_squared_errors,
                                   expected.ridge.loocv_squared_errors)

    def test_pruning_alone_triggers_reevaluation(self):
        zero = ("sub", ("x", 1), ("x", 1))
        original = (("add", ("x", 0), zero),)
        counters = SemanticCounters()
        prepared = prepare_for_selection([original], self.x, np.ones(len(self.x)), self.ridge,
                                         self.trees, self.config, counters)[0]
        self.assertEqual(prepared.individual, (("x", 0),))
        self.assertEqual(counters.empty, 1)
        self.assertEqual(counters.reevaluations, 1)

    def test_short_individuals_can_produce_offspring(self):
        first = (("x", 0),)
        second = (("x", 1), ("x", 0))
        a, b = vary_pair(first, second, np.random.default_rng(42), 2, self.trees)
        self.assertEqual((len(a), len(b)), (1, 2))

    def test_lexicase_uses_remaining_min_and_never_empties(self):
        class FixedRng:
            def permutation(self, count):
                return np.arange(count)

            def integers(self, high):
                return high - 1

        losses = np.array([[0., 5.], [1., 6.], [9., 0.]])
        self.assertEqual(load_mad_scope(ROOT / "configs" / "experiment.yaml"), "population")
        self.assertEqual(epsilon_lexicase(losses, FixedRng(), "population"), 1)
        self.assertEqual(epsilon_lexicase(losses, FixedRng(), "candidates"), 0)
        self.assertIn(epsilon_lexicase(np.zeros((3, 4)), FixedRng()), range(3))
        huge = np.array([[1e308, 1e308], [1e308, 1e308]])
        self.assertIn(epsilon_lexicase(huge, FixedRng()), range(2))
        with self.assertRaises(ValueError):
            epsilon_lexicase(np.array([[-1.], [1.]]), FixedRng())

    def test_lexicase_and_hoist_are_deterministic(self):
        losses = np.array([[0., 2.], [1., 0.], [2., 1.]])
        a, b = np.random.default_rng(18), np.random.default_rng(18)
        self.assertEqual([epsilon_lexicase(losses, a) for _ in range(20)],
                         [epsilon_lexicase(losses, b) for _ in range(20)])
        trees = (("aq", self.square, ("x", 1)), ("add", self.square, ("x", 1)))
        self.assertEqual(semantic_hoist(trees, self.x, self.y, self.config, SemanticCounters()),
                         semantic_hoist(trees, self.x, self.y, self.config, SemanticCounters()))

    def test_end_to_end_pilot_is_deterministic(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(24, 2))
        y = x[:, 0] ** 2 + x[:, 1]
        tree_config = replace(self.trees, initial_max_depth=2)
        args = (x, y, 4, 4, 1, 1, tree_config, self.ridge, self.config, "population")
        curves_a, summary_a = run_pilot(*args)
        curves_b, summary_b = run_pilot(*args)
        self.assertEqual(curves_a, curves_b)
        self.assertEqual(summary_a, summary_b)
        self.assertEqual(summary_a["counters"]["hoist_calls"], 8)


if __name__ == "__main__":
    unittest.main()
