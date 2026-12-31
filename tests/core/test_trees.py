import unittest
from dataclasses import replace as change_config
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gpfc.core.trees import (
    TreeConfig, crossover_once, depth, enforce_depth, evaluate, initialize_population,
    load_tree_config, mutate_once, paths, random_tree, replace, size, subtree, vary_pair,
)

ROOT = Path(__file__).resolve().parents[2]


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_tree_config(ROOT / "configs" / "main.yaml")
        self.x = np.array([[-4., 3.], [0., -2.], [9., 0.]])

    def test_all_operators_and_constants(self):
        x, y = ("x", 0), ("x", 1)
        examples = [
            (("add", x, y), [-1., -2., 9.]),
            (("sub", x, y), [-7., 2., 9.]),
            (("mul", x, y), [-12., 0., 0.]),
            (("aq", x, y), [-4 / np.sqrt(10), 0., 9.]),
            (("sin", y), np.sin(self.x[:, 1])),
            (("cos", y), np.cos(self.x[:, 1])),
            (("sqrt", x), [2., 0., 3.]),
            (("max", x, y), [3., 0., 9.]),
            (("min", x, y), [-4., -2., 0.]),
            (("negative", x), [4., 0., -9.]),
            (("const", 2.5), [2.5, 2.5, 2.5]),
        ]
        for tree, expected in examples:
            with self.subTest(tree=tree):
                np.testing.assert_allclose(evaluate(tree, self.x), expected)

    def test_sqrt_modes_and_invalid_values(self):
        tree = ("sqrt", ("x", 0))
        np.testing.assert_array_equal(evaluate(tree, self.x, "clip_zero"), [0., 0., 3.])
        with self.assertRaises(FloatingPointError):
            evaluate(tree, self.x, "strict")
        with self.assertRaises(ValueError):
            evaluate(("x", 2), self.x)
        with self.assertRaises(FloatingPointError):
            evaluate(("mul", ("const", 1e308), ("const", 1e308)), self.x)

    def test_paths_replacement_size_and_zero_based_depth(self):
        tree = ("add", ("x", 0), ("sin", ("x", 1)))
        self.assertEqual(list(paths(tree)), [(), (1,), (2,), (2, 1)])
        self.assertEqual(subtree(tree, (2, 1)), ("x", 1))
        self.assertEqual(size(tree), 4)
        self.assertEqual(depth(("x", 0)), 0)
        self.assertEqual(depth(tree), 2)
        self.assertEqual(replace(tree, (2, 1), ("x", 0)),
                         ("add", ("x", 0), ("sin", ("x", 0))))
        self.assertEqual(replace(tree, (), ("x", 1)), ("x", 1))

    def test_initial_population_shape_depth_and_determinism(self):
        first = initialize_population(np.random.default_rng(42), 25, 4, self.config)
        second = initialize_population(np.random.default_rng(42), 25, 4, self.config)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 25)
        self.assertTrue(all(len(ind) == 10 for ind in first))
        heights = [depth(tree) for individual in first for tree in individual]
        self.assertEqual(set(heights), set(range(7)))
        self.assertTrue(all(h <= 6 for h in heights))

    def test_full_and_grow_respect_minimum_and_maximum(self):
        rng = np.random.default_rng(2)
        for mode in ("full", "grow"):
            for _ in range(50):
                tree = random_tree(rng, 3, 2, 4, mode)
                self.assertGreaterEqual(depth(tree), 2)
                self.assertLessEqual(depth(tree), 4)
                if mode == "full":
                    leaves = [p for p in paths(tree) if subtree(tree, p)[0] == "x"]
                    self.assertTrue(all(len(p) == depth(tree) for p in leaves))

    def test_config_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            change_config(self.config, initial_max_depth=11)
        with self.assertRaises(ValueError):
            change_config(self.config, mutation_probability=1.1)
        with self.assertRaises(ValueError):
            change_config(self.config, depth_limit_policy="ignore")

    def test_crossover_and_mutation_do_not_modify_parents(self):
        rng = np.random.default_rng(17)
        parents = initialize_population(rng, 2, 3, self.config)
        saved = tuple(parents)
        a, b = vary_pair(*parents, rng, 3, self.config)
        self.assertEqual(tuple(parents), saved)
        self.assertEqual((len(a), len(b)), (10, 10))
        self.assertTrue(all(depth(tree) <= 10 for tree in a + b))
        self.assertEqual(vary_pair(*saved, np.random.default_rng(99), 3, self.config),
                         vary_pair(*saved, np.random.default_rng(99), 3, self.config))

    def test_depth_limit_policies(self):
        config = change_config(self.config, max_depth=6)
        parent = (("x", 0),)
        deep = ("x", 0)
        for _ in range(7):
            deep = ("sin", deep)
        self.assertEqual(enforce_depth((deep,), parent, config), parent)
        with self.assertRaises(ValueError):
            enforce_depth((deep,), parent, change_config(config, depth_limit_policy="raise"))

    def test_per_round_counts_and_pair_probability_mode(self):
        config = change_config(self.config, crossover_probability=1, mutation_probability=1)
        a = (("x", 0),) * 10
        b = (("x", 1),) * 10
        for mode in ("per_round", "per_pair"):
            with self.subTest(mode=mode), \
                 patch("gpfc.core.trees.crossover_once", side_effect=lambda a, b, rng, include_root: (a, b)) as cross, \
                 patch("gpfc.core.trees.mutate_once", side_effect=lambda ind, rng, n, config: ind) as mutate:
                vary_pair(a, b, np.random.default_rng(5), 2,
                          change_config(config, probability_application=mode))
                self.assertEqual(cross.call_count, 10)
                self.assertEqual(mutate.call_count, 20)
        config = change_config(config, crossover_probability=0, mutation_probability=0)
        with patch("gpfc.core.trees.crossover_once") as cross, \
             patch("gpfc.core.trees.mutate_once") as mutate:
            self.assertEqual(vary_pair(a, b, np.random.default_rng(5), 2, config), (a, b))
            cross.assert_not_called()
            mutate.assert_not_called()

    def test_probabilities_are_drawn_independently_per_round(self):
        config = self.config
        a = (("x", 0),) * 10
        b = (("x", 1),) * 10
        class Draws:
            def __init__(self):
                self.values = iter([0.0, 0.95] * 5 + [0.0, 0.2] * 10)
                self.count = 0

            def random(self):
                self.count += 1
                return next(self.values)

        rng = Draws()
        with patch("gpfc.core.trees.crossover_once", side_effect=lambda a, b, rng, include_root: (a, b)) as cross, \
             patch("gpfc.core.trees.mutate_once", side_effect=lambda ind, rng, n, config: ind) as mutate:
            vary_pair(a, b, rng, 2, config)
            self.assertEqual((rng.count, cross.call_count, mutate.call_count), (30, 5, 10))

    def test_overdepth_child_is_replaced_by_its_parent(self):
        config = change_config(self.config, crossover_probability=1, mutation_probability=0)
        a, b = (("x", 0),) * 10, (("x", 1),) * 10
        deep = ("x", 0)
        for _ in range(11):
            deep = ("sin", deep)
        with patch("gpfc.core.trees.crossover_once", return_value=((deep,) + a[1:], b)):
            self.assertEqual(vary_pair(a, b, np.random.default_rng(1), 2, config), (a, b))

    def test_root_only_crossover_and_mutation(self):
        a, b = (("x", 0),), (("x", 1),)
        self.assertEqual(crossover_once(a, b, np.random.default_rng(0)), (a, b))
        self.assertEqual(crossover_once(a, b, np.random.default_rng(0), include_root=True), (b, a))
        mutated = mutate_once(a, np.random.default_rng(0), 2, self.config)
        self.assertEqual(len(mutated), 1)


if __name__ == "__main__":
    unittest.main()
