import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gpfc.methods.size_control import (alpha_environmental_selection, approximate_subtrees,
                            double_tournament, prune_and_plant, statistics_tournament,
                            tarpeian_filter)
from gpfc.core.evolution import next_population
from gpfc.core.trees import load_tree_config, size


def model(tree, errors):
    errors = np.asarray(errors, dtype=float)
    return SimpleNamespace(
        individual=(tree,),
        ridge=SimpleNamespace(mean_loocv_mse=float(errors.mean()),
                              loocv_squared_errors=errors),
    )


class SequenceRng:
    def __init__(self, integers, draws=()):
        self.values = iter(integers)
        self.draws = iter(draws)

    def integers(self, high, size=None):
        if size is not None:
            return np.array([next(self.values) for _ in range(size)])
        return next(self.values)

    def random(self):
        return next(self.draws)


class MethodTests(unittest.TestCase):
    def test_parent_selection_routes_dts_and_ts_s(self):
        individual = ("add", ("mul", ("x", 0), ("x", 1)), ("x", 0))
        models = [model(individual, [1.0, 2.0]) for _ in range(4)]
        config = load_tree_config(Path(__file__).resolve().parents[2]
                                  / "configs" / "main.yaml")
        for method, name in (("DTS", "double_tournament"),
                             ("TS-S", "statistics_tournament")):
            with self.subTest(method=method), \
                 patch("gpfc.core.evolution." + name, return_value=0) as select, \
                 patch("gpfc.core.evolution.vary_pair", side_effect=lambda a, b, *args: (a, b)):
                next_population(models, 4, 2, np.random.default_rng(4), 2,
                                config, "population", method)
                self.assertEqual(select.call_count, 2)

    def test_pap_is_applied_in_offspring_generation(self):
        tree = ("add", ("mul", ("x", 0), ("x", 1)), ("x", 0))
        models = [model(tree, [1.0, 2.0]) for _ in range(4)]
        config = load_tree_config(Path(__file__).resolve().parents[2]
                                  / "configs" / "main.yaml")
        with patch("gpfc.core.evolution.LexicaseSelector") as selector, \
             patch("gpfc.core.evolution.vary_pair", side_effect=lambda a, b, *args: (a, b)):
            selector.return_value.select.return_value = 0
            result = next_population(models, 4, 2, SequenceRng([0, 0, 0, 0], [0.0]),
                                     2, config, "population", "PAP")
        self.assertNotEqual(result[2], models[0].individual)
        self.assertNotEqual(result[3], models[0].individual)

    def test_tarpeian_filter_is_used_during_offspring_generation(self):
        individual = ("add", ("x", 0), ("x", 1))
        models = [model(individual, [1.0, 2.0]) for _ in range(4)]
        config = load_tree_config(Path(__file__).resolve().parents[2]
                                  / "configs" / "main.yaml")
        with patch("gpfc.core.evolution.tarpeian_filter", wraps=tarpeian_filter) as filtered, \
             patch("gpfc.core.evolution.vary_pair", side_effect=lambda a, b, *args: (a, b)):
            result = next_population(models, 4, 2, np.random.default_rng(4), 2,
                                     config, "population", "Tarpeian")
        self.assertEqual(len(result), 4)
        filtered.assert_called_once()

    def test_alpha_adapts_when_front_favors_smaller_trees(self):
        small = model(("x", 0), [1.0] * 20)
        large = model(("add", ("x", 0), ("x", 1)), [2.0] * 20)
        state = {"alpha": 0.0, "min_size": None, "max_size": None}
        _, updated = alpha_environmental_selection([small, large], [], state, 0)
        self.assertGreater(updated["alpha"], 0)

    def test_dsa_replaces_larger_tree_with_scaled_smaller_subtree(self):
        config = load_tree_config(Path(__file__).resolve().parents[2]
                                  / "configs" / "main.yaml")
        large = ("mul", ("add", ("x", 0), ("x", 0)), ("x", 0))
        offspring = [(large,), (("x", 0),)]
        x = np.array([[-2.0], [1.0], [2.0]])
        with patch("gpfc.methods.size_control.random_tree", return_value=("x", 0)):
            changed, count = approximate_subtrees(offspring, x, SequenceRng([0]), config)
        self.assertEqual(count, 1)
        self.assertLess(size(changed[0][0]), size(large))
        self.assertEqual(offspring[0][0], large)
        self.assertEqual(changed[1], offspring[1])

    def test_dsa_preserves_tree_when_replacement_semantics_are_zero(self):
        config = load_tree_config(Path(__file__).resolve().parents[2]
                                  / "configs" / "main.yaml")
        large = ("mul", ("add", ("x", 0), ("x", 0)), ("x", 0))
        offspring = [(large,), (("x", 0),)]
        with patch("gpfc.methods.size_control.random_tree", return_value=("x", 0)), \
             self.assertLogs("gpfc.methods.size_control", level="WARNING"):
            result, count = approximate_subtrees(offspring, np.zeros((3, 1)),
                                                 SequenceRng([0]), config)
        self.assertEqual(result, offspring)
        self.assertEqual(count, 0)

    def test_alpha_dominance_changes_environmental_selection(self):
        small = model(("x", 0), [1.0] * 20)
        large = model(("add", ("x", 0), ("x", 1)), [0.5] * 20)
        state = {"alpha": 0.0, "min_size": None, "max_size": None}
        selected, next_state = alpha_environmental_selection([small], [large], state, 0)
        self.assertIs(selected[0], small)
        selected, _ = alpha_environmental_selection(
            [small], [large], dict(state, alpha=3.0), 0
        )
        self.assertIs(selected[0], large)
        self.assertEqual(next_state["alpha"], 0.0)

    def test_pap_plants_subtree_and_replaces_it_with_terminal(self):
        individual = (("add", ("mul", ("x", 0), ("x", 1)), ("x", 2)),)
        pruned, planted = prune_and_plant([individual], SequenceRng([0, 0]), 3)
        self.assertEqual(pruned, (("add", ("x", 0), ("x", 2)),))
        self.assertEqual(planted, (("mul", ("x", 0), ("x", 1)),))

    def test_tarpeian_discards_only_sampled_above_average_offspring(self):
        small = (("x", 0),)
        large = (("add", ("x", 0), ("x", 1)),)
        rng = SequenceRng([], [0.29, 0.31])
        self.assertEqual(tarpeian_filter([small, small, large, large], rng),
                         [small, small, large])

    def test_double_tournament_favors_smaller_fitness_winners(self):
        small = model(("x", 0), [2.0] * 20)
        large = model(("add", ("x", 0), ("x", 1)), [1.0] * 20)
        candidates = [small, large]
        rng = SequenceRng([0] * 7 + [1] * 7, [0.69])
        self.assertEqual(double_tournament(candidates, rng), 0)
        rng = SequenceRng([0] * 7 + [1] * 7, [0.71])
        self.assertEqual(double_tournament(candidates, rng), 1)

    def test_statistics_tournament_uses_size_when_not_significant(self):
        large = model(("add", ("x", 0), ("x", 1)), [1.0, 2.0, 3.0, 4.0])
        small = model(("x", 0), [1.1, 2.1, 3.1, 4.1])
        self.assertEqual(statistics_tournament([large, small], SequenceRng([0, 1]), 1), 1)

    def test_statistics_tournament_uses_fitness_when_significant(self):
        large = model(("add", ("x", 0), ("x", 1)), [1.0] * 20)
        small = model(("x", 0), [2.0] * 20)
        self.assertEqual(statistics_tournament([small, large], SequenceRng([0, 1]), 1), 1)


if __name__ == "__main__":
    unittest.main()
