"""Metric definitions."""
import numpy as np

from gp_core import depth, size


def structure(individual):
    sizes = [size(t) for t in individual]
    depths = [depth(t) for t in individual]
    return dict(total_nodes=sum(sizes), avg_tree_size=float(np.mean(sizes)),
                n_trees=len(individual), avg_depth=float(np.mean(depths)),
                max_depth=max(depths))


def bloat_index(s0, f0, sg, fg):
    # The denominator is floored even when average fitness deteriorates.
    improvement = (f0 - fg) / max(abs(f0), 1e-12)
    return ((sg - s0) / max(s0, 1e-12)) / max(improvement, 1e-6)
