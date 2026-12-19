"""Shared statistical procedures for frozen evaluations."""

import numpy as np


def clustered_indices(group_ids, *, reps=400, seed=2027):
    """Sample whole groups with replacement, reusing the sorted row index."""
    _, groups = np.unique(group_ids, return_inverse=True)
    order = np.argsort(groups, kind="stable")
    boundaries = np.cumsum(np.bincount(groups))[:-1]
    rows = np.split(order, boundaries)
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        sampled = rng.integers(len(rows), size=len(rows))
        yield np.concatenate([rows[index] for index in sampled])


def holm(p_values, alpha=0.05):
    """Return rejected hypotheses using Holm's step-down test."""
    rejected = set()
    for index, (name, p) in enumerate(
        sorted(p_values.items(), key=lambda item: item[1])
    ):
        if p > alpha / (len(p_values) - index):
            break
        rejected.add(name)
    return rejected
