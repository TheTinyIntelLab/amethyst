"""Paired drug-cluster bootstrap for average precision."""

import numpy as np


class RankedAveragePrecision:
    """Reuse each score order and tie group for all drug resamples."""

    def __init__(self, actual, prediction, groups):
        order = np.argsort(-prediction, kind="stable")
        sorted_scores = -prediction[order]
        is_positive = actual[order] == 1
        positive_scores = sorted_scores[is_positive]
        self.starts = np.r_[0, np.flatnonzero(np.diff(positive_scores)) + 1]
        self.ends = (
            np.searchsorted(sorted_scores, positive_scores[self.starts], side="right")
            - 1
        )
        self.groups = groups[order]
        self.positive_groups = self.groups[is_positive]

    def score(self, drug_counts):
        weights = drug_counts[self.groups]
        weighted_depth = np.cumsum(weights, dtype=np.int32)[self.ends]
        positive_weight = np.add.reduceat(
            drug_counts[self.positive_groups], self.starts
        )
        true_positive = np.cumsum(positive_weight)
        nonzero = positive_weight > 0
        return (
            np.sum(
                positive_weight[nonzero]
                * (true_positive[nonzero] / weighted_depth[nonzero])
            )
            / true_positive[-1]
        )


def ap_bootstrap(actual, groups, predictions, comparisons, *, reps=400, seed=0):
    _, dense = np.unique(groups, return_inverse=True)
    group_count = dense.max() + 1
    ranks = {
        name: RankedAveragePrecision(actual, p, dense)
        for name, p in predictions.items()
    }
    rng = np.random.default_rng(seed)
    gains = {name: [] for name in comparisons}
    for _ in range(reps):
        selection = rng.integers(0, group_count, size=group_count)
        counts = np.bincount(selection, minlength=group_count).astype(np.int32)
        scores = {name: order.score(counts) for name, order in ranks.items()}
        for name, (new, old) in comparisons.items():
            gains[name].append(scores[new] - scores[old])
    return {
        name: {
            "mean": float(np.mean(values)),
            "ci": np.quantile(values, (0.025, 0.975)).tolist(),
            "p_one_sided": (1 + np.count_nonzero(np.asarray(values) <= 0)) / (reps + 1),
        }
        for name, values in gains.items()
    }
