"""Reference KI-R2 features from a table of time-indexed KB evidence."""

import numpy as np

LEVELS = ("root", "a1", "a3", "a4")


def evidence(table, version):
    return {
        column.split("@")[0]: table[column].to_numpy()
        for column in table.columns
        if column.endswith(f"@{version}")
    }


def case_features(table):
    return np.c_[
        np.log1p(table.A_b),
        np.log1p(table.Nd_b),
        np.log1p(table.Np_b),
        table.lror_b,
        table.A_b > 0,
    ].astype(np.float32)


def evidence_chain(snapshots, rule):
    newest = snapshots[-1]
    chain = [(newest[f"{level}_pos"], newest[f"{level}_tot"]) for level in LEVELS]
    if rule == "hybrid":
        labels = np.stack([snapshot["own"] for snapshot in snapshots], 1)
        return [
            *chain,
            (labels.sum(1), np.full(len(labels), len(snapshots), dtype=float)),
        ]
    if rule == "replace":
        return [*chain, (20.0 * newest["own"], np.full_like(newest["own"], 20.0))]
    if rule == "revise":
        chain = [
            (
                sum(s[f"{level}_pos"] for s in snapshots),
                sum(s[f"{level}_tot"] for s in snapshots),
            )
            for level in LEVELS
        ]
        own = (
            20.0 * sum(snapshot["own"] for snapshot in snapshots),
            np.full_like(newest["own"], 20.0 * len(snapshots)),
        )
        return [*chain, own]
    raise ValueError(f"unknown evidence rule {rule!r}")


def hierarchical_mean(chain, kappa=2.0):
    mean = np.full(len(chain[0][0]), 0.5)
    for positive, weight in chain:
        mean = np.where(
            weight > 0,
            (positive + kappa * mean) / np.maximum(weight + kappa, 1e-9),
            mean,
        )
    return mean


def knowledge_features(chain):
    full = np.clip(hierarchical_mean(chain), 1e-3, 1 - 1e-3)
    parent = np.clip(hierarchical_mean(chain[:-1]), 1e-3, 1 - 1e-3)
    own_pos, own_weight = chain[-1]
    a4_pos, a4_weight = chain[-2]
    a3_pos, a3_weight = chain[-3]
    full_logit = np.log(full / (1 - full))
    parent_logit = np.log(parent / (1 - parent))
    own_frequency = np.where(
        own_weight > 0, own_pos / np.maximum(own_weight, 1e-9), 0.0
    )
    parent_confidence = a4_weight / (a4_weight + 1.0)
    linear = np.c_[
        own_frequency,
        full_logit,
        parent_logit,
        parent_confidence,
        a4_pos / np.maximum(a4_weight, 1),
        a3_pos / np.maximum(a3_weight, 1),
    ]
    tokens = np.c_[
        full_logit, own_weight / (own_weight + 1.0), parent_confidence, parent_logit
    ]
    return linear, tokens
