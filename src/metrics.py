"""Metrics with the locked semantics (locked/t35u/metrics.py, common.py). numpy only.

hits@K   = mean(pos > sort(neg)[-K])            strict ">" against the K-th largest negative
AUROC    = mean_i [P(neg < pos_i) + 0.5 P(neg == pos_i)]   ties count 0.5 (exact Mann-Whitney identity)
rank     = 1 + #(neg > pos) + 0.5 #(neg == pos)  per query (MRR = mean 1/rank)
"""

import numpy as np


def hits_vec(pos, neg, k):
    return (np.asarray(pos) > np.sort(np.asarray(neg))[-k]).astype(float)


def hits_at_k(pos, neg, k=20):
    return float(hits_vec(pos, neg, k).mean())


def auroc_vec(pos, neg):
    s = np.sort(np.asarray(neg))
    pos = np.asarray(pos)
    lo = np.searchsorted(s, pos, "left")
    hi = np.searchsorted(s, pos, "right")
    return (lo + 0.5 * (hi - lo)) / len(s)


def auroc(pos, neg):
    return float(auroc_vec(pos, neg).mean())


def rank_ties(pos, negs):
    pos = np.asarray(pos)[:, None]
    negs = np.asarray(negs)
    return 1 + (negs > pos).sum(1) + 0.5 * (negs == pos).sum(1)


def mrr(pos, negs):
    return float((1.0 / rank_ties(pos, negs)).mean())


def paired_bootstrap(a, b, n=1000, seed=0):
    """Paired bootstrap of mean(a) - mean(b): (diff, [lo, hi], one-sided p(diff <= 0)). As locked/t35u/metrics.py."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    m = len(d)
    boot = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return float(d.mean()), [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], float((boot <= 0).mean())
