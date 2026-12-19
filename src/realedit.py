"""Real-outcome knowledge editing (v0.7.0; confirmed in CONF-EDIT2, see README).

hybrid_own_evidence: the CONFIRMED edit rule ("hybrid"). The drug's OWN label is NAL-revised over the last K KB snapshots,
with one unit of evidence per snapshot: (sum of labels, K). Class-level evidence (ATC chain) should be taken from the NEWEST
snapshot only. Pooling class counts across snapshots (plain NAL revision) was anti-informative; replacing the own label
outright (delete + re-add) overshot.

edit_response_beta and recal_ll_gain: drift-invariant scores of whether a KB update moved predictions the right way on real
outcomes. Raw log-loss confounds edit quality with calibration drift between training and test windows."""

import numpy as np


def hybrid_own_evidence(labels):
    """labels: array (n, K) of 0/1 own labels over the last K snapshots (oldest first). Returns (w_pos, w_tot) for the own level."""
    L = np.asarray(labels, float)
    return L.sum(1), np.full(len(L), float(L.shape[1]))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logit_glm(X, y, groups, iters=50):
    """binomial GLM (IRLS) with cluster-robust (sandwich, CR1-style as in statsmodels) covariance."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ b))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    mu = 1 / (1 + np.exp(-X @ b))
    Hinv = np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))
    u, inv = np.unique(groups, return_inverse=True)
    S = np.zeros((len(u), X.shape[1]))
    np.add.at(S, inv, X * (y - mu)[:, None])
    G, n, k = len(u), len(y), X.shape[1]
    V = Hinv @ (S.T @ S) @ Hinv * (G / (G - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(V))


def edit_response_beta(y, p_stale, p_fresh, groups):
    """beta in  y ~ a + b*logit(p_stale) + beta*(logit(p_fresh) - logit(p_stale)), clustered by groups (e.g. drug).
    beta > 0: edits moved predictions the right way; beta ~ 1: edit size calibrated; beta < 1: overshoot. Returns (beta, lo95, hi95)."""
    Ls, Lf = _logit(p_stale), _logit(p_fresh)
    X = np.c_[np.ones(len(Ls)), Ls, Lf - Ls]
    b, se = _logit_glm(X, np.asarray(y, float), np.asarray(groups))
    return b[2], b[2] - 1.959964 * se[2], b[2] + 1.959964 * se[2]


def recal_ll_gain(y, p_stale, p_fresh, changed):
    """log-loss(stale) - log-loss(fresh) on changed pairs, after a common recalibration (intercept, slope)
    fitted on UNCHANGED pairs' stale logits."""
    y = np.asarray(y, float)
    ch = np.asarray(changed, bool)
    Ls, Lf = _logit(p_stale), _logit(p_fresh)
    X = np.c_[np.ones((~ch).sum()), Ls[~ch]]
    (a, b), _ = _logit_glm(X, y[~ch], np.arange((~ch).sum()))

    def ll(p):
        return -np.mean(y[ch] * np.log(p) + (1 - y[ch]) * np.log(1 - p))

    def cal(L):
        return np.clip(1 / (1 + np.exp(-(a + b * L[ch]))), 1e-6, 1 - 1e-6)

    return ll(cal(Ls)) - ll(cal(Lf))
