"""`SignalModel`: the Amethyst-Signal reader (CONF-SIGNAL-GBM, spec §1.2). Needs scikit-learn.

What is here: the direct-evidence gate and the locked HistGradientBoosting reader with the exact
CONF-SIGNAL-GBM hyperparameters (locked script audit_t38u/asof_fit.py line 7).

The as-of FAERS features (v08gate_all, t38u audit) are built separately, by `scripts/build_faers_asof.py`; callers supply
the feature matrix. On that build the C-series acceptance rows (spec §4.3) pass within ±0.005 of the locked as-of values.
"""

import numpy as np

GBM_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0,
              "early_stopping": False, "random_state": 0}


def gate_features(analogy_features, baseline_counts):
    """Direct-evidence gate: gate = 1 / (1 + A_b); G = [analogy_features * gate, log1p(A_b)]. A_b = baseline-window report
    count for each (drug, PT) row. The gate lets a direct count override analogy evidence when one exists."""
    X = np.asarray(analogy_features, dtype=np.float64)
    a = np.asarray(baseline_counts, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or len(X) != len(a):
        raise ValueError("analogy_features must be (n, d) and baseline_counts (n,)")
    gate = 1.0 / (1.0 + a)
    return np.c_[X * gate[:, None], np.log1p(a)]


class SignalModel:
    """HistGradientBoosting reader over gated evidence features (FAERS future-signal prediction).

        model = SignalModel().fit(X_train, y_train)      # X from gate_features(...)
        p = model.predict_proba(X_test)

    `params` counts the fitted tree nodes (the reader is not 0-parameter); `memory_bytes()` sizes the tree arrays.
    """

    preset = "amethyst-signal"

    def __init__(self):
        self.model = None

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.model = HistGradientBoostingClassifier(**GBM_PARAMS).fit(np.asarray(X), np.asarray(y).astype(int))
        return self

    def predict_proba(self, X):
        if self.model is None:
            raise RuntimeError("call fit() first")
        return self.model.predict_proba(np.asarray(X))[:, 1]

    def _predictors(self):
        return [tree for stage in self.model._predictors for tree in stage]

    @property
    def params(self):
        return 0 if self.model is None else int(sum(len(tree.nodes) for tree in self._predictors()))

    def memory_bytes(self):
        if self.model is None:
            return {"total": 0}
        trees = sum(tree.nodes.nbytes for tree in self._predictors())
        bins = sum(np.asarray(t).nbytes for t in self.model._bin_mapper.bin_thresholds_)
        return {"trees": int(trees), "bin_thresholds": int(bins), "total": int(trees + bins)}
