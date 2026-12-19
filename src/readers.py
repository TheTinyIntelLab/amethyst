"""Small linear readers for compiled evidence."""

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_reader(features, labels, *, classification):
    estimator = (
        LogisticRegression(max_iter=3000) if classification else Ridge(alpha=1.0)
    )
    return make_pipeline(StandardScaler(), estimator).fit(features, labels)


def predict_reader(model, features, *, classification):
    return (
        model.predict_proba(features)[:, 1]
        if classification
        else model.predict(features)
    )
