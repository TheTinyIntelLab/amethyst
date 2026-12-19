"""Historical CONF-EDIT2 replay for the editable-KB model."""

import sys
from time import process_time_ns

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from amethyst.evaluation import clustered_indices, holm
from amethyst.ki_reader import fit_ensemble, predict_ensemble
from amethyst.readers import fit_reader, predict_reader
from amethyst.tasks.faers_features import (
    case_features,
    evidence,
    evidence_chain,
    knowledge_features,
)

STALE = ("20231113", "20240312")
FRESH = (*STALE, "20240925")


def outcome_response(actual, stale_prob, fresh_prob, groups, changed):
    stale_prob_clip = np.clip(stale_prob, 1e-6, 1 - 1e-6)
    fresh_prob_clip = np.clip(fresh_prob, 1e-6, 1 - 1e-6)
    stale = np.log(stale_prob_clip / (1 - stale_prob_clip))
    fresh = np.log(fresh_prob_clip / (1 - fresh_prob_clip))
    design = sm.add_constant(np.c_[stale, fresh - stale])
    fit = sm.GLM(actual, design, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    beta = float(fit.params[2])
    p_value = float(fit.pvalues[2] / 2 if beta > 0 else 1 - fit.pvalues[2] / 2)
    calibration = sm.GLM(
        actual[~changed],
        sm.add_constant(stale[~changed]),
        family=sm.families.Binomial(),
    ).fit()
    a, b = calibration.params
    recal_stale = np.clip(expit(a + b * stale[changed]), 1e-6, 1 - 1e-6)
    recal_fresh = np.clip(expit(a + b * fresh[changed]), 1e-6, 1 - 1e-6)
    changed_y = actual[changed]
    gains = changed_y * (np.log(recal_fresh) - np.log(recal_stale)) + (
        1 - changed_y
    ) * (np.log1p(-recal_fresh) - np.log1p(-recal_stale))
    bootstrap = [
        float(gains[rows].mean())
        for rows in clustered_indices(groups[changed], seed=2026)
    ]
    return {
        "beta": beta,
        "ci": fit.conf_int()[2].tolist(),
        "p_one_sided": p_value,
        "stale_auprc": float(average_precision_score(actual, stale_prob)),
        "fresh_auprc": float(average_precision_score(actual, fresh_prob)),
        "stale_auroc": float(roc_auc_score(actual, stale_prob)),
        "fresh_auroc": float(roc_auc_score(actual, fresh_prob)),
        "changed_recalibrated_logloss_gain": float(gains.mean()),
        "changed_recalibrated_logloss_ci": np.quantile(
            bootstrap, (0.025, 0.975)
        ).tolist(),
    }


def evaluate(data, *, rules=("hybrid",), threads=8):
    torch.set_num_threads(threads)
    train = pd.read_parquet(data / "train_evidence.parquet")
    test = pd.read_parquet(data / "kir4_evidence.parquet")
    train_snapshots = [evidence(train, date) for date in STALE]
    test_snapshots = [evidence(test, date) for date in FRESH]
    Fa, Fa_test = case_features(train), case_features(test)
    mu, sd = Fa.mean(0), Fa.std(0) + 1e-6
    x, x_test = (Fa - mu) / sd, (Fa_test - mu) / sd
    groups = test.ing_idx.to_numpy()
    labels = train.y.to_numpy()
    changed = test_snapshots[-2]["own"] != test_snapshots[-1]["own"]
    unique_drugs = np.unique(train.ing_idx)
    rng = np.random.default_rng(1)
    val = np.isin(train.ing_idx, unique_drugs[rng.random(len(unique_drugs)) < 0.1])
    rows = {}
    for rule in rules:
        k, t = knowledge_features(evidence_chain(train_snapshots, rule))
        stale_k, stale_t = knowledge_features(evidence_chain(test_snapshots[:2], rule))
        fresh_snapshots = test_snapshots[1:] if rule == "hybrid" else test_snapshots
        fresh_k, fresh_t = knowledge_features(evidence_chain(fresh_snapshots, rule))

        linear = fit_reader(np.c_[Fa, k], labels, classification=True)
        linear_predict = (np.c_[Fa_test, stale_k], np.c_[Fa_test, fresh_k])
        start = process_time_ns()
        linear_prob = tuple(
            predict_reader(linear, v, classification=True) for v in linear_predict
        )
        linear_ns = (process_time_ns() - start) / (2 * len(test))
        model = linear.steps[-1][1]
        scaler = linear.steps[0][1]
        linear_memory = sum(
            a.nbytes
            for a in (
                scaler.mean_,
                scaler.var_,
                scaler.scale_,
                model.coef_,
                model.intercept_,
                model.classes_,
            )
        )
        rows[f"{rule}/linear"] = {
            **outcome_response(test.y.to_numpy(), *linear_prob, groups, changed),
            "learned_parameters": model.coef_.size + model.intercept_.size,
            "inference_bytes": linear_memory
            + linear_predict[0].nbytes
            + linear_predict[1].nbytes,
            "cpu_ns_per_query": linear_ns,
        }
        print(
            f"Fitting {rule} token readers (seeds 20, 21, 22)",
            file=sys.stderr,
            flush=True,
        )
        nets = fit_ensemble(x, t, labels, val, (20, 21, 22))
        start = process_time_ns()
        net_prob = tuple(predict_ensemble(nets, x_test, v) for v in (stale_t, fresh_t))
        net_ns = (process_time_ns() - start) / (2 * len(test))
        net_memory = sum(
            tensor.nbytes for net in nets for tensor in net.state_dict().values()
        )
        rows[f"{rule}/ngta_ki"] = {
            **outcome_response(test.y.to_numpy(), *net_prob, groups, changed),
            "learned_parameters_per_seed": sum(p.numel() for p in nets[0].parameters()),
            "learned_parameters": sum(
                p.numel() for net in nets for p in net.parameters()
            ),
            "inference_bytes": (
                net_memory
                + x_test.nbytes
                + stale_t.nbytes
                + fresh_t.nbytes
                + mu.nbytes
                + sd.nbytes
            ),
            "cpu_ns_per_query": net_ns,
        }
    primary = {
        name: entry["p_one_sided"]
        for name, entry in rows.items()
        if name.startswith("hybrid/")
    }
    return {"models": rows, "holm_pass": sorted(holm(primary))}
