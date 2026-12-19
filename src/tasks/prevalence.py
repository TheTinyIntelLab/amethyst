"""KI-R2 training-only sweep with controlled positive-class subsampling."""

import sys
from time import process_time_ns

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from amethyst.readers import fit_reader, predict_reader
from amethyst.tasks.faers import load_profiles
from amethyst.tasks.faers_data import CORE_SNAPSHOTS
from amethyst.tasks.faers_features import (
    case_features,
    evidence,
    evidence_chain,
    knowledge_features,
)
from amethyst.torch_kernels import diag0, knn_w, pool_profiles, tanimoto

FRACTIONS = (1.0, 0.5, 0.25, 0.125, 0.0625)


def evaluate(data, kb_path, *, threads=4):
    torch.set_num_threads(threads)
    train = pd.read_parquet(data / "train_evidence.parquet")
    labels, drugs, effects = (
        train.y.to_numpy(),
        train.ing_idx.to_numpy(),
        train.pt_id.to_numpy(),
    )
    case = case_features(train)
    snapshots = [evidence(train, date) for date in CORE_SNAPSHOTS]
    knowledge, _ = knowledge_features(evidence_chain(snapshots, "hybrid"))
    channels, profile_bytes = [], 0
    for profiles, effect_index in load_profiles(data, kb_path):
        matrix = torch.from_numpy(profiles)
        similarity = diag0(tanimoto(matrix, matrix))
        cols = np.searchsorted(effect_index, effects)
        known = cols < len(effect_index)
        known[known] = effect_index[cols[known]] == effects[known]
        profile_bytes += profiles.nbytes + effect_index.nbytes
        for q in (1, 4, 8):
            weights = knn_w(similarity, q, 25)
            pooled = pool_profiles(matrix, weights).numpy()
            values = np.zeros(len(train), np.float32)
            values[known] = pooled[drugs[known], cols[known]]
            channels.append(np.log((values + 1e-4) / (1 - values + 1e-4)))
            profile_bytes += weights.nbytes + pooled.nbytes
    analogy = np.column_stack(channels)
    gate = (1 / (1 + train.A_b.to_numpy())).astype(np.float32)
    masked = np.abs(analogy).max(1)
    confident = analogy * (masked >= np.median(masked))[:, None]
    gated = np.c_[analogy * gate[:, None], np.log1p(train.A_b)].astype(np.float32)
    features = {
        "v07": np.c_[case, knowledge],
        "v08": np.c_[case, knowledge, analogy],
        "v08gate": np.c_[case, knowledge, analogy, gated],
        "v08conf": np.c_[case, knowledge, confident],
    }
    predictions = {name: np.empty(len(train), float) for name in features}
    efficiency = {name: [] for name in features}
    for fold, (fit_rows, validation_rows) in enumerate(
        GroupKFold(5).split(case, labels, drugs), 1
    ):
        for name, matrix in features.items():
            reader = fit_reader(matrix[fit_rows], labels[fit_rows], classification=True)
            inputs = matrix[validation_rows]
            start = process_time_ns()
            predictions[name][validation_rows] = predict_reader(
                reader, inputs, classification=True
            )
            elapsed = process_time_ns() - start
            scaler, fitted = (step for _, step in reader.steps)
            memory = sum(
                v.nbytes
                for v in (
                    scaler.mean_,
                    scaler.var_,
                    scaler.scale_,
                    fitted.coef_,
                    fitted.intercept_,
                    fitted.classes_,
                )
            )
            efficiency[name].append(
                {
                    "fold": fold,
                    "learned_parameters": fitted.coef_.size + fitted.intercept_.size,
                    "inference_bytes": memory
                    + matrix.nbytes
                    + (profile_bytes if name != "v07" else 0),
                    "cpu_ns_per_query": elapsed / len(validation_rows),
                }
            )
        print(f"Prevalence sweep fitted drug fold {fold}", file=sys.stderr, flush=True)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    points = []
    for fraction in FRACTIONS:
        seed_metrics = {name: [] for name in features}
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            reduced = (
                rng.choice(positive, int(len(positive) * fraction), replace=False)
                if fraction < 1
                else positive
            )
            keep = np.r_[reduced, negative]
            actual = labels[keep]
            for name, prediction in predictions.items():
                scores = prediction[keep]
                seed_metrics[name].append(
                    (
                        average_precision_score(actual, scores),
                        roc_auc_score(actual, scores),
                    )
                )
        for name, metrics in seed_metrics.items():
            values = np.asarray(metrics)
            difference = values - np.asarray(seed_metrics["v07"])
            points.append(
                {
                    "variant": name,
                    "positive_fraction": fraction,
                    "prevalence": float(actual.mean()),
                    "auprc": float(values[:, 0].mean()),
                    "auroc": float(values[:, 1].mean()),
                    "delta_auprc": float(difference[:, 0].mean()),
                    "delta_auroc": float(difference[:, 1].mean()),
                    "delta_auprc_sd": float(difference[:, 0].std(ddof=1)),
                    "delta_auroc_sd": float(difference[:, 1].std(ddof=1)),
                }
            )
    return {"points": points, "efficiency": efficiency}
