"""Amethyst-Signal and frozen CONF-ANA3 controls."""

import sys
from time import process_time_ns

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from amethyst.ap_bootstrap import ap_bootstrap
from amethyst.evaluation import holm
from amethyst.ki_reader import fit_ensemble, predict_ensemble
from amethyst.operators import OPERATORS, OperatorBank
from amethyst.readers import fit_reader, predict_reader
from amethyst.tasks.faers_data import CORE_SNAPSHOTS, OnSides
from amethyst.tasks.faers_features import (
    case_features,
    evidence,
    evidence_chain,
    knowledge_features,
)

BASELINE = "v07"
GATE = "v08gate"
SIGNAL = "amethyst-signal"
VARIANTS = (BASELINE, GATE, SIGNAL)
SEEDS = (0, 1, 2)


def load_profiles(data, kb_path):
    onsides = OnSides.load(data / "onsides", kb_path)
    n_drugs = len(onsides.drug_ids)
    labels = np.asarray(sorted(onsides.labels("20240312")))
    cases = pd.read_parquet(
        data / "faers_cases_all.parquet", columns=["init", "ing_idx", "pt_id"]
    )
    baseline = cases[(cases.init >= "2023-01-01") & (cases.init < "2024-01-01")]
    reports = baseline[["ing_idx", "pt_id"]].drop_duplicates().to_numpy()
    matrices = []
    for pairs in (labels, reports):
        effects, columns = np.unique(pairs[:, 1], return_inverse=True)
        profiles = np.zeros((n_drugs, len(effects)), np.float32)
        profiles[pairs[:, 0], columns] = 1
        matrices.append((profiles, effects))
    return matrices


def build_features(table, banks):
    chain = evidence_chain([evidence(table, date) for date in CORE_SNAPSHOTS], "hybrid")
    knowledge, base_tokens = knowledge_features(chain)
    cases = case_features(table)
    drugs, effects = table.ing_idx.to_numpy(), table.pt_id.to_numpy()
    from_kb, from_reports = (bank.lookup(drugs, effects) for bank in banks)
    analogy = np.c_[from_kb[:, 0], from_reports[:, 0]]
    direct = table.A_b.to_numpy()
    gate = (1.0 / (1.0 + direct)).astype(np.float32)
    gated = np.c_[analogy * gate[:, None], np.log1p(direct)].astype(np.float32)
    operators = np.c_[from_kb, from_reports]
    return cases, {
        BASELINE: (np.c_[cases, knowledge], base_tokens),
        GATE: (
            np.c_[cases, knowledge, analogy, gated],
            np.c_[base_tokens, analogy, gated],
        ),
        SIGNAL: (
            np.c_[cases, knowledge, operators, gated],
            np.c_[base_tokens, operators, gated],
        ),
    }


def evaluate(data, kb_path, *, splits=("kir3", "kir4"), threads=4):
    torch.set_num_threads(threads)
    banks = [OperatorBank.compile(*profile) for profile in load_profiles(data, kb_path)]
    train = pd.read_parquet(data / "train_evidence.parquet")
    features, compiled = build_features(train, banks)
    y_train = train.y.to_numpy()
    val = np.random.default_rng(1).random(len(train)) < 0.1
    mu_features, sd_features = features.mean(0), features.std(0) + 1e-6
    x_train = (features - mu_features) / sd_features
    estimators = {}
    for variant, (linear_features, tokens) in compiled.items():
        print(
            f"Fitting CONF-ANA3 {variant} and neural control",
            file=sys.stderr,
            flush=True,
        )
        linear = fit_reader(linear_features, y_train, classification=True)
        mu, sd = tokens.mean(0), tokens.std(0) + 1e-6
        neural = fit_ensemble(x_train, (tokens - mu) / sd, y_train, val, SEEDS)
        estimators[variant] = linear, neural, mu, sd
    del train, compiled, x_train

    outcomes = {}
    comparisons = {
        f"{reader}/{difference}": (f"{reader}/{SIGNAL}", f"{reader}/{baseline}")
        for reader in ("linear", "tiny_net")
        for difference, baseline in (("ops_vs_v07", BASELINE), ("ops_vs_gate", GATE))
    }
    for split in splits:
        print(
            f"Scoring CONF-ANA3 {split} and bootstrapping drug clusters",
            file=sys.stderr,
            flush=True,
        )
        table = pd.read_parquet(data / f"{split}_evidence.parquet")
        features, compiled = build_features(table, banks)
        x_test = (features - mu_features) / sd_features
        actual, drugs = table.y.to_numpy(), table.ing_idx.to_numpy()
        predictions, efficiency = {}, {}
        for variant, (linear_input, tokens) in compiled.items():
            linear, neural, mu, sd = estimators[variant]
            fitted = linear.steps[-1][1]
            scaler = linear.steps[0][1]
            profile_memory = 0
            if variant != BASELINE:
                channels = ("analogy",) if variant == GATE else OPERATORS
                profile_memory = sum(bank.inference_bytes(channels) for bank in banks)
            linear_memory = sum(
                a.nbytes
                for a in (
                    scaler.mean_,
                    scaler.var_,
                    scaler.scale_,
                    fitted.coef_,
                    fitted.intercept_,
                    fitted.classes_,
                )
            )
            suffix = f"linear/{variant}"
            start = process_time_ns()
            predictions[suffix] = predict_reader(
                linear, linear_input, classification=True
            )
            elapsed = process_time_ns() - start
            efficiency[suffix] = {
                "learned_parameters": fitted.coef_.size + fitted.intercept_.size,
                "inference_bytes": linear_memory + linear_input.nbytes + profile_memory,
                "cpu_ns_per_query": elapsed / len(actual),
            }
            suffix = f"tiny_net/{variant}"
            start = process_time_ns()
            predictions[suffix] = predict_ensemble(neural, x_test, (tokens - mu) / sd)
            elapsed = process_time_ns() - start
            net_memory = sum(
                weight.nbytes
                for model in neural
                for weight in model.state_dict().values()
            )
            params = sum(weight.numel() for weight in neural[0].parameters())
            efficiency[suffix] = {
                "learned_parameters": params * len(neural),
                "learned_parameters_per_seed": params,
                "inference_bytes": (
                    net_memory
                    + x_test.nbytes
                    + tokens.nbytes
                    + profile_memory
                    + mu.nbytes
                    + sd.nbytes
                    + mu_features.nbytes
                    + sd_features.nbytes
                ),
                "cpu_ns_per_query": elapsed / len(actual),
            }
        outcomes[split] = {"efficiency": efficiency}
        for name, mask in (("full", slice(None)), ("drug_subgroup", drugs % 5 == 0)):
            target = actual[mask]
            scores = {model: value[mask] for model, value in predictions.items()}
            outcomes[split][name] = {
                "prevalence": float(target.mean()),
                "models": {
                    model: {
                        "auprc": float(average_precision_score(target, value)),
                        "auroc": float(roc_auc_score(target, value)),
                    }
                    for model, value in scores.items()
                },
                "comparisons": ap_bootstrap(target, drugs[mask], scores, comparisons),
            }
    adjusted = {
        f"{subset}/{comparison}": sorted(
            holm(
                {
                    split: outcome[subset]["comparisons"][comparison]["p_one_sided"]
                    for split, outcome in outcomes.items()
                }
            )
        )
        for subset in ("full", "drug_subgroup")
        for comparison in comparisons
    }
    return {"splits": outcomes, "holm_pass": adjusted}
