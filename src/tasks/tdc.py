"""CONF-TDC2 reproduction and the Amethyst-ADMET deployment selection."""

from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import spearmanr, ttest_ind_from_stats
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from amethyst.evaluation import clustered_indices, holm
from amethyst.molecular import ANA, LEGACY_READER
from amethyst.property import ADMET_SELECT, PropertyPredictor, featurize
from amethyst.property import TOX_TASKS as TOX_TASKS
from amethyst.tasks.tdc_recipes import RECIPES

SELECT = {name: recipe[1] for name, recipe in RECIPES.items()}
SELECT["ld50_zhu"] = ANA
METRICS = {
    "auroc": roc_auc_score,
    "auprc": average_precision_score,
    "mae": mean_absolute_error,
}


def score(metric, actual, prediction):
    prediction = np.asarray(prediction, dtype=float)
    if not np.isfinite(prediction).all():
        finite = prediction[np.isfinite(prediction)]
        fill = float(finite.mean()) if finite.size else 0.0
        prediction = np.nan_to_num(prediction, nan=fill, posinf=fill, neginf=fill)
    if metric == "spearman":
        rho = spearmanr(actual, prediction).correlation
        return float(rho) if np.isfinite(rho) else 0.0
    return float(METRICS[metric](actual, prediction))


def evaluate_task(group, task, *, split="valid", seeds=range(1, 6)):
    metric, locked_method, (old_method, old_q, old_mean, old_sd) = RECIPES[task]
    if old_method != LEGACY_READER:
        old_method = ANA
    methods = {"preset": (ADMET_SELECT[task], 8), "conf_tdc": (old_method, old_q)}
    if ADMET_SELECT[task] != locked_method:
        methods["conf_tdc2"] = (locked_method, 8)
    benchmark = group.get(task)
    train_valid = benchmark["train_val"]
    train_smiles = train_valid.Drug.tolist()
    lookup = {}
    for index, smiles in enumerate(train_smiles):
        lookup.setdefault(smiles, index)
    names = dict.fromkeys(method for method, _ in methods.values())
    train_features = {method: featurize(train_smiles, method) for method in names}
    if split == "test":
        test = benchmark["test"]
        test_features = {method: featurize(test.Drug.tolist(), method) for method in names}
        test_labels = test.Y.to_numpy(dtype=np.float32)
    by_method = {label: [] for label in methods}
    paired = []
    classification = metric in ("auroc", "auprc")
    for seed in seeds:
        train, valid = group.get_train_valid_split(
            benchmark=task, split_type="default", seed=seed
        )
        train_indices = [lookup[smiles] for smiles in train.Drug]
        train_labels = train.Y.to_numpy(dtype=np.float32)
        if split == "test":
            queries, labels = test_features, test_labels
        else:
            queries = {method: featurize(valid.Drug.tolist(), method) for method in names}
            labels = valid.Y.to_numpy(dtype=np.float32)
        computed = {}
        predictions = {}
        for label, (method, q) in methods.items():
            if (method, q) not in computed:
                values = {key: array[train_indices] for key, array in train_features[method].items()}
                model = PropertyPredictor(task=task, method=method, classification=classification, q=q)
                model.fit_features(values, train_labels)
                start = perf_counter_ns()
                prediction = model.predict_features(queries[method])
                elapsed = perf_counter_ns() - start
                if elapsed <= 0:
                    raise RuntimeError("timer did not advance during property prediction")
                row = {
                    "seed": seed,
                    "score": score(metric, labels, prediction),
                    "learned_parameters": model.params,
                    "inference_bytes": model.memory_bytes()["total"],
                    "cpu_ns_per_query": elapsed / len(prediction),
                }
                computed[method, q] = (row, prediction)
            row, predictions[label] = computed[method, q]
            by_method[label].append(row)
        paired.append((predictions["preset"], predictions["conf_tdc"]))

    summary = {"task": task, "split": split, "metric": metric, "models": {}}
    for label, rows in by_method.items():
        values = [row["score"] for row in rows]
        summary["models"][label] = {
            "method": methods[label][0],
            "q": methods[label][1],
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "seeds": rows,
        }
    if split == "test":
        direction = -1 if metric == "mae" else 1
        historical_key = "conf_tdc2" if "conf_tdc2" in methods else "preset"
        frozen = [row["score"] for row in by_method[historical_key]][:5]
        if len(frozen) == 5:
            delta = direction * (float(np.mean(frozen)) - old_mean)
            result = ttest_ind_from_stats(
                direction * np.mean(frozen),
                np.std(frozen, ddof=1),
                5,
                direction * old_mean,
                old_sd,
                5,
                equal_var=False,
                alternative="greater",
            )
            summary["historical_comparison"] = {
                "delta": delta,
                "p": float(result.pvalue),
            }
        # TDC's scaffold test is fixed across seeds, so reuse each resampled
        # drug index for all seed pairs before averaging the score difference.
        differences = []
        for indices in clustered_indices(test.Drug.to_numpy()):
            actual = test_labels[indices]
            if classification and np.unique(actual).size < 2:
                continue
            differences.append(
                direction
                * np.mean(
                    [
                        score(metric, actual, new[indices])
                        - score(metric, actual, old[indices])
                        for new, old in paired
                    ]
                )
            )
        summary["paired_drug_ci"] = np.quantile(differences, (0.025, 0.975)).tolist()
        summary["bootstrap_valid_replicates"] = len(differences)
    return summary


def evaluate(path, tasks, *, split="valid", extended_herg=False, threads=2):
    from tdc.benchmark_group import admet_group

    torch.set_num_threads(threads)
    group = admet_group(path=str(path))
    for task in tasks:
        seeds = range(1, 11) if task == "herg" and extended_herg else range(1, 6)
        yield evaluate_task(group, task, split=split, seeds=seeds)


def historical_counts(results):
    comparisons = {row["task"]: row["historical_comparison"] for row in results}
    wins = holm({name: row["p"] for name, row in comparisons.items()})
    return sum(row["delta"] > 0 for row in comparisons.values()), len(wins)
