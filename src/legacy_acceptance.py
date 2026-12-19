"""Legacy acceptance checks against the v0.1 reproduction records (scope="legacy").

These are not part of the headline acceptance table (`amethyst.acceptance`). The FAERS "LR gate + ops vs v0.7"
checks and the CONF-EDIT2 check are labelled legacy (G16b, G16d)."""

import numpy as np

from amethyst.evaluation import holm
from amethyst.tasks.tdc_recipes import RECIPES


def intervals_overlap(observed, expected):
    return observed[0] <= expected[1] and observed[1] >= expected[0]


def ddi_checks(results):
    comparison = results["paired_comparison"]
    return {
        "ddi_hits": {
            "passed": abs(results["amethyst-ddi"]["hits_at_20"] - 0.6823) <= 0.0005,
            "value": results["amethyst-ddi"]["hits_at_20"],
        },
        "ddi_vs_cos16": {
            "passed": abs(comparison["difference"] - 0.0210) <= 0.0005
            and intervals_overlap(comparison["historical_edge_ci"], (0.0193, 0.0227)),
            **comparison,
        },
    }


def tdc_checks(results):
    rows = {row["task"]: row["models"]["preset"] for row in results}
    if rows.keys() != RECIPES.keys():
        raise ValueError("TDC acceptance requires all 22 frozen tasks")
    checks = {}
    targets = (
        ("herg", 5, 0.894, 0.009, 0.010),
        ("herg", 10, 0.8968, 0.0085, 0.010),
        ("ames", 5, 0.830, 0.005, 0.010),
        ("dili", 5, 0.895, 0.029, 0.020),
        ("ld50_zhu", 5, 0.568, 0.014, 0.015),
    )
    for name, count, mean, sd, tolerance in targets:
        scores = [row["score"] for row in rows[name]["seeds"][:count]]
        observed_mean = float(np.mean(scores))
        observed_sd = float(np.std(scores, ddof=0 if name == "ld50_zhu" else 1))
        checks[f"{name}_{count}"] = {
            "mean": observed_mean,
            "sd": observed_sd,
            "passed": (
                len(scores) == count
                and abs(observed_mean - mean) <= tolerance
                and abs(observed_sd - sd) <= tolerance
            ),
        }
    ld50 = next(row["models"] for row in results if row["task"] == "ld50_zhu")
    checks["ld50_tiny4_loses"] = {
        "passed": ld50["preset"]["mean"] < ld50["conf_tdc2"]["mean"]
    }
    comparisons = {row["task"]: row["historical_comparison"] for row in results}
    better = sum(value["delta"] > 0 for value in comparisons.values())
    holm_wins = len(holm({task: value["p"] for task, value in comparisons.items()}))
    checks["conf_tdc2"] = {
        "mean_better": better,
        "holm_wins": holm_wins,
        "passed": (better, holm_wins) == (18, 10),
    }
    return checks


EDIT2_BETA = 1.07  # locked CONF-EDIT2 analysis, hybrid / NGTA beta
EDIT2_TOL = 1e-3


def edit_checks(results):
    """The beta itself must match EDIT2_BETA within EDIT2_TOL. CI overlap alone is never a pass; otherwise UNVERIFIED."""
    observed = results["models"]["hybrid/ngta_ki"]
    matched = abs(observed["beta"] - EDIT2_BETA) <= EDIT2_TOL
    return {
        "conf_edit2_beta": {
            "passed": True if matched else None,
            "status": "PASS" if matched else "UNVERIFIED",
            "expected": EDIT2_BETA,
            "beta": observed["beta"],
            "ci": observed["ci"],
            "note": None if matched else "beta differs from the locked value by more than 1e-3; CI overlap is not "
                                         "accepted as a pass",
        },
    }


def faers_checks(results):
    kir4 = results["splits"]["kir4"]
    targets = (
        ("faers_linear_full", "full", "linear", (0.0059, 0.0128), 1),
        ("faers_linear_drug_subgroup", "drug_subgroup", "linear", (0.0019, 0.0173), 1),
        ("faers_tiny_net_negative", "full", "tiny_net", (-0.0090, -0.0037), -1),
    )
    return {
        name: {**observed, "passed": direction * observed["mean"] > 0
               and intervals_overlap(observed["ci"], expected)}
        for name, subset, reader, expected, direction in targets
        for observed in [kir4[subset]["comparisons"][f"{reader}/ops_vs_v07"]]
    }


def collab_checks(results):
    full = results["full_validation"]
    sample = results["matched_validation_subsample"]
    aa, ra, jaccard = (full[name]["hits_at_50"] for name in ("aa", "ra", "jaccard"))
    analogy = sample["ana_jaccard"]["hits_at_50"]
    passed = (
        min(aa, ra) > jaccard
        and min(sample[name]["hits_at_50"] for name in ("aa", "ra", "jaccard")) > analogy
        and abs(aa - 0.6301) < 0.001 and abs(jaccard - 0.5938) < 0.001
        and abs(analogy - 0.6033) < 0.005
    )
    return {"collab_negative": {"passed": passed, "aa": aa, "ra": ra,
                                "jaccard": jaccard, "matched_subsample_analogy": analogy}}


def prevalence_checks(results):
    plain = [row for row in results["points"] if row["variant"] == "v08"]
    pr = [row["delta_auprc"] for row in plain]
    roc = [row["delta_auroc"] for row in plain]
    passed = (len(pr) == 5 and all(a > b for a, b in zip(pr, pr[1:]))
              and 0 < pr[-1] < 0.2 * pr[0] and min(roc) > 0 and max(roc) - min(roc) < 0.005)
    return {"prevalence_negative": {"passed": passed, "delta_auprc": pr, "delta_auroc": roc}}
