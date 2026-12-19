# Preregistration CONF-TDC4 (t29u) — L1-sparse stacker recovers small-task gains without overfit

**Date:** 2026-12-02 (Asia/Kolkata). **Status:** locked before any test-set scoring.

## Hypothesis
An L1-regularized logistic stacker over the expanded feature bank (feature selection = anti-overfit) beats the
CONF-TDC2 method on small TDC classification tasks where it won on validation.

## Method (frozen; single pre-specified estimator)
NEW = StandardScaler + LogisticRegression(penalty='l1', solver='liblinear'), C chosen by inner 3-fold
StratifiedKFold CV (random_state=0) over {0.02,0.05,0.1,0.3,1.0} using the task metric (AUPRC for auprc tasks,
else AUROC), fit on the 12 TINYbig analogy/LWR features (tdc_methods.COLS['TINYbig']). Params = number of
nonzero coefficients (reported per task). OLD = CONF-TDC2 SELECT method.

## Selection (validation only; results/t29u_tdc_small.json)
Tasks adopted: those where mean val (seeds 1-5) of L1auto beat the CONF-TDC2 method by >= 0.003:
bbb_martins (+0.0051), cyp2c9_substrate_carbonmangels (+0.0186), ames (+0.0101), dili (+0.0035).

## Test & decision
Official TDC protocol seeds 1-5, scaffold test. Per task: paired bootstrap over test molecules (1000x, seed
2029), statistic = seed-averaged metric(NEW) - metric(OLD), oriented positive=improvement. Holm across the 4
tasks (alpha .05, one-sided). OLD recomputed in-run must reproduce CONF-TDC2. Board ref: TDC ADMET
reference/data_manifest/tdc_admet_leaderboards.csv (fetched 2026-11-27).

## Scripts (frozen)
scripts/t29u/tdc_small_lock.py sha256 7338f8404b1a2b64bdac816d4d570ca774e58b0fe8b1930d6b6b90f1af755e5b; analysis scripts/t29u/tdc_small_lock_analyze.py. No edits after hashing.
