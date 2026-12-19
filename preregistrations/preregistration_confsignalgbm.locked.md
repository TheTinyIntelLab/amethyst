# PREREGISTRATION CONF-SIGNAL-GBM — nonlinear ranker for KI-R future-signal (Amethyst-Signal)

Date locked: 2026-12-02 (Asia/Calcutta). Author: Grok Bot, autonomous (t29u), for Arjun Vijay Prakash.

## Honest status of the test data (READ FIRST)
- Same as CONF-ANA2/ANA3: kir3 (outcomes 2025-07..2026-06) and kir4 (2026Q3) were ALREADY OBSERVED in
  prior rounds. No genuinely-fresh future FAERS quarter exists (box FAERS ends 2026-09-30). Therefore
  this is reported as **SEEN-WINDOW REPLICATION**, clearly labelled, NEVER as a blind confirmation.
- The candidate (HistGradientBoostingClassifier) and ALL its hyperparameters were fixed on TRAIN-only
  grouped 5-fold CV (results/t29u_signal_deep.json: GBM AUPRC 0.1620 vs LR 0.1231) BEFORE any test
  window was scored with a GBM. No test number influenced the model or hyperparameters.
- Never-inspected drug holdout ing_idx%5==0 reported as the additional (within-window) guard.

## Candidate vs baseline
- Baseline: LR v08gate_all (CONF-ANA3 locked LR winner): StandardScaler + LogisticRegression(max_iter=3000)
  on features np.c_[Fa,Kf,allop,G].
- Candidate: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
  l2_regularization=1.0, early_stopping=False, random_state=0) on the SAME v08gate_all features.
- Both fit on TRAIN (kir2_train_ev.parquet) only.

## Hypotheses
H1: GBM AUPRC > LR AUPRC on kir3 FULL.   H2: on kir4 FULL.
H3: on kir3 HOLD.                         H4: on kir4 HOLD.
Decision: drug-clustered paired bootstrap (1000 reps, seed 2031) of (GBM AUPRC - LR AUPRC); Holm across
the 4 slices. A slice PASSES iff its Holm-adjusted 95% CI lower bound > 0. Report AUROC as secondary.

## Metric
AUPRC primary (prevalence-sensitive). AUROC secondary. Drug-clustered bootstrap CIs.

## Frozen artifacts
scripts/t29u/signal_gbm_lock.py sha256: 2ce57b1280b543b88b568f4620ddd56f06eede97c38dddedcbe5c1b920eb2095
Train: data/t15u/kir2_train_ev.parquet. Test: kir3_test_ev.parquet, kir4_test_ev.parquet.
Any deviation disclosed in docs/results_t29u.md.
