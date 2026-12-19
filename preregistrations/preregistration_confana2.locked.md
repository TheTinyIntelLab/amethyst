# PREREGISTRATION CONF-ANA2 (amended, honest) — gated-analogy FIX for KI-R2 future-signal

Date locked: 2026-11-27 (Asia/Calcutta). Author: Grok Bot, autonomous (t21u), for Arjun Vijay Prakash.
Supersedes the earlier draft; adds explicit contamination disclosure and a never-inspected drug holdout.

## Honest status of the test data (READ FIRST)
- kir3 (outcomes 2025-07..2026-06) and kir4 (2026Q3) were ALREADY OBSERVED for v0.7 and v0.8 in
  CONF-ANA. Worse, the GATE design was motivated by inspecting kir4's A_b>0 top-k behaviour.
  Therefore evaluating v08gate on the FULL kir3/kir4 windows is NOT a clean confirmation; it is
  reported as **SEEN-WINDOW REPLICATION**, clearly labelled, never as blind confirmation.
- No genuinely-fresh future FAERS quarter exists: FAERS data on the box ends 2026-09-30 (2026Q3 =
  kir4). 2026Q4 is incomplete as of the lock date, so a later outcome window cannot be built.
- As the strongest available additional guard, a **never-inspected drug holdout** is pre-specified
  by the OUTCOME-INDEPENDENT rule ing_idx % 5 == 0 (~20% of drugs). No diagnostic in t21u ever
  conditioned on individual drug identity, and no hyperparameter is tuned on it. It remains within
  the seen windows, so it only controls drug-level overfitting, NOT window/temporal leakage; this
  limitation is stated in the report.
- No method or hyperparameter is changed after seeing any kir3/kir4 number. k=25, qs=(1,4,8), and
  the gate form were all fixed on the TRAIN-only 5-fold CV (results/t21u_kir_fix.txt) before lock.

## Fix: v08gate
Analogy with kNN evidential horizon (k=25) PLUS direct-evidence gate channel
= analogy_logit * 1/(1+A_b) and log1p(A_b). Tiny NGTA reader (hidden=16, psi_hidden=16, agg='sat',
mean of seeds 0,1,2) + logistic-regression secondary. Fit on TRAIN table only.

## Hypotheses
H1 (replication): v08gate NGTA AUPRC >= v07 NGTA AUPRC on BOTH kir3 and kir4 FULL windows
   (repairs the kir4 regression where v08 < v07).
H2 (repair magnitude): v08gate NGTA AUPRC >= v08 NGTA AUPRC on kir4 FULL (paired bootstrap mean>=0).
H3 (drug-holdout guard): v08gate NGTA AUPRC >= v07 on the ing_idx%5==0 holdout, both windows.
Decision: report PASS/PARTIAL per hypothesis with drug-clustered paired bootstrap (1000 reps) mean
and 95% CI; Holm across windows for each family. LR reported as secondary learner.

## Metric
AUPRC primary (prevalence-sensitive). AUROC secondary. Drug-clustered bootstrap CIs (1000 reps).

## Frozen artifacts
scripts/t21u/confana2_fit.py sha256: 6d6b6538c59c12ff1d7083299a0fbe0fed2dfea03dad0685a32048c16caf00b1
scripts/t21u/confana2_boot.py sha256: c5327b2516e6a4ccbcd8a549bc1b2fe36e209e48b6a8876acb098c2aa380d1de
Train: data/t15u/kir2_train_ev.parquet. Test: kir3_test_ev.parquet, kir4_test_ev.parquet.
Any deviation disclosed in docs/results_t21u_deepdive.md.
