# PREREGISTRATION CONF-ANA3 — NAL operators on top of the direct-evidence gate (KI-R2 home task)
Date locked: 2026-11-27 (Asia/Calcutta). Author: Grok Bot, autonomous (t23u P4).

## Honest status of test data (same as CONF-ANA2)
kir3 (2025-07..2026-06) and kir4 (2026Q3) were already observed for v0.7/v0.8/v08gate. This is SEEN-WINDOW
REPLICATION, not blind confirmation; the gate design was motivated by kir4 (t21u). No fresh FAERS quarter
exists (data ends 2026-09-30, 2026Q4 incomplete). Additional guard: never-inspected drug holdout ing_idx%5==0
(outcome-independent, never conditioned on). All hyperparameters (q=8, kNN k=25, operator set, gate form)
were fixed on TRAIN-only 5-fold CV before this lock (results/t23u_p4_nalops.txt, t23u_p4_gatestack.txt).

## Variant under test: v08gate_all
Direct-evidence gate (CONF-ANA2) PLUS NAL-operator tokens {analogy, induction, deduction, abduction,
exemplification} per Appendix C truth functions, each revised over a kNN horizon (k=25). Train-CV (LR):
v07 .0901, v08gate .1172, v08gate_all .1231 -> operators add on top of the gate.
Tiny NGTA reader (hidden=16, psi_hidden=16, agg='sat', mean seeds 0,1,2) + LR secondary; fit on TRAIN only.

## Hypotheses (drug-clustered paired bootstrap, 400 reps; Holm across the two windows per family)
H1: v08gate_all NGTA AUPRC >= v07 on BOTH kir3 and kir4 FULL.
H2: v08gate_all NGTA AUPRC >= v08gate on kir4 FULL (operators help beyond the gate).
H3 (LR secondary): v08gate_all LR AUPRC > v07 on kir4 FULL and on the drug holdout.
Report mean + 95% CI for all; AUROC secondary. Deviation note: 400 reps (not 1000) as in CONF-ANA2,
disclosed; AUPRC on ~1.9M rows makes 1000 reps ~2 h.

## Frozen artifacts
scripts/t21u/confana3_fit.py sha256: d3fd2ff3a07439566ba2462c13fd668607a84d2559b7614319e059aff0b2d235
scripts/t21u/confana3_boot.py sha256: bc9c1d6937d18d36540faf2629fbba2c404c353f5a6ac324106dca0d99b657c7
Train: data/t15u/kir2_train_ev.parquet. Test: kir3_test_ev.parquet, kir4_test_ev.parquet.
Deviations disclosed in docs/results_t23u.md.
