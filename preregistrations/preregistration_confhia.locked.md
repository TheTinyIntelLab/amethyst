# PREREGISTRATION CONF-HIA (t30u) — L2-shrinkage stacker for TDC hia_hou (Amethyst-ADMET)

Date locked: 2026-12-03 (Asia/Calcutta). Author: Grok Bot, autonomous (t30u), for Arjun Vijay Prakash.

## Validation support (selected BEFORE this lock, no test touched)
In the t30u noise-floor study (results/t30u_tdc_noise.json), over 20 random train/valid resplits the
L2-shrinkage stacker (StandardScaler + LogisticRegression(C=0.1) on TINYbig features) beat CONF-TDC2 on
hia_hou by +0.0257 AUROC, paired t=+3.35 — the ONLY small-task candidate with a val-robust positive paired
diff. (ENS0p and L2 were inert or negative on all other small tasks.)

## HONEST POWER CAVEAT (pre-stated)
The hia_hou TDC test set has n=117. The Hanley-McNeil power analysis (same results file) gives n~=639 needed
for 80% power to detect a 0.0257 AUROC effect. This test is therefore UNDERPOWERED by ~5x: a null result is
EXPECTED and does NOT refute the validation effect; only a clear pass counts as a confirmed win.

## Candidate vs baseline
- Baseline: CONF-TDC2 SELECT['hia_hou'] (the locked compiler for this task).
- Candidate: StandardScaler + LogisticRegression(penalty='l2', C=0.1, max_iter=3000) on TINYbig features
  (tm.COLS['TINYbig']). Fit on TRAIN only, per TDC seed 1-5, scored on the fixed TDC test split.

## Hypothesis
H1: candidate AUROC > CONF-TDC2 AUROC on the TDC hia_hou test (mean over seeds 1-5).
Decision: paired bootstrap over test molecules (1000 reps, seed 3030) of (cand - base) AUROC using
seed-averaged per-molecule scores. PASS iff 95% CI lower bound > 0. Single pre-specified hypothesis (no Holm).

## Frozen artifacts
scripts/t30u/hia_lock.py sha256: 58ef9a3e5ea1519c19b13747eb382171907f67b98d3d748292fba2e92e5b21cc
Data: TDC admet_group hia_hou. Any deviation disclosed in docs/results_t30u.md.
