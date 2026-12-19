# Preregistration CONF-DDI4 (t28u) — Amethyst-DDI cos-mix analogy compiler

**Date:** 2026-12-02 (Asia/Kolkata). **Status:** locked before any test-set scoring.

## Hypothesis
A 0-parameter analogy compiler whose similarity blends Jaccard with adjacency-cosine beats the current
locked 0-param compiler (CONF-DDI2, jac8k20) on the ogbl-ddi **test** set (OGB Hits@20).

## Model (selected on validation only; frozen)
- Graph: ogbl-ddi TRAIN edges only (N=4267). A = symmetric adjacency, diagonal 0.
- Jaccard J(i,j)=CN/(d_i+d_j−CN), clamp denom>=1, diag 0. cos(i,j)=CN/sqrt(d_i·d_j), diag 0.
- Similarity S = 0.35·J + 0.65·cos.
- Weights W = topk(S^q, k) with q=10, k=20 (kNN evidential horizon; keep top-20 per row).
- Analogy frequency f = (W@A)/(ΣW+1e-9) (mean-pool = NAL revision frequency). Score matrix = f + fᵀ.
- 0 learned parameters.
Selection record: results/t28u_ddi_explore.json, t28u_ddi_explore2.json, ddi_confirm_val.py
(val Hits@20 0.7155 at this config vs 0.6963 for jac8k20).

## Baseline
CONF-DDI2 jac8k20 (q=8,k=20 on plain Jaccard), the current locked best 0-param compiler, recomputed in the
same run on the same split.

## Primary test & decision
- Metric: OGB Hits@20 on the official test split (each config uses its own fixed K-th negative threshold).
- Statistic: paired bootstrap over test positives (1000 resamples, seed 2027) of
  Hits@20(cosmix) − Hits@20(jac8k20).
- PASS iff the 95% bootstrap CI lower bound > 0. Single pre-specified comparison (no Holm needed).
- Reference (descriptive only): OGB ogbl-ddi board, Hits@20, fetched 2026-12-02
  https://ogb.stanford.edu/docs/leader_linkprop/ (top HyperFusion 0.9972; NeuralCommonNeighbor 0.8232;
  BUDDY 0.7654; MAD Learning 0.6781; Adamic-Adar 0.1861; Common Neighbor 0.1773; all #params listed there).

## Scripts (frozen)
scripts/t28u/ddi_lock.py (model+test), scripts/t28u/ddi_lock_analyze.py (bootstrap). No edits after hashing.
