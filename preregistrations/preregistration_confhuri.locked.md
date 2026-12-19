# PREREGISTRATION CONF-HURI (t31u) — 0-param analogy compiler on a 3rd biomedical graph (protein interactome)

Date locked: 2026-12-03 (Asia/Calcutta). Author: Grok Bot, autonomous (t31u), for Arjun Vijay Prakash.

## Dataset & why
HuRI human reference protein-protein interactome (TDC `multi_pred.PPI`, name='HuRI'). Undirected graph:
8248 nodes, 51,890 edges, density 0.00153 (SPARSE). Independent DOMAIN (proteins, not drugs) and source,
distinct from ogbl-ddi and TWOSIDES. Controlled internal link-prediction experiment (our own split), NOT an
external leaderboard; no leaderboard number is claimed.

## Split (fixed, seed 0; identical construction in huri_explore.py and the lock)
Random permutation seed 0 of the 51,890 unique undirected edges: 85% train / 10% valid / 5% TEST.
Selection on VALID only (results/t31u_huri_explore.json). TEST = final 5%, UNTOUCHED until this lock runs.

## Candidate vs baseline (both 0 learned parameters)
- Candidate: analogy compiler on graph-Jaccard similarity, q=4, kNN k=50, mean-pool, symmetric (val-best).
- Baseline: Adamic-Adar (AA).
At test the graph is train+valid edges. Negatives: 5x the number of test positives, uniform non-edges, seed 2034.

## Hypothesis
H1: analogy AUROC > AA AUROC on held-out TEST edges.
Decision: paired bootstrap over TEST positives (1000 reps, seed 2034) of (analogy - AA) AUROC with a shared
fixed negative set. PASS iff 95% CI lower bound > 0. Secondary (reported): Hits@20.

## Frozen artifacts
scripts/t31u/huri_lock.py sha256: ae865e3d414e63bc1e636503c022dbf5567eae60d02c28bba38420ed7325e5d3
Any deviation disclosed in docs/results_t31u.md.
