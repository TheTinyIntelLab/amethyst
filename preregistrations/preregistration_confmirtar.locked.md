# PREREGISTRATION CONF-MIRTAR (t32u) — analogy compiler on a 2nd bipartite graph (miRNA-target), boundary replication

Date locked: 2026-12-03 (Asia/Calcutta). Author: Grok Bot, autonomous (t32u), for Arjun Vijay Prakash.

## Dataset & why
miRTarBase miRNA-target interactions (TDC `multi_pred.MTI`). Sparse BIPARTITE: 3937 miRNAs x 21402 targets,
400,082 edges, density 0.00475. 5th independent domain (miRNA-target regulation); 2nd bipartite graph. Purpose:
test whether the DisGeNET bipartite SPLIT (analogy wins Hits@K, loses AUROC) REPLICATES. Controlled internal
experiment (our own split), NOT an external leaderboard.

## Split (fixed, seed 0; identical construction in mirtar_explore.py and the lock)
Random permutation seed 0 of the 400,082 unique (miRNA,target) edges: 85% train / 10% valid / 5% TEST.
Selection on VALID only. TEST = final 5%, UNTOUCHED until this lock runs. Graph at test = train+valid.
Negatives: 5x the number of test positives, uniform non-edges, seed 2036.

## Candidate vs baseline (both 0 learned parameters)
- Candidate: analogy compiler, miRNA-miRNA Jaccard similarity (shared targets), q=12, kNN k=10, mean-pool,
  propagated through the bipartite adjacency B (val-best on Hits@20).
- Baseline: Adamic-Adar kernel propagated through B.

## Hypotheses (both prespecified, Holm across the 2)
H1: analogy Hits@20 > AA Hits@20 on TEST.   H2: analogy AUROC > AA AUROC on TEST.
Decision per metric: paired bootstrap over TEST positives (1000 reps, seed 2036), Holm across the 2 metrics;
a metric PASSES iff Holm-adjusted 95% CI lower bound > 0. Expected (from val): H1 PASS, H2 FAIL/tie (boundary).

## Frozen artifacts
scripts/t32u/mirtar_lock.py sha256: d78b74dbc333cf691ba916637b407179c72ff35caab89bd2b26be23536a24f00
Any deviation disclosed in docs/results_t32u.md.
