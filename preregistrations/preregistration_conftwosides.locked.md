# PREREGISTRATION CONF-TWOSIDES (t30u) — 0-param analogy compiler on a 2nd biomedical drug-drug graph

Date locked: 2026-12-03 (Asia/Calcutta). Author: Grok Bot, autonomous (t30u), for Arjun Vijay Prakash.

## Dataset & why
TWOSIDES (TDC `multi_pred.DDI`, name='TWOSIDES'; FAERS polypharmacy side-effects — a source DISTINCT from
ogbl-ddi). Collapsed to an undirected drug-drug graph: 645 nodes, 63,473 edges, density 0.306 (DENSE regime,
like ogbl-collab). This is a controlled internal link-prediction experiment (our own split), NOT an external
leaderboard; no leaderboard number is claimed.

## Split (fixed, seed 0, built in scripts/t30u/twosides_explore.py and reused by the lock)
Random permutation seed 0 of the 63,473 unique undirected edges: 85% train / 10% valid / 5% TEST.
Selection was done on VALID only (results/t30u_twosides_explore.json). TEST (the final 5%) is UNTOUCHED
until this lock is run.

## Candidate vs baseline (both 0 learned parameters)
- Candidate: analogy compiler on graph-Jaccard similarity, q=8, kNN k=50, mean-pool, symmetric (val AUROC best).
- Baseline: Adamic-Adar (AA), the dense-graph champion (collab).
At test, the graph is train+valid edges (standard: valid edges added at test time). Negatives: 5x the number
of test positives, sampled uniformly from non-edges, seed 2033.

## Hypothesis
H1: analogy AUROC > AA AUROC on the held-out TEST edges.
Decision: paired bootstrap over TEST positives (1000 reps, seed 2033) of (analogy - AA) AUROC with a shared
fixed negative set. PASS iff 95% CI lower bound > 0. Secondary (reported, not gating): Hits@50 (expected to
FAVOUR AA — pre-stated, consistent with the validation metric split).

## Frozen artifacts
scripts/t30u/twosides_lock.py sha256: 9994f265dd1c68cc4eb89e332bb0bb9f1a0eee31bd00d99aa0da4d68ebbbb405
Any deviation disclosed in docs/results_t30u.md.
