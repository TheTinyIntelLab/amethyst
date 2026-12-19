# Preregistration CONF-COLLAB (t29u) — 3-path stacker beats Adamic-Adar on ogbl-collab

**Date:** 2026-12-02 (Asia/Kolkata). **Status:** locked before any test-set scoring.

## Hypothesis
A 6-parameter logistic stacker that adds a 3-path (A^3) motif feature to the classic neighbourhood heuristics
beats Adamic-Adar on the ogbl-collab test set (OGB Hits@50). Overturns the t28u "AA is the ceiling" negative.

## Method (frozen)
Features per candidate edge, from the current input graph A: [log1p CN, log1p AA, log1p RA, Jaccard,
log1p(3-path count = (A^3)_{ij})]. Stacker = StandardScaler + LogisticRegression(max_iter=2000), trained on
120,000 random train-edge positives + 120,000 random node-pair negatives (numpy default_rng seed 0), features
from the SAME input graph. 6 learned parameters. Baseline = Adamic-Adar (0 params), same input graph.

## Selection (validation only; results/t29u_collab_robust.json)
Over 5 training seeds the stacker scored val Hits@50 0.6351-0.6384 (mean 0.6371) vs AA 0.6301 — a robust
+0.005..+0.008 margin. Prereg fixes training seed 0 (conservative, its val 0.6351).

## Test & decision
OGB ogbl-collab protocol: at test the validation edges are added to the input graph (both methods). Metric OGB
Hits@50. Statistic: paired bootstrap over test positives (1000x, seed 2030), Hits@50(stack) - Hits@50(AA),
each method using its own fixed K-th negative threshold. PASS iff the 95% CI lower bound > 0. Single comparison.
Reference (descriptive): OGB ogbl-collab board, Hits@50, fetched 2026-12-02
https://ogb.stanford.edu/docs/leader_linkprop/ (AA test 0.6417 0p; AA+EdgeProposalSet 0.6548; BUDDY 0.6572
1.18M; HyperFusion 0.7129 1.06B).

## Scripts (frozen)
scripts/t29u/collab_lock.py sha256 2da3bf1f79838311a2b5df0ab5171a97dbd02f8073c6b29bea69c33734d88c0f; analysis scripts/t29u/collab_lock_analyze.py. No edits after hashing.
