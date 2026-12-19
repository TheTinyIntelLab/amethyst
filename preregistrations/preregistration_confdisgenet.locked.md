# PREREGISTRATION CONF-DISGENET (t32u) — analogy compiler on a bipartite gene-disease graph (BOUNDARY TEST)

Date locked: 2026-12-03 (Asia/Calcutta). Author: Grok Bot, autonomous (t32u), for Arjun Vijay Prakash.

## Dataset & why
DisGeNET gene-disease associations (TDC `multi_pred.GDA`). Sparse BIPARTITE graph: 7399 genes x 7095 diseases,
52,476 edges, density 0.001. New domain (gene-disease) and new structure (bipartite). Controlled internal
link-prediction experiment (our own split), NOT an external leaderboard; no leaderboard number is claimed.

## Honest framing (this is a BOUNDARY test, not a win claim)
Validation (results/t32u_disgenet_explore.json) shows the two metrics DISAGREE: the analogy compiler WINS
Hits@20 (0.4464 vs AA 0.3598) but LOSES AUROC (0.8256 vs AA 0.8937). We therefore prereg BOTH metrics with no
metric selected to favour the compiler, and report the split as a documented boundary of where the compiler
helps (top-K ranking) vs not (global ranking) on bipartite graphs.

## Split (fixed, seed 0; identical construction in disgenet_explore.py and the lock)
Random permutation seed 0 of the 52,476 unique (gene,disease) edges: 85% train / 10% valid / 5% TEST.
Selection on VALID only. TEST = final 5%, UNTOUCHED until this lock runs. Graph at test = train+valid.
Negatives: 5x the number of test positives, uniform non-edges, seed 2035.

## Candidate vs baseline (both 0 learned parameters)
- Candidate: analogy compiler, gene-gene Jaccard similarity (shared diseases), q=4, kNN k=50, mean-pool,
  propagated through the bipartite adjacency B: score(g,d)=((W_gg@B)/sum W_gg)[g,d]. (val-best on both metrics)
- Baseline: Adamic-Adar kernel propagated through B: score(g,d)=((B·diag(1/log deg_d)·Bᵀ)@B)[g,d].

## Hypotheses (both prespecified, Holm across the 2)
H1: analogy Hits@20 > AA Hits@20 on TEST.   H2: analogy AUROC > AA AUROC on TEST.
Decision per metric: paired bootstrap over TEST positives (1000 reps, seed 2035), Holm across the 2 metrics;
a metric PASSES iff its Holm-adjusted 95% CI lower bound > 0. We expect H1 PASS, H2 FAIL (boundary).

## Frozen artifacts
scripts/t32u/disgenet_lock.py sha256: 13f381a9f0d5ab2311267ef6e1578f0fcd47bfc429ef3998fdfd060ee9468512
Any deviation disclosed in docs/results_t32u.md.
