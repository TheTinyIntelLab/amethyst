# Pre-registration CONF-TDC: does a 0–14-parameter NAL analogy compiler beat ≥100k-parameter published models on the TDC ADMET group? (locked before any test-set evaluation)
Locked 00:05 IST, 2026-11-27. No test predictions have been computed. Exploration used validation splits only (results/t20u_tdc_explore.txt).

## Method (scripts/t20u/tdc_ana.py test)
- NAL analogy over molecular similarity: Tanimoto on Morgan r=2, 2048 bits, sharpened by the power q, revising training labels.
- ANA has 0 learned params, with q chosen per task on validation (mean over TDC seeds 1–5).
- ANA+R is a linear/logistic reader on 14 tokens (14 params).
- Per task, the tiny model is whichever of ANA / ANA+R has the better mean validation score (pre-specified rule).
- Official TDC protocol: seeds 1–5, train on each seed's train split, evaluate on the fixed scaffold test set; mean ± std.

## Comparators (fixed now)
Every leaderboard entry for the task with published #Params ≥ 100,000, from tdcommons.ai/benchmark/admet_group/<task>/ (saved 2026-11-27 in data/bench/tdc_lb/tdc_admet_leaderboards.csv). Their published mean ± std is assumed to come from 5 runs (TDC requires ≥5).

## Hypotheses
- PRIMARY: for each (task, comparator) pair, H1 is that the tiny model is better (Welch one-sided, n=5 vs 5). Holm across all pairs at α .05. A "tiny beats big" claim is made only for Holm-passing pairs.
- SECONDARY:
  - per-comparator sign test across tasks (mean better vs worse);
  - leaderboard rank of the tiny model per task;
  - honest losses vs the top entries.
- Compute/storage reported: 0–14 learned params; storage = the training fingerprints (the KB), N_train × 2048 bits; inference = one N_test × N_train Tanimoto matrix product.

## Hashes (sha256)
87297fcb904bd9dc0b22a496f2d5ec1c952f472453ed530ba36259f36b7783b3  scripts/t20u/tdc_ana.py
b7c80fda0f9a58ac8a242d561308fc0b4c159168f718eab766a86f2a8f835b10  scripts/t20u/tdc_lock_analyze.py
7c4cc44cf63f4c1387ce11ac1dd09082c0439054b22092fe998684766572407a  /workspace/ngta-notes/data/bench/tdc_lb/tdc_admet_leaderboards.csv
