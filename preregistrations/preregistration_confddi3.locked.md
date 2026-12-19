# Pre-registration CONF-DDI3: z-score ensemble of the kNN analogy compiler with a 2-hop similarity mix, on ogbl-ddi (locked before test)

Locked 07:35 IST, 2026-11-27. Test Hits@20 for the NEW config has not been computed. Validation-only selection: results/t22u_ddi_lit_val.txt, results/t22u_ddi_lit_val2.txt.

## Config (selected on validation; 0 learned params)
NEW = z-score average of two parameter-free analogy scores, computed on the TRAIN graph only:
1. Jaccard^8 similarity, kNN evidential horizon k=20, mean-pool (NAL revision frequency), symmetric sum f+f.T. This is the locked CONF-DDI2 compiler (val Hits@20 0.6963; locked test 0.6823).
2. The same compiler, but with similarity = 0.75 * Jaccard + 0.25 * cosine of the rows of (A + 0.5 A^2). Motivated by higher-order neighbourhood features in Neo-GNN and BUDDY (Wang et al., arXiv:2302.00890, §3; Chamberlain et al. 2023). Val of this component alone was 0.6936; z-averaging it with (1) raised validation Hits@20 to 0.7038 (best among the t22u literature sweep).

Z-score: (S - mean(S)) / std(S) with PyTorch's default torch.std (unbiased=True), mean and std over the full N x N matrix. Final score = z(S1) + z(S2).

Comparators recomputed in the same script: CONF-DDI2 jac8k20; Common Neighbor; Adamic-Adar.

## Hypotheses (one test evaluation; scripts/t22u/ddi_lock3.py --test; analysis scripts/t22u/ddi_lock3_analyze.py)
- PRIMARY: NEW test Hits@20 > jac8k20 test Hits@20. CI via paired bootstrap over test POSITIVE edges (1000 reps, seed 2027; each config keeps its own fixed negative-threshold); PASS if the 95% CI of the difference excludes 0 and NEW > jac8k20.
- SECONDARY (descriptive): vs Common Neighbor and Adamic-Adar; official OGB leaderboard placement (https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-ddi, fetched 2026-11-27) with parameter counts. Paper numbers used only where I read them: NCN 0.8232 ± 0.0610 (1,412,098 params), BUDDY official 0.7654 ± 0.0459 (2,712,931 params), ELPH 0.7704 ± 0.0582 (2,910,817 params), PLNLP 0.9088 ± 0.0313 (3,497,473 params), AA official 0.1861, CN official 0.1773. NCNC 84.11 ± 3.67 is from Wang et al. Table 2, not the official board (no NCNC row when fetched). RA 27.60 is from the same table, not an official-board row.
- No test tuning; no script edits after the hash.

## Hashes (sha256)
44cdace455c936047cfc445d125b157d3f4af07afffac68a7725a3c5e314cbdd  scripts/t22u/ddi_lock3.py
46e12a09bc2ac97a636c68cda35acdf0cde3d9c3ff9371ccf81eff18f8ff74d4  scripts/t22u/ddi_lock3_analyze.py
869644657fbeaeb446b1b259b2c16578a153585c718c570907ced967d05f97d0  scripts/t19u/ddi_common.py
