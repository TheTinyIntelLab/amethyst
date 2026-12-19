# Pre-registration CONF-TDC2: literature-inspired multi-fingerprint / tiny-reader upgrade of the NAL analogy compiler on TDC ADMET (locked before test)

Locked 07:35 IST, 2026-11-27. No test predictions have been computed for these new methods. Selection used validation splits only (results/t22u_tdc_lit_val.txt, seeds 1-5).

## Frozen candidate set (scripts/t22u/tdc_lock2.py)
All candidates use official TDC protocol: seeds 1-5, train on that seed's train split, evaluate on the fixed scaffold test set; mean ± std.
- ANA_q8 (0 params): Morgan r=2 2048-bit Tanimoto analogy, q=8, mean-pool (the q=8 member of the CONF-TDC family).
- ENS_rev4fp_q8 (0 params): equal average of four q=8 analogies, from Morgan, Avalon (512-bit), MACCS (167-bit), and ErG (cosine). MapLight-inspired multi-fingerprint evidence (Notwell & Wood, arXiv:2310.00174), pooled by revision-style averaging rather than CatBoost.
- MULTI_avg4_q8 (0 params): one analogy on the average of those four similarities, q=8.
- TINY4_ana_lwr_mapl_desc (5 params): Ridge (regression) or logistic (classification) on four leave-self-out train tokens: Morgan ANA_q8, locally-linear regression at Tanimoto=1, MapLight-style 3-fingerprint analogy (Morgan+Avalon+ErG), and cosine-kNN in a 36-descriptor RDKit space. StandardScaler + Ridge(alpha=1) / LogisticRegression(max_iter=3000).

## Per-task selection (locked now; best mean validation score among the four)
caco2_wang TINY4; hia_hou ENS_rev4fp_q8; pgp_broccatelli TINY4; bioavailability_ma TINY4; lipophilicity_astrazeneca TINY4; solubility_aqsoldb TINY4; bbb_martins TINY4; ppbr_az TINY4; vdss_lombardo MULTI_avg4_q8; cyp2c9_veith TINY4; cyp2d6_veith TINY4; cyp3a4_veith TINY4; cyp2c9_substrate_carbonmangels ANA_q8; cyp2d6_substrate_carbonmangels ENS_rev4fp_q8; cyp3a4_substrate_carbonmangels MULTI_avg4_q8; half_life_obach ANA_q8; clearance_hepatocyte_az ENS_rev4fp_q8; clearance_microsome_az TINY4; ld50_zhu TINY4; herg TINY4; ames ENS_rev4fp_q8; dili MULTI_avg4_q8.

## Hypotheses (scripts/t22u/tdc_lock2.py then scripts/t22u/tdc_lock2_analyze.py)
- PRIMARY: for each of the 22 tasks, the selected model is better than the locked CONF-TDC test mean (Welch one-sided, n=5 vs 5, using the published CONF-TDC mean ± std in results/conftdc_analysis.txt). Holm across 22 tasks at α .05. A "beats CONF-TDC" claim is made only for Holm-passing tasks.
- SECONDARY (descriptive): official TDC leaderboard rank of the selected model per task, using the snapshot saved 2026-11-27 in data/bench/tdc_lb/tdc_admet_leaderboards.csv; comparison with MapLight / MapLight+GNN / Chemprop / MiniMol numbers from that snapshot; honest losses vs the top entries.
- No test tuning; no script edits after the hash.

## Disclosed validation findings (not test)
TINY4 beat ANA_q8 on 17/22 validation tasks and was the overall best method on 12/22. ENS_rev4fp_q8 had the best mean rank among 31 ideas (5.41 vs ANA_q8 6.91). Standalone locally-linear regression at Tanimoto=1, motivated as a fix for range compression, failed (mean rank ~22) and is not in the candidate set except as one token of TINY4.

## Hashes (sha256)
d06385548d6749258ce99f876f1156f532d8e5749a0edc41daf9885396748162  scripts/t22u/tdc_lock2.py
0553c356a4c64f53d6e9d713a8b55a7b95acdbbe68450df785d44f49e6688a24  scripts/t22u/tdc_lock2_analyze.py
7c4cc44cf63f4c1387ce11ac1dd09082c0439054b22092fe998684766572407a  /workspace/ngta-notes/data/bench/tdc_lb/tdc_admet_leaderboards.csv
