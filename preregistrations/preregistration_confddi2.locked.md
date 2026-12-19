# Pre-registration CONF-DDI2: improved parameter-free NAL analogy compiler on ogbl-ddi (locked before test)
Locked 06:26 IST, 2026-11-27. Test Hits@20 for the NEW config has not been computed. Validation-only selection: results/t21u_ddi_ablate.txt, t21u_ddi_knn.txt.

## Config (selected on validation; 0 learned params)
NEW = Jaccard^8 similarity, kNN evidential horizon k=20, mean-pool (NAL revision frequency), symmetric sum. Best validation Hits@20 = 0.6963.
Comparators recomputed in the same script: v0.8 locked cos16_sum (val 0.6624, prior locked test 0.6613); Common Neighbor.

## Hypotheses (one test evaluation; scripts/t21u/ddi_free2.py --test; analysis scripts/t21u/ddi_lock2_analyze.py)
- PRIMARY: NEW test Hits@20 > cos16 test Hits@20. CI via paired bootstrap over test POSITIVE edges (1000 reps; each config keeps its own fixed negative-threshold); PASS if the 95% CI of the difference excludes 0 (and NEW > cos16).
- SECONDARY: NEW vs Common Neighbor; leaderboard placement (descriptive; OGB leaderboard https://ogb.stanford.edu/docs/leader_linkprop/, cited, with param counts).
- No test tuning; no script edits after the hash.

## Hashes (sha256)
0d9d0aaf8b7d2f512367e73473ece8e4bd106fdcfdbcb4cf23649dde07bfc0cc  scripts/t21u/ddi_free2.py
869644657fbeaeb446b1b259b2c16578a153585c718c570907ced967d05f97d0  scripts/t19u/ddi_common.py
b20b31577c641d31894106a59ff7fe836fffa98f90e0a988aee65513c6aa2d3f  scripts/t21u/ddi_lock2_analyze.py
