# Preregistration: CONF-HARDNEG2 (t36u) — hard negatives on DisGeNET and TWOSIDES

Status: LOCKED before test access. Data: DisGeNET (GDA) and TWOSIDES (DDI) via PyTDC (https://tdcommons.ai, fetched
2026-12-03), splits identical to CONF-DISGENET / CONF-TWOSIDES (seed-0 85/10/5), test graph = train+valid.
Protocol = t35u CONF-HARDNEG unchanged (both query directions; RAND / DEG-decile / STRUCT=CN>0 negative sets of
<=50, filtered vs all known edges, <10 -> skipped), sampling seed 3037.
Methods: TUNED = locked configs (DisGeNET J q4 k50; TWOSIDES J q8 k50), DEFAULT (J q2 k50), AA, CN, RA.

## Hypotheses (TEST)
- PRIMARY (Holm over 4, one-sided paired bootstrap over queries, 1000x, seed 0): MRR(TUNED) > MRR(AA) under DEG and
  under STRUCT, each graph.
- SECONDARY: RAND reference; margin retention = (TUNED-AA under DEG)/(TUNED-AA under RAND) (t35u biokg ~0.4);
  DEFAULT vs AA; TUNED vs CN/RA; Hits@1/@10. EXPLORATORY: degree-bucket map.
- IMPORTANT, pre-stated from the validation dry run (results/t36u_hardneg2_analysis_val.json): on DisGeNET the
  compiler already LOSES to AA/RA in per-query MRR even under RAND (val -0.050), so the DisGeNET primaries are
  expected to FAIL. That would not contradict CONF-DISGENET (pooled global Hits@20/AUROC) — it says the DisGeNET win
  is a global-ranking win, not a per-query (which-disease-for-this-gene) win. TWOSIDES expected to pass.

## Frozen scripts (sha256)
- scripts/t36u/hardneg2.py: 1ef5ef36b3a5c9d54551cd1cd1bd82e42bc39b58266d9c41506759b83627dedc
- scripts/t36u/hardneg2_analyze.py: d661fda8ed5aa679ab84bb5c69e20c9854f564814477694ffc37e694da903501
- common.py (t35u): 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py (t35u): b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py (t35u): 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
