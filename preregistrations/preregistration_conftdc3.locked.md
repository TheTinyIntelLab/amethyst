# Preregistration CONF-TDC3 (t28u) — Amethyst-ADMET expanded-feature TINY stackers

**Date:** 2026-12-02 (Asia/Kolkata). **Status:** locked before any test-set scoring.

## Hypothesis
A new per-task method selection (expanded fingerprint/descriptor TINY stackers) beats the CONF-TDC2 frozen
selection on the official TDC ADMET **test** splits, on the tasks where it was changed.

## Candidate methods (frozen; scripts/t28u/tdc_methods.py sha256 1ff965e24e92f5f71e95e44d2a916cdfc744217a74e1c0a1479ae6b5b4c03b24)
0-param: ANA_q8, ENS_rev4fp_q8, MULTI_avg4_q8. Stackers (StandardScaler + LogisticRegression/Ridge(alpha=1)
on leave-self-out analogy/LWR features, q=8, full-kNN): TINY4 (5p), TINY6ap (+count-Morgan,AtomPair; 7p),
TINY6ft (+FCFP,TopoTorsion; 7p), TINY8 (+all four; 9p), TINYbig (10 analogies + Morgan-LWR; 12p).
Feature bank: Morgan2048, MACCS167, Avalon512, ErG315, 36 RDKit descriptors, count-Morgan, FCFP, AtomPair,
TopoTorsion, RDKitFP (scripts/t28u/tdc_feats.py sha256 2125204f07c2eb6678184b58dc782f00d3e64a06253d73efe59fcdeaf73f87a8).

## Selection rule (validation only; already executed, frozen)
For each task, mean validation score over seeds 1–5 on the valid split (results/t28u_tdc_explore.json).
Adopt the best-val candidate ONLY if it beats the CONF-TDC2 method by >= 0.003 (abs, metric-oriented);
otherwise keep the CONF-TDC2 method. Resulting NEW_SELECT frozen in results/t28u_new_select.json
(sha256 e0698aa368d33a58779554d5c028b90f5085425da35324ee50409fda08a6b18b). Changed tasks (13): caco2_wang, hia_hou, bioavailability_ma, lipophilicity_astrazeneca,
solubility_aqsoldb, ppbr_az, cyp2c9_veith, cyp2d6_veith, cyp3a4_veith, clearance_microsome_az, ld50_zhu,
ames, dili.

## Test & decision
- Official TDC admet_group protocol: seeds 1–5, default split, fixed scaffold test. Per-task metric fixed by TDC.
- For each CHANGED task: paired bootstrap over test molecules (1000 resamples, seed 2028), statistic =
  seed-averaged metric(NEW) − metric(OLD), oriented so positive = improvement.
- Holm correction across the 13 changed tasks (alpha=.05, one-sided H1: NEW better). A task PASSES if its
  Holm-adjusted bootstrap CI excludes 0 in the improvement direction.
- OLD method is recomputed in the same run and must reproduce CONF-TDC2 test means (sanity check).
- Leaderboard reference (descriptive): TDC ADMET board snapshot in reference/data_manifest/tdc_admet_leaderboards.csv
  (fetched 2026-11-27); re-fetch https://tdcommons.ai/benchmark/admet_group/ for current ranks.

## Scripts (frozen)
scripts/t28u/tdc_lock.py sha256 4e4e17606e015015018d01a74b30cc203a26a52b3ab31d0ee5b991d425099b74; tdc_methods.py 1ff965e24e92f5f71e95e44d2a916cdfc744217a74e1c0a1479ae6b5b4c03b24; tdc_feats.py 2125204f07c2eb6678184b58dc782f00d3e64a06253d73efe59fcdeaf73f87a8;
analysis scripts/t28u/tdc_lock_analyze.py (bootstrap+Holm). No edits after hashing.
