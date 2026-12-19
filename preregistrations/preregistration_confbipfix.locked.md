# Preregistration: CONF-BIPFIX (t35u) — fixing the bipartite-AUROC boundary

Status: LOCKED before test access. Data: DisGeNET, miRTarBase (PyTDC, https://tdcommons.ai, fetched 2026-12-03),
splits and negatives identical to CONF-DISGENET/CONF-MIRTAR (seeds 2035/2036), test graph = train+valid.

## Mechanism and selection (validation only, results/t35u_fix_bip_val.json)
Landscape showed kNN truncation zero-floors most candidate pairs → ties at 0 → weak GLOBAL AUROC. Five
candidates pre-listed in scripts/t35u/fix_bip_val.py; pre-stated rule (beat AA on val AUROC AND Hits@20 on both
graphs, then max-min margin) selected **B1 = Jaccard^2, no kNN truncation (k=all), pure mean-pool (float64,
eps-free)**. Runner-up B3 (NAL frequency lower bound w+/(w+1)) is not tested.

## Hypotheses (TEST)
- PRIMARY (Holm over 4, one-sided paired bootstrap over test positives, 1000×, seed 0): B1 > AA on AUROC and on
  Hits@20, for each of DisGeNET and miRTarBase. "Boundary fixed" iff all 4 pass.
- SECONDARY: AUROC non-inferiority vs AA (95% CI lower bound > −0.01) per graph — reported separately, never
  relabelled as superiority; B1 vs the earlier locked analogy config; vs CN, RA.
- Descriptive: unipartite side-effect (HuRI, TWOSIDES, symmetrised B1) vs locked analogy and AA.

## Frozen scripts (sha256, scripts/t35u/)
- fix_bip_lock.py: af9d2e75825bb4c7d6d8176410da0f4b4b0fce61cdc9ed6d1bf1925ad5bd172e
- common.py: 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py: b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py: 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
- collab_common.py: 74aa0d7d693b4a7ec2b57be1a2ee151f1f214627a0145367386199eebcd7afb1
Exploratory inputs (validation-only, already run): landscape_val.py, biokg_grid_val.py, fix_bip_val.py, fix_collab_val.py, precision_audit.py.
