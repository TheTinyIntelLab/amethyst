# Preregistration: CONF-DEFAULT + CONF-ABLATE (t35u) — robust single default and essential components

Status: LOCKED before any t35u test access. All selection on VALIDATION (results/t35u_landscape_*.json).

## Data (sources, fetch dates)
ogbl-ddi and ogbl-collab: OGB, https://ogb.stanford.edu (fetched 2026-11-27). HuRI, TWOSIDES, DisGeNET, miRTarBase,
DrugBank: PyTDC multi_pred, https://tdcommons.ai (fetched 2026-12-03). ogbl-biokg: https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip
(fetched 2026-12-03; CONF-BIOKG slice, 45 relations). Splits/negatives identical to the earlier locks
(seed-0 85/10/5 for TDC graphs, official splits for OGB); test graph = train+valid (ogbl-ddi and biokg: train).

## Selection already done on validation (pre-stated rule in scripts/t35u/landscape_val.py)
Common grid q∈{1,2,4,8,12,16} × k∈{10,25,50,100}; retained gain r = (m − m_AA)/(m_best − m_AA);
DEFAULT = argmax min-over-7-graphs r → **Jaccard, q=2, k=50, mean-pool** (min r 0.833, mean 0.915).

## Methods on TEST
DEFAULT (lock semantics float32, +1e-9) and DEFAULT_f64pure (eps-free); TUNED = each graph's earlier locked config;
AA, CN, RA. Ablations at DEFAULT (6 small graphs only; biokg ablations skipped for CPU budget): q1 (no sharpening),
noKNN (k=all), maxpool, simCN (raw CN similarity), uniformW (equal weights within top-k), noSym (unipartite only).

## Metrics
Each graph's locked primary: ogbl-ddi Hits@20, HuRI AUROC, TWOSIDES AUROC, DisGeNET Hits@20, miRTarBase Hits@20,
DrugBank pooled AUROC, biokg official MRR. Per-positive metric vectors; paired bootstrap over test positives
(biokg: ranked queries), 1000×, seed 0, negatives fixed (for DrugBank this differs from the t33u lock, which also
resampled each positive's negatives; stated). One-sided p = P(boot diff ≤ 0).

## Hypotheses
- H1 (PRIMARY, Holm over 7 graphs): DEFAULT > AA on the primary metric. Claim "robust default beats AA everywhere"
  only if all 7 pass; otherwise report the count.
- H1b (Holm over 14): DEFAULT > CN and DEFAULT > RA.
- H2 (descriptive): cost of the default = TUNED − DEFAULT, with CI.
- H3 (ablation family, Holm over all ablation tests): a component is ESSENTIAL if DEFAULT > ablation is
  Holm-significant on ≥4 of the 6 graphs; HARMFUL if the ablation is better with 95% CI excluding 0 on ≥2 graphs.
- H4 (precision): |DEFAULT − DEFAULT_f64pure| reported; DEFAULT is "precision-robust" if every CI contains 0 or
  |diff| < 0.002.
No re-tuning on test. Negatives reported as found.

## Frozen scripts (sha256, scripts/t35u/)
- robust_lock.py: 37dce87be182ec9504c451ab89648c42d15dd28aebf0c8a316cdff11de8a78e1
- robust_lock_biokg.py: 6bff71586345d6d6150a16fe7d9ac620d5e0deba29eedfe21a475ac495a4f12e
- common.py: 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py: b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py: 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
- collab_common.py: 74aa0d7d693b4a7ec2b57be1a2ee151f1f214627a0145367386199eebcd7afb1
Exploratory inputs (validation-only, already run): landscape_val.py, biokg_grid_val.py, fix_bip_val.py, fix_collab_val.py, precision_audit.py.
