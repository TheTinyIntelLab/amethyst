# Preregistration: CONF-COLLABFIX (t35u) — fixing the ogbl-collab loss

Status: LOCKED before test access. Data: ogbl-collab (OGB, https://ogb.stanford.edu, fetched 2026-11-27), official
split and negatives, OGB collab protocol (test graph = train+valid), Hits@50.

## Mechanism and selection (validation only, results/t35u_fix_collab_val.json)
46.5% of test positives (46.7% of valid) are repeat collaborations already in the input graph, vs 0.01% of negatives.
The compiler zeroes self-similarity and so discards this direct evidence. NAL-grounded fix: revise direct +
analogical evidence (self in the evidence set with J=1). Pre-listed candidates C1–C3; rule = best val Hits@50, proceed
iff > AA on val. Selected **C2 = Jaccard^2 over 2-hop, k=all, + self, mean-pool, symmetric** (val 0.6311 vs AA 0.6301;
NOTE the same-information baseline AA+direct scored 0.6417 on val).

## Hypotheses (TEST)
- H1 (PRIMARY): Hits@50 C2 > AA. H2: C2 > AA+direct (existing edge first, then AA).
  Holm over {H1,H2}; one-sided paired bootstrap over test positives, negatives fixed, 1000×, seed 0.
- Secondary: C0 (default recipe, zero-diag, k50), CN, RA. If H1 passes but H2 fails, the honest reading is that
  the collab gap is about the direct-evidence channel, not analogy per se.

## Frozen scripts (sha256, scripts/t35u/)
- fix_collab_lock.py: 1a71d1a6c7a6f1a5ef430367a283627dc41cb2777c92b31e31a81d0833a4e071
- common.py: 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py: b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py: 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
- collab_common.py: 74aa0d7d693b4a7ec2b57be1a2ee151f1f214627a0145367386199eebcd7afb1
Exploratory inputs (validation-only, already run): landscape_val.py, biokg_grid_val.py, fix_bip_val.py, fix_collab_val.py, precision_audit.py.
