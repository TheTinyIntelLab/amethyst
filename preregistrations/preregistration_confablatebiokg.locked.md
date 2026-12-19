# Preregistration: CONF-ABLATE-BIOKG (t36u) — which compiler components carry the win at scale on a typed KG

Status: LOCKED before test access. Data: ogbl-biokg official random split (https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip,
fetched 2026-12-03), FULL CONF-BIOKG slice (45 relations, no `function` entity, >=500 train edges; no sub-slicing —
the val run took 193 s). Protocol identical to CONF-BIOKG/CONF-DEFAULT-biokg: graph = train, official 500 head/tail
negatives, tail corruption on A_r + head corruption on A_r^T, ties 0.5, MRR over both directions.

## Variants (no selection; the t35u CONF-ABLATE set transplanted to biokg + two biokg-specific items)
DEFAULT (J^2, top-50, mean-pool, self included = lock semantics); abl_q1; abl_noKNN; abl_maxpool; abl_simCN;
abl_uniformW; abl_zeroSelf (self-similarity zeroed — the t35u-noted lock detail); add_sym (s(h,t)=F(h,t)+F(t,h)
on the 41 same-type relations, all with symmetric train adjacency; the biokg lock has no symmetrisation, so the
"symmetrise" component is tested by ADDING it). Exact definitions: scripts/t36u/biokg_ablate.py docstring.

## Hypotheses (TEST)
- PRIMARY (Holm over 7, one-sided paired bootstrap over ranked queries, 1000x, seed 0):
  component X essential <=> MRR(DEFAULT) > MRR(abl_X), X in {q1, noKNN, maxpool, simCN, uniformW, zeroSelf};
  symmetrisation helps <=> MRR(add_sym) > MRR(DEFAULT).
- "Same story as t35u" iff J^q (q1), graded weights (uniformW), mean-pool (maxpool) and the Jaccard
  normalisation (simCN) are all essential AND add_sym helps. noKNN and zeroSelf are reported either way.
- SECONDARY: each variant vs AA and RA (does the baseline win survive the ablation); Hits@1.
- Validation dry run (results/t36u_biokg_ablate_analysis_val.json) already showed: all five components essential,
  zeroSelf null (diff ~0), add_sym +0.0097. Pre-stated expectation: the same on test.

## Frozen scripts (sha256)
- scripts/t36u/biokg_ablate.py: d0d1b4262ed6beb554925f62a1a30936c417efade2573a0cf5cbffd32fcd83d4
- scripts/t36u/biokg_ablate_analyze.py: 155ba5b1976464baa399bd421f817d0c954dd5384014917d870578f29bd2aff4
- common.py (t35u): 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py (t35u): b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py (t35u): 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
