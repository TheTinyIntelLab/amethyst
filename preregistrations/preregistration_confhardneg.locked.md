# Preregistration: CONF-HARDNEG (t35u) — does the win survive harder negatives?

Status: LOCKED before test access. Graphs: HuRI, miRTarBase, DrugBank (TDC, https://tdcommons.ai, fetched 2026-12-03),
ogbl-biokg CONF-BIOKG slice (https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip, fetched 2026-12-03).
Splits identical to the earlier locks; test graph = train+valid (biokg: train, lock semantics).

## Protocol
Each test positive yields queries in both directions (biokg: tail corruption on A_r, head corruption on A_r^T).
Per query, three candidate sets, filtered against ALL known positives (all splits) and the query node:
- RAND: 50 uniform (biokg: the 500 official negatives, reference);
- DEG: up to 50 from the true answer's degree decile (degree in the input graph, candidate side) — removes the
  popularity shortcut;
- STRUCT: up to 50 with CN-heuristic score > 0 for the query (inside the heuristics' own support; hardest).
Sets with < 10 candidates → query skipped for that type. Seeds 3035 (TDC) / 3036 (biokg).
Methods: TUNED (each graph's locked config: HuRI q4k50, miRTarBase q12k10, DrugBank q8k50, biokg q4k50), DEFAULT
(q2k50), AA, CN, RA. Per-query reciprocal rank (ties 0.5), Hits@1, Hits@10.

## Hypotheses
- PRIMARY (Holm over 8 = 4 graphs × {DEG, STRUCT}): MRR(TUNED) − MRR(AA) > 0, one-sided paired bootstrap over
  queries (1000×, seed 0). "Win survives hard negatives" iff all 8 pass; any failure is reported as a caveat.
- Secondary: RAND reference; DEFAULT vs AA; TUNED vs CN and RA; Hits@1/@10.
- EXPLORATORY (labelled, no claim): degree-bucket map by query-node degree (0,1,2-3,4-7,8-15,16-31,32-63,64+).

## Frozen scripts (sha256, scripts/t35u/)
- hardneg_lock.py: 56f6a670e5a9efe0da6192de65f325df53366a7b40f87b59ed8e879370ab91ed
- hardneg_lock_biokg.py: 861da49219966fce50d2c80b3b9c8ef62880c859c12711fa0cc70184d3b3c720
- hardneg_analyze.py: 8e06ea10bd03c4bd1c15a5c541fecd8ac112101dbecfd4c4a2fcce82002f1b37
- common.py: 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py: b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py: 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
- collab_common.py: 74aa0d7d693b4a7ec2b57be1a2ee151f1f214627a0145367386199eebcd7afb1
Exploratory inputs (validation-only, already run): landscape_val.py, biokg_grid_val.py, fix_bip_val.py, fix_collab_val.py, precision_audit.py.
