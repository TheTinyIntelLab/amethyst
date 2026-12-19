# Preregistration: CONF-COLDFIX (t36u) — one principled cold-start fix: degree-aware fallback

Status: LOCKED before test access (DisGeNET per-query test rows and biokg ablation test rows not yet generated).

## Fix and selection (validation only; results/t36u_coldstart_select.json)
FIX: if the query node's degree d (in the input graph) < tau, rank candidates with heuristic h; else DEFAULT
(J^2, top-50, mean-pool). High-degree queries are unchanged BY CONSTRUCTION. Valid for per-query ranking only
(scores of h and DEFAULT live on different scales; pooled global metrics are out of scope).
Grid h in {AA,RA}, tau in {2,4,8,16,32,64}; pre-stated maximin rule over {DisGeNET, miRTarBase, biokg} val MRR gain.
SELECTED: **AA, tau = 2** (i.e. fall back to AA only for degree-1 queries). Val gains: DisGeNET +0.0058, miRTarBase
+0.0013, biokg -0.0001 (biokg has NO low-degree deficit vs AA on val: DEFAULT >= AA in every degree bucket, so the
maximin rule is forced to a near-no-op). Noted honestly: a bipartite-only rule would have picked RA|8; it is
evaluated on test as EXPLORATORY only and cannot be claimed.

## Hypotheses (TEST)
- PRIMARY (Holm over 3, one-sided paired bootstrap over queries, 1000x seed 0): MRR(FIX) > MRR(DEFAULT) on DisGeNET,
  miRTarBase, biokg (RAND / official negatives). WIN iff all three pass; otherwise sharpened negative.
- SECONDARY: low-degree subset FIX vs DEFAULT; FIX vs AA, RA; HuRI no-harm (unipartite) check.
- Expected from val: DisGeNET pass, miRTarBase marginal, biokg fail -> NOT a win.
- Independence caveat: miRTarBase and HuRI test rows are the t35u CONF-HARDNEG rows (sha256 below) that motivated
  this fix in the t35u cold-start drill; DisGeNET (fresh, CONF-HARDNEG2 RAND rows) and biokg (fresh run) are clean.

## Frozen inputs (sha256)
- scripts/t36u/coldstart_select.py: 8b654f5b76ae4f52de9dca1886e54257f8b521dc2a4c6c6eb6f946951350af75
- scripts/t36u/coldfix_analyze.py: 15d972c9efc0878a27ea444ffa20aa39c35e4a1fd1295b1712322ad6ee7c070f
- results/t36u_coldstart_select.json: 9c982dd8ec464106bce8e0ff7ec64d4c87cdbbcbc4d07859d313689805275cbd
- results/t35u_hardneg_rows.json: 21ce05f84ae4c2f90efeb240ed545c567dea1771a51dd6ffdde2e1466959a447
- row producers: scripts/t36u/hardneg2.py 1ef5ef36b3a5c9d54551cd1cd1bd82e42bc39b58266d9c41506759b83627dedc,
  scripts/t36u/biokg_ablate.py d0d1b4262ed6beb554925f62a1a30936c417efade2573a0cf5cbffd32fcd83d4
- common.py (t35u): 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py (t35u): b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py (t35u): 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
