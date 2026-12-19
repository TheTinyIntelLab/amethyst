# CONF-BIOKG-FULL (t39u): the full ogbl-biokg (all 51 relations, incl. the `function` entity type) through the official OGB Evaluator. Locked 2026-12-04 18:19 IST BEFORE the test split was scored on the 6 newly included relations.
Scripts: scripts/t39u/official_biokg.py sha256 37407eda85ef4c7b2d2bb0dd762e0cdc0e7287b74bbb416086eb4745ec336288 (run `official_biokg.py test all`); scripts/t39u/biokg_full_analyze.py sha256 a895bc4b446e1e6bd41125480c0839981d13113e413e3d57c80d3d5084952d58 (run `biokg_full_analyze.py test all`).
## Question
Does the multi-relational win (CONF-BIOKG, 45-relation CPU slice) hold on the FULL, leaderboard-comparable ogbl-biokg, which includes the `function` type (function–function 1.43M and protein–function 0.78M train edges) and the 4 tiny drug–drug relations?
## Fixed method (no selection; the recipe already locked in t36u)
typed-kg = DEFAULT (Jaccard, q=2, top-50 ties kept, mean-pool, float32 +1e-9, self kept in kNN = biokg lock semantics), per relation on A_r (graph = official TRAIN), plus F(h,t)+F(t,h) on same-type relations whose train adjacency is symmetric (t36u CONF-ABLATE-BIOKG add_sym). Baselines: per-relation AA, CN, RA. Also reported: DEFAULT without sym, and q4k50.
## Protocol
Official split files (biokg.zip, fetched 2026-12-03) and official 500 head + 500 tail negatives. Tail-batch on A_r, head-batch on A_rᵀ. MRR = mean of the official `Evaluator('ogbl-biokg')` mrr_list over all ranked queries of all 51 relations.
## Validation dry run (feasibility only; config was already fixed)
results/t39u_official_biokg_valid_all.json: 325,772 queries, 1,593 s, peak ~3 GB. Val MRR typed-kg 0.8052, AA 0.6150, RA 0.6841.
## Hypotheses (Holm over H1–H2, alpha .05; paired bootstrap over ranked queries, 1000x, seed 0)
- H1: typed-kg MRR > per-relation AA (full 51 relations).
- H2: typed-kg MRR > per-relation RA (the strongest 0-param baseline).
- Descriptive only (no test): placement vs the OGB leaderboard (fetched 2026-12-04; all entries are trained, 94M–849M params). Function-subset and non-function-subset MRR. Relations won vs AA.
Reported whatever the outcome.
