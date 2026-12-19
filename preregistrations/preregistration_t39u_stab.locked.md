# STAB (t39u) — split/seed stability of the headline link-prediction numbers. Locked 2026-12-04 17:26 IST BEFORE any resplit test data was scored.
Script: scripts/t39u/stability.py sha256 1fefeea6fe10e9d69191f13a857f1c3d966b4d26403c106f9f9bc64f67793a4a
## Question
Are the locked single-split numbers on our own 85/10/5 splits (HuRI, TWOSIDES, DisGeNET, miRTarBase, DrugBank) stable across random splits and negative draws, or one lucky split?
## Design (no selection; every config fixed from earlier locks)
- Resplit seeds s=0..5. s=0 reproduces the locked split + negatives exactly (sanity check: must equal the t35u CONF-DEFAULT / original lock numbers). s=1..5 are new splits (permutation seed s) with negative seed = locked seed + 1000*s.
- Graph = train+valid, positives = test, 5 random negatives per positive (uni/bipartite), 50 relation-preserving tail-corruption negatives (DrugBank, the locked one-orientation filter kept for comparability).
- Methods: DEFAULT (J q2 k50), TUNED (each graph's locked config), AA, CN, RA. Metric = each graph's locked primary (HuRI/TWOSIDES AUROC, DisGeNET/miRTarBase Hits@20, DrugBank AUROC); secondaries reported.
## Reported
mean ± sd (sample sd, ddof=1) over s=1..5 for every method/metric; the s=0 value next to it.
## Pre-stated criteria
- S1 (stability): DEFAULT > AA on the primary metric in **all 5** new resplits for each graph (5 graphs; pass per graph).
- S2 (no lucky split): the locked s=0 DEFAULT primary lies within mean ± 2 sd of s=1..5.
- ogbl-ddi and ogbl-biokg have fixed official splits and deterministic 0-param scorers (sd over training seeds = 0 by construction); for them only a bootstrap sd over test queries (1000×, seed 0) is reported, labelled as such. No pass/fail.
- This is a robustness check, not a new accuracy claim. Results are reported whatever they are.
