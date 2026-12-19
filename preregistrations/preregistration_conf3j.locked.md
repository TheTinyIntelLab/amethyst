# Pre-registration CONF3-J: decoupled (cross-validated) weighting in FAM1. Locked 2026-11-26 05:33 IST, BEFORE any CONF3-J run was started (0 of 72 runs exist).
Decided by the researcher (via the supervising agent) after Arjun received the session summary.

**Origin of the hypothesis (disclosed):**
- FAM1_CVt came from EXPLORATORY negfix12 runs (seeds 0-1, 12 runs: geomean .851 of FAM1_BMA, no cosh/synergy run > .994).
- It was also seen in a POST-HOC look at the already-analysed CONF3-H seeds 129/131 (gompertz .29/.62 of FAM1_BMA).
- The pre-set exploratory rule for a *gompertz fix* FAILED (seed-131 gompertz 1.31x SELECTplus2). This test is therefore a test of FAM1_CVt as a *general* improvement, not a gompertz fix.
- In the post-hoc runs FAM1_CVt was 1.12x FAM1_BMA on seed-131 synergy. Hence the synergy-specific harm criterion.
- The analysis script was dry-run once on relabelled seed-0/1 exploratory CSVs, only to check that it executes.

**Method.** FAM1_CVt = the 7 FAM1 candidates (SELECT_rest_ft + mix_rest/rich24/rtwo24/rord24/racc24/rant24 fine-tunes), weighted by w ∝ exp(−125 · (OOF − min OOF)).
OOF = out-of-fold BCE from 5-fold CV over all 625 own labels. Each fold model starts from a sims-only base (no own labels), is fine-tuned on 3 folds, early-stopped on a 4th, and scored on the 5th.
The deployed models are the standard fine-tunes. Comparator: FAM1_BMA (v0.6.0 recipe; in-sample val log-likelihood weights). Both come from the same run (paired).

**Design.** Fresh, never-used seeds 141-148 × 9 mechanisms {antag, max, synergy, prodtop2, count, logsum, top2, cosh, gompertz} = 72 runs.
Script `scripts/negfix12.py SEED GEN negfix12_conf` (N=500 own labels + 125 val, 382-param readers). Metric: zero-shot MSE vs true risk on held-out drugs (`mse_held`); edit slope from EDIT1.

**Criteria (all required; all 72 runs required):**
- CJ1 (primary): geomean per-run ratio FAM1_CVt/FAM1_BMA, run-level bootstrap 95% CI, upper bound < 1.0.
- CJ2 (harm): at most 1 of 9 mechanisms with mean ratio > 1.10.
- CJ3 (harm): synergy mean ratio ≤ 1.10.
- CJ4 (edit): mean slope difference FAM1_CVt − FAM1_BMA ≥ −.03.

**Decision.** If CJ1-CJ4 all pass, v0.6.1 recommends FAM1_CVt as the unknown-mechanism recipe (tests, CHANGELOG, wheel, tarball). Otherwise, no release: log it and document it.
Analysis: `scripts/conf3j_analyze.py` (bootstrap rng seed 7).

Hashes:
238783d117fe1ac89bf20059ab1787e0fa506f60ff0a5d3b856861b02897081c  scripts/conf3j_analyze.py
4b06ab17036fa29fafd19d10dccd645b7dc32ba8f98552c2b68b248e203ffea8  scripts/negfix12.py
93c88ce6a03b3e930e2f5d86fd54f3da2ef019fc7417a476e54c0fbd2e55761f  ngta_ki/bench/worlds.py
a0abe3f3eaa109a12dc527eea2fcc31af0aa7d9b9a5a23b60acd5d24cd1e41ba  ngta_ki/bench/tasks.py
1d7f8fe527cfc09a4943c02d2bb529a2fdf937e2e64b972adbd3b222f247ab87  ngta_ki/model.py
cf98da94bdb9e09b7229afea99022f78b15a2fbb8c9b71e2ef9794f61694df2d  ngta_ki/compilers.py
