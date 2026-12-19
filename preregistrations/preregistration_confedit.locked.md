# Pre-registration CONF-EDIT: does editing the knowledge base improve NGTA predictions on REAL outcomes? (locked before the fresh table is built)

Written and locked by the agent at 05:48 IST, 2026-11-26 (box clock), before building or inspecting the fresh outcome table.

## Origin (exploratory, disclosed)
All design choices come from POST-HOC exploration on the already-analysed KI-R2 window (FAERS 2024 baseline → 2025H1 outcome). That work is in results/t15u_a1.txt, t15u_a2.txt, t15u_e_*.txt, t15u_e_all2.txt and t15u_confedit_smoke_kir2.txt.
- The pipeline works: own labels flip on 8,092 pairs, and model logits move in the edit's direction.
- The original E1 (ΔAUPRC on S) was unpowered. Its ceiling is ≈ +.0002 to +.0004, against a CI half-width of ≈ .0004.
- Raw log-loss confounds edit quality with global calibration drift. The KI-R2 test outcome window was 6 months vs 12 in training, so every pair is over-predicted and any upward edit looks harmful.
- The fix adopted here:
  - (a) use a 12-month outcome window matching training;
  - (b) score edits with drift-invariant metrics (an edit-response coefficient, and log-loss after a common recalibration fitted on unchanged pairs).
- The smoke run of the locked analysis on the exploratory window gave: all four β tests pass; recal-LL gains between +.0015 and +.0024. These are not evidence for this confirmation.

## Data (fresh outcomes)
- Test table: `scripts/t15u/confirm/kir3_build.py`. FAERS baseline 2024-07-01..2025-07-01; outcome 2025-07-01..2026-07-01, from quarters 2025q3–2026q2 that were never used before.
  - Universe and outcome definition are identical to KI-R2: y = A_o ≥ 3 and ROR lower 95% CI > 0; drop baseline signals.
- Training: the KI-R2 train table, unchanged (FAERS 2023 → 2024; KB evidence 20231113 + 20240312).
- Edits: OnSIDES v2, stale {20231113, 20240312} → fresh {+20240925}.
- DISCLOSED LIMITATION: the edited pairs are the same KB change that was explored. Only the outcomes, and the baseline FAERS features, are new. The baseline window overlaps the exploratory outcome window (2025H1), whose outcomes were seen. No new v2 snapshot exists. OnSIDES v3 uses a different pipeline, so v2 and v3 cannot be mixed to define edits; v3.1.0 → v3.1.1 is out of scope here.
- Models:
  - LR: 12 parameters, C=1.
  - NGTA reader (KnowledgeInterface; n_feat=5, E=1, tok_dim=4, hidden=16, psi_hidden=16, agg=sat): 896 parameters. Fresh seeds 10, 11, 12 (exploration used 0–2); predictions averaged over the seeds.
- Rules:
  - replace = delete + re-add: the own-label evidence comes from the newest snapshot only.
  - revise = NAL revision: own-label evidence pooled over snapshots.
  - Both are reported, as Arjun asked.

## Hypotheses and decision rules (analysis script `scripts/t15u/confirm/confedit_analyze.py`, run once)
- **PRIMARY (4 tests: {replace, revise} × {LR, NGTA}).** The edit-response coefficient β is fitted from y ~ a + b·logit(stale) + β·(logit(fresh) − logit(stale)) over all test pairs, binomial GLM, drug-clustered SE. H1 is β > 0, one-sided, with Holm correction at α = .05.
  - "Editing improves real-outcome prediction" is claimed for each cell that passes. The headline cell is replace/NGTA.
  - β ≈ 1 means the edit magnitude is calibrated; β < 1 means overshoot.
- **SECONDARY.** No multiplicity claims are made from these.
  - (S1) Recalibrated log-loss gain on changed pairs: stale minus fresh, with recalibration fitted on unchanged pairs; 1,000-rep drug-cluster bootstrap 95% CI. Reported per cell; positive with CI > 0 = "helps edit-locally".
  - (S2) Changed-only β for adds and removes.
  - (S3) Replace minus revise, S1 difference, paired bootstrap CI (two-sided; a difference is reported only if the CI excludes 0).
  - (S4) Raw log-loss gain, ΔAUROC and ΔAUPRC on changed pairs, plus global AUROC/AUPRC/log-loss, for continuity with KI-R2 E1.
- **Data-limit criterion (honest negative).** If a primary cell fails, report the CI. A β CI upper bound < 0.3 means "edits carry little usable information on this window"; a wide CI means "underpowered".
- **Power (anticipated, from exploration).** With ~8k changed pairs and ~1.7M rows, β CI half-widths were .15–.37. For true β ≥ .5, one-sided power is > .9 per cell.

## Deviations policy
Any deviation is logged in PROGRESS.md and reported. The analysis script is not modified after the hash. If it crashes, a fix is logged as a deviation, with a diff.

## Hashes (sha256)
d597825c6b9176139174d3347214fe710fa005db0d34f7fd4e1929eaabea2ea6  scripts/t15u/confirm/confedit_analyze.py
6e29affbd2ce4d95b4ac1c4db9288a3b10029397ddb2e584581bf7e2eecb719b  scripts/t15u/confirm/kir3_build.py
ac87bc10299408abef00aa3c405cd87c4f62b86b781cf755bac52ee602f15779  scripts/t15u/chainfeat.py
