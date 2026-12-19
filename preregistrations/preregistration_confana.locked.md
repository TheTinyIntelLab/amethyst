# Pre-registration CONF-ANA: NAL analogy tokens (v0.8) vs v0.7 on real FAERS future-signal prediction (locked before evaluating v0.8 on kir3/kir4)
Locked 22:59 IST, 2026-11-26.

## Origin (exploratory, disclosed)
- In-train drug-grouped CV (results/t19u_kir_ana_explore.txt): LR AUPRC .0899 → .0998; GBM .1448 → .1530.
- 20% drug-held-out fold (results/t19u_kir_v08_cv.txt): NGTA .1568 → .1769.
- Smoke test on the already-used KI-R2 test window (results/t19u_kir_v08_smoke_kir2.raw): NGTA .1108 → .1161; edit β v0.7 .647 → v0.8 1.098.

## Test data
- kir3: FAERS outcomes 2025-07-01..2026-07-01, baseline 2024-07..2025-07.
- kir4: outcomes 2026Q3, baseline 2025-07..2026-07.
- DISCLOSED: both tables were used in CONF-EDIT/CONF-EDIT2, where v0.7-type models' global AUPRC was printed. v0.8 analogy features have NEVER been evaluated on them. No newer FAERS quarter exists.

## Models (scripts/t19u/kir_v08.py)
- Train: KI-R2 train table (FAERS 2023 → 2024; KB 20240312, hybrid rule).
- Test: KB 20240925 (hybrid).
- **v0.7:** FAERS features + hybrid KB features/tokens. LR: 12 params. NGTA reader: 896 params.
- **v0.8:** v0.7 + NAL analogy tokens. Similarity is profile Jaccard^q over k ≠ d, q ∈ {1, 4, 8}, from (i) OnSIDES labels at the KB version and (ii) the FAERS reporting profile in the baseline window. LR: 18 params. NGTA reader: 992 params.
- NGTA seeds: 30, 31, 32 (fresh), averaged.

## Hypotheses
- PRIMARY (two tests; each passes if the 95% drug-cluster bootstrap CI (1,000 reps) of ΔAUPRC = AUPRC(v0.8 NGTA) − AUPRC(v0.7 NGTA) has lower bound > 0, i.e. one-sided α .025 each, Bonferroni for the family): P1 on kir3, P2 on kir4.
- v0.8 is called "better than v0.7 on real outcomes" only if both pass. If exactly one passes, it is reported as partial.
- SECONDARY:
  - LR ΔAUPRC; ΔAUROC.
  - NO-REGRESSION on editing: v0.8 NGTA edit-response β (KB 20240312 → 20240925) has 95% CI lower bound > 0, reported on both tables, alongside v0.7's β.

## Execution
`scripts/t19u/run_confana.sh` (resumable). No script edits after the hash.

## Hashes (sha256)
835cc12ed1dda2b14732f4643b8f1dc05b038f9bebc48b1f36138990ba2e016b  scripts/t19u/kir_v08.py
8a2d314d9b40093a610705d77b50ac216bc82b8c7e6ab74aa0309ede48169e72  scripts/t19u/kir_ana.py
ac87bc10299408abef00aa3c405cd87c4f62b86b781cf755bac52ee602f15779  scripts/t15u/chainfeat.py
1aff28c940d4c4b673bdd5e6534792854f64d99feceaafca96487d11c344ea70  ngta_ki/realedit.py
1d7f8fe527cfc09a4943c02d2bb529a2fdf937e2e64b972adbd3b222f247ab87  ngta_ki/model.py
664e20acd70f6ca6baa2618cfe1964e18a1197449b0439ef1b477d023c8c6fac  scripts/t19u/run_confana.sh
