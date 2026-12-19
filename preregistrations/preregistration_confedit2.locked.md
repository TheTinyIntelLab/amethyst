# Pre-registration CONF-EDIT2: hybrid edit rule on unseen FAERS 2026Q3 outcomes (locked before the kir4 table is built)
Locked 06:01 IST, 2026-11-26 (box clock).

## Why (disclosed)
CONF-EDIT (preregistration_confedit.locked.md, results/confedit_analysis.txt):
- Primary passed for replace: β .420 [.282, .558] (NGTA) and .417 [.234, .599] (LR).
- Primary failed for revise: NGTA .261 [-.017, .538]; LR -.144.
- Edit-locally, replace HURT: NGTA recal-LL -.0048 [-.0098, -.0003].

POST-HOC decomposition (results/t15u_posthoc_decomp.txt):
- Own-label edits were informative in all 8 cells.
- Replace overshoots on own labels (β_own .33).
- Revise's class-level drift (pooled class counts) is anti-informative for LR (-.70).

Hybrid = NAL revision of the OWN label over the last 2 snapshots (unit evidence each) + class levels from the newest snapshot (= chainfeat.snapchain revise_u, K=2). It was explored post-hoc on kir2 and kir3 (results/t15u_posthoc_hybrid.txt, t15u_confedit2_smoke_kir3.txt):
- kir3: β .41 (LR) / .50–.52 (NGTA); β_own .46 / .56–.62.
- Edit-local recal-LL ≈ 0, and better than replace (paired CI excludes 0 on kir3).
- The NGTA reader is seed-sensitive at 3 seeds: revise/NGTA kir3 β was .26 with seeds 10–12 vs .63 with seeds 20–22.

## Data
- Test: scripts/t15u/confirm/kir4_build.py. Baseline 2025-07-01..2026-07-01; outcome 2026-07-01..2026-10-01, FAERS 2026Q3, never used.
- DISCLOSED:
  - The outcome window is 3 months vs 12 in training. The β metric includes the stale-logit intercept and slope, so it absorbs this drift by design.
  - The edits are the same OnSIDES-v2 change (20240312 → 20240925) used in both earlier windows; only the outcomes and baseline features are new.
  - The baseline overlaps the CONF-EDIT outcome window.
- Train: the KI-R2 train table, unchanged.
- Models: LR (12 params); NGTA reader (896 params), fresh seeds 20, 21, 22, averaged.
- Rules: hybrid (primary); replace (delete + re-add) and revise (NAL pooling) as secondary, both reported.

## Decision rules (scripts/t15u/confirm/confedit2_analyze.py, run once on kir4)
- PRIMARY: hybrid/NGTA and hybrid/LR edit-response β > 0 (one-sided, drug-clustered GLM), Holm over 2 at α .05.
- KEY SECONDARY (no multiplicity claim):
  - (K1) hybrid β_own > 0, i.e. the own-label edits themselves.
  - (K2) hybrid-minus-replace recal-LL gain on changed pairs; paired drug-bootstrap CI > 0 = "the hybrid fixes replace's edit-local harm".
  - (K3) Hybrid's own recal-LL gain on changed pairs; CI > 0 = "edits improve the edited pairs".
- Other secondary: β_class, β_add/β_rem on changed pairs, raw LL, ΔAUROC/ΔAUPRC on changed pairs, global metrics, replace vs revise.
- Power (anticipated): about a quarter of the outcome window, so fewer positives; expected β CI half-width ~.2–.4. An honest negative is possible; a wide CI is reported as underpowered.
- Deviations are logged; the script is not edited after the hash.

## Hashes (sha256)
773680a20942471fce9f383f509e1566f3245f5c11916f50ffd79d1d8e786588  scripts/t15u/confirm/confedit2_analyze.py
008911fa2bd16884d2b6c302c8ba5a8b5695894a12818315b6a024d5a193de3a  scripts/t15u/confirm/kir4_build.py
ac87bc10299408abef00aa3c405cd87c4f62b86b781cf755bac52ee602f15779  scripts/t15u/chainfeat.py
