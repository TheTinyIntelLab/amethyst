# KI-S pre-registration: stress-test + improved-model confirmation (fresh seeds 60-64). Locked before running.
Date 2026-11-25 IST. Code: /workspace/ngta-v3-release (ngta_ki package; scripts/kis.py for the real-knowledge world, scripts/synthstress.py for the generator shift).
Exploratory basis: experiment_log 2026-11-25 t8u entries (realstress / synthstress / provenance, seeds 0-2, ~800 exploratory cells).

## Setup
Real-knowledge world (KI-R lineage): 1,105 real drugs, ATC root>ATC1>ATC3>ATC4>drug, 6 frequent ADEs, OnSIDES-2023 labels as KB, real 2024 additions as edits
(30 per seed, drawn at random), simulated outcomes on real PhysioNet-2012 patients (additive generator), 15% of drugs never seen in training.
Interface = ngta_ki.KnowledgeInterface (28k params). "xw" = simulator pretraining on 8 resampled-label worlds on the real hierarchy. "best" = xw + 5-model ensemble.
Baselines: GBM-KF (GBM over the same compiled features; also an "xw" version trained on the same simulator data = fair), GBM-drug (patient + drug multi-hot), GBM-drug refit with 200 post-edit labels (first 15 edits).
Noise conditions: q in {.18, .30}: q of true KB labels dropped and as many spurious labels added; a curated 'verified' source confirms 30% of true labels; edits arrive via 'verified' or via 'label'.
Models in noise conditions: I_hier_c, I_hier_c_xw, I_hier_prov_xw (hier_c + per-source confidence channels), I_nal_sym, I_nal_prov (NAL_sym with label testimony cap c=.8 + same channels).

## Hypotheses (seed = unit; 5 seeds; "mean" = mean over seeds)
S1 Clean edit-following: I_hier_c single-edit slope mean >= .90 and min over seeds >= .85; locality mean <= .001; edit MSE_post <= 50% of GBM-drug-refit@200 in >= 4/5 seeds.
S2 Simulator pretraining: ZS MSE on unseen drugs, I_hier_c_xw vs I_hier_c: mean relative change <= -20% and improvement in 5/5 seeds.
S3 Fair strong baseline: I_best beats GBM-KF_xw on BOTH unseen-drug ZS MSE and single-edit MSE_post (mean, and >= 4/5 seeds each).
S4 Many simultaneous edits (all 73 real 2024 additions at once): slope in [.85, 1.15] for I_hier_c and I_best (mean).
S5 (predicted break) Noisy KB, q=.18: I_hier_c single-edit slope (edits via label) mean < .80.
S6 Provenance repair: I_hier_prov_xw minus I_hier_c_xw slope for edits via 'verified' >= .10 (mean) at q=.18 AND q=.30, positive in >= 4/5 seeds at each.
S7 NAL vs hier under noise: |I_nal_sym - I_hier_c| / I_hier_c on unseen-drug ZS MSE <= 10% (mean) at both q -> TIE; otherwise report direction.
S8 (predicted break) Generator shift (synthstress shift_noisyor: trained on additive, tested on noisy-OR outcomes): I_hier_c unseen-drug ZS MSE >= 3x GBM-drug trained on test-world labels (mean).
Descriptive (no pass/fail): false-edit harm, contradiction tests, calibration bias, NAL_prov vs hier_prov.
Every outcome will be reported. Contact no one.
