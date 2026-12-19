# CONF-RERANK (t39u) — 0-param compiler + small trained re-ranker. Locked 2026-12-04 17:44 IST BEFORE any test scoring.
Script: scripts/t39u/rerank.py sha256 a4dbc28181de7d17eb27c7bb46b4f45b8f8efbe7075ea9135037d819a830742e (run: `rerank.py ddi test`, `rerank.py huri test`)
Validation selection files (frozen): results/t39u_rerank_ddi_val.json sha256 3b105cc4d0c5292153515df48ebbfb3bb8dcec6258cf805b8e270d800af4561d ; results/t39u_rerank_huri_val.json sha256 096867bf506d7c2cbd2fab5bbf14b08bcd96c805e377436c5eff3c87ca047974
## Question
Does a small trained reader over 0-parameter pair features (compiler scores + AA/RA/CN/Jaccard/cos + log degrees) beat the best locked 0-param compiler? That is, does the compiler work better as a first stage than as the final scorer?
## Design (selection on validation only, already done)
- Training pairs: validation positives + validation negatives (ddi: official valid/valid_neg; HuRI: 5 rand negs/pos, seed 9034, excluding the locked test negatives), features computed on graph = TRAIN.
- Reader chosen by 5-fold CV on those pairs (primary metric): **HGB on both graphs** (ddi CV Hits@20 0.864 vs LR 0.836 vs TUNED 0.842; HuRI CV AUROC 0.945 vs LR 0.927 vs TUNED 0.879).
- HistGradientBoostingClassifier(max_iter=200, lr=0.05, max_leaf_nodes=15, l2=1.0, random_state=0), refit on all validation pairs.
- Test: ddi official test/test_neg, features on graph = TRAIN (official protocol, no shift). HuRI: locked test positives + locked negatives (seed 2034), features on graph = TRAIN+VALID, as in the HuRI lock. **Known risk, stated in advance:** HuRI reader is trained on train-graph features and applied to a denser graph (+11.8% edges), the same calibration-shift mechanism that sank the collab stacker (t29u/t30u).
## Hypotheses / criteria (Holm over the 2 primary cells, alpha .05)
- H1 ddi: RERANK Hits@20 > TUNED amethyst-ddi (0.6880), paired bootstrap over test positives (1000x, seed 0, negatives fixed). Extra robustness criterion (pre-stated, because t39u found ddi Hits@20 is dominated by the 20th-highest negative): call it **robust** only if the joint pos+neg bootstrap 95% CI (300x) also excludes 0.
- H2 HuRI: RERANK AUROC > TUNED (0.8915), paired bootstrap over test positives.
- Secondary (no Holm): RERANK vs DEFAULT and vs AA; learned parameter count (HGB tree nodes) reported next to the 0-param numbers.
- Reported whatever the outcome. A pass makes the claim "compiler features + a small trained reader beat the 0-param compiler (at the cost of N learned params + training)". It does NOT change the 0-param headline.
