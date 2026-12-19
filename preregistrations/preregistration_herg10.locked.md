# PREREGISTRATION t23u-P3 hERG seed-stability replication
Date locked: 2026-11-27 (Asia/Calcutta). Author: Grok Bot, autonomous.
HONESTY: the TDC hERG official scaffold TEST set was already evaluated in CONF-TDC2 (TINY4 0.894+/-0.009,
5 seeds). This is therefore a SEED-STABILITY REPLICATION over seeds 1-10 (train/valid reshuffle only),
NOT a fresh confirmation. The test split is identical and fixed.
Model: TINY4_ana_lwr_mapl_desc (5 learned params), method frozen in scripts/t22u/tdc_lock2.py.
Protocol: TDC admet_group default split, seeds 1..10, train on each seed's train split, score fixed test.
Hypothesis H: mean AUROC over seeds 1-10 > 0.880 (published MapLight+GNN, TDC hERG board 2026-11-27,
0.880+/-0.002). Report mean, sd, min, max, gap. No tuning; no bootstrap of the fixed test.
Frozen script scripts/t23u/herg10.py sha256: 7837920bd24a084d6ee6f2b36ff79cc08243eba4b4197d76a55aa8d291cda3e8
