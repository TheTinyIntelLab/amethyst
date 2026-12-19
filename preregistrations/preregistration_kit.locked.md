# KI-T pre-registration: real-outcome, real-edit temporal test of the knowledge interface (locked before W3 outcomes are examined)
Date: 2026-11-25 (IST). Exploratory runs on W3 outcomes before lock: none (only the W1/W3 tables are being built).

## Question
Does a model that reads *compiled* knowledge at inference time keep up with a changing knowledge base *without retraining*, on real outcomes?
Outcome = real FDA label additions (OnSIDES, single-ingredient US labels, version-updated SPLs; PV-NAL definition).

## Data (all open, no credentialing)
- W1 (train): KB = OnSIDES 20230309 labels; outcome = additions 20230309 -> 20230629 (pvnal_pairs_w1).
- W2 (retrain comparator): KB = 20230629; outcome = additions 20230629 -> 20231113 (existing pvnal_pairs_rep).
- W3 (test): KB = 20240312; outcome = additions 20240312 -> 20240925 (pvnal_pairs_w3). Disjoint in time from W1 and W2 outcomes.
- Static evidence: OFFSIDES/FAERS (<=2014) counts, Hetionet targets, ATC (RxClass current membership; same for all windows -> a known limitation).
- "Fresh KB" = W3 features from 20240312 labels. "Stale KB" = the same W3 pairs with label-derived features recomputed from 20230309 labels
  (same sibling sets, only siblings labelled in 20230309 counted). The difference between fresh and stale is exactly one year of real KB edits.

## Features (compiled knowledge, KF)
hier_c tokens over root->ATC3->ATC4 (kappa=2): logit(posterior mean), c_ATC4 = n4/(n4+1), c_ATC3 = n3/(n3+1);
target-sibling rate (kg+1)/(ng+2) and ng/(ng+1); FAERS log1p(A), log1p(A+B), smoothed log ROR. NAL_sym-c variant: the hier mean replaced by the NAL_sym f
(package ngta_ki.compilers.nal_sym, k=1, c_tax=.9) with the same channels.

## Models
M_frozen: HistGradientBoosting (300 iter, lr .05, early stopping, seed s) trained on W1 (all positives + 20% random negatives, negatives weighted 5x),
          applied to W3 with fresh KF vs stale KF (no retraining).
M_retrain: same model trained on W2 (KB 20230629), applied to W3 fresh.
HierBayes analytic score (no training): hier_c posterior mean, fresh vs stale.
Seeds 0-4 (model seeds / negative subsamples). Bootstrap: 1000 resamples of W3 drugs (cluster bootstrap), on the seed-mean scores.

## Hypotheses (primary metric AUPRC on W3; secondary Brier is not used since base rates differ by window)
T1 (knowledge updates help without retraining): AUPRC(M_frozen, fresh) > AUPRC(M_frozen, stale); PASS if the 95% bootstrap CI of the difference excludes 0 (>0).
T2 (frozen + fresh KB ~ retrained): relative AUPRC gap (retrain - frozen_fresh)/retrain <= 10%, PASS if the CI upper bound of the gap is <= 10%; FAIL if the CI lower bound > 10%; otherwise inconclusive.
T3 (NAL vs hier, equal channels): NAL_sym-c frozen-fresh vs hier_c frozen-fresh; TIE if the CI of the relative AUPRC difference lies within +-10%.
T4 (analytic): HierBayes fresh > stale (CI excludes 0).
Exploratory (labelled): strata by ADE frequency quartile (rare-ADE regime), by whether the drug's ATC4 siblings changed between KBs.
Report every result. Contact no one.
