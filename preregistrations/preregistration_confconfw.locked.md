# Preregistration: CONF-CONFW (t36u) — the NAL confidence-weighted score as a bipartite fix

Status: LOCKED before test access. Data/splits/negatives identical to CONF-BIPFIX (DisGeNET, miRTarBase; PyTDC
https://tdcommons.ai fetched 2026-12-03; seeds 2035/2036; test graph train+valid).

## Method (no new selection — exactly the t35u runner-up B3 'nalLB_q2')
w_in = J(i,n)^2 over ALL analogues n != i; w = sum_n w_in (total evidence); w+_ij = sum_n w_in A[n,j].
CW score = w+/(w+kappa), kappa = 1 (NAL evidential horizon) = frequency f=w+/w times NAL confidence c=w/(w+kappa).
Confidence enters at the pooled-judgment level (one revision of all analogue evidence); a per-analogue confidence
variant is NOT tested (it would be a new, unselected fork). B1 = CONF-BIPFIX fix (w+/w). float64.

## Hypotheses (TEST)
- PRIMARY (Holm over 8, one-sided paired bootstrap over test positives, 1000x, seed 0): CW > AA and CW > B1 on
  AUROC and on Hits@20, each graph. "Beats both AA and the k=all fix" iff all 8 pass; "beats AA" iff the 4 AA tests pass.
- SECONDARY: AUROC non-inferiority of CW vs B1 at margin 0.005 (CI lower > -0.005); vs CN/RA.
- Pre-stated from validation (results/t36u_confw_val.json): CW beat AA 4/4 and B1 on Hits@20 (+0.05 both graphs)
  but LOST to B1 on AUROC (-0.0002 DisGeNET, -0.003 miRTarBase). Expected verdict: NOT "beats both" — a split
  result (Hits@20 gain, AUROC cost) to be reported as a sharpened negative for the stated claim.

## Frozen scripts (sha256)
- scripts/t36u/confw.py: a60fe1d05f4dccd19b123e17f57523463ec05874efcb76ecad03067e1fbf4ee9
- common.py (t35u): 7899033fc9d907a8ccc4c38fdeb0991efdda0d6f980ce695650225b0ac09db4f
- metrics.py (t35u): b544610bc6e522e521b34e10e63adcd60fbb8418f8ca15d4b727dd6cc7f8a0b9
- biokg_common.py (t35u): 65e74e82cf4a36840dd9695c99517c3a88231218714030677708a503c550f4f8
