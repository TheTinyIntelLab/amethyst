# Pre-registration CONF-DDI: NAL analogy compilation (v0.8) vs v0.7 on OGB ogbl-ddi (locked before any test-split evaluation)
Locked 22:57 IST, 2026-11-26. The test split has not been evaluated by any script so far; every exploration used validation Hits@20 only (results/t19u_ddi_*.txt).

## Setup
- Data: official ogbl-ddi split (OGB). Metric: official Hits@20 (positive scored above the 20th-highest negative). My implementation reproduces the leaderboard's Common Neighbor validation figure, .0947.
- Input graph at val/test time: TRAIN edges only. Validation edges are never used as input.
- Models:
  - **v0.7 port** (`ddi_ki.py v07`): KnowledgeInterface (E=1, two drug slots, hidden 16, psi 16, agg sat) with v0.7's hier_c tokens (root → drug degree evidence) and x = log1p[CN, AA, RA]. 816 params.
  - **v0.8-spec** (`ddi_ki.py v08spec`): the same reader, plus per-slot NAL analogy tokens (8 similarity sharpenings × [f, log w]) and spectral pair evidence (SVD rank 64/128/256 of the train adjacency) in x. 1,168 learned params plus 3,823,680 stored spectral numbers, reported honestly; the spectral part is matrix factorisation, not NAL.
  - **v0.8-free** (`ddi_free.py`): parameter-free NAL analogy compiler, cos^16 symmetric sum. Selected because it had the best validation score in the sweep (.6624). Deterministic; 0 learned params.
- Training for both readers: identical BPR protocol; epoch chosen by validation Hits@20; seeds 100–109 (fresh; exploration used 0–3); lr 3e-3 (default; NGTA_LR unset).

## Hypotheses (Holm over 2, α .05, one-sided)
- H1: mean test Hits@20 of v0.8-spec > v0.7 port (Welch t over 10 + 10 seeds; 95% CI of the difference reported).
- H2: v0.8-free test Hits@20 > the v0.7 port's mean (one-sample t over the 10 v0.7 seeds).
- Descriptive, no claim: leaderboard placement with parameter counts (bench_survey_t19u.md).

## Disclosed exploration findings
- The v0.8-NAL-only KnowledgeInterface reader was unstable across seeds (val .10–.65), so it is not tested.
- Learned pointwise readers underperformed the raw compiler.

## Execution
`scripts/t19u/run_confddi.sh` (resumable), then `scripts/t19u/ddi_lock_analyze.py`. No script edits after the hash. Any deviation is logged.

## Hashes (sha256)
869644657fbeaeb446b1b259b2c16578a153585c718c570907ced967d05f97d0  scripts/t19u/ddi_common.py
9e778122c02c2286b0298a8fdc5aaf71aacb4206fa2560955eb8716f3ce58670  scripts/t19u/ddi_tok.py
33dd7a84788bf32b9d84a5a7238d2296d4d749dbf211f8d348d4f9de191219f4  scripts/t19u/ddi_ki.py
7c3a28e6a783c293a9dafe0b80edc4fa0b86b2922b6cdd1854e6b2b57939595c  scripts/t19u/ddi_free.py
e2dfbfb893053eaaff6b4fbcf2dc2d472ab7821e1c2d01628655f2a93d98d907  scripts/t19u/ddi_lock_analyze.py
2df2f5c9ab516d15eaaf7f9493853000647da83bdddafd3938832e6a5fb65dfe  scripts/t19u/run_confddi.sh
