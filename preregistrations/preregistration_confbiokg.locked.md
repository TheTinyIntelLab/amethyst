# Preregistration: CONF-BIOKG (ogbl-biokg, large multi-relational KG, scale + cross-entity-type)

Status: LOCKED before test access. Selection done on VALIDATION only.

## Question
Does the DrugBank multi-relational win (per-relation 0-param analogy compiler beating per-relation
Adamic-Adar) replicate at LARGER SCALE and ACROSS ENTITY TYPES on ogbl-biokg?

## Dataset
ogbl-biokg (OGB large biomedical knowledge graph). Source:
https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip (fetched 2026-12-03, Asia/Kolkata).
Official OGB `random` split. 51 relation types over 5 entity types
(disease 10,687; protein 17,499; drug 10,533; sideeffect 9,969; function 45,085).
Train 4,762,678 triples; valid 162,886; test 162,886. Official per-positive negatives:
500 head_neg + 500 tail_neg (OGB filtered MRR protocol). Node IDs are LOCAL per entity type.

## CPU-feasibility SLICE (stated explicitly; honest, not full-scale)
The box is CPU-only with shared RAM. The `function` entity type has 45,085 nodes and its two relations
(#42 function-function = 1,433,230 train edges; #43 protein-function = 777,577 train edges) dominate both
memory (dense head-head similarity) and edge count. They are EXCLUDED for feasibility.
Additionally, 4 drug-drug relations with <500 train edges are excluded (#7 n=316, #9 n=128, #16 n=292,
#24 n=380), matching the DrugBank >=500 scorability rule.
RESULTING SLICE: **45 relation types** spanning **6 entity-type pairs**:
disease->protein, drug->disease, drug->drug (34 subtypes), drug->protein, drug->sideeffect,
protein->protein (7 subtypes). All node sets <= 17,499. This is explicitly a slice, not the full graph.

## Method (edge-type handling decided BEFORE test)
PER-RELATION 0-parameter analogy compiler. For each relation r (head type H, tail type T) build the train
adjacency A_r (|H| x |T|). Head-head similarity = graph Jaccard on A_r rows; W = topk_k(Jaccard^q) per row;
score(h,t) = (W @ A_r)[h,t] / (sum_n W[h,n] + 1e-9) (NAL revision-frequency mean-pool). 0 learned params.
Hyperparameters SELECTED ON VALIDATION (tail-corruption MRR, done before this lock): **q=4, k=50**
(val MRR 0.7273 vs q8k50 0.7267; both >> AA 0.6594).

## Baselines (per relation, 0 params)
- Per-relation Adamic-Adar: head-head kernel K=A_r·diag(1/log degT)·A_r^T, score=(K @ A_r).
- Relation-BLIND analogy (q4,k50): merge all relations sharing an entity-type pair into one graph, score as
  above. Tests whether relation-awareness matters (as in DrugBank).

## Evaluation (official OGB protocol)
For each test positive, rank the true node among {true} ∪ 500 official negatives, in BOTH directions:
tail-corruption (score vs tail_neg on A_r) and head-corruption (score vs head_neg on A_r^T, i.e.
tail-corruption on the transposed relation). Official biokg MRR = mean over both directions.
Metrics: MRR (PRIMARY), Hits@1, Hits@10, pooled AUROC. Ties in rank counted at 0.5.

## Hypotheses
- H1 (PRIMARY): pooled official MRR of per-relation analogy(q4,k50) > per-relation AA on TEST.
  PASS iff paired bootstrap 95% CI lower bound of the MRR difference (resampling test positives, 1000x) > 0.
- H2: Holm-corrected per-relation MRR differences (analogy vs AA) across the 45 relations — count significant.
- H3: per-relation analogy MRR > relation-blind analogy MRR (relation-awareness matters).
- Report AUROC honestly even if it ties (expected from exploration).

## Decision rule
WIN = H1 PASS. Adopt the scale+cross-type generalization claim only if H1 passes on TEST.
A loss or a null is reported as an honest documented scale/metric boundary. No numbers invented.
Hyperparameters are frozen above and will NOT be re-tuned on test.
