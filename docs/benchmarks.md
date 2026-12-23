# Benchmarks

Amethyst beats Adamic–Adar or resource allocation on every graph row below, and it trails the published leaders on DDI and BioKG. We reused the official splits and FAERS windows during development, so those rows are not blind tests.

The reference latency is for one prediction or query on a single Intel Core i7-14700K thread. Memory counts the stored reference state and index. The running process uses more. A graph query is one full score row. The random-split graph tasks use seeds 1–5 for accuracy and seed 0 for timing. The [preprint](../paper/main.pdf) explains the scoring rule and evaluation protocols.

## Recorded results

<!-- results:start -->
| Task | Preset | Learned params | Memory, MB | Median time, ms | Metric | Amethyst | Baseline¹ | Interval |
|---|---|---:|---:|---:|---|---:|---:|---|
| ogbl-ddi | `amethyst-ddi` | 0 | 18.0<!--bench:ogbl-ddi;amethyst-ddi;memory total;/1e6--> | 1.79<!--bench:ogbl-ddi;amethyst-ddi;median_ms--> | Hits@20 | 0.688<!--A1:Hits@20 test--> | 0.186<!--A3:AA Hits@20 test--> AA [0.164<!--bench:ogbl-ddi;AA;Hits@20 joint bootstrap;low-->, 0.215<!--bench:ogbl-ddi;AA;Hits@20 joint bootstrap;high-->] | [0.587<!--bench:ogbl-ddi;amethyst-ddi;Hits@20 joint bootstrap;low-->, 0.750<!--bench:ogbl-ddi;amethyst-ddi;Hits@20 joint bootstrap;high-->] joint bootstrap |
| ogbl-biokg | `typed-kg` | 0 | 133.7<!--bench:ogbl-biokg;typed-kg;memory total;/1e6--> | 0.08<!--bench:ogbl-biokg;typed-kg;median_ms--> | MRR | 0.804<!--A14:MRR--> | 0.683<!--A15:RA MRR--> RA | not computed |
| HuRI | `default` | 0 | 3.9<!--bench:huri;default;memory total;/1e6--> | 0.90<!--bench:huri;default;median_ms--> | AUROC | 0.889<!--A16:huri DEFAULT auroc mean s1-5--> ± 0.003<!--A16:huri DEFAULT auroc sd s1-5--> | 0.771<!--A16:huri AA auroc mean s1-5--> ± 0.002<!--A16:huri AA auroc sd s1-5--> AA | SD, 5 splits |
| TWOSIDES | `default` | 0 | 1.2<!--bench:twosides;default;memory total;/1e6--> | 0.40<!--bench:twosides;default;median_ms--> | AUROC | 0.961<!--A16:twosides DEFAULT auroc mean s1-5--> ± 0.002<!--A16:twosides DEFAULT auroc sd s1-5--> | 0.917<!--A16:twosides AA auroc mean s1-5--> ± 0.002<!--A16:twosides AA auroc sd s1-5--> AA | SD, 5 splits |
| DrugBank, 25 relations | `default` | 0 | 8.0<!--bench:drugbank;default;memory total;/1e6--> | 0.21<!--bench:drugbank;default;median_ms--> | AUROC | 0.979<!--A16:drugbank DEFAULT auroc mean s1-5--> ± 0.001<!--A16:drugbank DEFAULT auroc sd s1-5--> | 0.830<!--A16:drugbank AA auroc mean s1-5--> ± 0.002<!--A16:drugbank AA auroc sd s1-5--> AA | SD, 5 splits |
| miRTarBase | `default` | 0 | 4.5<!--bench:mirtar;default;memory total;/1e6--> | 0.10<!--bench:mirtar;default;median_ms--> | Hits@20 | 0.435<!--A16:mirtar DEFAULT hits20 mean s1-5--> ± 0.019<!--A16:mirtar DEFAULT hits20 sd s1-5--> | 0.098<!--A16:mirtar AA hits20 mean s1-5--> ± 0.009<!--A16:mirtar AA hits20 sd s1-5--> AA | SD, 5 splits |
| DisGeNET, all pairs ranked together | `default` | 0 | 4.2<!--bench:disgenet;default;memory total;/1e6--> | 0.06<!--bench:disgenet;default;median_ms--> | Hits@20 | 0.527<!--A16:disgenet DEFAULT hits20 mean s1-5--> ± 0.026<!--A16:disgenet DEFAULT hits20 sd s1-5--> | 0.428<!--A16:disgenet AA hits20 mean s1-5--> ± 0.021<!--A16:disgenet AA hits20 sd s1-5--> AA | SD, 5 splits |
| hERG² | `amethyst-tox` | 5<!--bench:tdc-herg;TINY4_ana_lwr_mapl_desc;params--> | 5.3<!--bench:tdc-herg;TINY4_ana_lwr_mapl_desc;memory total;/1e6--> | 3.69<!--bench:tdc-herg;TINY4_ana_lwr_mapl_desc;median_ms--> | AUROC | 0.894<!--B1:hERG TINY4 AUROC mean s1-5--> ± 0.009<!--B1:hERG TINY4 AUROC sd s1-5--> | none run | SD, 5 seeds |
| FAERS, kir3 FULL² | `amethyst-signal` | 18,300<!--bench:signal;GBM;params--> tree nodes | 1.0<!--bench:signal;GBM;memory total;/1e6--> | 1.01<!--bench:signal;GBM;median_ms--> | AUPRC | 0.171<!--C1:GBM AUPRC--> | 0.124<!--C1:LR AUPRC--> LR³ | difference [0.043<!--C1:low-->, 0.052<!--C1:high-->] |
<!-- results:end -->

AA is Adamic–Adar, RA is resource allocation and LR is logistic regression.

The ogbl-biokg (typed) and DrugBank (multiplex) times are for a full row on one selected relation. The [timing harness](../src/bench_cells.py) passes relation 0 for BioKG and the first relation with at least 500 training edges for DrugBank. They are not averages over relations. Their memory figures count every relation.

For `amethyst-ddi` on ogbl-ddi, the retained arrays are 18,043,188 bytes. The [reference CSV](../benchmarks/reference_results/i7-14700K/results.csv) also records a `process build_peak` of 385,757,184 resident bytes, about 386 MB, for the process that built them. That peak includes the interpreter, libraries and loaded graph.

¹ The BioKG resource-allocation baseline has a strict replay discrepancy: 0.6831057072 recorded versus 0.6831046343 recomputed. Both values round to 0.683. DrugBank's negative sampler could include known edges stored in reverse order, so the reported AUROC depends on a flawed evaluation protocol.

² The hERG mean and standard deviation have strict replay discrepancies. The FAERS interval in the table is against early-stopped logistic regression. A separate comparison on the reused test set measured a 0.047 AUPRC gain over converged L2 logistic regression with a pointwise 95% interval of [0.042, 0.052]. No blind FAERS test is available.

³ A converged refit of the logistic regression in the table scores 0.125<!--lr:kir3 FULL-->. No interval was computed for that refit.

## Matched tuned graph presets

The published `legacy-huri` and `legacy-twosides` presets were replayed on the same five splits as A16. On each split, all three scorers used the same graph, test positives and sampled negatives. The replay used the existing settings throughout. The default and Adamic–Adar AUROCs matched all ten pairs of locked A16 values within tolerance.

| Split seed | HuRI tuned AUROC | TWOSIDES tuned AUROC |
| ---: | ---: | ---: |
| 1 | 0.888486 | 0.966049 |
| 2 | 0.891231 | 0.962548 |
| 3 | 0.890197 | 0.962491 |
| 4 | 0.885286 | 0.965204 |
| 5 | 0.892335 | 0.961346 |
| Mean ± sample SD | 0.889507 ± 0.002752 | 0.963528 ± 0.001997 |

To recompute the comparison, install `.[tdc]`, put the HuRI and TWOSIDES tables under `data/tdc` as described in the [benchmark guide](../benchmarks/README.md), and run this Python from the checkout. `AMETHYST_DATA` can point to a different dataset root.

```python
from statistics import mean, stdev

from amethyst.acceptance import eval_pairs, metric_values
from amethyst.datasets import graph_split, load_tdc_graph, random_negatives, to_graph
from amethyst.predictor import LinkPredictor

for name in ("huri", "twosides"):
    data = load_tdc_graph(name)
    results = {method: [] for method in ("default", f"legacy-{name}", "AA")}
    for seed in range(1, 6):
        edges, positives, _ = graph_split(data, "test", seed)
        graph = to_graph(data, edges)
        negatives = random_negatives(data, 5 * len(positives), data["seed"] + 1000 * seed)
        for method, values in results.items():
            scorer = method if method == "AA" else LinkPredictor(graph, method)
            scores = eval_pairs(scorer, graph, positives, negatives)
            values.append(metric_values(*scores, data["K"])["auroc"])
    for method, values in results.items():
        print(name, method, values, mean(values), stdev(values))
```

## Published comparisons

We have not matched the Amethyst Collab split to the one behind the published scores, so don't read that row as a head-to-head comparison.

| Task | Metric | Amethyst | Published #1 | Published #2 |
| --- | --- | ---: | --- | --- |
| ogbl-ddi | Hits@20 | 0.688<!--A1:Hits@20 test--> | HyperFusion 0.9972 | ELGNN 0.9777 |
| ogbl-biokg | MRR | 0.804<!--A14:MRR--> | RelEns 0.9618 | ComplEx² 0.8583 |
| ogbl-collab | Hits@50 | 0.6202† (split match unverified) | HyperFusion 0.7129 | GIDN@YITU 0.7096 |
| hERG | AUROC | 0.894<!--B1:hERG TINY4 AUROC mean s1-5--> | MapLight + GNN 0.880 | CFA 0.875 |

† Recorded by a later temporal study on a reused test year. A [separate replay tool](collab-default-replay.md) computes it again from the checksummed official archive. The `d1` and `d2` stages do not.

The DDI row above uses the tuned `amethyst-ddi` preset. The `default` preset recorded 0.573216<!--A2:Hits@20 test--> Hits@20 on the same official split, against 0.186075<!--A3:AA Hits@20 test--> for Adamic–Adar.

The published columns give reference values for two leading models per task from the [OGB link prediction leaderboards](https://ogb.stanford.edu/docs/leader_linkprop/) and [TDC hERG leaderboard](https://tdcommons.ai/benchmark/admet_group/20herg/). Open the boards for current standings. Snapshot dates recorded in this checkout are 4 December 2026 for HyperFusion on DDI and RelEns on BioKG, 2 December for HyperFusion on Collab and 27 November for MapLight + GNN on hERG. No retrieval date is recorded for ELGNN, ComplEx², GIDN@YITU or CFA. Competitors were not rerun under matched conditions. The hERG values are not a matched comparison. An earlier study had already scored the fixed scaffold test before this recipe was locked, although selection used validation splits. The five-seed mean also missed strict replay, with 0.894168 replayed against 0.894138 recorded and a tolerance of 2e-6. Nothing was submitted. Across 21 scaffold-resplit comparisons with tuned conventional models, Amethyst had zero wins, six losses and 15 underpowered comparisons.

## TDC ADMET leaderboard references

Amethyst values are the recorded scaffold-test means. The published columns use the project's 2026-12-12 leaderboard snapshot. The preprint's rank table cites the earlier 27 November 2026 snapshot, with the same top model and score for each task. Open a task link for its current standings. MAE is lower-is-better. AUROC, AUPRC and Spearman are higher-is-better.

| Task | Metric | Amethyst | Published frontier model | Published score |
| --- | --- | ---: | --- | ---: |
| [Caco2_Wang](https://tdcommons.ai/benchmark/admet_group/01caco2/) | MAE | 0.372 | CaliciBoost | 0.256 ± 0.006 |
| [HIA](https://tdcommons.ai/benchmark/admet_group/02hia/) | AUROC | 0.979 | MiniMol | 0.993 ± 0.005 |
| [Pgp](https://tdcommons.ai/benchmark/admet_group/03pgp/) | AUROC | 0.920 | MapLight + GNN | 0.938 ± 0.002 |
| [Bioavailability](https://tdcommons.ai/benchmark/admet_group/04bioav/) | AUROC | 0.696 | MiniMol | 0.942 ± 0.002 |
| [Lipo](https://tdcommons.ai/benchmark/admet_group/05lipo/) | MAE | 0.675 | MiniMol | 0.456 ± 0.008 |
| [Solubility (AqSol)](https://tdcommons.ai/benchmark/admet_group/06aqsol/) | MAE | 1.01 | MiniMol | 0.741 ± 0.013 |
| [BBB_Martins](https://tdcommons.ai/benchmark/admet_group/07bbb/) | AUROC | 0.907 | MiniMol | 0.924 ± 0.003 |
| [PPBR_AZ](https://tdcommons.ai/benchmark/admet_group/08ppbr/) | MAE | 9.05 | Gradient Boost | 7.440 ± 0.024 |
| [VDss_Lombardo](https://tdcommons.ai/benchmark/admet_group/09vdss/) | Spearman | 0.583 | MapLight + GNN | 0.713 ± 0.007 |
| [CYP2C9 inhibition](https://tdcommons.ai/benchmark/admet_group/10cyp2c9i/) | AUPRC | 0.749 | MapLight + GNN | 0.859 ± 0.001 |
| [CYP2D6 inhibition](https://tdcommons.ai/benchmark/admet_group/11cyp2d6i/) | AUPRC | 0.648 | MapLight + GNN | 0.790 ± 0.001 |
| [CYP3A4 inhibition](https://tdcommons.ai/benchmark/admet_group/12cyp3a4i/) | AUPRC | 0.840 | MapLight + GNN | 0.916 ± 0.000 |
| [CYP2C9 substrate](https://tdcommons.ai/benchmark/admet_group/13cyp2c9s/) | AUPRC | 0.396 | MiniMol | 0.474 ± 0.025 |
| [CYP2D6 substrate](https://tdcommons.ai/benchmark/admet_group/14cyp2d6s/) | AUPRC | 0.674 | ContextPred | 0.736 ± 0.024 |
| [CYP3A4 substrate](https://tdcommons.ai/benchmark/admet_group/15cyp3a4s/) | AUROC | 0.633 | CFA | 0.667 ± 0.019 |
| [Half_Life_Obach](https://tdcommons.ai/benchmark/admet_group/16halflife/) | Spearman | 0.404 | CFA | 0.576 ± 0.025 |
| [Clearance_Hepatocyte_AZ](https://tdcommons.ai/benchmark/admet_group/17clhepa/) | Spearman | 0.428 | CFA | 0.536 ± 0.020 |
| [Clearance_Microsome_AZ](https://tdcommons.ai/benchmark/admet_group/18clmicro/) | Spearman | 0.569 | MapLight + GNN | 0.630 ± 0.010 |
| [LD50_Zhu](https://tdcommons.ai/benchmark/admet_group/19ld50/) | MAE | 0.568 | BaseBoosting KyQVZ6b2 | 0.552 ± 0.009 |
| [hERG](https://tdcommons.ai/benchmark/admet_group/20herg/) | AUROC | 0.894 | MapLight + GNN | 0.880 ± 0.002 |
| [AMES](https://tdcommons.ai/benchmark/admet_group/21ames/) | AUROC | 0.830 | ZairaChem | 0.871 ± 0.002 |
| [DILI](https://tdcommons.ai/benchmark/admet_group/22dili/) | AUROC | 0.895 | MiniMol | 0.956 ± 0.006 |

## Project splits without a verified frontier match

| Evaluation | Same-protocol comparator available |
| --- | --- |
| HuRI, TWOSIDES, DrugBank and miRTarBase | Adamic–Adar |
| DisGeNET, global ranking | Adamic–Adar |
| FAERS kir3 FULL | Logistic regression |

## Verification

The recorded acceptance checks contain 35 strict-failure rows, or 28 unique numerical pairs. Rows with the same expected and computed values count once and take the first row's verdict, so 28 is not a count of separate measurements. The [reproduction guide](../benchmarks/README.md#replay-status) describes the counting rule and reports the later Linux release replay, which matched 64 of 80 TDC prediction arrays bit-for-bit and all 80 scores at their recorded precision. Nobody outside the project has independently accepted these results yet. The tests and examples provided with the code exercise the interfaces on generated inputs.
