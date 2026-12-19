# Benchmarks

These are recorded results. The official splits and FAERS windows were scored repeatedly during development. Memory includes the reference state and index. The reported latency is for one prediction or query on one CPU thread of an Intel Core i7-14700K. The five random-split graph tasks use seeds 1?5 for accuracy and seed 0 for timing.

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

AA is Adamic?Adar, RA is resource allocation and LR is logistic regression.

? The BioKG resource-allocation baseline has a strict replay discrepancy: 0.6831057072 recorded versus 0.6831046343 recomputed. Both values round to 0.683. DrugBank's negative sampler could include known edges stored in reverse order, so the reported AUROC depends on a flawed evaluation protocol.

? The hERG mean and standard deviation have strict replay discrepancies. The FAERS interval in the table is against early-stopped logistic regression. A separate comparison on the reused test set measured a 0.047 AUPRC gain over converged L2 logistic regression with a pointwise 95% interval of [0.042, 0.052]. No blind FAERS test is available.

? A converged refit of the logistic regression in the table scores 0.125<!--lr:kir3 FULL-->. No interval was computed for that refit.

## Published comparisons

| Task | Metric | Amethyst | Published comparison |
| --- | --- | ---: | ---: |
| ogbl-ddi | Hits@20 | 0.688<!--A1:Hits@20 test--> | 0.9972 HyperFusion |
| ogbl-biokg | MRR | 0.804<!--A14:MRR--> | 0.9618 RelEns |
| ogbl-collab | Hits@50 | 0.6202 | 0.7129 HyperFusion |
| hERG | AUROC | 0.894<!--B1:hERG TINY4 AUROC mean s1-5--> | 0.880 MapLight + GNN |

These comparisons use the [OGB leaderboard](https://ogb.stanford.edu/docs/leader_linkprop/) and [TDC ADMET leaderboard](https://tdcommons.ai/benchmark/admet_group/overview/) values recorded during the project. Competitors were not rerun under matched conditions. The numerical hERG lead is unsubmitted and carries the replay caveat above. Across 21 scaffold-resplit comparisons with tuned conventional models, Amethyst had zero wins, six losses and 15 underpowered comparisons.

## Verification

The recorded acceptance checks contain 35 strict failures across 28 distinct measurements. Fresh independent acceptance has yet to be established. The tests and examples provided with the code exercise the interfaces on generated inputs.
