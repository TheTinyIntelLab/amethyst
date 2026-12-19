<div align="center">
  <!-- Logo slot: <img src="images/logo.png" width="160" alt="Amethyst logo" /> -->
  <h1>Amethyst</h1>
  <p>Interpretable analogy models for graphs, molecules and adverse-event signals</p>
</div>

<div align="center">
  <a href="https://thetinyintelligencelab.vercel.app/"><img src="images/lab_badge.svg" alt="Website: The Tiny Intelligence Lab" /></a>
  <a href="#install"><img src="images/python_badge.svg" alt="Python 3.10 or newer" /></a>
  <a href="paper/main.pdf"><img src="images/paper_badge.svg" alt="Research preprint draft" /></a>
  <a href="LICENSE"><img src="images/license_badge.svg" alt="Code license: Apache 2.0" /></a>
</div>

<p align="center">
  <a href="#use">Models</a> &middot;
  <a href="#results">Evaluation</a> &middot;
  <a href="#install">Quick start</a> &middot;
  <a href="#license">License</a> &middot;
  <a href="#citation">Citation</a>
</p>

<p align="center"><a href="paper/main.pdf">Read the research preprint</a></p>

Amethyst ranks missing graph links by looking for nodes with similar sets of neighbours. If several analogues already link to a candidate, that candidate moves up the list. The graph scorer learns zero parameters and can show which neighbours contributed to a score.

<img src="images/architecture.png" alt="Three scoring paths. Graph edges build an analogue index for link ranking and explanations. Labelled molecules supply reference scores for property prediction. Adverse-event features and labels train gradient-boosted trees for signal scoring." width="100%">

## How it works

The graph scorer measures neighbourhood overlap, weights the closest analogues and pools their existing edges. On an undirected graph, it adds the evidence in both directions. On a typed graph, it uses the requested relation and direction. The `default` preset weights Jaccard overlap and uses up to 50 analogues per node, keeping ties at the cutoff.

The index is built from the edges you supply. If the graph changes, `add_node`, `add_edges` and `remove_edges` update the index. The [preprint](paper/main.pdf) gives the scoring equations and evaluation protocol.

| Input | Interface | Output |
| --- | --- | --- |
| Undirected, bipartite, multiplex or typed edges | `LinkPredictor` | Candidate rankings and, on supported presets, per-neighbour score contributions |
| Labelled molecules | `PropertyPredictor` | Predictions for a specific property or assay |
| An adverse-event feature matrix and labels | `SignalModel` | Reporting-signal scores from fitted gradient-boosted trees |

## Install

Use Python 3.10 or newer. From the checkout:

```sh
python -m pip install -e .
amethyst presets
```

The core uses NumPy and SciPy. Install `.[tdc]` for molecular properties, `.[signal]` for the adverse-event reader, or `.[ogb]` for Open Graph Benchmark loaders.

## Use

This example uses a made-up graph and runs offline.

<!-- test:run -->
```python
from amethyst import Graph, LinkPredictor

graph = Graph.from_edges([(0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (5, 4)], num_nodes=6)
predictor = LinkPredictor(graph)
print(predictor.rank(0, k=3))
explanation = predictor.explain(0, 4, top=3)
print(explanation.score, [(term.analogue, term.contribution) for term in explanation.terms])
```

Use `PropertyPredictor` with labelled training molecules and `SignalModel` with an adverse-event feature matrix and labels. The [usage guide](docs/usage.md) covers how to build and fit predictors with your own inputs.

## Results

![Grouped bar chart comparing Amethyst and Adamic–Adar. DDI Hits@20 is 0.688 versus 0.186, HuRI AUROC is 0.889 versus 0.771, and TWOSIDES AUROC is 0.961 versus 0.917.](images/benchmark-results.png)

The largest gain shown is on DDI. The zero-parameter preset scored **0.688 Hits@20** against **0.186** for Adamic–Adar on the same official split. The DDI index and graph used **18 MB** in the reference run. HuRI and TWOSIDES show smaller gains over Adamic–Adar on the project's own edge splits. Those rows report mean AUROC over five splits.

The frontier column lists the published leader where the benchmark has a comparable leaderboard. For project splits, the local baseline gives the direct comparison.

| Benchmark | Metric | Amethyst | Frontier model or same-split baseline |
| --- | --- | ---: | --- |
| OGB DDI | Hits@20 | 0.688 | [HyperFusion](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-ddi) 0.9972 |
| OGB BioKG | MRR | 0.804 | [RelEns](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-biokg) 0.9618 |
| OGB Collab | Hits@50 | 0.6202 | [HyperFusion](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-collab) 0.7129 |
| TDC hERG | AUROC | 0.894 | [MapLight + GNN](https://tdcommons.ai/benchmark/admet_group/20herg/) 0.880 |
| HuRI | AUROC | 0.889 | Adamic–Adar 0.771 locally. No verified frontier score on this split. |
| TWOSIDES | AUROC | 0.961 | Adamic–Adar 0.917 locally. No verified frontier score on this split. |
| FAERS kir3 FULL | AUPRC | 0.171 | Logistic regression 0.124 locally. No verified frontier score for this setup. |

The published OGB references lead on DDI, BioKG and Collab. The hERG score is an unsubmitted result with a known strict replay discrepancy. The [benchmark report](docs/benchmarks.md) includes all 22 TDC endpoints, dataset splits, memory measurements and replay caveats.

## Reproduce a benchmark

The synthetic scaling benchmark needs no dataset. It records the environment, query latency and memory as it varies graph size.

```sh
python -m pip install -e ".[bench]"
amethyst bench --suite scaling --tier offline --quick
```

For official DDI, BioKG and TDC results, follow the [reproduction guide](benchmarks/README.md). It lists the inputs, commands and archived checks each stage needs.

## Limitations

Graph scores rank candidates and can exceed 1. Isolated nodes provide no link evidence. Public test sets were reused during development, and comparisons with published leaderboard results were not controlled head-to-head runs. Adverse-event signals do not establish causation. Amethyst is research software for use outside clinical and regulatory decisions.

## Documentation and repository

- [Usage](docs/usage.md) covers installation, presets, prediction and verification.
- [`benchmarks/`](benchmarks) contains the runners, reference CSV and reproduction guide.
- [Data and artifacts](docs/artifacts.md) describes what ships and which inputs you need to supply.
- [`src/`](src), [`examples/`](examples) and [`tests/`](tests) contain the implementation, examples and tests.

## License

Amethyst's original code is licensed under [Apache 2.0](LICENSE). Source terms still apply to [data and fitted artifacts](docs/artifacts.md).

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software. The draft paper is available as a [PDF](paper/main.pdf) with [LaTeX source](paper/main.tex) and [references](paper/references.bib). Cite the source datasets for external inputs you use.
