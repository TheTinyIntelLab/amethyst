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

<img src="images/architecture.svg" alt="A worked prediction shows how squared Jaccard weights become normalized votes and rank node 4 first for node 0 at 2.0. The final panel explains how the official DDI split turns scores into Hits at 20." width="100%">

## How it works

The graph scorer measures neighbourhood overlap, weights the closest analogues and pools their existing edges. On an undirected graph, it adds the evidence in both directions. On a typed graph, it uses the requested relation and direction. The `default` preset weights Jaccard overlap and uses up to 50 analogues per node, keeping ties at the cutoff.

The scoring rule is standard similarity-weighted neighbour voting, and Amethyst does not claim it as new. `explain` splits the vote into one term per analogue, so you can see which neighbours supplied it. That split reports the score and does not change it. The Non-Axiomatic Logic reading calls the same totals positive and total evidence, and it motivates the confidence-weighted bipartite variant, `w+ / (w + 1)`. The graph results do not show that they need the logic.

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

With the default `top=None`, `explain` returns every supporting term, and their contributions add up to the score within floating-point tolerance. A limit such as `top=3` shortens the list only. The score still counts every term.

The example uses the `default` preset. On the official OGB DDI split that preset recorded 0.573216 Hits@20, and the tuned `amethyst-ddi` preset recorded 0.688034.

Use `PropertyPredictor` with labelled training molecules and `SignalModel` with an adverse-event feature matrix and labels. The [usage guide](docs/usage.md) covers how to build and fit predictors with your own inputs.

## Results

### Matched local comparisons

Each row runs Amethyst and Adamic–Adar on the same inputs, split and metric.

| Dataset and metric | Amethyst `default` | Amethyst tuned | Adamic–Adar |
| --- | ---: | ---: | ---: |
| OGB DDI, Hits@20 | 0.573216 | 0.688034 (`amethyst-ddi`) | 0.186075 |
| HuRI*, AUROC | 0.889410 | 0.889507 (`legacy-huri`) | 0.771360 |
| TWOSIDES*, AUROC | 0.961365 | 0.963528 (`legacy-twosides`) | 0.917047 |

![Matched default, tuned and Adamic–Adar scores for DDI, HuRI and TWOSIDES. Exact values are in the table above.](images/benchmark-results.svg)

\* Means over five project splits. The tuned presets were fixed before this rerun. See the [per-split scores and replay](docs/benchmarks.md#matched-tuned-graph-presets). No verified frontier score on these splits.

In the reference run the tuned DDI preset retained 18 MB of graph and index arrays, and the process that built them peaked at about 386 MB resident. The [benchmark report](docs/benchmarks.md) includes all 22 TDC endpoints, dataset splits, memory measurements and replay caveats.

### Published leaderboard references

These scores come from public leaderboards and were not rerun beside Amethyst. They show the distance to trained models and are not matched comparisons. The Amethyst Collab score, 0.6202, has no verified comparison with the published Collab scores. A [fresh replay](docs/collab-default-replay.md) from the checksummed official archive reproduces it, on a test year that was reused during development.

![Published reference scores for OGB DDI, BioKG and Collab, not matched runs. DDI shows Amethyst's tuned and default presets, BioKG shows Amethyst's typed scorer, and Amethyst's Collab score is listed separately because it has no verified comparison with the published scores.](images/frontier-results.svg)

| Benchmark | Metric | Amethyst | Published #1 | Published #2 |
| --- | --- | ---: | --- | --- |
| [OGB DDI](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-ddi) | Hits@20 | 0.688034 tuned, 0.573216 default | HyperFusion 0.9972 | ELGNN 0.9777 |
| [OGB BioKG](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-biokg) | MRR | 0.804 | RelEns 0.9618 | ComplEx² 0.8583 |
| [OGB Collab](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-collab) | Hits@50 | 0.6202† (split match unverified) | HyperFusion 0.7129 | GIDN@YITU 0.7096 |

† Recorded by a later temporal study and [replayed from the official archive](docs/collab-default-replay.md). The `d1` and `d2` stages do not compute it.

The published scores are higher than Amethyst's on DDI and BioKG. The published Collab scores are also higher than 0.6202, subject to the unverified split match. This checkout records snapshot dates for HyperFusion on DDI and RelEns on BioKG (4 December 2026) and HyperFusion on Collab (2 December). It records no retrieval date for ELGNN, ComplEx² or GIDN@YITU.

### Molecular note: TDC hERG

`amethyst-tox` recorded a five-seed mean of 0.894 AUROC on hERG, with five fitted parameters and a labelled reference store. That is numerically above [the board's](https://tdcommons.ai/benchmark/admet_group/20herg/) MapLight + GNN (0.880, snapshot of 27 November 2026) and CFA (0.875, no recorded retrieval date). Do not read it as a leaderboard placement. An earlier study had already scored this fixed scaffold test before this recipe was locked, although the recipe was selected on validation splits. Nothing was submitted and no competitor was rerun. The mean also missed strict replay, with 0.894168 replayed against 0.894138 recorded and a tolerance of 2e-6.

## Reproduce a benchmark

The synthetic scaling benchmark needs no dataset. It records the environment, query latency and memory as it varies graph size.

```sh
python -m pip install -e ".[bench]"
amethyst bench --suite scaling --tier offline --quick
```

For official DDI, BioKG and TDC results, follow the [reproduction guide](benchmarks/README.md). It lists the inputs, commands and archived checks each stage needs. The [claim-to-evidence index](paper/evidence.md) shows which preprint figures replay, which miss their strict tolerance and which rest on archived records.

## Limitations

Graph scores rank candidates and can exceed 1. Isolated nodes provide no link evidence. Public test sets were reused during development, and comparisons with published leaderboard results were not controlled head-to-head runs. Adverse-event signals do not establish causation. Amethyst is research software for use outside clinical and regulatory decisions.

## Documentation and repository

- [Usage](docs/usage.md) covers installation, presets, prediction and verification.
- [`benchmarks/`](benchmarks) contains the runners, reference CSV and reproduction guide.
- [Claim-to-evidence index](paper/evidence.md) maps the preprint's benchmark claims to protocols, records and replay status.
- [Data and artifacts](docs/artifacts.md) describes what ships and which inputs you need to supply.
- [`src/`](src), [`examples/`](examples) and [`tests/`](tests) contain the implementation, examples and tests.

## License

Amethyst's original code is licensed under [Apache 2.0](LICENSE). Source terms still apply to [data and fitted artifacts](docs/artifacts.md).

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software. The draft paper is available as a [PDF](paper/main.pdf) with [LaTeX source](paper/main.tex) and [references](paper/references.bib). Cite the source datasets for external inputs you use.
