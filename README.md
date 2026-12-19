---
license: mit
tags:
  - graph-link-prediction
  - interpretable-machine-learning
---

<div align="center">
  <!-- Logo slot: <img src="images/logo.png" width="160" alt="Amethyst logo" /> -->
  <h1>Amethyst</h1>
  <p>Interpretable analogy models for graphs, molecules and adverse-event signals</p>
</div>

<p align="center">
  <a href="https://thetinyintelligencelab.vercel.app/">The Tiny Intelligence Lab</a>
</p>

<p align="center">
  <a href="#use">Models</a> &middot;
  <a href="#install">Quick start</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="benchmarks/README.md">Reproduce</a> &middot;
  <a href="docs/artifacts.md">Files and downloads</a> &middot;
  <a href="#license">License</a> &middot;
  <a href="#citation">Citation</a>
</p>

Amethyst uses similar examples to score candidate graph links, estimate molecular properties and rank adverse-event signals. The graph models learn zero parameters and expose the neighbours that contributed to each score. Molecular and signal models use their own training inputs.

## How it works

A graph predictor indexes the nodes most similar to each query node, then scores candidates from the links those neighbours have. The predictor stores the graph and its index, and supported presets can break a score into individual contributions. Molecular readers use similarities to labelled training molecules. The adverse-event reader fits gradient-boosted trees on supplied features.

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

Use `PropertyPredictor` with labelled training molecules and `SignalModel` with an adverse-event feature matrix and labels. The [usage guide](docs/usage.md) covers how to build and fit predictors with your own inputs. GitHub and Hugging Face use the same [repository files](docs/artifacts.md).

## Results

| Benchmark | Metric | Amethyst | Published comparison |
| --- | --- | ---: | ---: |
| OGB DDI | Hits@20 | 0.688 | 0.9972 HyperFusion |
| OGB BioKG | MRR | 0.804 | 0.9618 RelEns |
| OGB Collab | Hits@50 | 0.6202 | 0.7129 HyperFusion |
| TDC hERG | AUROC | 0.894 | 0.880 MapLight + GNN |

These are recorded results and published reference scores. The hERG result has strict replay discrepancies and has not been submitted. The [benchmark report](docs/benchmarks.md) covers local baselines and evaluation conditions. The [reproduction guide](benchmarks/README.md) shows how to rerun the benchmarks and which inputs each stage needs.

## Limitations

Graph scores rank candidates and can exceed 1. Isolated nodes provide no link evidence. Public test sets were reused during development, and comparisons with published leaderboard results were not controlled head-to-head runs. Adverse-event signals do not establish causation. Amethyst is research software for use outside clinical and regulatory decisions.

## Documentation and repository

- [Usage](docs/usage.md) covers installation, presets, prediction and verification.
- [`benchmarks/`](benchmarks) contains the runners, reference CSV and reproduction guide.
- [Files and downloads](docs/artifacts.md) describes what ships and where larger artifacts belong.
- [`src/`](src), [`examples/`](examples) and [`tests/`](tests) contain the implementation, examples and tests.

## License

Amethyst's original code is licensed under [MIT](LICENSE). Data and fitted artifacts are subject to their source terms, as described in the [files guide](docs/artifacts.md).

## Citation

Use [CITATION.cff](CITATION.cff) to cite Amethyst. Cite the source studies and datasets for any external inputs you use.
