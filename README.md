<div align="center">
  <img src="images/logo.png" width="160" alt="Amethyst logo" />
  <h1>Amethyst</h1>
  <p>Rank missing links in a graph, and see which neighbours voted for each one</p>
</div>

<div align="center">
  <a href="https://thetinyintelligencelab.vercel.app/"><img src="images/lab_badge.svg" alt="Website: The Tiny Intelligence Lab" /></a>
  <a href="#install"><img src="images/version_badge.svg" alt="Version 1.0.0" /></a>
  <a href="#install"><img src="images/python_badge.svg" alt="Python 3.10 or newer" /></a>
  <a href="paper/main.pdf"><img src="images/paper_badge.svg" alt="Research preprint" /></a>
  <a href="LICENSE"><img src="images/license_badge.svg" alt="Code license: Apache 2.0" /></a>
</div>

<p align="center">
  <a href="#use">Models</a> &middot;
  <a href="https://huggingface.co/TheTinyIntelLab/amethyst">Hugging Face</a> &middot;
  <a href="#results">Evaluation</a> &middot;
  <a href="#install">Quick start</a> &middot;
  <a href="#license">License</a> &middot;
  <a href="#citation">Citation</a>
</p>

<p align="center"><a href="paper/main.pdf">Read the research preprint</a></p>

Say two drugs interact with nearly the same set of other drugs, and one of them also interacts with a third. That third drug is worth checking for the other one. Amethyst ranks missing links in a graph this way. The graph scorer has no learned parameters, and on supported presets you can ask it which neighbours a score came from. The package also has small readers for molecular properties and adverse-event reports.

<img src="images/architecture.svg" alt="A six-node example worked by hand. Squared Jaccard weights become normalized votes, and node 4 ranks first for node 0 at 2.0. The last panel shows how Hits at 20 is measured on the official DDI split." width="100%">

## How it works

For each node, the scorer finds the nodes whose neighbourhoods overlap with it most (its analogues) and lets them vote with the edges they already have. Closer analogues get heavier votes. On an undirected graph it adds the votes from both ends of the link. On a typed graph you pick the relation and direction. The `default` preset squares the Jaccard overlap and keeps up to 50 analogues per node, plus any ties at the cutoff.

This is standard similarity-weighted neighbour voting, and we don't claim it as new. `explain` breaks a score into one term per analogue without changing it. The project grew out of work on Non-Axiomatic Logic, which would call the votes for a link positive evidence and all the votes together total evidence. That reading gave us the confidence-weighted bipartite variant, `w+ / (w + 1)`. Nothing in the graph results shows that they need the logic.

The index comes from the edges you supply, so there is nothing to retrain when the graph changes. `add_node`, `add_edges` and `remove_edges` update it in place. The [preprint](paper/main.pdf) gives the scoring equations and evaluation protocol.

| Input | Interface | Output |
| --- | --- | --- |
| Undirected, bipartite, multiplex or typed edges | `LinkPredictor` | Candidate rankings and, on supported presets, per-neighbour score contributions |
| Labelled molecules | `PropertyPredictor` | Predictions for a specific property or assay |
| An adverse-event feature matrix and labels | `SignalModel` | Reporting-signal scores from fitted gradient-boosted trees |

## Install

Use Python 3.10 or newer. Download the wheel from the [v1 release](https://github.com/TheTinyIntelLab/amethyst/releases/tag/v1.0.0) or from [Hugging Face](https://huggingface.co/TheTinyIntelLab/amethyst), then install it from the directory where you saved it:

```sh
python -m pip install ./amethyst-1.0.0-py3-none-any.whl
amethyst --version
```

For development, install from the checkout:

```sh
python -m pip install -e .
amethyst presets
```

The core uses NumPy and SciPy. Install `.[tdc]` for molecular properties, `.[signal]` for the adverse-event reader, or `.[ogb]` for Open Graph Benchmark loaders.

## Use

Here is the graph from the picture above. It runs offline.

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

For molecules, fit `PropertyPredictor` on your labelled training set. For adverse events, `SignalModel` takes a feature matrix and labels. The [usage guide](docs/usage.md) covers both with your own inputs.

## Results

### Matched local comparisons

Adamic–Adar is the baseline to beat here: also untrained, also computed from shared neighbours. Each row runs both methods on the same inputs, split and metric.

| Dataset and metric | Amethyst `default` | Amethyst tuned | Adamic–Adar |
| --- | ---: | ---: | ---: |
| OGB DDI, Hits@20 | 0.573216 | 0.688034 (`amethyst-ddi`) | 0.186075 |
| HuRI*, AUROC | 0.889410 | 0.889507 (`legacy-huri`) | 0.771360 |
| TWOSIDES*, AUROC | 0.961365 | 0.963528 (`legacy-twosides`) | 0.917047 |

![Matched default, tuned and Adamic–Adar scores for DDI, HuRI and TWOSIDES. Exact values are in the table above.](images/benchmark-results.svg)

\* Means over five project splits. The tuned presets were fixed before this rerun. See the [per-split scores and replay](docs/benchmarks.md#matched-tuned-graph-presets). No verified frontier score on these splits.

In the reference run the tuned DDI preset retained 18 MB of graph and index arrays, and the process that built them peaked at about 386 MB resident. The [benchmark report](docs/benchmarks.md) includes all 22 TDC endpoints, dataset splits, memory measurements and replay caveats.

### Published leaderboard references

Trained models score higher. The published leaders are ahead of Amethyst on DDI and BioKG, and their Collab scores are above 0.6202 too, though we haven't verified that the Collab splits match. These numbers come from public leaderboards. We did not rerun them beside Amethyst, so they are not matched comparisons. A [fresh replay](docs/collab-default-replay.md) from the checksummed official archive reproduces our 0.6202, on a test year we had already used during development.

![Published reference scores for OGB DDI, BioKG and Collab, not matched runs. DDI shows Amethyst's tuned and default presets, BioKG shows Amethyst's typed scorer, and Amethyst's Collab score is listed separately because it has no verified comparison with the published scores.](images/frontier-results.svg)

| Benchmark | Metric | Amethyst | Published #1 | Published #2 |
| --- | --- | ---: | --- | --- |
| [OGB DDI](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-ddi) | Hits@20 | 0.688034 tuned, 0.573216 default | HyperFusion 0.9972 | ELGNN 0.9777 |
| [OGB BioKG](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-biokg) | MRR | 0.804 | RelEns 0.9618 | ComplEx² 0.8583 |
| [OGB Collab](https://ogb.stanford.edu/docs/leader_linkprop/#ogbl-collab) | Hits@50 | 0.6202† (split match unverified) | HyperFusion 0.7129 | GIDN@YITU 0.7096 |

† Recorded by a later temporal study and [replayed from the official archive](docs/collab-default-replay.md). The `d1` and `d2` stages do not compute it.

This checkout records snapshot dates for HyperFusion on DDI and RelEns on BioKG (4 December 2026) and HyperFusion on Collab (2 December). It records no retrieval date for ELGNN, ComplEx² or GIDN@YITU.

### Molecular note: TDC hERG

`amethyst-tox` recorded a five-seed mean of 0.894 AUROC on hERG, with five fitted parameters and a labelled reference store. That is numerically above [the board's](https://tdcommons.ai/benchmark/admet_group/20herg/) MapLight + GNN (0.880, snapshot of 27 November 2026) and CFA (0.875, no recorded retrieval date). Please don't read it as a leaderboard placement. An earlier study of ours had already scored this fixed scaffold test before the recipe was locked, although the recipe was selected on validation splits. Nothing was submitted and no competitor was rerun. The mean also missed strict replay, with 0.894168 replayed against 0.894138 recorded and a tolerance of 2e-6.

## Reproduce a benchmark

Start with the synthetic scaling benchmark, which needs no dataset. It varies the graph size and records query latency, memory and the environment.

```sh
python -m pip install -e ".[bench]"
amethyst bench --suite scaling --tier offline --quick
```

For official DDI, BioKG and TDC results, follow the [reproduction guide](benchmarks/README.md). It lists the inputs, commands and replay status.

## Limitations

A graph score is for ranking. It can exceed 1, so don't treat it as a probability. A node with no edges gives the scorer nothing to work with. We reused public test sets during development, and the leaderboard comparisons are not controlled head-to-head runs. On the Collab test year, the default preset does not beat Adamic–Adar.

The historical Windows audit recorded 28 distinct numerical pairs outside strict tolerance. With the release code on Linux AVX-512, 64 of 80 TDC prediction arrays matched bit-for-bit and all 80 scores matched at published precision. The Windows hepatocyte seed-5 difference did not recur on Linux. On the full Collab validation split, Hits@50 was 0.6301 for Adamic–Adar, 0.5978 for analogy voting and 0.5938 for Jaccard. Adamic–Adar and Jaccard matched exactly, and the locked ordering held. The Windows FAERS rebuild passed all 12 replay checks within tolerance. See the [replay status](benchmarks/README.md#replay-status) for details.

An adverse-event signal does not mean the drug caused the event. Amethyst is research software. Do not use it to make clinical or regulatory decisions.

## Documentation and repository

- [Usage](docs/usage.md) covers installation, presets, prediction and verification.
- [`benchmarks/`](benchmarks) contains the runners, reference CSV and reproduction guide.
- [`src/`](src), [`examples/`](examples) and [`tests/`](tests) contain the implementation, examples and tests.

## License

Amethyst's original code is licensed under [Apache 2.0](LICENSE). Source terms still apply to [data and fitted artifacts](benchmarks/README.md#data-and-redistribution).

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software. The preprint is available as a [PDF](paper/main.pdf) with [LaTeX source](paper/main.tex) and [references](paper/references.bib). Cite the source datasets for external inputs you use.
