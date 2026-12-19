# Using Amethyst

Install from the repository checkout with `python -m pip install -e .`. The graph API takes integer node IDs. Use `amethyst presets` to list the supported scoring presets.

| Input | Interface | Presets |
| --- | --- | --- |
| Undirected or multiplex graph | `LinkPredictor` | `default`, `multiplex-default`, `amethyst-ddi` |
| Bipartite graph | `LinkPredictor` | `default`, `bipartite-auroc`, `bipartite-topk` |
| Typed graph | `LinkPredictor` | `typed-kg` |
| Labelled molecules | `PropertyPredictor` | `amethyst-admet`, `amethyst-tox` |
| Adverse-event features and labels | `SignalModel` | `amethyst-signal` |

Use `score` when you already have candidate pairs and `rank` when you want suggestions for one node. On supported presets, `explain` shows which analogues contributed to a score. When the input graph changes, `add_node`, `add_edges` and `remove_edges` refresh the affected index rows.

The command line accepts headerless two-column edge lists or an `.npz` file containing an `edges` array. Specify the node count if the edge list omits isolated nodes.

```sh
amethyst rank --edges edges.csv --num-nodes 6 --head 0 -k 3
amethyst explain --edges edges.csv --num-nodes 6 --head 0 --tail 4
```

Install `.[tdc]` for molecular properties or `.[signal]` for the adverse-event reader. Supply your own permitted training inputs. The molecular reader keeps training fingerprints and labels. The signal reader requires a feature matrix with the same feature definitions at training and prediction time. The historical Signal evaluation also needs a knowledge base and reconstruction inputs that are unavailable in the distribution folder.

For local changes, install `.[dev]` and run `python -m pytest`. The [reproduction guide](../benchmarks/README.md) lists the benchmark commands, datasets and archive dependencies.
