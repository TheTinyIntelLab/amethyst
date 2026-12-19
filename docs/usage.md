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

Node IDs run from 0 to one less than the node count on their side or type. A query outside that range, including a negative ID, raises `ValueError`. `amethyst rank` and `amethyst explain` print the message and exit with status 2. In the Python API, typed and multiplex queries need a relation ID, and omitting it also raises `ValueError`. For multiplex graphs, an explicit `relations` list must cover every relation ID used by the edges. A listed relation may have no edges.

If you pass `node_names` to `Graph.from_edges`, explanation terms carry the matching label. A node beyond the end of that list, such as one appended with `add_node`, has `name=None`. Your list is not modified.

The command line accepts headerless two-column edge lists or an `.npz` file containing an `edges` array. Specify the node count if the edge list omits isolated nodes.

```sh
amethyst rank --edges edges.csv --num-nodes 6 --head 0 -k 3
amethyst explain --edges edges.csv --num-nodes 6 --head 0 --tail 4
```

Install `.[tdc]` for molecular properties or `.[signal]` for the adverse-event reader. Supply your own permitted training inputs. The molecular reader keeps training fingerprints and labels. The signal reader requires the same feature definitions at training and prediction time. For the historical Signal evaluation, see the [private handoff instructions](../benchmarks/README.md#use-the-private-research-handoff).

For local changes, install `.[dev]` and run `python -m pytest`. The [reproduction guide](../benchmarks/README.md) lists the benchmark commands, datasets and archive dependencies.
