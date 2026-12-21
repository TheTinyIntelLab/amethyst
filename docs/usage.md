# Using Amethyst

Install from the repository checkout with `python -m pip install -e .`. The graph API takes integer node IDs. Use `amethyst presets` to list the supported scoring presets.

| Input | Interface | Presets |
| --- | --- | --- |
| Undirected graph | `LinkPredictor` | `default`, `amethyst-ddi` |
| Multiplex graph | `LinkPredictor` | `default`, `multiplex-default` |
| Bipartite graph | `LinkPredictor` | `default`, `bipartite-auroc`, `bipartite-topk` |
| Typed graph | `LinkPredictor` | `typed-kg` |
| Labelled molecules | `PropertyPredictor` | `amethyst-admet`, `amethyst-tox` |
| Adverse-event features and labels | `SignalModel` | `amethyst-signal` |

If you already have candidate pairs, call `score`. If you want suggestions for one node, call `rank`. On supported presets, `explain` shows which analogues contributed to a score. When the input graph changes, `add_node`, `add_edges` and `remove_edges` refresh the affected index rows. The default `exact=True` also repairs rows that earlier `exact=False` calls left out of date, so the result matches a fresh rebuild. `exact=False` is approximate and can miss affected rows.

The score behind `explain` is a standard similarity-weighted neighbour vote. With the default `top=None`, `terms` lists every supporting analogue and `total()` matches `score` within a relative tolerance of 1e-6 for float32 presets or 1e-12 for float64 presets. `top=n` returns only the `n` largest terms. `score` stays complete, so `total()` can then be smaller. `amethyst explain` returns at most 10 terms unless you raise `--top`, and the `sum_of_terms` field in its JSON output covers only those returned.

`explanation.evidence` holds one entry per direction, such as `h->t`, computed over all retained analogues.

| Field | Value |
| --- | --- |
| `w_plus` | Retained weight of the analogues that have the edge |
| `w_raw` | Total retained weight, with nothing added |
| `f_raw` | `w_plus / w_raw`, or 0.5 when there is no evidence |
| `c` | `w_raw / (w_raw + 1)` |
| `den` | Pooling denominator: `max(w_raw, 1e-300)` for `bipartite-auroc` or an `eps=0` override, `w_raw + 1` for `bipartite-topk`, and `w_raw + 1e-9` for the other presets |
| `w`, `f` | Older names kept for compatibility. `w` equals `den` and `f` equals `w_plus / den` |

Use `w_raw` and `f_raw` when you want the NAL total evidence and frequency. Each direction adds `w_plus / den` to the score. With `bipartite-topk` that equals `f_raw * c`. A direction with no evidence adds zero, even though its `f_raw` is 0.5.

Node IDs run from 0 to one less than the node count on their side or type. A query outside that range, including a negative ID, raises `ValueError`. `amethyst rank` and `amethyst explain` print the message and exit with status 2. In the Python API, typed and multiplex queries need a relation ID, and omitting it also raises `ValueError`. For multiplex graphs, an explicit `relations` list must cover every relation ID used by the edges. A listed relation may have no edges.

Node and relation IDs in queries and `add_node` must be whole numbers. Node counts and relation IDs given to `Graph.from_edges` must also be non-negative. Integral floats such as `3.0` are accepted, while `2.5`, NaN and infinity raise `ValueError` instead of being truncated. The result limits, `k` in `rank` and `top` in `explain`, take `None` for no limit or a non-negative whole number. `0` returns an empty list, and negative or fractional limits raise `ValueError`, as do `-k` and `--top` on the command line.

If you pass `node_names` to `Graph.from_edges`, explanation terms carry the matching label. A node beyond the end of that list, such as one appended with `add_node`, has `name=None`. Your list is not modified. To label the two sides separately, pass a `(left, right)` tuple or a `{"left": ..., "right": ...}` dictionary. In a typed graph, left names the head side and right the tail side. All relations share these lists, so side labels fit only graphs whose relations use the same pair of node types.

Each explanation term has a `direction` that says whose analogues it lists: `h->t` for the head's and `t->h` for the tail's. Symmetrised relations return both. A typed query with `direction="head"` on a relation that is not symmetrised explains from the tail's side: its terms and `evidence` key are `t->h`, its analogue IDs belong to the tail type and, when the relation joins two types, their names come from the right-side list. When head and tail share a type, reverse terms take their names from the left-side list. `head`, `tail` and the pairs passed to `score` stay in `(head, tail)` order.

The command line accepts headerless two-column edge lists or an `.npz` file containing an `edges` array. A text file ending in `.csv` is comma-separated, and any other text file is split on whitespace. A header, a third column such as a weight or relation ID, or a non-integer field is rejected with an error and exit status 2, so reduce the file to its two ID columns first. Specify the node count if the edge list omits isolated nodes.

An `.npz` file may also store node counts as `N`, or as `NG` and `ND` (`ND` is the right side of a bipartite graph). Each count must be one non-negative whole number, either a scalar or a one-element array, and `--num-nodes` or `--num-right` takes precedence. A missing `edges` array, a non-numeric array, a bad count or an unreadable archive is rejected with an error and exit status 2.

```sh
amethyst rank --edges edges.csv --num-nodes 6 --head 0 -k 3
amethyst explain --edges edges.csv --num-nodes 6 --head 0 --tail 4
```

Install `.[tdc]` for molecular properties or `.[signal]` for the adverse-event reader. You bring the training data, and you need permission to use it. The molecular reader keeps training fingerprints and labels. The signal reader requires the same feature definitions at training and prediction time. For the historical Signal evaluation, see the [private handoff instructions](../benchmarks/README.md#use-the-private-research-handoff).

For local changes, install `.[dev]` and run `python -m pytest`. The [reproduction guide](../benchmarks/README.md) lists the benchmark commands, datasets and archive dependencies.
