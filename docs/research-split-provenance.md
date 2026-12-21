# Historical split provenance

The fixed-test protocol held the official test partition constant and generated train and validation partitions from the official development rows. The historical index export used seeds 0–5 and extended a nine-task subset through seed 20. The locked fixed-test comparison used seeds 1–5, and the separate nine-task sensitivity run used seeds 1–20.

A separate comparison used pooled resplits across 21 tasks and seeds 11–15. The reported read-only re-score of saved predictions used Holm correction across the combined 42 contrasts and recovered the following counts.

| Protocol | Wins | Losses | Underpowered |
| --- | ---: | ---: | ---: |
| Official fixed test | 1 | 4 | 16 |
| Pooled resplits | 0 | 6 | 15 |

Those counts come from re-scoring saved predictions, with no model refitted. You cannot repeat that check from this release, because it does not include the split memberships or prediction bundles.

## Regenerate positional indices from existing memberships

The [helper](../tools/regenerate_split_indices.py) converts caller-supplied train and validation memberships into zero-based positions in the caller's ordered source list. It preserves each partition's input order. Repeated identifiers consume source positions in source order, with training taking its occurrences first. Supply a distinct identifier per row when duplicate occurrences represent different records.

For example, save this synthetic input as `memberships.json` and run `python tools/regenerate_split_indices.py memberships.json` from the repository root.

```json
{
  "source": ["a", "b", "a", "c"],
  "train": ["b", "a"],
  "valid": ["c", "a"]
}
```

The command prints `{"train_idx": [1, 0], "valid_idx": [3, 2]}`. The supplied memberships must exhaust the source occurrences. To recreate historical positions, callers need the original source order and ordered memberships for the chosen split. This utility performs the positional mapping only.
