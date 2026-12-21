# Replay the Collab default score

The `default` preset scores 0.6202162792203587 Hits@50 on the official ogbl-collab test year. This replay computes that number again from the public archive, with the intervals and comparisons recorded beside it.

From a source checkout:

```sh
python -m pip install -e ".[ogb]"
python scripts/fetch_benchmarks.py collab
python tools/replay_collab_default.py --out benchmarks/results/collab-default.json
```

The fetch command downloads the official archive, about 122 MB, to `data/ogbl-collab.zip`. It replaces a file already there once the download passes the zip check, which repairs an older copy without the test split. To keep that file, fetch with `--data data/collab-official` and pass `--archive data/collab-official/ogbl-collab.zip` to the replay.

The [tool](../tools/replay_collab_default.py) checks the SHA-256 of the three split files before loading them, builds the graph from the train and validation edges, and scores the official 46,329 positives and 100,000 negatives. It compares each result with the [recorded values](../benchmarks/references/collab_default.json) to within 1e-12. Exit 0 means all matched, 1 means a value differs and 2 means the input is missing or is another file. No saved scores are read, so this is a fresh prediction.

## Recorded result

| Method | Test Hits@50 | 95% interval, positives and negatives resampled | default minus method |
| --- | ---: | --- | --- |
| default | 0.6202 | 0.6060 to 0.6477 | |
| Adamic-Adar | 0.6312 | 0.6074 to 0.6563 | -0.0110 [-0.0288, +0.0071], underpowered |
| Resource allocation | 0.6292 | 0.6004 to 0.6563 | -0.0090 [-0.0286, +0.0120], underpowered |
| Common neighbours | 0.5282 | 0.5236 to 0.6563 | +0.0920 [-0.0216, +0.1167], tie |
| Jaccard | 0.5953 | 0.4905 to 0.6564 | +0.0250 [-0.0252, +0.1178], underpowered |
| Degree product | 0.1009 | 0.0865 to 0.1178 | +0.5194 [+0.4965, +0.5480], win |

The default does not beat Adamic-Adar or resource allocation here. We had already used this test year during development and in earlier studies, so a match tells you the number replicates. It is not a fresh test. The verdicts use Holm correction over the five comparisons with 1,500 draws at seed 2550.

## Where the value was recorded

- The later temporal study (V2-A5e) locked the settings and recorded the score, intervals and comparisons.
- The earlier [CONF-COLLABFIX](../preregistrations/preregistration_confcollabfix.locked.md) run recorded the same score as its secondary arm `C0`, the default recipe written separately from the package.

The original result records are not part of this checkout. The [recorded-values file](../benchmarks/references/collab_default.json) lists their SHA-256 values. Neither saved per-pair scores for the default, so the old runs cannot be rescored from arrays.

## Numbers that are not this one

| Value | What it is |
| --- | --- |
| 0.620885 | The CONF-COLLAB stacker (t29u), a fitted model. |
| 0.626562 | Variant C2 with direct evidence, replayed by stage `d2`. |
| 0.630599 | Adamic-Adar as computed by stage `d2`. This replay uses the package's baseline and gets 0.631246. The cause of the difference has not been investigated. |

Stage `d1` uses the validation year.

## Limits

The values matched on Windows 10, an Intel Core i7-14700K, Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1 and Torch 2.15.0. The bootstrap tracks the highest-scoring negatives, and tied scores among them can be ordered differently by another NumPy build or CPU. That could move an interval while the point scores still match. The tool then reports which values differ.
