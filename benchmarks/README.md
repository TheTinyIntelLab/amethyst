# Reproduce the benchmarks

Use a separate output directory for each run so you can trace its scores to the inputs and settings. The locked protocols and reference results stay in the checkout. The [preprint](../paper/main.pdf) explains how the main comparisons were constructed.

## Run without datasets

From a checkout:

```sh
python -m pip install -e ".[bench]"
amethyst bench --suite scaling --tier offline --quick --out benchmarks/results/scaling-quick
```

The runner generates seeded Chung–Lu graphs and measures index construction, query latency and memory for Amethyst, Adamic–Adar, resource allocation and common neighbours. Omit `--quick` to sweep graph size and mean degree. Each timing cell runs in a fresh process. The runner records the CPU, dependencies and background CPU activity. Treat timings flagged as noisy as diagnostic. For a fair comparison, use the same hardware, seed, thread count and repeat count.

## Replay recorded evaluations

The [acceptance dependency pins](../requirements-acceptance.txt) record the reference Python 3.13 environment. Install the extras for the stages you intend to run. For DDI and BioKG:

```sh
python -m pip install -e ".[ogb,bench]"
python tools/download_data.py ddi biokg
python benchmarks/replay.py --stages ddi biokg-full --no-timing --out benchmarks/results/ogb
```

Use `python benchmarks/replay.py --help` for the exact stage names. The runner checks the [locked protocols](../preregistrations) and uses the acceptance functions from the research checkout. It writes a report, one JSON file per selected stage, and a run record containing the environment, input locations and expected-values digest. Compare fresh scalars with [expected values and tolerances](../results/acceptance_expected.json) and the [reference benchmark CSV](reference_results/i7-14700K/results.csv). Exit 1 means a strict failure was measured. Exit 2 means a selected metric could not run. Check the stage notes for the missing input.

| Evaluation | Inputs and invocation | Method |
| --- | --- | --- |
| OGB DDI | Fetch `ddi` with the command above. Use `--stages ddi`. | Train-edge graph, official Hits@20 negatives and evaluator, with conventional baselines. The per-score check needs archived golden arrays. |
| OGB BioKG | Fetch `biokg`. Use `--stages biokg-full` or `biokg-valid`. | Official relation-typed splits and corruptions. Report MRR across head and tail queries. |
| OGB Collab | Run `python scripts/fetch_benchmarks.py collab`. Use `--stages d1 d2`. | Temporal split with official negatives, comparing structural baselines on the graph each stage specifies. |
| TDC graph datasets | Install `.[tdc]`. Obtain the permitted datasets with `python tools/download_data.py tdc`. Use `--stages graphs stab`. | Project edge splits and seeded negative sampling. DrugBank scores carry the reverse-edge sampling caveat in the [benchmark report](../docs/benchmarks.md). |
| TDC ADMET and toxicity | Install `.[tdc]` and run `python tools/download_data.py admet`. Use `--stages tdc`. | Fixed scaffold tests with recorded development seeds and per-endpoint metrics. The recipes include hERG, AMES and DILI. |
| FAERS Signal | Install `.[signal-build]` and supply the required historical inputs. Use `--stages signal`. | Predict the later time window, score AUPRC and compare against logistic regression. A complete reconstruction requires the project's missing knowledge-base build and independently verified input provenance. |

To check DDI on an official split without the archived per-score arrays, run `amethyst ddi --data data/ddi_split.npz --split test`. For a single molecular assay, run `amethyst tdc --data data/tdc --task herg --split test`. Run these from the editable checkout so the CLI can find the checked-in protocols.

## Reproduction boundaries

- The archived golden checks and original offline accuracy, latency and memory suites require the research fixtures and score arrays. If you have authorized copies, set `AMETHYST_REFERENCE_DATA` to the directory containing `fixtures/` and `golden/`, then run `amethyst verify --offline` or `amethyst bench --tier offline`. Verify the file identities against the [fixture manifest](references/fixtures.json) and [golden checksums](references/golden.sha256) before replaying the archive. Fresh official-data runs and synthetic scaling have their own entry points above.
- Signal acquisition and feature-build scripts are included. The historical `data/realkb.json` has no reproducible builder in this checkout, so the original Signal results cannot be rebuilt from provider downloads alone. The [input manifest](../results/faers-input-manifest.json) documents recorded input identity.
- The `d1` and `d2` stages replay the original Collab analogy variants. The 0.6202 default-preset score and its joint-bootstrap contrasts came from a separate temporal study with a sealed split ledger. The 21-task scaffold-resplit comparison also has its own selection, split and prediction records. Both studies stay in the research checkout. The shared acceptance runner cannot substitute for those protocols.
- Published leaderboard scores are outside observations. The [benchmark report](../docs/benchmarks.md) records the comparison context. An independent rerun would require each competitor's implementation and matching evaluation inputs.
