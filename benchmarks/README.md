# Reproduce the benchmarks

Use a separate output directory for each run so you can trace its scores to the inputs and settings. The locked protocols and reference results stay in the checkout. The [preprint](../paper/main.pdf) explains how the main comparisons were constructed, and the [claim-to-evidence index](../paper/evidence.md) lists the protocol, record and replay status for each headline claim.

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

`amethyst verify --rerun --stages ...` runs the same stages with the same exit codes. It writes to a new `results/acceptance_runs/<UTC time>/` directory, so earlier results are never mixed in, and copies the report to `docs/verification/acceptance_report.md`. Leaving out `--stages` requests every stage.

### Verification modes

All modes run from a source checkout and first check the preregistration digests.

| Command | Checks |
| --- | --- |
| `amethyst verify --offline` | The two DDI golden-array scores. Without the archived arrays they are `NOT RUN` and the exit code is 2. |
| `amethyst verify` | The `--offline` checks, then the legacy v0.1 records if `results/study_recipe.json` is present. The records are optional: without the file they are reported `NOT RUN` and do not change the exit code. |
| `amethyst verify --rerun` | The requested acceptance stages. Archived golden arrays are needed only for the rows that compare with them. |

`verify`, `replay.py` and `amethyst bench` exit 1 on any strict `FAIL`, including a row with an `amended` label. `HW_NOISE` and `REF_ISA` repeat a diagnosis made for that row in a recorded run. A new run does not test the cause again.

| Evaluation | Inputs and invocation | Method |
| --- | --- | --- |
| OGB DDI | Fetch `ddi` with the command above. Use `--stages ddi`. | Train-edge graph, official Hits@20 negatives and evaluator, with conventional baselines. The per-score check needs archived golden arrays. |
| OGB BioKG | Fetch `biokg`. Use `--stages biokg-full` or `biokg-valid`. | Official relation-typed splits and corruptions. Report MRR across head and tail queries. |
| OGB Collab | Run `python scripts/fetch_benchmarks.py collab`. Use `--stages d1 d2`. | Temporal split with official negatives, comparing structural baselines on the graph each stage specifies. |
| TDC graph datasets | Install `.[tdc]`. Obtain the permitted datasets with `python tools/download_data.py tdc`. Use `--stages graphs stab`. | Project edge splits and seeded negative sampling. DrugBank scores carry the reverse-edge sampling caveat in the [benchmark report](../docs/benchmarks.md). |
| TDC ADMET and toxicity | Install `.[tdc]` and run `python tools/download_data.py admet`. Use `--stages tdc`. | Fixed scaffold tests with recorded development seeds and per-endpoint metrics. The recipes include hERG, AMES and DILI. |
| FAERS Signal | Install `.[signal-build]` and supply the historical inputs. Use `--stages signal`. | Predict the later time window, score AUPRC and compare against logistic regression. The research handoff supplies the recovered knowledge-base builder. |

To check DDI on an official split without the archived per-score arrays, run `amethyst ddi --data data/ddi_split.npz --split test`. For a single molecular assay, run `amethyst tdc --data data/tdc --task herg --split test`. Run these from the editable checkout so the CLI can find the checked-in protocols.

## Reproduction boundaries

- The archived golden checks and original offline accuracy, latency and memory suites require the research fixtures and score arrays. If you have authorized copies, set `AMETHYST_REFERENCE_DATA` to the directory containing `fixtures/` and `golden/`, then run `amethyst verify --offline` or `amethyst bench --tier offline`. Verify the file identities against the [fixture manifest](references/fixtures.json) and [golden checksums](references/golden.sha256) before replaying the archive. Fresh official-data runs and synthetic scaling have their own entry points above.
- Signal acquisition and feature-build scripts are included. Rebuilding `realkb.json` also needs the recovered builder, pinned inputs and ordered endpoint list from the research handoff. All 19 local quarterly FAERS archives matched the [input manifest](../results/faers-input-manifest.json). Matrix reconstruction and model replay are separate checks.
- The `d1` and `d2` stages replay the original Collab analogy variants. The 0.6202 default-preset score and its joint-bootstrap contrasts came from a later temporal study with its own sealed split ledger. The 21-task scaffold-resplit comparison used a separate set of fits and predictions from the earlier CONF-TDC3 fixed-test results. Both later study records stay in the research checkout.
- Published leaderboard scores are outside observations. The [benchmark report](../docs/benchmarks.md) records the comparison context. An independent rerun would require each competitor's implementation and matching evaluation inputs.

## Use the private research handoff

Keep the extracted handoff outside this checkout. From its root, run `sha256sum -c SHA256SUMS.txt` or the equivalent SHA-256 check on your platform before using any files. The handoff is an input to local reproduction.

| Record | Verification and use |
| --- | --- |
| FAERS knowledge base | Stage the two checksum-matched OnSIDES label snapshots under `pvnal/20230309/` and `pvnal/20240312/` in a local input directory. Put the handoff's `atc.json` and `positives_revision_v20240312.csv` in `pvnal/`. Run the handoff's `rebuild_realkb.py` with the input directory and an output JSON path. The 1,105-drug output reproduced SHA-256 `c604065fe9b13975b3a9943644334c2e9865b30bc9b08836d60068b4d63aef8b` byte for byte. Use that file with `scripts/build_faers_asof.py --kb` for a fresh feature build. All 12 Signal checks passed their existing tolerances when replayed on the local cached matrices. That replay did not rebuild the matrices from raw quarterly reports. |
| Collab | The archived split arrays match their recorded hashes. The 1,200/8,000 and 6,000/40,000 validation indices were regenerated in the recorded draw order with `default_rng(0)`. The archived t29u score arrays replay the stacker and Adamic–Adar test scores. The later default-preset result has a separate verified ledger receipt. |
| TDC scaffold splits | The supplied folds were regenerated with PyTDC 0.3.6 from fixed seeds. All 267 folds partition their development sets, and their fixed test labels match the archived predictions after the locked float32 conversion. All 220 CONF-TDC3 per-model, per-seed metrics replayed to the six decimals in the archived report. This checks saved predictions. The later 21-task scaffold study has separate fit and prediction records. |
| Fixtures and golden arrays | Set `AMETHYST_REFERENCE_DATA` to the handoff's `d_fixtures_golden/` directory. The 36 protocol checksums, both DDI golden-score checks and the quick offline accuracy suite passed with those files. |
| Reference environment | Use `e_reference_env/REFERENCE_ENV.md` and its dependency capture to recreate the Linux AVX-512 environment. The locked TDC runs use two Torch threads and two OMP/BLAS threads. The ten-seed hERG study uses four OMP/BLAS threads and two Torch threads. The research rechecks explain some cross-platform drifts. Keep the recorded tolerances for a new run. |
