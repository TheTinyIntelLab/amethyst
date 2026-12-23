# Reproduce the benchmarks

The scaling benchmark runs with no downloads, so try that first. Everything after it needs data. Give each run its own output directory so you can trace its scores to the inputs and settings. The [preprint](../paper/main.pdf) explains how the main comparisons were constructed.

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
| OGB Collab | Run `python scripts/fetch_benchmarks.py collab`. Use `--stages d1 d2`. | Temporal split with official negatives, comparing structural baselines on the graph each stage specifies. The later `default` score has its [own replay](../docs/collab-default-replay.md). |
| TDC graph datasets | Install `.[tdc]`. Obtain the permitted datasets with `python tools/download_data.py tdc`. Use `--stages graphs stab`. | Project edge splits and seeded negative sampling. DrugBank scores carry the reverse-edge sampling caveat in the [benchmark report](../docs/benchmarks.md). |
| TDC ADMET and toxicity | Install `.[tdc]` and run `python tools/download_data.py admet`. Use `--stages tdc`. | Fixed scaffold tests with recorded development seeds and per-endpoint metrics. The recipes include hERG, AMES and DILI. |
| FAERS Signal | Install `.[signal-build]` and supply the historical inputs. Use `--stages signal`. | Predict the later time window, score AUPRC and compare against logistic regression. The checkout ships the builder. The archived ATC mapping and reference matrices are private. |

To check DDI on an official split without the archived per-score arrays, run `amethyst ddi --data data/ddi_split.npz --split test`. For a single molecular assay, run `amethyst tdc --data data/tdc --task herg --split test`. Run these from the editable checkout so the CLI can find the checked-in protocols.

## Reproduction boundaries

- The archived golden checks and original offline accuracy, latency and memory suites require the research fixtures and score arrays. If you have authorized copies, set `AMETHYST_REFERENCE_DATA` to the directory containing `fixtures/` and `golden/`, then run `amethyst verify --offline` or `amethyst bench --tier offline`. Verify the file identities against the [fixture manifest](references/fixtures.json) and [golden checksums](references/golden.sha256) before replaying the archive. Fresh official-data runs and synthetic scaling have their own entry points above.
- The [FAERS knowledge-base guide](../docs/faers-kb.md) links the builder and lists the pinned inputs. The archived ATC mapping stays private, and a fresh RxClass fetch can produce different mappings. All 19 local quarterly FAERS archives matched the [input manifest](../results/faers-input-manifest.json). Matrix reconstruction and model replay are separate checks.
- The `d1` and `d2` stages replay the original Collab analogy variants. The 0.6202 default-preset score and its joint-bootstrap contrasts came from a later temporal study with its own sealed split ledger. `python tools/replay_collab_default.py` computes them again from the official archive (see the [replay notes](../docs/collab-default-replay.md)). The 21-task scaffold-resplit comparison used a separate set of fits and predictions from the earlier CONF-TDC3 fixed-test results. The original records of both later studies stay in the research checkout.
- We copied the published leaderboard scores from the boards and did not rerun them. The [benchmark report](../docs/benchmarks.md) records the comparison context. An independent rerun would require each competitor's implementation and matching evaluation inputs.

## Use the private research handoff

Keep the extracted handoff outside this checkout. From its root, run `sha256sum -c SHA256SUMS.txt` or the equivalent SHA-256 check on your platform before using any files. The handoff is an input to local reproduction.

The [reference environment](#reference-environment) records the historical numerical runtime. The [split provenance notes](../docs/research-split-provenance.md) give the independently re-scored tallies for the fixed-test and pooled-resplit arms and explain which inputs remain private.

| Record | Verification and use |
| --- | --- |
| FAERS knowledge base | The [published builder](../tools/faers_kb/rebuild_realkb.py) recreated the 1,105-drug file byte for byte from the pinned OnSIDES snapshots and the archived ATC mapping. It derives the label additions directly from the snapshots. All 12 Signal checks passed on cached matrices. A raw-input rebuild has yet to reproduce the archived matrix hashes. |
| Collab | The archived split arrays match their recorded hashes. The 1,200/8,000 and 6,000/40,000 validation indices were regenerated in the recorded draw order with `default_rng(0)`. The archived t29u score arrays replay the stacker and Adamic–Adar test scores. The later default-preset result has a separate verified ledger receipt, and its [replay](../docs/collab-default-replay.md) needs only the official archive. |
| TDC scaffold splits | The supplied folds were regenerated with PyTDC 0.3.6 from fixed seeds. All 267 folds partition their development sets, and their fixed test labels match the archived predictions after the locked float32 conversion. All 220 CONF-TDC3 per-model, per-seed metrics replayed to the six decimals in the archived report. This checks saved predictions. The later 21-task scaffold study has separate fit and prediction records. |
| Fixtures and golden arrays | Run `python tools/check_reference_data.py /path/to/d_fixtures_golden` to check the files against the published hashes, then set `AMETHYST_REFERENCE_DATA` to that directory. The 36 protocol checksums, both DDI golden-score checks and all 26 rows of the quick offline accuracy suite passed with those files. |
| Reference environment | Use `e_reference_env/REFERENCE_ENV.md` and its dependency capture to recreate the Linux AVX-512 environment. The locked TDC runs use two Torch threads and two OMP/BLAS threads. The ten-seed hERG study uses four OMP/BLAS threads and two Torch threads. The research rechecks explain some cross-platform drifts. Keep the recorded tolerances for a new run. |

## Replay status

The historical i7-14700K audit recorded 35 rows outside strict tolerance, representing 28 distinct expected and observed value pairs. Its diagnostics attributed 23 to hardware numerics and three to reference CPU kernels. The two further failures in the amended Windows audit were the Collab validation subsample and the TDC hepatocyte-clearance seed-5 result. The hepatocyte difference did not recur in the later Linux release replay. The CSV retains the original verdicts. Rows with the same numeric pair count once and take the first row's verdict.

### TDC release checkout on Linux AVX-512

A fresh replay of commit `c926f34` on 23 December 2026 matched 64 of 80 archived prediction arrays bit-for-bit across eight tasks, two arms and five seeds. All ten hERG arrays matched, as did both hepatocyte-clearance seed-5 arrays. The earlier 80/80 result used the original research runner.

The 16 differing arrays all came from the old arms. Each of the five seeds for AMES, solubility and CYP3A4 differed by at most 2.4e-7. Microsomal-clearance seed 2 differed by at most 7.63e-6. A repeat of AMES gave the same differences. Across all 80 arrays the largest absolute score difference was 1.80e-10, and every score matched the six-decimal lock. The run used Python 3.13.5, Torch 2.15.0+cpu with AVX-512, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, PyTDC 0.3.6 and two threads for Torch and the OMP, OpenBLAS and MKL settings. The post-reboot virtual CPU stepping was not verified against the historical run.

### Collab D1 full validation split

The full-split Hits@50 values were 0.6301 for Adamic?Adar, 0.5978 for analogy voting and 0.5938 for Jaccard. The Adamic?Adar and Jaccard values matched the lock exactly, and the locked full-split ordering held. The small validation subsample replay scored 0.6025 and remains a strict mismatch in the historical ledger.

### FAERS and archived-only results

Replaying the verified original FAERS matrices reproduced all 12 published values to four decimal places. The Windows raw-input rebuild passed all 12 checks within tolerance, with identical row order, labels, masks and metadata arrays. The metadata archives differed only in their ZIP creator OS field. Operator-derived features differed numerically. The largest logit difference was 0.00238, corresponding to a difference of 2.38e-7 on the inverse-logit scale at that row. The largest measured inverse-scale difference for the compared analogy and induction columns was about 3.04e-7. Some historical ablations, intervals and confidence bounds in the preprint have only archived records. The [benchmark report](../docs/benchmarks.md), [reference CSV](reference_results/i7-14700K/results.csv) and [expected values](../results/acceptance_expected.json) give the published records.

## Reference environment

The research environment was recorded on 19 December 2026. The machine was an x86-64 Debian GNU/Linux 13 (trixie) guest with Linux 6.12.115+, glibc 2.41, and eight Intel Xeon Sapphire Rapids-class cores with one thread per core and AVX-512 enabled. It ran CPython 3.13.5 built with GCC 14.2.0.

| General-purpose package | Recorded version |
| --- | --- |
| torch | `2.15.0+cpu` |
| numpy | `2.5.5` |
| scipy | `1.18.1` |
| scikit-learn | `1.9.1` |
| pandas | `3.1.1` |
| pyarrow | `26.0.1` |
| requests | `2.34.2` |
| threadpoolctl | `3.8.0` |

The PyTorch build used oneMKL 2024.2, oneDNN 3.13.3, and GNU OpenMP. NumPy and SciPy used separate OpenBLAS builds (`0.3.34.237.2` and `0.3.31.dev`, respectively) that selected the SkylakeX kernel at runtime. scikit-learn used GNU OpenMP. CPU dispatch and thread counts affect floating-point reduction order, so matching the package versions alone cannot establish bit-for-bit equivalence across machines.

This record covers the general-purpose packages and numerical runtime from the historical handoff. The [split-index helper](../tools/regenerate_split_indices.py) works with the Python standard library alone.

## Build and check a distribution

```sh
python -m pip install -e ".[dev]"
python -m build
python -m twine check --strict dist/amethyst-1.0.0-py3-none-any.whl dist/amethyst-1.0.0.tar.gz
```

The wheel contains the Python package and license files. Install from the checkout or unpack the source archive to work with the paper, examples, or reproducibility tools. The source archive includes the locked protocols and scalar references. Raw datasets, saved predictions and fixture arrays stay in the private archive. Set `AMETHYST_REFERENCE_DATA` only for checks that need those files.

## Check an installed package

```sh
amethyst bench --suite install --out install-check
```

This smoke test works from a checkout installed with `pip install -e .` and from an installed wheel or source archive. It needs no extra, dataset or network connection. From an empty directory and without `PYTHONPATH`, it imports the package in a fresh process, checks that the core import loads no torch, pandas, scikit-learn or RDKit, and runs the installed `amethyst` command with `--version`, `presets`, `rank` and `explain` on a five-edge graph of integer node IDs. `python benchmarks/run_benchmarks.py --suite install` runs the same test from a checkout.

The test checks the install you already have. It does not create a virtual environment, build a distribution or resolve dependencies, so it is not a clean-install test, and it does not reproduce the `install` rows of the recorded reference results.

The exit code is 0 when every step passes, 1 when a step fails, and 2 when `--suite install` cannot run: the package is not installed, or the installed copy is not the one running the benchmark. `--suite all` records that case as `NOT RUN` without failing the run, and at the default offline tier leaves the install test out.

## Data and redistribution

You build graph indexes and fit predictors on your own machine. Be careful with a fitted molecular store: it can contain training fingerprints and labels, so give it the same access controls as the training data.

The shared tree includes benchmark runners, the original locked protocols and their checksums, dependency pins, and scalar reference results. Virtual environments, installation caches, raw runs and research fixtures stay local. Two miRTarBase-derived fixtures have no redistribution grant on record. Follow the [reproduction guide](../benchmarks/README.md) to obtain provider inputs and rerun evaluations. The data itself comes from [OGB](https://ogb.stanford.edu/docs/linkprop/), [TDC](https://tdcommons.ai/benchmark/admet_group/overview/) and the [FDA](https://fis.fda.gov/extensions/fpd-qde-faers/fpd-qde-faers.html).

The [Apache 2.0 license](../LICENSE) covers Amethyst's original code only. Check the terms of each external input before you share data or fitted artifacts.
