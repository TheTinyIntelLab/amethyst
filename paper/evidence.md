# Claim-to-evidence index

This index maps the headline benchmark claims in the [preprint](main.tex) and its [supplement](supplement.tex) to a locked protocol, a recorded metric and, where one exists, a replay stage. Use it to check whether a number in the paper replays, misses its strict tolerance or rests on an archived record. We ran no new evaluation to write it.

## How to read the tables

A record such as A1 `Hits@20 test` is item `A1`, label `Hits@20 test` in the [expected values](../results/acceptance_expected.json). The [recorded replay CSV](../benchmarks/reference_results/i7-14700K/results.csv) lists the same label under `metric`, with `acceptance A1` as its `source`. Statuses come from that CSV, recorded on an Intel Core i7-14700K. Another machine can give a different verdict.

| Status | Meaning |
| --- | --- |
| Exact | The replayed value is within the recorded per-metric tolerance, usually 1e-6. Values stored with fewer digits have a wider tolerance. |
| Within tolerance | Used for the Signal rows only. AUPRC is within 0.005 of the record, or the confidence interval stays above zero. |
| Strict mismatch | The difference exceeds the tolerance. An amended label such as `HW_NOISE` (hardware numerics) or `REF_ISA` (reference CPU kernel) repeats a diagnosis from a historical run. The strict verdict and exit code still apply to the current run. |
| Archived only | The preprint reports it, but the public checkout has no record that a replay stage recomputes. |

"Private inputs" means a fresh replay needs files that the public checkout does not ship. The [handoff status table](../benchmarks/README.md#use-the-private-research-handoff) reports what was checked with them.

## Official DDI

| Claim | Protocol | Record | Status | Stage |
| --- | --- | --- | --- | --- |
| Amethyst-DDI test Hits@20 0.688034, validation 0.715520 | [CONF-DDI4] | A1 `Hits@20 test`, `Hits@20 val` | Exact | [`ddi`](#ddi-stages) |
| Sparse scores match the archived dense scores to at most 5e-7 | [CONF-DDI4] | A1 `score max\|delta\|` | Exact. Private inputs | [`ddi`](#ddi-stages) |
| Earlier `jac8k20` preset scores 0.682273 | [CONF-DDI2] | A4 `Hits@20` | Exact. Private inputs | [`golden`](#ddi-stages) |
| Default preset scores 0.573216 | [CONF-DEFAULT] | A2 `Hits@20 test` | Exact | [`ddi`](#ddi-stages) |
| Adamic-Adar 0.186075, common neighbours 0.177296, resource allocation 0.062267 | [CONF-DEFAULT] | A3 `AA Hits@20 test`, `CN Hits@20 test`, `RA Hits@20 test` | Exact | [`ddi`](#ddi-stages) |
| Using the default costs 0.115 Hits@20 | [CONF-DEFAULT] | A1 minus A2 | Derived from two exact values | [`ddi`](#ddi-stages) |
| Gain over `jac8k20`, positives only: +0.0058 [+0.0051, +0.0065] | [CONF-DDI4] | None for the interval | Archived only | None |
| Same gain with positives and negatives resampled: -0.0072 [-0.070, +0.030] | Check added after the lock | D5 `joint-bootstrap diff`, `CI low`, `CI high` | Exact | [`d5`](#ddi-stages) |
| Default over Adamic-Adar under joint resampling: +0.385 [+0.335, +0.443] | None | None | Archived only | None |
| Tuned joint interval [0.587, 0.742] | None | None | Archived only. The CSV holds a separate 1,000-draw run, [0.587, 0.750], marked `INFO` | None |

A separate Windows AVX2 run of the recovered DDI2 and DDI4 generators reproduced the validation and test Hits@20 values exactly. The regenerated Jaccard and tuned score arrays differed from the archived arrays by at most $4.8\times10^{-7}$ for positives and $2.4\times10^{-7}$ for negatives. The 20th-highest negative and the positive counts above it matched. The generated arrays did not match the archived byte hashes, and the cause of the score drift remains unverified. DDI2's script hashes match its preregistration. The DDI4 script hashes come from the later handoff because that preregistration did not record them.

## Fixed default on seven graphs

The point scores for both methods replay exactly. Protocol for every row: [CONF-DEFAULT].

| Graph and metric | Default, Adamic-Adar | Default record | Adamic-Adar record | Status | Stages |
| --- | --- | --- | --- | --- | --- |
| DDI Hits@20 | 0.5732, 0.1861 | A2 `Hits@20 test` | A3 `AA Hits@20 test` | Exact | [`ddi`](#ddi-stages) |
| HuRI AUROC | 0.8915, 0.7648 | A5 `auroc` | A16 `huri AA auroc s0` | Exact | [`graphs stab`](#project-graph-stages) |
| TWOSIDES AUROC | 0.9604, 0.9178 | A6 `auroc` | A16 `twosides AA auroc s0` | Exact | [`graphs stab`](#project-graph-stages) |
| DisGeNET Hits@20 | 0.4796, 0.4038 | A7 `hits20` | A16 `disgenet AA hits20 s0` | Exact | [`graphs stab`](#project-graph-stages) |
| miRTarBase Hits@20 | 0.4114, 0.0914 | A8 `hits20` | A16 `mirtar AA hits20 s0` | Exact | [`graphs stab`](#project-graph-stages) |
| DrugBank AUROC | 0.9795, 0.8309 | A9 `auroc` | A16 `drugbank AA auroc s0` | Exact | [`graphs stab`](#project-graph-stages) |
| BioKG 45-relation slice MRR | 0.7396, 0.6856 | A12 `MRR no-sym` | A13 `AA MRR` | Exact | [`biokg-slice`](#biokg-stages) |

The following claims about these comparisons are archived only:

- The seven Holm-corrected wins over Adamic-Adar use one primary metric per graph. Reapplying Holm correction to the archived p-values recovered all seven decisions. The underlying p-values and intervals were not regenerated from per-item scores.
- Reapplying Holm correction to the archived p-values also recovered the fourteen wins over common neighbours and resource allocation. The locked scripts match the CONF-DEFAULT hashes, but the archive does not include the score arrays needed to resample the intervals directly.
- The validation rule that preserved at least 83% of the tuned gain.

## Resplits and full BioKG

| Claim | Protocol | Record | Status | Stage |
| --- | --- | --- | --- | --- |
| The default beats Adamic-Adar in 25 of 25 resplit cells | [STAB] | A16 per-seed rows `s1` to `s5` | Exact. All 25 recorded pairs favour the default | [`stab`](#project-graph-stages) |
| HuRI 0.8894 ± 0.0027 vs 0.7714 ± 0.0019, TWOSIDES 0.9614 ± 0.0021 vs 0.9170 ± 0.0019 | [STAB] | A16 `<graph> DEFAULT auroc mean s1-5` and `sd s1-5`, same for `AA` | Exact | [`stab`](#project-graph-stages) |
| DisGeNET 0.5270 vs 0.4280, miRTarBase 0.4349 vs 0.0981 (Hits@20), DrugBank 0.9790 vs 0.8298 (AUROC) | [STAB] | A16 mean and sd rows for each graph | Exact | [`stab`](#project-graph-stages) |
| Full BioKG test MRR 0.803596, Hits@1, @3, @10 0.740956, 0.845021, 0.920719 | [BIOKG-FULL] | A14 `MRR`, `hits@1`, `hits@3`, `hits@10` | Exact | [`biokg-full`](#biokg-stages) |
| 325,740 ranked test queries (162,870 triples, head and tail), 46 of 51 relations symmetrised | [BIOKG-FULL] | A14 `queries`, `symmetric relations` | Exact | [`biokg-full`](#biokg-stages) |
| Without symmetrisation, MRR 0.787436 | [BIOKG-FULL] | A14 `MRR no-sym` | Exact | [`biokg-full`](#biokg-stages) |
| Full validation MRR 0.8052 | [BIOKG-FULL] | A14 `MRR valid` | Exact | [`biokg-valid`](#biokg-stages) |
| Adamic-Adar 0.614407, common neighbours 0.593745 | [BIOKG-FULL] | A15 `AA MRR`, `CN MRR` | Exact | [`biokg-full`](#biokg-stages) |
| Resource allocation 0.683106 (0.683 in the abstract) | [BIOKG-FULL] | A15 `RA MRR` | Strict mismatch: recorded 0.6831057072, replayed 0.6831046343. Amended `REF_ISA` | [`biokg-full`](#biokg-stages) |
| Ahead of Adamic-Adar in 47 of 51 relations. Function and non-function subset scores | [BIOKG-FULL] | None | Archived only | None |
| Holm tests of the full-graph wins | [BIOKG-FULL] | None | Archived only | None |

## Tuned presets, bipartite rules and graph edits

| Claim | Protocol | Record | Status | Stage |
| --- | --- | --- | --- | --- |
| Tuned HuRI AUROC 0.8915 | [CONF-HURI] | A17 `legacy-huri AUROC` | Exact | [`legacy`](#project-graph-stages) |
| Tuned TWOSIDES AUROC 0.9630, Hits@50 0.5394 | [CONF-TWOSIDES] | A17 `legacy-twosides AUROC`, `legacy-twosides H@50` | Exact | [`legacy`](#project-graph-stages) |
| Tuned DisGeNET Hits@20 0.4853, AUROC 0.8257 | [CONF-DISGENET] | A17 `legacy-disgenet H@20`, `legacy-disgenet AUROC` | Exact | [`legacy`](#project-graph-stages) |
| Tuned miRTarBase Hits@20 0.4503 | [CONF-MIRTAR] | A17 `legacy-mirtar H@20` | Exact | [`legacy`](#project-graph-stages) |
| Tuned miRTarBase AUROC 0.8945 | [CONF-MIRTAR] | None | Archived only | None |
| Tuned DrugBank AUROC 0.9808, MRR 0.8109 | CONF-DRUGBANK, file not in this checkout | A17 `legacy-drugbank AUROC`, `legacy-drugbank MRR (t33u rank rule)` | Exact | [`legacy`](#project-graph-stages) |
| Tuned BioKG slice lock, MRR 0.7428 | [CONF-BIOKG] | None for 0.7428 | Archived only | None |
| Later rerun of the tuned slice, MRR 0.743155 | [CONF-BIOKG] | A17 `legacy-biokg slice MRR` | Exact. The gap from 0.7428 is unexplained | [`biokg-legacy`](#biokg-stages) |
| Confidence intervals and central differences for the tuned gains | Per-graph locks | None | Archived only. HuRI, DisGeNET Hits@20 and miRTarBase Hits@20 are archived as +0.1270, +0.0813, +0.3588, while A17 minus the A16 seed-0 Adamic-Adar score gives +0.1267, +0.0815, +0.3589. The checkout does not show how the archived central values were computed | None |
| Untruncated AUROC: DisGeNET 0.899029, miRTarBase 0.966252 | [CONF-BIPFIX] | A10 and A10b `auroc` | Exact | [`graphs`](#project-graph-stages) |
| Confidence-weighted Hits@20: 0.507810, 0.470882 | [CONF-CONFW] | A11 and A11b `hits20` | Exact | [`graphs`](#project-graph-stages) |
| Adamic-Adar AUROC on the two bipartite graphs | [CONF-BIPFIX] | None | Archived only | None |
| Without the denominator offset, miRTarBase Hits@20 falls to 0.3019 | Precision audit | D3 `legacy-mirtar eps-free H@20` | Exact | [`d3`](#project-graph-stages) |
| Exact edits give zero score difference from a rebuild in four cases | Engineering check | CSV only: source `acceptance §3` | Exact | [`incremental`](#project-graph-stages) |

## Where the graph method loses

The Collab rows are historical analogy variants and a stacker. They are separate from the later 0.6202 figure described [below](#figures-outside-the-preprint).

| Claim | Protocol | Record | Status | Stage |
| --- | --- | --- | --- | --- |
| Six-parameter Collab stacker 0.6209 | [CONF-COLLAB] | None | Archived only. Private score arrays rescore it | None |
| Its Adamic-Adar comparator 0.6306 | [CONF-COLLAB] | D2 `AA test Hits@50` | Exact | [`d2`](#collab-stages) |
| Direct-evidence analogy variant 0.6266, difference -0.0040, upper bound -0.0018 | [CONF-COLLABFIX] | D2 `C2 test Hits@50`, `C2 minus AA`, `CI upper` | Exact | [`d2`](#collab-stages) |
| Collab validation: Adamic-Adar 0.6301, Jaccard 0.5938 | Kill rule, no lock | D1 `AA val Hits@50`, `Jaccard val Hits@50` | Exact | [`d1`](#collab-stages) |
| Collab validation analogy, about 0.603 | Kill rule, no lock | D1 `ANA val Hits@50 (approx)` | Strict mismatch on the subsample: 0.6025 vs 0.6033. The full-split ordering row is exact | [`d1`](#collab-stages) |
| Density-calibrated Collab stacker loses after densification | None | None | Archived only | None |
| DisGeNET per-query MRR vs Adamic-Adar, random negatives: -0.0470 | [CONF-HARDNEG2] | D4 `RAND tuned minus AA MRR` | Exact | [`d4`](#project-graph-stages) |
| Same, degree-matched -0.0277 and structural -0.0123 | [CONF-HARDNEG2] | D4 `DEG` and `STRUCT tuned minus AA MRR` | Strict mismatch, `REF_ISA`. Sign and four-decimal checks are separate exact rows | [`d4`](#project-graph-stages) |
| DisGeNET per-query loss to resource allocation | [CONF-HARDNEG2] | None | Archived only | None |
| Substituting Adamic-Adar for degree-one nodes hurt HuRI | [CONF-COLDFIX] | None | Archived only | None |
| Hard-negative gains on the other graphs | [CONF-HARDNEG] | None | Archived only | None |
| DrugBank reversed-orientation negatives, 2.31% | Audit | None | Archived only | None |

## Molecular properties

These use the fixed TDC scaffold test sets. A replay fits the readers again from downloaded data.

| Claim | Protocol | Record | Status | Stage |
| --- | --- | --- | --- | --- |
| Better mean than the earlier compiler on 18 of 22 tasks, 10 after Holm | [CONF-TDC2] | B6 `mean-better tasks (of 22)`, `Holm-significant wins (of 22)` | Exact. The earlier scores are stored constants, not rerun | [`tdc`](#molecular-stage) |
| Caco2 0.3719, lipophilicity 0.6748, solubility 1.0112 (MAE) | [CONF-TDC3] | B5 `<task> <method> MAE mean s1-5` | Exact means. Solubility seed 5 is a strict mismatch | [`tdc`](#molecular-stage) |
| 13 changed tasks, four Holm wins | [CONF-TDC3] | B7 `changed tasks`, `Holm-significant wins` | Exact | [`tdc`](#molecular-stage) |
| LD50 analogy-only MAE 0.5676 beats TINY4 0.5964 | [CONF-TDC2] | B4 | Exact | [`tdc`](#molecular-stage) |
| AMES AUROC 0.8300, DILI AUROC 0.8953 | [CONF-TDC2] | B2, B3 | Exact | [`tdc`](#molecular-stage) |
| hERG five-seed AUROC 0.894 | [CONF-TDC2] | B1 `hERG TINY4 AUROC mean s1-5` | Strict mismatch: 0.894168 vs 0.894138. Amended `HW_NOISE` | [`tdc`](#molecular-stage) |
| hERG ten-seed AUROC 0.8968, on a test set already seen | [hERG-10] | B1 `hERG TINY4 AUROC mean s1-10` | Strict mismatch: 0.896937 vs 0.8968. Amended `HW_NOISE` | [`tdc`](#molecular-stage) |
| 22-task adopted profile | [CONF-TDC2], [CONF-TDC3] | B-TDC2 and B5 mean rows | Mixed. See the note below | [`tdc`](#molecular-stage) |

In the adopted profile, the hERG, bioavailability, PPBR and clearance-microsome means are strict mismatches amended to `HW_NOISE`. The other adopted means are exact. Per-seed strict mismatches also occur for solubility and clearance-hepatocyte seed 5, and the hepatocyte row stays `FAIL` under the amended rule. Per-task standard deviations have records only for hERG, AMES, DILI and LD50.

## Adverse-event signal

The as-of values come from a feature rebuild made after a leakage audit. [CONF-SIGNAL-GBM] was locked before that correction, with the logistic baseline from [CONF-ANA3]. Every row needs private inputs. This is a replay on windows that had already been seen.

| Slice | Recorded GBM, LR, lower 95% bound | Replayed GBM, LR, lower 95% bound | Record | Status | Stage |
| --- | --- | --- | --- | --- | --- |
| kir3 full | 0.1717, 0.1239, 0.0438 | 0.1711, 0.1238, 0.0430 | C1 | Within tolerance | [`signal`](#signal-stage) |
| kir3 holdout | 0.1709, 0.1304, 0.0303 | 0.1709, 0.1304, 0.0311 | C2 | Within tolerance | [`signal`](#signal-stage) |
| kir4 full | 0.0715, 0.0573, 0.0113 | 0.0713, 0.0574, 0.0110 | C3 | Within tolerance | [`signal`](#signal-stage) |
| kir4 holdout | 0.0790, 0.0611, 0.0104 | 0.0778, 0.0612, 0.0098 | C4 | Within tolerance | [`signal`](#signal-stage) |

All 12 checks passed on cached feature matrices. A local build from raw quarterly reports did not match the archived matrix hashes, so an end-to-end result is still unverified. The [published builder](../docs/faers-kb.md) recreated the 1,105-drug knowledge base byte for byte using the pinned snapshots and the private archived ATC mapping.

The converged logistic refit (0.1253, 0.1314, 0.0591, 0.0624) and the size of the leakage correction are archived only.

## Resources and reproduction counts

| Claim | Evidence | Status |
| --- | --- | --- |
| Tuned DDI preset state: 17.1 MB adjacency plus 0.92 MB index | CSV `memory` rows for `ogbl-ddi`, `amethyst-ddi` | Matches the reference run: 17,103,648 and 922,472 bytes, plus 17,068 bytes of row sums, 18,043,188 in total. The `default` preset is a different state, with a 1,919,296-byte index and 19,040,012 in total. A historical 17.1 MB plus 1.9 MB figure has no confirmed preset, so the preprint no longer reports it |
| Tuned DDI build process peak: about 386 MB | CSV `memory` row `process build_peak` for `ogbl-ddi`, `amethyst-ddi` | 385,757,184 resident bytes, including the interpreter, libraries and loaded graph. It is a different measure from the 18,043,188 retained array bytes |
| BioKG and DrugBank reference latencies | CSV `latency` rows and [`bench_cells.py`](../src/bench_cells.py) | One full score row on one selected relation: relation 0 for BioKG, the first relation with at least 500 training edges for DrugBank. The CSV does not store the relation ID |
| Loaded-CPU timings, such as 10.8 ms per DDI query | Historical run | Archived only. CSV latencies come from a different run |
| Research fresh clone matched 26 of 26 checks | Research audit | Archived only. Its Signal check used the earlier features |
| 35 strict-failure rows, 28 unique numerical pairs | The 466 [historical audit rows](#count-the-historical-audit-rows) in the CSV | The counts match. Amended causes by unique pair: 23 hardware noise, 3 reference kernel, 2 unresolved |
| Windows build: 334 exact, 12 within tolerance, one informational, over 372 unique numerical pairs and 3 unpaired rows | Build audit and the same 466 rows | The CSV gives the same totals. The build audit itself is archived only |
| Linux AVX-512 matched 80 of 80 prediction arrays | Reference environment record | Archived only. Private inputs |

A unique numerical pair is one (expected, computed) value pair, as `distinct` in [`acceptance.py`](../src/acceptance.py) groups them. Rows lacking a numerical pair count by identifier. The first row with a pair sets its verdict, even when a later row applies another criterion to the same numbers. This happens twice in `d4`: the degree-matched and structural rows fail the strict value check, and their sign and four-decimal checks pass. The unique totals keep the failures. These totals are therefore not counts of separate measurements.

### Count the historical audit rows

The CSV has 469 rows whose `source` starts with `acceptance`. Three are exact-edit checks on the offline `fixture-huri400` graph, on lines 23 to 25, which are not part of the historical audit. Excluding them leaves 466. Run this from the checkout root. It needs only the Python standard library.

```python
import csv
from collections import Counter

with open("benchmarks/reference_results/i7-14700K/results.csv", encoding="utf-8", newline="") as file:
    rows = [r for r in csv.DictReader(file)
            if r["source"].startswith("acceptance ") and r["method"] != "fixture-huri400 (default)"]

unique = {}
for r in rows:
    paired = r["expected"] and r["value"]
    key = (float(r["expected"]), float(r["value"])) if paired else (r["source"], r["metric"], r["method"])
    unique.setdefault(key, r)  # the first row sets the verdict

paired = [r for r in unique.values() if r["expected"] and r["value"]]
unpaired = [r for r in unique.values() if not (r["expected"] and r["value"])]

for name, part in (("rows", rows), ("unique", unique.values()), ("paired", paired), ("unpaired", unpaired)):
    for column in ("verdict", "amended"):
        print(name, len(part), column, dict(Counter(r[column] for r in part)))
```

It reports 466 rows with 35 `FAIL`, and 375 unique entries: 334 `EXACT`, 12 `PASS_TOL`, one `INFO` and 28 `FAIL`. Of the 375, 372 are numerical pairs (332 `EXACT`, 12 `PASS_TOL`, 28 `FAIL`) and 3 are unpaired rows (2 `EXACT`, one `INFO`). In the `amended` column the 28 failures split into 23 `HW_NOISE`, 3 `REF_ISA` and 2 `FAIL`.

## Published leaderboard figures

HyperFusion 0.9972 on DDI and RelEns 0.9618 on BioKG are from the OGB board fetched 4 December 2026. MapLight + GNN 0.880 on hERG and the TDC rank table are from the 27 November 2026 snapshot. The [benchmark report](../docs/benchmarks.md#published-comparisons) gives the dates for the repository's comparison tables, including those with no recorded date. We did not rerun any competitor on matched inputs, so none of them has a replay status. The matched comparisons in this index are the local baselines computed on the same inputs.

## Figures outside the preprint

The repository also reports two later results. Neither has a stage in `benchmarks/replay.py`. The Collab score has its own replay tool.

| Figure | Where it appears | Status |
| --- | --- | --- |
| Collab default preset, Hits@50 0.6202 | [README](../README.md#results) | Exact within 1e-12 on the reference machine, with fresh predictions from the checksummed official archive using the [replay tool](../docs/collab-default-replay.md). Recorded by a later temporal study on a reused test year. No verified comparison with published scores. `d1` and `d2` do not compute it |
| 21 scaffold-resplit comparisons: 0 wins, 6 losses, 15 underpowered | [Split provenance](../docs/research-split-provenance.md) | Independently re-scored from archived predictions. Fresh fits and public replay remain unverified |

The handoff's replay of 220 CONF-TDC3 metrics rescores saved predictions from the earlier fixed test. It does not refit a model, and it is not evidence for the scaffold-resplit study.

## Replay commands

Run these from an editable checkout. `--out` must name a directory that does not exist yet. `--no-timing` skips latency and memory measurement. Exit code 1 means at least one strict mismatch, which the recorded replay already has for `biokg-full`, `d1`, `d4` and `tdc`. Exit code 2 means no mismatch was found but a row could not run. See the [reproduction guide](../benchmarks/README.md) for inputs and boundaries.

### DDI stages

```sh
python -m pip install -e ".[ogb]"
python tools/download_data.py ddi
python benchmarks/replay.py --stages ddi d5 --no-timing --out benchmarks/results/evidence-ddi
```

Without the private arrays, the two per-score rows in `ddi` report `NOT RUN`. The `golden` stage needs them entirely:

```sh
export AMETHYST_REFERENCE_DATA=/path/to/reference-data
python benchmarks/replay.py --stages golden --no-timing --out benchmarks/results/evidence-golden
```

### BioKG stages

```sh
python -m pip install -e ".[ogb]"
python tools/download_data.py biokg
python benchmarks/replay.py --stages biokg-slice biokg-full biokg-valid biokg-legacy --no-timing --out benchmarks/results/evidence-biokg
```

### Project graph stages

```sh
python -m pip install -e ".[tdc]"
python tools/download_data.py tdc
python benchmarks/replay.py --stages graphs stab legacy incremental d3 d4 --no-timing --out benchmarks/results/evidence-graphs
```

### Collab stages

```sh
python -m pip install -e ".[ogb]"
python scripts/fetch_benchmarks.py collab
python benchmarks/replay.py --stages d1 d2 --no-timing --out benchmarks/results/evidence-collab
```

### Molecular stage

The locked runs used two threads.

```sh
python -m pip install -e ".[tdc]"
python tools/download_data.py admet
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python benchmarks/replay.py --stages tdc --no-timing --out benchmarks/results/evidence-tdc
```

### Signal stage

This needs the FAERS quarterly archives, pinned label inputs and a `data/realkb.json`. Follow the [knowledge-base guide](../docs/faers-kb.md) for the published builder and the ATC mapping limitation.

```sh
python -m pip install -e ".[signal-build]"
python scripts/fetch_faers.py --data data/faers
python scripts/build_faers_asof.py --data data/faers --kb data/realkb.json
python benchmarks/replay.py --stages signal --no-timing --out benchmarks/results/evidence-signal
```

[CONF-ANA3]: ../preregistrations/preregistration_confana3.locked.md
[CONF-BIOKG]: ../preregistrations/preregistration_confbiokg.locked.md
[BIOKG-FULL]: ../preregistrations/preregistration_t39u_biokg_full.locked.md
[CONF-BIPFIX]: ../preregistrations/preregistration_confbipfix.locked.md
[CONF-COLDFIX]: ../preregistrations/preregistration_confcoldfix.locked.md
[CONF-COLLAB]: ../preregistrations/preregistration_confcollab.locked.md
[CONF-COLLABFIX]: ../preregistrations/preregistration_confcollabfix.locked.md
[CONF-CONFW]: ../preregistrations/preregistration_confconfw.locked.md
[CONF-DDI2]: ../preregistrations/preregistration_confddi2.locked.md
[CONF-DDI4]: ../preregistrations/preregistration_confddi4.locked.md
[CONF-DEFAULT]: ../preregistrations/preregistration_confdefault.locked.md
[CONF-DISGENET]: ../preregistrations/preregistration_confdisgenet.locked.md
[CONF-HARDNEG]: ../preregistrations/preregistration_confhardneg.locked.md
[CONF-HARDNEG2]: ../preregistrations/preregistration_confhardneg2.locked.md
[CONF-HURI]: ../preregistrations/preregistration_confhuri.locked.md
[CONF-MIRTAR]: ../preregistrations/preregistration_confmirtar.locked.md
[CONF-SIGNAL-GBM]: ../preregistrations/preregistration_confsignalgbm.locked.md
[CONF-TDC2]: ../preregistrations/preregistration_conftdc2.locked.md
[CONF-TDC3]: ../preregistrations/preregistration_conftdc3.locked.md
[CONF-TWOSIDES]: ../preregistrations/preregistration_conftwosides.locked.md
[hERG-10]: ../preregistrations/preregistration_herg10.locked.md
[STAB]: ../preregistrations/preregistration_t39u_stab.locked.md
