# The FAERS knowledge base

The adverse-event Signal study reads a file named `realkb.json`. We don't distribute that file, but you can rebuild it from public label snapshots and ATC codes. The one catch is the ATC codes: a fresh fetch can differ from our archived copy, and then the file will too. The steps are below, along with what still cannot be reproduced.

## What the study reads

`realkb.json` holds an ordered list of 1,105 drugs (RxCUI strings), their four-level ATC classes, six preferred-term identifiers, a label matrix and a list of label additions.

The Signal study reads two of these fields:

- `drugs` fixes the drug universe and the drug order. Each drug's position is its index in every table, and FAERS drug names are matched to these ingredients.
- `atc4` gives the class levels used for the class-based features.

It does not read `ades_meddra`, `lab23`, `adds24` or `source`. Its label features come directly from the label snapshots.

Which drug and preferred-term pairs are scored is decided separately, when the pair tables are built:

- A preferred term needs at least 50 distinct cases in the baseline window, counted over the reports mapped to the 1,105 drugs.
- A drug needs at least 20 distinct cases in both the baseline and the outcome window.
- A pair that already signals at baseline is dropped.

The published as-of results keep the pairs chosen this way from the earlier tables, which include later case versions, and recompute the features as of each cutoff.

## Where the six endpoints come from

The six identifiers belong to an earlier knowledge-editing benchmark, which took the six preferred terms with the most label additions between the 20230309 and 20240312 snapshots. The research script holding that selection is not part of this repository.

The counts check out against that benchmark's pair table (965 added pairs). The six terms have 15, 13, 12, 12, 11 and 10 additions, and the next term has 8. The table is limited to drugs with a version-updated label and an ATC code, and to terms listed on the 2023 labels of at least five ingredients. Without those limits, counting all 1,141 added pairs gives a different top six.

The rebuild applies the same rule. It orders the one tie (two terms with 12) by ascending identifier, which matches the archived order.

## Inputs

| Input | Where it comes from | SHA-256 |
| --- | --- | --- |
| `20230309/adverse_reactions_active_labels.csv.gz` | [OnSIDES release v2.0.0-20230309](https://github.com/tatonetti-lab/onsides/releases/tag/v2.0.0-20230309) | `837e1d383d516d1d87a1bf910410be5f865e082affc8f9e4c1af9f5e4bdf32d2` |
| `20240312/adverse_reactions_active_labels.csv.gz` | [OnSIDES release v2.0.0-20240312](https://github.com/tatonetti-lab/onsides/releases/tag/v2.0.0-20240312) | `4aaab861ddf4e7e5555bd71aa8c07ba4b1ab49602ad5b3e8e7426f3ad8745c3f` |
| `atc.json` | [NLM RxClass API](https://lhncbc.nlm.nih.gov/RxNav/APIs/RxClassAPIs.html), fetched by `pvnal_atc.py` | archived copy `60b864ebbd5205dc1fcf6e41150d7a1c511aaa92006362ecf0e7b8b6ccaa2c37` |

OnSIDES is published under CC BY 4.0. Its tables carry MedDRA identifiers and terms, and MedDRA has its own licence terms. Keep the inputs and the rebuilt file under `data/`, which Git ignores, and do not commit them.

## Rebuild

Run from the repository root.

1. Get the two OnSIDES archives. `python scripts/fetch_faers.py --data data/faers` downloads them into `data/faers/onsides/`, along with the FDA quarterly files.

2. Extract the two label tables with this script:

   ```python
   import tarfile
   from pathlib import Path

   name = "adverse_reactions_active_labels.csv.gz"
   for date in ("20230309", "20240312"):
       target = Path(f"data/faers/kb-inputs/pvnal/{date}/{name}")
       target.parent.mkdir(parents=True, exist_ok=True)
       with tarfile.open(f"data/faers/onsides/onsides_v2.0.0_{date}.tar.gz") as archive:
           target.write_bytes(archive.extractfile(f"{date}/{name}").read())
   ```

3. Fetch the ATC codes, then build:

   ```sh
   python -m pip install pandas requests
   python tools/faers_kb/pvnal_atc.py data/faers/kb-inputs
   python tools/faers_kb/rebuild_realkb.py data/faers/kb-inputs data/realkb.json
   ```

`pvnal_atc.py` sends RxCUIs to the NLM service and nothing else. It exits 1 if a request failed; run it again to retry those.

## Check the result

`rebuild_realkb.py` compares its output with the archived file and prints two verdicts:

- `whole file` is `MATCH` when the output has SHA-256 `c604065fe9b13975b3a9943644334c2e9865b30bc9b08836d60068b4d63aef8b`. The exit status is 0 only in this case.
- `drugs and atc4` is `MATCH` when the two fields the Signal study reads are unchanged.

RxClass reports current membership, so a later fetch can give different classes and a different file. The archived `atc.json` is not distributed. It also holds 117 ingredients outside the 20230309 single-ingredient labels, which the recipe never uses, so compare the rebuilt knowledge base rather than the hash of `atc.json`.

On 19 December 2026 the script reproduced the archived file byte for byte from the two snapshots above and the archived ATC codes. A fresh RxClass fetch was not part of that check.

## Input checksums

[`INPUT_SHA256SUMS.txt`](../tools/faers_kb/INPUT_SHA256SUMS.txt) is the research checksum list, unchanged. Its names are labels for research files, not paths in this repository. It also lists files that are not distributed here: the knowledge base, a wheel, derived tables and research scripts.

To check the 19 FDA archives fetched above:

```sh
cd data/faers/quarterly
grep faers_ascii_ ../../../tools/faers_kb/INPUT_SHA256SUMS.txt | sha256sum -c -
```

## What still cannot be reproduced

- **The archived ATC codes.** See above. Everything else the knowledge-base recipe needs can be downloaded or derived.
- **The original positives file.** `rebuild_realkb.py` no longer needs `positives_revision_v20240312.csv`: it derives the added pairs from the two snapshots, and on 19 December 2026 the derived set equalled the archived file's 1,141 pairs. No builder for the file itself is available, so its other columns and row order are not reconstructed.
- **The earlier PV-NAL pair table.** `pvnal_build.py` is kept as the record of that benchmark's definitions. It also needs `hetionet_binds.json`, for which no builder is available, the positives file, and OFFSIDES, whose licence is unverified. The Signal study does not use it.
- **The research feature matrices, byte for byte.** `scripts/build_faers_asof.py` compares what it builds with the recorded hashes. A matching knowledge base does not by itself make those matrices match.

## Changes from the research originals

| File | SHA-256 of the original | Change |
| --- | --- | --- |
| `rebuild_realkb.py` | `c0ebb1da9e3ec26203cfd0d40094bbe0460d7d1fd49a7c427e982eb2f81733c2` | Derives the six identifiers and the added pairs from the snapshots; no identifiers or term names in the source; reports both verdicts |
| `pvnal_atc.py` | `c4f7bdc50819a4b3319b15ed9b1e77dd39cd76c4e5d8871eab2364dffe5acf88` | Takes the data folder as an argument; no longer caches failed requests |
| `pvnal_build.py` | `ab1a94bc13407759dabd59ede08c082cce96c6935fa8b094731c45e2f7a024d1` | Takes the data folder as an argument; header note |
