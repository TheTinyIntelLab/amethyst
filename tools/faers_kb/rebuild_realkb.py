"""Rebuild realkb.json, the ordered 1,105-drug FAERS knowledge base, from label snapshots and ATC codes.

Inputs under <data_root> (see docs/faers-kb.md; none are distributed with this repository):
  pvnal/20230309/adverse_reactions_active_labels.csv.gz   OnSIDES v2.0.0-20230309
  pvnal/20240312/adverse_reactions_active_labels.csv.gz   OnSIDES v2.0.0-20240312
  pvnal/atc.json                                          ATC codes per RxCUI from NLM RxClass (pvnal_atc.py)

Recipe (recovered by matching the archived file field by field):
  drugs        = single-ingredient RxCUIs with a label whose spl_version rose between the snapshots, present in the
                 20240312 labels and having an ATC code. Plain string order.
  atc4[i]      = sorted(atc[drugs[i]])[0][:5]
  label addition = (drug, preferred term) on a version-updated 20240312 label and on no 20230309 label of the drug.
  ades_meddra  = the six preferred terms with the most label additions, among terms on the 20230309 labels of at
                 least five ingredients. Ties are ordered by ascending identifier, which gives the archived order.
  lab23[i][j]  = 1 if ades_meddra[j] is on a 20230309 label of drugs[i], else 0
  adds24       = sorted [drug index, term index] of the label additions for those six terms
  source       = the archived source string, kept unchanged so the bytes match.

The adverse-event Signal study reads only drugs and atc4. The other fields come from an earlier knowledge-editing
benchmark. Preferred-term identifiers are read from the inputs; none are written into this file.

Usage: python rebuild_realkb.py <data_root> <output.json>
Exit 0 if the output matches the archived file byte for byte, 1 if it differs.
"""

import collections
import hashlib
import json
import sys

import pandas as pd

ARCHIVED_SHA256 = "c604065fe9b13975b3a9943644334c2e9865b30bc9b08836d60068b4d63aef8b"
# sha256 of json.dumps([drugs, atc4]) from the archived file: the two fields the Signal study reads.
SIGNAL_FIELDS_SHA256 = "8f4271cfbe37268b0aee39b703a0f657468e8fdcb8aaf1853e2cec0b785af912"
SOURCE = "OnSIDES 2023 labels (KB) and 2024 additions (edits); ATC via RxClass; see ngta-notes/README_pvnal.md"


def signal_fields_sha256(knowledge):
    return hashlib.sha256(json.dumps([knowledge["drugs"], knowledge["atc4"]]).encode()).hexdigest()


def build(root):
    folder = root.rstrip("/") + "/pvnal/"
    a = pd.read_csv(folder + "20230309/adverse_reactions_active_labels.csv.gz")
    b = pd.read_csv(folder + "20240312/adverse_reactions_active_labels.csv.gz")
    a = a[a.num_ingredients == 1].copy()
    b = b[b.num_ingredients == 1].copy()
    a["ing"] = a.ingredients_rxcuis.astype(str)
    b["ing"] = b.ingredients_rxcuis.astype(str)
    lab23 = a.groupby("ing").pt_meddra_id.agg(set).to_dict()
    lab24 = b.groupby("ing").pt_meddra_id.agg(set).to_dict()
    va = a.groupby("set_id").spl_version.max()
    vb = b.groupby("set_id").spl_version.max()
    updated = {s for s in set(va.index) & set(vb.index) if vb[s] > va[s]}
    with open(folder + "atc.json", encoding="utf-8") as stream:
        atc = {k: v for k, v in json.load(stream).items() if v}
    drugs = sorted(d for d in set(a[a.set_id.isin(updated)].ing) & set(lab24) if d in atc)
    new = b[b.set_id.isin(updated)].groupby("ing").pt_meddra_id.agg(set).to_dict()
    additions = {d: new.get(d, set()) - lab23[d] for d in drugs}
    on_labels = collections.Counter(m for s in lab23.values() for m in s)
    added = collections.Counter(m for s in additions.values() for m in s if on_labels[m] >= 5)
    ades = [int(m) for m, _ in sorted(added.items(), key=lambda item: (-item[1], item[0]))[:6]]
    return {
        "source": SOURCE,
        "ades_meddra": ades,
        "drugs": drugs,
        "atc4": [sorted(atc[d])[0][:5] for d in drugs],
        "lab23": [[int(m in lab23.get(d, set())) for m in ades] for d in drugs],
        "adds24": sorted([i, j] for i, d in enumerate(drugs) for j, m in enumerate(ades) if m in additions[d]),
    }


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python rebuild_realkb.py <data_root> <output.json>")
    root, out = sys.argv[1], sys.argv[2]
    knowledge = build(root)
    # archived serialisation: json.dump default separators
    with open(out, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(knowledge, stream)
    with open(out, "rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    print("sha256", digest, "drugs", len(knowledge["drugs"]), "adds24", len(knowledge["adds24"]))
    print("whole file:", "MATCH" if digest == ARCHIVED_SHA256 else "DIFFERS")
    print("drugs and atc4:", "MATCH" if signal_fields_sha256(knowledge) == SIGNAL_FIELDS_SHA256 else "DIFFERS")
    return 0 if digest == ARCHIVED_SHA256 else 1


if __name__ == "__main__":
    sys.exit(main())
