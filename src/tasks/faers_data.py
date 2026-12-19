"""Build FAERS case and drug–effect tables from FDA and OnSIDES releases."""

import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

WINDOWS = {
    "train": ("2023-01-01", "2024-01-01", "2025-01-01"),
    "kir3": ("2024-07-01", "2025-07-01", "2026-07-01"),
    "kir4": ("2025-07-01", "2026-07-01", "2026-10-01"),
}
QUARTERS = tuple(f"{y}q{q}" for y in range(2022, 2027) for q in range(1, 5))[:-1]
CORE_SNAPSHOTS = ("20231113", "20240312")
SALTS = frozenset(
    "hydrochloride hcl sodium potassium calcium magnesium succinate tartrate bitartrate maleate "
    "mesylate besylate citrate sulfate phosphate acetate fumarate bromide hydrobromide chloride "
    "dihydrate monohydrate trihydrate anhydrous hyclate disodium dipropionate propionate valerate "
    "hemihydrate tromethamine lysine meglumine pamoate decanoate enanthate cypionate palmitate "
    "xinafoate furoate sesquihydrate mononitrate nitrate lactate gluconate oxalate benzoate "
    "salicylate stearate".split()
)


def normalized_drug_name(name):
    cleaned = re.sub(r"[^a-z0-9 \-]", " ", str(name).lower())
    return " ".join(word for word in cleaned.split() if word not in SALTS)


@dataclass
class OnSides:
    """The archived ingredient universe plus local release archives."""

    folder: Path
    drug_ids: list[str]
    atc4: np.ndarray

    @classmethod
    def load(cls, folder, kb_path):
        knowledge = json.loads(kb_path.read_text(encoding="utf-8"))
        return cls(folder, knowledge["drugs"], np.asarray(knowledge["atc4"]))

    def read(self, date, columns):
        version = "2.1.0" if date == "20240925" else "2.0.0"
        archive_path = self.folder / f"onsides_v{version}_{date}.tar.gz"
        tables = {}
        with tarfile.open(archive_path, "r|gz") as archive:
            for member in archive:
                name = member.name.rsplit("/", 1)[-1]
                if name in columns:
                    with archive.extractfile(member) as stream:
                        tables[name] = pd.read_csv(
                            stream, compression="gzip", **columns[name]
                        )
                    if len(tables) == len(columns):
                        return tables
        raise ValueError(
            f"missing OnSIDES table in {archive_path.name}: {columns.keys() - tables.keys()}"
        )

    def case_mappings(self):
        ingredients_file = "ingredients.csv.gz"
        reactions_file = "adverse_reactions_active_labels.csv.gz"
        tables = [
            self.read(
                date,
                {
                    ingredients_file: {"dtype": str},
                    reactions_file: {"usecols": ["pt_meddra_id", "pt_meddra_term"]},
                },
            )
            for date in ("20230309", "20240312")
        ]
        ingredients = pd.concat([table[ingredients_file] for table in tables])
        ingredients = ingredients.drop_duplicates("ingredient_rx_cui")
        names = dict(
            zip(ingredients.ingredient_rx_cui, ingredients.ingredient_name.str.lower())
        )
        drugs, effects = {}, {}
        for i, id_ in enumerate(self.drug_ids):
            name = names.get(id_)
            if name:
                drugs.setdefault(name, i)
                drugs.setdefault(normalized_drug_name(name), i)
        for table in tables:
            terms = table[reactions_file].drop_duplicates()
            effects.update(zip(terms.pt_meddra_term.str.lower(), terms.pt_meddra_id))
        return drugs, effects

    def labels(self, date):
        filename = "adverse_reactions_active_labels.csv.gz"
        table = self.read(
            date,
            {
                filename: {
                    "usecols": [
                        "pt_meddra_id",
                        "num_ingredients",
                        "ingredients_rxcuis",
                    ],
                    "dtype": {"ingredients_rxcuis": str},
                }
            },
        )[filename]
        index = dict(zip(self.drug_ids, range(len(self.drug_ids))))
        single = table[table.num_ingredients == 1]
        mapped = single.ingredients_rxcuis.map(index).dropna()
        return set(
            zip(
                mapped.astype(int), single.loc[mapped.index, "pt_meddra_id"].astype(int)
            )
        )


def read_fda_table(archive, table, columns):
    member = next(
        name
        for name in archive.namelist()
        if table in name.upper() and name.lower().endswith(".txt")
    )
    with archive.open(member) as stream:
        return pd.read_csv(
            stream,
            sep="$",
            usecols=columns,
            dtype=str,
            encoding="latin-1",
            on_bad_lines="skip",
            quoting=3,
        )


def read_quarter(path, drug_names, effect_ids):
    with ZipFile(path) as archive:
        cases = read_fda_table(
            archive, "DEMO", ["primaryid", "caseid", "caseversion", "init_fda_dt"]
        )
        drugs = read_fda_table(
            archive, "DRUG", ["primaryid", "role_cod", "drugname", "prod_ai"]
        )
        reactions = read_fda_table(archive, "REAC", ["primaryid", "pt"])
    drugs = drugs[drugs.role_cod.isin(("PS", "SS"))]
    pairs = drugs[["prod_ai", "drugname"]].drop_duplicates()

    def ingredient_id(active, name):
        for value in (active, name):
            if isinstance(value, str) and value.strip():
                if "\\" in value or "/" in value or " and " in value.lower():
                    return -1
                lowered = value.lower().strip()
                index = drug_names.get(
                    lowered, drug_names.get(normalized_drug_name(lowered), -1)
                )
                if index >= 0:
                    return index
        return -1

    pairs["ing_idx"] = [
        ingredient_id(active, name)
        for active, name in zip(pairs.prod_ai, pairs.drugname)
    ]
    drugs = drugs.merge(pairs, on=["prod_ai", "drugname"])
    drugs = drugs.loc[drugs.ing_idx >= 0, ["primaryid", "ing_idx"]].drop_duplicates()
    reactions["pt_id"] = reactions.pt.str.lower().map(effect_ids)
    reactions = reactions.dropna(subset=["pt_id"])[["primaryid", "pt_id"]]
    combined = cases.merge(drugs, on="primaryid").merge(reactions, on="primaryid")
    return combined[
        ["caseid", "caseversion", "init_fda_dt", "ing_idx", "pt_id"]
    ].astype(
        {
            "pt_id": np.int64,
            "ing_idx": np.int32,
        }
    )


def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parquet.part")
    frame.to_parquet(partial, index=False)
    partial.replace(path)


def build_cases(data, onsides):
    """Map all releases and keep the latest represented version of each case."""
    missing = [
        q
        for q in QUARTERS
        if not (data / "quarterly" / f"faers_ascii_{q}.zip").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"missing FDA releases: {', '.join(missing)}")
    mappings = onsides.case_mappings()
    parts = []
    for q in QUARTERS:
        part = data / "cases" / f"cases_{q}.parquet"
        if not part.is_file():
            frame = read_quarter(data / "quarterly" / f"faers_ascii_{q}.zip", *mappings)
            write_parquet(frame, part)
            print(f"Mapped {q}: {len(frame):,} case/ingredient/effect rows", flush=True)
        parts.append(part)

    cases = pd.concat((pd.read_parquet(part) for part in parts), ignore_index=True)
    version = pd.to_numeric(cases.caseversion, errors="coerce").fillna(0)
    latest = version.groupby(cases.caseid).transform("max")
    cases = cases[version == latest].copy()
    cases["init"] = pd.to_datetime(cases.init_fda_dt, format="%Y%m%d", errors="coerce")
    cases = cases.dropna(subset=["init"]).drop_duplicates(
        ["caseid", "ing_idx", "pt_id"]
    )
    path = data / "faers_cases_all.parquet"
    write_parquet(cases[["caseid", "init", "ing_idx", "pt_id"]], path)
    return path


def report_counts(cases):
    return (
        cases.groupby(["ing_idx", "pt_id"]).caseid.nunique(),
        cases.groupby("ing_idx").caseid.nunique(),
        cases.groupby("pt_id").caseid.nunique(),
        cases.caseid.nunique(),
    )


def log_ror(count, drug_count, effect_count, all_count):
    a = count + 0.5
    b = drug_count - count + 0.5
    c = effect_count - count + 0.5
    d = all_count - drug_count - effect_count + count + 0.5
    ratio = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return ratio, ratio - 1.96 * se


def future_pairs(cases, split):
    start, cutoff, end = WINDOWS[split]
    base = cases[(cases.init >= start) & (cases.init < cutoff)]
    outcome = cases[(cases.init >= cutoff) & (cases.init < end)]
    if outcome.empty:
        raise ValueError(f"FAERS has no reports in the {split} outcome window")
    pairs_b, drugs_b, effects_b, total_b = report_counts(base)
    pairs_o, drugs_o, effects_o, total_o = report_counts(outcome)
    effects = effects_b[effects_b >= 50].index.to_numpy()
    drugs = np.intersect1d(drugs_b[drugs_b >= 20].index, drugs_o[drugs_o >= 20].index)
    index = pd.MultiIndex.from_product([drugs, effects], names=["ing_idx", "pt_id"])
    pairs = index.to_frame(index=False)
    pairs["A_b"] = pairs_b.reindex(index).fillna(0).to_numpy()
    pairs["Nd_b"] = pairs.ing_idx.map(drugs_b)
    pairs["Np_b"] = pairs.pt_id.map(effects_b)
    pairs["lror_b"], lower_b = log_ror(pairs.A_b, pairs.Nd_b, pairs.Np_b, total_b)
    count_o = pairs_o.reindex(index).fillna(0).to_numpy()
    _, lower_o = log_ror(
        count_o,
        pairs.ing_idx.map(drugs_o),
        pairs.pt_id.map(effects_o).fillna(0),
        total_o,
    )
    pairs["y"] = ((count_o >= 3) & (lower_o > 0)).astype(int)
    return pairs.loc[~((pairs.A_b >= 3) & (lower_b > 0))].reset_index(drop=True)


def snapshot_columns(drugs, effects, label_pairs, atc4):
    n_drugs = len(atc4)
    effects_unique = np.unique(effects)
    indices = dict(zip(effects_unique, range(len(effects_unique))))
    labels = np.zeros((n_drugs, len(indices)), np.float32)
    for drug, effect in label_pairs:
        if effect in indices:
            labels[drug, indices[effect]] = 1
    columns = np.searchsorted(effects_unique, effects)
    own = labels[drugs, columns]
    result = {
        "own": own,
        "root_pos": labels.sum(0)[columns] - own,
        "root_tot": np.full(len(drugs), n_drugs - 1),
    }
    for name, level in zip(
        ("a1", "a3", "a4"), ([a[:1] for a in atc4], [a[:4] for a in atc4], atc4)
    ):
        classes, inverse = np.unique(level, return_inverse=True)
        membership = np.zeros((len(classes), n_drugs), np.float32)
        membership[inverse, np.arange(n_drugs)] = 1
        result[f"{name}_pos"] = (membership @ labels)[inverse[drugs], columns] - own
        result[f"{name}_tot"] = membership.sum(1)[inverse[drugs]] - 1
    return result


def build_pair_tables(data, cases_path, onsides, splits, *, historical_edit=False):
    cases = pd.read_parquet(cases_path)
    dates = (*CORE_SNAPSHOTS, "20240925") if historical_edit else CORE_SNAPSHOTS
    snapshots = {date: onsides.labels(date) for date in dates}
    for split in splits:
        table = future_pairs(cases, split)
        columns = {
            f"{name}@{date}": value.astype(np.float32)
            for date, labels in snapshots.items()
            if date != "20240925" or split != "train"
            for name, value in snapshot_columns(
                table.ing_idx.to_numpy(), table.pt_id.to_numpy(), labels, onsides.atc4
            ).items()
        }
        table = pd.concat([table, pd.DataFrame(columns)], axis=1)
        write_parquet(table, data / f"{split}_evidence.parquet")
        print(f"Built {split}: {len(table):,} eligible pairs", flush=True)
