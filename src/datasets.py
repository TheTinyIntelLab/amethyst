"""Benchmark loaders for the slow lane (A-, D-series). They copy the locked protocol exactly
(the locked research scripts t35u/common.py, t35u/metrics.py and t39u/official_*.py):

* TDC graphs (HuRI, TWOSIDES, DisGeNET, miRTarBase, DrugBank) via PyTDC from `<data>/tdc` ([tdc] extra + pandas).
  Node ids are the sorted *string* ids; uni edges are sorted per pair, deduplicated (`np.unique(np.sort(E,1),0)`),
  self-loops dropped. Split: `default_rng(s).permutation(len(E))`, sizes int(.85n) / int(.10n) / rest.
  Negatives: rejection sampling against ALL known edges, one `rng.integers` draw at a time, as locked.
* OGB (ogbl-ddi, ogbl-biokg) via the `ogb` package ([ogb] extra): `LinkPropPredDataset.get_edge_split()` and the
  official `Evaluator`. The archives come from https://snap.stanford.edu/ogb/data/linkproppred/{ddi,biokg}.zip
  (the ogb package's own http:// URL returns HTTP 500). With torch >= 2.6 the split files need
  `torch.load(..., weights_only=False)`: they pickle numpy arrays. The OGB archives are a trusted source, so
  `trusted_torch_load()` enables that while the split is read, and only then.
"""

import contextlib
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np

OGB_URL = "https://snap.stanford.edu/ogb/data/linkproppred/{}.zip"
SEEDS = {"huri": 2034, "twosides": 2033, "disgenet": 2035, "mirtar": 2036, "drugbank": 2037}
HITS_K = {"huri": 20, "twosides": 50, "disgenet": 20, "mirtar": 20}


def data_dir(path=None):
    return Path(path or os.environ.get("AMETHYST_DATA", "data"))


# ------------------------------------------------------------------------------------------ splits / negatives
def split(E, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(E))
    ntr, nva = int(.85 * len(E)), int(.10 * len(E))
    return E[perm[:ntr]], E[perm[ntr:ntr + nva]], E[perm[ntr + nva:]]


def _uni_edges(pairs):
    ids = sorted(set(pairs[:, 0]) | set(pairs[:, 1]))
    idx = {k: i for i, k in enumerate(ids)}
    E = np.array([[idx[a], idx[b]] for a, b in pairs])
    E = E[E[:, 0] != E[:, 1]]
    return len(ids), np.unique(np.sort(E, 1), axis=0), ids


def random_negatives(D, n, seed):
    """Random non-edges, rejection-sampled against ALL known edges (locked `rand_negs`)."""
    seen = set(map(tuple, D["E"][:, :2].tolist()))
    rng = np.random.default_rng(seed)
    neg = []
    if D["kind"] == "uni":
        N = D["N"]
        while len(neg) < n:
            i, j = int(rng.integers(0, N)), int(rng.integers(0, N))
            if i != j and (min(i, j), max(i, j)) not in seen:
                neg.append((min(i, j), max(i, j)))
    else:
        while len(neg) < n:
            g, d = int(rng.integers(0, D["NG"])), int(rng.integers(0, D["ND"]))
            if (g, d) not in seen:
                neg.append((g, d))
    return np.array(neg)


def drugbank_negatives(D, test, relations, seed, per=50, draws=120):
    """One `default_rng(seed)` stream advanced across relations in sorted order, then test triples in array order;
    per triple the first ≤ `per` of `draws` integers(0, N) draws that are not the head and not a known (i, x, r)
    triple. Triples with fewer than `per` valid draws are skipped (locked/t35u/robust_lock.py)."""
    seen = set(map(tuple, D["E"].tolist()))
    rng = np.random.default_rng(seed)
    N = D["N"]
    rows = []
    for r in relations:
        for (i, j, _) in test[test[:, 2] == r]:
            js = [int(x) for x in rng.integers(0, N, draws) if x != i and (i, int(x), r) not in seen][:per]
            if len(js) < per:
                continue
            rows.append((int(i), int(j), int(r), js))
    return rows


# ------------------------------------------------------------------------------------------ TDC graphs
def load_tdc_graph(name, path=None):
    """Return the locked dataset dict for huri / twosides / disgenet / mirtar / drugbank."""
    tdc_path = str(data_dir(path) / "tdc")
    if name == "huri":
        from tdc.multi_pred import PPI

        df = PPI(name="HuRI", path=tdc_path).get_data()
        N, E, ids = _uni_edges(df[["Protein1_ID", "Protein2_ID"]].values)
        return dict(name=name, kind="uni", N=N, E=E, ids=ids, seed=SEEDS[name], K=20)
    if name == "twosides":
        from tdc.multi_pred import DDI

        df = DDI(name="TWOSIDES", path=tdc_path).get_data()
        N, E, ids = _uni_edges(df[["Drug1_ID", "Drug2_ID"]].drop_duplicates().values)
        return dict(name=name, kind="uni", N=N, E=E, ids=ids, seed=SEEDS[name], K=50)
    if name in ("disgenet", "mirtar"):
        from tdc.multi_pred import GDA, MTI

        if name == "disgenet":
            df = GDA(name="DisGeNET", path=tdc_path).get_data()
            cols = ["Gene_ID", "Disease_ID"]
        else:
            df = MTI(name="miRTarBase", path=tdc_path).get_data()
            cols = ["miRNA_ID", "Target_ID"]
        pairs = df[cols].astype(str).drop_duplicates().values
        G = sorted(set(pairs[:, 0]))
        Dn = sorted(set(pairs[:, 1]))
        gi = {k: i for i, k in enumerate(G)}
        di = {k: i for i, k in enumerate(Dn)}
        E = np.array([[gi[a], di[b]] for a, b in pairs])
        return dict(name=name, kind="bi", NG=len(G), ND=len(Dn), E=E, seed=SEEDS[name], K=20)
    if name == "drugbank":
        from tdc.multi_pred import DDI

        df = DDI(name="DrugBank", path=tdc_path).get_data()
        ids = sorted(set(df.Drug1_ID.astype(str)) | set(df.Drug2_ID.astype(str)))
        idx = {k: i for i, k in enumerate(ids)}
        T = df[["Drug1_ID", "Drug2_ID", "Y"]].copy()
        T["i"] = T.Drug1_ID.astype(str).map(idx)
        T["j"] = T.Drug2_ID.astype(str).map(idx)
        trip = T[["i", "j", "Y"]].drop_duplicates().values.astype(int)
        trip = trip[trip[:, 0] != trip[:, 1]]
        return dict(name=name, kind="multi", N=len(ids), E=trip, seed=SEEDS[name])
    raise ValueError(name)


def graph_split(D, mode="test", seed=0):
    """(graph edges, positive edges[, relations]) for mode 'val' (graph=train) or 'test' (graph=train+valid)."""
    TR, VA, TE = split(D["E"], seed)
    if D["kind"] == "multi":
        rels = sorted(int(r) for r in np.unique(TR[:, 2]) if (TR[:, 2] == r).sum() >= 500)
        graph = TR if mode == "val" else np.r_[TR, VA]
        return graph, (VA if mode == "val" else TE), rels
    return (TR, VA, None) if mode == "val" else (np.r_[TR, VA], TE, None)


def to_graph(D, edges, relations=None):
    import amethyst as am

    if D["kind"] == "uni":
        return am.Graph.from_edges(edges, D["N"])
    if D["kind"] == "bi":
        return am.Graph.from_edges(edges, D["NG"], kind="bi", num_right=D["ND"])
    keep = np.isin(edges[:, 2], relations)
    return am.Graph.from_edges(edges[keep], D["N"], kind="multiplex", relations=relations)


# ------------------------------------------------------------------------------------------ OGB
@contextlib.contextmanager
def trusted_torch_load():
    """OGB split files pickle numpy arrays; torch >= 2.6 refuses them unless weights_only=False. The files come from
    the official OGB archive (trusted source), so allow it inside this block only."""
    import torch

    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)
    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def ensure_ogb_layout(name, path=None):
    """Lay out <data>/ogb/ogbl_<name>/ from <data>/<name>.zip so LinkPropPredDataset never tries its http URL."""
    root = data_dir(path) / "ogb"
    target = root / f"ogbl_{name}"
    if target.is_dir():
        return root
    archive = data_dir(path) / f"{name}.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} missing: fetch {OGB_URL.format(name)} (python tools/download_data.py)")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    shutil.move(str(root / name), str(target))
    return root


def load_ogb(name, path=None):
    """Official split via the ogb package. name: 'ddi' or 'biokg'. Returns (split dict, num_nodes or dataset)."""
    from ogb.linkproppred import LinkPropPredDataset

    root = ensure_ogb_layout(name, path)
    with trusted_torch_load():
        ds = LinkPropPredDataset(f"ogbl-{name}", root=str(root))
        split_edge = ds.get_edge_split()
    return split_edge, ds


def ddi_split(path=None):
    """ogbl-ddi official split as numpy arrays: train, valid, valid_neg, test, test_neg; and N."""
    s, ds = load_ogb("ddi", path)
    out = {"train": np.asarray(s["train"]["edge"])}
    for part in ("valid", "test"):
        out[part] = np.asarray(s[part]["edge"])
        out[f"{part}_neg"] = np.asarray(s[part]["edge_neg"])
    return out, int(ds[0]["num_nodes"])


def ddi_split_raw(archive):
    """Documented fallback: read the five ogbl-ddi arrays straight from the official zip (trusted source, pickled
    numpy inside torch files). Must give the same arrays as `ddi_split` (checked by the slow-lane test)."""
    import io

    import torch

    out = {}
    with zipfile.ZipFile(archive) as z:
        for part in ("train", "valid", "test"):
            member, = (n for n in z.namelist() if n.endswith(f"/split/target/{part}.pt"))
            d = torch.load(io.BytesIO(z.read(member)), map_location="cpu", weights_only=False)
            out[part] = np.asarray(d["edge"], dtype=np.int64)
            if part != "train":
                out[f"{part}_neg"] = np.asarray(d["edge_neg"], dtype=np.int64)
    return out


def ogb_evaluator(name):
    from ogb.linkproppred import Evaluator

    return Evaluator(f"ogbl-{name}")
