"""As-of FAERS inputs for the Signal acceptance rows C1–C4.

Port of the research audit `audit_t38u/asof_build.py` together with the steps it read from disk:

* per-quarter case tables (`data_build/faers_build.py QUARTER`, here `faers_data.read_quarter`);
* the **staged** combines of repro_report_t38u bug 7: the locked kir2 train table was built from quarters
  <= 2025q2, kir3 from <= 2026q2 and kir4 from <= 2026q3. Case-version replacement makes a later combine not a
  superset of an earlier one, so each table gets its own combine (`combine`), never one combine of everything;
* the pair tables (`data_build/kir2_build.py`, `t15u/confirm/kir3_build.py`, `kir4_build.py`) and their per-snapshot
  OnSIDES evidence (`t15u/build_kir2_ev.py`, `chainfeat.evidence`);
* the as-of re-count (only quarterly files <= the cutoff) and the locked v08gate_all features
  (`t29u/signal_gbm_lock.py:build`, `t19u/kir_ana.py`, `t15u/chainfeat.py`).

Every step keeps the research operation order (pandas group-bys, float32 torch operators with 4 threads) because the
outputs are compared to the research cache by sha256. Needs pandas, pyarrow and torch.
"""

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from amethyst.tasks.faers_data import QUARTERS, OnSides, read_quarter, write_parquet

# table -> (last quarter in its staged combine, baseline window, outcome window, as-of cutoff quarter)
TABLES = {
    "kir2_train": ("2025q2", ("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"), "2023q4"),
    "kir3_test": ("2026q2", ("2024-07-01", "2025-07-01"), ("2025-07-01", "2026-07-01"), "2025q2"),
    "kir4_test": ("2026q3", ("2025-07-01", "2026-07-01"), ("2026-07-01", "2026-10-01"), "2026q2"),
}
SNAPSHOTS = ("20231113", "20240312")
PROFILE_CUTOFF, PROFILE_WINDOW = "2023q4", ("2023-01-01", "2024-01-01")
RESEARCH_SHA256 = {
    "asof_kir2_train_X.npy": ("78e52779716e36b1109d512fa7d64c3762f5389971ed84c4c00778480a0223b0", (1986234, 24)),
    "asof_kir3_test_X.npy": ("9805ab98844deeb6fca62ac84361366acbafdc5ef9ce58de8933c720ea873bf3", (1909307, 24)),
    "asof_kir4_test_X.npy": ("42f62c9a9a0115328ea9d4c28fed9980017c795f798bd4678b11c5619d70cb39", (1432813, 24)),
    "kir2_train_meta.npz": ("1f8b2f898734207e367c6c13116e9f9c125db5ff8a9a2d5e0342b5e2c8124a40", None),
    "kir3_test_meta.npz": ("14e73a0da40f2de36a7bea05676b9682737eb45ea058376e8bdf0b8a64e86808", None),
    "kir4_test_meta.npz": ("b0908299399c3c0585ef6f80a3c698638e241258adf162f4893457724dae59cb", None),
}
W_OWN, Q, K = 20.0, 8, 25


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------ cases
def quarter_cases(data, onsides, log=print):
    """data/faers/cases/cases_<q>.parquet for every release (faers_build.py QUARTER)."""
    mappings = None
    for q in QUARTERS:
        part = data / "cases" / f"cases_{q}.parquet"
        if part.is_file():
            continue
        mappings = mappings or onsides.case_mappings()
        frame = read_quarter(data / "quarterly" / f"faers_ascii_{q}.zip", *mappings)
        write_parquet(frame, part)
        log(f"mapped {q}: {len(frame):,} case/ingredient/effect rows")


def _quarters_upto(last):
    return [q for q in QUARTERS if q <= last]


def combine(data, last):
    """faers_build.py combine over the quarter files present at that stage (<= `last`), in sorted file order."""
    d = pd.concat([pd.read_parquet(data / "cases" / f"cases_{q}.parquet") for q in _quarters_upto(last)])
    d["cv"] = pd.to_numeric(d.caseversion, errors="coerce").fillna(0)
    d = d[d.cv == d.groupby("caseid").cv.transform("max")]
    d["init"] = pd.to_datetime(d.init_fda_dt, format="%Y%m%d", errors="coerce")
    d = d.dropna(subset=["init"])
    return d.drop_duplicates(["caseid", "ing_idx", "pt_id"])[["caseid", "init", "ing_idx", "pt_id"]]


def view(data, cutoff, start, end):
    """As-of window: only quarterly files <= cutoff, latest version per case inside the window (asof_build.view)."""
    a, b = start.replace("-", ""), end.replace("-", "")
    parts = []
    for q in _quarters_upto(cutoff):
        d = pd.read_parquet(data / "cases" / f"cases_{q}.parquet")
        parts.append(d[(d.init_fda_dt >= a) & (d.init_fda_dt < b)])
    d = pd.concat(parts)
    d["cv"] = pd.to_numeric(d.caseversion, errors="coerce").fillna(0)
    d = d[d.cv == d.groupby("caseid").cv.transform("max")].drop_duplicates(["caseid", "ing_idx", "pt_id"])
    return d[["caseid", "ing_idx", "pt_id"]].reset_index(drop=True)


def counts(x):
    return (x.groupby(["ing_idx", "pt_id"]).caseid.nunique(), x.groupby("ing_idx").caseid.nunique(),
            x.groupby("pt_id").caseid.nunique(), x.caseid.nunique())


def ror_lo(A, Nd, Np, N):
    a = A + .5
    b = Nd - A + .5
    c = Np - A + .5
    d = N - Nd - Np + A + .5
    lr = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return lr, lr - 1.96 * se


# ------------------------------------------------------------------------------------------------ evidence
class Knowledge:
    """realkb.json universe + OnSIDES labels (chainfeat.labels_v2 / evidence)."""

    def __init__(self, onsides):
        self.onsides = onsides
        self.nd = len(onsides.drug_ids)
        atc4 = np.asarray(onsides.atc4)
        self.levels = [np.array([a[:1] for a in atc4]), np.array([a[:4] for a in atc4]), atc4]
        self._labels = {}

    def labels(self, date):
        if date not in self._labels:
            self._labels[date] = self.onsides.labels(date)
        return self._labels[date]

    def evidence(self, drugs, pts, labset):
        up = np.unique(pts)
        pi = {p: j for j, p in enumerate(up)}
        L = np.zeros((self.nd, len(up)), np.float32)
        for d, p in labset:
            j = pi.get(p)
            if j is not None:
                L[d, j] = 1
        col = np.array([pi[p] for p in pts])
        own = L[drugs, col]
        out = {"own": own, "root_pos": L.sum(0)[col] - own, "root_tot": np.full(len(drugs), self.nd - 1.0)}
        for name, level in zip(["a1", "a3", "a4"], self.levels):
            u, inv = np.unique(level, return_inverse=True)
            M = np.zeros((len(u), self.nd), np.float32)
            M[inv, np.arange(self.nd)] = 1
            cnt = M @ L
            tot = M.sum(1)
            out[f"{name}_pos"] = cnt[inv[drugs], col] - own
            out[f"{name}_tot"] = tot[inv[drugs]] - 1.0
        return out

    def label_matrix(self, labset):
        pts = np.unique([p for _, p in labset])
        pi = {p: j for j, p in enumerate(pts)}
        L = np.zeros((self.nd, len(pts)), np.float32)
        for d, p in labset:
            L[d, pi[p]] = 1
        return L, pi

    def faers_matrix(self, C, a, b, minA=1):
        x = C[(C.init >= a) & (C.init < b)]
        g = x.groupby(["ing_idx", "pt_id"]).caseid.nunique().reset_index()
        g = g[(g.ing_idx < self.nd) & (g.caseid >= minA)]
        pts = np.unique(g.pt_id)
        pi = {p: j for j, p in enumerate(pts)}
        L = np.zeros((self.nd, len(pts)), np.float32)
        L[g.ing_idx.values, g.pt_id.map(pi).values] = 1
        return L, pi


def pair_table(C, base, outcome, knowledge, snapshots=SNAPSHOTS):
    """kir2_build.build / kir3_build universe: pts with Np_b >= 50, drugs with Nd >= 20 in both windows, sig_b dropped."""
    def window(a, b):
        return C[(C.init >= a) & (C.init < b)]

    Ab, Ndb, Npb, Nb = counts(window(*base))
    Ao, Ndo, Npo, No = counts(window(*outcome))
    pts = Npb[Npb >= 50].index.values
    drugs = np.intersect1d(Ndb[Ndb >= 20].index.values, Ndo[Ndo >= 20].index.values)
    G = pd.MultiIndex.from_product([drugs, pts], names=["ing_idx", "pt_id"]).to_frame(index=False)
    mi = pd.MultiIndex.from_frame(G[["ing_idx", "pt_id"]])
    G["A_b"] = Ab.reindex(mi).fillna(0).values
    G["Nd_b"] = G.ing_idx.map(Ndb).values
    G["Np_b"] = G.pt_id.map(Npb).values
    G["lror_b"], lo_b = ror_lo(G.A_b, G.Nd_b, G.Np_b, Nb)
    G["sig_b"] = (G.A_b >= 3) & (lo_b > 0)
    G["A_o"] = Ao.reindex(mi).fillna(0).values
    _, lo_o = ror_lo(G.A_o, G.ing_idx.map(Ndo).values, G.pt_id.map(Npo).fillna(0).values, No)
    G["y"] = ((G.A_o >= 3) & (lo_o > 0)).astype(int)
    G = G[~G.sig_b].reset_index(drop=True)[["ing_idx", "pt_id", "A_b", "Nd_b", "Np_b", "lror_b", "y"]]
    for v in snapshots:
        for k, a in knowledge.evidence(G.ing_idx.values, G.pt_id.values, knowledge.labels(v)).items():
            G[f"{k}@{v}"] = a.astype(np.float32)
    return G


# ------------------------------------------------------------------------------------------------ features
def _hier_c(ch, kappa=2.0):
    m = np.full(len(ch[0][0]), .5)
    for wp, w in ch:
        m = np.where(w > 0, (wp + kappa * m) / np.maximum(w + kappa, 1e-9), m)
    return m


def _w2c(w):
    return w / (w + 1.0)


def _lg(v):
    return np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))


def _lgit(v):
    return np.log((v + 1e-4) / (1 - v + 1e-4))


def _snapchain_revise_u(evs):
    e = evs[-1]
    ch = [(e[f"{lv}_pos"], e[f"{lv}_tot"]) for lv in ["root", "a1", "a3", "a4"]]
    ch.append((W_OWN * e["own"], np.full_like(e["own"], W_OWN)))
    L = np.stack([e["own"] for e in evs], 1)
    ch[-1] = (1.0 * L.sum(1), np.full(len(L), 1.0 * L.shape[1]))
    return ch


def _kfeat(ch):
    full = _hier_c(ch)
    cls = _hier_c(ch[:-1])
    own_f = np.where(ch[-1][1] > 0, ch[-1][0] / np.maximum(ch[-1][1], 1e-9), 0.)
    c4 = _w2c(ch[-2][1])
    r4 = ch[-2][0] / np.maximum(ch[-2][1], 1)
    r3 = ch[-3][0] / np.maximum(ch[-3][1], 1)
    return np.c_[own_f, _lg(full), _lg(cls), c4, r4, r3]


def _opmats(L):
    import torch

    T = torch.from_numpy(L)
    CN = T @ T.T
    n = T.sum(1)
    J = CN / (n[:, None] + n[None, :] - CN).clamp(min=1)
    J.fill_diagonal_(0)

    def kh(W, k):
        th = torch.topk(W, k, 1).values[:, -1:]
        return W * (W >= th)

    Wq = kh(J ** Q, K)
    W2q = kh(J ** (2 * Q), K)
    dq = Wq.sum(1, keepdim=True) + 1e-9
    evid = Wq @ T
    return dict(ana=((Wq @ T) / dq).numpy(), ind=((W2q @ T) / (evid + 1e-9)).numpy(), ded=((W2q @ T) / dq).numpy(),
                abd=(evid / (evid + 1.0)).numpy(), exe=np.log1p(evid).numpy())


def _lookup(M, pi, drugs, pts):
    col = np.array([pi.get(p, -1) for p in pts])
    v = np.zeros(len(drugs), np.float32)
    ok = col >= 0
    v[ok] = M[drugs[ok], col[ok]]
    return v


def _tokens(ops, pi, drugs, pts):
    return {name: (_lookup(M, pi, drugs, pts) if name == "exe" else _lgit(np.clip(_lookup(M, pi, drugs, pts), 0, 1)))
            for name, M in ops.items()}


def features(d, label_ops, faers_ops):
    """signal_gbm_lock.build: 5 count features, 6 knowledge features, 10 operator tokens, 3 gated analogy features."""
    evs = [{k.split("@")[0]: d[k].values for k in d.columns if k.endswith("@" + s)} for s in SNAPSHOTS]
    Kf = _kfeat(_snapchain_revise_u(evs))
    Fa = np.c_[np.log1p(d.A_b), np.log1p(d.Nd_b), np.log1p(d.Np_b), d.lror_b, (d.A_b > 0)].astype(np.float32)
    dr, pt = d.ing_idx.values, d.pt_id.values
    Ab = d.A_b.values
    TK = _tokens(label_ops[0], label_ops[1], dr, pt)
    TF = _tokens(faers_ops[0], faers_ops[1], dr, pt)
    A = np.c_[TK["ana"], TF["ana"]].astype(np.float32)
    gate = (1.0 / (1.0 + Ab)).astype(np.float32)
    G = np.c_[A * gate[:, None], np.log1p(Ab)].astype(np.float32)
    names = ["ana", "ind", "ded", "abd", "exe"]
    allop = np.c_[[TK[n] for n in names] + [TF[n] for n in names]].T.astype(np.float32)
    return np.c_[Fa, Kf, allop, G]


# ------------------------------------------------------------------------------------------------ driver
def build_asof(data, kb_path, out=None, tables=tuple(TABLES), log=print):
    """Write <out>/asof_<table>_X.npy, <table>_meta.npz, asof_<table>_inuni.npy and asof_stats.json."""
    import torch

    torch.set_num_threads(4)  # signal_gbm_lock.py
    data = Path(data)
    out = Path(out or data / "asof")
    out.mkdir(parents=True, exist_ok=True)
    onsides = OnSides.load(data / "onsides", Path(kb_path))
    quarter_cases(data, onsides, log)
    knowledge = Knowledge(onsides)
    stats_path = out / "asof_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.is_file() else {}

    P23 = view(data, PROFILE_CUTOFF, *PROFILE_WINDOW)
    P23["init"] = pd.Timestamp("2023-06-01")
    faers_L, faers_pi = knowledge.faers_matrix(P23, *PROFILE_WINDOW)
    faers_ops = _opmats(faers_L), faers_pi
    label_L, label_pi = knowledge.label_matrix(knowledge.labels("20240312"))
    label_ops = _opmats(label_L), label_pi
    stats["profile_cells_asof"] = int(faers_L.sum())
    del P23
    gc.collect()

    for table in tables:
        last, base, outcome, cutoff = TABLES[table]
        ev_path = data / "asof" / f"{table}_ev.parquet"
        if ev_path.is_file():
            d = pd.read_parquet(ev_path)
        else:
            C = combine(data, last)
            log(f"{table}: staged combine <= {last}: {len(C):,} rows, {C.caseid.nunique():,} cases")
            d = pair_table(C, base, outcome, knowledge)
            del C
            gc.collect()
            write_parquet(d, ev_path)
        meta = {"y": d.y.values.astype(np.int8), "ing": d.ing_idx.values.astype(np.int32),
                "pt": d.pt_id.values.astype(np.int32), "own1": d["own@20231113"].values.astype(np.int8),
                "own2": d["own@20240312"].values.astype(np.int8)}
        np.savez(out / f"{table}_meta.npz", **meta)

        x = view(data, cutoff, *base)
        Ab, Ndb, Npb, Nb = counts(x)
        del x
        gc.collect()
        mi = pd.MultiIndex.from_frame(d[["ing_idx", "pt_id"]])
        A2 = Ab.reindex(mi).fillna(0).values
        Nd2 = d.ing_idx.map(Ndb).fillna(0).values
        Np2 = d.pt_id.map(Npb).fillna(0).values
        lr2, lo2 = ror_lo(A2, Nd2, Np2, Nb)
        sig2 = (A2 >= 3) & (lo2 > 0)
        inuni = (Nd2 >= 20) & (Np2 >= 50) & (~sig2)
        stats[table] = dict(rows=len(d), N_case_asof=int(Nb), frac_A_changed=round(float((A2 != d.A_b.values).mean()), 4),
                            A_sum_locked=float(d.A_b.sum()), A_sum_asof=float(A2.sum()),
                            frac_Nd_changed=round(float((Nd2 != d.Nd_b.values).mean()), 4),
                            asof_sigb_rows=int(sig2.sum()), asof_out_of_universe=int((~inuni).sum()),
                            pos_out_of_universe=int((~inuni & (d.y.values == 1)).sum()),
                            frac_A_changed_pos=round(float((A2 != d.A_b.values)[d.y.values == 1].mean()), 4))
        d["A_b"] = A2
        d["Nd_b"] = Nd2
        d["Np_b"] = Np2
        d["lror_b"] = lr2
        X = features(d, label_ops, faers_ops).astype(np.float32)
        np.save(out / f"asof_{table}_X.npy", X)
        np.save(out / f"asof_{table}_inuni.npy", inuni)
        log(f"{table}: X {X.shape} {stats[table]}")
        stats_path.write_text(json.dumps(stats, indent=1))
        del d, X
        gc.collect()
    return compare(out, log)


def compare(folder, log=print):
    """Shape and sha256 of each as-of input against the research cache."""
    folder = Path(folder)
    result = {}
    for name, (expected, shape) in RESEARCH_SHA256.items():
        path = folder / name
        if not path.is_file():
            result[name] = {"present": False}
            continue
        got_shape = list(np.load(path, mmap_mode="r").shape) if name.endswith(".npy") else None
        digest = sha256(path)
        result[name] = {"present": True, "sha256": digest, "sha256_match": digest == expected,
                        "shape": got_shape, "shape_match": None if shape is None else got_shape == list(shape)}
        log(f"{name}: sha256 {'MATCH' if digest == expected else 'DIFFERS'}"
            + ("" if shape is None else f", shape {got_shape} vs {list(shape)}"))
    (folder / "asof_compare.json").write_text(json.dumps(result, indent=1))
    return result
