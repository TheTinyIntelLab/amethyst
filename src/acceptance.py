"""Acceptance harness (ENGINEERING_SPEC §4). Every number is computed live through the public API
(`Graph`, `LinkPredictor`, `baselines`, `PropertyPredictor`), never read from a record.

Verdicts (§4.0):
  EXACT        |Δ| ≤ tolerance (1e-6 on a metric unless the expected value itself was stored rounded)
  PASS_TOL     the 12 Signal rows C1-C4 only: AUPRC within ±0.005, or a confidence interval above zero (§4.3)
  FLOAT_NOISE  ogbl-ddi Hits@K only: |Δ| ≤ min(2e-5, 5 flips / n), reported with the flip count
  FAIL         anything larger. The item is reported and the run continues with the next item. Never retuned.
  INFO         no expected value; reported only
  NOT RUN      with the reason (missing data / extra / not implemented / infeasible)
Two more categories exist only in a separate AMENDED column and never replace the strict verdict: HW_NOISE and
REF_ISA (see `AMENDED` below). Both are historical diagnoses of recorded runs; neither is re-established by a new run.
Run order: A4, A4b → A1–A3 → A5–A11 → A12–A15 → A16 → A17 → B → D → C.
Expected values: results/acceptance_expected.json (built by tools/extract_expected.py from the locked files).
"""

import json
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from amethyst import baselines, datasets
from amethyst.efficiency import query_timing
from amethyst.graph import Graph
from amethyst.metrics import auroc_vec, hits_vec, paired_bootstrap, rank_ties
from amethyst.paths import REFERENCE_DATA, ROOT
from amethyst.predictor import LinkPredictor

EXPECTED_PATH = ROOT / "results" / "acceptance_expected.json"
GOLDEN = REFERENCE_DATA / "golden"


@dataclass
class Row:
    id: str
    dataset: str
    metric: str
    expected: float | None
    got: float | None = None
    tol: float | None = None
    verdict: str = "NOT RUN"
    note: str = ""
    source: str = ""
    scope: str = "headline"

    @property
    def diff(self):
        if self.expected is None or self.got is None:
            return None
        return abs(self.got - self.expected)


def judge(row, n_flip_base=None):
    """Set row.verdict from expected/got/tol. n_flip_base: number of positives (ogbl-ddi Hits@K FLOAT_NOISE rule)."""
    if row.got is None or not np.isfinite(row.got):
        row.verdict = "NOT RUN" if row.got is None else "FAIL"
        return row
    d = row.diff
    if d <= row.tol:
        row.verdict = "EXACT"
    elif n_flip_base:
        limit = min(2e-5, 5 / n_flip_base)
        flips = int(round(d * n_flip_base))
        if d <= limit:
            row.verdict = "FLOAT_NOISE"
            row.note = (row.note + f"; {flips} flipped comparison(s) of {n_flip_base}").lstrip("; ")
        else:
            row.verdict = "FAIL"
    else:
        row.verdict = "FAIL"
    return row


# Diagnoses attached to a row only when it FAILs. They were made on recorded runs and never change the verdict.
HISTORICAL = "historical diagnosis of a recorded run, not re-established here: "
DIAGNOSES = {
    ("A15", "RA MRR"): "float32 sums break exact ties: all 26 queries where the lock and the API rank differently hold "
                       "an exact tie; in exact arithmetic the lock is wrong on 14 of them and the API on 21 "
                       "(docs/verification/diagnostics/V4_a15_ra.txt)",
    ("D4", "DEG tuned minus AA MRR"): "the locked t36u torch code itself gives +1.90e-5 on this machine (not "
                                      "reproducible here); with float64 pooling 1 TUNED and 2 AA rank flips remain "
                                      "(docs/verification/diagnostics/T1_D4_after.txt)",
    ("D4", "STRUCT tuned minus AA MRR"): "the locked t36u torch code itself gives +2.85e-6 on this machine; 2 AA rank "
                                         "flips (baseline path) remain (docs/verification/diagnostics/T1_D4_after.txt)",
}


class Context:
    def __init__(self, data=None, log=print, timing=True):
        self.data = datasets.data_dir(data)
        self.expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
        self.cache = {}
        self.log = log
        self.timing = timing
        self.efficiency = []
        self.runtime = {}  # stage -> thread / CPU-kernel record, saved with the stage

    def row(self, item, label, dataset, got=None, note="", scope="headline", n_flip_base=None, tol=None):
        spec = self.expected[item][label]
        row = Row(item, dataset, label, spec["value"], None if got is None else float(got),
                  spec["tol"] if tol is None else tol, note=note or spec.get("note", ""), source=spec["source"],
                  scope=scope)
        judge(row, n_flip_base)
        if row.verdict == "FAIL" and (item, label) in DIAGNOSES:
            row.note = (row.note + "; " + HISTORICAL + DIAGNOSES[item, label]).lstrip("; ")
        return row

    def not_run(self, item, reason, dataset=""):
        labels = self.expected.get(item, {"-": {"value": None, "tol": None, "source": ""}})
        return [Row(item, dataset, label, spec["value"], None, spec["tol"], "NOT RUN", reason, spec["source"])
                for label, spec in labels.items()]

    def measure(self, name, lp, build_s, relation=None):
        if not self.timing:
            return
        t = query_timing(lp, n=200, relation=relation)
        mem = lp.memory_bytes()  # every channel score/rank can read, both query directions
        self.efficiency.append(dict(model=name, params=lp.params, memory_mb=mem["total"] / 1e6,
                                    adjacency_mb=mem["adjacency"] / 1e6, knn_mb=mem["knn_index"] / 1e6,
                                    build_s=build_s, median_ms=t["median_ms"], p95_ms=t["p95_ms"],
                                    note=f"timing: tail queries on relation {relation}" if relation is not None
                                    else ""))

    def measure_baselines(self, name, lp, relation=None):
        if not self.timing:
            return
        for method in baselines.NAMES:
            start = time.perf_counter()
            scorer = baselines.row_scorer(lp.graph, method, relation)
            build = time.perf_counter() - start
            timing = query_timing(lp, relation=relation, scorer=scorer)
            mem = baselines.memory_bytes(lp.graph)  # every relation, both query directions (as the model row)
            self.efficiency.append(dict(model=f"{name} {method}", params=0, memory_mb=mem["total"] / 1e6,
                                        adjacency_mb=mem["adjacency"] / 1e6, build_s=build,
                                        median_ms=timing["median_ms"], p95_ms=timing["p95_ms"],
                                        note=f"timing: tail queries on relation {relation}" if relation is not None
                                        else ""))


def _timed_predictor(graph, preset, **overrides):
    start = time.perf_counter()
    lp = LinkPredictor(graph, preset, **overrides).build_all_channels()  # every channel score/rank can read
    return lp, time.perf_counter() - start


# ------------------------------------------------------------------------------------------------ A4 / A4b
def run_golden(ctx):
    rows = []
    for item, stem in (("A4", "t21u_ddi_NEW_jac8k20_test"), ("A4b", "t28u_ddi_cosmix_a65_q10_k20_test")):
        dataset = "ogbl-ddi golden arrays (offline)"
        try:
            pos = np.load(GOLDEN / f"{stem}pos.npy", allow_pickle=False)
            neg = np.load(GOLDEN / f"{stem}neg.npy", allow_pickle=False)
        except FileNotFoundError as error:  # the arrays are private; say which one and keep going
            spec = ctx.expected[item]["Hits@20"]
            reason = f"missing archived reference array: {Path(error.filename).name} (see AMETHYST_REFERENCE_DATA)"
            rows.append(Row(item, dataset, "Hits@20", spec["value"], tol=spec["tol"], note=reason, source=spec["source"]))
            continue
        rows.append(ctx.row(item, "Hits@20", dataset, hits_vec(pos, neg, 20).mean()))
    return rows


# ------------------------------------------------------------------------------------------------ A1–A3
def score_array_row(item, preset, scores, golden, tol=1e-6):
    """Per-score comparison with a locked golden array pair (spec §4.0: |Δ| <= 1e-6 per score is EXACT; there is no
    FLOAT_NOISE allowance for score arrays). Reports max|Δ|, the count of scores over 1e-6 and flipped positives
    (positives on the other side of the 20th-highest negative)."""
    row = Row(item, f"ogbl-ddi test score arrays, {preset} vs {golden}{{pos,neg}}.npy", "score max|delta|", 0.0,
              tol=tol, source=f"results/golden/{golden}{{pos,neg}}.npy")
    try:
        gp = np.load(GOLDEN / f"{golden}pos.npy", allow_pickle=False)
        gn = np.load(GOLDEN / f"{golden}neg.npy", allow_pickle=False)
    except FileNotFoundError as error:
        row.note = f"missing archived reference array: {Path(error.filename).name}"
        return row
    p, q = scores
    delta = np.abs(np.concatenate([p - gp, q - gn]).astype(np.float64))
    th, gth = np.sort(q)[-20], np.sort(gn)[-20]
    flips = int(((p > th) != (gp > gth)).sum())
    row.got = float(delta.max())
    row.note = f"{int((delta > tol).sum())} of {len(delta)} scores over {tol:g}; {flips} flipped positives"
    return judge(row)


def _ddi(ctx):
    if "ddi" not in ctx.cache:
        split, n = datasets.ddi_split(ctx.data)
        ctx.cache["ddi"] = (split, n, Graph.from_edges(split["train"], n))
    return ctx.cache["ddi"]


def run_ddi(ctx):
    split, n, G = _ddi(ctx)
    ev = datasets.ogb_evaluator("ddi")
    ev.K = 20
    n_pos = len(split["test"])
    rows = []

    def official(p, q):
        return float(ev.eval({"y_pred_pos": p, "y_pred_neg": q})["hits@20"])
    for item, preset, golden in (("A1", "amethyst-ddi", "t28u_ddi_cosmix_a65_q10_k20_test"), ("A2", "default", None)):
        lp, build = _timed_predictor(G, preset)
        ctx.measure(f"ogbl-ddi {preset}", lp, build)
        scores = {part: (lp.score(split[part]), lp.score(split[f"{part}_neg"])) for part in ("test", "valid")}
        ctx.cache[f"ddi_scores_{preset}"] = scores["test"]
        rows.append(ctx.row(item, "Hits@20 test", "ogbl-ddi official split, graph=train, ogb Evaluator",
                            official(*scores["test"]), n_flip_base=n_pos))
        rows.append(ctx.row(item, "Hits@20 val", "ogbl-ddi official split (valid)", official(*scores["valid"]),
                            n_flip_base=len(split["valid"])))
        if golden:
            rows.append(score_array_row(item, preset, scores["test"], golden))
    # A4: the legacy Jaccard preset against its locked t21u golden arrays
    lp = LinkPredictor(G, "legacy-ddi-jac8k20")
    test = (lp.score(split["test"]), lp.score(split["test_neg"]))
    rows.append(score_array_row("A4", "legacy-ddi-jac8k20", test, "t21u_ddi_NEW_jac8k20_test"))
    for name in ("AA", "CN", "RA"):
        p = baselines.score_pairs(G, name, split["test"])
        q = baselines.score_pairs(G, name, split["test_neg"])
        rows.append(ctx.row("A3", f"{name} Hits@20 test", "ogbl-ddi official split", official(p, q), n_flip_base=n_pos))
    ctx.measure_baselines("ogbl-ddi", lp)
    return rows


# ------------------------------------------------------------------------------------------------ TDC graphs
def _tdc(ctx, name):
    key = f"tdc_{name}"
    if key not in ctx.cache:
        ctx.cache[key] = datasets.load_tdc_graph(name, ctx.data)
    return ctx.cache[key]


def _negatives(ctx, D, n, seed):
    key = ("neg", D["name"], n, seed)
    if key not in ctx.cache:
        ctx.cache[key] = datasets.random_negatives(D, n, seed)
    return ctx.cache[key]


def eval_pairs(lp_or_baseline, G, pos, neg, cast32=False):
    if isinstance(lp_or_baseline, str):
        ps, ns = baselines.score_pairs(G, lp_or_baseline, pos), baselines.score_pairs(G, lp_or_baseline, neg)
    else:
        ps, ns = lp_or_baseline.score(pos), lp_or_baseline.score(neg)
    if cast32:
        ps, ns = ps.astype(np.float32), ns.astype(np.float32)
    return ps, ns


def metric_values(ps, ns, K):
    return {"auroc": float(auroc_vec(ps, ns).mean()), f"hits{K}": float(hits_vec(ps, ns, K).mean()),
            "hits20": float(hits_vec(ps, ns, 20).mean()), "hits50": float(hits_vec(ps, ns, 50).mean())}


def _uni_bi_setup(ctx, name, seed=0, neg_seed=None):
    D = _tdc(ctx, name)
    g, p, _ = datasets.graph_split(D, "test", seed)
    G = datasets.to_graph(D, g)
    neg = _negatives(ctx, D, 5 * len(p), D["seed"] if neg_seed is None else neg_seed)
    return D, G, p, neg


def run_uni_bi(ctx, item, name, preset, labels, overrides=None, cast32=False, legacy=None, time_it=True):
    D, G, p, neg = _uni_bi_setup(ctx, name)
    lp, build = _timed_predictor(G, preset, **(overrides or {}))
    if time_it:
        ctx.measure(f"{name} {preset}", lp, build)
        if preset == "default":
            ctx.measure_baselines(name, lp)
    vals = metric_values(*eval_pairs(lp, G, p, neg, cast32), D["K"])
    rows = []
    for label, metric in labels:
        rows.append(ctx.row(item, label, f"{name} 85/10/5 seed 0, graph=train+valid, neg seed {D['seed']}",
                            vals[metric], scope="legacy-preset" if legacy else "headline"))
    return rows


def run_drugbank(ctx, item, preset, labels, seed=0, neg_seed=None, rank_rule="ties_half", time_it=True):
    D = _tdc(ctx, "drugbank")
    g, test, rels = datasets.graph_split(D, "test", seed)
    G = datasets.to_graph(D, g, rels)
    lp, build = _timed_predictor(G, preset)
    if time_it:
        ctx.measure(f"drugbank {preset} ({len(rels)} relations)", lp, build, relation=rels[0])
        ctx.measure_baselines("DrugBank sample relation", lp, relation=rels[0])
    key = ("dbneg", seed, neg_seed)
    if key not in ctx.cache:
        _, VA, TE = datasets.split(D["E"], seed)
        ctx.cache[key] = datasets.drugbank_negatives(D, TE, rels, D["seed"] if neg_seed is None else neg_seed)
    triples = ctx.cache[key]
    vals = _multiplex_metrics(lp, triples, rank_rule)
    return [ctx.row(item, label, f"DrugBank multiplex ({len(rels)} rels >= 500 train edges)", vals[metric])
            for label, metric in labels], vals


def _multiplex_metrics(scorer, triples, rank_rule="ties_half", graph=None):
    heads = np.array([t[0] for t in triples])
    tails = np.array([t[1] for t in triples])
    rels = np.array([t[2] for t in triples])
    negs = np.array([t[3] for t in triples])
    if isinstance(scorer, str):
        ps = np.empty(len(heads), np.float32)
        ns = np.empty(negs.shape, np.float32)
        for r in np.unique(rels):
            m = rels == r
            ps[m] = baselines.score_pairs(graph, scorer, np.c_[heads[m], tails[m]], relation=int(r))
            P = np.c_[np.repeat(heads[m], negs.shape[1]), negs[m].ravel()]
            ns[m] = baselines.score_pairs(graph, scorer, P, relation=int(r)).reshape(-1, negs.shape[1])
    else:
        ps = scorer.score(np.c_[heads, tails, rels])
        ns = scorer.score(np.c_[np.repeat(heads, negs.shape[1]), negs.ravel(),
                                np.repeat(rels, negs.shape[1])]).reshape(negs.shape)
    if rank_rule == "ties_half":
        rk = rank_ties(ps, ns)
    else:  # t33u: rank = 1 + #(neg >= pos)
        rk = 1 + (ns >= ps[:, None]).sum(1)
    return {"auroc": float(auroc_vec(ps, ns.ravel()).mean()), "mrr": float((1 / rk).mean()),
            "hits1": float((rk <= 1).mean())}


def run_a5_a11(ctx):
    rows = []
    for item, name, labels in (("A5", "huri", (("auroc", "auroc"), ("hits20", "hits20"))),
                               ("A6", "twosides", (("auroc", "auroc"), ("hits50", "hits50"))),
                               ("A7", "disgenet", (("hits20", "hits20"), ("auroc", "auroc"))),
                               ("A8", "mirtar", (("hits20", "hits20"), ("auroc", "auroc")))):
        rows += _guard(ctx, item, lambda item=item, name=name, labels=labels:
                       run_uni_bi(ctx, item, name, "default", labels))
    rows += _guard(ctx, "A9", lambda: run_drugbank(ctx, "A9", "default", (("auroc", "auroc"), ("mrr", "mrr")))[0])
    # A10: the CONF-BIPFIX lock cast its float64 scores to float32 before the metrics (fix_bip_lock.py `B1`)
    for item, name in (("A10", "disgenet"), ("A10b", "mirtar")):
        rows += _guard(ctx, item, lambda item=item, name=name: run_uni_bi(
            ctx, item, name, "bipartite-auroc", (("auroc", "auroc"), ("hits20", "hits20")), cast32=True))
    for item, name in (("A11", "disgenet"), ("A11b", "mirtar")):
        rows += _guard(ctx, item, lambda item=item, name=name: run_uni_bi(
            ctx, item, name, "bipartite-topk", (("hits20", "hits20"), ("auroc", "auroc")), time_it=False))
    return rows


# ------------------------------------------------------------------------------------------------ biokg
def _biokg(ctx):
    if "biokg" not in ctx.cache:
        split, ds = datasets.load_ogb("biokg", ctx.data)
        tr = split["train"]
        h, t, r = (np.asarray(tr[k]) for k in ("head", "tail", "relation"))
        hty, tty = np.asarray(tr["head_type"]), np.asarray(tr["tail_type"])
        nrel = int(r.max()) + 1
        meta = {}
        for rr in range(nrel):
            m = r == rr
            meta[rr] = dict(n=int(m.sum()), ht=str(hty[m][0]), tt=str(tty[m][0]))
        counts = {k: int(v) for k, v in ds[0]["num_nodes_dict"].items()}
        ctx.cache["biokg"] = (split, meta, counts, np.c_[h, t, r])
    return ctx.cache["biokg"]


def _ogb_mrr(ev, pos, neg):
    """The official Evaluator, called with float32 torch tensors as the lock did (t39u official_biokg.py); ogb 1.3.6's
    numpy branch calls .sum(dim=) and fails on numpy arrays."""
    import torch

    f32 = np.float32
    return ev.eval({"y_pred_pos": torch.from_numpy(np.ascontiguousarray(pos, dtype=f32)),
                    "y_pred_neg": torch.from_numpy(np.ascontiguousarray(neg, dtype=f32))})


def _biokg_eval(ctx, relations, presets, aa=("AA",), part="test"):
    """Official protocol: tail-batch (tail_neg, A_r) and head-batch (head_neg, A_rᵀ) as separate queries; graph = train."""
    split, meta, counts, E = _biokg(ctx)
    test = split[part]
    ev = datasets.ogb_evaluator("biokg")
    keep = np.isin(E[:, 2], relations)
    G = Graph.from_edges(E[keep], counts, kind="typed", relations={r: (meta[r]["ht"], meta[r]["tt"]) for r in relations})
    out = {name: {"mrr": [], "h1": [], "h3": [], "h10": []} for name in list(presets) + list(aa)}
    n_sym = {}
    rel_arr = np.asarray(test["relation"])
    for name, preset_kw in presets.items():
        start = time.perf_counter()
        lp = LinkPredictor(G, **preset_kw).build_all_channels()  # build s = tail + head channels
        build = time.perf_counter() - start
        n_sym[name] = sum(lp._channel(r).sym for r in relations)
        for r in relations:
            m = rel_arr == r
            if not m.any():
                continue
            for direction, q, c, negs in (("tail", "head", "tail", "tail_neg"), ("head", "tail", "head", "head_neg")):
                qh = np.asarray(test[q])[m]
                pos_c = np.asarray(test[c])[m]
                neg_c = np.asarray(test[negs])[m]
                pairs_pos = np.c_[qh, pos_c, np.full(len(qh), r)] if direction == "tail" else \
                    np.c_[pos_c, qh, np.full(len(qh), r)]
                ps = lp.score(pairs_pos, direction=direction)
                rep = np.repeat(qh, neg_c.shape[1])
                cand = neg_c.ravel()
                pairs_neg = np.c_[rep, cand, np.full(len(rep), r)] if direction == "tail" else \
                    np.c_[cand, rep, np.full(len(rep), r)]
                ns = lp.score(pairs_neg, direction=direction).reshape(neg_c.shape)
                res = _ogb_mrr(ev, ps, ns)
                for key, k2 in (("mrr", "mrr_list"), ("h1", "hits@1_list"), ("h3", "hits@3_list"),
                                ("h10", "hits@10_list")):
                    out[name][key].append(res[k2].numpy())
        ctx.log(f"  biokg {name}: {len(relations)} relations, index build {build:.0f} s")
        if name == next(iter(presets)) and part == "test":
            ctx.measure(f"ogbl-biokg {name} ({len(relations)} relations)", lp, build, relation=relations[0])
        del lp
    for name in aa:
        for r in relations:
            m = rel_arr == r
            if not m.any():
                continue
            for direction, q, c, negs in (("tail", "head", "tail", "tail_neg"), ("head", "tail", "head", "head_neg")):
                qh = np.asarray(test[q])[m]
                pos_c = np.asarray(test[c])[m]
                neg_c = np.asarray(test[negs])[m]
                ps = baselines.score_pairs(G, name, np.c_[qh, pos_c] if direction == "tail" else np.c_[pos_c, qh],
                                           relation=r, direction=direction)
                rep = np.repeat(qh, neg_c.shape[1])
                P = np.c_[rep, neg_c.ravel()] if direction == "tail" else np.c_[neg_c.ravel(), rep]
                ns = baselines.score_pairs(G, name, P, relation=r, direction=direction).reshape(neg_c.shape)
                res = _ogb_mrr(ev, ps, ns)
                for key, k2 in (("mrr", "mrr_list"), ("h1", "hits@1_list"), ("h3", "hits@3_list"),
                                ("h10", "hits@10_list")):
                    out[name][key].append(res[k2].numpy())
    summary = {name: {k: float(np.concatenate(v).mean()) for k, v in d.items()} for name, d in out.items()}
    for name in summary:
        summary[name]["queries"] = int(sum(len(x) for x in out[name]["mrr"]))
    return summary, n_sym


def run_biokg_slice(ctx):
    split, meta, counts, E = _biokg(ctx)
    rels = [r for r in sorted(meta) if meta[r]["ht"] != "function" and meta[r]["tt"] != "function" and meta[r]["n"] >= 500]
    presets = {"typed-kg": dict(preset="typed-kg"), "no-sym": dict(preset="typed-kg", sym="no")}
    s, n_sym = _biokg_eval(ctx, rels, presets, aa=("AA",))
    ds = f"ogbl-biokg slice ({len(rels)} rels), official negatives + Evaluator"
    return [ctx.row("A12", "MRR", ds, s["typed-kg"]["mrr"], note=f"{s['typed-kg']['queries']} queries"),
            ctx.row("A12", "MRR no-sym", ds, s["no-sym"]["mrr"]),
            ctx.row("A12", "symmetric relations", ds, n_sym["typed-kg"]),
            ctx.row("A13", "AA MRR", ds, s["AA"]["mrr"])]


def run_biokg_full(ctx):
    split, meta, counts, E = _biokg(ctx)
    rels = sorted(meta)
    s, n_sym = _biokg_eval(ctx, rels, {"typed-kg": dict(preset="typed-kg"), "no-sym": dict(preset="typed-kg", sym="no")},
                           aa=("AA", "RA", "CN"))
    ds = f"ogbl-biokg FULL ({len(rels)} rels), official negatives + Evaluator"
    rows = [ctx.row("A14", "MRR", ds, s["typed-kg"]["mrr"]),
            ctx.row("A14", "hits@1", ds, s["typed-kg"]["h1"]), ctx.row("A14", "hits@3", ds, s["typed-kg"]["h3"]),
            ctx.row("A14", "hits@10", ds, s["typed-kg"]["h10"]), ctx.row("A14", "MRR no-sym", ds, s["no-sym"]["mrr"]),
            ctx.row("A14", "queries", ds, s["typed-kg"]["queries"]),
            ctx.row("A14", "symmetric relations", ds, n_sym["typed-kg"])]
    rows += [ctx.row("A15", f"{b} MRR", ds, s[b]["mrr"]) for b in ("AA", "RA", "CN")]
    return rows


def run_biokg_valid(ctx):
    _, meta, _, _ = _biokg(ctx)
    summary, _ = _biokg_eval(ctx, sorted(meta), {"typed-kg": dict(preset="typed-kg")}, aa=(), part="valid")
    return [ctx.row("A14", "MRR valid", "ogbl-biokg full validation, graph=train, official Evaluator",
                    summary["typed-kg"]["mrr"])]


# ------------------------------------------------------------------------------------------------ A16 STAB
STAB_PRIMARY = {"huri": "auroc", "twosides": "auroc", "disgenet": "hits20", "mirtar": "hits20", "drugbank": "auroc"}


def run_stab(ctx):
    rows = []
    for graph, metric in STAB_PRIMARY.items():
        per = {"DEFAULT": [], "AA": []}
        try:
            for s in range(6):
                if graph == "drugbank":
                    D = _tdc(ctx, "drugbank")
                    g, test, rels = datasets.graph_split(D, "test", s)
                    G = datasets.to_graph(D, g, rels)
                    _, _, TE = datasets.split(D["E"], s)
                    triples = datasets.drugbank_negatives(D, TE, rels, D["seed"] + 1000 * s)
                    per["DEFAULT"].append(_multiplex_metrics(LinkPredictor(G, "default"), triples)[metric])
                    per["AA"].append(_multiplex_metrics("AA", triples, graph=G)[metric])
                else:
                    D = _tdc(ctx, graph)
                    g, p, _ = datasets.graph_split(D, "test", s)
                    G = datasets.to_graph(D, g)
                    neg = _negatives(ctx, D, 5 * len(p), D["seed"] + 1000 * s)
                    for method in per:
                        scorer = LinkPredictor(G, "default") if method == "DEFAULT" else method
                        per[method].append(metric_values(*eval_pairs(scorer, G, p, neg), 20)[metric])
                ctx.log(f"  STAB {graph} seed {s}: DEFAULT {per['DEFAULT'][-1]:.6f} AA {per['AA'][-1]:.6f}")
        except Exception as error:
            rows += [r for r in ctx.not_run("A16", f"{type(error).__name__}: {error}") if r.metric.startswith(graph)]
            continue
        for method, values in per.items():
            for s, v in enumerate(values):
                rows.append(ctx.row("A16", f"{graph} {method} {metric} s{s}", f"{graph} resplit seed {s}", v,
                                    scope="headline" if s else "headline (s=0 == lock)"))
            arr = np.array(values[1:])
            rows.append(ctx.row("A16", f"{graph} {method} {metric} mean s1-5", graph, arr.mean()))
            rows.append(ctx.row("A16", f"{graph} {method} {metric} sd s1-5", graph, arr.std(ddof=1)))
    return rows


# ------------------------------------------------------------------------------------------------ A17
def run_legacy_presets(ctx):
    rows = []
    for preset, name, labels, kw in (
            ("legacy-huri", "huri", (("legacy-huri AUROC", "auroc"),), {}),
            ("legacy-twosides", "twosides", (("legacy-twosides AUROC", "auroc"), ("legacy-twosides H@50", "hits50")), {}),
            ("legacy-disgenet", "disgenet", (("legacy-disgenet H@20", "hits20"), ("legacy-disgenet AUROC", "auroc")), {}),
            ("legacy-mirtar", "mirtar", (("legacy-mirtar H@20", "hits20"),), {}),
            ("legacy-mirtar", "mirtar", (("legacy-mirtar H@20 eps-free", "hits20"),),
             {"overrides": {"dtype": "float64", "eps": 0}, "cast32": True})):
        rows += _guard(ctx, "A17", lambda preset=preset, name=name, labels=labels, kw=kw: run_uni_bi(
            ctx, "A17", name, preset, labels, legacy=True, time_it=False, **kw))
    try:
        r1, _ = run_drugbank(ctx, "A17", "legacy-drugbank", (("legacy-drugbank AUROC", "auroc"),), time_it=False)
        r2, _ = run_drugbank(ctx, "A17", "legacy-drugbank", (("legacy-drugbank MRR (t33u rank rule)", "mrr"),),
                             rank_rule="ge", time_it=False)
        rows += r1 + r2
    except Exception as error:
        rows += [Row("A17", "DrugBank", "legacy-drugbank", None, None, None, "NOT RUN", f"{type(error).__name__}: {error}")]
    for r in rows:
        r.scope = "legacy-preset"
    return rows


def run_biokg_legacy(ctx):
    _, meta, _, _ = _biokg(ctx)
    rels = [r for r in sorted(meta) if "function" not in (meta[r]["ht"], meta[r]["tt"]) and meta[r]["n"] >= 500]
    summary, _ = _biokg_eval(ctx, rels, {"legacy-biokg": dict(preset="legacy-biokg")}, aa=())
    return [ctx.row("A17", "legacy-biokg slice MRR", "ogbl-biokg slice", summary["legacy-biokg"]["mrr"],
                    scope="legacy-preset")]


# ------------------------------------------------------------------------------------------------ B-series (TDC)
def _tdc_seed_predictions(group, task, method, feats, train_val, test_feats, seeds):
    """Live predictions of PropertyPredictor(method) on each seed's TDC default train split."""
    from amethyst.property import PropertyPredictor

    lookup = {}
    for i, smi in enumerate(train_val.Drug.tolist()):
        lookup.setdefault(smi, i)
    P = []
    for seed in seeds:
        train, _ = group.get_train_valid_split(benchmark=task, split_type="default", seed=seed)
        idx = np.array([lookup[smi] for smi in train.Drug.tolist()])
        pp = PropertyPredictor("amethyst-admet", task=task, method=method)
        pp.fit_features({k: v[idx] for k, v in feats.items()}, train.Y.to_numpy(dtype=np.float32))
        P.append(pp.predict_features(test_feats).astype(np.float64))
    return np.array(P)


TDC_THREADS = 2  # the CONF-TDC2/3 locks ran with torch threads 2 and OMP/OPENBLAS/MKL_NUM_THREADS=2


def numeric_environment():
    """Thread counts, BLAS builds and CPU kernel family: what decides the float32 reduction order."""
    import os
    import platform

    import threadpoolctl
    import torch

    return {
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "env": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                        "NUMEXPR_NUM_THREADS", "MKL_CBWR", "ATEN_CPU_CAPABILITY")},
        "threadpool_info": [{k: v for k, v in pool.items() if k != "filepath"}
                            for pool in threadpoolctl.threadpool_info()],
    }


def run_tdc(ctx):
    """The TDC stage at the thread count of the locks (2). Set the *_NUM_THREADS variables to 2 as well."""
    import threadpoolctl
    import torch

    before = torch.get_num_threads()
    with threadpoolctl.threadpool_limits(TDC_THREADS):
        torch.set_num_threads(TDC_THREADS)
        try:
            ctx.runtime["tdc"] = numeric_environment()
            return _run_tdc(ctx)
        finally:
            torch.set_num_threads(before)


def _run_tdc(ctx):
    """B1-B7 through PropertyPredictor. Per-seed values are compared with the 6-dp locked lists (|diff| <= 2e-6)."""
    from scipy.stats import ttest_ind_from_stats
    from tdc.benchmark_group import admet_group

    from amethyst.evaluation import holm
    from amethyst.property import CONF_TDC3_CANDIDATES, featurize
    from amethyst.tasks.tdc import score
    from amethyst.tasks.tdc_recipes import RECIPES

    tdc3 = CONF_TDC3_CANDIDATES
    changed = list(tdc3)
    if not (ctx.data / "tdc" / "admet_group").is_dir():
        raise FileNotFoundError(f"{ctx.data / 'tdc' / 'admet_group'} (unpacked TDC ADMET benchmark group)")
    group = admet_group(path=str(ctx.data / "tdc"))
    rows, per_task, preds = [], {}, {}
    for task, (metric, locked, (_, _, old_mean, old_sd)) in RECIPES.items():
        start = time.perf_counter()
        bench = group.get(task)
        tv, te = bench["train_val"], bench["test"]
        feats = featurize(tv.Drug.tolist(), "TINYbig")      # superset of every block any method reads
        test_feats = featurize(te.Drug.tolist(), "TINYbig")
        y = te.Y.to_numpy(dtype=np.float32)
        seeds = range(1, 11) if task == "herg" else range(1, 6)
        P = _tdc_seed_predictions(group, task, locked, feats, tv, test_feats, seeds)
        scores = [score(metric, y, p) for p in P]
        preds[task, "old"] = (P[:5], y, metric)
        per_task[task] = (metric, scores[:5], old_mean, old_sd)
        for s, v in enumerate(scores[:5], 1):
            rows.append(ctx.row("B-TDC2", f"{task} s{s}", f"TDC {task} scaffold test, {locked}", v,
                                scope="per-seed"))
        rows.append(ctx.row("B-TDC2", f"{task} {locked} mean s1-5", f"TDC {task} scaffold test", np.mean(scores[:5])))
        ds = f"TDC {task} scaffold test, seeds 1-5"
        if task == "herg":
            rows += [ctx.row("B1", "hERG TINY4 AUROC mean s1-5", ds, np.mean(scores[:5])),
                     ctx.row("B1", "hERG TINY4 AUROC sd s1-5", ds, np.std(scores[:5], ddof=1)),
                     ctx.row("B1", "hERG TINY4 AUROC mean s1-10", "TDC herg scaffold test, seeds 1-10", np.mean(scores)),
                     ctx.row("B1", "hERG TINY4 AUROC sd s1-10", "TDC herg scaffold test, seeds 1-10",
                             np.std(scores, ddof=1))]
        if task == "ames":
            rows += [ctx.row("B2", "AMES ENS_rev4fp_q8 AUROC mean s1-5", ds, np.mean(scores)),
                     ctx.row("B2", "AMES sd s1-5", ds, np.std(scores, ddof=1))]
        if task == "dili":
            rows += [ctx.row("B3", "DILI MULTI_avg4_q8 AUROC mean s1-5", ds, np.mean(scores)),
                     ctx.row("B3", "DILI sd s1-5", ds, np.std(scores, ddof=1))]
        if task == "ld50_zhu":
            A = _tdc_seed_predictions(group, task, "ANA_q8", feats, tv, test_feats, seeds)
            ana = [score(metric, y, p) for p in A]
            # LD50 SD is a POPULATION SD (ddof=0): the original CONF-TDC script tdc_ana.py (line 56)
            # uses np.std with its default ddof=0. Every other SD in the spec is ddof=1.
            rows += [ctx.row("B4", "LD50 ANA_q8 MAE mean s1-5", ds, np.mean(ana)),
                     ctx.row("B4", "LD50 ANA_q8 MAE sd s1-5 (ddof=0)", ds, np.std(ana, ddof=0)),
                     ctx.row("B4", "LD50 TINY4 MAE mean s1-5 (worse than ANA)", ds, np.mean(scores))]
            better = np.mean(ana) < np.mean(scores)
            rows.append(Row("B4", ds, "ANA_q8 beats TINY4 on LD50 (MAE lower)", None, None, None,
                            "EXACT" if better else "FAIL", f"ANA {np.mean(ana):.6f} < TINY4 {np.mean(scores):.6f}"))
        candidate = "TINY4" if locked == "TINY4_ana_lwr_mapl_desc" else locked
        candidate_scores = scores[:5]
        if task in changed:
            candidate = tdc3[task]
            Pn = _tdc_seed_predictions(group, task, candidate, feats, tv, test_feats, range(1, 6))
            preds[task, "new"] = (Pn, y, metric)
            candidate_scores = [score(metric, y, p) for p in Pn]
            if task in ("caco2_wang", "lipophilicity_astrazeneca", "solubility_aqsoldb"):
                for s, v in enumerate(candidate_scores, 1):
                    rows.append(ctx.row("B5", f"{task} {candidate} s{s}", ds, v, scope="per-seed"))
                rows.append(ctx.row("B5", f"{task} {candidate} MAE mean s1-5", ds, np.mean(candidate_scores)))
        for s, v in enumerate(candidate_scores, 1):
            rows.append(ctx.row("B-TDC3", f"{task} {candidate} s{s}", ds, v, scope="per-seed"))
        ctx.log(f"  TDC {task}: {locked} {np.mean(scores[:5]):.6f} ({time.perf_counter() - start:.0f} s)")
    # B6: CONF-TDC2 SELECT vs the archived CONF-TDC numbers (Welch one-sided, Holm), as tasks/tdc.py historical_counts
    deltas, pvals = {}, {}
    for task, (metric, sc, old_mean, old_sd) in per_task.items():
        d = -1 if metric == "mae" else 1
        deltas[task] = d * (float(np.mean(sc)) - old_mean)
        pvals[task] = float(ttest_ind_from_stats(d * np.mean(sc), np.std(sc, ddof=1), 5, d * old_mean, old_sd, 5,
                                                 equal_var=False, alternative="greater").pvalue)
    rows += [ctx.row("B6", "mean-better tasks (of 22)", "CONF-TDC2 vs CONF-TDC", sum(v > 0 for v in deltas.values())),
             ctx.row("B6", "Holm-significant wins (of 22)", "CONF-TDC2 vs CONF-TDC", len(holm(pvals)))]
    rows += _tdc3_holm(ctx, preds, changed, tdc3, score)
    # per-seed test predictions for tools/gate_tdc.py (derived data, not committed)
    np.savez_compressed(ctx.data / "tdc" / "acceptance_predictions.npz",
                        **{f"{task}|{which}": value[0] for (task, which), value in preds.items()})
    return rows


def _tdc3_holm(ctx, preds, changed, tdc3, score):
    """B7: t28u tdc_lock_analyze.py: seed-averaged metric, paired bootstrap over test molecules (rng 2028, 1000x,
    tasks in jsonl order), p1 = P(boot improvement <= 0), Holm step-down across the changed tasks."""
    rng = np.random.default_rng(2028)
    res = []
    for task in changed:
        Pn, y, metric = preds[task, "new"]
        Po = preds[task, "old"][0]
        hib = metric in ("auroc", "auprc", "spearman")
        n = len(y)

        def seedavg(P, idx, y=y, metric=metric):
            return float(np.mean([score(metric, y[idx], P[s][idx]) for s in range(P.shape[0])]))
        full = np.arange(n)
        diff_obs = (seedavg(Pn, full) - seedavg(Po, full)) * (1 if hib else -1)
        bs = np.empty(1000)
        for b in range(1000):
            idx = rng.integers(0, n, n)
            bs[b] = (seedavg(Pn, idx) - seedavg(Po, idx)) * (1 if hib else -1)
        res.append(dict(task=task, impr=diff_obs, p1=float((bs <= 0).mean())))
    ordered = sorted(res, key=lambda r: r["p1"])
    failed = False
    for i, r in enumerate(ordered):
        r["holm"] = (not failed) and r["p1"] < 0.05 / (len(ordered) - i) and r["impr"] > 0
        failed = failed or not r["holm"]
    wins = [r["task"] for r in res if r["holm"]]
    ds = "CONF-TDC3 vs CONF-TDC2, paired bootstrap 1000x seed 2028, Holm"
    rows = [ctx.row("B7", "changed tasks", ds, len(res)),
            ctx.row("B7", "Holm-significant wins", ds, len(wins), note="wins: " + ", ".join(wins))]
    rows += [ctx.row("B7", f"{r['task']} {tdc3[r['task']]} p1", ds, r["p1"], scope="per-task") for r in res]
    return rows


# ------------------------------------------------------------------------------------------------ §3 incremental
def _dense_scores(lp, relation=None):
    """score(h, t) for ALL pairs of one channel as a dense matrix (F, or F + Fᵀ when symmetrised)."""
    from amethyst.analogy import pool_rows

    ch = lp._channel(relation)
    n = ch.matrix.shape[0]
    F = np.vstack([pool_rows(ch.index, ch.matrix, np.arange(s, min(n, s + 1024)), lp.config)
                   for s in range(0, n, 1024)])
    return F + F.T if ch.sym else F


def _compare(inc, full, relation=None):
    a, b = inc.index_rows(relation), full.index_rows(relation)
    same_sets = all(np.array_equal(x, y) for x, y in zip(a[:2], b[:2]))
    same_w = np.array_equal(a[2], b[2]) if same_sets else False
    diff = float(np.abs(_dense_scores(inc, relation) - _dense_scores(full, relation)).max())
    return same_sets and same_w, diff


def _relabel_last(edges, nodes, n, cols=(0, 1)):
    """Give `nodes` the ids n-len(nodes) .. n-1 (in order) so add_node can append them back one at a time."""
    perm = np.r_[np.setdiff1d(np.arange(n), nodes), nodes]
    new_id = np.empty(n, np.int64)
    new_id[perm] = np.arange(n)
    out = edges.copy()
    for c in cols:
        out[:, c] = new_id[edges[:, c]]
    return out


def _incremental_case(ctx, label, graph_fn, E, n, kind, side="left", relation=None, preset="default"):
    """§3 protocol: hold out 50 random nodes, build, add them back one at a time; add 500 random new edges (10 calls
    of 50); remove the same edges. Compare each final state with a from-scratch build."""
    import amethyst as am

    rng = np.random.default_rng(0)
    col = 0 if side == "left" else 1
    held = np.sort(rng.choice(n, 50, replace=False))
    E2 = _relabel_last(E, held, n, cols=(0, 1) if kind in ("uni", "multiplex") else (col,))
    first = n - 50
    involved = (E2[:, 0] >= first) | (E2[:, 1] >= first) if kind in ("uni", "multiplex") else E2[:, col] >= first
    lp = am.LinkPredictor(graph_fn(E2[~involved], first), preset)
    times = []
    for u in range(first, n):
        if kind in ("uni", "multiplex"):
            mine = E2[involved & (np.maximum(E2[:, 0], E2[:, 1]) == u)]
        else:
            mine = E2[E2[:, col] == u]
        start = time.perf_counter_ns()
        lp.add_node(u, mine, side=side)
        times.append(time.perf_counter_ns() - start)
    ok1, d1 = _compare(lp, am.LinkPredictor(graph_fn(E2, n), preset), relation)
    # 500 random new edges between existing nodes
    M = lp._channel(relation).matrix
    pairs = np.sort(E2[:, :2], 1) if kind in ("uni", "multiplex") else E2[:, :2]
    seen, new = set(map(tuple, pairs.tolist())), []
    while len(new) < 500:
        i, j = int(rng.integers(0, M.shape[0])), int(rng.integers(0, M.shape[1]))
        key = (min(i, j), max(i, j)) if kind in ("uni", "multiplex") else (i, j)
        if (kind == "bi" or i != j) and key not in seen:
            seen.add(key)
            new.append(key)
    new = np.array(new)
    if kind == "multiplex":
        new = np.c_[new, np.full(len(new), relation)]
    for s in range(0, 500, 50):
        lp.add_edges(new[s:s + 50])
    ok2, d2 = _compare(lp, am.LinkPredictor(graph_fn(np.r_[E2, new], n), preset), relation)
    for s in range(0, 500, 50):
        lp.remove_edges(new[s:s + 50])
    ok3, d3 = _compare(lp, am.LinkPredictor(graph_fn(E2, n), preset), relation)
    t = np.array(times) / 1e6
    note = (f"add_node median {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms; "
            f"index rows identical: add_node {ok1}, add_edges {ok2}, remove_edges {ok3}")
    tol = 1e-12 if lp.config.pool_dtype == np.float64 else 1e-6
    rows = []
    for what, ok, d in (("add_node x50", ok1, d1), ("add_edges 500", ok2, d2), ("remove_edges 500", ok3, d3)):
        r = Row("§3", label, f"max abs score diff vs rebuild, {what}", 0.0, d, tol,
                note=note if what.startswith("add_node") else f"index rows identical: {ok}", scope="incremental")
        judge(r)
        if not ok:
            r.verdict = "FAIL"
        rows.append(r)
    ctx.log(f"  §3 {label}: {[round(x, 12) for x in (d1, d2, d3)]} {note}")
    return rows


def run_incremental(ctx):
    import amethyst as am

    rows = []
    D = _tdc(ctx, "huri")
    g, _, _ = datasets.graph_split(D, "test", 0)
    rows += _incremental_case(ctx, "HuRI (uni, default)", lambda E, n: am.Graph.from_edges(E, n), g, D["N"], "uni")
    D = _tdc(ctx, "mirtar")
    g, _, _ = datasets.graph_split(D, "test", 0)
    for side in ("left", "right"):
        nl = D["NG"] if side == "left" else D["ND"]

        def bi(E, n, side=side):
            return am.Graph.from_edges(E, n if side == "left" else D["NG"], kind="bi",
                                       num_right=D["ND"] if side == "left" else n)
        rows += _incremental_case(ctx, f"miRTarBase (bi, default, {side} nodes)", bi, g, nl, "bi", side=side)
    D = _tdc(ctx, "drugbank")
    g, _, rels = datasets.graph_split(D, "test", 0)
    r = max(rels, key=lambda x: int((g[:, 2] == x).sum()))
    Er = g[g[:, 2] == r]
    rows += _incremental_case(ctx, f"DrugBank relation {r} (multiplex, default)",
                              lambda E, n: am.Graph.from_edges(E, n, kind="multiplex", relations=[r]), Er, D["N"],
                              "multiplex", relation=r)
    return rows


# ------------------------------------------------------------------------------------------------ D-series
def run_d1(ctx):
    from amethyst.tasks import collab

    archive = next((p for p in (ctx.data / "collab.zip", ctx.data / "ogbl-collab.zip") if p.is_file()), None)
    if archive is None:
        return ctx.not_run("D1", f"missing the official collab.zip or ogbl-collab.zip under {ctx.data}")
    res = collab.evaluate(archive)
    full, sample = res["full_validation"], res["matched_validation_subsample"]
    aa, jac, ana = full["aa"]["hits_at_50"], full["jaccard"]["hits_at_50"], sample["ana_jaccard"]["hits_at_50"]
    ana_full = collab.full_validation_analogy(archive)
    rows = [ctx.row("D1", "AA val Hits@50", "ogbl-collab valid (full)", aa),
            ctx.row("D1", "Jaccard val Hits@50", "ogbl-collab valid (full)", jac),
            ctx.row("D1", "ANA val Hits@50 (approx)", "ogbl-collab valid (matched 1200/8000 subsample)", ana,
                    scope="strict, not the D1 pass criterion")]
    # Pass criterion (decided before the run): the locked ordering on the FULL validation split. The 4-dp subsample row
    # above is still judged and counted in the strict column.
    full_ana = ana_full["hits_at_50"]
    order = aa > full_ana > jac
    rows.append(Row("D1", "ogbl-collab valid (full)", "ANA val Hits@50 (full split)", None, full_ana, None,
                    "INFO", f"{ana_full['positives']} positives, {ana_full['negatives']} negatives, "
                    f"{ana_full['index_rows']} index rows", scope="informational"))
    rows.append(Row("D1", "ogbl-collab valid (full)", "ordering AA > ANA > Jaccard", None, None, None,
                    "EXACT" if order else "FAIL",
                    f"full split: AA {aa:.4f} > ANA {full_ana:.4f} > Jaccard {jac:.4f}: {order}; "
                    f"matched subsample ANA {ana:.4f}: {aa > ana > jac}"))
    return rows


def run_d3(ctx):
    rows = run_uni_bi(ctx, "D3", "mirtar", "legacy-mirtar", (("legacy-mirtar eps-free H@20", "hits20"),),
                      overrides={"dtype": "float64", "eps": 0}, cast32=True, time_it=False)
    return rows


def run_d2(ctx):
    from amethyst.tasks import collab

    archive = next((p for p in (ctx.data / "collab.zip", ctx.data / "ogbl-collab.zip") if p.is_file()), None)
    if archive is None:
        return ctx.not_run("D2", f"missing the official collab.zip or ogbl-collab.zip under {ctx.data}")
    matrix, pos, neg = collab.read_graph(archive, split="test")
    row, col = matrix.nonzero()
    graph = Graph.from_edges(np.c_[row, col], matrix.shape[0])
    compiler = LinkPredictor(graph, "default", k=None, self_in_knn=True, dtype="float64", eps=0)
    preds = compiler.score(np.concatenate((pos, neg)))
    c2 = hits_vec(preds[:len(pos)], preds[len(pos):], 50)
    del compiler

    degree = np.diff(matrix.indptr).astype(np.float32)
    weights = np.where(degree > 1, 1 / np.log(np.maximum(degree, 2)), 0)
    weighted = matrix.multiply(weights[None, :]).tocsr()
    aa = hits_vec(collab.pairwise(matrix, weighted, pos), collab.pairwise(matrix, weighted, neg), 50)
    diff, (_, high), _ = paired_bootstrap(c2, aa)
    ds = "ogbl-collab test, train+valid, official negatives, paired positive bootstrap"
    rows = [
        ctx.row("D2", "C2 test Hits@50", ds, c2.mean()),
        ctx.row("D2", "AA test Hits@50", ds, aa.mean()),
        ctx.row("D2", "C2 minus AA", ds, diff),
        ctx.row("D2", "CI upper", ds, high),
    ]
    if high >= 0:
        rows[-1].verdict = "FAIL"
    return rows


def run_d4(ctx):
    data = _tdc(ctx, "disgenet")
    train, positives, _ = datasets.graph_split(data, "test", 0)
    graph = datasets.to_graph(data, train)
    known = sp.csr_matrix(
        (np.ones(len(data["E"]), dtype=bool), data["E"].T), shape=(data["NG"], data["ND"]),
    )
    scores = _dense_scores(LinkPredictor(graph, "legacy-disgenet"))
    aa = baselines.score_matrix(graph, "AA")
    cn = baselines.score_matrix(graph, "CN")
    matrix = graph.matrix()
    rng = np.random.default_rng(3037)
    diffs = {name: [] for name in ("RAND", "DEG", "STRUCT")}
    for queries, answers, mask, degree, f, a, c in (
        (*positives.T, known, np.asarray(matrix.sum(axis=0)).ravel(), scores, aa, cn),
        (*positives[:, ::-1].T, known.T.tocsr(), np.asarray(matrix.sum(axis=1)).ravel(), scores.T, aa.T, cn.T),
    ):
        bounds = np.unique(np.quantile(degree, np.linspace(0, 1, 11)))
        bins = np.digitize(degree, bounds[1:-1])
        for query, answer in zip(queries, answers):
            available = np.ones(len(degree), dtype=bool)
            lo, hi = mask.indptr[query:query + 2]
            available[mask.indices[lo:hi]] = False
            for name, candidates, minimum in (
                ("RAND", np.flatnonzero(available), 50),
                ("DEG", np.flatnonzero(available & (bins == bins[answer])), 10),
                ("STRUCT", np.flatnonzero(available & (c[query] > 0)), 10),
            ):
                if len(candidates) < minimum:
                    continue
                sampled = rng.choice(candidates, min(50, len(candidates)), replace=False)
                rank_f = rank_ties(f[query, [answer]], f[query, sampled][None, :])[0]
                rank_aa = rank_ties(a[query, [answer]], a[query, sampled][None, :])[0]
                diffs[name].append(1 / rank_f - 1 / rank_aa)
    rows = []
    ds = "DisGeNET test, both query directions"
    for name, values in diffs.items():
        got = float(np.mean(values))
        strict = ctx.row("D4", f"{name} tuned minus AA MRR", ds, got, note=f"{len(values)} filtered queries",
                         scope="strict, not the D4 pass criterion")
        # Pass criterion (decided before the run): the sign is negative (AA beats the tuned analogy) and the value
        # matches the lock to 4 decimal places.
        ok = got < 0 and round(got, 4) == round(strict.expected, 4)
        rows += [strict, Row("D4", ds, f"{name} tuned minus AA MRR: sign negative and 4-dp match", strict.expected,
                             got, None, "EXACT" if ok else "FAIL", source=strict.source,
                             note=f"got {got:.4f} vs locked {strict.expected:.4f}, sign {'negative' if got < 0 else 'not negative'}")]
    return rows


def run_d5(ctx):
    split, n, G = _ddi(ctx)
    if "ddi_scores_amethyst-ddi" not in ctx.cache:
        ctx.cache["ddi_scores_amethyst-ddi"] = (LinkPredictor(G, "amethyst-ddi").score(split["test"]),
                                                LinkPredictor(G, "amethyst-ddi").score(split["test_neg"]))
    lp = LinkPredictor(G, "legacy-ddi-jac8k20")
    pa, na = ctx.cache["ddi_scores_amethyst-ddi"]
    pb, nb = lp.score(split["test"]), lp.score(split["test_neg"])
    rng = np.random.default_rng(2)  # t39u ddi_boot.py: paired joint pos+neg bootstrap, 300 reps, seed 2
    diffs = []
    for _ in range(300):
        ip = rng.integers(0, len(pa), len(pa))
        i_n = rng.integers(0, len(na), len(na))
        diffs.append((pa[ip] > np.sort(na[i_n])[-20]).mean() - (pb[ip] > np.sort(nb[i_n])[-20]).mean())
    ds = "ogbl-ddi test, amethyst-ddi − legacy-ddi-jac8k20, joint bootstrap 300x seed 2"
    return [ctx.row("D5", "joint-bootstrap diff", ds, float(np.mean(diffs))),
            ctx.row("D5", "CI low", ds, float(np.quantile(diffs, .025))),
            ctx.row("D5", "CI high", ds, float(np.quantile(diffs, .975)))]


# ------------------------------------------------------------------------------------------------ C-series
SIGNAL_SLICES = (("C1", "kir3", "FULL"), ("C2", "kir3", "HOLD"), ("C3", "kir4", "FULL"), ("C4", "kir4", "HOLD"))


def _pass_tol(row):
    """A Signal row inside its ±0.005 tolerance is PASS_TOL, not EXACT."""
    if row.verdict == "EXACT":
        row.verdict = "PASS_TOL"
    return row


def run_signal(ctx):
    folder = ctx.data / "faers" / "asof"
    inputs = {table: (folder / f"asof_{table}_X.npy", folder / f"{table}_meta.npz")
              for table in ("kir2_train", "kir3_test", "kir4_test")}
    missing = [p.name for paths in inputs.values() for p in paths if not p.is_file()]
    if missing:
        reason = f"as-of FAERS feature build unavailable in {folder} (missing {', '.join(missing)})"
        return [row for item, win, subset in SIGNAL_SLICES
                for row in ctx.not_run(item, reason, f"{win} {subset}")]

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from amethyst.ap_bootstrap import ap_bootstrap
    from amethyst.signal import SignalModel

    x_path, meta_path = inputs["kir2_train"]
    with np.load(meta_path, allow_pickle=False) as meta:
        y = meta["y"].astype(int)
    X = np.load(x_path, mmap_mode="r")
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X, y)
    gb = SignalModel().fit(X, y)
    rows = []
    for window in ("kir3", "kir4"):
        x_path, meta_path = inputs[f"{window}_test"]
        X = np.load(x_path, mmap_mode="r")
        with np.load(meta_path, allow_pickle=False) as meta:
            y, drugs = meta["y"].astype(int), meta["ing"]
        lp, gp = lr.predict_proba(X)[:, 1].astype(np.float32), gb.predict_proba(X).astype(np.float32)
        for item, win, subset in SIGNAL_SLICES:
            if win != window:
                continue
            mask = drugs % 5 == 0 if subset == "HOLD" else np.ones(len(y), dtype=bool)
            ds = f"FAERS as-of {window} {subset}" + (" (never-inspected drugs)" if subset == "HOLD" else "")
            targets, pred = y[mask], {"GBM": gp[mask], "LR": lp[mask]}
            for name, values in pred.items():
                rows.append(_pass_tol(ctx.row(item, f"{name} AUPRC", ds, average_precision_score(targets, values))))
            boot = ap_bootstrap(targets, drugs[mask], pred, {"delta": ("GBM", "LR")}, reps=200, seed=2031)["delta"]
            low, high = boot["ci"]
            metric = "GBM minus LR 95% CI lower > 0"
            ref = ctx.expected[item][metric]
            rows.append(Row(item, ds, metric, ref["value"], low, source=ref["source"],
                            verdict="PASS_TOL" if low > 0 else "FAIL",
                            note=f"drug-cluster bootstrap mean {boot['mean']:.4f}, 95% CI [{low:.4f}, {high:.4f}]"))
    return rows


# ------------------------------------------------------------------------------------------------ driver
def _guard(ctx, item, fn):
    try:
        return fn()
    except (ImportError, ModuleNotFoundError) as error:
        return ctx.not_run(item, f"missing extra: {error}")
    except FileNotFoundError as error:
        return ctx.not_run(item, f"missing data: {error}")
    except MemoryError as error:
        return ctx.not_run(item, f"out of memory: {error}")
    except Exception as error:  # report, never hide
        ctx.log(traceback.format_exc())
        return ctx.not_run(item, f"error: {type(error).__name__}: {error}")


STAGES = {
    "golden": (("A4", "A4b"), run_golden),
    "ddi": (("A1", "A2", "A3"), run_ddi),
    "graphs": (("A5", "A6", "A7", "A8", "A9", "A10", "A10b", "A11", "A11b"), run_a5_a11),
    "biokg-slice": (("A12", "A13"), run_biokg_slice),
    "biokg-full": (("A14", "A15"), run_biokg_full),
    "biokg-valid": (("A14",), run_biokg_valid),
    "stab": (("A16",), run_stab),
    "incremental": (("§3",), run_incremental),
    "legacy": (("A17",), run_legacy_presets),
    "biokg-legacy": (("A17",), run_biokg_legacy),
    "tdc": (("B-TDC2", "B-TDC3", "B1", "B2", "B3", "B4", "B5", "B6", "B7"), run_tdc),
    "d1": (("D1",), run_d1),
    "d2": (("D2",), run_d2),
    "d3": (("D3",), run_d3),
    "d4": (("D4",), run_d4),
    "d5": (("D5",), run_d5),
    "signal": (("C1", "C2", "C3", "C4"), run_signal),
}
ORDER = list(STAGES)


def run(stages=None, data=None, log=print, timing=True, out_dir=None):
    """Run the stages in spec order. With out_dir, each finished stage is saved as out_dir/<stage>.json for `collect`,
    which reads whatever is there: give each run a new directory (as `verify.replay` does) to keep old results out."""
    ctx = Context(data, log, timing)
    rows = []
    for stage in sorted(stages or ORDER, key=ORDER.index):
        items, fn = STAGES[stage]
        log(f"== stage {stage} ({', '.join(items)})")
        start = time.perf_counter()
        n_eff = len(ctx.efficiency)
        got = _guard(ctx, items[0], lambda fn=fn: fn(ctx))
        present = {(r.id, r.metric) for r in got}
        for item in items:
            got.extend(row for row in ctx.not_run(item, "stage did not produce this metric")
                       if row.metric in _expected_metrics(ctx, stage, item) and (row.id, row.metric) not in present)
        got = [r for r in got if r.id not in ("A14", "A17") or r.metric in _expected_metrics(ctx, stage, r.id)]
        seconds = time.perf_counter() - start
        rows += got
        log(f"   {stage}: {len(got)} rows in {seconds:.0f} s")
        if out_dir:
            save_stage(out_dir, stage, got, ctx.efficiency[n_eff:], seconds, ctx.runtime.get(stage))
    return rows, ctx.efficiency


def save_stage(out_dir, stage, rows, efficiency, seconds, runtime=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": seconds,
               "rows": [asdict(r) for r in rows], "efficiency": efficiency}
    if runtime:
        payload["runtime"] = runtime
    (out_dir / f"{stage}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


def collect(out_dir):
    """All saved stages in spec order; a stage never run gives NOT RUN rows for its items."""
    out_dir = Path(out_dir)
    ctx = None
    rows, efficiency, runs = [], [], []
    for stage in ORDER:
        path = out_dir / f"{stage}.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows += [Row(**r) for r in payload["rows"]
                     if stage != "legacy" or r["metric"] != "legacy-biokg slice MRR"]
            efficiency += payload["efficiency"]
            runs.append((stage, payload["finished"], payload["seconds"]))
        else:
            ctx = ctx or Context(log=lambda *_: None, timing=False)
            for item in STAGES[stage][0]:
                rows += [r for r in ctx.not_run(item, "stage not run")
                         if r.metric in _expected_metrics(ctx, stage, item)] if item in ctx.expected else \
                    [Row(item, "", "-", None, verdict="NOT RUN", note="stage not run")]
    for r in rows:  # diagnoses written after a stage ran still reach its FAIL rows
        text = DIAGNOSES.get((r.id, r.metric))
        if r.verdict == "FAIL" and text and text not in r.note:
            r.note = (r.note + "; " + HISTORICAL + text).lstrip("; ")
    return rows, efficiency, runs


def _expected_metrics(ctx, stage, item):
    names = ctx.expected.get(item, ())
    split_metric = {"A14": ("biokg-valid", "MRR valid"), "A17": ("biokg-legacy", "legacy-biokg slice MRR")}
    if item in split_metric:
        extra_stage, label = split_metric[item]
        return (label,) if stage == extra_stage else [name for name in names if name != label]
    return names


# Amended verdicts (v4 decisions A and C) sit in a separate column. The strict verdict is never changed, and strict
# totals always come first, and only the strict verdict decides an exit code. A FAIL row gets a label only when a cause
# was shown for that row in a recorded run. The label is matched by (id, metric) and a gap limit, so on a new run it says
# what happened before, not what caused this gap:
#   HW_NOISE  float32 reduction order (thread count, CPU kernel) in a TDC computation. Every row must show: a whole
#             number of single ranking-pair flips, or a relative MAE gap <= 1e-4; per-seed Pearson correlation
#             >= 0.9999 with the locked predictions; and no seed mean moving at the published precision (3 decimals, or
#             3 significant figures for MAE). Evidence: docs/verification/diagnostics/V2_tdc_gate.json
#             (tools/gate_tdc.py).
#   REF_ISA   the unmodified locked reference script itself differs from the lock by at least as much as the API does
#             when it runs on another CPU kernel, and the sign and ordering conclusions are unchanged.
# Keys: (id, metric) -> evidence.
# Shared by every row: min correlation over all 175 computations 0.999999994, and the unmodified locked code run on this
# CPU gives the same gap (V2_tdc_gate.json, "locked_code_here").
_FLIP = "{flips}; seed mean {mean} either way; corr >= 0.9999999"
_REL = "relative MAE gap {gap}; seed mean {mean} either way; corr >= 0.9999999"
_HERG = {2: "-0.5 pair flip (1 tie changed)", 3: "-0.5 pair flip (1 tie changed)", 4: "+1.0 pair flip (2 ties changed)",
         5: "+0.5 pair flip (1 tie changed)"}
_MEAN = "follows from its seeds; {mean} either way"
HW_NOISE = {
    **{(item, f"{label} s{s}"): _FLIP.format(flips=flips, mean="0.894") for s, flips in _HERG.items()
       for item, label in (("B-TDC2", "herg"), ("B-TDC3", "herg TINY4"))},
    ("B-TDC2", "herg TINY4_ana_lwr_mapl_desc mean s1-5"): _MEAN.format(mean="0.894"),
    ("B1", "hERG TINY4 AUROC mean s1-5"): _MEAN.format(mean="0.894"),
    ("B1", "hERG TINY4 AUROC sd s1-5"): _MEAN.format(mean="0.009"),
    ("B1", "hERG TINY4 AUROC mean s1-10"): _MEAN.format(mean="0.897") + "; research reproduced 0.8969366716 exactly by "
                                           "changing the thread count (seeds 6-10 have no locked predictions)",
    ("B-TDC2", "bioavailability_ma s4"): _FLIP.format(flips="+1 pair flip (1 test pair reversed)", mean="0.696"),
    ("B-TDC2", "bioavailability_ma TINY4_ana_lwr_mapl_desc mean s1-5"): _MEAN.format(mean="0.696"),
    ("B-TDC2", "clearance_microsome_az s3"): _FLIP.format(flips="1 test pair reversed", mean="0.569"),
    ("B-TDC2", "clearance_microsome_az s4"): _FLIP.format(flips="1 test pair reversed", mean="0.569"),
    ("B-TDC2", "clearance_microsome_az TINY4_ana_lwr_mapl_desc mean s1-5"): _MEAN.format(mean="0.569"),
    ("B-TDC3", "cyp3a4_veith TINY8 s4"): _FLIP.format(flips="2 test pairs reversed", mean="0.844"),
    **{("B-TDC2", f"ppbr_az s{s}"): _REL.format(gap=gap, mean="9.05")
       for s, gap in ((1, "3.7e-7"), (2, "3.8e-6"), (3, "5.0e-7"), (4, "1.4e-6"), (5, "6.4e-7"))},
    ("B-TDC2", "ppbr_az TINY4_ana_lwr_mapl_desc mean s1-5"): _MEAN.format(mean="9.05"),
    **{("B-TDC3", f"ppbr_az TINY8 s{s}"): _REL.format(gap=gap, mean="8.94")
       for s, gap in ((1, "3.0e-7"), (2, "7.4e-6"), (4, "6.8e-7"))},
    **{(item, "solubility_aqsoldb TINY6ap s5"): _REL.format(gap="3.0e-6", mean="1.01") for item in ("B5", "B-TDC3")},
}
# Stays FAIL: clearance_hepatocyte_az s5 (one tie changed, half a flip; decision A accepts half flips for hERG only).
REF_ISA = {
    ("D4", "DEG tuned minus AA MRR"): "the locked hardneg2.py moves by +1.90101e-05 under AVX2 kernels, more than the "
                                      "API's gap; sign and 4-dp value unchanged; flips in T1_D4_after.txt",
    ("D4", "STRUCT tuned minus AA MRR"): "the locked hardneg2.py moves by +2.8473e-06 under AVX2 kernels, more than the "
                                         "API's gap; sign and 4-dp value unchanged; flips in T1_D4_after.txt",
    # Decision C gives A15 RA its own test: is the lock wrong on about as many queries as the API?
    ("A15", "RA MRR"): "recomputing all 325740 queries in float64: the lock misranks 29, the API 36; that MRR is "
                       "0.6831047, 1.3e-07 from the API and 1.0e-06 from the lock; V4_a15_ra.txt",
}
AMENDED = {**{key: ("HW_NOISE", why) for key, why in HW_NOISE.items()},
           **{key: ("REF_ISA", why) for key, why in REF_ISA.items()}}

# The six rows added in the v3 round, so the 460-row v2 basis can still be counted like for like.
ADDED_IN_V3 = {("A1", "score max|delta|"), ("A4", "score max|delta|"), ("D1", "ANA val Hits@50 (full split)"),
               *(("D4", f"{name} tuned minus AA MRR: sign negative and 4-dp match") for name in ("RAND", "DEG", "STRUCT"))}


AMENDED_MAX_DIFF = 5e-4  # above every gap the evidence explains (at most 3.4e-4); a larger one stays FAIL


def amended(row):
    if row.verdict == "FAIL" and (row.id, row.metric) in AMENDED and row.diff is not None and row.diff <= AMENDED_MAX_DIFF:
        return AMENDED[row.id, row.metric][0]
    return row.verdict


def crashed(rows):
    """The reasons of rows that are NOT RUN for anything but missing data or a missing extra: something broke."""
    missing = ("missing ", "as-of FAERS feature build unavailable", "FileNotFoundError", "ModuleNotFoundError", "ImportError")
    reasons = [r.note for r in rows if r.verdict == "NOT RUN" and not r.note.startswith(missing)]
    if any(r.verdict == "NOT RUN" and r.note.startswith(missing) for r in rows):  # the other items of a skipped stage
        reasons = [note for note in reasons if note != "stage did not produce this metric"]
    return sorted(set(reasons))


def distinct(rows):
    """One row per unique numerical (expected, got) pair, plus each row without one by (id, metric, dataset). The first
    row with a pair sets its verdict. Equal pairs can carry different criteria (D4 has a strict value check and a sign
    check on the same numbers), so the result is not a count of separate measurements."""
    seen, out = set(), []
    for r in rows:
        key = (r.id, r.metric, r.dataset) if r.expected is None or r.got is None else (r.expected, r.got)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


STRICT = ("EXACT", "PASS_TOL", "FLOAT_NOISE", "INFO", "FAIL", "NOT RUN")
VERDICTS = STRICT + ("HW_NOISE", "REF_ISA")
UNIQUE_LABEL = "unique numerical pairs and unpaired rows"
COUNT_NOTE = ("A unique numerical pair is one (expected, computed) value pair. The first row with a pair sets its verdict, "
              "even if a later row applies another criterion to the same numbers. Unpaired rows lack an expected or "
              "computed value and count by id, metric and dataset. These are not counts of separate measurements.")


def totals(rows, verdict=lambda r: r.verdict):
    counts = dict.fromkeys(VERDICTS, 0)
    for r in rows:
        counts[verdict(r)] += 1
    return counts


def totals_table(rows):
    """Strict and amended totals side by side, strict first, by unique numerical pair (see `distinct`) and by row."""
    unique, old = distinct(rows), [r for r in rows if (r.id, r.metric) not in ADDED_IN_V3]
    lines = ["| Count | Column | " + " | ".join(VERDICTS) + " |", "|---|---|" + "---:|" * len(VERDICTS)]
    for label, part in ((f"{len(unique)} {UNIQUE_LABEL}", unique), (f"{len(rows)} rows", rows),
                        (f"{len(old)} rows of the v2 basis", old)):
        for column, verdict in (("**Strict**", lambda r: r.verdict), ("Amended", amended)):
            counts = totals(part, verdict)
            cells = ["–" if column != "Amended" and v not in STRICT else str(counts[v]) for v in VERDICTS]
            lines.append(f"| {label} | {column} | " + " | ".join(cells) + " |")
    return [*lines, "", COUNT_NOTE]


def fmt(x, digits=10):
    if x is None:
        return "–"
    if isinstance(x, float) and (x == 0 or 1e-4 <= abs(x) < 1e6):
        return f"{x:.{digits}f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:.0f}"
    return f"{x:.3e}" if isinstance(x, float) else str(x)


AMENDED_NOTE = ("The amended column (HW_NOISE, REF_ISA) repeats a historical diagnosis of the same row in a recorded run. "
                "It is not a proven cause of a gap measured now: the strict FAIL stands and decides the exit code.")

RULES = ("Verdicts: EXACT = |diff| <= tolerance (1e-6 unless the expected value was "
         "stored rounded); PASS_TOL = the Signal rows C1-C4 only, AUPRC within 0.005 or a confidence interval above zero; "
         "FLOAT_NOISE only for ogbl-ddi Hits@K with |diff| <= min(2e-5, 5/n); INFO = no expected value; anything else "
         f"is FAIL. NOT RUN rows give the reason. {AMENDED_NOTE} The D1 subsample and strict D4 rows are not pass criteria but "
         "still count as strict FAILs. "
         "Every `got` value was computed in the stage run listed below through "
         "the public API; nothing is read from a results record.")


def report(rows, efficiency=(), environment=None, title="Acceptance report", runs=()):
    lines = [f"# {title}", "", RULES, ""]
    if environment:
        lines += ["Environment: " + ", ".join(f"{k} {v}" for k, v in environment.items()), ""]
    if runs:
        lines += ["Stage runs: " + "; ".join(f"{stage} {when} ({seconds:.0f} s)" for stage, when, seconds in runs), ""]
    lines += [*totals_table(rows), ""]
    lines += ["| id | dataset / protocol | metric | expected | got | abs diff | tolerance | verdict (strict) | "
              "amended | note |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        scope = "" if r.scope.startswith("headline") else f" ({r.scope})"
        why = f"{amended(r)} (historical): {AMENDED[r.id, r.metric][1]}" if amended(r) != r.verdict else ""
        metric = r.metric.replace("|", "\\|")
        lines.append(f"| {r.id}{scope} | {r.dataset} | {metric} | {fmt(r.expected)} | {fmt(r.got)} | "
                     f"{fmt(r.diff, 3) if r.diff is None else f'{r.diff:.2e}'} | {fmt(r.tol, 6)} | "
                     f"**{r.verdict}** | {why} | {r.note} |")
    if efficiency:
        lines += ["", "## Size and timing (this machine; 1 thread, perf_counter_ns, median/p95 of 200 queries)", "",
                  "| model | learned params | inference memory MB | adjacency MB | kNN index MB | index build s | "
                  "median ms/query | p95 ms/query | note |", "|---|---|---|---|---|---|---|---|---|"]
        for e in efficiency:
            lines.append(f"| {e['model']} | {e['params']} | {e['memory_mb']:.2f} | {fmt(e.get('adjacency_mb'), 2)} | "
                         f"{fmt(e.get('knn_mb'), 2)} | {fmt(e.get('build_s'), 2)} | {fmt(e.get('median_ms'), 3)} | "
                         f"{fmt(e.get('p95_ms'), 3)} | {e.get('note', '')} |")
    lines += ["", "Expected values: `results/acceptance_expected.json` (source file and key per value)."]
    return "\n".join(lines) + "\n"


def exit_code(rows):
    """For the rows a run asked for. 1: a strict FAIL, whatever its amended label. 2: otherwise, something did not run.
    0: every row ran and none failed."""
    if any(r.verdict == "FAIL" for r in rows):
        return 1
    return 2 if not rows or any(r.verdict == "NOT RUN" for r in rows) else 0
