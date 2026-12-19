"""The measurements behind `amethyst bench`. `python -m amethyst.bench_cells '<json>'` runs one of them in its own process
and prints its result as one JSON line; the parent sets the thread variables before NumPy loads here."""

import json
import pickle
import sys
import threading
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from amethyst import acceptance, baselines
from amethyst.efficiency import sample_heads, thread_env, time_calls
from amethyst.graph import Graph
from amethyst.paths import REFERENCE_DATA, ROOT
from amethyst.predictor import LinkPredictor
from amethyst.prereg import verify_preregistrations
from amethyst.presets import PRESETS

MARK = "@@amethyst-bench "
FIXTURES = REFERENCE_DATA / "fixtures"
FIXTURE_FILE = {"fixture-huri400": "uni_huri400", "fixture-ddi400": "uni_ddi400", "fixture-mirtar250": "bi_mirtar250x350",
                "fixture-typed": "typed_synthetic2rel"}


# ---------------------------------------------------------------------------------------------- graphs
def pack(graph, relation, path):
    """Save a graph (and the relation to query) as plain arrays."""
    edges = []
    for r, matrix in graph.adjacency.items():
        coo = matrix.tocoo()
        keep = coo.row < coo.col if graph.kind in ("uni", "multiplex") else np.ones(coo.nnz, bool)
        pair = [coo.row[keep], coo.col[keep]]
        edges.append(np.column_stack(pair if r is None else [*pair, np.full(keep.sum(), r)]).astype(np.int64))
    meta = {"kind": graph.kind, "num_nodes": graph.num_nodes, "num_right": graph.num_right, "relation": relation,
            "relations": None if graph.relations is None else [[int(r), t] for r, t in graph.relations.items()]}
    np.savez(path, edges=np.concatenate(edges), meta=json.dumps(meta))


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        edges, meta = z["edges"], json.loads(str(z["meta"]))
    relations = None if meta["relations"] is None else {r: None if t is None else tuple(t) for r, t in meta["relations"]}
    return Graph.from_edges(edges, meta["num_nodes"], kind=meta["kind"], num_right=meta["num_right"],
                            relations=relations), meta["relation"]


def fixture_graph(case):
    """(graph, relation to query) of a shipped fixture."""
    with np.load(FIXTURES / f"{FIXTURE_FILE[case]}.npz", allow_pickle=False) as z:
        if case == "fixture-mirtar250":
            return Graph.from_edges(z["edges"], int(z["NG"]), kind="bi", num_right=int(z["ND"])), None
        if case == "fixture-typed":
            e0, e1, (n0, n1), n = z["rel0_edges"], z["rel1_edges"], z["rel0_shape"], int(z["rel1_n"])
            edges = np.r_[np.c_[e0, np.zeros(len(e0), int)], np.c_[e1, np.ones(len(e1), int)],
                          np.c_[e1[:, ::-1], np.ones(len(e1), int)]]
            return Graph.from_edges(edges, {"mirna": int(n0), "target": int(n1), "protein": n}, kind="typed",
                                    relations={0: ("mirna", "target"), 1: ("protein", "protein")}), 0
        return Graph.from_edges(z["edges"], int(z["N"])), None


def load_graph(case, data):
    """(graph, relation to query): the graph each published test result is scored on."""
    if case.startswith("fixture-"):
        return fixture_graph(case)
    from amethyst import datasets

    ctx = acceptance.Context(data, log=lambda *_: None, timing=False)
    if case == "ogbl-ddi":
        return acceptance._ddi(ctx)[2], None
    if case == "ogbl-biokg":
        _, meta, counts, edges = acceptance._biokg(ctx)
        return Graph.from_edges(edges, counts, kind="typed", relations={r: (m["ht"], m["tt"]) for r, m in meta.items()}), 0
    if case == "ogbl-collab":
        from amethyst.tasks import collab

        archive = next(p for p in (ctx.data / "collab.zip", ctx.data / "ogbl-collab.zip") if p.is_file())
        matrix = collab.read_graph(archive, split="test")[0]
        return Graph.from_edges(np.column_stack(matrix.nonzero()), matrix.shape[0]), None
    dataset = datasets.load_tdc_graph(case, data)
    edges, _, relations = datasets.graph_split(dataset, "test", 0)
    return datasets.to_graph(dataset, edges, relations), relations[0] if relations else None


def induced(graph, fraction, seed):
    """The subgraph on a random `fraction` of the nodes of an undirected graph."""
    n = graph.num_nodes
    keep = np.sort(np.random.default_rng(seed).choice(n, max(2, round(fraction * n)), replace=False))
    matrix = graph.matrix()[keep][:, keep].tocoo()
    return Graph.from_edges(np.column_stack([matrix.row, matrix.col]), len(keep))


def chung_lu(n, degree, seed, gamma=2.5):
    """Random graph in the style of Chung and Lu: `n * degree / 2` distinct edges whose ends are drawn with power-law weights
    (exponent `gamma`). Duplicates are redrawn, so a dense graph is a little more even than the weights say."""
    rng = np.random.default_rng(seed)
    weight = np.arange(1, n + 1, dtype=float) ** (-1 / (gamma - 1))
    weight /= weight.sum()
    want, seen = n * degree // 2, np.zeros(0, np.int64)
    for _ in range(60):  # draw until there are enough edges: duplicates and self-loops are dropped
        pair = np.sort(rng.choice(n, size=(want, 2), p=weight), axis=1)
        seen = np.unique(np.r_[seen, (pair[:, 0] * n + pair[:, 1])[pair[:, 0] != pair[:, 1]]])
        if len(seen) >= want:
            seen = rng.permutation(seen)[:want]
            break
    return Graph.from_edges(np.column_stack([seen // n, seen % n]), n)


# ---------------------------------------------------------------------------------------------- timing cells
def process_memory():
    """Current resident bytes of this process and their peak since it started (None without psutil)."""
    try:
        import psutil
    except ImportError:
        return {"rss": None, "peak": None}
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"rss": int(info.rss), "peak": int(peak)}


class PeakMemory:
    """The peak resident bytes of one phase: `with PeakMemory() as phase: ...; phase.peak`. A thread samples them; when the
    phase raises the peak of the whole process, that exact number is used instead."""

    def __enter__(self):
        self.before = process_memory()
        self.peak, self.done = self.before["rss"], threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        if self.peak is not None:
            self.thread.start()
        return self

    def sample(self):
        while not self.done.wait(0.005):
            self.peak = max(self.peak, process_memory()["rss"])

    def __exit__(self, *_):
        if self.peak is None:
            return
        self.done.set()
        self.thread.join()
        after = process_memory()
        self.peak = max(self.peak, after["rss"], after["peak"] if after["peak"] > self.before["peak"] else 0)


def query_peak(call, queries):
    """Peak resident bytes over a separate, untimed run of the queries."""
    with PeakMemory() as phase:
        for query in queries:
            call(query)
    return phase.peak


def latency(call, queries, warmup):
    """Cold and warm times of call(query). The first query is the cold one; the next `warmup` are not reported."""
    cold = time_calls(call, [(queries[0],)])[0]
    for query in queries[1:1 + warmup]:
        call(query)
    ms = time_calls(call, [(q,) for q in queries[1 + warmup:]]) / 1e6
    return {"queries": len(ms), "cold_ms": cold / 1e6, "median_ms": float(np.median(ms)), "mean_ms": float(ms.mean()),
            "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)), "min_ms": float(ms.min())}


def graph_cell(spec):
    """Build one method on one graph and time full score rows."""
    start = process_memory()
    if "n" in spec:
        graph, relation = chung_lu(spec["n"], spec["degree"], spec["seed"]), None
    else:
        graph, relation = unpack(spec["file"])
        if spec.get("fraction", 1.0) < 1:
            graph = induced(graph, spec["fraction"], spec["seed"])
    loaded = process_memory()
    method = spec["method"]
    with PeakMemory() as building:
        begin = time.perf_counter()
        if method in baselines.NAMES:
            scorer = baselines.row_scorer(graph, method, relation)
        else:
            predictor = LinkPredictor(graph, method).build_all_channels()

            def scorer(head):
                return predictor.score_row(head, relation)
        build_s = time.perf_counter() - begin
    matrix = graph.matrix(relation)
    heads = sample_heads(matrix, spec["queries"] + spec["warmup"] + 1, spec["seed"])
    out = latency(scorer, heads, spec["warmup"])
    querying = query_peak(scorer, heads)
    memory = baselines.memory_bytes(graph) if method in baselines.NAMES else predictor.memory_bytes()
    out.update(build_s=build_s, params=0, memory={k: v for k, v in memory.items() if k not in ("dtype", "channels")},
               process={"start": start["rss"], "loaded": loaded["rss"], "build_peak": building.peak, "query_peak": querying,
                        "lifetime_peak": process_memory()["peak"]},
               nodes=int(matrix.shape[0]), edges=int(graph.num_edges()), mean_degree=float(matrix.nnz / matrix.shape[0]))
    return out


def tdc_cell(spec):
    """Fit one TDC method on the seed-1 training split, then time one molecule at a time, from its SMILES string and
    from ready-made fingerprints."""
    import torch
    from tdc.benchmark_group import admet_group

    from amethyst.property import PropertyPredictor, featurize

    torch.set_num_threads(spec["threads"])
    group = admet_group(path=str(Path(spec["data"]) / "tdc"))
    train, _ = group.get_train_valid_split(benchmark=spec["task"], split_type="default", seed=1)
    test = group.get(spec["task"])["test"].Drug.tolist()
    blocks = featurize(train.Drug.tolist(), spec["method"])
    loaded = process_memory()["rss"]
    with PeakMemory() as building:
        begin = time.perf_counter()
        model = PropertyPredictor("amethyst-admet", task=spec["task"], method=spec["method"])
        model.fit_features(blocks, train.Y.to_numpy(dtype=np.float32))
        build_s = time.perf_counter() - begin
    picks = np.random.default_rng(spec["seed"]).choice(len(test), spec["queries"] + spec["warmup"] + 1)
    out = latency(lambda i: model.predict([test[i]]), picks, spec["warmup"])
    querying = query_peak(lambda i: model.predict([test[i]]), picks)
    ready = {i: featurize([test[i]], spec["method"]) for i in set(picks.tolist())}
    out["after_features"] = latency(lambda i: model.predict_features(ready[i]), picks.tolist(), spec["warmup"])
    out.update(build_s=build_s, memory=model.memory_bytes(), params=model.params, train_molecules=len(train),
               process={"loaded": loaded, "build_peak": building.peak, "query_peak": querying,
                        "lifetime_peak": process_memory()["peak"]})
    return out


def signal_cell(spec):
    """Fit the Signal reader, then time single rows and a block of 100,000 rows."""
    from amethyst.signal import SignalModel

    folder = Path(spec["data"]) / "faers" / "asof"
    with np.load(folder / "kir2_train_meta.npz", allow_pickle=False) as meta:
        y = meta["y"].astype(int)
    X = np.load(folder / "asof_kir2_train_X.npy", mmap_mode="r")
    loaded = process_memory()["rss"]
    with PeakMemory() as building:
        begin = time.perf_counter()
        model = SignalModel().fit(X, y)
        build_s = time.perf_counter() - begin
    test = np.load(folder / "asof_kir3_test_X.npy", mmap_mode="r")
    picks = np.random.default_rng(spec["seed"]).choice(len(test), spec["queries"] + spec["warmup"] + 1)
    out = latency(lambda i: model.predict_proba(test[i:i + 1]), picks, spec["warmup"])
    querying = query_peak(lambda i: model.predict_proba(test[i:i + 1]), picks)
    block = np.asarray(test[:100_000])
    ns = time_calls(model.predict_proba, [(block,)] * 5)
    out.update(batch_us_per_row=float(np.median(ns) / 1e3 / len(block)), build_s=build_s, memory=model.memory_bytes(),
               pickle_bytes=len(pickle.dumps(model)), params=model.params,
               process={"loaded": loaded, "build_peak": building.peak, "query_peak": querying,
                        "lifetime_peak": process_memory()["peak"]})
    return out


# ---------------------------------------------------------------------------------------------- accuracy cells
def prepare_cell(spec):
    pack(*load_graph(spec["case"], spec["data"]), spec["file"])
    return {"file": spec["file"]}


def stage_cell(spec):
    rows, _ = acceptance.run([spec["stage"]], data=spec["data"], timing=False, out_dir=spec["out"],
                             log=lambda *a: print(*a, flush=True))
    return {"rows": [asdict(r) for r in rows]}


def joint_cell(spec):
    """Joint positive and negative bootstrap of ogbl-ddi test Hits@20 for three presets and the baselines."""
    split, _, graph = acceptance._ddi(acceptance.Context(spec["data"], log=lambda *_: None, timing=False))
    scores = {}
    for name in ("amethyst-ddi", "default", "legacy-ddi-jac8k20", *baselines.NAMES):
        if name in baselines.NAMES:
            scores[name] = [baselines.score_pairs(graph, name, split[part]) for part in ("test", "test_neg")]
        else:
            model = LinkPredictor(graph, name)
            scores[name] = [model.score(split[part]) for part in ("test", "test_neg")]
    return {"reps": 1000, "hits": joint_bootstrap(scores, spec["seed"], 1000)}


def joint_bootstrap(scores, seed, reps, k=20):
    """Hits@k per name with its 95% interval when positives and negatives are both resampled, and the paired difference
    of the first name minus each other name. scores: {name: (positive scores, negative scores)}."""
    rng = np.random.default_rng(seed)
    names = list(scores)
    n_pos, n_neg = (len(part) for part in scores[names[0]])

    def hits(name, pos, neg):
        p, q = scores[name]
        return float((p[pos] > np.partition(q[neg], n_neg - k)[n_neg - k]).mean())
    point = {name: hits(name, np.arange(n_pos), np.arange(n_neg)) for name in names}
    draws = {name: np.empty(reps) for name in names}
    for i in range(reps):
        pos, neg = rng.integers(0, n_pos, n_pos), rng.integers(0, n_neg, n_neg)
        for name in names:
            draws[name][i] = hits(name, pos, neg)
    out = {}
    for name in names:
        out[name] = {"value": point[name], "ci": np.quantile(draws[name], (0.025, 0.975)).tolist()}
        if name != names[0]:
            delta = draws[names[0]] - draws[name]
            out[name]["first_minus_this"] = {"value": point[names[0]] - point[name], "mean": float(delta.mean()),
                                             "ci": np.quantile(delta, (0.025, 0.975)).tolist()}
    return out


# ---------------------------------------------------------------------------------------------- offline checks
# fixture, locked array, preset, overrides, tolerance, relation, direction
FIXTURE_ARRAYS = (
    *(("fixture-huri400", f"F_{array}", preset, over, 1e-6, None, "tail") for array, preset, over in (
        ("default_q2k50", "default", {}), ("default_q2k5_ties", "default", {"k": 5}), ("huri_legacy_q4k50", "legacy-huri", {}),
        ("cosmix_q10k20", "amethyst-ddi", {}), ("cosmix_q10k5_ties", "amethyst-ddi", {"k": 5}))),
    *(("fixture-ddi400", f"F_{array}", preset, {}, 1e-6, None, "tail") for array, preset in (
        ("default_q2k50", "default"), ("cosmix_q10k20", "amethyst-ddi"), ("jac_q8k20_legacy", "legacy-ddi-jac8k20"))),
    *(("fixture-mirtar250", f"F_{array}", preset, over, tol, None, "tail") for array, preset, over, tol in (
        ("bipartite_auroc_f64_epsfree", "bipartite-auroc", {}, 1e-12), ("bipartite_topk_CW_f64", "bipartite-topk", {}, 1e-12),
        ("default_q2k50_f32_eps", "default", {}, 1e-6), ("legacy_mirtar_q12k10_f32_eps", "legacy-mirtar", {}, 1e-6),
        ("legacy_mirtar_q12k10_f64_epsfree", "legacy-mirtar", {"eps": 0}, 1e-6))),
    ("fixture-typed", "rel0_F_tail", "typed-kg", {}, 1e-6, 0, "tail"),
    ("fixture-typed", "rel0_F_head_corruption", "typed-kg", {}, 1e-6, 0, "head"),
    ("fixture-typed", "rel1_F_sym_lock_expr", "typed-kg", {}, 1e-6, 1, "tail"),
    ("fixture-typed", "rel1_F_tail_nosym", "typed-kg", {"sym": "no"}, 1e-6, 1, "tail"),
)
PRESET_TABLE = "ee2eae8755b697e41218b6392e728fe5be6b2cb52e003ca8475e7598d39edbf3"  # of preset_digest()


def preset_digest():
    return sha256("\n".join(p.describe() for p in PRESETS.values()).encode()).hexdigest()


def fixture_gap(case, array, preset, overrides, relation, direction):
    """Largest |score - locked score| over every pair of a fixture array."""
    with np.load(FIXTURES / f"{FIXTURE_FILE[case]}.npz", allow_pickle=False) as z:
        locked = z[array]
    rows, columns = np.indices(locked.shape).reshape(2, -1)
    pairs = [columns, rows] if direction == "head" else [rows, columns]
    if relation is not None:
        pairs.append(np.full(len(rows), relation))
    model = LinkPredictor(fixture_graph(case)[0], preset, **overrides)
    return float(np.abs(model.score(np.column_stack(pairs), direction=direction).reshape(locked.shape) - locked).max())


def explanation_gap(case, preset, n, seed=0):
    """Largest relative gap between a score and the sum of its explanation terms, over n random pairs."""
    rng, model = np.random.default_rng(seed), LinkPredictor(fixture_graph(case)[0], preset)
    left, right = model.graph.matrix().shape
    explained = [model.explain(int(rng.integers(left)), int(rng.integers(right))) for _ in range(n)]
    return max(abs(e.total() - e.score) / max(abs(e.score), 0.1) for e in explained)


def offline_rows(quick=False):
    """Every check that needs no downloaded data, as acceptance rows."""
    locks = verify_preregistrations(ROOT)
    checks = [("preregistrations", "files matching their sha256", len(locks), sum(locks.values()), 0),
              ("presets", "presets differing from the frozen table", 0, int(preset_digest() != PRESET_TABLE), 0)]
    for case, array, preset, overrides, tolerance, relation, direction in FIXTURE_ARRAYS:
        gap = fixture_gap(case, array, preset, overrides, relation, direction)
        checks.append((f"{case} {preset}", f"{array} max score diff", 0.0, gap, tolerance))
    for case, preset, tolerance in (("fixture-huri400", "default", 1e-6), ("fixture-mirtar250", "bipartite-auroc", 1e-12)):
        checks.append((f"{case} {preset}", "explanation terms minus score", 0.0,
                       explanation_gap(case, preset, 50 if quick else 500), tolerance))
    rows = [acceptance.judge(acceptance.Row("offline", dataset, metric, expected, got, tolerance,
                                            source="amethyst.bench_cells.offline_rows"))
            for dataset, metric, expected, got, tolerance in checks]
    with np.load(FIXTURES / "uni_huri400.npz", allow_pickle=False) as z:
        edges, n = z["edges"], int(z["N"])
    quiet = acceptance.Context(log=lambda *_: None, timing=False)
    return rows + acceptance._incremental_case(quiet, "fixture-huri400 (default)", Graph.from_edges, edges, n, "uni")


CELLS = {"graph": graph_cell, "tdc": tdc_cell, "signal": signal_cell, "prepare": prepare_cell, "stage": stage_cell,
         "joint": joint_cell}


def main(text):
    spec = json.loads(text)
    if spec.get("pin") is not None:
        import psutil

        psutil.Process().cpu_affinity([spec["pin"]])
    print(MARK + json.dumps({**CELLS[spec["cell"]](spec), "thread_variables": thread_env()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
