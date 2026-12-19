"""Validation-only dense graph negative on ogbl-collab."""

from io import BytesIO
from time import process_time_ns
from zipfile import ZipFile

import numpy as np
import scipy.sparse as sparse
import torch

from amethyst.analogy import jaccard
from amethyst.metrics import hits_at_k as hits

NODE_COUNT = 235868


def read_graph(path, split="valid"):
    with ZipFile(path) as archive:
        splits = {}
        for name in ("train", "valid", "test") if split == "test" else ("train", "valid"):
            members = [member for member in archive.namelist() if member.endswith(f"/split/time/{name}.pt")]
            if not members:
                raise FileNotFoundError(f"ogbl-collab {name} split is missing from {archive.filename}")
            (member,) = members
            # These members are legacy PyTorch archives from the OGB publisher.
            splits[name] = torch.load(
                BytesIO(archive.read(member)),
                map_location="cpu",
                weights_only=False,
            )
    edges = np.asarray(splits["train"]["edge"], dtype=np.int64)
    if split == "test":
        edges = np.concatenate((edges, np.asarray(splits["valid"]["edge"], dtype=np.int64)))
    left, right = edges.T
    data = np.ones(2 * len(edges), dtype=np.float32)
    graph = sparse.csr_matrix(
        (data, (np.r_[left, right], np.r_[right, left])), shape=(NODE_COUNT, NODE_COUNT)
    )
    graph.data.fill(1)
    return graph, np.asarray(splits[split]["edge"]), np.asarray(splits[split]["edge_neg"])


def graph_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def pairwise(graph, right, edges):
    return np.concatenate(
        [
            np.asarray(graph[batch[:, 0]].multiply(right[batch[:, 1]]).sum(1)).ravel()
            for start in range(0, len(edges), 4096)
            for batch in [edges[start : start + 4096]]
        ]
    )


def analogy_index(graph, degree, sources):
    columns, weights, pointers = [], [], [0]
    for start in range(0, len(sources), 200):
        nodes = sources[start : start + 200]
        counts = jaccard((graph[nodes] @ graph).toarray(), degree[nodes], degree).astype(np.float32, copy=False)
        counts[np.arange(len(nodes)), nodes] = 0.0
        np.power(counts, 8, out=counts)
        neighbors = np.argpartition(counts, -20, axis=1)[:, -20:]
        values = np.take_along_axis(counts, neighbors, axis=1)
        for cols, row in zip(neighbors, values):
            positive = row > 0
            columns.extend(cols[positive].tolist())
            weights.extend(row[positive].tolist())
            pointers.append(pointers[-1] + int(positive.sum()))
    return sparse.csr_matrix(
        (np.asarray(weights, np.float32), columns, pointers),
        shape=(len(sources), graph.shape[0]),
    )


def measure(fn, queries, positive_count, memory):
    start = process_time_ns()
    prediction = fn(queries)
    elapsed = process_time_ns() - start
    repeats = 1
    while elapsed < 50_000_000:
        fn(queries)
        repeats += 1
        elapsed = process_time_ns() - start
    return {
        "hits_at_50": hits(
            prediction[:positive_count], prediction[positive_count:], k=50
        ),
        "learned_parameters": 0,
        "inference_bytes": memory,
        "cpu_ns_per_query": elapsed / (len(queries) * repeats),
    }


def evaluate(path):
    graph, pos, neg = read_graph(path)
    degree = np.asarray(graph.sum(1)).ravel()
    aa_weight = np.zeros_like(degree)
    mask = degree > 1
    aa_weight[mask] = 1.0 / np.log(degree[mask] + 1e-9)
    ra_weight = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    aa = graph.multiply(aa_weight[None, :]).tocsr()
    ra = graph.multiply(ra_weight[None, :]).tocsr()
    base_size = graph_bytes(graph)

    def overlap(edges):  # pairwise Jaccard heuristic, through the shared implementation
        common = pairwise(graph, graph, edges)
        return jaccard(common, degree[edges[:, 0]], degree[edges[:, 1]], outer=False)

    controls = {
        "cn": (lambda edges: pairwise(graph, graph, edges), base_size),
        "aa": (
            lambda edges: pairwise(graph, aa, edges),
            base_size + graph_bytes(aa) + aa_weight.nbytes,
        ),
        "ra": (
            lambda edges: pairwise(graph, ra, edges),
            base_size + graph_bytes(ra) + ra_weight.nbytes,
        ),
        "jaccard": (overlap, base_size + degree.nbytes),
    }
    full = np.concatenate((pos, neg))
    complete = {
        name: measure(fn, full, len(pos), memory)
        for name, (fn, memory) in controls.items()
    }
    rng = np.random.default_rng(0)
    sample_pos = pos[rng.choice(len(pos), 1200, replace=False)]
    sample_neg = neg[rng.choice(len(neg), 8000, replace=False)]
    sample = np.concatenate((sample_pos, sample_neg))
    sources = np.unique(sample)
    lookup = np.full(NODE_COUNT, -1, np.int64)
    lookup[sources] = np.arange(len(sources))
    index = analogy_index(graph, degree, sources)
    weight_sums = np.asarray(index.sum(1)).ravel()

    def analogy(edges, evidence):
        left, right = edges.T
        a, b = lookup[left], lookup[right]
        votes = pairwise(index, evidence, np.column_stack((a, right)))
        votes = votes + pairwise(index, evidence, np.column_stack((b, left)))
        total = weight_sums[a] + weight_sums[b]
        return np.divide(votes, total, out=np.zeros_like(votes), where=total > 0)

    controls = {
        **controls,
        "ana_jaccard": (lambda edges: analogy(edges, graph), base_size),
        "ana_ra": (
            lambda edges: analogy(edges, ra),
            base_size + graph_bytes(ra) + ra_weight.nbytes,
        ),
    }
    index_bytes = graph_bytes(index) + lookup.nbytes + weight_sums.nbytes
    matched = {
        name: measure(
            fn,
            sample,
            len(sample_pos),
            memory + (index_bytes if name.startswith("ana_") else 0),
        )
        for name, (fn, memory) in controls.items()
    }
    return {
        "full_validation": complete,
        "matched_validation_subsample": matched,
        "analogy_index_nnz": index.nnz,
    }


def full_validation_analogy(path):
    """ANA (Jaccard^8, top-20, mean pooled both ways) on the FULL ogbl-collab validation split.
    Same index and scorer as the matched-subsample run in `evaluate`, built for every node in the split."""
    graph, pos, neg = read_graph(path)
    degree = np.asarray(graph.sum(1)).ravel()
    edges = np.concatenate((pos, neg))
    sources = np.unique(edges)
    lookup = np.full(NODE_COUNT, -1, np.int64)
    lookup[sources] = np.arange(len(sources))
    index = analogy_index(graph, degree, sources)
    weight_sums = np.asarray(index.sum(1)).ravel()
    left, right = edges.T
    a, b = lookup[left], lookup[right]
    votes = pairwise(index, graph, np.column_stack((a, right))) + pairwise(index, graph, np.column_stack((b, left)))
    total = weight_sums[a] + weight_sums[b]
    scores = np.divide(votes, total, out=np.zeros_like(votes), where=total > 0)
    return {"hits_at_50": hits(scores[:len(pos)], scores[len(pos):], k=50), "positives": len(pos),
            "negatives": len(neg), "index_rows": len(sources), "analogy_index_nnz": index.nnz}
