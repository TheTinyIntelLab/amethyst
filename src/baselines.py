"""Classical 0-parameter baselines (AA / RA / CN), as the locks computed them. numpy + scipy only.

Left-left kernel K = M diag(w) Mᵀ with w = 1/log(max(d_right, 2)) (AA), 1/max(d_right, 1) (RA) or 1 (CN).
  uni / multiplex : score(i, j) = K[i, j], diagonal 0          (locked/t35u/common.py `heuristic`, uni)
  bi              : score(g, d) = (K B)[g, d], diag(K) = 0      (same, bipartite)
  typed           : score(h, t) = (K A_r)[h, t], diag(K) kept   (t39u official_biokg.py: (Aw Aᵀ) A)
Scores are float32 like the locks.
"""

import numpy as np

from amethyst.analogy import F32, canonical

NAMES = ("AA", "RA", "CN")


def _column_weights(M, name):
    d = np.asarray(M.sum(axis=0)).ravel().astype(F32)
    if name == "AA":
        return (1.0 / np.log(np.maximum(d, 2))).astype(F32)
    if name == "RA":
        return (1.0 / np.maximum(d, 1)).astype(F32)
    if name == "CN":
        return np.ones_like(d)
    raise ValueError(f"unknown baseline {name!r}; choose from {NAMES}")


def _kernel_rows(M, rows, w, zero_diag, symmetric):
    K = (M[rows].multiply(w[None, :]).tocsr() @ (M if symmetric else M.T)).tocsr()
    if zero_diag:
        K.data[K.indices == np.repeat(rows, np.diff(K.indptr))] = 0
        K.eliminate_zeros()
    K.sort_indices()
    return K


def _matrix(graph, relation, direction):
    A = graph.matrix(relation)
    return canonical(A.T.tocsr()) if direction == "head" else A


def score_rows(graph, name, rows, relation=None, direction="tail"):
    """Dense score rows for query nodes `rows` (left side of the channel)."""
    M = _matrix(graph, relation, direction)
    return _score_rows(M, graph.kind, rows, _column_weights(M, name))


def _score_rows(matrix, kind, rows, weights):
    rows = np.asarray(rows, dtype=np.int64)
    symmetric = kind in ("uni", "multiplex")
    K = _kernel_rows(matrix, rows, weights, zero_diag=kind != "typed", symmetric=symmetric)
    if symmetric:
        return K.toarray()
    return (K @ matrix).toarray()


def row_scorer(graph, name, relation=None):
    """Prepare a full-row scorer with retained column weights for serving measurements."""
    matrix = graph.matrix(relation)
    weights = _column_weights(matrix, name)
    return lambda head: _score_rows(matrix, graph.kind, [head], weights)[0]


def score_pairs(graph, name, pairs, relation=None, direction="tail", block=512):
    P = np.asarray(pairs, dtype=np.int64)
    heads, tails = (P[:, 0], P[:, 1]) if direction == "tail" else (P[:, 1], P[:, 0])
    out = np.empty(len(P), dtype=F32)
    unique, inverse = np.unique(heads, return_inverse=True)
    for start in range(0, len(unique), block):
        chunk = unique[start:start + block]
        S = score_rows(graph, name, chunk, relation, direction)
        mask = (inverse >= start) & (inverse < start + len(chunk))
        out[mask] = S[inverse[mask] - start, tails[mask]]
    return out


def score_matrix(graph, name, relation=None, direction="tail"):
    M = _matrix(graph, relation, direction)
    return score_rows(graph, name, np.arange(M.shape[0]), relation, direction)


def memory_bytes(graph, relation=None):
    """Arrays a baseline scorer reads in BOTH query directions: the adjacency CSR plus the per-column weight vector;
    typed graphs also read the transposed adjacency and its weights for head queries (same rule as
    `LinkPredictor.memory_bytes`). `relation=None` on a typed / multiplex graph counts every relation."""
    if graph.kind in ("typed", "multiplex") and relation is None:
        parts = [memory_bytes(graph, r) for r in sorted(graph.adjacency)]
        return {key: int(sum(p[key] for p in parts)) for key in ("adjacency", "weights", "total")}
    directions = ("tail", "head") if graph.kind == "typed" else ("tail",)
    adjacency = weights = 0
    for direction in directions:
        M = _matrix(graph, relation, direction)
        adjacency += M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
        weights += M.shape[1] * 4
    return dict(adjacency=int(adjacency), weights=int(weights), total=int(adjacency + weights))
