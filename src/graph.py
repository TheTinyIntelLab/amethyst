"""Graph container for link prediction (ENGINEERING_SPEC §1). numpy + scipy only.

Kinds:
  uni        undirected graph on N nodes. edges (m, 2). Stored symmetric, diagonal 0.
  bi         bipartite left × right (left = the side whose analogues are searched: genes, miRNAs). edges (m, 2) = (left, right).
  multiplex  one undirected graph per relation over a shared node set (DrugBank DDI). edges (m, 3) = (i, j, relation);
             each triple sets A_r[i, j] = A_r[j, i] = 1, diagonal 0.
  typed      directed relations between typed node sets (ogbl-biokg). edges (m, 3) = (head, tail, relation) with
             type-local ids; `num_nodes` = {type: count}; `relations` = {relation: (head_type, tail_type)}.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from amethyst.analogy import binary_csr, canonical
from amethyst.presets import KINDS


def _as_int(value, what):
    """int(value) that never truncates: 3, np.int64(3) and 3.0 pass; 2.5, NaN and inf raise ValueError."""
    try:
        number = int(value)
        if isinstance(value, (str, bytes)) or number == value:
            return number
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"{what} must be an integer, got {value!r}")


def _as_count(value, what):
    """A node count or relation id: a whole number (see `_as_int`) that is not negative."""
    number = _as_int(value, what)
    if number < 0:
        raise ValueError(f"{what} must be non-negative, got {value!r}")
    return number


def _as_int_array(edges, width):
    """(m, width) int64 ids. No edges is `[]` or an array of shape (0, width); any other empty shape is malformed."""
    edges = np.asarray(edges)
    if edges.shape == (0,):
        return np.zeros((0, width), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != width:
        raise ValueError(f"edges must have shape (m, {width}), got {edges.shape}")
    if not np.issubdtype(edges.dtype, np.integer):
        if not np.all(np.mod(edges, 1) == 0):
            raise ValueError("node and relation ids must be integers")
    edges = edges.astype(np.int64)
    if (edges < 0).any():
        raise ValueError("ids must be non-negative")
    return edges


def symmetric_csr(i, j, n):
    i, j = np.asarray(i, np.int64), np.asarray(j, np.int64)
    keep = i != j  # self-loops dropped (diagonal 0)
    i, j = i[keep], j[keep]
    return binary_csr(np.r_[i, j], np.r_[j, i], (n, n))


@dataclass
class Graph:
    kind: str
    num_nodes: object                  # int (uni/bi/multiplex) or {type: count} (typed)
    num_right: int | None = None       # bi only
    relations: dict | None = None      # multiplex: {r: None}; typed: {r: (head_type, tail_type)}
    node_names: object = None
    adjacency: dict = field(default_factory=dict)   # key None (uni/bi) or relation id -> CSR float32

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_edges(cls, edges, num_nodes=None, kind="uni", num_right=None, relations=None, node_names=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if kind == "uni":
            E = _as_int_array(edges, 2)
            n = _as_count(num_nodes, "num_nodes") if num_nodes is not None else int(E.max()) + 1 if len(E) else 0
            if len(E) and E.max() >= n:
                raise ValueError("edge id >= num_nodes")
            return cls(kind, n, node_names=node_names, adjacency={None: symmetric_csr(E[:, 0], E[:, 1], n)})
        if kind == "bi":
            E = _as_int_array(edges, 2)
            n = _as_count(num_nodes, "num_nodes") if num_nodes is not None else int(E[:, 0].max()) + 1 if len(E) else 0
            m = _as_count(num_right, "num_right") if num_right is not None else int(E[:, 1].max()) + 1 if len(E) else 0
            if len(E) and (E[:, 0].max() >= n or E[:, 1].max() >= m):
                raise ValueError("edge id out of range for num_nodes / num_right")
            return cls(kind, n, num_right=m, node_names=node_names,
                       adjacency={None: binary_csr(E[:, 0], E[:, 1], (n, m))})
        E = _as_int_array(edges, 3)
        if kind == "multiplex":
            n = _as_count(num_nodes, "num_nodes") if num_nodes is not None else int(E[:, :2].max()) + 1 if len(E) else 0
            if len(E) and E[:, :2].max() >= n:
                raise ValueError("edge id >= num_nodes")
            used = set(E[:, 2].tolist())
            rels = sorted(used if relations is None else {_as_count(r, "relation id") for r in relations})
            unknown = used - set(rels)
            if unknown:
                raise ValueError(f"edges use relations not in `relations`: {sorted(unknown)[:5]}")
            adjacency = {}
            for r in rels:
                m = E[:, 2] == r
                adjacency[r] = symmetric_csr(E[m, 0], E[m, 1], n)
            return cls(kind, n, relations=dict.fromkeys(rels), node_names=node_names, adjacency=adjacency)
        # typed
        if not isinstance(num_nodes, dict) or not isinstance(relations, dict):
            raise ValueError("typed graphs need num_nodes={type: count} and relations={relation: (head_type, tail_type)}")
        counts = {str(t): _as_count(c, f"num_nodes[{t!r}]") for t, c in num_nodes.items()}
        rels = {_as_count(r, "relation id"): (str(h), str(t)) for r, (h, t) in relations.items()}
        adjacency = {}
        for r, (ht, tt) in rels.items():
            if ht not in counts or tt not in counts:
                raise ValueError(f"relation {r}: unknown node type")
            m = E[:, 2] == r
            if m.any() and (E[m, 0].max() >= counts[ht] or E[m, 1].max() >= counts[tt]):
                raise ValueError(f"relation {r}: edge id out of range for its node types")
            adjacency[r] = binary_csr(E[m, 0], E[m, 1], (counts[ht], counts[tt]))
        unknown = set(E[:, 2].tolist()) - set(rels)
        if unknown:
            raise ValueError(f"edges use relations not in `relations`: {sorted(unknown)[:5]}")
        return cls(kind, counts, relations=rels, node_names=node_names, adjacency=adjacency)

    def copy(self):
        return Graph(self.kind, dict(self.num_nodes) if isinstance(self.num_nodes, dict) else self.num_nodes,
                     self.num_right, None if self.relations is None else dict(self.relations), self.node_names,
                     {r: m.copy() for r, m in self.adjacency.items()})

    # ------------------------------------------------------------------ queries
    def matrix(self, relation=None):
        if self.kind in ("uni", "bi"):
            if relation is not None:
                raise ValueError(f"{self.kind} graphs have no relations")
            return self.adjacency[None]
        if relation is None:
            raise ValueError(f"{self.kind} graphs need a relation id")
        try:
            return self.adjacency[_as_int(relation, "relation id")]
        except KeyError:
            raise ValueError(f"unknown relation {relation!r}") from None

    def is_same_type_symmetric(self, relation):
        """typed: head type == tail type and A_r == A_rᵀ exactly on the stored edges."""
        relation = _as_int(relation, "relation id")
        ht, tt = self.relations[relation]
        A = self.adjacency[relation]
        return ht == tt and (A != A.T).nnz == 0

    def num_edges(self):
        if self.kind in ("uni", "multiplex"):
            return sum(m.nnz // 2 for m in self.adjacency.values())
        return sum(m.nnz for m in self.adjacency.values())

    def names_nbytes(self):
        if self.node_names is None:
            return 0
        values = self.node_names.values() if isinstance(self.node_names, dict) else (
            self.node_names if isinstance(self.node_names, tuple) else (self.node_names,))
        return int(sum(np.asarray(v).nbytes for v in values))

    # ------------------------------------------------------------------ mutation (used by LinkPredictor)
    def _set(self, relation, matrix):
        self.adjacency[relation] = canonical(matrix)

    def _resize(self, relation, shape):
        A = self.adjacency[relation]
        if A.shape != shape:
            A = sp.csr_matrix((A.data, A.indices, A.indptr.astype(np.int64)), shape=(A.shape[0], shape[1]))
            if shape[0] > A.shape[0]:
                A = sp.vstack([A, sp.csr_matrix((shape[0] - A.shape[0], shape[1]), dtype=A.dtype)]).tocsr()
            self.adjacency[relation] = canonical(A)
