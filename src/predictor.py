"""`LinkPredictor`: fit-free analogy link prediction (ENGINEERING_SPEC §1–§3, §6).

    lp = LinkPredictor(graph, preset="default", **overrides)
    lp.score(pairs)            uni/bi: (n, 2); multiplex/typed: (n, 3) = (head, tail, relation)
    lp.rank(head, k=20)        [(tail, score)] sorted by score desc, ties by node id
    lp.explain(head, tail)     Explanation; Σ term.contribution == score
    lp.add_node / add_edges / remove_edges   incremental updates; with exact=True (default) == a full rebuild
    lp.memory_bytes(), lp.params (always 0)

Channels: each adjacency the scorer reads is a *channel* with its own kNN index. uni/bi: one channel. multiplex:
one per relation. typed: per relation a "tail" channel on A_r (tail-corruption queries, rows = head type) and,
for relations that are not symmetrised, a "head" channel on A_rᵀ (head-corruption queries), built on first use.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from amethyst import analogy
from amethyst.analogy import F64, build_index, canonical, gather, pool_column, pool_rows, replace_rows
from amethyst.graph import Graph, _as_int, _as_int_array
from amethyst.presets import get_preset

DIRECTIONS = ("tail", "head")


def _as_limit(value, what):
    """A result limit: None (no limit) or a non-negative integer. Negative values would slice from the end."""
    if value is None:
        return None
    number = _as_int(value, what)
    if number < 0:
        raise ValueError(f"{what} must be non-negative or None, got {value!r}")
    return number


@dataclass
class Channel:
    matrix: sp.csr_matrix      # left adjacency the index and pooling read
    index: analogy.KnnIndex
    sym: bool                  # score = F[h, t] + F[t, h]
    # sorted index rows that approximate updates may have left out of date; the next exact update recomputes them
    stale: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


@dataclass(frozen=True)
class Term:
    direction: str             # "h->t": analogues of the head; "t->h": analogues of the tail
    analogue: int
    name: object
    similarity: float          # S[query, analogue]
    weight: float              # w = S^q after the kNN cut
    has_edge: int              # A[analogue, target]
    contribution: float        # w * A[analogue, target] / den
    is_self: bool = False


@dataclass
class Explanation:
    head: int
    tail: int
    relation: object
    direction: str
    preset: str
    dtype: str
    score: float
    terms: list = field(default_factory=list)
    considered_but_silent: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def total(self):
        return float(sum(t.contribution for t in self.terms))


class LinkPredictor:
    params = 0  # learned parameters; always reported next to memory_bytes()["total"]

    def __init__(self, graph, preset="default", **overrides):
        if not isinstance(graph, Graph):
            raise TypeError("graph must be an amethyst.Graph (use Graph.from_edges)")
        self.config = get_preset(preset).override(**overrides)
        if graph.kind not in self.config.kinds:
            raise ValueError(f"preset {self.config.id!r} is defined for {self.config.kinds} graphs, not {graph.kind!r}")
        self.graph = graph.copy()
        self._channels = {}
        self._grown = {}
        self.rebuild()

    # ------------------------------------------------------------------ channels
    def _relations(self):
        return [None] if self.graph.kind in ("uni", "bi") else sorted(self.graph.adjacency)

    def _sym(self, relation):
        kind, sym = self.graph.kind, self.config.sym
        if kind in ("uni", "multiplex"):
            return sym == "yes"
        if kind == "typed":
            return sym == "same-type" and self.graph.is_same_type_symmetric(relation)
        return False

    def _channel_matrix(self, relation, direction):
        A = self.graph.matrix(relation)
        if direction == "head":
            return canonical(A.T.tocsr())
        return A

    def _build_channel(self, relation, direction):
        matrix = self._channel_matrix(relation, direction)
        return Channel(matrix, build_index(matrix, self.config), self._sym(relation))

    def rebuild(self):
        """(Re)build every tail channel from scratch; head channels are rebuilt on next use."""
        self._channels = {(r, "tail"): self._build_channel(r, "tail") for r in self._relations()}

    def _channel(self, relation, direction="tail"):
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be 'tail' or 'head', got {direction!r}")
        if self.graph.kind in ("uni", "bi"):
            if relation is not None:
                raise ValueError(f"{self.graph.kind} graphs take no relation")
            if direction != "tail":
                raise ValueError("direction='head' applies to typed graphs only")
        elif relation is None:
            raise ValueError(f"{self.graph.kind} graphs need a relation id")
        relation = None if relation is None else _as_int(relation, "relation id")
        if self.graph.kind == "multiplex" and direction == "head":
            direction = "tail"  # undirected per relation
        tail = self._channels.get((relation, "tail"))
        if tail is None:
            raise ValueError(f"unknown relation {relation!r}")
        if direction == "tail" or tail.sym:
            return tail
        key = (relation, "head")
        if key not in self._channels:
            self._channels[key] = self._build_channel(relation, "head")
        return self._channels[key]

    # ------------------------------------------------------------------ input checks
    def _split_pairs(self, pairs, relation):
        P = np.asarray(pairs)
        if P.ndim == 1 and P.size in (2, 3):
            P = P[None, :]
        if P.ndim != 2 or P.shape[1] not in (2, 3):
            raise ValueError(f"pairs must have shape (n, 2) or (n, 3), got {P.shape}")
        if P.size and not np.issubdtype(P.dtype, np.integer):
            if not np.all(np.mod(P, 1) == 0):
                raise ValueError("pairs must hold integer node ids")
        P = P.astype(np.int64)
        if (P < 0).any():
            raise ValueError("node ids must be non-negative")
        if self.graph.kind in ("uni", "bi"):
            if P.shape[1] != 2 or relation is not None:
                raise ValueError(f"{self.graph.kind} graphs take (n, 2) pairs and no relation")
            return P[:, 0], P[:, 1], np.full(len(P), -1)
        if P.shape[1] == 3:
            if relation is not None:
                raise ValueError("give the relation either as a third column or as relation=, not both")
            return P[:, 0], P[:, 1], P[:, 2]
        if relation is None:
            raise ValueError(f"{self.graph.kind} graphs need (n, 3) pairs or relation=")
        return P[:, 0], P[:, 1], np.full(len(P), _as_int(relation, "relation id"))

    @staticmethod
    def _check_range(ids, size, what):
        if len(ids):
            low, high = int(ids.min()), int(ids.max())
            if low < 0 or high >= size:
                raise ValueError(f"{what} id {low if low < 0 else high} out of range (size {size})")

    # ------------------------------------------------------------------ scoring
    def _channel_scores(self, channel, heads, tails):
        """direction-local scores: heads index the channel's left side, tails its columns."""
        self._check_range(heads, channel.matrix.shape[0], "query")
        self._check_range(tails, channel.matrix.shape[1], "target")
        F = gather(channel.index, channel.matrix, heads, tails, self.config)
        if channel.sym:
            F = F + gather(channel.index, channel.matrix, tails, heads, self.config)
        return F

    def score(self, pairs, relation=None, direction="tail"):
        """Scores for (head, tail[, relation]) pairs. direction='head' (typed only): head-corruption scoring, which
        reads A_rᵀ — the score of `head` as a candidate head for the known `tail`."""
        heads, tails, rels = self._split_pairs(pairs, relation)
        out = np.empty(len(heads), dtype=self.config.pool_dtype)
        for r in np.unique(rels):
            m = rels == r
            channel = self._channel(None if r < 0 else int(r), direction)
            query, target = (heads[m], tails[m]) if direction == "tail" or channel.sym else (tails[m], heads[m])
            out[m] = self._channel_scores(channel, query, target)
        return out

    def score_row(self, head, relation=None, direction="tail"):
        """Scores of `head` against every candidate (one full row): F[h, :] (+ F[:, h] when symmetrised)."""
        channel = self._channel(relation, direction)
        head = _as_int(head, "query id")
        self._check_range(np.array([head]), channel.matrix.shape[0], "query")
        row = pool_rows(channel.index, channel.matrix, np.array([head]), self.config)[0]
        if channel.sym:
            row = row + pool_column(channel.index, channel.matrix, head, self.config)
        return row

    def rank(self, head, k=20, relation=None, exclude_known=True, direction="tail"):
        """Top-k candidates for `head` as [(candidate, score)], score desc, ties broken by candidate id.
        k=None returns every candidate; a negative or fractional k raises ValueError."""
        channel = self._channel(relation, direction)
        head, k = _as_int(head, "query id"), _as_limit(k, "k")
        row = self.score_row(head, relation, direction)
        candidates = np.arange(len(row))
        keep = np.ones(len(row), dtype=bool)
        if exclude_known:
            M = channel.matrix
            keep[M.indices[M.indptr[head]:M.indptr[head + 1]]] = False
        if self.graph.kind in ("uni", "multiplex") or self._same_type(relation):
            keep[head] = False  # never recommend the self-pair
        candidates, row = candidates[keep], row[keep]
        order = np.lexsort((candidates, -row.astype(F64)))[:k]
        return [(int(candidates[i]), float(row[i])) for i in order]

    def _same_type(self, relation):
        if self.graph.kind != "typed":
            return False
        ht, tt = self.graph.relations[int(relation)]
        return ht == tt

    # ------------------------------------------------------------------ explain (§2)
    def _name(self, node, side):
        names = self.graph.node_names
        if names is None:
            return None
        if isinstance(names, tuple):
            names = names[0 if side == "left" else 1]
        elif isinstance(names, dict):
            names = names.get(side)
            if names is None:
                return None
        return names[node] if node < len(names) else None  # nodes added after construction may be unnamed

    def _direction_terms(self, channel, query, target, label, deg, side="left"):
        idx = channel.index
        lo, hi = idx.W.indptr[query], idx.W.indptr[query + 1]
        analogues = idx.W.indices[lo:hi].astype(np.int64)
        weights = idx.W.data[lo:hi]
        den = analogy.denominators(idx.rowsum[[query]], self.config)[0]
        M = channel.matrix
        has_edge = np.asarray(M[analogues, target].toarray() if len(analogues) else np.zeros((0, 1))).ravel()
        has_edge = (has_edge > 0).astype(int)
        similarity = analogy.similarity_rows(M, np.array([query]), deg, self.config.sim,
                                             self.config.self_in_knn)[0] if len(analogues) else np.zeros(0)
        terms, silent = [], []
        for n, w, e in zip(analogues.tolist(), weights.tolist(), has_edge.tolist()):
            term = Term(label, n, self._name(n, side), float(similarity[n]), float(w), int(e),
                        float(np.float64(w) * e / np.float64(den)), is_self=(n == query))
            (terms if e else silent).append(term)
        w_plus = float(np.sum(weights.astype(F64) * has_edge))
        w_total = float(np.sum(weights.astype(F64)))
        if self.config.pool == "cw":
            w_den = w_total + 1.0
        elif self.config.eps == "free":
            w_den = max(w_total, analogy.FREE_FLOOR)
        else:
            w_den = w_total + analogy.LOCK_EPS
        evidence = dict(w_plus=w_plus, w=w_den, f=w_plus / w_den, c=w_total / (w_total + 1.0),
                        w_raw=w_total, f_raw=w_plus / w_total if w_total > 0 else 0.5, den=w_den)
        return terms, silent, evidence

    def explain(self, head, tail, relation=None, top=None, direction="tail"):
        """Per-analogue decomposition of score(head, tail), a similarity-weighted neighbour vote.

        With top=None (the default), terms holds every supporting analogue and their contributions sum to score within
        a relative tolerance of 1e-6 (float32) or 1e-12 (float64). top=n returns only the n largest terms. score is
        still the complete score, so total(), which adds up the returned terms, can be smaller. top does not cut
        considered_but_silent (retained analogues without the edge) or evidence.

        evidence holds one dict per direction, computed over every retained analogue of that direction:
            w_plus  raw positive weight: the retained weight of analogues that have the edge
            w_raw   raw retained weight: the sum of all retained weights, nothing added
            f_raw   raw positive frequency w_plus / w_raw; 0.5 (no evidence either way) when w_raw == 0
            c       confidence w_raw / (w_raw + 1)
            den     pooling denominator: w_raw + 1e-9 (eps "lock"), max(w_raw, 1e-300) (eps "free") or
                    w_raw + 1 (confidence-weighted pooling)
            w, f    older names kept for compatibility: w is den (not w_raw), f is the vote w_plus / den (not f_raw)

        Each direction adds its vote w_plus / den = f_raw * w_raw / den to score, and a symmetrised relation adds the
        two votes; this holds within the tolerance above. Mean pooling has den close to w_raw, so the vote is close to
        f_raw unless w_raw is tiny. Confidence-weighted pooling makes the vote f_raw * c. With w_raw == 0 (no
        analogue retained) f_raw is 0.5 by convention, while c, the vote and that direction's score are 0.

        direction="head" on a relation that is not symmetrised explains from the tail's analogues, so its terms and
        evidence are labelled "t->h"."""
        head, tail, top = _as_int(head, "head id"), _as_int(tail, "tail id"), _as_limit(top, "top")
        channel = self._channel(relation, direction)  # validates relation before int(relation) below
        relation = None if relation is None else int(relation)
        triple = [head, tail] if self.graph.kind in ("uni", "bi") else [head, tail, relation]
        score = float(self.score(np.array([triple]), direction=direction)[0])
        reverse = direction == "head" and not channel.sym
        query, target = (tail, head) if reverse else (head, tail)
        label = "t->h" if reverse else "h->t"
        # reverse analogues are tail-type nodes: they take the right-side names when the relation crosses types
        side = "right" if reverse and self.graph.kind == "typed" and not self._same_type(relation) else "left"
        deg = analogy.degrees(channel.matrix)
        terms, silent, evidence = self._direction_terms(channel, query, target, label, deg, side)
        evidence = {label: evidence}
        if channel.sym:
            t2, s2, e2 = self._direction_terms(channel, target, query, "t->h", deg)
            terms += t2
            silent += s2
            evidence["t->h"] = e2
        terms.sort(key=lambda t: (-t.contribution, t.direction, t.analogue))
        terms = terms[:top]
        return Explanation(head, tail, relation, direction, self.config.id, self.config.pool_dtype.name, score,
                           terms, silent, evidence)

    # ------------------------------------------------------------------ incremental updates (§3)
    def _affected(self, matrix_union, touched):
        """R = touched ∪ {x : (M Mᵀ)[x, touched] > 0}: every left row whose S row can change."""
        n = matrix_union.shape[0]
        indicator = np.zeros(n, dtype=np.float64)
        indicator[list(touched)] = 1.0
        M = matrix_union.astype(np.float64)
        reach = M @ (M.T @ indicator)
        rows = np.flatnonzero(reach > 0)
        return np.union1d(rows, np.fromiter(touched, dtype=np.int64))

    def _update_channel(self, key, new_matrix, touched, exact):
        channel = self._channels[key]
        old_matrix = channel.matrix
        n_left = new_matrix.shape[0]
        k = self.config.k
        # the kNN cut is on W's columns (= left nodes); if growth switches truncation on, every row changes
        regime_flip = k is not None and ((k >= channel.index.W.shape[1]) != (k >= n_left))
        if old_matrix.shape != new_matrix.shape:
            pad = sp.csr_matrix((old_matrix.data, old_matrix.indices, old_matrix.indptr.astype(np.int64)),
                                shape=(old_matrix.shape[0], new_matrix.shape[1]))
            if n_left > pad.shape[0]:
                pad = sp.vstack([pad, sp.csr_matrix((n_left - pad.shape[0], pad.shape[1]))]).tocsr()
            old_matrix = pad
        union = canonical(old_matrix + new_matrix)
        affected = self._affected(union, touched)
        if exact:
            rows = np.union1d(affected, channel.stale)
        else:
            rows = np.unique(np.r_[np.fromiter(touched, dtype=np.int64),
                                   union[list(touched)].indices if new_matrix.shape[0] == new_matrix.shape[1] else []])
        stale = np.zeros(0, np.int64)
        if regime_flip or (exact and len(rows) > 0.25 * n_left):
            index = build_index(new_matrix, self.config)
        else:
            index = replace_rows(channel.index, new_matrix, rows, self.config)
            if not exact:  # every row that could have changed and was not recomputed, now or earlier
                stale = np.setdiff1d(np.union1d(channel.stale, affected), rows)
        self._channels[key] = Channel(new_matrix, index, channel.sym, stale)
        return len(rows)

    def _apply(self, edges, add, exact=True, grow=None, new_shapes=None):
        """Insert or delete edges, then refresh affected index rows of every channel that reads them."""
        kind = self.graph.kind
        width = 2 if kind in ("uni", "bi") else 3
        edges = np.asarray(edges)
        if edges.shape == (width,):
            edges = edges[None, :]
        E = _as_int_array(edges, width)
        groups = {None: E} if width == 2 else {r: E[E[:, 2] == r] for r in np.unique(E[:, 2])}
        for r, group in groups.items():
            old_shape = self.graph.matrix(r).shape
            n, m = new_shapes.get(r, old_shape) if new_shapes else old_shape
            self._check_range(group[:, 0], n, "head")
            self._check_range(group[:, 1], m, "tail")
            if grow:
                h, t = old_shape
                incident = ((n > h) & (group[:, 0] == h)) | ((m > t) & (group[:, 1] == t))
                if not incident.all():
                    raise ValueError("every edge given to add_node must include the new node")
        if grow:
            grow()
        relations = groups if width == 2 else sorted(set(groups) | set(self._grown))
        stats = {}
        for r in relations:
            Er = groups.get(r, E[:0])
            A = self.graph.matrix(r)
            if kind in ("uni", "multiplex"):
                Er = Er[Er[:, 0] != Er[:, 1]]
                rows_, cols_ = np.r_[Er[:, 0], Er[:, 1]], np.r_[Er[:, 1], Er[:, 0]]
            else:
                rows_, cols_ = Er[:, 0], Er[:, 1]
            delta = analogy.binary_csr(rows_, cols_, A.shape)
            if add:
                newA = canonical(A + delta)
            else:
                newA = A.copy().tolil()
                newA[rows_, cols_] = 0
                newA = canonical(newA.tocsr())
            was_sym = self._channels[(r, "tail")].sym
            self.graph._set(r, newA)
            if kind == "typed" and self._sym(r) != was_sym:
                # symmetric status changed: the scoring rule changes, rebuild this relation's channels
                self._channels[(r, "tail")] = self._build_channel(r, "tail")
                self._channels.pop((r, "head"), None)
                stats[r] = "rebuilt (symmetric status changed)"
                continue
            touched_tail = set(rows_.tolist()) | self._grown_rows(r, "tail")
            stats[r] = self._update_channel((r, "tail"), newA, touched_tail, exact)
            if (r, "head") in self._channels:
                touched_head = set(cols_.tolist()) | self._grown_rows(r, "head")
                self._update_channel((r, "head"), canonical(newA.T.tocsr()), touched_head, exact)
        self._grown = {}
        if exact:
            # relations and head channels this call did not update can still hold rows from an approximate edit
            for key, channel in list(self._channels.items()):
                if channel.stale.size:
                    self._update_channel(key, channel.matrix, set(), exact=True)
        return stats

    def _grown_rows(self, relation, direction):
        return set(self._grown.get(relation, {}).get(direction, ()))

    def add_edges(self, edges, exact=True):
        """Insert edges ((m, 2) or (m, 3) with relation ids).

        exact=True matches a full rebuild of the whole predictor: it also repairs rows that earlier approximate calls
        left out of date, in every relation and direction. exact=False is approximate and can miss affected analogue
        rows; they stay out of date until the next exact call or rebuild().
        """
        return self._apply(edges, True, exact)

    def remove_edges(self, edges, exact=True):
        """Delete edges; same exactness contract as add_edges."""
        return self._apply(edges, False, exact)

    def add_node(self, node, edges=(), exact=True, side="left", node_type=None):
        """Append a node (id must equal the current count on its side) and its edges.

        uni / multiplex: `node` == num_nodes. bi: side="left" (new row of A) or "right" (new column).
        typed: node_type names the type; every relation with that head type gains a row, tail type a column."""
        kind = self.graph.kind
        node = _as_int(node, "node id")
        grown = {}
        new_shapes = {}
        if kind in ("uni", "multiplex"):
            expected = self.graph.num_nodes
            if node != expected:
                raise ValueError(f"new node id must be {expected}")
            new_shapes = dict.fromkeys(self._relations(), (expected + 1, expected + 1))

            def grow():
                self.graph.num_nodes = expected + 1
                for r in self._relations():
                    self.graph._resize(r, (expected + 1, expected + 1))
                    grown.setdefault(r, {})["tail"] = [node]
        elif kind == "bi":
            if side not in ("left", "right"):
                raise ValueError("side must be 'left' or 'right'")
            expected = self.graph.num_nodes if side == "left" else self.graph.num_right
            if node != expected:
                raise ValueError(f"new {side} node id must be {expected}")
            n, m = self.graph.matrix().shape
            new_shapes[None] = (n + (side == "left"), m + (side == "right"))

            def grow():
                n, m = self.graph.num_nodes, self.graph.num_right
                if side == "left":
                    self.graph.num_nodes = n + 1
                    self.graph._resize(None, (n + 1, m))
                    grown[None] = {"tail": [node]}
                else:
                    self.graph.num_right = m + 1
                    self.graph._resize(None, (n, m + 1))
        else:
            if node_type not in self.graph.num_nodes:
                raise ValueError(f"node_type must be one of {sorted(self.graph.num_nodes)}")
            expected = self.graph.num_nodes[node_type]
            if node != expected:
                raise ValueError(f"new {node_type} id must be {expected}")
            for r, (ht, tt) in self.graph.relations.items():
                if node_type in (ht, tt):
                    n, m = self.graph.matrix(r).shape
                    new_shapes[r] = (n + (ht == node_type), m + (tt == node_type))

            def grow():
                self.graph.num_nodes[node_type] = expected + 1
                for r, (ht, tt) in self.graph.relations.items():
                    if node_type in (ht, tt):
                        A = self.graph.matrix(r)
                        shape = (A.shape[0] + (ht == node_type), A.shape[1] + (tt == node_type))
                        self.graph._resize(r, shape)
                        entry = grown.setdefault(r, {})
                        if ht == node_type:
                            entry["tail"] = [node]
                        if tt == node_type:
                            entry["head"] = [node]
        def grow_and_mark():
            grow()
            self._grown = grown
        return self._apply(edges, True, exact, grow=grow_and_mark, new_shapes=new_shapes)

    # ------------------------------------------------------------------ size accounting (§6)
    def build_all_channels(self):
        """Build every channel score/rank can read: the tail channel of each relation and, for typed graphs, the head
        channel of each relation that is not symmetrised (head channels are otherwise built on first use)."""
        if self.graph.kind == "typed":
            for relation in self._relations():
                self._channel(relation, "head")
        return self

    def memory_bytes(self):
        """Bytes of exactly the arrays score/rank read in BOTH query directions: adjacency CSR, kNN CSR, row sums and
        node names of every channel (typed graphs: tail + head channels; head channels not built yet are built first,
        so the count does not depend on which queries ran before)."""
        self.build_all_channels()
        return self._memory_now()

    def _memory_now(self):
        adjacency = knn = sums = 0
        for ch in self._channels.values():
            M = ch.matrix
            adjacency += M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
            knn += ch.index.W.data.nbytes + ch.index.W.indices.nbytes + ch.index.W.indptr.nbytes
            sums += ch.index.rowsum.nbytes
        names = self.graph.names_nbytes()
        return dict(adjacency=int(adjacency), knn_index=int(knn), row_sums=int(sums), names=int(names),
                    total=int(adjacency + knn + sums + names), dtype=self.config.pool_dtype.name,
                    channels=len(self._channels))

    def index_rows(self, relation=None, direction="tail"):
        """The kNN index of one channel as (rows, cols, weights) COO arrays (for tests and inspection)."""
        W = self._channel(relation, direction).index.W.tocoo()
        order = np.lexsort((W.col, W.row))
        return W.row[order], W.col[order], W.data[order]

    def __repr__(self):
        mem = self._memory_now()  # channels built so far; repr never builds
        return (f"LinkPredictor(preset={self.config.id!r}, kind={self.graph.kind!r}, params=0, "
                f"memory={mem['total'] / 2**20:.1f} MiB)")
