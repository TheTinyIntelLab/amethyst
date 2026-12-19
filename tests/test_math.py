"""§1.1 math on a hand-built 6-node graph. Expected values are worked out by hand in the comments.

Edges 0-1, 0-2, 1-2, 2-3, 3-4; node 5 isolated.  N(0)={1,2} N(1)={0,2} N(2)={0,1,3} N(3)={2,4} N(4)={3}
d = [2, 2, 3, 2, 1, 0].  Jaccard rows (diag 0):
  0: [0, 1/3, 1/4, 1/3, 0, 0]   1: [1/3, 0, 1/4, 1/3, 0, 0]   2: [1/4, 1/4, 0, 0, 1/3, 0]
  3: [1/3, 1/3, 0, 0, 0, 0]     4: [0, 0, 1/3, 0, 0, 0]       5: 0
"""

import numpy as np
import pytest

import amethyst as am
from amethyst import analogy

EDGES = np.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4]])
J = np.array([[0, 1 / 3, 1 / 4, 1 / 3, 0, 0], [1 / 3, 0, 1 / 4, 1 / 3, 0, 0], [1 / 4, 1 / 4, 0, 0, 1 / 3, 0],
              [1 / 3, 1 / 3, 0, 0, 0, 0], [0, 0, 1 / 3, 0, 0, 0], [0] * 6])


@pytest.fixture
def graph():
    return am.Graph.from_edges(EDGES, num_nodes=6)


def test_jaccard_and_cosine_rows(graph):
    A = graph.matrix()
    deg = analogy.degrees(A)
    assert deg.tolist() == [2, 2, 3, 2, 1, 0]
    S = analogy.similarity_rows(A, np.arange(6), deg, "jaccard")
    np.testing.assert_allclose(S, J, rtol=1e-7)
    mix = analogy.similarity_rows(A, np.arange(6), deg, "cosmix")
    # cos(0,1) = CN / sqrt(d0 d1) = 1/2 ; cos(2,4) = 1/sqrt(3)
    assert mix[0, 1] == pytest.approx(0.35 / 3 + 0.65 / 2, rel=1e-6)
    assert mix[2, 4] == pytest.approx(0.35 / 3 + 0.65 / np.sqrt(3), rel=1e-6)
    self_kept = analogy.similarity_rows(A, np.arange(6), deg, "jaccard", self_in_knn=True)
    assert self_kept[2, 2] == 1 and self_kept[5, 5] == 0  # J_ii = 1 for d > 0, 0 for an isolated node


def test_mean_pool_q1_all(graph):
    lp = am.LinkPredictor(graph, "default", q=1, k=None)
    # F[0,:] = (1/3 A1 + 1/4 A2 + 1/3 A3) / (11/12) = [7, 3, 8, 3, 4, 0] / 11 ;  F[4,:] = A2 = [1, 1, 0, 1, 0, 0]
    F0 = analogy.pool_rows(lp._channel(None).index, graph.matrix(), np.array([0]), lp.config)[0]
    np.testing.assert_allclose(F0, np.array([7, 3, 8, 3, 4, 0]) / 11, rtol=1e-6)
    assert lp.score([[0, 4]])[0] == pytest.approx(4 / 11 + 1, rel=1e-6)  # symmetrised F[0,4] + F[4,0]


def test_topk_keeps_ties_and_q2(graph):
    lp = am.LinkPredictor(graph, "default", q=1, k=1)
    rows, cols, _ = lp.index_rows()
    row0 = cols[rows == 0].tolist()
    assert row0 == [1, 3]  # 1/3 at columns 1 and 3 tie at the k-th value: both kept (> k entries)
    F = analogy.pool_rows(lp._channel(None).index, graph.matrix(), np.arange(6), lp.config)
    np.testing.assert_allclose(F[0], [0.5, 0, 1, 0, 0.5, 0], rtol=1e-6)
    np.testing.assert_array_equal(F[2], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(F[5], np.zeros(6))  # isolated row scores 0
    lp2 = am.LinkPredictor(graph, "default", q=2, k=None)
    F2 = analogy.pool_rows(lp2._channel(None).index, graph.matrix(), np.array([0]), lp2.config)[0]
    assert F2[4] == pytest.approx(16 / 41, rel=1e-6)  # (1/9) / (1/9 + 1/16 + 1/9)


def test_eps_lock_vs_free(graph):
    # q = 40 makes ΣW ~ 1.6e-19 << 1e-9: lock mode turns the mean into ~0, free mode keeps the mean.
    lock = am.LinkPredictor(graph, "default", q=40, k=None)
    free = am.LinkPredictor(graph, "default", q=40, k=None, eps=0)
    assert free.config.eps == "free" and free.config.pool_dtype == np.float64
    F_lock = analogy.pool_rows(lock._channel(None).index, graph.matrix(), np.array([0]), lock.config)[0]
    F_free = analogy.pool_rows(free._channel(None).index, graph.matrix(), np.array([0]), free.config)[0]
    assert F_lock.max() < 1e-9
    np.testing.assert_allclose(F_free, [0.5, 0, 1, 0, 0.5, 0], atol=1e-5)  # (A1 + A3)/2 (the 1/4 term is negligible)
    # an isolated row is 0 in both modes, never NaN
    assert free.score([[5, 5]])[0] == 0 and not np.isnan(free.score_row(5)).any()
    # ordinary weights: the two modes agree to float32 precision
    a = am.LinkPredictor(graph, "default").score([[0, 4], [1, 3]])
    b = am.LinkPredictor(graph, "default", eps=0).score([[0, 4], [1, 3]])
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_cw_score(graph):
    B = am.Graph.from_edges(np.array([[0, 0], [0, 1], [1, 1], [2, 1], [2, 2]]), 3, kind="bi", num_right=3)
    lp = am.LinkPredictor(B, "bipartite-topk")
    # left 0: N={0,1}; left 1: N={1}; left 2: N={1,2}. J(0,1)=1/2, J(0,2)=1/3. q=2: w = 1/4, 1/9.
    # CW(0, 2) = (w * A[:, 2]) / (Σw + 1) = (1/9) / (1/4 + 1/9 + 1)
    # S (and so 1/3) is float32 as locked; W and pooling are float64
    j = float(np.float32(1 / 3))
    assert lp.score([[0, 2]])[0] == pytest.approx(j**2 / (0.25 + j**2 + 1), rel=1e-12)


def test_pooled_sums_keep_exact_ties(monkeypatch):
    """Exact-tie rule: two index rows hold the same weights in a different order. Summed in float32 the order matters
    ((1 + 2^-24) + 2^-24 = 1 but (2^-24 + 2^-24) + 1 = 1 + 2^-23), which broke exact ties of the locks (A9, A1).
    Pooling accumulates in float64 and rounds once at the end, so the tie survives and both rows score the same."""
    import scipy.sparse as sp

    from amethyst.presets import get_preset

    config = get_preset("default")
    tiny = np.float32(2.0 ** -24)
    # rows 0 and 1 hold the weights {1, tiny, tiny} on analogues 2, 3, 4 in opposite order; analogues 2 and 4 carry
    # the evidence, so both rows have numerator 1 + tiny and row sum 1 + 2 tiny: mathematically the same score
    W = sp.csr_matrix((np.array([1, tiny, tiny, tiny, tiny, 1], np.float32), np.array([2, 3, 4, 2, 3, 4]),
                       np.array([0, 3, 6, 6, 6, 6])), shape=(5, 5))
    A = sp.csr_matrix(np.array([[0, 0], [0, 0], [1, 0], [0, 0], [1, 0]], np.float32))

    def pooled(mode):
        monkeypatch.setattr(analogy, "POOL_ACCUMULATE", mode)
        index = analogy.KnnIndex(W, analogy.row_sums(W.indptr, W.data, config.sum_dtype))
        return analogy.pool_rows(index, A, np.array([0, 1]), config)[:, 0]

    exact = pooled("float64")
    assert exact.dtype == np.float32
    assert exact[0] == exact[1]  # the tie is kept
    # the locked tie rule then gives the half rank: 1 + #(neg > pos) + 0.5 #(neg == pos)
    from amethyst.metrics import rank_ties

    assert rank_ties(exact[:1], exact[1:][None, :])[0] == 1.5
    broken = pooled("preset")  # float32 accumulation: the row sums come out 1 and 1 + 2^-23
    assert broken[0] != broken[1]
