"""Regressions for exact updates that follow approximate ones, and for the raw and pooled fields of explain()."""

import json

import numpy as np
import pytest

import amethyst as am
from amethyst.cli import main


def assert_matches_fresh(lp):
    """Every built channel equals a from-scratch predictor on the same graph: index, row sums and scores."""
    fresh = am.LinkPredictor(lp.graph, lp.config)
    for relation, direction in list(lp._channels):
        mine, other = lp._channel(relation, direction), fresh._channel(relation, direction)
        for got, want in zip(lp.index_rows(relation, direction), fresh.index_rows(relation, direction)):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(mine.index.rowsum, other.index.rowsum)
        assert (mine.matrix != other.matrix).nnz == 0
        for head in range(mine.matrix.shape[0]):
            np.testing.assert_array_equal(lp.score_row(head, relation, direction),
                                          fresh.score_row(head, relation, direction))


def bipartite_after_approximate_add():
    lp = am.LinkPredictor(am.Graph.from_edges([[0, 0], [1, 1]], kind="bi", num_nodes=8, num_right=3))
    lp.add_edges([[1, 0]], exact=False)  # gives row 0 the analogue 1, but only row 1 is recomputed
    return lp


def test_approximate_add_still_recomputes_only_touched_rows():
    lp = bipartite_after_approximate_add()
    rows, cols, _ = lp.index_rows()
    assert list(zip(rows.tolist(), cols.tolist())) == [(1, 0)]


@pytest.mark.parametrize("edges", [[[2, 2]], np.empty((0, 2), dtype=int)])
def test_exact_add_after_approximate_add_matches_fresh(edges):
    lp = bipartite_after_approximate_add()
    lp.add_edges(edges)
    assert_matches_fresh(lp)


def test_exact_remove_and_add_node_after_approximate_add_match_fresh():
    for update in (lambda lp: lp.remove_edges([[5, 2]]), lambda lp: lp.add_node(8, [[8, 2]]),
                   lambda lp: lp.add_node(3, side="right"), lambda lp: lp.rebuild()):
        lp = bipartite_after_approximate_add()
        update(lp)
        assert_matches_fresh(lp)


@pytest.mark.parametrize("kind", ["typed", "multiplex"])
def test_exact_update_repairs_relations_it_does_not_edit(kind):
    # in each graph a row of relation 0 changes but is outside what the approximate call recomputes
    if kind == "typed":
        graph = am.Graph.from_edges([[0, 0, 0], [1, 1, 0]], {"a": 8, "b": 5}, kind=kind,
                                    relations={0: ("a", "b"), 1: ("a", "b")})
        lp, stale_edge = am.LinkPredictor(graph, "typed-kg").build_all_channels(), [1, 0, 0]
    else:
        lp = am.LinkPredictor(am.Graph.from_edges([[1, 4, 0], [5, 4, 0]], num_nodes=8, kind=kind, relations=[0, 1]))
        stale_edge = [1, 3, 0]
    lp.add_edges([stale_edge], exact=False)
    with pytest.raises(AssertionError):
        assert_matches_fresh(lp)
    lp.add_edges([[6, 4, 1]])
    assert_matches_fresh(lp)


def random_edges(rng, lp, count):
    kind, graph = lp.graph.kind, lp.graph
    relations = [None] if kind in ("uni", "bi") else [int(rng.choice(sorted(graph.adjacency)))]
    n, m = graph.matrix(relations[0]).shape
    edges = np.c_[rng.integers(0, n, count), rng.integers(0, m, count)]
    return edges if relations[0] is None else np.c_[edges, np.full(count, relations[0])]


def add_random_node(rng, lp, exact):
    graph = lp.graph
    if graph.kind == "typed":
        node_type = str(rng.choice(["a", "b"]))
        lp.add_node(graph.num_nodes[node_type], node_type=node_type, exact=exact)
    elif graph.kind == "bi":
        side = str(rng.choice(["left", "right"]))
        node = graph.num_nodes if side == "left" else graph.num_right
        edge = [node, 0] if side == "left" else [0, node]
        lp.add_node(node, [edge], side=side, exact=exact)
    else:
        node = graph.num_nodes
        lp.add_node(node, [[node, 0] if graph.kind == "uni" else [node, 0, 0]], exact=exact)


def random_predictor(rng, kind):
    # sparse enough that exact updates recompute selected rows instead of always rebuilding the whole index
    n, count = 120, 100
    edges = np.c_[rng.integers(0, n, count), rng.integers(0, n, count)]
    if kind == "uni":
        return am.LinkPredictor(am.Graph.from_edges(edges, num_nodes=n), k=4)
    if kind == "bi":
        return am.LinkPredictor(am.Graph.from_edges(edges, num_nodes=n, num_right=n, kind=kind), k=4)
    edges = np.c_[edges, rng.integers(0, 2, count)]
    if kind == "multiplex":
        return am.LinkPredictor(am.Graph.from_edges(edges, num_nodes=n, kind=kind, relations=[0, 1]), k=4)
    graph = am.Graph.from_edges(edges, {"a": n, "b": n}, kind=kind, relations={0: ("a", "b"), 1: ("a", "a")})
    return am.LinkPredictor(graph, "typed-kg", k=4)


@pytest.mark.parametrize("kind", ["uni", "bi", "multiplex", "typed"])
def test_interleaved_approximate_and_exact_updates_match_fresh(kind):
    rng = np.random.default_rng(3)
    lp = random_predictor(rng, kind)
    for step in range(30):
        if step % 5 == 0:
            lp.build_all_channels()  # head channels join part-way through the sequence
        exact = step % 4 == 3
        choice = step % 3
        if choice == 2:
            add_random_node(rng, lp, exact)
        else:
            (lp.add_edges if choice == 0 else lp.remove_edges)(random_edges(rng, lp, 1), exact=exact)
        if exact:
            assert_matches_fresh(lp)
    lp.add_edges(random_edges(rng, lp, 1))
    assert_matches_fresh(lp)


@pytest.mark.parametrize("preset", ["default", "bipartite-auroc", "bipartite-topk"])
def test_explain_reports_raw_and_pooled_evidence(preset):
    # left 0, 1 and 2 share right node 0, so 1 and 2 are analogues of 0; only 1 also links right node 1
    edges = [[0, 0], [1, 0], [2, 0], [1, 1], [2, 2]]
    lp = am.LinkPredictor(am.Graph.from_edges(edges, kind="bi"), preset)
    explanation = lp.explain(0, 1)
    ev = explanation.evidence["h->t"]
    weights = [t.weight for t in explanation.terms] + [t.weight for t in explanation.considered_but_silent]
    positive = sum(t.weight for t in explanation.terms)
    assert ev["w_raw"] == pytest.approx(sum(weights)) and ev["w_plus"] == pytest.approx(positive)
    assert ev["f_raw"] == pytest.approx(positive / sum(weights)) and 0 < ev["f_raw"] < 1
    added = {"default": 1e-9, "bipartite-auroc": 0.0, "bipartite-topk": 1.0}[preset]
    assert ev["den"] == ev["w_raw"] + added
    assert ev["w"] == ev["den"] and ev["f"] == ev["w_plus"] / ev["den"]
    assert ev["c"] == ev["w_raw"] / (ev["w_raw"] + 1)
    assert explanation.score == pytest.approx(ev["f_raw"] * ev["w_raw"] / ev["den"], rel=1e-6)
    if preset == "bipartite-topk":
        assert explanation.score == pytest.approx(ev["f_raw"] * ev["c"], rel=1e-12)


@pytest.mark.parametrize("preset", ["default", "bipartite-auroc", "bipartite-topk"])
def test_explain_with_no_retained_weight(preset):
    lp = am.LinkPredictor(am.Graph.from_edges([[1, 0]], kind="bi", num_nodes=2, num_right=1), preset)
    explanation = lp.explain(0, 0)
    ev = explanation.evidence["h->t"]
    assert (ev["w_plus"], ev["w_raw"], ev["f_raw"], ev["f"], ev["c"]) == (0.0, 0.0, 0.5, 0.0, 0.0)
    assert ev["w"] == ev["den"] > 0 and explanation.score == 0.0


def test_symmetrised_score_is_the_sum_of_both_votes():
    lp = am.LinkPredictor(am.Graph.from_edges([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [1, 3]]))
    explanation = lp.explain(0, 3)
    votes = [ev["f_raw"] * ev["w_raw"] / ev["den"] for ev in explanation.evidence.values()]
    assert len(votes) == 2 and explanation.score == pytest.approx(sum(votes), rel=1e-6)


def test_cli_explain_labels_raw_and_pooled_evidence(tmp_path, capsys):
    path = tmp_path / "edges.csv"
    np.savetxt(path, [[0, 0], [1, 0], [2, 0], [1, 1], [2, 2]], fmt="%d", delimiter=",")
    argv = ["explain", "--edges", str(path), "--kind", "bi", "--preset", "bipartite-topk", "--head", "0", "--tail", "1"]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert main([*argv, "--json"]) == 0
    ev = json.loads(capsys.readouterr().out)["evidence"]["h->t"]
    assert set(ev) == {"w_plus", "w", "f", "c", "w_raw", "f_raw", "den"}
    # confidence-weighted pooling, so the raw and pooled numbers all differ
    assert (f"h->t: raw positive weight {ev['w_plus']:.6g}  raw weight {ev['w_raw']:.6g}  "
            f"raw frequency {ev['f_raw']:.6g}  confidence {ev['c']:.6g}\n"
            f"      pooling denominator {ev['den']:.6g}  "
            f"pooled vote (positive weight / denominator) {ev['f']:.6g}\n") in text
