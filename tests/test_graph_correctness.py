"""Regressions for graph construction, query validation, edge-list reading and explanation labels."""

import numpy as np
import pytest

import amethyst as am
from amethyst.cli import load_graph, main

EDGES = np.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4]])


@pytest.mark.parametrize("relations", [[0], []])
def test_multiplex_rejects_undeclared_relations(relations):
    with pytest.raises(ValueError, match="not in `relations`"):
        am.Graph.from_edges([[0, 1, 1]], kind="multiplex", relations=relations)


def test_multiplex_keeps_declared_empty_and_inferred_relations():
    declared = am.Graph.from_edges([[0, 1, 1]], kind="multiplex", relations=[1, 0])
    assert list(declared.relations) == [0, 1]
    assert declared.matrix(0).nnz == 0 and declared.num_edges() == 1
    assert list(am.Graph.from_edges([[0, 1, 1]], kind="multiplex").relations) == [1]


@pytest.mark.parametrize("head", [-1, -6, 6])
def test_node_queries_reject_out_of_range_ids(head):
    lp = am.LinkPredictor(am.Graph.from_edges(EDGES, num_nodes=6))
    for query in (lp.score_row, lp.rank):
        with pytest.raises(ValueError, match=f"query id {head} out of range"):
            query(head)
    with pytest.raises(ValueError):
        lp.explain(head, 1)
    with pytest.raises(ValueError):
        lp.score([[head, 1]])


@pytest.mark.parametrize("direction", ["tail", "head"])
def test_typed_queries_reject_negative_ids(direction):
    graph = am.Graph.from_edges([[0, 0, 0], [1, 1, 0]], {"a": 2, "b": 3}, kind="typed", relations={0: ("a", "b")})
    lp = am.LinkPredictor(graph, "typed-kg")
    with pytest.raises(ValueError, match="query id -1 out of range"):
        lp.rank(-1, relation=0, direction=direction)


@pytest.mark.parametrize("kind", ["typed", "multiplex"])
@pytest.mark.parametrize("direction", ["tail", "head"])
def test_explain_without_relation_raises_value_error(kind, direction):
    if kind == "typed":
        graph = am.Graph.from_edges([[0, 0, 0], [1, 1, 0]], {"a": 2, "b": 3}, kind=kind, relations={0: ("a", "b")})
        lp = am.LinkPredictor(graph, "typed-kg")
    else:
        lp = am.LinkPredictor(am.Graph.from_edges([[0, 1, 0], [1, 2, 0]], kind=kind))
    with pytest.raises(ValueError, match=f"{kind} graphs need a relation id"):
        lp.explain(0, 1, direction=direction)


@pytest.mark.parametrize("argv", [["rank", "--head", "-1"], ["rank", "--head", "6"],
                                  ["explain", "--head", "-1", "--tail", "1"], ["explain", "--head", "0", "--tail", "-1"]])
def test_cli_rejects_bad_node_ids_cleanly(tmp_path, capsys, argv):
    path = tmp_path / "edges.csv"
    np.savetxt(path, EDGES, fmt="%d", delimiter=",")
    with pytest.raises(SystemExit) as stopped:
        main([*argv, "--edges", str(path), "--num-nodes", "6", "--json"])
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert out == "" and "error:" in err and "Traceback" not in err


@pytest.mark.parametrize("kind", ["uni", "multiplex"])
@pytest.mark.parametrize("container", [list, np.array])
def test_explain_after_add_node_keeps_known_labels(kind, container):
    names = container(["n0", "n1", "n2", "n3", "n4", "n5"])
    original = list(names)
    relation = 0 if kind == "multiplex" else None
    edges = np.c_[EDGES, np.zeros(len(EDGES), dtype=int)] if kind == "multiplex" else EDGES
    lp = am.LinkPredictor(am.Graph.from_edges(edges, num_nodes=6, kind=kind, node_names=names))
    lp.add_node(6, [[6, 1, 0], [6, 2, 0]] if kind == "multiplex" else [[6, 1], [6, 2]])

    explanation = lp.explain(0, 3, relation=relation)
    labels = {t.analogue: t.name for t in explanation.terms + explanation.considered_but_silent}
    assert 6 in labels and labels[6] is None
    assert any(node < 6 for node in labels)
    assert all(name == original[node] for node, name in labels.items() if node < 6)
    assert list(names) == original


def test_explain_after_adding_bipartite_left_node_keeps_left_labels():
    left, right = ["l0", "l1"], ["r0", "r1", "r2"]
    graph = am.Graph.from_edges([[0, 0], [1, 0], [1, 1]], 2, kind="bi", num_right=3, node_names=(left, right))
    lp = am.LinkPredictor(graph)
    lp.add_node(2, [[2, 0], [2, 1]])
    explanation = lp.explain(0, 1)
    labels = {t.analogue: t.name for t in explanation.terms + explanation.considered_but_silent}
    assert labels == {1: "l1", 2: None}
    assert left == ["l0", "l1"] and right == ["r0", "r1", "r2"]


A_NAMES, B_NAMES = ["a0", "a1"], ["b0", "b1", "b2"]


def _typed(names, head_type="a", tail_type="b", edges=((0, 0), (0, 1), (1, 1))):
    graph = am.Graph.from_edges([[h, t, 0] for h, t in edges], {"a": 2, "b": 3}, kind="typed",
                                relations={0: (head_type, tail_type)}, node_names=names)
    return am.LinkPredictor(graph, "typed-kg")


@pytest.mark.parametrize("names", [(A_NAMES, B_NAMES), {"left": A_NAMES, "right": B_NAMES}])
@pytest.mark.parametrize("direction, label, side_names", [("tail", "h->t", A_NAMES), ("head", "t->h", B_NAMES)])
def test_typed_explanation_labels_and_names_the_side_it_reads(names, direction, label, side_names):
    lp = _typed(names)
    explanation = lp.explain(0, 1, relation=0, direction=direction)
    terms = explanation.terms + explanation.considered_but_silent
    assert explanation.terms and set(explanation.evidence) == {label}
    assert {t.direction for t in terms} == {label}
    assert all(t.name == side_names[t.analogue] for t in terms)
    query = 0 if direction == "tail" else 1
    assert [t.analogue for t in terms if t.is_self] == [query]
    assert (explanation.head, explanation.tail, explanation.direction) == (0, 1, direction)
    assert explanation.score == lp.score([[0, 1, 0]], direction=direction)[0]
    np.testing.assert_allclose(explanation.total(), explanation.score, rtol=1e-6)


def test_directed_same_type_reverse_explanation_keeps_that_types_names():
    lp = _typed((A_NAMES, B_NAMES), tail_type="a", edges=((0, 1),))
    explanation = lp.explain(0, 1, relation=0, direction="head")
    assert explanation.terms and set(explanation.evidence) == {"t->h"}
    assert all(t.direction == "t->h" and t.name == A_NAMES[t.analogue] for t in explanation.terms)


@pytest.mark.parametrize("direction", ["tail", "head"])
def test_symmetrised_typed_explanation_keeps_both_directions(direction):
    lp = _typed((A_NAMES, B_NAMES), tail_type="a", edges=((0, 1), (1, 0)))
    explanation = lp.explain(0, 1, relation=0, direction=direction)
    assert set(explanation.evidence) == {"h->t", "t->h"}
    assert all(t.name == A_NAMES[t.analogue] for t in explanation.terms + explanation.considered_but_silent)
    np.testing.assert_allclose(explanation.total(), explanation.score, rtol=1e-6)


@pytest.mark.parametrize("filename, content", [
    ("e.csv", "0,1,7\n1,2,9\n"), ("e.txt", "0 1 7\n"), ("e.tsv", "0\t1\t0.5\n"), ("e.csv", "0\n1\n"),
    ("e.csv", "0,1\n1,2,9\n"), ("e.csv", "0,1.5\n"), ("e.txt", "0 1.0\n"), ("e.csv", "head,tail\n0,1\n"),
])
def test_malformed_text_edges_are_rejected(tmp_path, capsys, filename, content):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="expected two integer columns"):
        load_graph(path, "uni")
    with pytest.raises(SystemExit) as stopped:
        main(["rank", "--edges", str(path), "--head", "0"])
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert out == "" and "expected two integer columns" in err and "Traceback" not in err


@pytest.mark.parametrize("filename, content", [
    ("e.csv", "0,1\n1, 2\n"), ("e.txt", "# comment\n0 1\n1   2\n"), ("e.tsv", "0\t1\n1\t2\n"),
])
@pytest.mark.parametrize("kind", ["uni", "bi"])
def test_two_column_text_edges_load(tmp_path, filename, content, kind):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8", newline="\n")
    assert load_graph(path, kind).num_edges() == 2


@pytest.mark.filterwarnings("ignore:loadtxt")
def test_empty_text_edge_list_still_loads(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text("", encoding="utf-8")
    assert load_graph(path, "uni", num_nodes=3).num_edges() == 0


def _uni():
    return am.LinkPredictor(am.Graph.from_edges(EDGES, num_nodes=6))


@pytest.mark.parametrize("bad", [0.5, np.float32(1.5), float("nan"), float("inf")])
def test_scalar_ids_are_never_truncated(bad):
    lp = _uni()
    for query in (lambda: lp.score_row(bad), lambda: lp.rank(bad), lambda: lp.explain(bad, 3),
                  lambda: lp.explain(0, bad), lambda: lp.add_node(bad, [[6, 1]])):
        with pytest.raises(ValueError, match="id must be an integer"):
            query()
    assert lp.graph.num_nodes == 6


@pytest.mark.parametrize("kind", ["multiplex", "typed"])
def test_fractional_relation_ids_are_rejected(kind):
    lp = _typed(None) if kind == "typed" else am.LinkPredictor(am.Graph.from_edges([[0, 1, 0], [1, 2, 0]], kind=kind))
    for query in (lambda: lp.score_row(0, relation=0.5), lambda: lp.rank(0, relation=0.5),
                  lambda: lp.explain(0, 1, relation=0.5), lambda: lp.score([[0, 1]], relation=0.5)):
        with pytest.raises(ValueError, match="relation id must be an integer"):
            query()
    assert lp.rank(0, relation=np.float64(0)) == lp.rank(0, relation=0)
    np.testing.assert_array_equal(lp.score([[0, 1]], relation=0.0), lp.score([[0, 1, 0]]))
    explanation = lp.explain(0, 1, relation=0.0)
    assert explanation.relation == 0 and type(explanation.relation) is int


@pytest.mark.parametrize("cast", [float, np.int64, np.float64, np.array])
def test_whole_number_ids_and_limits_are_accepted(cast):
    lp = _uni()
    assert lp.rank(cast(2), k=cast(2)) == lp.rank(2, k=2)
    np.testing.assert_array_equal(lp.score_row(cast(2)), lp.score_row(2))
    explanation = lp.explain(cast(0), cast(3), top=cast(1))
    assert explanation == lp.explain(0, 3, top=1) and type(explanation.head) is int
    lp.add_node(cast(6), [[6, 1]])
    assert lp.graph.num_nodes == 7


def test_limits_accept_zero_and_none():
    lp = _uni()
    assert lp.rank(0, k=0) == [] and lp.explain(0, 3, top=0).terms == []
    assert [node for node, _ in lp.rank(0, k=None)] == [node for node, _ in lp.rank(0, k=100)]
    assert len(lp.rank(0, k=None)) == 3
    assert lp.explain(0, 3, top=None).terms == lp.explain(0, 3, top=100).terms != []


@pytest.mark.parametrize("bad", [-1, -100, 1.5, float("nan")])
def test_invalid_limits_are_rejected(bad):
    lp = _uni()
    with pytest.raises(ValueError, match="^k must be"):
        lp.rank(0, k=bad)
    with pytest.raises(ValueError, match="^top must be"):
        lp.explain(0, 3, top=bad)


@pytest.mark.parametrize("argv", [["rank", "-k", "-1"], ["explain", "--tail", "3", "--top", "-1"]])
def test_cli_rejects_negative_limits(tmp_path, capsys, argv):
    path = tmp_path / "edges.csv"
    np.savetxt(path, EDGES, fmt="%d", delimiter=",")
    with pytest.raises(SystemExit) as stopped:
        main([*argv, "--head", "0", "--edges", str(path), "--json"])
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert out == "" and "must be non-negative" in err and "Traceback" not in err
