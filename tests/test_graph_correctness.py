"""Regressions for graph construction, node query bounds and explanation labels."""

import numpy as np
import pytest

import amethyst as am
from amethyst.cli import main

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
