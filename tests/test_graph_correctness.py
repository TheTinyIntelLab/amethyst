"""Regressions for graph construction, query validation, edge-list reading and explanation labels."""

import zipfile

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
@pytest.mark.parametrize("content", ["", "\n\n", "# no edges\n"])
@pytest.mark.parametrize("filename", ["e.csv", "e.txt"])
def test_empty_text_edge_list_still_loads(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8", newline="\n")
    assert load_graph(path, "uni", num_nodes=3).num_edges() == 0
    bi = load_graph(path, "bi", num_nodes=2, num_right=3)
    assert (bi.num_nodes, bi.num_right, bi.num_edges()) == (2, 3, 0)


@pytest.mark.parametrize("command", [["rank"], ["explain", "--tail", "1"]])
@pytest.mark.parametrize("name, is_directory", [("absent.csv", False), ("absent.npz", False), ("folder", True),
                                                ("folder.csv", True), ("folder.npz", True)])
def test_cli_rejects_unreadable_edge_paths(tmp_path, capsys, command, name, is_directory):
    path = tmp_path / name
    if is_directory:
        path.mkdir()
    with pytest.raises(ValueError) as failed:
        load_graph(path, "uni")
    assert name in str(failed.value)
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--edges", str(path), "--head", "0"])
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert out == "" and "error:" in err and name in err and "Traceback" not in err


def _build(kind, edges):
    if kind == "typed":
        return am.Graph.from_edges(edges, {"a": 3}, kind=kind, relations={0: ("a", "a")})
    if kind == "multiplex":
        return am.Graph.from_edges(edges, 3, kind=kind, relations=[0])
    return am.Graph.from_edges(edges, 3, kind=kind, num_right=4 if kind == "bi" else None)


KINDS_AND_WIDTHS = [("uni", 2), ("bi", 2), ("multiplex", 3), ("typed", 3)]


@pytest.mark.parametrize("kind, width", KINDS_AND_WIDTHS)
def test_empty_edges_need_the_right_shape(kind, width):
    for edges in ([], (), np.array([]), np.empty((0, width)), np.empty((0, width), dtype=np.int64)):
        assert _build(kind, edges).num_edges() == 0
    lp = am.LinkPredictor(_build(kind, []), "typed-kg" if kind == "typed" else "default")
    for shape in [(3, 0), (0, 5 - width), (0, 0), (0, width, 1), (1, 0)]:
        malformed = np.empty(shape, dtype=np.int64)
        for use in (lambda e: _build(kind, e), lp.add_edges, lp.remove_edges):
            with pytest.raises(ValueError, match="edges must have shape"):
                use(malformed)
    lp.add_edges([])
    lp.remove_edges(np.empty((0, width), dtype=np.int64))
    assert lp.graph.num_edges() == 0


@pytest.mark.parametrize("what, build", [
    ("num_nodes", lambda: am.Graph.from_edges([], -1)),
    ("num_nodes", lambda: am.Graph.from_edges([], -1, kind="bi", num_right=2)),
    ("num_right", lambda: am.Graph.from_edges([], 2, kind="bi", num_right=-1)),
    ("num_nodes", lambda: am.Graph.from_edges([], -1, kind="multiplex")),
    ("num_nodes", lambda: am.Graph.from_edges([], -1, kind="multiplex", relations=[0])),
    ("num_nodes", lambda: am.Graph.from_edges([], {"a": -1}, kind="typed", relations={})),
    ("num_nodes", lambda: am.Graph.from_edges([], {"a": 2, "unused": -1}, kind="typed", relations={0: ("a", "a")})),
    ("relation id", lambda: am.Graph.from_edges([], 2, kind="multiplex", relations=[-1])),
    ("relation id", lambda: am.Graph.from_edges([[0, 1, 0]], 2, kind="multiplex", relations=[0, -1])),
    ("relation id", lambda: am.Graph.from_edges([], {"a": 2}, kind="typed", relations={-1: ("a", "a")})),
])
def test_construction_rejects_negative_counts_and_relation_ids(what, build):
    with pytest.raises(ValueError, match=f"{what}.* must be non-negative"):
        build()


def test_zero_counts_are_still_accepted():
    assert am.Graph.from_edges([], 0).num_nodes == 0
    bi = am.Graph.from_edges([], 0, kind="bi", num_right=0)
    assert (bi.num_nodes, bi.num_right) == (0, 0)
    assert am.Graph.from_edges([], 0, kind="multiplex", relations=[0]).num_edges() == 0
    assert am.Graph.from_edges([], {"a": 0}, kind="typed", relations={0: ("a", "a")}).num_edges() == 0


@pytest.mark.parametrize("option", [["--num-nodes", "-1"], ["--kind", "bi", "--num-right", "-1"]])
def test_cli_rejects_negative_counts(tmp_path, capsys, option):
    path = tmp_path / "e.csv"
    path.write_text("", encoding="utf-8")
    with pytest.warns(UserWarning, match="loadtxt"):
        _assert_cli_rejects(path, capsys, "must be non-negative", *option)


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


@pytest.mark.parametrize("bad", [2.5, np.float32(2.5), float("nan"), float("inf")])
def test_construction_never_truncates_counts_or_relation_ids(bad):
    edges = [[0, 1]]
    cases = [("num_nodes", lambda: am.Graph.from_edges(edges, bad)),
             ("num_nodes", lambda: am.Graph.from_edges(edges, bad, kind="bi")),
             ("num_right", lambda: am.Graph.from_edges(edges, 2, kind="bi", num_right=bad)),
             ("num_nodes", lambda: am.Graph.from_edges([], bad, kind="multiplex")),
             ("relation id", lambda: am.Graph.from_edges([], 2, kind="multiplex", relations=[bad])),
             ("num_nodes", lambda: am.Graph.from_edges([], {"a": bad}, kind="typed", relations={})),
             ("relation id", lambda: am.Graph.from_edges([], {"a": 2}, kind="typed", relations={bad: ("a", "a")}))]
    for what, build in cases:
        with pytest.raises(ValueError, match=f"{what}.*must be an integer"):
            build()
    multiplex = am.Graph.from_edges([[0, 1, 0]], kind="multiplex")
    typed = am.Graph.from_edges([[0, 1, 0]], {"a": 2}, kind="typed", relations={0: ("a", "a")})
    for query in (multiplex.matrix, typed.matrix, typed.is_same_type_symmetric):
        with pytest.raises(ValueError, match="relation id must be an integer"):
            query(bad)


@pytest.mark.parametrize("cast", [int, float, np.int32, np.uint64, np.float64, np.array])
def test_construction_accepts_whole_numbers(cast):
    assert am.Graph.from_edges([[0, 1]], cast(3)).num_nodes == 3
    bi = am.Graph.from_edges([[0, 1]], cast(3), kind="bi", num_right=cast(4))
    assert (bi.num_nodes, bi.num_right) == (3, 4) and type(bi.num_right) is int
    multiplex = am.Graph.from_edges([[0, 1, 1]], cast(3), kind="multiplex", relations=[cast(1)])
    assert list(multiplex.relations) == [1] and multiplex.matrix(cast(1)).nnz == 2
    key = 1 if cast is np.array else cast(1)  # arrays cannot be dict keys
    typed = am.Graph.from_edges([[0, 1, 1]], {"a": cast(3)}, kind="typed", relations={key: ("a", "a")})
    assert typed.num_nodes == {"a": 3} and typed.matrix(cast(1)).nnz == 1
    assert not typed.is_same_type_symmetric(cast(1))


@pytest.mark.parametrize("bad", [0.5, float("nan")])
@pytest.mark.parametrize("kind", ["uni", "multiplex"])
def test_fractional_edge_ids_are_rejected_on_build_and_update(kind, bad):
    tail = [0] if kind == "multiplex" else []
    with pytest.raises(ValueError, match="must be integers"):
        am.Graph.from_edges([[bad, 1, *tail]], 3, kind=kind)
    lp = am.LinkPredictor(am.Graph.from_edges([[0, 1, *tail]], 3, kind=kind))
    for update in (lp.add_edges, lp.remove_edges):
        with pytest.raises(ValueError, match="must be integers"):
            update([[bad, 2, *tail]])


NPZ_EDGES = np.array([[0, 1], [1, 2]])


@pytest.mark.parametrize("wrap", [np.int64, np.float64, lambda n: np.array([n]), lambda n: np.array([[n]], dtype=float)],
                         ids=["int", "float", "vector", "matrix"])
def test_npz_counts_load_from_scalars_and_singleton_arrays(tmp_path, wrap):
    path = tmp_path / "e.npz"
    np.savez(path, edges=NPZ_EDGES, N=wrap(5))
    assert load_graph(path, "uni").num_nodes == 5
    assert load_graph(path, "uni", num_nodes=7).num_nodes == 7
    np.savez(path, edges=NPZ_EDGES.astype(float), NG=wrap(4), N=wrap(9), ND=wrap(6))
    graph = load_graph(path, "bi")
    assert (graph.num_nodes, graph.num_right, graph.num_edges()) == (4, 6, 2)


@pytest.mark.parametrize("empty", [np.empty((0, 2), dtype=np.int64), np.array([])])
def test_empty_npz_graph_still_loads(tmp_path, empty):
    path = tmp_path / "e.npz"
    np.savez_compressed(path, edges=empty, N=3)
    graph = load_graph(path, "uni")
    assert (graph.num_nodes, graph.num_edges()) == (3, 0)


def _assert_cli_rejects(path, capsys, message, *extra):
    with pytest.raises(SystemExit) as stopped:
        main(["rank", "--edges", str(path), "--head", "0", *extra])
    assert stopped.value.code == 2
    out, err = capsys.readouterr()
    assert out == "" and message in err and "Traceback" not in err


@pytest.mark.parametrize("arrays, message", [
    ({"N": 3}, "no `edges` array"),
    ({"edges": NPZ_EDGES.astype(str)}, "`edges` must be numeric"),
    ({"edges": NPZ_EDGES + 0j}, "`edges` must be numeric"),
    ({"edges": NPZ_EDGES.astype(object)}, "allow_pickle"),
    ({"edges": NPZ_EDGES + 0.5}, "must be integers"),
    ({"edges": NPZ_EDGES, "N": 3.5}, "`N` must be an integer"),
    ({"edges": NPZ_EDGES, "NG": np.array([3.5])}, "`NG` must be an integer"),
    ({"edges": NPZ_EDGES, "ND": np.nan}, "`ND` must be an integer"),
    ({"edges": NPZ_EDGES, "N": "3"}, "`N` must be numeric"),
    ({"edges": NPZ_EDGES, "N": np.array([3, 4])}, "`N` must hold one count"),
    ({"edges": NPZ_EDGES, "N": np.array([], dtype=int)}, "`N` must hold one count"),
    ({"edges": NPZ_EDGES[:0], "N": -1}, "`N` must be non-negative"),
])
def test_cli_rejects_malformed_npz_contents(tmp_path, capsys, arrays, message):
    path = tmp_path / "e.npz"
    np.savez(path, **arrays)
    _assert_cli_rejects(path, capsys, message)


@pytest.mark.parametrize("damage", ["empty", "text", "npy", "truncated", "corrupt", "bad-offset", "raw-member"])
def test_cli_rejects_unreadable_npz(tmp_path, capsys, damage):
    path = tmp_path / "e.npz"
    np.savez_compressed(path, edges=np.arange(400).reshape(200, 2))
    data = path.read_bytes()
    if damage == "npy":
        with path.open("wb") as stream:
            np.save(stream, NPZ_EDGES)
    elif damage == "raw-member":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("edges", b"0 1")
    elif damage == "bad-offset":  # overstated central directory offset: the member seek lands before the file
        offset = int.from_bytes(data[-6:-2], "little") + 1000
        path.write_bytes(data[:-6] + offset.to_bytes(4, "little") + data[-2:])
    else:
        start = 30 + len("edges.npy") + 20  # inside the member's compressed stream
        path.write_bytes({"empty": b"", "text": b"0 1\n", "truncated": data[:len(data) // 2],
                          "corrupt": data[:start] + b"\xff" * 40 + data[start + 40:]}[damage])
    _assert_cli_rejects(path, capsys, "e.npz")
