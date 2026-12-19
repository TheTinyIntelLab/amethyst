"""Intermediate: keep node types straight and verify live edits against a rebuild."""

import numpy as np

from amethyst import Graph, LinkPredictor


def main():
    edges = [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 1], [2, 3]]
    bipartite = Graph.from_edges(edges, num_nodes=3, kind="bi", num_right=4)
    for preset in ("bipartite-auroc", "bipartite-topk", "legacy-disgenet", "legacy-mirtar"):
        predictor = LinkPredictor(bipartite, preset)
        ranking = predictor.rank(0, k=None)
        assert {candidate for candidate, _ in ranking} == {2, 3}
        explanation = predictor.explain(0, 2)
        assert explanation.score > 0
        np.testing.assert_allclose(explanation.total(), explanation.score, rtol=1e-6)
        print(f"{preset}: score(left 0, right 2)={explanation.score:.6f}")

    # Relation 0 goes from items to tags. Relation 1 links items in both directions.
    triples = [[head, tail, 0] for head, tail in edges] + [[0, 1, 1], [1, 0, 1], [1, 2, 1], [2, 1, 1]]
    counts = {"item": 3, "tag": 4}
    relations = {0: ("item", "tag"), 1: ("item", "item")}
    typed = Graph.from_edges(triples, counts, kind="typed", relations=relations)
    for preset in ("typed-kg", "legacy-biokg"):
        predictor = LinkPredictor(typed, preset)
        head_ranking = predictor.rank(2, relation=0, direction="head", k=None)
        assert {candidate for candidate, _ in head_ranking} == {0, 2}
        for candidate, score in head_ranking:
            triple = [candidate, 2, 0]
            np.testing.assert_allclose(score, predictor.score([triple], direction="head")[0])
        known, unsupported = predictor.score([[0, 1, 1], [0, 2, 1]])
        assert known > unsupported == 0
        # Keep triple order (item, tag, relation) even when asking for a candidate head.
        for direction in ("tail", "head"):
            score = predictor.score([[0, 2, 0]], direction=direction)[0]
            explanation = predictor.explain(0, 2, relation=0, direction=direction)
            assert explanation.terms and score > 0
            np.testing.assert_allclose([explanation.score, explanation.total()], score, rtol=1e-6)
            # Head queries use the transposed relation: their terms are labelled t->h and the analogue IDs are tags.
            label = "h->t" if direction == "tail" else "t->h"
            assert set(explanation.evidence) == {label} == {term.direction for term in explanation.terms}
            assert {term.analogue for term in explanation.terms} == ({1} if direction == "tail" else {0, 1})
        print(f"{preset}: candidate item ids for tag 2 = {[candidate for candidate, _ in head_ranking]}")

    predictor = LinkPredictor(typed, "typed-kg")
    # Check every item/tag pair in both directions, including known edges.
    pairs = [[item, tag, 0] for item in range(3) for tag in range(4)]
    directions = ("tail", "head")
    before = {direction: predictor.score(pairs, direction=direction) for direction in directions}
    new_edge = [0, 2, 0]
    predictor.add_edges([new_edge])
    rebuilt_graph = Graph.from_edges([*triples, new_edge], counts, kind="typed", relations=relations)
    rebuilt = LinkPredictor(rebuilt_graph, "typed-kg")
    assert 2 not in dict(predictor.rank(0, relation=0))
    for direction in directions:
        np.testing.assert_array_equal(predictor.score(pairs, direction=direction), rebuilt.score(pairs, direction=direction))
    predictor.remove_edges([new_edge])
    for direction in directions:
        np.testing.assert_array_equal(predictor.score(pairs, direction=direction), before[direction])
    assert 2 in dict(predictor.rank(0, relation=0))
    print("Typed edge update matches a rebuild in both directions. Removal restores the original scores.")


if __name__ == "__main__":
    main()
