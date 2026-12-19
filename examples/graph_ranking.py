"""Beginner: score unseen links, rank candidates, and compare baselines."""

import numpy as np

from amethyst import Graph, LinkPredictor, baselines


def main():
    edges = np.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 3]])
    graph = Graph.from_edges(edges, num_nodes=8)  # Node 7 has no edges.
    pairs = [[0, 3], [3, 0], [0, 7]]
    for preset in ("default", "amethyst-ddi", "legacy-huri", "legacy-twosides", "legacy-ddi-jac8k20"):
        predictor = LinkPredictor(graph, preset)
        scores = predictor.score(pairs)
        assert scores.shape == (3,)
        assert scores[0] == scores[1] > scores[2] == 0
        assert predictor.params == 0 and predictor.memory_bytes()["total"] > 0
        ranking = predictor.rank(0, k=None)
        assert {candidate for candidate, _ in ranking} == {3, 4, 5, 6, 7}
        assert ranking == sorted(ranking, key=lambda row: (-row[1], row[0]))
        np.testing.assert_allclose([score for _, score in ranking], predictor.score([[0, c] for c, _ in ranking]))
        evidence = predictor.explain(0, 3)
        assert evidence.terms
        np.testing.assert_allclose([evidence.score, evidence.total()], scores[0], rtol=1e-6)
        print(f"{preset}: score(0, 3)={scores[0]:.6f}, top candidate={ranking[0][0]}")

    # Node 2 is the only shared neighbor of nodes 0 and 3 and has degree 3.
    expected = {"AA": 1 / np.log(3), "RA": 1 / 3, "CN": 1}
    for name, score in expected.items():
        results = baselines.score_pairs(graph, name, [[0, 3], [0, 7]])
        np.testing.assert_allclose(results, [score, 0], rtol=1e-6)
        print(f"{name}: score(0, 3)={results[0]:.6f}")

    # The second layer contains a different edge set over the same ids.
    triples = np.vstack([np.c_[edges, np.zeros(len(edges), dtype=int)], [[0, 4, 1], [4, 6, 1]]])
    multiplex = Graph.from_edges(triples, num_nodes=8, kind="multiplex", relations=[0, 1])
    for preset in ("default", "multiplex-default", "legacy-drugbank"):
        predictor = LinkPredictor(multiplex, preset)
        scores = predictor.score([[0, 3, 0], [0, 3, 1]])
        assert scores[0] > scores[1] == 0
        supported = predictor.explain(0, 3, relation=0)
        assert supported.terms and set(supported.evidence) == {"h->t", "t->h"}
        np.testing.assert_allclose([supported.score, supported.total()], scores[0], rtol=1e-6)
        unsupported = predictor.explain(0, 3, relation=1)
        assert not unsupported.terms and unsupported.score == unsupported.total() == scores[1]
        print(f"{preset} layers: {scores[0]:.6f}, {scores[1]:.6f}")


if __name__ == "__main__":
    main()
