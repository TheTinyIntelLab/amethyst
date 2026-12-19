"""Append a node with known edges and rank possible links to the new node."""

import numpy as np

from amethyst import Graph, LinkPredictor


def main():
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
    graph = Graph.from_edges(edges, num_nodes=5)
    predictor = LinkPredictor(graph)
    before = predictor.score_row(0)

    # The next ID is the current node count. Every supplied edge must touch the new node.
    node = graph.num_nodes
    new_edges = [(node, 1), (node, 2)]
    predictor.add_node(node, new_edges, exact=True)
    assert graph.num_nodes == node  # The predictor owns a copy of the input graph.

    ranking = predictor.rank(node, k=None)
    assert {candidate for candidate, _ in ranking} == {0, 3, 4}
    assert ranking[0][0] == 4 and ranking[0][1] > 0
    assert predictor.score_row(0)[3] != before[3]  # The new analogue also changes an existing pair's score.

    rebuilt = LinkPredictor(Graph.from_edges([*edges, *new_edges], num_nodes=node + 1))
    # Check every pair, including pairs between old nodes and pairs already joined by an edge.
    pairs = [(head, tail) for head in range(node + 1) for tail in range(node + 1)]
    np.testing.assert_array_equal(predictor.score(pairs), rebuilt.score(pairs))
    assert ranking == rebuilt.rank(node, k=None)
    print(f"New node {node}: candidates {ranking}. All pair scores match a full rebuild.")


if __name__ == "__main__":
    main()
