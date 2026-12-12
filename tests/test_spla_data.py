import numpy as np
import pytest
from scipy.sparse import coo_matrix

from project.spla_data import bfs_subgraph_matrix, matrix_to_labeled_graph


def chain_matrix(size: int = 5) -> coo_matrix:
    rows = []
    columns = []
    for node in range(size - 1):
        rows.extend([node, node + 1])
        columns.extend([node + 1, node])
    return coo_matrix(
        ([True] * len(rows), (rows, columns)),
        shape=(size, size),
        dtype=bool,
    )


def test_bfs_subgraph_is_deterministic_and_preserves_node_ids():
    matrix = chain_matrix().tocsr()

    first, first_nodes = bfs_subgraph_matrix(matrix, 3, seed=7)
    second, second_nodes = bfs_subgraph_matrix(matrix, 3, seed=7)

    assert first.shape == (3, 3)
    assert np.array_equal(first_nodes, second_nodes)
    assert (first != second).nnz == 0
    assert set(first_nodes) <= set(range(matrix.shape[0]))


def test_bfs_subgraph_rejects_invalid_size():
    with pytest.raises(ValueError):
        bfs_subgraph_matrix(chain_matrix().tocsr(), 0)


def test_labeled_graph_uses_original_ids_and_stored_arcs():
    matrix = coo_matrix(
        ([True, True], ([0, 1], [1, 0])),
        shape=(2, 2),
        dtype=bool,
    )

    graph = matrix_to_labeled_graph(matrix, np.array([10, 11]))

    assert set(graph.nodes) == {10, 11}
    assert {(source, target) for source, target, _ in graph.edges} == {
        (10, 11),
        (11, 10),
    }
    assert graph[10][11][0]["label"] == "b"
    assert graph[11][10][0]["label"] == "b"


def test_labeled_graph_parity_labels():
    matrix = coo_matrix(
        ([True, True], ([0, 0], [1, 2])),
        shape=(3, 3),
        dtype=bool,
    )

    graph = matrix_to_labeled_graph(matrix)

    assert graph[0][1][0]["label"] == "b"
    assert graph[0][2][0]["label"] == "a"
