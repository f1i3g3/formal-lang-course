import random

import networkx as nx
import pytest
from pyformlang.cfg import CFG

from project.cfg_lib import (
    gll_based_cfpq,
    hellings_based_cfpq,
    tensor_based_cfpq,
)
from project.rsm_lib import cfg_to_rsm

RSM_ALGORITHMS = [tensor_based_cfpq, gll_based_cfpq]


def run_rsm_algorithm(algorithm, grammar, graph, start_nodes=None, final_nodes=None):
    return algorithm(cfg_to_rsm(grammar), graph, start_nodes, final_nodes)


@pytest.mark.parametrize("algorithm", RSM_ALGORITHMS)
def test_nested_paths_and_node_filters(algorithm):
    graph = nx.MultiDiGraph()
    graph.add_edges_from(
        [
            (0, 1, {"label": "a"}),
            (1, 2, {"label": "a"}),
            (2, 3, {"label": "b"}),
            (3, 4, {"label": "b"}),
        ]
    )
    grammar = CFG.from_text("S -> a S b | $")

    actual = run_rsm_algorithm(algorithm, grammar, graph, {0, 1}, {3, 4})

    assert actual == {(0, 4), (1, 3)}


@pytest.mark.parametrize("algorithm", RSM_ALGORITHMS)
def test_epsilon_on_isolated_nodes(algorithm):
    graph = nx.MultiDiGraph()
    graph.add_nodes_from([0, 1, 2])
    grammar = CFG.from_text("S -> $")

    actual = run_rsm_algorithm(algorithm, grammar, graph)

    assert actual == {(0, 0), (1, 1), (2, 2)}


@pytest.mark.parametrize("algorithm", RSM_ALGORITHMS)
def test_parallel_edges_and_multiple_boxes(algorithm):
    graph = nx.MultiDiGraph()
    graph.add_edge(0, 1, label="a")
    graph.add_edge(0, 1, label="c")
    graph.add_edge(1, 2, label="b")
    graph.add_edge(2, 3, label="d")
    grammar = CFG.from_text(
        """
        S -> A B
        A -> a | c
        B -> b d
        """
    )

    actual = run_rsm_algorithm(algorithm, grammar, graph)

    assert actual == {(0, 3)}


@pytest.mark.parametrize("algorithm", RSM_ALGORITHMS)
def test_random_graphs_match_hellings(algorithm):
    rng = random.Random(42)
    grammars = [
        CFG.from_text("S -> a S b | $"),
        CFG.from_text("S -> $ | S S | a"),
        CFG.from_text("S -> a S | b S | $"),
    ]

    for grammar in grammars:
        for _ in range(5):
            graph = nx.MultiDiGraph()
            graph.add_nodes_from(range(8))
            for source in graph.nodes:
                for target in graph.nodes:
                    if rng.random() < 0.16:
                        graph.add_edge(source, target, label=rng.choice(["a", "b"]))
            start_nodes = set(rng.sample(list(graph.nodes), 4))
            final_nodes = set(rng.sample(list(graph.nodes), 4))

            expected = hellings_based_cfpq(grammar, graph, start_nodes, final_nodes)
            actual = run_rsm_algorithm(
                algorithm, grammar, graph, start_nodes, final_nodes
            )

            assert actual == expected
