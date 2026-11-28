import networkx as nx
from pyformlang.cfg import CFG, Epsilon, Terminal, Variable
from pyformlang.finite_automaton import State, Symbol
from pyformlang.rsa import RecursiveAutomaton
from scipy.sparse import csc_matrix, csr_matrix, kron

from project.graph_lib import get_graph_node_edges, graph_to_nfa
from project.rpq_lib import AdjacencyMatrixFA
from project.rsm_lib import RsmState, boolean_decompress_rsm, get_rsm_state_edges


def cfg_to_weak_normal_form(cfg: CFG) -> CFG:
    """
    Convert a CFG to weak Chomsky normal form.
    """
    if len(cfg.productions) == 0:
        return cfg

    new_cfg = (
        cfg.remove_useless_symbols()
        .eliminate_unit_productions()
        .remove_useless_symbols()
    )

    new_productions = new_cfg._get_productions_with_only_single_terminals()
    new_productions = new_cfg._decompose_productions(new_productions)

    return CFG(start_symbol=cfg.start_symbol, productions=set(new_productions))


def split_productions(productions):
    """
    Split WCNF productions into epsilon, terminal, and binary-non-terminal lookup structures.
    """
    epsilon_prods: set[Variable] = set()  # (A -> ε)
    term_prods: dict[Terminal, set[Variable]] = {}  # (A -> a)
    nonterm_prods: dict[(Variable, Variable), set[Variable]] = {}  # (A -> BC)

    for production in productions:
        head, body = production.head, production.body

        if len(body) == 0 or isinstance(body[0], Epsilon):
            epsilon_prods.add(head)
        elif len(body) == 1 and isinstance(body[0], Terminal):
            term_prods.setdefault(body[0].value, set()).add(head)
        else:
            nonterm_prods.setdefault((body[0], body[1]), set()).add(head)

    return epsilon_prods, term_prods, nonterm_prods


def hellings_based_cfpq(
    cfg: CFG,
    graph: nx.DiGraph,
    start_nodes: set[int] = None,
    final_nodes: set[int] = None,
) -> set[tuple[int, int]]:
    """
    Return all (u, v) pairs connected by a path whose labels derive from the CFG start symbol,
     via a Hellings-style fixed-point algorithm.
    """
    cfg = cfg_to_weak_normal_form(cfg)
    epsilon_prods, term_prods, nonterm_prods = split_productions(cfg.productions)

    adjacency_matrix = {(n, n, eps) for n in graph.nodes for eps in epsilon_prods} | {
        (start, final, term)
        for start, final, label in graph.edges.data("label")
        if label in term_prods
        for term in term_prods[label]
    }
    queue = adjacency_matrix.copy()

    while queue:
        new_nonterm = set()
        start1, final1, nonterm1 = queue.pop()

        for start2, final2, nonterm2 in adjacency_matrix:
            if final1 == start2 and (nonterm1, nonterm2) in nonterm_prods:
                for nonterm in nonterm_prods[(nonterm1, nonterm2)]:
                    if (start1, final2, nonterm) not in adjacency_matrix:
                        new_nonterm.add((start1, final2, nonterm))

            if final2 == start1 and (nonterm2, nonterm1) in nonterm_prods:
                for nonterm in nonterm_prods[(nonterm2, nonterm1)]:
                    if (start2, final1, nonterm) not in adjacency_matrix:
                        new_nonterm.add((start2, final1, nonterm))

        queue |= new_nonterm
        adjacency_matrix |= new_nonterm

    return {
        (start, final)
        for start, final, nonterm in adjacency_matrix
        if (
            start in start_nodes
            and final in final_nodes
            and nonterm.value == cfg.start_symbol.value
        )
    }


def matrix_based_cfpq(
    cfg: CFG,
    graph: nx.DiGraph,
    start_nodes: set[int] = None,
    final_nodes: set[int] = None,
) -> set[tuple[int, int]]:
    """
    Return (u, v) pairs from start_nodes to final_nodes connected by a path whose labels
     derive from the CFG start symbol, via matrix-based fixed-point iteration.
    """
    cfg = cfg_to_weak_normal_form(cfg)

    epsilon_prods, term_prods, nonterm_prods = split_productions(cfg.productions)
    node_to_idx = {n: i for i, n in enumerate(graph.nodes)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}

    num_nodes = graph.number_of_nodes()
    adjacency_matrix: dict[Variable, csc_matrix] = {
        nonterm: csc_matrix((num_nodes, num_nodes), dtype=bool)
        for nonterm in cfg.variables
    }

    for eps in epsilon_prods:
        for n in range(num_nodes):
            adjacency_matrix[eps][n, n] = True

    for s, f, lbl in graph.edges.data("label"):
        if lbl in term_prods:
            for term in term_prods[lbl]:
                adjacency_matrix[term][node_to_idx[s], node_to_idx[f]] = True

    queue = set(cfg.variables)
    while queue:
        updated_var = queue.pop()

        for (
            M_B,
            M_C,
        ) in nonterm_prods:  # M_A = M_A + M_B * M_C, if A -> BC in nonterm_prods
            if updated_var != M_B and updated_var != M_C:
                continue

            matrix_change = adjacency_matrix[M_B] @ adjacency_matrix[M_C]
            for nonterm in nonterm_prods[(M_B, M_C)]:
                old_matrix = adjacency_matrix[nonterm]
                adjacency_matrix[nonterm] += matrix_change

                if (old_matrix != adjacency_matrix[nonterm]).count_nonzero() != 0:
                    queue.add(nonterm)

    valid_pairs: set[tuple[int, int]] = set()
    for nonterm in adjacency_matrix:
        if nonterm.value == cfg.start_symbol.value:
            for r, c in zip(*adjacency_matrix[nonterm].nonzero()):
                if idx_to_node[r] in start_nodes and idx_to_node[c] in final_nodes:
                    valid_pairs.add((idx_to_node[r], idx_to_node[c]))

    return valid_pairs


def tensor_based_cfpq(
    rsm: RecursiveAutomaton,
    graph: nx.DiGraph,
    start_nodes: set[int] = None,
    final_nodes: set[int] = None,
) -> set[tuple[int, int]]:
    """
    Return CFPQ pairs using MSBFS over the tensor product of the graph and RSM.

    Each row of the BFS front stores the product states reachable from one graph
    vertex. Complete RSM paths add non-terminal edges to the graph, and the
    process repeats until a fixed point is reached.
    """
    nodes = set(graph.nodes)
    start_nodes = set(start_nodes) if start_nodes else nodes
    final_nodes = set(final_nodes) if final_nodes else nodes

    rsm_m = boolean_decompress_rsm(rsm)
    graph_m = AdjacencyMatrixFA(graph_to_nfa(nx.MultiDiGraph(graph), nodes, nodes))

    graph_size = graph_m.states_count
    rsm_size = rsm_m.states_count
    if graph_size == 0 or rsm_size == 0:
        return set()

    rsm_start_indexes = sorted(
        rsm_m.states_to_indexes[state] for state in rsm_m.start_states
    )
    front_rows: list[int] = []
    front_columns: list[int] = []
    for graph_index in range(graph_size):
        for rsm_index in rsm_start_indexes:
            front_rows.append(graph_index)
            front_columns.append(graph_index * rsm_size + rsm_index)

    final_indexes: dict[Symbol, list[int]] = {}
    for state in rsm_m.final_states:
        nonterm = state.value[0]
        final_indexes.setdefault(nonterm, []).append(rsm_m.states_to_indexes[state])

    while True:
        product_size = graph_size * rsm_size
        front = csr_matrix(
            (
                [True] * len(front_rows),
                (front_rows, front_columns),
            ),
            shape=(graph_size, product_size),
            dtype=bool,
        )
        visited = front.copy()
        product_matrices = {
            symbol: kron(
                graph_m.adj_matrices[symbol],
                rsm_m.adj_matrices[symbol],
                format="csr",
            )
            for symbol in graph_m.adj_matrices.keys() & rsm_m.adj_matrices.keys()
        }

        while front.nnz:
            new_front = csr_matrix(front.shape, dtype=bool)
            for product in product_matrices.values():
                new_front += front @ product
            front = (new_front.astype(bool) > visited).tocsr()
            visited += front

        reachability = visited.tocsc()
        deltas: dict[Symbol, csc_matrix] = {}
        for nonterm, rsm_finals in final_indexes.items():
            final_reach = csr_matrix((graph_size, graph_size), dtype=bool)
            for rsm_index in rsm_finals:
                final_reach += reachability[:, rsm_index::rsm_size]
            final_reach = final_reach.astype(bool)

            current = graph_m.adj_matrices.get(nonterm)
            if current is not None:
                final_reach = (final_reach != current).tocsr()
            final_reach.eliminate_zeros()
            if final_reach.nnz:
                deltas[nonterm] = final_reach.tocsc()

        if not deltas:
            break

        for symbol, delta in deltas.items():
            if symbol not in graph_m.adj_matrices:
                graph_m.adj_matrices[symbol] = delta
            else:
                graph_m.adj_matrices[symbol] = (
                    graph_m.adj_matrices[symbol] + delta
                ).astype(bool)

    start_matrix = graph_m.adj_matrices.get(rsm.initial_label)
    if start_matrix is None:
        return set()

    start_matrix = start_matrix.tocsr()
    valid_pairs: set[tuple[int, int]] = set()
    for start in start_nodes:
        start_index = graph_m.states_to_indexes[State(start)]
        _, final_indexes_for_start = start_matrix[start_index].nonzero()
        for final_index in final_indexes_for_start:
            final = graph_m.indexes_to_states[final_index].value
            if final in final_nodes:
                valid_pairs.add((start, final))

    return valid_pairs


class GssV:
    """
    A vertex of the Graph-Structured Stack (GSS).

    Combines an RSM state with a graph node, representing a point where a
    (possibly pending) derivation is anchored: the RSM is in `rsm_state`
    while the input graph has been consumed up to `graph_state`.
    """

    rsm_state: RsmState
    graph_state: int

    def __init__(self, rsm_st: RsmState, graph_st: int):
        self.rsm_state = rsm_st
        self.graph_state = graph_st

    def __eq__(self, other):
        return (
            isinstance(other, GssV)
            and self.rsm_state == other.rsm_state
            and self.graph_state == other.graph_state
        )

    def __hash__(self):
        return hash((self.rsm_state, self.graph_state))


class GllConfig:
    """
    A GLL configuration: the current RSM state, the current graph node,
    and the current GSS vertex (top of the stack).
    """

    rsm_state: RsmState
    graph_state: int
    gss_v: GssV

    def __init__(self, rsm_st: RsmState, graph_st: int, gss_v: GssV):
        self.rsm_state = rsm_st
        self.graph_state = graph_st
        self.gss_v = gss_v

    def __eq__(self, other):
        return (
            isinstance(other, GllConfig)
            and self.rsm_state == other.rsm_state
            and self.graph_state == other.graph_state
            and self.gss_v == other.gss_v
        )

    def __hash__(self):
        return hash((self.rsm_state, self.graph_state, self.gss_v))


class _GllEngine:
    """GLL work-list engine with precomputed graph and RSM adjacency."""

    def __init__(self, rsm: RecursiveAutomaton, graph: nx.DiGraph):
        multi_graph = nx.MultiDiGraph(graph)
        self.graph_edges = {
            node: get_graph_node_edges(multi_graph, node) for node in multi_graph.nodes
        }

        self.rsm_edges: dict[RsmState, dict[Symbol, set[RsmState]]] = {}
        self.rsm_starts: dict[Symbol, set[RsmState]] = {}
        self.rsm_finals: set[RsmState] = set()
        for nonterm, box in rsm.boxes.items():
            self.rsm_starts[nonterm] = {
                RsmState(nonterm, state) for state in box.start_state
            }
            self.rsm_finals.update(
                RsmState(nonterm, state) for state in box.final_states
            )
            for state in box.dfa.states:
                rsm_state = RsmState(nonterm, state)
                self.rsm_edges[rsm_state] = get_rsm_state_edges(rsm, rsm_state)

        self.rsm_labels = set(rsm.labels)
        self.initial_label = rsm.initial_label
        self.init_gss_v = GssV(RsmState(Symbol("$"), State(0)), -1)
        self.gss_pop: dict[GssV, set[int]] = {self.init_gss_v: set()}
        self.gss_edges: dict[GssV, set[tuple[RsmState, GssV]]] = {
            self.init_gss_v: set()
        }
        self.queue: list[GllConfig] = []
        self.queued: set[GllConfig] = set()
        self.processed: set[GllConfig] = set()
        self.result: set[tuple[int, int]] = set()

    def _enqueue(self, config: GllConfig) -> None:
        if config not in self.processed and config not in self.queued:
            self.queued.add(config)
            self.queue.append(config)

    def _add_gss_edge(self, source: GssV, return_state: RsmState, target: GssV) -> None:
        self.gss_pop.setdefault(source, set())
        self.gss_edges.setdefault(source, set()).add((return_state, target))

    def _initialize(self, start_nodes: set[int]) -> None:
        for rsm_state in self.rsm_starts.get(self.initial_label, set()):
            for graph_state in start_nodes:
                gss_v = GssV(rsm_state, graph_state)
                self._add_gss_edge(gss_v, rsm_state, self.init_gss_v)
                self._enqueue(GllConfig(rsm_state, graph_state, gss_v))

    def _process(self, config: GllConfig) -> None:
        graph_edges = self.graph_edges.get(config.graph_state, {})
        rsm_edges = self.rsm_edges.get(config.rsm_state, {})

        for label in graph_edges.keys() & rsm_edges.keys():
            for rsm_state in rsm_edges[label]:
                for graph_state in graph_edges[label]:
                    self._enqueue(GllConfig(rsm_state, graph_state, config.gss_v))

        for rsm_label in rsm_edges.keys() & self.rsm_labels:
            return_states = rsm_edges[rsm_label]
            for rsm_start in self.rsm_starts.get(rsm_label, set()):
                new_gss_v = GssV(rsm_start, config.graph_state)
                for return_state in return_states:
                    self._add_gss_edge(new_gss_v, return_state, config.gss_v)

                for graph_state in tuple(self.gss_pop[new_gss_v]):
                    for return_state in return_states:
                        self._enqueue(
                            GllConfig(return_state, graph_state, config.gss_v)
                        )
                self._enqueue(GllConfig(rsm_start, config.graph_state, new_gss_v))

        if config.rsm_state not in self.rsm_finals:
            return

        self.gss_pop[config.gss_v].add(config.graph_state)
        for return_state, gss_v in tuple(self.gss_edges[config.gss_v]):
            if gss_v == self.init_gss_v:
                self.result.add((config.gss_v.graph_state, config.graph_state))
            else:
                self._enqueue(GllConfig(return_state, config.graph_state, gss_v))

    def run(self, start_nodes: set[int]) -> set[tuple[int, int]]:
        self._initialize(start_nodes)
        while self.queue:
            config = self.queue.pop()
            self.queued.remove(config)
            if config in self.processed:
                continue
            self.processed.add(config)
            self._process(config)
        return self.result


def gll_based_cfpq(
    rsm: RecursiveAutomaton,
    graph: nx.DiGraph,
    start_nodes: set[int] = None,
    final_nodes: set[int] = None,
) -> set[tuple[int, int]]:
    """
    Return CFPQ pairs using GLL over an RSM (None means all graph nodes).

    Graph and RSM adjacency, GSS edges and pop sets are built once and reused
    while processing configurations.
    """
    states = set(graph.nodes)
    start_nodes = set(start_nodes) if start_nodes else states
    final_nodes = set(final_nodes) if final_nodes else states

    result = _GllEngine(rsm, graph).run(start_nodes)
    return {
        (start, final)
        for start, final in result
        if start in start_nodes and final in final_nodes
    }
