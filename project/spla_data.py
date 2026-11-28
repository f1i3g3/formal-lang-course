"""Load and prepare graphs from the SPLA dataset links."""

import hashlib
import random
import tarfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import requests
from scipy.io import mmread
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class SplaGraphSpec:
    url: str
    category: str


SPLA_GRAPHS = {
    "coAuthorsCiteseer": SplaGraphSpec(
        url=(
            "https://suitesparse-collection-website.herokuapp.com/"
            "MM/DIMACS10/coAuthorsCiteseer.tar.gz"
        ),
        category="collaboration",
    ),
    "belgium_osm": SplaGraphSpec(
        url=(
            "https://suitesparse-collection-website.herokuapp.com/"
            "MM/DIMACS10/belgium_osm.tar.gz"
        ),
        category="road",
    ),
}


def download_spla_graph(name: str, data_dir: Path) -> Path:
    """Download a graph archive unless it is already cached."""
    if name not in SPLA_GRAPHS:
        raise ValueError(f"Unknown SPLA graph: {name}")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / f"{name}.tar.gz"
    if archive_path.exists():
        return archive_path

    temporary_path = archive_path.with_suffix(".tar.gz.part")
    with requests.get(
        SPLA_GRAPHS[name].url, stream=True, timeout=(10, 120)
    ) as response:
        response.raise_for_status()
        with temporary_path.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
    temporary_path.replace(archive_path)
    return archive_path


def read_spla_matrix(archive_path: Path) -> csr_matrix:
    """Read the first MatrixMarket matrix from a SPLA tar.gz archive."""
    with tarfile.open(archive_path, "r:gz") as archive:
        member = next(
            (member for member in archive.getmembers() if member.name.endswith(".mtx")),
            None,
        )
        if member is None:
            raise ValueError(f"No .mtx file in {archive_path}")
        extracted = archive.extractfile(member)
        if extracted is None:
            raise ValueError(f"Cannot read {member.name} from {archive_path}")
        with extracted:
            return mmread(extracted).tocsr()


def bfs_subgraph_matrix(
    matrix: csr_matrix, sample_nodes: int | None, *, seed: int = 42
) -> tuple[csr_matrix, np.ndarray]:
    """Select a deterministic BFS subgraph and return original node identifiers."""
    matrix = matrix.tocsr()
    node_count = matrix.shape[0]
    if sample_nodes is None or sample_nodes >= node_count:
        return matrix, np.arange(node_count, dtype=np.int64)
    if sample_nodes < 1:
        raise ValueError("sample_nodes must be positive or None")

    rng = random.Random(seed)
    starts = np.flatnonzero(np.diff(matrix.indptr)).tolist()
    rng.shuffle(starts)
    visited = bytearray(node_count)
    selected: list[int] = []

    for start in starts:
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = 1
        while queue and len(selected) < sample_nodes:
            node = queue.popleft()
            selected.append(node)
            neighbours = matrix.indices[matrix.indptr[node] : matrix.indptr[node + 1]]
            for neighbour in neighbours:
                neighbour = int(neighbour)
                if not visited[neighbour]:
                    visited[neighbour] = 1
                    queue.append(neighbour)
        if len(selected) >= sample_nodes:
            break

    if len(selected) < sample_nodes:
        raise ValueError(
            f"Only {len(selected)} non-isolated nodes available, requested {sample_nodes}"
        )

    original_nodes = np.array(sorted(selected), dtype=np.int64)
    subgraph = matrix[original_nodes][:, original_nodes].tocsr()
    return subgraph, original_nodes


def matrix_to_labeled_graph(
    matrix: csr_matrix, original_nodes: np.ndarray | None = None
) -> nx.MultiDiGraph:
    """Convert stored matrix arcs and assign stable endpoint-parity labels."""
    matrix = matrix.tocoo()
    if original_nodes is None:
        original_nodes = np.arange(matrix.shape[0], dtype=np.int64)

    graph = nx.MultiDiGraph()
    graph.add_nodes_from(int(node) for node in original_nodes)
    for row, column in zip(matrix.row, matrix.col):
        source = int(original_nodes[row])
        target = int(original_nodes[column])
        label = "a" if (source + target) % 2 == 0 else "b"
        graph.add_edge(source, target, label=label)
    return graph


def load_spla_graph(
    name: str,
    data_dir: Path,
    *,
    sample_nodes: int | None = 10_000,
    seed: int = 42,
) -> tuple[nx.MultiDiGraph, dict]:
    """Load a SPLA graph, sample it and return provenance metadata."""
    archive_path = download_spla_graph(name, data_dir)
    matrix = read_spla_matrix(archive_path)
    original_node_count = matrix.shape[0]
    original_edge_count = matrix.nnz
    sampled_matrix, original_nodes = bfs_subgraph_matrix(
        matrix, sample_nodes, seed=seed
    )
    graph = matrix_to_labeled_graph(sampled_matrix, original_nodes)

    sha256 = hashlib.sha256()
    with archive_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)

    metadata = {
        "source": "https://github.com/SparseLinearAlgebra/spla#dataset",
        "source_url": SPLA_GRAPHS[name].url,
        "archive_sha256": sha256.hexdigest(),
        "original_nodes": original_node_count,
        "original_edges": original_edge_count,
        "sampling": "bfs_v1" if sample_nodes is not None else "full",
        "sample_seed": seed,
        "labeling": "endpoint_sum_parity_v1",
        "direction": "stored_matrix_arcs",
    }
    return graph, metadata
