"""Run the second CFPQ experiment in isolated, resource-limited processes."""

from __future__ import annotations

import os

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import argparse
import contextlib
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import networkx as nx
import numpy as np
import psutil
import scipy
from pyformlang.cfg import CFG
from scipy.sparse import load_npz, save_npz

from project.cfg_lib import (
    gll_based_cfpq,
    hellings_based_cfpq,
    matrix_based_cfpq,
    tensor_based_cfpq,
)
from project.rpq_lib import ms_bfs_based_rpq, tensor_based_rpq
from project.rsm_lib import cfg_to_rsm
from project.spla_data import (
    SPLA_GRAPHS,
    bfs_subgraph_matrix,
    download_spla_graph,
    matrix_to_labeled_graph,
    read_spla_matrix,
)

CFPQ_ALGORITHMS = ("hellings", "matrix", "tensor_msbfs", "gll")
RPQ_ALGORITHMS = ("tensor_rpq", "ms_bfs_rpq")
ALGORITHMS = CFPQ_ALGORITHMS + RPQ_ALGORITHMS
JOB_KEY_FIELDS = (
    "graph",
    "sample_nodes",
    "seed",
    "group",
    "query",
    "variant",
    "algorithm",
    "repeat",
)
RESULT_FIELDS = JOB_KEY_FIELDS + (
    "grammar",
    "regex",
    "nodes",
    "edges",
    "status",
    "elapsed_seconds",
    "algorithm_seconds",
    "worker_peak_rss_mb",
    "parent_observed_peak_rss_mb",
    "result_size",
    "result_sha256",
    "correct",
    "correctness_reference",
    "reference_result_size",
    "reference_result_sha256",
    "timeout_seconds",
    "memory_limit_mb",
    "started_utc",
    "worker_exitcode",
    "stdout_log",
    "stderr_log",
    "detail",
)


@dataclass(frozen=True)
class QuerySpec:
    name: str
    grammar: str
    group: str
    variant: str
    regex: str | None = None


@dataclass(frozen=True)
class Job:
    graph: str
    sample_nodes: int
    seed: int
    group: str
    query: str
    variant: str
    algorithm: str
    repeat: int


@dataclass(frozen=True)
class PreparedGraph:
    name: str
    matrix_path: Path
    nodes_path: Path
    metadata_path: Path
    metadata: dict


@dataclass(frozen=True)
class ReferenceResult:
    algorithm: str
    size: int
    sha256: str


BASE_QUERIES = {
    "a_star": QuerySpec(
        "a_star",
        "S -> $ | a S",
        group="regular_vs_cfpq",
        variant="unambiguous",
        regex="a*",
    ),
    "ab_star": QuerySpec(
        "ab_star",
        "S -> $ | a b S",
        group="regular_vs_cfpq",
        variant="compact",
        regex="(a b)*",
    ),
    "dyck": QuerySpec(
        "dyck",
        "S -> $ | a S b S",
        group="cfpq_dyck",
        variant="unambiguous",
    ),
}

GRAMMAR_STUDIES = (
    QuerySpec(
        "ab_star",
        "S -> $ | a b S",
        group="grammar_size",
        variant="compact",
    ),
    QuerySpec(
        "ab_star",
        "S -> $ | S S1\nS1 -> a b",
        group="grammar_size",
        variant="expanded",
    ),
    QuerySpec(
        "a_star",
        "S -> $ | a S",
        group="grammar_ambiguity",
        variant="unambiguous",
    ),
    QuerySpec(
        "a_star",
        "S -> $ | S S | a",
        group="grammar_ambiguity",
        variant="ambiguous",
    ),
    QuerySpec(
        "dyck",
        "S -> $ | a S b S",
        group="grammar_ambiguity",
        variant="unambiguous",
    ),
    QuerySpec(
        "dyck",
        "S -> $ | a S b | S S",
        group="grammar_ambiguity",
        variant="ambiguous",
    ),
)


class PeakRSSSampler:
    """Sample the current process RSS while the measured algorithm runs."""

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.peak_bytes = self.process.memory_info().rss

    def _sample(self):
        while not self.stop_event.is_set():
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            self.stop_event.wait(self.interval)
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback_value):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        return False

    @property
    def peak_mb(self):
        return self.peak_bytes / 1024**2


class Tee:
    """Write parent-process output to the console and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_result(result: set[tuple[int, int]]) -> str:
    """Return a stable hash without retaining the result in the parent process."""
    normalized = sorted((int(source), int(target)) for source, target in result)
    serialized = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def job_key(job_or_row: Job | dict) -> tuple[str, ...]:
    row = asdict(job_or_row) if isinstance(job_or_row, Job) else job_or_row
    return tuple(str(row[field]) for field in JOB_KEY_FIELDS)


def reference_key(job: Job) -> tuple[str, int, int, str, str, str]:
    return (
        job.graph,
        job.sample_nodes,
        job.seed,
        job.group,
        job.query,
        job.variant,
    )


def read_result_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def successful_job_keys(rows: list[dict]) -> set[tuple[str, ...]]:
    """Only successful rows are resumed; failures and mismatches are retried."""
    return {job_key(row) for row in rows if row.get("status") == "ok"}


def references_from_rows(rows: list[dict]) -> dict[tuple, ReferenceResult]:
    """Recover matrix fallbacks first, then prefer successful Hellings references."""
    references = {}
    for algorithm in ("matrix", "hellings"):
        for row in rows:
            if (
                row.get("status") == "ok"
                and row.get("algorithm") == algorithm
                and row.get("result_sha256")
            ):
                job = Job(
                    graph=row["graph"],
                    sample_nodes=int(row["sample_nodes"]),
                    seed=int(row["seed"]),
                    group=row["group"],
                    query=row["query"],
                    variant=row["variant"],
                    algorithm=algorithm,
                    repeat=int(row["repeat"]),
                )
                references[reference_key(job)] = ReferenceResult(
                    algorithm=algorithm,
                    size=int(row["result_size"]),
                    sha256=row["result_sha256"],
                )
    return references


def append_result_row(stream, row: dict):
    """Append and durably flush one configuration before starting the next one."""
    writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS, extrasaction="ignore")
    if stream.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()
    os.fsync(stream.fileno())


def build_jobs(
    graph_names: list[str],
    sample_nodes: int,
    seed: int,
    repeats: int,
    algorithms: tuple[str, ...] = ALGORITHMS,
    queries: tuple[str, ...] = tuple(BASE_QUERIES),
    grammar_studies: bool = False,
) -> tuple[list[Job], dict[tuple, QuerySpec]]:
    """Build deterministic jobs with preferred and fallback references first."""
    variants = [BASE_QUERIES[name] for name in queries]
    if grammar_studies:
        variants.extend(GRAMMAR_STUDIES)

    jobs = []
    specs = {}
    for graph_name in graph_names:
        for spec in variants:
            targets = [
                algorithm
                for algorithm in algorithms
                if algorithm != "hellings"
                and (algorithm in CFPQ_ALGORITHMS or spec.regex is not None)
            ]
            if targets and "matrix" not in targets:
                targets.insert(0, "matrix")
            if "hellings" not in algorithms and not targets:
                continue
            spec_key = (graph_name, spec.group, spec.name, spec.variant)
            specs[spec_key] = spec
            for repeat in range(repeats):
                common = {
                    "graph": graph_name,
                    "sample_nodes": sample_nodes,
                    "seed": seed,
                    "group": spec.group,
                    "query": spec.name,
                    "variant": spec.variant,
                    "repeat": repeat,
                }
                jobs.append(Job(algorithm="hellings", **common))
                jobs.extend(Job(algorithm=algorithm, **common) for algorithm in targets)
    return jobs, specs


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_graph(
    name: str, sample_nodes: int, seed: int, output_dir: Path
) -> PreparedGraph:
    """Prepare a reusable CSR sample once, outside all algorithm measurements."""
    prepared_dir = output_dir / "prepared" / f"{name}_{sample_nodes}_{seed}"
    matrix_path = prepared_dir / "matrix.npz"
    nodes_path = prepared_dir / "original_nodes.npy"
    metadata_path = prepared_dir / "metadata.json"
    if matrix_path.exists() and nodes_path.exists() and metadata_path.exists():
        return PreparedGraph(
            name,
            matrix_path,
            nodes_path,
            metadata_path,
            json.loads(metadata_path.read_text(encoding="utf-8")),
        )

    print(f"Preparing {name}: BFS sample of {sample_nodes} nodes", flush=True)
    archive_path = download_spla_graph(name, ROOT / "data" / "spla")
    matrix = read_spla_matrix(archive_path)
    sampled, original_nodes = bfs_subgraph_matrix(matrix, sample_nodes, seed=seed)
    metadata = {
        "graph": name,
        "source": "https://github.com/SparseLinearAlgebra/spla#dataset",
        "source_url": SPLA_GRAPHS[name].url,
        "archive_sha256": _file_sha256(archive_path),
        "original_nodes": matrix.shape[0],
        "original_edges": matrix.nnz,
        "sampling": "bfs_v1",
        "sample_seed": seed,
        "sample_nodes": sampled.shape[0],
        "sample_edges": sampled.nnz,
        "labeling": "endpoint_sum_parity_v1",
        "direction": "stored_matrix_arcs",
    }
    prepared_dir.mkdir(parents=True, exist_ok=True)
    save_npz(matrix_path, sampled.tocsr())
    np.save(nodes_path, original_nodes)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared {sampled.shape[0]} nodes and {sampled.nnz} arcs: {prepared_dir}",
        flush=True,
    )
    return PreparedGraph(name, matrix_path, nodes_path, metadata_path, metadata)


def load_prepared_graph(prepared: PreparedGraph) -> nx.MultiDiGraph:
    matrix = load_npz(prepared.matrix_path).tocsr()
    original_nodes = np.load(prepared.nodes_path, allow_pickle=False)
    return matrix_to_labeled_graph(matrix, original_nodes)


def execute_algorithm(algorithm: str, grammar_text: str, regex: str | None, graph):
    """Execute one full query call, including CFG normalization or RSM construction."""
    nodes = set(graph.nodes)
    if algorithm == "hellings":
        return hellings_based_cfpq(CFG.from_text(grammar_text), graph, nodes, nodes)
    if algorithm == "matrix":
        return matrix_based_cfpq(CFG.from_text(grammar_text), graph, nodes, nodes)
    if algorithm == "tensor_msbfs":
        rsm = cfg_to_rsm(CFG.from_text(grammar_text))
        return tensor_based_cfpq(rsm, graph, nodes, nodes)
    if algorithm == "gll":
        rsm = cfg_to_rsm(CFG.from_text(grammar_text))
        return gll_based_cfpq(rsm, graph, nodes, nodes)
    if algorithm == "tensor_rpq":
        return tensor_based_rpq(regex, graph, nodes, nodes)
    if algorithm == "ms_bfs_rpq":
        return ms_bfs_based_rpq(regex, graph, nodes, nodes)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def worker_entry(
    job: Job,
    spec: QuerySpec,
    prepared: PreparedGraph,
    expected: ReferenceResult | None,
    connection,
    log_stem: str,
):
    """Load the prepared sample in the child and return only compact result metrics."""
    stdout_path = Path(f"{log_stem}.stdout.log")
    stderr_path = Path(f"{log_stem}.stderr.log")
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        stdout_path.open("w", encoding="utf-8") as stdout_stream,
        stderr_path.open("w", encoding="utf-8") as stderr_stream,
        contextlib.redirect_stdout(stdout_stream),
        contextlib.redirect_stderr(stderr_stream),
    ):
        try:
            print(f"START {job}", flush=True)
            graph = load_prepared_graph(prepared)
            with PeakRSSSampler() as sampler:
                started = time.perf_counter()
                result = execute_algorithm(
                    job.algorithm, spec.grammar, spec.regex, graph
                )
                seconds = time.perf_counter() - started
            result_size = len(result)
            result_sha256 = hash_result(result)
            correct = None
            status = "ok"
            detail = ""
            if expected is not None:
                correct = (
                    result_size == expected.size and result_sha256 == expected.sha256
                )
                if not correct:
                    status = "incorrect"
                    detail = (
                        f"Result differs from {expected.algorithm} reference: "
                        f"actual size/hash {result_size}/{result_sha256}, "
                        f"expected {expected.size}/{expected.sha256}"
                    )
            payload = {
                "status": status,
                "algorithm_seconds": seconds,
                "worker_peak_rss_mb": sampler.peak_mb,
                "result_size": result_size,
                "result_sha256": result_sha256,
                "correct": correct,
                "detail": detail,
            }
            print(f"FINISH {status} in {seconds:.6f} s", flush=True)
        except MemoryError:
            payload = {
                "status": "out_of_memory",
                "detail": traceback.format_exc(),
            }
        except Exception:  # noqa: BLE001 - worker errors must reach the parent as CSV rows
            payload = {"status": "error", "detail": traceback.format_exc()}
        try:
            connection.send(payload)
        finally:
            connection.close()


def _terminate_process(process: mp.Process):
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)


def run_isolated(
    job: Job,
    spec: QuerySpec,
    prepared: PreparedGraph,
    expected: ReferenceResult | None,
    timeout: float,
    memory_limit_mb: float | None,
    log_stem: Path,
) -> dict:
    """Run one job, enforcing wall-clock and optional parent-observed RSS limits."""
    context = mp.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=worker_entry,
        args=(job, spec, prepared, expected, child_connection, str(log_stem)),
        daemon=False,
    )
    started = time.perf_counter()
    process.start()
    child_connection.close()
    process_psutil = psutil.Process(process.pid)
    observed_peak_mb = 0.0
    payload = None
    status = "ok"
    detail = ""
    try:
        while True:
            if parent_connection.poll(0.02):
                payload = parent_connection.recv()
                break
            try:
                observed_peak_mb = max(
                    observed_peak_mb, process_psutil.memory_info().rss / 1024**2
                )
            except psutil.Error:
                pass
            elapsed = time.perf_counter() - started
            if elapsed >= timeout:
                status = "timeout"
                detail = f"Exceeded wall-clock limit of {timeout:.3f} s"
                break
            if memory_limit_mb is not None and observed_peak_mb > memory_limit_mb:
                status = "memory_limit"
                detail = (
                    f"Observed RSS {observed_peak_mb:.1f} MiB exceeded "
                    f"limit {memory_limit_mb:.1f} MiB"
                )
                break
            if not process.is_alive():
                break

        if status != "ok":
            _terminate_process(process)
        else:
            process.join(timeout=5)
            if process.is_alive():
                _terminate_process(process)
        if payload is None and status == "ok" and parent_connection.poll(0.2):
            payload = parent_connection.recv()
        if payload is None and status == "ok":
            status = "out_of_memory" if process.exitcode == -9 else "error"
            detail = f"Worker exited with code {process.exitcode} without a result"
    finally:
        _terminate_process(process)
        parent_connection.close()

    elapsed = time.perf_counter() - started
    if status == "timeout":
        elapsed = timeout
    result = {
        "status": status,
        "elapsed_seconds": elapsed,
        "parent_observed_peak_rss_mb": observed_peak_mb,
        "detail": detail,
        "worker_exitcode": process.exitcode,
        "algorithm_seconds": None,
        "worker_peak_rss_mb": None,
        "result_size": None,
        "result_sha256": None,
        "correct": None,
    }
    if payload is not None:
        result.update(payload)
        result["elapsed_seconds"] = elapsed
    process.close()
    return result


def environment_info(args: argparse.Namespace) -> dict:
    return {
        "captured_utc": utc_now(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_mb": round(psutil.virtual_memory().total / 1024**2, 1),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "networkx": nx.__version__,
        "psutil": psutil.__version__,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "args": vars(args),
        "base_queries": {name: asdict(spec) for name, spec in BASE_QUERIES.items()},
        "grammar_studies": [asdict(spec) for spec in GRAMMAR_STUDIES],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graphs", nargs="+", default=list(SPLA_GRAPHS), choices=SPLA_GRAPHS
    )
    parser.add_argument("--sample-nodes", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--memory-limit-mb", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grammar-studies", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "experiment_2_results" / "screening"
    )
    parser.add_argument(
        "--algorithms", nargs="+", default=list(ALGORITHMS), choices=ALGORITHMS
    )
    parser.add_argument(
        "--queries", nargs="+", default=list(BASE_QUERIES), choices=BASE_QUERIES
    )
    parser.add_argument("--max-jobs", type=int, default=None)
    args = parser.parse_args(argv)
    if args.sample_nodes < 1 or args.repeats < 1 or args.timeout <= 0:
        parser.error("sample-nodes and repeats must be positive; timeout must be > 0")
    if args.memory_limit_mb is not None and args.memory_limit_mb <= 0:
        parser.error("memory-limit-mb must be > 0")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("max-jobs must be positive")
    return args


def run_screening(args: argparse.Namespace) -> list[dict]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    results_path = args.output_dir / "results.csv"
    old_rows = read_result_rows(results_path) if args.resume else []
    completed = successful_job_keys(old_rows)
    references = references_from_rows(old_rows)
    (args.output_dir / "environment.json").write_text(
        json.dumps(environment_info(args), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    jobs, specs = build_jobs(
        args.graphs,
        args.sample_nodes,
        args.seed,
        args.repeats,
        tuple(args.algorithms),
        tuple(args.queries),
        args.grammar_studies,
    )
    prepared_graphs = {
        name: prepare_graph(name, args.sample_nodes, args.seed, args.output_dir)
        for name in args.graphs
    }
    rows = []
    skipped = 0
    attempted = 0
    with results_path.open("a", encoding="utf-8", newline="") as stream:
        for job in jobs:
            if args.max_jobs is not None and attempted >= args.max_jobs:
                break
            if job_key(job) in completed:
                skipped += 1
                continue
            attempted += 1
            spec = specs[(job.graph, job.group, job.query, job.variant)]
            prepared = prepared_graphs[job.graph]
            expected = references.get(reference_key(job))
            log_stem = logs_dir / (
                f"{run_id}_{job.graph}_{job.group}_{job.query}_{job.variant}_"
                f"{job.algorithm}_r{job.repeat}"
            )
            started_utc = utc_now()
            print(f"RUN {job}", flush=True)
            if expected is None and job.algorithm not in ("hellings", "matrix"):
                outcome = {
                    "status": "error",
                    "elapsed_seconds": 0.0,
                    "detail": "No successful Hellings or matrix reference; job was not executed",
                    "worker_exitcode": None,
                }
            else:
                outcome = run_isolated(
                    job,
                    spec,
                    prepared,
                    expected,
                    args.timeout,
                    args.memory_limit_mb,
                    log_stem,
                )
            row = asdict(job) | {
                "grammar": spec.grammar,
                "regex": spec.regex,
                "nodes": prepared.metadata["sample_nodes"],
                "edges": prepared.metadata["sample_edges"],
                "timeout_seconds": args.timeout,
                "memory_limit_mb": args.memory_limit_mb,
                "started_utc": started_utc,
                "correctness_reference": expected.algorithm if expected else "",
                "reference_result_size": expected.size if expected else None,
                "reference_result_sha256": expected.sha256 if expected else None,
                "stdout_log": f"{log_stem}.stdout.log",
                "stderr_log": f"{log_stem}.stderr.log",
                **outcome,
            }
            append_result_row(stream, row)
            rows.append(row)
            if (
                job.algorithm in ("hellings", "matrix")
                and outcome["status"] == "ok"
                and reference_key(job) not in references
            ):
                references[reference_key(job)] = ReferenceResult(
                    algorithm=job.algorithm,
                    size=outcome["result_size"],
                    sha256=outcome["result_sha256"],
                )
            print(
                f"DONE {outcome['status']}: {outcome['elapsed_seconds']:.3f} s; "
                f"detail: {outcome.get('detail', '')}",
                flush=True,
            )

    print(
        f"Attempted {attempted}; resumed successful jobs skipped: {skipped}", flush=True
    )
    print(f"Results: {results_path}", flush=True)
    return rows


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    with (
        (logs_dir / f"{run_id}_parent.stdout.log").open(
            "a", encoding="utf-8"
        ) as stdout_log,
        (logs_dir / f"{run_id}_parent.stderr.log").open(
            "a", encoding="utf-8"
        ) as stderr_log,
        contextlib.redirect_stdout(Tee(sys.stdout, stdout_log)),
        contextlib.redirect_stderr(Tee(sys.stderr, stderr_log)),
    ):
        run_screening(args)


if __name__ == "__main__":
    main()
