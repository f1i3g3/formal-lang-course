import csv

from scripts.run_experiment_2_screening import (
    ALGORITHMS,
    BASE_QUERIES,
    RESULT_FIELDS,
    Job,
    append_result_row,
    build_jobs,
    hash_result,
    job_key,
    read_result_rows,
    references_from_rows,
    successful_job_keys,
)


def make_job(algorithm="gll", repeat=0):
    return Job(
        graph="coAuthorsCiteseer",
        sample_nodes=64,
        seed=42,
        group="regular_vs_cfpq",
        query="a_star",
        variant="unambiguous",
        algorithm=algorithm,
        repeat=repeat,
    )


def test_result_hash_is_stable_and_normalized():
    expected = hash_result({(1, 2), (3, 4)})

    assert hash_result({(3, 4), (1, 2)}) == expected
    assert hash_result(set()) != expected
    assert len(expected) == 64


def test_base_a_star_jobs_include_reference_and_six_algorithms():
    jobs, specs = build_jobs(
        ["coAuthorsCiteseer"],
        sample_nodes=64,
        seed=42,
        repeats=1,
        queries=("a_star",),
    )

    assert [job.algorithm for job in jobs] == list(ALGORITHMS)
    assert jobs[0].algorithm == "hellings"
    assert (
        specs[("coAuthorsCiteseer", "regular_vs_cfpq", "a_star", "unambiguous")]
        == BASE_QUERIES["a_star"]
    )


def test_grammar_studies_have_independent_variants():
    jobs, _ = build_jobs(
        ["coAuthorsCiteseer"],
        sample_nodes=64,
        seed=42,
        repeats=1,
        algorithms=("tensor_msbfs", "gll"),
        queries=(),
        grammar_studies=True,
    )

    assert len(jobs) == 24
    assert {job.group for job in jobs} == {"grammar_size", "grammar_ambiguity"}
    assert {job.variant for job in jobs} == {
        "compact",
        "expanded",
        "unambiguous",
        "ambiguous",
    }
    for index in range(0, len(jobs), 4):
        assert [job.algorithm for job in jobs[index : index + 4]] == [
            "hellings",
            "matrix",
            "tensor_msbfs",
            "gll",
        ]


def test_matrix_is_added_as_fallback_reference():
    jobs, _ = build_jobs(
        ["coAuthorsCiteseer"],
        sample_nodes=64,
        seed=42,
        repeats=1,
        algorithms=("gll",),
        queries=("a_star",),
    )

    assert [job.algorithm for job in jobs] == ["hellings", "matrix", "gll"]


def test_hellings_is_preferred_over_recovered_matrix_reference():
    key = ("coAuthorsCiteseer", 64, 42, "regular_vs_cfpq", "a_star", "unambiguous")
    matrix_row = {
        **make_job("matrix").__dict__,
        "status": "ok",
        "result_size": 12,
        "result_sha256": "a" * 64,
    }
    hellings_row = {
        **make_job("hellings").__dict__,
        "status": "ok",
        "result_size": 12,
        "result_sha256": "b" * 64,
    }

    fallback = references_from_rows([matrix_row])[key]
    preferred = references_from_rows([matrix_row, hellings_row])[key]

    assert fallback.algorithm == "matrix"
    assert fallback.sha256 == "a" * 64
    assert preferred.algorithm == "hellings"
    assert preferred.sha256 == "b" * 64


def test_csv_append_resume_and_reference_recovery(tmp_path):
    path = tmp_path / "results.csv"
    successful = make_job("hellings")
    failed = make_job("gll")
    mismatch = make_job("matrix")
    rows = [
        {
            **successful.__dict__,
            "status": "ok",
            "result_size": 12,
            "result_sha256": "a" * 64,
        },
        {**failed.__dict__, "status": "timeout"},
        {**mismatch.__dict__, "status": "incorrect"},
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        for row in rows:
            append_result_row(stream, row)

    loaded = read_result_rows(path)
    assert list(loaded[0]) == list(RESULT_FIELDS)
    assert successful_job_keys(loaded) == {job_key(successful)}
    assert job_key(failed) not in successful_job_keys(loaded)
    assert job_key(mismatch) not in successful_job_keys(loaded)

    references = references_from_rows(loaded)
    reference = references[
        ("coAuthorsCiteseer", 64, 42, "regular_vs_cfpq", "a_star", "unambiguous")
    ]
    assert reference.size == 12
    assert reference.sha256 == "a" * 64


def test_incremental_append_preserves_previous_rows(tmp_path):
    path = tmp_path / "results.csv"
    with path.open("a", encoding="utf-8", newline="") as stream:
        append_result_row(stream, {**make_job("hellings").__dict__, "status": "ok"})
        append_result_row(stream, {**make_job("gll").__dict__, "status": "timeout"})

    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["algorithm"] for row in rows] == ["hellings", "gll"]
    assert [row["status"] for row in rows] == ["ok", "timeout"]
