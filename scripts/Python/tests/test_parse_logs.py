"""
Golden test of tnl-spmv-benchmark-parse-logs.py: the table is built from a
small synthetic log and its speed-ups are compared with the values computed
by hand below.

Run by `python3 -m pytest scripts/Python/tests`.
"""

import importlib.util
import json
import math
import os

import pandas as pd
import pytest

import SpeedupRatios
import TableVerification
from BenchmarkTable import get_flat_df

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_parse_logs():
    path = os.path.join(SCRIPTS_DIR, "tnl-spmv-benchmark-parse-logs.py")
    spec = importlib.util.spec_from_file_location("parse_logs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# (matrix, format, performer, launch config, time median, bandwidth)
RESULTS = [
    # matrix A on the CPU
    ("A", "CSR", "CPU", "1 thread", 8.0, 1.0),
    ("A", "CSR", "CPU", "4 threads", 2.5, 1.0),
    ("A", "Hypre", "CPU", "4 threads", 5.0, 1.0),
    ("A", "Ginkgo", "CPU", "4 threads", 4.0, 1.0),
    # matrix A on CUDA: the libraries, the best of each one is marked
    ("A", "cusparse", "CUDA", "Default", 1.0, 1.0),
    ("A", "cusparse", "CUDA", "CSR_ALG2", 0.8, 1.0),  # best cuSPARSE
    ("A", "cusparse SlicedEll", "CUDA", "Default", 0.9, 1.0),
    ("A", "Ginkgo", "CUDA", "classical", 1.2, 1.0),  # best Ginkgo
    ("A", "Ginkgo Ell", "CUDA", "Default", 1.6, 1.0),
    ("A", "Ginkgo Sparselib", "CUDA", "Default", 0.5, 1.0),  # calls cuSPARSE, not a kernel of Ginkgo
    ("A", "Hypre", "CUDA", "Default", 2.0, 1.0),
    ("A", "Hypre", "CUDA", "Internal", 1.5, 1.0),  # best Hypre
    ("A", "LightSpMV Vector", "CUDA", "Default", 0.6, 80.0),
    # matrix A on CUDA: TNL
    ("A", "CSR", "CUDA", "1 TPS", 0.4, 1.0),
    ("A", "CSR", "CUDA", "Light CSR", 0.5, 100.0),
    ("A", "Binary CSR", "CUDA", "1 TPS", 0.32, 1.0),
    ("A", "Sorted CSR", "CUDA", "1 TPS", 0.5, 1.0),
    ("A", "BiEllpack", "CUDA", "1 TPS", 1.0, 1.0),
    ("A", "Legacy BiEllpack", "CUDA", "Default", 2.0, 1.0),
    # matrix B: only cuSPARSE, its best algorithm is another one than for A
    ("B", "CSR", "CPU", "1 thread", 4.0, 1.0),
    ("B", "cusparse", "CUDA", "Default", 0.3, 1.0),  # best cuSPARSE
    ("B", "cusparse", "CUDA", "CSR_ALG2", 0.6, 1.0),
    ("B", "CSR", "CUDA", "1 TPS", 0.5, 1.0),
    ("B", "Sorted CSR", "CUDA", "1 TPS", 0.25, 1.0),
]

# (matrix, format, device, launch config, column) -> value, computed by hand
EXPECTED = {
    # CPU: multi-threaded run vs. one thread, efficiency, TNL vs. the libraries
    ("A", "CSR", "CPU", "4 threads", "speed-up"): 8.0 / 2.5,
    ("A", "CSR", "CPU", "4 threads", "eff."): 8.0 / 2.5 / 4,
    ("A", "Hypre", "CPU", "4 threads", "TNL speed-up"): 5.0 / 2.5,
    ("A", "Ginkgo", "CPU", "4 threads", "TNL speed-up"): 4.0 / 2.5,
    # cuSPARSE: no speed-up vs. itself, CSR CPU only for the other formats than "cusparse"
    ("A", "cusparse", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 1.0,
    ("A", "cusparse", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 1.0,
    ("A", "cusparse", "CUDA", "CSR_ALG2", "speed-up vs Hypre"): 1.5 / 0.8,
    ("A", "cusparse", "CUDA", "CSR_ALG2", "speed-up vs Ginkgo"): 1.2 / 0.8,
    ("A", "cusparse SlicedEll", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 0.9,
    ("A", "cusparse SlicedEll", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 0.9,
    ("A", "cusparse SlicedEll", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 0.9,
    # Ginkgo: no speed-up vs. itself, except Ginkgo Sparselib
    ("A", "Ginkgo", "CUDA", "classical", "speed-up vs CSR CPU"): 8.0 / 1.2,
    ("A", "Ginkgo", "CUDA", "classical", "speed-up vs cusparse"): 0.8 / 1.2,
    ("A", "Ginkgo", "CUDA", "classical", "speed-up vs Hypre"): 1.5 / 1.2,
    ("A", "Ginkgo Ell", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 1.6,
    ("A", "Ginkgo Ell", "CUDA", "Default", "speed-up vs cusparse"): 0.8 / 1.6,
    ("A", "Ginkgo Ell", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 1.6,
    ("A", "Ginkgo Sparselib", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 0.5,
    ("A", "Ginkgo Sparselib", "CUDA", "Default", "speed-up vs cusparse"): 0.8 / 0.5,
    ("A", "Ginkgo Sparselib", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 0.5,
    ("A", "Ginkgo Sparselib", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 0.5,
    # Hypre: no speed-up vs. itself
    ("A", "Hypre", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 2.0,
    ("A", "Hypre", "CUDA", "Default", "speed-up vs cusparse"): 0.8 / 2.0,
    ("A", "Hypre", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 2.0,
    ("A", "Hypre", "CUDA", "Internal", "speed-up vs CSR CPU"): 8.0 / 1.5,
    ("A", "Hypre", "CUDA", "Internal", "speed-up vs cusparse"): 0.8 / 1.5,
    ("A", "Hypre", "CUDA", "Internal", "speed-up vs Ginkgo"): 1.2 / 1.5,
    ("A", "LightSpMV Vector", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 0.6,
    ("A", "LightSpMV Vector", "CUDA", "Default", "speed-up vs cusparse"): 0.8 / 0.6,
    ("A", "LightSpMV Vector", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 0.6,
    ("A", "LightSpMV Vector", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 0.6,
    # TNL
    ("A", "CSR", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 8.0 / 0.4,
    ("A", "CSR", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.8 / 0.4,
    ("A", "CSR", "CUDA", "1 TPS", "speed-up vs Hypre"): 1.5 / 0.4,
    ("A", "CSR", "CUDA", "1 TPS", "speed-up vs Ginkgo"): 1.2 / 0.4,
    ("A", "CSR", "CUDA", "Light CSR", "speed-up vs CSR CPU"): 8.0 / 0.5,
    ("A", "CSR", "CUDA", "Light CSR", "speed-up vs cusparse"): 0.8 / 0.5,
    ("A", "CSR", "CUDA", "Light CSR", "speed-up vs Hypre"): 1.5 / 0.5,
    ("A", "CSR", "CUDA", "Light CSR", "speed-up vs Ginkgo"): 1.2 / 0.5,
    ("A", "CSR", "CUDA", "Light CSR", "speed-up vs LightSpMV Vector"): 100.0 / 80.0,  # by the bandwidth
    ("A", "Binary CSR", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 8.0 / 0.32,
    ("A", "Binary CSR", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.8 / 0.32,
    ("A", "Binary CSR", "CUDA", "1 TPS", "speed-up vs Hypre"): 1.5 / 0.32,
    ("A", "Binary CSR", "CUDA", "1 TPS", "speed-up vs Ginkgo"): 1.2 / 0.32,
    ("A", "Binary CSR", "CUDA", "1 TPS", "speed-up vs non-binary"): 0.4 / 0.32,
    ("A", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 8.0 / 0.5,
    ("A", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.8 / 0.5,
    ("A", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs Hypre"): 1.5 / 0.5,
    ("A", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs Ginkgo"): 1.2 / 0.5,
    ("A", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs non-sorted"): 0.4 / 0.5,
    ("A", "BiEllpack", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 8.0 / 1.0,
    ("A", "BiEllpack", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.8 / 1.0,
    ("A", "BiEllpack", "CUDA", "1 TPS", "speed-up vs Hypre"): 1.5 / 1.0,
    ("A", "BiEllpack", "CUDA", "1 TPS", "speed-up vs Ginkgo"): 1.2 / 1.0,
    ("A", "BiEllpack", "CUDA", "1 TPS", "speed-up vs Legacy BiEllpack"): 2.0 / 1.0,
    ("A", "Legacy BiEllpack", "CUDA", "Default", "speed-up vs CSR CPU"): 8.0 / 2.0,
    ("A", "Legacy BiEllpack", "CUDA", "Default", "speed-up vs cusparse"): 0.8 / 2.0,
    ("A", "Legacy BiEllpack", "CUDA", "Default", "speed-up vs Hypre"): 1.5 / 2.0,
    ("A", "Legacy BiEllpack", "CUDA", "Default", "speed-up vs Ginkgo"): 1.2 / 2.0,
    # matrix B
    ("B", "CSR", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 4.0 / 0.5,
    ("B", "CSR", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.3 / 0.5,
    ("B", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs CSR CPU"): 4.0 / 0.25,
    ("B", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs cusparse"): 0.3 / 0.25,
    ("B", "Sorted CSR", "CUDA", "1 TPS", "speed-up vs non-sorted"): 0.5 / 0.25,
}

# The best CSR on the CPU: for the matrix A with 4 threads (2.5 instead of 8.0
# with one thread), for the matrix B with one thread (4.0). The speed-ups
# compared to it are those compared to one thread scaled by the ratio.
BEST_CSR_CPU_THREADS = {"A": 4, "B": 1}
BEST_CSR_CPU_RATIO = {"A": 2.5 / 8.0, "B": 4.0 / 4.0}
EXPECTED.update(
    {
        (matrix, format, device, launch_config, "speed-up vs best CSR CPU"): value * BEST_CSR_CPU_RATIO[matrix]
        for (matrix, format, device, launch_config, column), value in list(EXPECTED.items())
        if column == "speed-up vs CSR CPU"
    }
)

MATRICES = {"A": (100, 100, 500), "B": (200, 200, 1000)}


def write_inputs(directory):
    log = os.path.join(directory, "spmv.log")
    with open(log, "w") as file:
        for matrix, format, performer, launch_config, time, bandwidth in RESULTS:
            record = {
                "matrix name": matrix,
                "transposed": "false",
                "precision": "double",
                "format": format,
                "launch cfg.": launch_config,
                "device": "host" if performer == "CPU" else "cuda",
                "performer": performer,
                "time": f"{time:e}",
                "time_median": f"{time:e}",
                "bandwidth": f"{bandwidth:e}",
                "loops": "10",
                "CSR Diff.Max": "0.000000e+00",
                "CSR Diff.L2": "0.000000e+00",
            }
            file.write(json.dumps(record) + "\n")
    matrix_info = os.path.join(directory, "matrix-info.jsonl")
    with open(matrix_info, "w") as file:
        for matrix, (rows, columns, nonzeros) in MATRICES.items():
            record = {
                "matrix name": matrix,
                "transposed": "false",
                "symmetric": "false",
                "structurally symmetric": "false",
                "rows": str(rows),
                "columns": str(columns),
                "nonzeros": str(nonzeros),
            }
            file.write(json.dumps(record) + "\n")
    return log, matrix_info


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    directory = tmp_path_factory.mktemp("parse-logs")
    log, matrix_info = write_inputs(directory)
    parse_logs = load_parse_logs()
    args = parse_logs.get_arg_parser().parse_args(["-i", log, "--matrix-info", matrix_info])
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        tables, checks = parse_logs.build_tables(args)
        records = parse_logs.parse_input_files([log], None, parse_logs.load_matrix_info(matrix_info))
    finally:
        os.chdir(cwd)
    return tables, checks, records


def table_values(table):
    flat = get_flat_df(table["df"], False)
    values = TableVerification.table_ratios(flat)
    return {
        (row["matrix name"], row["format"], row["device"], row["launch config"], row["column"]): row["value"]
        for _, row in values.iterrows()
    }


def test_speedups_are_the_expected_ones(built):
    tables, _, _ = built
    actual = table_values(tables["original"])
    missing = sorted(set(EXPECTED) - set(actual))
    unexpected = sorted(set(actual) - set(EXPECTED))
    wrong = sorted(key for key in set(EXPECTED) & set(actual) if not math.isclose(actual[key], EXPECTED[key]))
    assert not missing, f"missing in the table: {missing}"
    assert not unexpected, f"not expected: {[(key, actual[key]) for key in unexpected]}"
    assert not wrong, f"wrong values: {[(key, actual[key], EXPECTED[key]) for key in wrong]}"


def test_best_csr_cpu_threads(built):
    tables, _, _ = built
    flat = get_flat_df(tables["original"]["df"], False)
    actual = flat.groupby("matrix name")["best CSR CPU threads"].agg(set).to_dict()
    assert actual == {matrix: {threads} for matrix, threads in BEST_CSR_CPU_THREADS.items()}


def test_specification_gives_the_expected_speedups(built):
    _, _, records = built
    results = SpeedupRatios.records_table(records, 1.0)
    expected = SpeedupRatios.expected_ratios(results)
    computed = {
        (row["matrix name"], row["format"], row["device"], row["launch config"], row["column"]): row["value"]
        for _, row in expected.iterrows()
    }
    assert set(computed) == set(EXPECTED)
    for key, value in EXPECTED.items():
        assert math.isclose(computed[key], value), key


def test_checks_pass(built):
    tables, checks, _ = built
    assert tables["transposed"] is None
    for check in checks:
        assert check.errors == 0, check.report()


def test_verification_reveals_a_wrong_speedup(built):
    tables, _, records = built
    table = dict(tables["original"])
    df = table["df"].copy()
    column = ("CSR", "CUDA", "1 TPS", "speed-up", "cusparse")
    row = df.index[df[("Matrix name", "", "", "", "")] == "A"][0]
    df.loc[row, column] = df.loc[row, column] * 1.1
    table["df"] = df
    # the table stores the bandwidth in TB/s, the logs in GB/s
    checks = TableVerification.verify_table("original", table, records[~records["transposed"]], 1 / 1024)
    assert checks.errors == 1, checks.report()
    assert "speed-up vs cusparse" in checks.report()
