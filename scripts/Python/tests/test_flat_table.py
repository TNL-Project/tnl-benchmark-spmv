"""
Test of tnl-spmv-benchmark-flat-table.py: its table must agree with the flat
form of the table built by tnl-spmv-benchmark-parse-logs.py (its
--flat-export) from the same logs, for the original and the transposed
matrices, with and without --fill-transposed.

Run by `python3 -m pytest scripts/Python/tests`.
"""

import importlib.util
import json
import os

import pandas as pd
import pytest

from BenchmarkTable import get_flat_df
from test_parse_logs import RESULTS, SCRIPTS_DIR, load_parse_logs

# rows, columns, nonzeros and the structural symmetry of the matrices
MATRICES = {"A": (100, 100, 500, False), "B": (200, 200, 1000, True)}
# the transposition of A is benchmarked, B is structurally symmetric
TRANSPOSED_TIME_FACTOR = 1.5

ROW_KEY = ["matrix name", "transposed", "format", "device", "launch config"]


def load_flat_table():
    path = os.path.join(SCRIPTS_DIR, "tnl-spmv-benchmark-flat-table.py")
    spec = importlib.util.spec_from_file_location("flat_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(matrix, transposed, format, performer, launch_config, time, bandwidth):
    return {
        "matrix name": matrix,
        "transposed": "true" if transposed else "false",
        "precision": "double",
        "format": format,
        "launch cfg.": launch_config,
        "device": "host" if performer == "CPU" else "cuda",
        "performer": performer,
        "time": f"{time:e}",
        "time_median": f"{time:e}",
        "bandwidth": f"{bandwidth:e}",
        "loops": "10",
        "CSR Diff.Max": "0.000000e+00" if performer == "CPU" else "1.000000e-12",
        "CSR Diff.L2": "0.000000e+00",
    }


def write_inputs(directory):
    log = os.path.join(directory, "spmv.log")
    with open(log, "w") as file:
        for matrix, format, performer, launch_config, time, bandwidth in RESULTS:
            file.write(json.dumps(record(matrix, False, format, performer, launch_config, time, bandwidth)) + "\n")
            if matrix == "A":
                time = time * TRANSPOSED_TIME_FACTOR
                file.write(json.dumps(record(matrix, True, format, performer, launch_config, time, bandwidth)) + "\n")
    matrix_info = os.path.join(directory, "matrix-info.jsonl")
    with open(matrix_info, "w") as file:
        for matrix, (rows, columns, nonzeros, symmetric) in MATRICES.items():
            for transposed in [False, True]:
                info = {
                    "matrix name": matrix,
                    "transposed": "true" if transposed else "false",
                    "symmetric": "false",
                    "structurally symmetric": "true" if symmetric else "false",
                    "rows": str(columns if transposed else rows),
                    "columns": str(rows if transposed else columns),
                    "nonzeros": str(nonzeros),
                }
                file.write(json.dumps(info) + "\n")
    return log, matrix_info


# the failed benchmarks (matrix, transposed, format, performer, launch config, padding test):
# a launch config which fails on all matrices, written before the results of the
# format, a failure of a launch config with results on another matrix, of the
# variant without the test of the padding elements, of a transposed matrix and
# of the structurally symmetric matrix B (whose results fill the transposed
# table, in the columns of the transposed A: parse-logs leaves out the others)
ERRORS = [
    ("A", False, "CSR", "CUDA", "Overflow", "yes"),
    ("B", False, "BiEllpack", "CUDA", "1 TPS", "yes"),
    ("A", False, "CSR", "CUDA", "1 TPS", "no"),
    ("A", True, "BiEllpack", "CUDA", "2 TPS", "yes"),
    ("B", False, "Ginkgo Ell", "CUDA", "Default", "N/A"),
    # a matrix with no result
    ("C", False, "CSR", "CUDA", "1 TPS", "yes"),
]
# rows, columns and nonzeros of C
MATRIX_C = (300, 300, 900)
# the failed benchmarks which cannot be in the table: without the performer
# and of the excluded format
UNKEYED_ERRORS = [
    {"format": "CSR", "launch cfg.": "Default"},
    {"format": "CSR Light Automatic", "launch cfg.": "Default", "performer": "CUDA", "device": "cuda"},
]
ERROR_MESSAGE = "Index overflow: the number of elements does not fit into the index type"


def error_record(matrix, transposed, format, performer, launch_config, padding_test):
    return {
        "matrix name": matrix,
        "transposed": "true" if transposed else "false",
        "precision": "double",
        "format": format,
        "launch cfg.": launch_config,
        "padding test": padding_test,
        "device": "host" if performer == "CPU" else "cuda",
        "performer": performer,
        "error": f"{ERROR_MESSAGE} ({matrix}, {format}, {launch_config})",
    }


def write_inputs_with_errors(directory):
    """
    The inputs of write_inputs() with the failed benchmarks (ERRORS, UNKEYED_ERRORS),
    the first of them before all the results
    """
    log, matrix_info = write_inputs(directory)
    with open(log) as file:
        results = file.read().splitlines()
    # a benchmark which did not fail with an empty message
    results[0] = json.dumps({**json.loads(results[0]), "error": ""})
    with open(log, "w") as file:
        file.write(json.dumps(error_record(*ERRORS[0])) + "\n")
        file.write("\n".join(results) + "\n")
        for error in ERRORS[1:]:
            file.write(json.dumps(error_record(*error)) + "\n")
        for error in UNKEYED_ERRORS:
            record = {"matrix name": "A", "transposed": "false", "precision": "double", "error": ERROR_MESSAGE}
            file.write(json.dumps({**record, **error}) + "\n")
    with open(matrix_info, "a") as file:
        rows, columns, nonzeros = MATRIX_C
        for transposed in [False, True]:
            info = {
                "matrix name": "C",
                "transposed": "true" if transposed else "false",
                "symmetric": "false",
                "structurally symmetric": "false",
                "rows": str(columns if transposed else rows),
                "columns": str(rows if transposed else columns),
                "nonzeros": str(nonzeros),
            }
            file.write(json.dumps(info) + "\n")
    return log, matrix_info


def flat_export(tables):
    return pd.concat(
        [
            get_flat_df(tables[name]["df"], name == "transposed", tables[name].get("errors"))
            for name in ["original", "transposed"]
            if tables[name]
        ],
        ignore_index=True,
    )


def old_flat_table(log, matrix_info, fill_transposed):
    parse_logs = load_parse_logs()
    arguments = ["-i", log, "--matrix-info", matrix_info] + (["--fill-transposed"] if fill_transposed else [])
    tables, _ = parse_logs.build_tables(parse_logs.get_arg_parser().parse_args(arguments))
    return flat_export(tables)


def new_flat_table(log, matrix_info, fill_transposed):
    flat_table = load_flat_table()
    arguments = ["-i", log, "--matrix-info", matrix_info] + (["--fill-transposed"] if fill_transposed else [])
    return flat_table.build_flat_table(flat_table.get_arg_parser().parse_args(arguments))


def normalized(table):
    # the old table has also the columns without any value, e.g. the speed-ups
    # vs. the legacy formats which are not in the logs
    table = table.dropna(axis="columns", how="all")
    return table.sort_values(ROW_KEY).reset_index(drop=True)


@pytest.mark.parametrize("errors", [False, True])
@pytest.mark.parametrize("fill_transposed", [False, True])
def test_agrees_with_the_flat_export_of_parse_logs(tmp_path, fill_transposed, errors):
    log, matrix_info = (write_inputs_with_errors if errors else write_inputs)(tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        old = normalized(old_flat_table(log, matrix_info, fill_transposed))
        new = normalized(new_flat_table(log, matrix_info, fill_transposed))
    finally:
        os.chdir(cwd)
    assert set(new.columns) == set(old.columns)
    pd.testing.assert_frame_equal(new[old.columns], old, check_dtype=False, rtol=1e-12)
    transposed = new[new["transposed"]]
    expected = {"A", "B"} if fill_transposed else {"A"}
    assert set(transposed["matrix name"]) == expected
    if errors:
        assert_failed_benchmarks(new, fill_transposed)


def assert_failed_benchmarks(table, fill_transposed):
    """
    The table has a row with the message and without values for each failed
    benchmark of ERRORS and nothing else has a message
    """
    expected = {(m, t, f, p, l, n == "no") for m, t, f, p, l, n in ERRORS}
    if fill_transposed:
        expected |= {(m, True, f, p, l, n == "no") for m, t, f, p, l, n in ERRORS if m == "B"}
    is_failed = table["error"].notna()
    failed = table[is_failed]
    key = ["matrix name", "transposed", "format", "device", "launch config", "no padding test"]
    assert set(failed[key].itertuples(index=False, name=None)) == expected
    names = failed[["matrix name", "format", "launch config"]].itertuples(index=False, name=None)
    for (matrix, format, launch_config), message in zip(names, failed["error"]):
        assert message == f"{ERROR_MESSAGE} ({matrix}, {format}, {launch_config})"
    values = [c for c in table.columns[table.columns.get_loc("no padding test") + 1 :] if c != "error"]
    assert failed[values].isna().all().all()
    assert table.loc[~is_failed, values].notna().any(axis="columns").all()


def test_fill_transposed_leaves_out_failed_benchmarks_without_column(tmp_path):
    """
    --fill-transposed of parse-logs leaves out the values of the symmetric
    matrices in the columns which the table for the transposed matrices does
    not have, and so also their failed benchmarks
    """
    log, matrix_info = write_inputs_with_errors(tmp_path)
    with open(log, "a") as file:
        file.write(json.dumps(error_record("B", False, "CSR", "CUDA", "Light CSR", "no")) + "\n")
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        table = old_flat_table(log, matrix_info, True)
    finally:
        os.chdir(cwd)
    failed = table[table["error"].notna() & (table["matrix name"] == "B")]
    key = ["transposed", "format", "launch config", "no padding test"]
    assert set(failed[key].itertuples(index=False, name=None)) == {
        (False, "CSR", "Light CSR", True),
        (False, "BiEllpack", "1 TPS", False),
        (False, "Ginkgo Ell", "Default", False),
        (True, "BiEllpack", "1 TPS", False),
        (True, "Ginkgo Ell", "Default", False),
    }


def test_writes_parquet_and_csv(tmp_path):
    log, matrix_info = write_inputs(tmp_path)
    flat_table = load_flat_table()
    table = new_flat_table(log, matrix_info, False)
    for name in ["table.parquet", "table.csv"]:
        flat_table.write_table(os.path.join(tmp_path, name), table)
    parquet = pd.read_parquet(os.path.join(tmp_path, "table.parquet"))
    pd.testing.assert_frame_equal(parquet, table)
    csv = pd.read_csv(os.path.join(tmp_path, "table.csv"))
    assert len(csv.index) == len(table.index)
