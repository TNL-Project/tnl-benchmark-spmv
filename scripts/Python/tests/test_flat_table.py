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


def old_flat_table(log, matrix_info, fill_transposed):
    parse_logs = load_parse_logs()
    arguments = ["-i", log, "--matrix-info", matrix_info] + (["--fill-transposed"] if fill_transposed else [])
    tables, _ = parse_logs.build_tables(parse_logs.get_arg_parser().parse_args(arguments))
    return pd.concat(
        [get_flat_df(tables[name]["df"], name == "transposed") for name in ["original", "transposed"] if tables[name]],
        ignore_index=True,
    )


def new_flat_table(log, matrix_info, fill_transposed):
    flat_table = load_flat_table()
    arguments = ["-i", log, "--matrix-info", matrix_info] + (["--fill-transposed"] if fill_transposed else [])
    return flat_table.build_flat_table(flat_table.get_arg_parser().parse_args(arguments))


def normalized(table):
    # the old table has also the columns without any value, e.g. the speed-ups
    # vs. the legacy formats which are not in the logs
    table = table.dropna(axis="columns", how="all")
    return table.sort_values(ROW_KEY).reset_index(drop=True)


@pytest.mark.parametrize("fill_transposed", [False, True])
def test_agrees_with_the_flat_export_of_parse_logs(tmp_path, fill_transposed):
    log, matrix_info = write_inputs(tmp_path)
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
