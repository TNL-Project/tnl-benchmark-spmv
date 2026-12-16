"""
Test of the variants with and without the test of the padding elements
(PaddingTest.py) in tnl-spmv-benchmark-parse-logs.py and
tnl-spmv-benchmark-flat-table.py: the speed-ups of the variant without the
test, computed by hand below, the speed-ups of the variant with the test,
which the variant without it must not change, and the checks of the table.

Run by `python3 -m pytest scripts/Python/tests`.
"""

import importlib.util
import json
import math
import os

import pytest

from BenchmarkTable import get_flat_df
from PaddingTest import NO_PADDING_TEST

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# (format, performer, launch config, padding test, time median, bandwidth) of the matrix A
RESULTS = [
    ("CSR", "CPU", "1 thread", "yes", 8.0, 1.0),
    ("CSR", "CPU", "4 threads", "yes", 2.5, 1.0),
    # faster than the variant with the test, the best CSR on the CPU must not change
    ("CSR", "CPU", "1 thread", "no", 7.0, 1.0),
    ("CSR", "CPU", "4 threads", "no", 2.0, 1.0),
    ("cusparse", "CUDA", "Default", None, 1.0, 1.0),
    ("LightSpMV Vector", "CUDA", "Default", None, 0.6, 80.0),
    ("Legacy CSR Scalar", "CUDA", "Default", "yes", 0.8, 1.0),
    ("CSR", "CUDA", "1 TPS", "yes", 0.4, 1.0),
    ("CSR", "CUDA", "1 TPS", "no", 0.32, 1.0),
    ("CSR", "CUDA", "Light CSR", "yes", 0.5, 100.0),
    ("CSR", "CUDA", "Light CSR", "no", 0.45, 110.0),
    ("Binary CSR", "CUDA", "1 TPS", "yes", 0.3, 1.0),
    ("Binary CSR", "CUDA", "1 TPS", "no", 0.25, 1.0),
    # only the variant with the test
    ("Ellpack", "CUDA", "1 TPS", "yes", 0.7, 1.0),
]

# (format, device, launch config, no padding test, column) -> value, computed by hand
EXPECTED = {
    # the CPU runs vs. one thread of the same variant
    ("CSR", "CPU", "4 threads", True, "speed-up"): 7.0 / 2.0,
    ("CSR", "CPU", "4 threads", True, "eff."): 7.0 / 2.0 / 4,
    ("CSR", "CPU", "4 threads", False, "speed-up"): 8.0 / 2.5,
    # the variant without the test vs. the variant with it
    ("CSR", "CPU", "1 thread", True, "speed-up vs padding test"): 8.0 / 7.0,
    ("CSR", "CPU", "4 threads", True, "speed-up vs padding test"): 2.5 / 2.0,
    ("CSR", "CUDA", "1 TPS", True, "speed-up vs padding test"): 0.4 / 0.32,
    ("CSR", "CUDA", "Light CSR", True, "speed-up vs padding test"): 0.5 / 0.45,
    ("Binary CSR", "CUDA", "1 TPS", True, "speed-up vs padding test"): 0.3 / 0.25,
    # the other formats and libraries in the variant with the test
    ("CSR", "CUDA", "1 TPS", True, "speed-up vs CSR CPU"): 8.0 / 0.32,
    ("CSR", "CUDA", "1 TPS", True, "speed-up vs best CSR CPU"): 2.5 / 0.32,
    ("CSR", "CUDA", "1 TPS", True, "speed-up vs cusparse"): 1.0 / 0.32,
    ("CSR", "CUDA", "1 TPS", True, "speed-up vs Legacy CSR Scalar"): 0.8 / 0.32,
    ("CSR", "CUDA", "Light CSR", True, "speed-up vs LightSpMV Vector"): 110.0 / 80.0,
    # the same format without Binary in the same variant
    ("Binary CSR", "CUDA", "1 TPS", True, "speed-up vs non-binary"): 0.32 / 0.25,
    ("Binary CSR", "CUDA", "1 TPS", False, "speed-up vs non-binary"): 0.4 / 0.3,
    # the variant with the test is not changed by the variant without it
    ("CSR", "CUDA", "1 TPS", False, "speed-up vs best CSR CPU"): 2.5 / 0.4,
    ("CSR", "CUDA", "1 TPS", False, "speed-up vs cusparse"): 1.0 / 0.4,
    ("Ellpack", "CUDA", "1 TPS", False, "speed-up vs cusparse"): 1.0 / 0.7,
}

# the derived values which must not exist
NOT_DEFINED = [
    ("Ellpack", "CUDA", "1 TPS", True),  # no variant without the test
    ("cusparse", "CUDA", "Default", True),
]


def load_script(name):
    path = os.path.join(SCRIPTS_DIR, name)
    spec = importlib.util.spec_from_file_location(name.replace("-", "_").removesuffix(".py"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_inputs(directory):
    log = os.path.join(directory, "spmv.log")
    with open(log, "w") as file:
        for format, performer, launch_config, padding_test, time, bandwidth in RESULTS:
            record = {
                "matrix name": "A",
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
            if padding_test is not None:
                record["padding test"] = padding_test
            file.write(json.dumps(record) + "\n")
        # a failed benchmark without the performer, as in the logs
        record = {
            "matrix name": "A",
            "transposed": "false",
            "precision": "double",
            "build": "cuda",
            "format": "Ellpack",
            "launch cfg.": "Default",
            "padding test": "yes",
            "error": "Unable to copy the matrix on GPU: Ellpack: multiplication overflow",
        }
        file.write(json.dumps(record) + "\n")
    matrix_info = os.path.join(directory, "matrix-info.jsonl")
    with open(matrix_info, "w") as file:
        record = {
            "matrix name": "A",
            "transposed": "false",
            "symmetric": "false",
            "structurally symmetric": "false",
            "rows": "100",
            "columns": "100",
            "nonzeros": "500",
        }
        file.write(json.dumps(record) + "\n")
    return log, matrix_info


ROW_KEY = ["format", "device", "launch config", NO_PADDING_TEST]


def values(flat):
    result = {}
    for _, row in flat.iterrows():
        for column in flat.columns:
            if column.startswith("speed-up") or column == "eff.":
                if not math.isnan(row[column]):
                    result[tuple(row[k] for k in ROW_KEY) + (column,)] = row[column]
    return result


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    directory = tmp_path_factory.mktemp("padding-test")
    log, matrix_info = write_inputs(directory)
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        parse_logs = load_script("tnl-spmv-benchmark-parse-logs.py")
        args = parse_logs.get_arg_parser().parse_args(["-i", log, "--matrix-info", matrix_info])
        wide, checks = parse_logs.build_tables(args)
        flat_table = load_script("tnl-spmv-benchmark-flat-table.py")
        args = flat_table.get_arg_parser().parse_args(["-i", log, "--matrix-info", matrix_info])
        flat = flat_table.build_flat_table(args)
    finally:
        os.chdir(cwd)
    return get_flat_df(wide["original"]["df"], False), checks, flat, wide["original"]["df"]


@pytest.mark.parametrize("which", ["parse-logs", "flat-table"])
def test_speedups(tables, which):
    flat = tables[0] if which == "parse-logs" else tables[2]
    actual = values(flat)
    for key, value in EXPECTED.items():
        assert key in actual, f"missing {key}"
        assert math.isclose(actual[key], value), (key, actual[key], value)
    for key in actual:
        assert key[:4] not in NOT_DEFINED, key


def test_both_tables_agree(tables):
    assert values(tables[0]) == pytest.approx(values(tables[2]))
    rows = lambda flat: set(map(tuple, flat[ROW_KEY].itertuples(index=False)))  # noqa: E731
    assert rows(tables[0]) == rows(tables[2])
    assert len(rows(tables[0])) == len(RESULTS)


def test_best_csr_cpu_threads(tables):
    for flat in [tables[0], tables[2]]:
        assert set(flat["best CSR CPU threads"]) == {4}


def test_wide_table_launch_configs(tables):
    columns = {column[:3] for column in tables[3].columns if column[3] == "time median"}
    assert ("CSR", "CUDA", "1 TPS") in columns
    assert ("CSR", "CUDA", "1 TPS [no padding test]") in columns
    assert ("Ellpack", "CUDA", "1 TPS [no padding test]") not in columns


def test_checks_pass(tables):
    for check in tables[1]:
        assert check.errors == 0, check.report()
