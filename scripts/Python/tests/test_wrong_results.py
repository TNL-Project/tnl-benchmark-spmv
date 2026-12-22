"""
Test of the removal of the wrong results by the bounds of the rounding error
(WrongResults.py).

Run by `python3 -m pytest scripts/Python/tests`.
"""

import importlib.util
import json
import math
import os

import pandas as pd

from LogRecords import load_matrix_info, parse_input_files
from WrongResults import remove_wrong_results

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# bounds of the matrices: (max double, L2 double, max float, L2 float)
BOUNDS = {"A": (1e-14, 1e-13, 1e-6, 1e-5), "B": (1e-12, 1e-11, math.inf, math.inf)}

# (matrix, precision, format, launch config, Diff.Max, Diff.L2, wrong)
RECORDS = [
    ("A", "double", "CSR", "1 TPS", "1.000000e-14", "1.000000e-13", False),  # within the bounds
    ("A", "double", "CSR", "2 TPS", "2.000000e-14", "2.000000e-13", False),  # exactly twice the bounds
    ("A", "double", "CSR", "4 TPS", "3.000000e-14", "1.000000e-13", True),  # Diff.Max exceeds
    ("A", "double", "CSR", "8 TPS", "1.000000e-14", "3.000000e-13", True),  # only Diff.L2 exceeds
    ("A", "double", "CSR", "16 TPS", "nan", "nan", True),  # the result contains NaN
    ("A", "double", "CSR", "32 TPS", "inf", "inf", True),
    ("A", "double", "Binary CSR", "1 TPS", "5.000000e+01", "5.000000e+02", False),  # not tested
    ("A", "double", "Ginkgo", "Default", "N/A", "N/A", False),  # no difference, not tested
    ("A", "double", "Ginkgo Ell", "Default", None, None, False),  # failed benchmark, not tested
    ("A", "float", "CSR", "1 TPS", "1.000000e-06", "1.000000e-05", False),  # the bounds of float
    ("A", "float", "CSR", "2 TPS", "3.000000e-06", "1.000000e-05", True),
    ("B", "double", "CSR", "1 TPS", "1.000000e-12", "1.000000e-11", False),
    ("B", "float", "CSR", "1 TPS", "1.000000e+10", "1.000000e+10", False),  # infinite bound of float
    ("C", "double", "CSR", "1 TPS", "1.000000e+10", "1.000000e+10", False),  # no bounds of C, not tested
]


def write_inputs(directory, with_bounds=True):
    log = os.path.join(directory, "spmv.log")
    with open(log, "w") as file:
        for matrix, precision, format, launch_config, diff_max, diff_l2, _ in RECORDS:
            record = {
                "matrix name": matrix,
                "transposed": "false",
                "precision": precision,
                "format": format,
                "launch cfg.": launch_config,
                "device": "cuda",
                "performer": "CUDA",
            }
            if diff_max is None:
                # a failed benchmark has only the error, as in the logs
                record["error"] = "Unable to create the matrix: failed to allocate memory"
            else:
                record.update(
                    {
                        "time": "1.000000e-03",
                        "time_median": "1.000000e-03",
                        "bandwidth": "1.000000e+00",
                        "loops": "10",
                        "CSR Diff.Max": diff_max,
                        "CSR Diff.L2": diff_l2,
                    }
                )
            file.write(json.dumps(record) + "\n")
    matrix_info = os.path.join(directory, "matrix-info.jsonl")
    with open(matrix_info, "w") as file:
        for matrix in ["A", "B", "C"]:
            record = {"matrix name": matrix, "transposed": "false", "rows": "10", "columns": "10", "nonzeros": "30"}
            if with_bounds and matrix in BOUNDS:
                for value, (kind, precision) in zip(
                    BOUNDS[matrix], [("max", "double"), ("L2", "double"), ("max", "float"), ("L2", "float")]
                ):
                    record[f"rounding error bound {kind} {precision}"] = f"{value:e}"
            file.write(json.dumps(record) + "\n")
    return log, matrix_info


def key(record):
    return (record[0], record[1], record[2], record[3])


def keys(df):
    return set(zip(df["matrix name"], df["precision"], df["format"], df["launch cfg."]))


def parse(directory, with_bounds=True):
    log, matrix_info = write_inputs(directory, with_bounds)
    info = load_matrix_info(matrix_info)
    return parse_input_files([log], None, info), info


def test_removes_the_wrong_results(tmp_path):
    records, info = parse(tmp_path)
    report = tmp_path / "wrong.txt"
    kept, tested = remove_wrong_results(records, info, str(report))
    assert tested
    assert keys(kept) == {key(r) for r in RECORDS if not r[6]}
    text = report.read_text()
    wrong = [r for r in RECORDS if r[6]]
    assert f"{len(wrong)} wrong" in text
    # the header of the list and one line per wrong result
    assert len([line for line in text.splitlines() if "\t" in line]) == len(wrong) + 1


def test_keeps_the_wrong_results(tmp_path):
    records, info = parse(tmp_path)
    kept, tested = remove_wrong_results(records, info, None, keep=True)
    assert tested
    assert len(kept.index) == len(records.index)


def test_without_bounds_nothing_is_removed(tmp_path):
    records, info = parse(tmp_path, with_bounds=False)
    kept, tested = remove_wrong_results(records, info, str(tmp_path / "wrong.txt"))
    assert not tested
    assert len(kept.index) == len(records.index)
    assert not (tmp_path / "wrong.txt").exists()


def load_script(name):
    path = os.path.join(SCRIPTS_DIR, name)
    spec = importlib.util.spec_from_file_location(name.replace("-", "_").removesuffix(".py"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_logs_checks_pass(tmp_path):
    """
    The table of tnl-spmv-benchmark-parse-logs.py passes all checks: the
    wrong results are removed, the failed benchmark is not reported as missing
    in the table and the empty log file (e.g. of an MPI rank which did not run
    any benchmark) is skipped
    """
    log, matrix_info = write_inputs(tmp_path)
    empty_log = tmp_path / "empty.log"
    empty_log.write_text("")
    module = load_script("tnl-spmv-benchmark-parse-logs.py")
    args = module.get_arg_parser().parse_args(
        ["-i", log, str(empty_log), "--matrix-info", matrix_info, "--wrong-results-report", str(tmp_path / "wrong.txt")]
    )
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        tables, checks = module.build_tables(args)
    finally:
        os.chdir(cwd)
    assert tables["original"] is not None
    for check in checks:
        assert check.errors == 0, check.report()


def test_flat_table_has_no_wrong_results(tmp_path):
    log, matrix_info = write_inputs(tmp_path)
    module = load_script("tnl-spmv-benchmark-flat-table.py")
    args = module.get_arg_parser().parse_args(
        ["-i", log, "--matrix-info", matrix_info, "--wrong-results-report", str(tmp_path / "wrong.txt")]
    )
    table = module.build_flat_table(args)
    expected = {(r[0], r[2], r[3]) for r in RECORDS if not r[6]}
    assert set(zip(table["matrix name"], table["format"], table["launch config"])) == expected
    # a failed benchmark has only the message, no values
    failed = {(r[0], r[2], r[3]) for r in RECORDS if r[4] is None}
    is_failed = table["error"].notna()
    assert set(zip(*(table.loc[is_failed, c] for c in ["matrix name", "format", "launch config"]))) == failed
    assert (table.loc[is_failed, "error"] == "Unable to create the matrix: failed to allocate memory").all()
    assert table.loc[is_failed, ["time median", "bandwidth", "diff.max"]].isna().all().all()
