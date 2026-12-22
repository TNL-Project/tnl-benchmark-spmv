"""
Test of FlatTable.complete_table(): the complete table built from the flat
table must be the table built by tnl-spmv-benchmark-parse-logs.py from the
same logs (the same rows, columns in the same order, values and metadata),
when the flat table is its --flat-export and when it is written by
tnl-spmv-benchmark-flat-table.py, for the logs of test_parse_logs.py and
test_padding_test.py (with the variants without the test of the padding
elements), and BenchmarkTable.load_table() must read it from Parquet and CSV.

Run by `python3 -m pytest scripts/Python/tests`.
"""

import os
import pickle

import pandas as pd
import pytest

import test_flat_table
import test_padding_test
from BenchmarkTable import load_table, save_tables
from FlatTable import complete_table, read_flat_table
from test_parse_logs import load_parse_logs

TABLE_NAMES = ["original", "transposed"]


def build(log, matrix_info, directory, fill_transposed=False):
    """
    The tables of parse-logs and the flat table of flat-table from the same logs
    """
    arguments = ["-i", log, "--matrix-info", matrix_info] + (["--fill-transposed"] if fill_transposed else [])
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        parse_logs = load_parse_logs()
        tables, _ = parse_logs.build_tables(parse_logs.get_arg_parser().parse_args(arguments))
        flat_table = test_flat_table.load_flat_table()
        flat = flat_table.build_flat_table(flat_table.get_arg_parser().parse_args(arguments))
    finally:
        os.chdir(cwd)
    return tables, flat


def flat_export(tables):
    return test_flat_table.flat_export(tables)


def numeric(df):
    """
    The values of the complete table as numbers: diff.max has the object dtype
    in the table of parse-logs (the whole numbers are stored as int)
    """
    df = df.copy()
    for column in df.columns:
        if column[0] != "Matrix name":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df


def assert_same_table(actual, expected):
    assert list(actual["df"].columns) == list(expected["df"].columns)
    pd.testing.assert_frame_equal(numeric(actual["df"]), numeric(expected["df"]), check_exact=False, rtol=1e-12)
    assert actual["formats"] == expected["formats"]
    # parse-logs gets the launch configs also of the formats left out of the
    # table (e.g. CSR Light Automatic, here of a failed benchmark), which have no columns
    expected_configs = {key: value for key, value in expected["launch_configs"].items() if key[0] in expected["formats"]}
    assert actual["launch_configs"] == expected_configs
    assert actual["accelerator_devices"] == expected["accelerator_devices"]


@pytest.fixture(scope="module", params=["golden", "padding-test", "golden-filled", "errors", "errors-filled"])
def tables(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp(request.param)
    if request.param == "padding-test":
        log, matrix_info = test_padding_test.write_inputs(directory)
    elif request.param.startswith("errors"):
        log, matrix_info = test_flat_table.write_inputs_with_errors(directory)
    else:
        log, matrix_info = test_flat_table.write_inputs(directory)
    return build(log, matrix_info, directory, fill_transposed=request.param.endswith("filled"))


@pytest.mark.parametrize("source", ["flat-export", "flat-table"])
def test_complete_table_from_flat_table(tables, source):
    wide, flat = tables
    if source == "flat-export":
        flat = flat_export(wide)
    for name in TABLE_NAMES:
        if wide[name] is None:
            with pytest.raises(ValueError):
                complete_table(flat, name == "transposed")
            continue
        assert_same_table(complete_table(flat, name == "transposed"), wide[name])


@pytest.mark.parametrize("extension", [".parquet", ".csv"])
def test_load_table_reads_the_flat_table(tables, tmp_path, extension):
    wide, flat = tables
    flat_file = os.path.join(tmp_path, "table" + extension)
    if extension == ".parquet":
        flat.to_parquet(flat_file, index=False)
    else:
        flat.to_csv(flat_file, index=False)
    pickle_file = os.path.join(tmp_path, "table.pkl")
    save_tables(pickle_file, wide)
    for name in TABLE_NAMES:
        transposed = name == "transposed"
        if wide[name] is None:
            continue
        df, formats, launch_configs, devices = load_table(flat_file, transposed)
        expected = load_table(pickle_file, transposed)
        assert_same_table(
            {"df": df, "formats": formats, "launch_configs": launch_configs, "accelerator_devices": devices},
            {"df": expected[0], "formats": expected[1], "launch_configs": expected[2], "accelerator_devices": expected[3]},
        )
    assert len(read_flat_table(flat_file).index) == len(flat.index)


def test_duplicate_results_are_refused(tables):
    _, flat = tables
    with pytest.raises(ValueError, match="more than one row"):
        complete_table(pd.concat([flat, flat.iloc[:1]], ignore_index=True), bool(flat["transposed"].iloc[0]))


def test_pickle_is_still_read(tables, tmp_path):
    wide, _ = tables
    pickle_file = os.path.join(tmp_path, "table.pkl")
    with open(pickle_file, "wb") as f:
        pickle.dump(wide, f)
    df, *_ = load_table(pickle_file, False)
    pd.testing.assert_frame_equal(df, wide["original"]["df"])
