"""
Reading of the flat table of the SpMV benchmark results, written by
tnl-spmv-benchmark-flat-table.py or by --flat-export of
tnl-spmv-benchmark-parse-logs.py (see BenchmarkTable.get_flat_df()), and the
complete (wide) table built from it.

The flat table has one row per matrix, orientation, format, device, launch
config and the variant with or without the test of the padding elements,
including the failed benchmarks, whose rows have no values but the message in
the column "error" (missing in the flat tables written before it was added). The
complete table, with one row per matrix and one column per format, device,
launch config, metric and reference, is the one written by
tnl-spmv-benchmark-parse-logs.py. complete_table() builds it from the flat
table, so that the scripts written for the complete table (the charts of the
poster in poster-sc2026/, tnl-spmv-benchmark-analysis-tables.py) can read the
flat table instead, see BenchmarkTable.load_table().
"""

import os

import pandas as pd

from PaddingTest import NO_PADDING_TEST, wide_launch_config
from SpeedupRatios import ERROR
from WideColumns import get_multiindex

FLAT_TABLE_EXTENSIONS = [".parquet", ".csv"]

# the columns of the flat table which identify a result, the matrix properties precede them
RESULT_KEY = ["format", "device", "launch config", NO_PADDING_TEST]

NAME_COLUMN = ("Matrix name", "", "", "", "")


def is_flat_table_file(file_name):
    """
    True if the file is a flat table by its extension (Parquet or CSV)
    """
    return os.path.splitext(file_name)[1].lower() in FLAT_TABLE_EXTENSIONS


def read_flat_table(file_name, columns=None):
    """
    Read the flat table from a Parquet or CSV file, optionally only the given columns
    """
    extension = os.path.splitext(file_name)[1].lower()
    if extension == ".parquet":
        return pd.read_parquet(file_name, columns=columns)
    if extension == ".csv":
        return pd.read_csv(file_name, usecols=columns)
    raise ValueError(f"Unknown format of the flat table {file_name}, use .parquet or .csv.")


def matrix_columns(flat):
    """
    The columns with the properties of the matrices: all columns before "format"
    (see tnl-spmv-benchmark-flat-table.py and BenchmarkTable.get_flat_df())
    """
    columns = list(flat.columns)
    return columns[: columns.index("format")]


def metric_columns(flat):
    """
    The columns with the measured and the derived values: all columns after
    the key of the result but the message of the failed benchmarks (ERROR)
    """
    columns = list(flat.columns)
    return [column for column in columns[columns.index(NO_PADDING_TEST) + 1 :] if column != ERROR]


def wide_metric(name):
    """
    The metric and the reference of the complete table for a column of the flat
    table, e.g. ("speed-up", "cusparse") for "speed-up vs cusparse", see
    BenchmarkTable.get_flat_df()
    """
    metric, separator, reference = name.partition(" vs ")
    return (metric, reference) if separator else (name, "")


def formats_and_launch_configs(flat):
    """
    The formats (sorted), the accelerator devices (sorted, everything but the
    CPU) and the launch configs of each format and device in the order of their
    first appearance, the variant without the test of the padding elements with
    the launch config of the complete table (see PaddingTest.wide_launch_config()),
    as tnl-spmv-benchmark-parse-logs.py gets them from the records
    """
    formats = sorted(flat["format"].unique())
    accelerator_devices = sorted(set(flat["device"].unique()) - {"CPU"})
    combinations = flat[RESULT_KEY].drop_duplicates()
    launch_configs = {}
    for format, device, launch_config, no_padding_test in combinations.itertuples(index=False):
        launch_configs.setdefault((format, device), []).append(wide_launch_config(launch_config, no_padding_test))
    return formats, launch_configs, accelerator_devices


def complete_table(flat, transposed=False):
    """
    The complete table of the original or the transposed matrices built from
    the flat table, in the form written by tnl-spmv-benchmark-parse-logs.py:
    a dict with "df" (one row per matrix in the order of the flat table, the
    columns given by WideColumns.get_multiindex()), "formats", "launch_configs"
    and "accelerator_devices". Raises ValueError if the flat table has no
    results for these matrices.
    """
    name = "transposed" if transposed else "original"
    flat = flat[flat["transposed"].astype(bool) == transposed]
    if flat.empty:
        raise ValueError(f"The flat table does not contain results for the {name} matrices.")
    flat = flat.reset_index(drop=True)
    formats, launch_configs, accelerator_devices = formats_and_launch_configs(flat)

    matrix_names = flat["matrix name"].drop_duplicates().tolist()
    properties = [column for column in matrix_columns(flat) if column not in ["matrix name", "transposed"]]
    matrices = flat.groupby("matrix name", sort=False)[properties].first().reindex(matrix_names)
    matrices.columns = pd.MultiIndex.from_tuples([(column, "", "", "", "") for column in properties])
    matrices.insert(0, NAME_COLUMN, matrix_names)

    metrics = metric_columns(flat)
    launch_config = [wide_launch_config(l, n) for l, n in zip(flat["launch config"], flat[NO_PADDING_TEST])]
    index = pd.MultiIndex.from_arrays(
        [flat["matrix name"], flat["format"], flat["device"], launch_config],
        names=["matrix name", "format", "device", "launch config"],
    )
    if index.has_duplicates:
        raise ValueError(f"The flat table contains more than one row of the same result for the {name} matrices.")
    values = pd.DataFrame(flat[metrics].to_numpy(dtype=float), index=index, columns=metrics)
    results = values.unstack(["format", "device", "launch config"])
    results = results.reindex(matrix_names)
    results.columns = pd.MultiIndex.from_tuples(
        [(format, device, launch_config, *wide_metric(metric)) for metric, format, device, launch_config in results.columns]
    )

    multicolumns, _ = get_multiindex(None, formats, launch_configs, accelerator_devices, verbose=False)
    df = pd.concat([matrices, results], axis=1)
    unknown = df.columns.difference(multicolumns)
    if not unknown.empty and df[unknown].notna().any().any():
        raise ValueError(f"The flat table has values which are not in the complete table: {list(unknown)[:10]}")
    df = df.reindex(columns=multicolumns).reset_index(drop=True)
    return {
        "df": df,
        "formats": formats,
        "launch_configs": launch_configs,
        "accelerator_devices": accelerator_devices,
    }
