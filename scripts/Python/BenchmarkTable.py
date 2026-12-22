"""
Binary (pickle) storage of the complete benchmark tables for the original and
the transposed matrices, including all computed speed-ups, together with the
metadata needed to analyze them, their export to HTML or Excel and their
flat export to Parquet or CSV.

Written by tnl-spmv-benchmark-parse-logs.py and read by
tnl-spmv-benchmark-analysis-tables.py and the scripts in poster-sc2026/.
"""

import os
import pickle
import html

import numpy as np
import pandas as pd

from PaddingTest import NO_PADDING_TEST, split_wide_launch_config, wide_launch_config
from SpeedupRatios import ERROR

# Table names in the order they are stored and exported
table_names = ["original", "transposed"]

# Maximal number of columns of an Excel sheet
excel_max_columns = 16384


def save_tables(file_name, tables):
    """
    Store the complete tables for the original and the transposed matrices
    in a binary file, so that they can be loaded by load_table(). `tables`
    maps the table name (see table_names) to a dict with the keys "df",
    "formats", "launch_configs" and "accelerator_devices" (and "errors", the
    failed benchmarks, see SpeedupRatios.errors_table(), in the files written
    since it was added), or to None if there are no results for these matrices.
    """
    with open(file_name, "wb") as f:
        pickle.dump(tables, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Complete tables written to {file_name}")


def load_table(file_name, transposed=False):
    """
    Load the complete table for the original or the transposed matrices and
    its metadata stored by save_tables(). A Parquet or CSV file is read as
    the flat table (written by tnl-spmv-benchmark-flat-table.py or by
    --flat-export of tnl-spmv-benchmark-parse-logs.py) and the complete table
    is built from it, see FlatTable.complete_table().
    """
    name = "transposed" if transposed else "original"
    # imported here, FlatTable needs the modules which build the complete table
    from FlatTable import complete_table, is_flat_table_file, read_flat_table

    if is_flat_table_file(file_name):
        print(f"Loading the flat table from {file_name} and building the complete table for the {name} matrices ...")
        table = complete_table(read_flat_table(file_name), transposed)
        return table["df"], table["formats"], table["launch_configs"], table["accelerator_devices"]
    print(f"Loading complete table for the {name} matrices from {file_name} ...")
    with open(file_name, "rb") as f:
        data = pickle.load(f)
    # files written before the transposed matrices were supported hold just one table
    if "df" in data:
        if transposed:
            raise ValueError(f"{file_name} does not contain a table for the transposed matrices.")
        table = data
    else:
        table = data.get(name)
        if table is None:
            raise ValueError(f"{file_name} does not contain a table for the {name} matrices.")
    return table["df"], table["formats"], table["launch_configs"], table["accelerator_devices"]


def get_export_df(df):
    """
    Prepare the table for the export: rows are indexed by the matrix name and
    the columns without any value (e.g. a format which was not run on some
    device) are left out
    """
    name_column = ("Matrix name", "", "", "", "")
    df = df.dropna(axis="columns", how="all")
    df = df.set_index(name_column)
    df.index.name = "Matrix name"
    return df


def export_tables(file_name, tables):
    """
    Export the complete tables to an HTML file (one table after another) or to
    an Excel file (one sheet per table), depending on the file extension
    """
    extension = os.path.splitext(file_name)[1].lower()
    exported = {name: get_export_df(tables[name]["df"]) for name in table_names if tables.get(name)}
    print(f"Exporting the complete tables to {file_name} ...")
    if extension in [".html", ".htm"]:
        with open(file_name, "w") as f:
            f.write("<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"><title>SpMV benchmark</title></head>\n<body>\n")
            for name, df in exported.items():
                f.write(f"<h2>{html.escape(name.capitalize())} matrices</h2>\n")
                df.to_html(f, na_rep="")
                f.write("\n")
            f.write("</body>\n</html>\n")
    elif extension == ".xlsx":
        for name, df in exported.items():
            # the index takes one more column
            if len(df.columns) + 1 > excel_max_columns:
                raise ValueError(
                    f"The table for the {name} matrices has {len(df.columns)} columns, but Excel "
                    f"allows only {excel_max_columns} columns in a sheet. Use the HTML export instead."
                )
        with pd.ExcelWriter(file_name, engine="openpyxl") as writer:
            for name, df in exported.items():
                # freeze the column headers and the matrix names
                df.to_excel(writer, sheet_name=name, freeze_panes=(df.columns.nlevels + 1, 1))
    else:
        raise ValueError(f"Unknown export format of {file_name}, use .html or .xlsx.")
    print(f"Complete tables exported to {file_name}")


def _error_messages(errors, matrix_names, index):
    """
    The messages of the failed benchmarks aligned with the index of the
    stacked results of get_flat_df(): (row, format, device, launch config
    of the complete table)
    """
    messages = pd.Series(np.nan, index=index, dtype=object)
    if errors is None or errors.empty:
        return messages
    rows = pd.Series(matrix_names.index, index=matrix_names.to_numpy())
    unknown = ~errors["matrix name"].isin(rows.index)
    if unknown.any():
        names = sorted(set(errors.loc[unknown, "matrix name"]))
        raise ValueError(f"The failed benchmarks of the matrices not in the table: {names[:10]}")
    keys = pd.MultiIndex.from_arrays(
        [
            rows.loc[errors["matrix name"]].to_numpy(),
            errors["format"],
            errors["device"],
            [wide_launch_config(l, n) for l, n in zip(errors["launch config"], errors[NO_PADDING_TEST])],
        ]
    )
    positions = index.get_indexer(keys)
    if (positions < 0).any():
        raise ValueError(f"The failed benchmarks without a column in the table: {list(keys[positions < 0])[:10]}")
    messages.iloc[positions] = errors[ERROR].to_numpy()
    return messages


def get_flat_df(df, transposed, errors=None):
    """
    Convert the complete table to the flat (long) form: one row per matrix,
    format, device, launch config and the variant with or without the test of
    the padding elements, with the columns

      - "matrix name", "transposed", "format", "device", "launch config",
        "no padding test" (True for the variant without the test, whose launch
        config has the suffix " [no padding test]" in the complete table, see
        PaddingTest.py),
      - the metrics: "time median" (in seconds), "bandwidth" (in TB/s, as in
        the complete table), "diff.max", ...; the speed-ups
        get the name "speed-up vs <reference>", e.g. "speed-up vs cusparse",
        where the reference is given, otherwise just "speed-up" (the
        multi-threaded CPU runs compared to one thread),
      - the properties of the matrix ("rows", "nonzeros", "symmetric", the
        statistics of MatrixStatColumns.py, ...), repeated on all rows of the
        matrix.

      - "error": the message of a failed benchmark from `errors` (see
        SpeedupRatios.errors_table(), stored with the table by
        tnl-spmv-benchmark-parse-logs.py), whose row has no values, empty for
        the others.

    The combinations without any value and without a failed benchmark (e.g. a
    format which was not run on some device) are left out.
    """
    name_column = ("Matrix name", "", "", "", "")
    matrix_columns = [column for column in df.columns if column[1] == "" and column != name_column]
    result_columns = [column for column in df.columns if column[1] != ""]

    matrices = df[matrix_columns].copy()
    matrices.columns = [column[0] for column in matrix_columns]
    matrices.insert(0, "transposed", transposed)
    matrices.insert(0, "matrix name", df[name_column].to_numpy())

    results = df[result_columns].apply(pd.to_numeric, errors="coerce")
    results.columns = pd.MultiIndex.from_tuples(
        [
            (format, device, launch_config, f"{metric} vs {reference}" if reference else metric)
            for format, device, launch_config, metric, reference in result_columns
        ],
        names=["format", "device", "launch config", None],
    )
    results.index = df.index
    flat = results.stack(level=["format", "device", "launch config"], future_stack=True)
    metrics = list(flat.columns)
    flat[ERROR] = _error_messages(errors, df[name_column], flat.index)
    flat = flat[flat[metrics].notna().any(axis="columns") | flat[ERROR].notna()]
    flat = flat.reset_index(level=["format", "device", "launch config"])
    # the variant without the test of the padding elements, see PaddingTest.py
    split = flat["launch config"].map(split_wide_launch_config)
    flat.insert(flat.columns.get_loc("launch config") + 1, NO_PADDING_TEST, [no_test for _, no_test in split])
    flat["launch config"] = [launch_config for launch_config, _ in split]
    flat = matrices.join(flat, how="inner")
    return flat.reset_index(drop=True)


def export_flat_tables(file_name, tables):
    """
    Export the complete tables for the original and the transposed matrices in
    the flat form (see get_flat_df()) to one Parquet or CSV file, depending on
    the file extension
    """
    flat = pd.concat(
        [
            get_flat_df(tables[name]["df"], name == "transposed", tables[name].get("errors"))
            for name in table_names
            if tables.get(name)
        ],
        ignore_index=True,
    )
    extension = os.path.splitext(file_name)[1].lower()
    print(f"Exporting the flat table to {file_name} ...")
    if extension == ".parquet":
        flat.to_parquet(file_name, index=False)
    elif extension == ".csv":
        flat.to_csv(file_name, index=False)
    else:
        raise ValueError(f"Unknown flat export format of {file_name}, use .parquet or .csv.")
    print(f"Flat table with {len(flat.index)} rows exported to {file_name}")


def print_formats_and_launch_configs(formats, launch_configs, accelerator_devices):
    """
    Print formats and their launch configurations.
    """
    print(f"Formats: {formats}")
    for format in formats:
        for device in ["CPU"] + accelerator_devices:
            if (format, device) in launch_configs:
                print(
                    f"Launch configs for {format} on {device}: {launch_configs[(format, device)]}"
                )
