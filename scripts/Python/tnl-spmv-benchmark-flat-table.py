#!/usr/bin/python3

"""
Parse the log files from the SpMV benchmarks and write the results with all
speed-ups as one flat table to a Parquet or CSV file: one row per matrix,
orientation (original or transposed), format, device, launch config and the
variant with or without the test of the padding elements, with the columns

  - "matrix name", "transposed", the properties of the matrix ("rows",
    "nonzeros", "symmetric", the statistics of MatrixStatColumns.py, ...) and
    "best CSR CPU threads", repeated on all rows of the matrix,
  - "format", "device", "launch config", "no padding test" (True for the
    variant without the test, see PaddingTest.py),
  - the measured values "bandwidth" (in TB/s), "time median" (in seconds) and
    "diff.max" (the difference from the CSR result on the CPU),
  - the derived values defined by RATIOS in SpeedupRatios.py, e.g.
    "speed-up vs cusparse", "speed-up vs CSR CPU", "speed-up" and "eff.",
  - "error": the message of a failed benchmark (e.g. an overflow of the
    indexes or the matrix does not fit into the memory), whose row has no
    values, empty for the others; the records of the failed benchmarks
    without the format, the device or the launch config are left out.

This is a simpler alternative of tnl-spmv-benchmark-parse-logs.py, which
builds the same table (see its --flat-export) through the wide table with
one row per matrix.
"""

import argparse
import os

import numpy as np
import pandas as pd

from LogRecords import load_matrix_info, parse_input_files, resolve_duplicates, symmetry_columns, write_matrices_list
from MatrixStatColumns import MATRIX_STAT_COLUMNS
from PaddingTest import NO_PADDING_TEST
from SpeedupRatios import ERROR, KEY, RATIOS, expected_ratios, failed, records_table, threads
from WrongResults import remove_wrong_results

# the logs store the bandwidth in GB/s
BANDWIDTH_FACTOR = 1 / 1024

MEASURED = ["bandwidth", "time median", "diff.max"]


def get_arg_parser():
    parser = argparse.ArgumentParser(
        description="Parse the log files from the SpMV benchmarks and write the results with all "
        "speed-ups as one flat table to a Parquet or CSV file."
    )
    parser.add_argument("-i", "--input", nargs="+", required=True, help="Input log files")
    parser.add_argument(
        "-o",
        "--output",
        nargs="+",
        default=["spmv-table.parquet"],
        metavar="FILE",
        help="Output files, the format is given by the extension: .parquet or .csv (default: spmv-table.parquet)",
    )
    parser.add_argument(
        "--matrix-info",
        default="matrix-info.jsonl",
        metavar="FILE",
        help="JSONL file with the properties of the matrices written by tnl-benchmark-spmv-matrix-info. "
        "If it does not exist, they are taken from the logs (default: matrix-info.jsonl)",
    )
    parser.add_argument(
        "--duplicates",
        choices=["first", "last", "min", "max"],
        default="first",
        help="How to resolve records of the same benchmark appearing more than once: use the first "
        "or the last one in the order of the input files, or the one with the smaller or the larger "
        "median time (default: first)",
    )
    parser.add_argument(
        "--wrong-results-report",
        default="spmv-benchmark-wrong-results.txt",
        metavar="FILE",
        help="File with the results whose difference from the CSR result on the CPU exceeds twice the bounds "
        "of the rounding error from --matrix-info, see WrongResults.py. They are removed from the table "
        "(default: spmv-benchmark-wrong-results.txt)",
    )
    parser.add_argument(
        "--keep-wrong-results",
        action="store_true",
        help="Keep the wrong results (see --wrong-results-report) in the table, only report them",
    )
    parser.add_argument(
        "--fill-transposed",
        action="store_true",
        help="Add the results for the original matrices also as the results for the transposed ones "
        "for the structurally symmetric matrices, whose transposition is not benchmarked",
    )
    parser.add_argument(
        "--matrices-report",
        default="spmv-benchmark-matrices.txt",
        metavar="FILE",
        help="File listing the matrices missing in some of the input files (default: spmv-benchmark-matrices.txt)",
    )
    parser.add_argument(
        "--list-matrices",
        nargs="?",
        const="processed-matrices.txt",
        default=None,
        metavar="FILE",
        help="Write the names of all processed matrices, one per line, to a text file "
        "(default file name: processed-matrices.txt)",
    )
    return parser


def matrix_properties(records):
    """
    The properties of the matrices, one row per matrix: the first value of each
    property in its records, since not every benchmark writes all of them
    """
    first = records.groupby("matrix name", sort=False).first()
    properties = pd.DataFrame(index=first.index)
    for column in ["rows", "columns", "nonzeros"]:
        values = first[column] if column in first.columns else np.nan
        properties[column] = pd.to_numeric(values, errors="coerce")
    properties["nonzeros per row"] = properties["nonzeros"] / properties["rows"]
    # all the properties are always in the table, empty if they are not known
    for column in symmetry_columns:
        values = first[column] if column in first.columns else pd.Series(pd.NA, index=first.index)
        properties[column] = values.map({"true": True, "false": False, True: True, False: False}).astype("boolean")
    for column in MATRIX_STAT_COLUMNS:
        values = first[column] if column in first.columns else np.nan
        properties[column] = pd.to_numeric(values, errors="coerce")
    return properties


def best_csr_cpu_threads(results):
    """
    The number of threads of the best time of TNL CSR on the CPU of each matrix
    """
    # the variant with the test of the padding elements, see SpeedupRatios.Best
    csr = results[(results["format"] == "CSR") & (results["device"] == "CPU") & ~results[NO_PADDING_TEST]].copy()
    csr["threads"] = csr["launch config"].map(threads)
    csr = csr.dropna(subset=["threads", "time median"])
    best = csr.loc[csr.groupby("matrix name", sort=False)["time median"].idxmin()]
    return best.set_index("matrix name")["threads"].astype("Int64").rename("best CSR CPU threads")


def flat_table(records, transposed):
    """
    The flat table of the records of one orientation of the matrices
    """
    results = records_table(records, BANDWIDTH_FACTOR, with_error=True)
    # the failed benchmarks have no values, only the message, the records
    # without both are left out
    results = results[results[MEASURED].notna().any(axis="columns") | failed(results)].reset_index(drop=True)
    measured = results[~failed(results)].drop(columns=ERROR)

    ratios = expected_ratios(measured)
    # the derived columns in the order of RATIOS, the speed-ups vs. the legacy formats by their names
    position = {ratio.description: i for i, ratio in enumerate(RATIOS)}
    columns = ratios[["column", "description"]].drop_duplicates()
    ratio_columns = sorted(
        columns["column"], key=lambda c: (position[columns.set_index("column").at[c, "description"]], c)
    )
    ratios = ratios.pivot(index=KEY, columns="column", values="value")

    table = results.merge(ratios[ratio_columns].reset_index(), on=KEY, how="left")

    properties = matrix_properties(records)
    properties = properties.join(best_csr_cpu_threads(measured), how="left")
    properties.insert(0, "transposed", transposed)
    properties = properties.reset_index()

    table = properties.merge(table, on="matrix name", how="inner")
    return table[
        list(properties.columns)
        + ["format", "device", "launch config", NO_PADDING_TEST]
        + MEASURED
        + ratio_columns
        + [ERROR]
    ]


def fill_transposed(table):
    """
    Add the rows of the original structurally symmetric matrices as the rows of
    the transposed ones, unless they have results for the transposition
    """
    if "structurally symmetric" not in table.columns or table["structurally symmetric"].isna().all():
        print(
            "WARNING: The logs do not tell which matrices are structurally symmetric, "
            "the results for the transposed matrices are not filled."
        )
        return table
    original = table[~table["transposed"]]
    transposed_matrices = set(table.loc[table["transposed"], "matrix name"])
    symmetric = original[
        (original["structurally symmetric"] == True) & ~original["matrix name"].isin(transposed_matrices)  # noqa: E712
    ].copy()
    if symmetric.empty:
        return table
    print(
        f"Filling the results for the transposed matrices for {symmetric['matrix name'].nunique()} structurally symmetric matrices."
    )
    symmetric["transposed"] = True
    return pd.concat([table, symmetric], ignore_index=True)


def build_flat_table(args):
    """
    Parse the input files and build the flat table of both orientations of the matrices
    """
    matrix_info = load_matrix_info(args.matrix_info)
    records = parse_input_files(args.input, args.matrices_report, matrix_info)
    # before resolve_duplicates(), so that a wrong result does not replace a correct one
    records, _ = remove_wrong_results(records, matrix_info, args.wrong_results_report, args.keep_wrong_results)
    records = resolve_duplicates(records, args.duplicates)
    if args.list_matrices:
        write_matrices_list(args.list_matrices, records)
    tables = []
    for transposed in [False, True]:
        name = "transposed" if transposed else "original"
        part = records[records["transposed"] == transposed]
        if part.empty:
            print(f"No results for the {name} matrices.")
            continue
        table = flat_table(part, transposed)
        # the matrices with the results, not only with the failed benchmarks
        with_results = set(table.loc[table[ERROR].isna(), "matrix name"])
        print(
            f"The {name} matrices: {part['matrix name'].nunique()} in the logs, "
            f"{len(with_results)} with results in the table"
        )
        missing = sorted(set(part["matrix name"]) - with_results)
        if missing:
            print(f"WARNING: {len(missing)} {name} matrices have no results in the logs: {', '.join(missing)}")
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    if args.fill_transposed:
        table = fill_transposed(table)
    print_summary(table)
    return table


def print_summary(table):
    """
    Print the numbers of the matrices and of the rows of the table for each orientation
    """
    for transposed, part in table.groupby("transposed"):
        print(
            f"Table for the {'transposed' if transposed else 'original'} matrices: "
            f"{part['matrix name'].nunique()} matrices, {len(part.index)} rows, "
            f"{part[ERROR].notna().sum()} of them of the failed benchmarks"
        )


def write_table(file_name, table):
    extension = os.path.splitext(file_name)[1].lower()
    if extension == ".parquet":
        table.to_parquet(file_name, index=False)
    elif extension == ".csv":
        table.to_csv(file_name, index=False)
    else:
        raise ValueError(f"Unknown output format of {file_name}, use .parquet or .csv.")
    print(f"Table with {len(table.index)} rows written to {file_name}")


def main():
    args = get_arg_parser().parse_args()
    table = build_flat_table(args)
    for file_name in args.output:
        write_table(file_name, table)


if __name__ == "__main__":
    main()
