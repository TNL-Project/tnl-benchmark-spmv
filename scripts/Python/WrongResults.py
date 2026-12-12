"""
The test of the results of the SpMV by the bounds of the rounding error,
shared by tnl-spmv-benchmark-parse-logs.py and tnl-spmv-benchmark-flat-table.py.

tnl-benchmark-spmv-matrix-info writes for each matrix (and its transposition)
the maximum and the 2-norm of the bounds b_i = gamma(n_i) sum_j |a_ij| of the
rounding error of the SpMV with x = (1, ..., 1), where n_i is the number of the
nonzero elements of the row i, gamma(n) = n u / (1 - n u) and u is the unit
roundoff of the precision ("rounding error bound max double", "rounding error
bound L2 double", the same for float, see include/matrix-info.h). Both the
result of the SpMV and the CSR result on the CPU, which it is compared with
("CSR Diff.Max", "CSR Diff.L2"), are within the bounds from the exact result,
so their difference is at most twice the bounds. A result whose difference is
larger, or is not a finite number, is wrong.

The Binary formats are not tested, they compute with the values 1 instead of
the values of the matrix, so they differ from the CSR result on purpose.
"""

import numpy as np
import pandas as pd

# the difference of two results within the bounds is at most twice the bounds
BOUND_FACTOR = 2.0
GROUP = ["format", "performer", "launch cfg."]


def bound_columns(precision):
    return f"rounding error bound max {precision}", f"rounding error bound L2 {precision}"


def has_bounds(matrix_info):
    return not matrix_info.empty and bound_columns("double")[0] in matrix_info.columns


def record_bounds(records, matrix_info):
    """
    The bounds of the matrix of each record in its precision ("bound max",
    "bound L2"), NaN if matrix_info does not have them
    """
    keys = pd.MultiIndex.from_arrays([records["matrix name"], records["transposed"]])
    aligned = matrix_info.reindex(keys)
    aligned.index = records.index
    precision = records["precision"] if "precision" in records.columns else pd.Series("double", index=records.index)
    bounds = pd.DataFrame(np.nan, index=records.index, columns=["bound max", "bound L2"])
    for p in precision.dropna().unique():
        rows = precision == p
        for target, column in zip(bounds.columns, bound_columns(p)):
            if column in aligned.columns:
                bounds.loc[rows, target] = pd.to_numeric(aligned.loc[rows, column], errors="coerce")
    return bounds


def _measured(records):
    """
    The records of the benchmarks which were measured, i.e. they have a time
    and no error. A failed benchmark (e.g. the matrix does not fit into the
    memory) has no difference from the CSR result.
    """
    time = pd.to_numeric(records["time median"], errors="coerce") if "time median" in records.columns else np.nan
    measured = pd.Series(time, index=records.index).notna()
    if "error" in records.columns:
        error = records["error"]
        measured &= error.isna() | (error.astype(str).str.strip() == "")
    return measured


def _diff(records, column, measured):
    """
    The difference as a number and whether the record has it. pandas reads
    "nan" (the result contains NaN) as a missing value, so a missing
    difference of a measured record (see _measured()) is taken as NaN too.
    Values which are not numbers, e.g. "N/A", mean no difference.
    """
    if column not in records.columns:
        return pd.Series(np.nan, index=records.index), pd.Series(False, index=records.index)
    values = pd.to_numeric(records[column], errors="coerce")
    is_text = records[column].map(lambda v: isinstance(v, str))
    is_nan = records[column].astype(str).str.strip().str.lower().isin(["nan", "-nan", "+nan"])
    missing = records[column].isna() & measured
    return values, values.notna() | (is_text & is_nan) | missing


def find_wrong_results(records, bounds):
    """
    Return the boolean Series `tested` and `wrong` of the records: a record is
    tested if it has the difference from the CSR result (see _diff()) and the
    bounds (see record_bounds()) and its format is not Binary
    """
    measured = _measured(records)
    diff_max, has_max = _diff(records, "CSR Diff.Max", measured)
    diff_l2, has_l2 = _diff(records, "CSR Diff.L2", measured)
    binary = records["format"].astype(str).str.contains("Binary")
    tested = has_max & bounds["bound max"].notna() & ~binary
    # NaN compares as False, so a NaN difference is caught by ~isfinite()
    wrong_max = ~np.isfinite(diff_max) | (diff_max > BOUND_FACTOR * bounds["bound max"])
    wrong_l2 = (
        has_l2
        & bounds["bound L2"].notna()
        & (~np.isfinite(diff_l2) | (diff_l2 > BOUND_FACTOR * bounds["bound L2"]))
    )
    return tested, tested & (wrong_max | wrong_l2)


def write_report(file_name, records, bounds, tested, wrong, removed):
    """
    Write the numbers of the tested and the wrong results, the wrong ones by
    the format, device and launch config and all of them with the differences
    and the bounds. The summary is printed also to the standard output.
    """
    wrong_records = records[wrong]
    orientations = wrong_records[["matrix name", "transposed"]].drop_duplicates()
    untested = records[~tested & ~records["format"].astype(str).str.contains("Binary")]
    summary = [
        f"Test of the results by the bounds of the rounding error (CSR Diff > {BOUND_FACTOR:g} x bound): "
        f"{int(tested.sum())} results tested, {len(wrong_records.index)} wrong "
        f"({len(orientations.index)} matrix orientations, {orientations['matrix name'].nunique()} matrices)"
        + (", removed from the tables" if removed else ", kept in the tables"),
    ]
    if not untested.empty:
        summary.append(
            f"   {len(untested.index)} results of {untested['matrix name'].nunique()} matrices are not tested "
            "(no difference from the CSR result or no bounds in the matrix info)"
        )
    groups = wrong_records.groupby(GROUP, sort=False)
    for key, count in groups.size().sort_values(ascending=False).items():
        group = groups.get_group(key)
        matrices = len(group[["matrix name", "transposed"]].drop_duplicates().index)
        summary.append(f"   {key[0]} [{key[1]}, {key[2]}]: {count} results, {matrices} matrix orientations")
    print("\n".join(summary))
    if not file_name:
        return
    columns = ["matrix name", "transposed", "precision"] + GROUP + ["CSR Diff.Max", "CSR Diff.L2"]
    listed = wrong_records.reindex(columns=columns).join(bounds[wrong])
    with open(file_name, "w") as file:
        file.write("\n".join(summary) + "\n")
        if not listed.empty:
            file.write("\n")
            listed.to_csv(file, sep="\t", index=False)
    print(f"The test of the results by the bounds of the rounding error is written to {file_name}")


def remove_wrong_results(records, matrix_info, report_file=None, keep=False):
    """
    Remove the wrong results (see find_wrong_results()) from the records,
    unless `keep`, and write the report (see write_report()). matrix_info is
    the one of LogRecords.load_matrix_info(). Returns the records and True if
    the results were tested by the bounds, False if matrix_info has no bounds.
    """
    if not has_bounds(matrix_info):
        print(
            "WARNING: The matrix info has no bounds of the rounding error (run a newer "
            "tnl-benchmark-spmv-matrix-info), the results are not tested by them."
        )
        return records, False
    bounds = record_bounds(records, matrix_info)
    tested, wrong = find_wrong_results(records, bounds)
    write_report(report_file, records, bounds, tested, wrong, not keep)
    if keep:
        return records, True
    return records[~wrong], True
