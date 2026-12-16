"""
Verification of the complete table built by tnl-spmv-benchmark-parse-logs.py.

The values of the table are computed once more, independently of the code
which built the table (convert_data_frame() and Speedup.py), directly from
the records of the logs, and compared with the table in its flat form (see
BenchmarkTable.get_flat_df()):

  - every record of the logs is in the table exactly once, with the same
    time, bandwidth and difference from the CSR result on the CPU, and the
    table has no result which is not in the logs. The records of the failed
    benchmarks, which have none of these values, are not in the table.
  - the number of threads of the best time of TNL CSR on the CPU of each
    matrix ("best CSR CPU threads") is the one with the minimal time.
  - every speed-up and parallel efficiency, as defined by RATIOS below, has
    the same value in the table, the table has no speed-up which RATIOS do
    not define and no speed-up defined by RATIOS is missing in the table.

RATIOS (see SpeedupRatios.py) is the specification of the derived values.
It does not reuse the definitions of VendorLibraries.py, FormatFilters.py and
Speedup.py on purpose, so that a change of them which changes the meaning of
the speed-ups is revealed.

The differences of the results of the SpMV from the CSR result on the CPU are
checked too, if the wrong results were not removed by the test with the bounds
of the rounding error (see WrongResults.py) already: a result differing by
orders of magnitude more than the other results of the same matrix is reported
as a warning, since it is probably computed by a wrong kernel.

See TableChecks.py for the integrity checks which compare the table with the
logs by the sums and the numbers of the values.
"""

import numpy as np
import pandas as pd

from BenchmarkTable import get_flat_df
from PaddingTest import NO_PADDING_TEST
from SpeedupRatios import KEY, expected_ratios, records_table, threads
from TableChecks import Checks

REL_TOL = 1e-9
# a result differs "by orders of magnitude" if its difference from the CSR
# result on the CPU is larger than this multiple of the median of the nonzero
# differences of the results of the same matrix
DIFF_OUTLIER_FACTOR = 1e3

def is_derived_column(column):
    return column.startswith("speed-up") or column in ["TNL speed-up", "eff."]


def table_ratios(flat):
    """
    The derived values of the flat table: KEY, "column" and "value", one row
    per value which is not NaN
    """
    columns = [column for column in flat.columns if is_derived_column(column)]
    melted = flat[KEY + columns].melt(id_vars=KEY, var_name="column", value_name="value")
    return melted.dropna(subset=["value"]).reset_index(drop=True)


def _differ(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return ~(np.isclose(a, b, rtol=REL_TOL, atol=0.0) | (np.isnan(a) & np.isnan(b)))


def _describe(row, columns):
    return " / ".join(str(row[column]) for column in columns)


def verify_results(flat, results, checks):
    """
    Every result is in the table exactly once with the same measured values
    """
    duplicates = results[results.duplicated(KEY, keep=False)]
    checks.result(
        not duplicates.empty,
        "Each result of the logs is unique",
        [_describe(row, KEY) for _, row in duplicates.drop_duplicates(KEY).iterrows()],
    )
    measured = ["time median", "bandwidth", "diff.max"]
    table = flat[KEY + [column for column in measured if column in flat.columns]]
    merged = results.merge(table, on=KEY, how="outer", suffixes=(" log", " table"), indicator=True)
    missing = merged[merged["_merge"] == "left_only"]
    checks.result(
        not missing.empty,
        f"Each of the {len(results.index)} results of the logs is in the table",
        [_describe(row, KEY) for _, row in missing.iterrows()],
    )
    extra = merged[merged["_merge"] == "right_only"]
    checks.result(
        not extra.empty,
        "The table has no result which is not in the logs",
        [_describe(row, KEY) for _, row in extra.iterrows()],
    )
    both = merged[merged["_merge"] == "both"]
    for column in measured:
        if f"{column} table" not in both.columns:
            continue
        differ = both[_differ(both[f"{column} log"], both[f"{column} table"])]
        checks.result(
            not differ.empty,
            f"The {column} of each result in the table is the one in the logs",
            [
                f"{_describe(row, KEY)}: log {row[f'{column} log']}, table {row[f'{column} table']}"
                for _, row in differ.iterrows()
            ],
        )


def verify_ratios(flat, results, checks):
    """
    The derived values of the table agree with RATIOS
    """
    expected = expected_ratios(results)
    actual = table_ratios(flat)
    merged = expected.merge(
        actual, on=KEY + ["column"], how="outer", suffixes=(" expected", " table"), indicator=True
    )
    for column in sorted(merged["column"].unique()):
        rows = merged[merged["column"] == column]
        description = rows["description"].dropna()
        description = description.iloc[0] if not description.empty else "not defined by the specification"
        missing = rows[rows["_merge"] == "left_only"]
        extra = rows[rows["_merge"] == "right_only"]
        both = rows[rows["_merge"] == "both"]
        differ = both[_differ(both["value expected"], both["value table"])]
        failed = not (missing.empty and extra.empty and differ.empty)
        details = (
            [f"missing in the table: {_describe(row, KEY)} = {row['value expected']}" for _, row in missing.iterrows()]
            + [f"not defined: {_describe(row, KEY)} = {row['value table']}" for _, row in extra.iterrows()]
            + [
                f"{_describe(row, KEY)}: expected {row['value expected']}, table {row['value table']}"
                for _, row in differ.iterrows()
            ]
        )
        checks.result(
            failed,
            f"'{column}' ({description}): {len(both.index) - len(differ.index)} of "
            f"{len(rows.index)} values agree with the specification",
            details,
        )
    if merged.empty:
        checks.info("The table has no speed-ups")


BEST_CSR_CPU_THREADS = "best CSR CPU threads"


def verify_best_csr_cpu_threads(flat, results, checks):
    """
    The number of threads of the best time of TNL CSR on the CPU of each
    matrix is one of those with the minimal time in the logs, and it is the
    same in all rows of the matrix
    """
    if BEST_CSR_CPU_THREADS not in flat.columns:
        checks.error(f"The table has no column '{BEST_CSR_CPU_THREADS}'")
        return
    # the variant with the test of the padding elements, see SpeedupRatios.Best
    csr = results[(results["format"] == "CSR") & (results["device"] == "CPU") & ~results[NO_PADDING_TEST]].copy()
    csr["threads"] = csr["launch config"].map(threads)
    csr = csr.dropna(subset=["threads", "time median"])
    best_time = csr.groupby("matrix name")["time median"].transform("min")
    best = csr[csr["time median"] == best_time].groupby("matrix name")["threads"].agg(set)

    in_table = flat.groupby("matrix name")[BEST_CSR_CPU_THREADS]
    inconsistent = in_table.nunique(dropna=False)
    inconsistent = inconsistent[inconsistent > 1].index.to_list()
    checks.result(
        bool(inconsistent),
        f"'{BEST_CSR_CPU_THREADS}' is the same in all rows of each matrix",
        inconsistent,
    )
    wrong = []
    for matrix, value in in_table.first().items():
        expected = best.get(matrix)
        if expected is None:
            if not pd.isna(value):
                wrong.append(f"{matrix}: table {value}, no result of CSR on the CPU")
        elif pd.isna(value) or int(value) not in expected:
            wrong.append(f"{matrix}: table {value}, expected one of {sorted(int(t) for t in expected)}")
    checks.result(
        bool(wrong),
        f"'{BEST_CSR_CPU_THREADS}' is the number of threads of the best time of CSR on the CPU",
        wrong,
    )


def verify_diffs(results, checks):
    """
    No result differs from the CSR result on the CPU by orders of magnitude
    more than the other results of the same matrix
    """
    diffs = results.dropna(subset=["diff.max"])
    nonzero = diffs[diffs["diff.max"] > 0]
    scale = nonzero.groupby("matrix name")["diff.max"].median().rename("scale")
    diffs = diffs.merge(scale, left_on="matrix name", right_index=True, how="left")
    outliers = diffs[
        ~np.isfinite(diffs["diff.max"]) | (diffs["diff.max"] > DIFF_OUTLIER_FACTOR * diffs["scale"])
    ]
    checks.result(
        not outliers.empty,
        f"No result differs from the CSR result on the CPU more than {DIFF_OUTLIER_FACTOR:g} times the median "
        "of the nonzero differences of the results of the same matrix",
        [
            f"{_describe(row, KEY)}: diff.max {row['diff.max']}, median of the matrix {row['scale']}"
            for _, row in outliers.iterrows()
        ],
        warning=True,
    )


def verify_table(name, table, records, bandwidth_factor=1.0, bounds_tested=False):
    """
    Run all verifications of the table (as returned by build_table()) built
    from the records and return the Checks with the results. If the wrong
    results were removed from the records by the test with the bounds of the
    rounding error (see WrongResults.py), the rough test of the differences
    by verify_diffs() is not done.
    """
    checks = Checks(name, title="Verification")
    flat = get_flat_df(table["df"], name == "transposed")
    results = records_table(records, bandwidth_factor)
    # e.g. --max-rows processes only some of the matrices
    results = results[results["matrix name"].isin(flat["matrix name"])].reset_index(drop=True)
    # a failed benchmark (e.g. the matrix does not fit into the memory) has no
    # values to show, it is not in the table
    failed = results[["time median", "bandwidth", "diff.max"]].isna().all(axis=1)
    if failed.any():
        checks.info(f"{int(failed.sum())} results of the logs have no measured values (failed benchmarks)")
        results = results[~failed].reset_index(drop=True)
    verify_results(flat, results, checks)
    verify_ratios(flat, results, checks)
    verify_best_csr_cpu_threads(flat, results, checks)
    if bounds_tested:
        checks.info("The wrong results were removed by the test with the bounds of the rounding error")
    else:
        verify_diffs(results, checks)
    return checks
