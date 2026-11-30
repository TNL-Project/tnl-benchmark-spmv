"""
Verification of the complete table built by tnl-spmv-benchmark-parse-logs.py.

The values of the table are computed once more, independently of the code
which built the table (convert_data_frame() and Speedup.py), directly from
the records of the logs, and compared with the table in its flat form (see
BenchmarkTable.get_flat_df()):

  - every record of the logs is in the table exactly once, with the same
    time, bandwidth and difference from the CSR result on the CPU, and the
    table has no result which is not in the logs.
  - the number of threads of the best time of TNL CSR on the CPU of each
    matrix ("best CSR CPU threads") is the one with the minimal time.
  - every speed-up and parallel efficiency, as defined by RATIOS below, has
    the same value in the table, the table has no speed-up which RATIOS do
    not define and no speed-up defined by RATIOS is missing in the table.

RATIOS is the specification of the derived values: each of them is a ratio
of the time (or the bandwidth) of two results, given relative to the result
the value belongs to (the subject). It does not reuse the definitions of
VendorLibraries.py and FormatFilters.py on purpose, so that a change of them
which changes the meaning of the speed-ups is revealed.

The differences of the results of the SpMV from the CSR result on the CPU are
checked too: a result differing by orders of magnitude more than the other
results of the same matrix is reported as a warning, since it is probably
computed by a wrong kernel.

See TableChecks.py for the integrity checks which compare the table with the
logs by the sums and the numbers of the values.
"""

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from BenchmarkTable import get_flat_df
from LegacyCounterparts import legacy_counterparts
from TableChecks import Checks

REL_TOL = 1e-9
# a result differs "by orders of magnitude" if its difference from the CSR
# result on the CPU is larger than this multiple of the median of the nonzero
# differences of the results of the same matrix
DIFF_OUTLIER_FACTOR = 1e3

# A field of a result given relative to the subject: SAME is the value of the
# subject, anything else is either a fixed value or a function
# (format, device, launch_config) -> value of the subject.
SAME = "same"


@dataclass(frozen=True)
class Result:
    """
    One result of the same matrix, given by its format, device and launch
    config relative to the subject
    """

    format: object = SAME
    device: object = SAME
    launch_config: object = SAME


SUBJECT = Result()


@dataclass(frozen=True)
class Best:
    """
    The best (minimal) time of the results of the same matrix on the device
    (SAME or a fixed one) whose format passes the predicate `formats`, over
    all their launch configs
    """

    formats: Callable
    device: object = SAME


@dataclass(frozen=True)
class Ratio:
    """
    A derived value of the subject: numerator / denominator (/ divide_by),
    both of them the metric of the given results. It is defined for the
    subjects passing `applies` (format, device, launch_config) and stored in
    the table in `column`, a name or a function (format, device,
    launch_config) -> name.
    """

    description: str
    column: object
    applies: Callable
    numerator: object
    denominator: object
    metric: str = "time median"
    divide_by: Callable = None


def threads(launch_config):
    match = re.fullmatch(r"(\d+) threads?", str(launch_config))
    return int(match.group(1)) if match else None


def is_multithreaded_cpu(format, device, launch_config):
    count = threads(launch_config)
    return device == "CPU" and count is not None and count > 1


VENDOR_LIBRARIES = {"CUDA": "cusparse", "HIP": "hipsparse"}


def is_vendor(format, device):
    vendor = VENDOR_LIBRARIES.get(device)
    return vendor is not None and format.startswith(vendor)


def is_hypre(format):
    return format == "Hypre" or format.startswith("Hypre ")


def is_ginkgo(format):
    # Ginkgo Sparselib calls the vendor library, it is not a kernel of Ginkgo
    return (format == "Ginkgo" or format.startswith("Ginkgo ")) and format != "Ginkgo Sparselib"


def on_accelerator(device):
    return device != "CPU"


RATIOS = [
    Ratio(
        "multi-threaded CPU run vs. one thread of the same format",
        "speed-up",
        is_multithreaded_cpu,
        Result(launch_config="1 thread"),
        SUBJECT,
    ),
    Ratio(
        "parallel efficiency: the speed-up vs. one thread divided by the number of threads",
        "eff.",
        is_multithreaded_cpu,
        Result(launch_config="1 thread"),
        SUBJECT,
        divide_by=lambda f, d, l: threads(l),
    ),
    Ratio(
        "Hypre or Ginkgo on the CPU vs. TNL CSR with the same number of threads",
        "TNL speed-up",
        lambda f, d, l: d == "CPU" and f in ["Hypre", "Ginkgo"],
        SUBJECT,
        Result(format="CSR"),
    ),
    Ratio(
        "accelerator vs. TNL CSR on the CPU with one thread",
        "speed-up vs CSR CPU",
        lambda f, d, l: on_accelerator(d) and f != VENDOR_LIBRARIES.get(d),
        Result(format="CSR", device="CPU", launch_config="1 thread"),
        SUBJECT,
    ),
    Ratio(
        "accelerator vs. TNL CSR on the CPU with the best number of threads",
        "speed-up vs best CSR CPU",
        lambda f, d, l: on_accelerator(d) and f != VENDOR_LIBRARIES.get(d),
        Best(lambda f: f == "CSR", device="CPU"),
        SUBJECT,
    ),
    Ratio(
        "CUDA vs. the best format and algorithm of cuSPARSE",
        "speed-up vs cusparse",
        lambda f, d, l: d == "CUDA" and not is_vendor(f, d),
        Best(lambda f: f.startswith("cusparse")),
        SUBJECT,
    ),
    Ratio(
        "HIP vs. the best format and algorithm of hipSPARSE",
        "speed-up vs hipsparse",
        lambda f, d, l: d == "HIP" and not is_vendor(f, d),
        Best(lambda f: f.startswith("hipsparse")),
        SUBJECT,
    ),
    Ratio(
        "accelerator vs. the best kernel of Hypre on the same device",
        "speed-up vs Hypre",
        lambda f, d, l: on_accelerator(d) and not is_hypre(f),
        Best(is_hypre),
        SUBJECT,
    ),
    Ratio(
        "accelerator vs. the best kernel of Ginkgo on the same device (without Ginkgo Sparselib)",
        "speed-up vs Ginkgo",
        lambda f, d, l: on_accelerator(d) and not is_ginkgo(f),
        Best(is_ginkgo),
        SUBJECT,
    ),
    Ratio(
        "TNL CSR Light vs. LightSpMV Vector, by the bandwidth",
        "speed-up vs LightSpMV Vector",
        lambda f, d, l: on_accelerator(d) and f == "CSR" and l == "Light CSR",
        SUBJECT,
        Result(format="LightSpMV Vector", launch_config="Default"),
        metric="bandwidth",
    ),
    Ratio(
        "Binary format vs. the same format without Binary",
        "speed-up vs non-binary",
        lambda f, d, l: on_accelerator(d) and "Binary" in f,
        Result(format=lambda f, d, l: f.replace("Binary ", "")),
        SUBJECT,
    ),
    Ratio(
        "Symmetric format vs. the same format without Symmetric",
        "speed-up vs non-symmetric",
        lambda f, d, l: on_accelerator(d) and "Symmetric" in f,
        Result(format=lambda f, d, l: f.replace("Symmetric ", "")),
        SUBJECT,
    ),
    Ratio(
        "Sorted or Sigma-N-Sorted format vs. the same format without sorting",
        "speed-up vs non-sorted",
        lambda f, d, l: on_accelerator(d) and "Sorted" in f,
        Result(format=lambda f, d, l: re.sub(r"(Sigma-\d+-)?Sorted ", "", f)),
        SUBJECT,
    ),
    Ratio(
        "format vs. its legacy implementation (see LegacyCounterparts.py)",
        lambda f, d, l: f"speed-up vs {legacy_counterparts[(f, l)]}",
        lambda f, d, l: on_accelerator(d) and (f, l) in legacy_counterparts,
        Result(format=lambda f, d, l: legacy_counterparts[(f, l)], launch_config="Default"),
        SUBJECT,
    ),
]

# Formats whose results are not in the table (see get_formats() in
# tnl-spmv-benchmark-parse-logs.py)
def is_excluded_format(format):
    return format.endswith("CSR Light Automatic")


# Results which are the reference solution, so they have no difference from it
def is_reference_solution(format, device):
    return device == "CPU" and format in ["CSR", "Ginkgo", "Hypre"]


KEY = ["matrix name", "format", "device", "launch config"]


def _records_table(records, bandwidth_factor):
    """
    The records in the form of the flat table: one row per KEY with the
    measured values
    """
    table = pd.DataFrame(
        {
            "matrix name": records["matrix name"].to_numpy(),
            "format": records["format"].to_numpy(),
            "device": records["performer"].to_numpy(),
            "launch config": records["launch cfg."].to_numpy(),
            "time median": pd.to_numeric(records["time median"], errors="coerce").to_numpy(),
            "bandwidth": pd.to_numeric(records["bandwidth"], errors="coerce").to_numpy() * bandwidth_factor,
            "diff.max": pd.to_numeric(records["CSR Diff.Max"], errors="coerce").to_numpy()
            if "CSR Diff.Max" in records.columns
            else np.nan,
        }
    )
    table = table[~table["format"].map(is_excluded_format)]
    reference = [is_reference_solution(f, d) for f, d in zip(table["format"], table["device"])]
    table.loc[reference, "diff.max"] = np.nan
    return table.reset_index(drop=True)


def _resolve(field, subjects, name):
    """
    The values of the field of a Result for each subject
    """
    if callable(field):
        combos = subjects[["format", "device", "launch config"]].drop_duplicates()
        values = {tuple(combo): field(*combo) for combo in combos.itertuples(index=False)}
        return [values[combo] for combo in subjects[["format", "device", "launch config"]].itertuples(index=False)]
    if field == SAME:
        return subjects[name].to_list()
    return [field] * len(subjects.index)


def _select(selector, subjects, results, metric):
    """
    The metric of the result given by the selector for each subject, aligned
    with subjects
    """
    if isinstance(selector, Result):
        target = pd.DataFrame(
            {
                "matrix name": subjects["matrix name"].to_numpy(),
                "format": _resolve(selector.format, subjects, "format"),
                "device": _resolve(selector.device, subjects, "device"),
                "launch config": _resolve(selector.launch_config, subjects, "launch config"),
            }
        )
        merged = target.merge(results[KEY + [metric]], on=KEY, how="left")
        return merged[metric].to_numpy()
    if isinstance(selector, Best):
        candidates = results[results["format"].map(selector.formats)]
        if selector.device == SAME:
            best = candidates.groupby(["matrix name", "device"])[metric].min().rename("best").reset_index()
            merged = subjects[["matrix name", "device"]].merge(best, on=["matrix name", "device"], how="left")
        else:
            candidates = candidates[candidates["device"] == selector.device]
            best = candidates.groupby("matrix name")[metric].min().rename("best").reset_index()
            merged = subjects[["matrix name"]].merge(best, on="matrix name", how="left")
        return merged["best"].to_numpy()
    raise TypeError(f"Unknown selector {selector!r}")


def expected_ratios(results, ratios=RATIOS):
    """
    Compute the derived values defined by `ratios` from the results (see
    _records_table()). Returns a DataFrame with the KEY, "column",
    "description" and "value", one row per defined value.
    """
    combos = results[["format", "device", "launch config"]].drop_duplicates()
    parts = []
    for ratio in ratios:
        applying = [tuple(combo) for combo in combos.itertuples(index=False) if ratio.applies(*combo)]
        if not applying:
            continue
        applying = pd.DataFrame(applying, columns=["format", "device", "launch config"])
        subjects = results.merge(applying, on=["format", "device", "launch config"])[KEY].reset_index(drop=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = _select(ratio.numerator, subjects, results, ratio.metric) / _select(
                ratio.denominator, subjects, results, ratio.metric
            )
            if ratio.divide_by is not None:
                value = value / np.asarray(_resolve(ratio.divide_by, subjects, None), dtype=float)
        part = subjects.copy()
        part["column"] = _resolve(ratio.column, subjects, None)
        part["description"] = ratio.description
        part["value"] = value
        parts.append(part[np.isfinite(part["value"])])
    if not parts:
        return pd.DataFrame(columns=KEY + ["column", "description", "value"])
    return pd.concat(parts, ignore_index=True)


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
    csr = results[(results["format"] == "CSR") & (results["device"] == "CPU")].copy()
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


def verify_table(name, table, records, bandwidth_factor=1.0):
    """
    Run all verifications of the table (as returned by build_table()) built
    from the records and return the Checks with the results
    """
    checks = Checks(name, title="Verification")
    flat = get_flat_df(table["df"], name == "transposed")
    results = _records_table(records, bandwidth_factor)
    # e.g. --max-rows processes only some of the matrices
    results = results[results["matrix name"].isin(flat["matrix name"])].reset_index(drop=True)
    verify_results(flat, results, checks)
    verify_ratios(flat, results, checks)
    verify_best_csr_cpu_threads(flat, results, checks)
    verify_diffs(results, checks)
    return checks
