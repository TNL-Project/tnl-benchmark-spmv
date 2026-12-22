"""
Specification and computation of the derived values of the SpMV benchmark
results: the speed-ups and the parallel efficiency.

RATIOS is the specification of the derived values: each of them is a ratio
of the time (or the bandwidth) of two results, given relative to the result
the value belongs to (the subject). expected_ratios() computes them from the
results in the flat form (see records_table()), one row per matrix, format,
device, launch config and the variant with or without the test of the
padding elements (see PaddingTest.py).

The results of the same format (the same format with one thread, the
non-binary, non-symmetric and non-sorted formats) are taken in the same
variant as the subject, the results of the other formats and libraries and
the best results (Best) in the baseline variant, the one with the test.

tnl-spmv-benchmark-flat-table.py computes the speed-ups this way,
TableVerification.py uses it to verify the speed-ups of the table built by
tnl-spmv-benchmark-parse-logs.py (computed by Speedup.py).
"""

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from LegacyCounterparts import legacy_counterparts
from PaddingTest import NO_PADDING_TEST, REFERENCE as PADDING_TEST_REFERENCE, without_test

# A field of a result given relative to the subject: SAME is the value of the
# subject, anything else is either a fixed value or a function
# (format, device, launch_config) -> value of the subject.
SAME = "same"
# the variant with the test of the padding elements, see PaddingTest.py
BASELINE = "baseline"


@dataclass(frozen=True)
class Result:
    """
    One result of the same matrix, given by its format, device, launch config
    and the variant with or without the test of the padding elements (SAME or
    BASELINE) relative to the subject
    """

    format: object = SAME
    device: object = SAME
    launch_config: object = SAME
    padding_test: str = SAME


SUBJECT = Result()


@dataclass(frozen=True)
class Best:
    """
    The best (minimal) time of the results of the same matrix on the device
    (SAME or a fixed one) whose format passes the predicate `formats`, over
    all their launch configs, in the baseline variant (with the test of the
    padding elements)
    """

    formats: Callable
    device: object = SAME


@dataclass(frozen=True)
class Ratio:
    """
    A derived value of the subject: numerator / denominator (/ divide_by),
    both of them the metric of the given results. It is defined for the
    subjects passing `applies` (format, device, launch_config), only of the
    variant without the test of the padding elements if
    `without_padding_test_only`, and stored in the table in `column`, a name
    or a function (format, device, launch_config) -> name.
    """

    description: str
    column: object
    applies: Callable
    numerator: object
    denominator: object
    metric: str = "time median"
    divide_by: Callable = None
    without_padding_test_only: bool = False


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
        Result(format="CSR", device="CPU", launch_config="1 thread", padding_test=BASELINE),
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
        Result(format="LightSpMV Vector", launch_config="Default", padding_test=BASELINE),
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
        Result(format=lambda f, d, l: legacy_counterparts[(f, l)], launch_config="Default", padding_test=BASELINE),
        SUBJECT,
    ),
    Ratio(
        "variant without the test of the padding elements vs. the same format with the test",
        f"speed-up vs {PADDING_TEST_REFERENCE}",
        lambda f, d, l: True,
        Result(padding_test=BASELINE),
        SUBJECT,
        without_padding_test_only=True,
    ),
]

# Formats whose results are not in the table (see get_formats() in
# tnl-spmv-benchmark-parse-logs.py)
def is_excluded_format(format):
    return format.endswith("CSR Light Automatic")


# Results which are the reference solution, so they have no difference from it
def is_reference_solution(format, device):
    return device == "CPU" and format in ["CSR", "Ginkgo", "Hypre"]


KEY = ["matrix name", "format", "device", "launch config", NO_PADDING_TEST]

# the message of a failed benchmark in the logs and in the flat table
ERROR = "error"
# the columns of a result given by the subject (see Result)
RESULT_COLUMNS = ["format", "device", "launch config", NO_PADDING_TEST]


def failed(table):
    """
    Boolean Series: True for the rows of records_table(..., with_error=True)
    of the failed benchmarks which can be put to the table, i.e. those with
    the format, the device and the launch config
    """
    return table[ERROR].notna() & table[["format", "device", "launch config"]].notna().all(axis="columns")


def records_table(records, bandwidth_factor, with_error=False):
    """
    The records in the form of the flat table: one row per KEY with the
    measured values and with_error also with the message of the failed
    benchmarks (ERROR, empty for the others)
    """
    table = pd.DataFrame(
        {
            "matrix name": records["matrix name"].to_numpy(),
            "format": records["format"].to_numpy(),
            "device": records["performer"].to_numpy(),
            "launch config": records["launch cfg."].to_numpy(),
            NO_PADDING_TEST: without_test(records).to_numpy(),
            "time median": pd.to_numeric(records["time median"], errors="coerce").to_numpy(),
            "bandwidth": pd.to_numeric(records["bandwidth"], errors="coerce").to_numpy() * bandwidth_factor,
            "diff.max": pd.to_numeric(records["CSR Diff.Max"], errors="coerce").to_numpy()
            if "CSR Diff.Max" in records.columns
            else np.nan,
        }
    )
    if with_error:
        error = records[ERROR] if ERROR in records.columns else pd.Series(np.nan, index=records.index)
        # the records of the benchmarks which did not fail have no message or an empty one
        table[ERROR] = error.replace("", np.nan).to_numpy()
    table = table[~table["format"].astype(str).map(is_excluded_format)]
    reference = [is_reference_solution(f, d) for f, d in zip(table["format"], table["device"])]
    table.loc[reference, "diff.max"] = np.nan
    return table.reset_index(drop=True)


def errors_table(records):
    """
    The failed benchmarks of the records (see failed()): one row per KEY with
    the message (ERROR)
    """
    table = records_table(records, 1.0, with_error=True)
    return table.loc[failed(table), KEY + [ERROR]].reset_index(drop=True)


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
                NO_PADDING_TEST: False
                if selector.padding_test == BASELINE
                else _resolve(selector.padding_test, subjects, NO_PADDING_TEST),
            }
        )
        merged = target.merge(results[KEY + [metric]], on=KEY, how="left")
        return merged[metric].to_numpy()
    if isinstance(selector, Best):
        candidates = results[~results[NO_PADDING_TEST] & results["format"].map(selector.formats)]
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
    combos = results[RESULT_COLUMNS].drop_duplicates()
    parts = []
    for ratio in ratios:
        applying = [
            tuple(combo)
            for combo in combos.itertuples(index=False)
            if ratio.applies(*combo[:3]) and (combo[3] or not ratio.without_padding_test_only)
        ]
        if not applying:
            continue
        applying = pd.DataFrame(applying, columns=RESULT_COLUMNS)
        subjects = results.merge(applying, on=RESULT_COLUMNS)[KEY].reset_index(drop=True)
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
