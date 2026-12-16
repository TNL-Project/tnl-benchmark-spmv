import re
import sys

import pandas as pd

from VendorLibraries import vendor_format
from FormatFilters import _min_time_per_matrix, reference_libraries, reference_library_filter
from PaddingTest import REFERENCE as PADDING_TEST_REFERENCE, split_wide_launch_config, wide_launch_config


def _missing_columns(df, columns):
    """
    Return the columns from the list that are not present in the dataframe and print a warning for each.
    """
    missing = [col for col in columns if col not in df.columns]
    for col in missing:
        print(f"WARNING: Column {col} not found in the dataframe, skipping the computation.", file=sys.stderr)
    return missing


def divide_columns(df, in_colA, in_colB, out_col):
    """
    Compute out_col = in_colA / in_colB
    Division by zero yields NaN (matching the original try/except behavior).
    If any of the columns is missing, a warning is printed and nothing is computed.
    """
    if _missing_columns(df, [in_colA, in_colB, out_col]):
        return

    result = df[in_colA] / df[in_colB]
    df[out_col] = result.replace( [ float( "inf" ), float( "-inf" ) ], float( "nan" ) )


def divide_series_by_column(df, series, in_col, out_col):
    """
    Compute out_col = series / in_col, where `series` is indexed like df.
    Division by zero yields NaN. If any of the columns is missing, a warning
    is printed and nothing is computed.
    """
    if _missing_columns(df, [in_col, out_col]):
        return

    result = series / df[in_col]
    df[out_col] = result.replace( [ float( "inf" ), float( "-inf" ) ], float( "nan" ) )


def divide_column_by_number(df, in_colA, number, out_col):
    """
    Compute out_col = in_colA / number
    Division by zero yields NaN (matching the original try/except behavior).
    If any of the columns is missing, a warning is printed and nothing is computed.
    """
    if _missing_columns(df, [in_colA, out_col]):
        return

    result = df[in_colA] / number
    df[out_col] = result.replace( [ float( "inf" ), float( "-inf" ) ], float( "nan" ) )


def cpu_threads_count(launch_config):
    """
    Return the number of threads of a CPU launch config written by the
    benchmark as "1 thread" or "N threads", or None for any other launch
    config (e.g. "Default")
    """
    match = re.fullmatch(r"(\d+) threads?", str(launch_config))
    return int(match.group(1)) if match else None


# The number of threads of the best time of TNL CSR on the CPU of each matrix,
# the reference of the speed-ups "best CSR CPU"
BEST_CSR_CPU_THREADS = ("best CSR CPU threads", "", "", "", "")


def best_csr_cpu_threads(df):
    """
    Per-matrix number of threads of the best time of TNL CSR on the CPU, <NA>
    for the matrices without any result of it
    """
    columns = [
        column
        for column in df.columns
        if column[:2] == ("CSR", "CPU") and column[3] == "time median" and cpu_threads_count(column[2]) is not None
    ]
    result = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if not columns:
        return result
    times = df[columns].apply(pd.to_numeric, errors="coerce")
    known = times.notna().any(axis=1)
    best = times[known].idxmin(axis=1)
    result.loc[known] = [cpu_threads_count(column[2]) for column in best]
    return result


def has_single_thread_cpu_run(format, launch_configs, no_padding_test=False):
    """
    Check if the format was run on CPU with one thread (in the variant with or
    without the test of the padding elements, see PaddingTest.py), which is
    the reference for the speed-up and the efficiency of its multi-threaded
    runs of the same variant
    """
    return wide_launch_config("1 thread", no_padding_test) in launch_configs.get((format, "CPU"), [])


def cpu_efficiency_threads(format, launch_config, launch_configs):
    """
    The number of threads of a multi-threaded CPU run (launch config of the
    complete table) which has the run with one thread of the same format and
    variant to compare with, otherwise None
    """
    base, no_padding_test = split_wide_launch_config(launch_config)
    threads = cpu_threads_count(base)
    if threads is None or threads == 1 or not has_single_thread_cpu_run(format, launch_configs, no_padding_test):
        return None
    return threads


"""
Compute speed-up and efficiency of different formats and launch configurations
"""


class Speedup:
    def __init__(self, df, formats, launch_configs, legacy_counterparts, accelerator_devices):
        self.df = df
        self.formats = formats
        self.launch_configs = launch_configs
        self.legacy_counterparts = legacy_counterparts
        self.accelerator_devices = accelerator_devices

    def compute_cpu_efficiency(self):
        """
        Compute speed-up and parallel efficiency of the multi-threaded CPU runs
        of every format/library (TNL CSR, Hypre, Ginkgo, ...) - always w.r.t.
        the single-threaded run of the same format and of the same variant with
        or without the test of the padding elements
        """
        for format in self.formats:
            for launch_config in self.launch_configs.get((format, "CPU"), []):
                threads = cpu_efficiency_threads(format, launch_config, self.launch_configs)
                if threads is None:
                    continue
                single_thread = wide_launch_config("1 thread", split_wide_launch_config(launch_config)[1])
                print(f"Processing {format} CPU {launch_config}")
                divide_columns(
                    self.df,
                    (format, "CPU", single_thread, "time median", ""),
                    (format, "CPU", launch_config, "time median", ""),
                    (format, "CPU", launch_config, "speed-up", ""),
                )
                divide_column_by_number(
                    self.df,
                    (format, "CPU", launch_config, "speed-up", ""),
                    threads,
                    (format, "CPU", launch_config, "eff.", ""),
                )

    def compute_csr_cpu_speedup(self):
        """
        Compute speed-up of particular formats on accelerators compared to the CSR format
        on CPU with one thread ("CSR CPU") and with the best number of threads
        ("best CSR CPU"), which is stored in the column BEST_CSR_CPU_THREADS
        """
        best_csr_cpu_time = _min_time_per_matrix(self.df, "CPU", lambda format: format == "CSR")
        self.df[BEST_CSR_CPU_THREADS] = best_csr_cpu_threads(self.df)
        for format in self.formats:
            for device in self.accelerator_devices:
                if format == vendor_format(device) or not (format, device) in self.launch_configs:
                    continue
                for launch_config in self.launch_configs[(format, device)]:
                    divide_columns(
                        self.df,
                        ("CSR", "CPU", "1 thread", "time median", ""),
                        (format, device, launch_config, "time median", ""),
                        (format, device, launch_config, "speed-up", "CSR CPU"),
                    )
                    if best_csr_cpu_time is not None:
                        divide_series_by_column(
                            self.df,
                            best_csr_cpu_time,
                            (format, device, launch_config, "time median", ""),
                            (format, device, launch_config, "speed-up", "best CSR CPU"),
                        )

    def compute_library_speedup(self):
        """
        Compute speed-up of particular formats compared to the best result of
        the vendor library (cusparse on CUDA, hipsparse on HIP), Hypre and
        Ginkgo on the same accelerator device, i.e. the minimal time over all
        formats and launch configs of the library (see
        reference_library_filter()). The formats of the library itself get no
        speed-up compared to it.
        """
        for device in self.accelerator_devices:
            for reference in reference_libraries(device):
                library_ok = reference_library_filter(reference, device)
                best_time = _min_time_per_matrix(self.df, device, library_ok)
                if best_time is None:
                    continue
                for format in self.formats:
                    if library_ok(format) or (format, device) not in self.launch_configs:
                        continue
                    for launch_config in self.launch_configs[(format, device)]:
                        divide_series_by_column(
                            self.df,
                            best_time,
                            (format, device, launch_config, "time median", ""),
                            (format, device, launch_config, "speed-up", reference),
                        )

    def compute_libraries_cpu_speedup(self):
        """
        Compute speed-up of TNL CSR compared to Hypre and Ginkgo on the CPU with
        the same launch config, i.e. the same number of threads
        """
        for ref_format in ["Hypre", "Ginkgo"]:
            if ref_format in self.formats:
                for launch_config in self.launch_configs.get((ref_format, "CPU"), []):
                    divide_columns(
                        self.df,
                        (ref_format, "CPU", launch_config, "time median", ""),
                        ("CSR", "CPU", launch_config, "time median", ""),
                        (ref_format, "CPU", launch_config, "TNL speed-up", ""),
                    )

    def compute_csr_light_speedup(self):
        """
        Compute speed-up of CSR Light Automatic and CSR Light Automatic Light compared to LightSpMV Vector
        """
        if "LightSpMV Vector" in self.formats:
            for device in self.accelerator_devices:
                for launch_config in self.launch_configs.get(("CSR", device), []):
                    if split_wide_launch_config(launch_config)[0] != "Light CSR":
                        continue
                    divide_columns(
                        self.df,
                        ("CSR", device, launch_config, "bandwidth", ""),
                        ("LightSpMV Vector", device, "Default", "bandwidth", ""),
                        ("CSR", device, launch_config, "speed-up", "LightSpMV Vector"),
                    )

    def compute_binary_speedup(self):
        """
        Compute speed-up of Binary formats compared to their non-binary counterparts
        """
        for format in self.formats:
            if "Binary" in format:
                for device in self.accelerator_devices:
                    if (format, device) in self.launch_configs:
                        for launch_config in self.launch_configs[(format, device)]:
                            non_binary_format = format.replace("Binary ", "")
                            divide_columns(
                                self.df,
                                (non_binary_format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "speed-up", "non-binary"),
                            )

    def compute_symmetric_speedup(self):
        """
        Compute speed-up of Symmetric formats compared to their non-symmetric counterparts
        """
        for format in self.formats:
            if "Symmetric" in format:
                for device in self.accelerator_devices:
                    if (format, device) in self.launch_configs:
                        for launch_config in self.launch_configs[(format, device)]:
                            non_symmetric_format = format.replace("Symmetric ", "")
                            divide_columns(
                                self.df,
                                (non_symmetric_format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "speed-up", "non-symmetric"),
                            )

    def compute_sorted_speedup(self):
        """
        Compute speed-up of Sorted formats compared to their non-sorted counterparts
        """
        for format in self.formats:
            if "Sorted" in format:
                for device in self.accelerator_devices:
                    if (format, device) in self.launch_configs:
                        for launch_config in self.launch_configs[(format, device)]:
                            non_sorted_format = re.sub(r"(Sigma-\d+-)?Sorted ", "", format)
                            divide_columns(
                                self.df,
                                (non_sorted_format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "time median", ""),
                                (format, device, launch_config, "speed-up", "non-sorted"),
                            )

    def compute_legacy_speedup(self):
        """
        Compute speed-up of formats compared to their legacy counterparts
        """
        for format in self.formats:
            for device in self.accelerator_devices:
                if (format, device) in self.launch_configs:
                    for launch_config in self.launch_configs[(format, device)]:
                        base = split_wide_launch_config(launch_config)[0]
                        if not self.legacy_counterparts.get((format, base)):
                            continue
                        legacy_format = self.legacy_counterparts[(format, base)]
                        if legacy_format in self.formats:
                            if (format, device) in self.launch_configs and (
                                legacy_format,
                                device,
                            ) in self.launch_configs:
                                divide_columns(
                                    self.df,
                                    (legacy_format, device, "Default", "time median", ""),
                                    (format, device, launch_config, "time median", ""),
                                    (
                                        format,
                                        device,
                                        launch_config,
                                        "speed-up",
                                        legacy_format,
                                    ),
                                )

    def compute_padding_test_speedup(self):
        """
        Compute speed-up of the variant without the test of the padding
        elements compared to the same format, device and launch config with
        the test (see PaddingTest.py)
        """
        for (format, device), launch_configs in self.launch_configs.items():
            for launch_config in launch_configs:
                base, no_padding_test = split_wide_launch_config(launch_config)
                if not no_padding_test:
                    continue
                divide_columns(
                    self.df,
                    (format, device, base, "time median", ""),
                    (format, device, launch_config, "time median", ""),
                    (format, device, launch_config, "speed-up", PADDING_TEST_REFERENCE),
                )

    def compute_speedup(self):

        self.compute_cpu_efficiency()
        self.compute_csr_cpu_speedup()
        self.compute_library_speedup()
        self.compute_libraries_cpu_speedup()
        self.compute_csr_light_speedup()
        self.compute_binary_speedup()
        self.compute_symmetric_speedup()
        self.compute_sorted_speedup()
        self.compute_legacy_speedup()
        self.compute_padding_test_speedup()
        return self.df
