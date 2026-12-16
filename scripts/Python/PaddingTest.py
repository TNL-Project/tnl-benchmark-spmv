"""
The variants of the SpMV with and without the test of the padding elements.

TNL skips the test of the padding elements in SparseMatrix::vectorProduct for
the matrices known to contain no padding elements, see the option
--padding-free-flag of the benchmark. The records have the column "padding
test": "yes" for the variant with the test, "no" for the variant without it
and "N/A" for the reference libraries (see LogRecords.py). The variant with
the test (or "N/A") is the baseline, every format is measured with it.

The flat tables (tnl-spmv-benchmark-flat-table.py, SpeedupRatios.py and the
flat form of the complete table, see BenchmarkTable.get_flat_df()) have the
column NO_PADDING_TEST, True for the variant without the test. The complete
table of tnl-spmv-benchmark-parse-logs.py, whose columns are given by the
format, device, launch config, metric and reference, has the variant without
the test under the launch config with WIDE_SUFFIX, e.g. "1 TPS [no padding
test]", so that the tables read by the analysis scripts keep their columns.

The speed-up "speed-up vs padding test" is the time of the variant with the
test divided by the time of the variant without it.
"""

import pandas as pd

NO_PADDING_TEST = "no padding test"
WIDE_SUFFIX = " [no padding test]"
# the reference of the speed-up of the variant without the test vs. the variant with it
REFERENCE = "padding test"


def without_test(records):
    """
    Boolean Series: True for the records of the variant without the test
    """
    if "padding test" not in records.columns:
        return pd.Series(False, index=records.index)
    return records["padding test"].astype(str) == "no"


def wide_launch_config(launch_config, no_padding_test):
    """
    The launch config of the complete table (see WIDE_SUFFIX)
    """
    return f"{launch_config}{WIDE_SUFFIX}" if no_padding_test else launch_config


def split_wide_launch_config(launch_config):
    """
    The launch config without WIDE_SUFFIX and whether it is the variant without the test
    """
    launch_config = str(launch_config)
    if launch_config.endswith(WIDE_SUFFIX):
        return launch_config[: -len(WIDE_SUFFIX)], True
    return launch_config, False


def is_wide_without_test(launch_config):
    return split_wide_launch_config(launch_config)[1]


def with_wide_launch_configs(records):
    """
    The records with the launch configs of the complete table (see WIDE_SUFFIX)
    """
    no_test = without_test(records)
    if not no_test.any():
        return records
    records = records.copy()
    records.loc[no_test, "launch cfg."] = records.loc[no_test, "launch cfg."].astype(str) + WIDE_SUFFIX
    return records
