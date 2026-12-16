#!/usr/bin/python3

"""
Parse the log files from tnl-benchmark-spmv, convert them to one big table
(one row per matrix, one column per format/device/launch config/metric) and
compute all speed-ups. The results for the original and the transposed
matrices are processed separately, each giving one table. Both tables are
stored in a binary (pickle) file, which tnl-spmv-benchmark-analysis-tables.py
and the scripts in poster-sc2026/ then load. The tables can be also exported
to HTML or Excel (see --export) and in the flat form, one row per matrix,
orientation, format, device and launch config, to Parquet or CSV (see
--flat-export).
"""

import pandas as pd
import numpy as np
import argparse
import sys
import MultiindexCreator as mic
import Speedup
import TableChecks
import TableVerification
from MatrixStatColumns import MATRIX_STAT_COLUMNS
from VendorLibraries import vendor_format
from FormatFilters import reference_libraries, reference_library_filter
from LegacyCounterparts import legacy_counterparts
from LogRecords import (
    symmetry_columns,
    load_matrix_info,
    parse_input_files,
    resolve_duplicates,
    write_matrices_list,
)
from BenchmarkTable import save_tables, export_tables, export_flat_tables, print_formats_and_launch_configs
from PaddingTest import REFERENCE as PADDING_TEST_REFERENCE, split_wide_launch_config, with_wide_launch_configs
from WrongResults import remove_wrong_results

bw_units = "TB/s"

def get_arg_parser():
    parser = argparse.ArgumentParser(
        description="Script for parsing log files from tnl-benchmark-spmv and storing "
        "the complete table, including all computed speed-ups, in a binary file."
    )
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        help="Input files",
        default=["sparse-matrix-benchmark.log"],
    )
    parser.add_argument(
        "-v", "--verbose", help="Set verbose output.", action="store_true", default=True
    )
    parser.add_argument(
        "-o",
        "--output",
        default="spmv-benchmark-table.pkl",
        metavar="FILE",
        help="Binary (pickle) file where the complete table is stored "
        "(default: spmv-benchmark-table.pkl)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=-1,
        help="Maximum number of rows to process from the input files",
    )
    parser.add_argument(
        "--duplicates",
        choices=["first", "last", "min", "max"],
        default="first",
        help="How to resolve records of the same matrix, format, device and launch config "
        "appearing more than once, e.g. the CPU results which the CUDA and HIP benchmarks "
        "repeat: use the first or the last one in the order of the input files, or the one "
        "with the smaller or the larger median time (default: first)",
    )
    parser.add_argument(
        "--matrix-info",
        default="matrix-info.jsonl",
        metavar="FILE",
        help="JSONL file with the structural matrix info (dimensions, symmetry, "
        "MatrixStatistics) written once per matrix by tnl-benchmark-spmv-matrix-info, joined in here by "
        "(matrix name, transposed). If the file does not exist, these fields are taken from "
        "the benchmark logs instead, as before (default: matrix-info.jsonl)",
    )
    parser.add_argument(
        "--wrong-results-report",
        default="spmv-benchmark-wrong-results.txt",
        metavar="FILE",
        help="File with the results whose difference from the CSR result on the CPU exceeds twice the bounds "
        "of the rounding error from --matrix-info, see WrongResults.py. They are removed from the tables "
        "(default: spmv-benchmark-wrong-results.txt)",
    )
    parser.add_argument(
        "--keep-wrong-results",
        help="Keep the wrong results (see --wrong-results-report) in the tables, only report them",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--fill-transposed",
        help="Fill the table for the transposed matrices with the results for the original "
        "ones for the structurally symmetric matrices, whose transposition is not benchmarked",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--matrices-report",
        default="spmv-benchmark-matrices.txt",
        metavar="FILE",
        help="File listing the matrices missing in some of the input files, with their "
        "dimensions, nonzeros and the estimated memory of the CSR format "
        "(default: spmv-benchmark-matrices.txt)",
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
    parser.add_argument(
        "--checks-report",
        default="spmv-benchmark-checks.txt",
        metavar="FILE",
        help="File with the results of the integrity checks and the verification of the tables, "
        "see TableChecks.py and TableVerification.py (default: spmv-benchmark-checks.txt)",
    )
    parser.add_argument(
        "--export",
        nargs="+",
        default=[],
        metavar="FILE",
        help="Export the complete tables also to the given files, the format is given by "
        "the extension: .html or .xlsx",
    )
    parser.add_argument(
        "--flat-export",
        nargs="+",
        default=[],
        metavar="FILE",
        help="Export the complete tables also in the flat form, one row per matrix, orientation, "
        "format, device, launch config and variant with or without the test of the padding elements "
        "(see BenchmarkTable.get_flat_df()), to the given files, "
        "the format is given by the extension: .parquet or .csv",
    )
    return parser


def add_to_multiindex(mc, format, device, launch_config, launch_configs):
    """
    Register the output columns for one (format, device, launch_config)
    combination with the MultiindexCreator `mc`. Each call to mc.add_entry()
    below adds one column, addressed later as a 5-tuple
    (format, device, launch_config, metric, reference) - `reference` is only
    meaningful for "speed-up" columns (empty string otherwise) and names what
    the speed-up was computed against, e.g. speed-up vs. the vendor library of
    the device ("cusparse" on CUDA, "hipsparse" on HIP, see
    VendorLibraries.py) or vs. "non-binary" (the same format's non-Binary
    counterpart).

    There are two branches:
      - CSR/Hypre/Ginkgo on CPU: these are the reference solution, so they
        have no diff.max.
      - everything else: bandwidth/time/diff.max, plus whichever speed-up
        comparisons apply to this format (see the comments below).
    In both branches, CPU runs with "N threads" launch configs get the
    speed-up and the parallel efficiency ("eff.") w.r.t. the "1 thread" run
    of the same format, if there is one.

    The variant without the test of the padding elements has the launch
    config with the suffix of PaddingTest.WIDE_SUFFIX and the speed-up vs.
    the variant with the test ("speed-up", "padding test").
    """
    base_launch_config, no_padding_test = split_wide_launch_config(launch_config)
    cpu_efficiency_data = []
    if device == "CPU" and Speedup.cpu_efficiency_threads(format, launch_config, launch_configs) is not None:
        cpu_efficiency_data = ["speed-up", "eff."]

    if (format in ["CSR", "Hypre", "Ginkgo"]) and device == "CPU":
        bm_data = ["bandwidth", "time median"] + cpu_efficiency_data
        if format in ["Hypre", "Ginkgo"]:
            bm_data.append("TNL speed-up")
        for data in bm_data:
            mc.add_entry([format, "CPU", launch_config, data])
            #print(f"   >>> {format} CPU {launch_config} {data}")
        if no_padding_test:
            mc.add_entry([format, "CPU", launch_config, "speed-up", PADDING_TEST_REFERENCE])
    else:
        # Here we add all the other formats
        if (format, device) in launch_configs:
            for data in [
                "bandwidth",
                "time median",
                "diff.max",
            ] + cpu_efficiency_data:
                mc.add_entry([format, device, launch_config, data])
                #print(f"   >>> {format} {device} {launch_config} {data}")
        # If there is a legacy counterpart for the format we add speed-up to compare both
        legacy_format = legacy_counterparts.get(format)
        if legacy_format:
            mc.add_entry([format, device, launch_config, "speed-up", legacy_format])
            #print(f"   >>> {format} {device} {launch_config} speed-up {legacy_format}")

        # Here we add speed-up comparisons with CSR on CPU with one thread and
        # with the best number of threads, and with the best result of the
        # vendor library of the device (cusparse on CUDA, hipsparse on HIP),
        # Hypre and Ginkgo, for the formats which are not of that library (see
        # Speedup.compute_library_speedup())
        if device != "CPU":
            if format != vendor_format(device):
                mc.add_entry([format, device, launch_config, "speed-up", "CSR CPU"])
                mc.add_entry([format, device, launch_config, "speed-up", "best CSR CPU"])
            for library in reference_libraries(device):
                if not reference_library_filter(library, device)(format):
                    mc.add_entry([format, device, launch_config, "speed-up", library])
        # Add speedup of CSR Light compared to Light SpMV
        if format == "CSR" and base_launch_config == "Light CSR":
            mc.add_entry([format, device, launch_config, "speed-up", "LightSpMV Vector"])
            #print(f"   >>> {format} {device} {launch_config} speed-up LightSpMV Vector")

        # Here we add speed-up comparisons for Binary,Symmetric and Sorted formats
        if device != "CPU":
            if "Binary" in format:
                mc.add_entry([format, device, launch_config, "speed-up", "non-binary"])
                #print(f"   >>> {format} {device} {launch_config} speed-up non-binary")
            if "Symmetric" in format:
                mc.add_entry(
                    [format, device, launch_config, "speed-up", "non-symmetric"]
                )
                #print(f"   >>> {format} {device} {launch_config} speed-up non-symmetric")
            if "Sorted" in format:
                mc.add_entry([format, device, launch_config, "speed-up", "non-sorted"])
                #print(f"   >>> {format} {device} {launch_config} speed-up non-sorted")
            if (format, base_launch_config) in legacy_counterparts:
                mc.add_entry(
                    [
                        format,
                        device,
                        launch_config,
                        "speed-up",
                        legacy_counterparts[(format, base_launch_config)],
                    ]
                )
                #print(
                #    f"   >>> {format} {device} {launch_config} speed-up {legacy_counterparts[(format, launch_config)]}"
                #)
        if no_padding_test:
            mc.add_entry([format, device, launch_config, "speed-up", PADDING_TEST_REFERENCE])


def get_multiindex(input_df, formats, launch_configs, accelerator_devices):
    """
    Build the 5-level column MultiIndex for the final wide-format DataFrame:
    one column per (format, device, launch_config, metric, reference) - see
    add_to_multiindex() for what that 5-tuple means.

    Columns are added in three groups, in this order:
      1. per-matrix identity/metadata (name, size, and the statistics from
         MatrixStatistics.h) - level 1 only, the other 4 levels stay "".
      2. one benchmark-result column per (format, device, launch_config)
         actually present in `launch_configs`, via add_to_multiindex().
      3. two special-case columns appended per (format, device): which
         format is fastest for "CSR Light Automatic" ("speed-up" vs.
         LightSpMV), and "CSR Light Best"'s own timing.
    """
    mc = mic.MultiindexCreator(5)
    mc.add_entries([["Matrix name"], ["rows"], ["columns"], ["nonzeros"], ["nonzeros per row"]])
    mc.add_entries([[column] for column in symmetry_columns])
    mc.add_entries([[stat] for stat in MATRIX_STAT_COLUMNS])
    # filled by Speedup.compute_csr_cpu_speedup()
    mc.add_entry([Speedup.BEST_CSR_CPU_THREADS[0]])

    for format in formats:
        for device in ["CPU"] + accelerator_devices:
            if (format, device) in launch_configs:
                for launch_config in launch_configs[(format, device)]:
                    print(f"Adding to multiindex: {format} {device} {launch_config}")
                    add_to_multiindex(mc, format, device, launch_config, launch_configs)

            # Finaly we add column with the format exhibiting the best performance for given matrix
            if (
                format == "CSR Light Automatic" or format == "CSR Light Automatic Light"
            ) and device != "CPU":
                mc.add_entry([format, device, "", "speed-up", "LightSpMV Vector"])
            if format == "CSR Light Best" and device != "CPU":
                mc.add_entry(["CSR Light Best", device, "", "TPS"])

    return mc.get_multiindex()


def convert_data_frame(input_df, multicolumns, df_data, begin_idx=0, end_idx=-1):
    """
    Convert `input_df` - one row per (matrix, format, device, launch config),
    "long" format - into the "wide" table the rest of the script works with:
    one row per matrix, one column per (format, device, launch_config,
    metric, reference) matching `multicolumns` (see get_multiindex()).

    Reshaping is done with melt() + pivot_table() (vectorized) rather than
    iterating rows in Python, which matters here since `input_df` can have
    hundreds of thousands of rows (many matrices x many format/device/
    launch-config combinations x few metrics each).

    begin_idx/end_idx select a slice of matrices (by first-seen order) to
    process, e.g. for --max-rows.
    """
    if end_idx == -1:
        end_idx = len(input_df.index)
    matrix_names = input_df["matrix name"].drop_duplicates().tolist()
    matrix_names = matrix_names[begin_idx:end_idx]

    if not matrix_names:
        return pd.DataFrame(columns=multicolumns)

    df = input_df[input_df["matrix name"].isin(matrix_names)].copy()

    df["bandwidth"] = pd.to_numeric(df["bandwidth"], errors="coerce")
    if bw_units == "TB/s":
        df["bandwidth"] = df["bandwidth"] / 1024
    df["time median"] = pd.to_numeric(df["time median"], errors="coerce")
    df["CSR Diff.Max"] = pd.to_numeric(df["CSR Diff.Max"], errors="coerce")

    # CSR/Ginkgo/Hypre on the CPU are themselves the reference solution that
    # every other run's "diff.max" is measured against, so a diff.max value
    # for one of them would just be noise (or a solver artifact) - blank it
    # out rather than let it show up as a spurious accuracy warning.
    cpu_no_diff_mask = (df["performer"] == "CPU") & (df["format"].isin(["CSR", "Ginkgo", "Hypre"]))
    df.loc[cpu_no_diff_mask, "CSR Diff.Max"] = float("nan")

    # Reshape long -> even longer: one row per (matrix, format, performer,
    # launch cfg., metric) with a single "value" column, dropping rows whose
    # value is NaN (e.g. diff.max blanked out just above, or a metric that
    # simply wasn't recorded for that run).
    melted = df.melt(
        id_vars=["matrix name", "format", "performer", "launch cfg."],
        value_vars=["bandwidth", "time median", "CSR Diff.Max"],
        var_name="metric",
        value_name="value",
    )
    metric_map = {"bandwidth": "bandwidth", "time median": "time median", "CSR Diff.Max": "diff.max"}
    melted["metric"] = melted["metric"].map(metric_map)
    melted = melted.dropna(subset=["value"])

    # ... then pivot long -> wide: one row per matrix, one column per
    # (format, performer, launch cfg., metric) combination that actually has
    # data. aggfunc="first" is a formality - each (matrix, format, performer,
    # launch cfg., metric) combination should have exactly one value; if the
    # input ever had duplicates, this silently keeps the first one.
    result = melted.pivot_table(
        index="matrix name",
        columns=["format", "performer", "launch cfg.", "metric"],
        values="value",
        aggfunc="first",
    )

    # pivot_table only produces 4 column levels (format, performer,
    # launch cfg., metric); pad on the 5th ("reference", used only by
    # speed-up columns added below/in Speedup.py) as an empty string so the
    # columns match multicolumns' 5-level shape.
    if not result.columns.empty:
        result.columns = pd.MultiIndex.from_tuples([(*col, "") for col in result.columns])

    # Cosmetic: diff.max values that happen to be whole numbers (most
    # commonly 0.0, i.e. "no difference") are shown as plain ints ("0")
    # instead of floats ("0.0") - purely a display choice, made per-column
    # via an object dtype so the exact (non-integral) diff.max values stay
    # as floats within the same column.
    for col in result.columns:
        if len(col) > 3 and col[3] == "diff.max":
            vals = result[col]
            if vals.dtype == np.float64:
                result[col] = vals.astype(object)
                mask = vals.notna() & (vals == vals.fillna(0.0).astype(int))
                result.loc[mask, col] = vals[mask].astype(int).astype(object)

    # Matrix-level fields (name/size/statistics) are constant across every
    # row of `df` for a given matrix, but not every benchmark writes all of
    # them (e.g. the reference benchmark does not emit MatrixStatistics), so
    # take the first non-null value of each field per matrix. Both `result`
    # and the metadata are indexed by "matrix name" and reindexed to
    # matrix_names, since pivot_table sorts the matrices by name. The metadata
    # columns are joined to `result` at once, adding them one by one makes
    # pandas warn about a fragmented DataFrame.
    result = result.reindex(matrix_names)
    metadata = df.groupby("matrix name", sort=False).first()
    metadata = metadata.reindex(matrix_names)

    # "rows"/"columns"/"nonzeros" are missing only if both the logs and
    # --matrix-info lack them, e.g. trimmed logs parsed without having run
    # tnl-benchmark-spmv-matrix-info first (see load_matrix_info()/combine_with_matrix_info())
    rows = metadata["rows"] if "rows" in metadata.columns else pd.Series(np.nan, index=metadata.index)
    nonzeros = pd.to_numeric(
        metadata["nonzeros"] if "nonzeros" in metadata.columns else pd.Series(np.nan, index=metadata.index),
        errors="coerce",
    )
    metadata_columns = {
        "Matrix name": metadata.index.to_series(index=metadata.index),
        "rows": rows,
        "columns": metadata["columns"] if "columns" in metadata.columns else pd.Series(np.nan, index=metadata.index),
        "nonzeros": nonzeros,
        "nonzeros per row": nonzeros / pd.to_numeric(rows, errors="coerce"),
    }
    for column in symmetry_columns:
        if column in metadata.columns:
            metadata_columns[column] = metadata[column].map(
                {"true": True, "false": False, True: True, False: False}
            )
    for stat in MATRIX_STAT_COLUMNS:
        if stat in metadata.columns:
            metadata_columns[stat] = pd.to_numeric(metadata[stat], errors="coerce")
    metadata_df = pd.DataFrame(
        {(name, "", "", "", ""): values for name, values in metadata_columns.items()}, index=metadata.index
    )
    result = pd.concat([result, metadata_df], axis=1)

    # `multicolumns` (from get_multiindex()) is the full, format-independent
    # set of columns the rest of the pipeline expects; `result` only has
    # columns for (format, device, launch_config) combinations that actually
    # had data. reindex(columns=...) adds the missing ones back as all-NaN
    # (e.g. a format that wasn't run on every device) rather than leaving
    # them out, so every output DataFrame has the same column shape.
    result = result.reindex(columns=multicolumns)
    result = result.reindex(matrix_names)
    result = result.reset_index(drop=True)

    result.replace("", float("nan"), inplace=True)
    result = result.copy()
    return result


def get_formats(input_df):
    """
    Get the list of formats to generate output columns for: every format
    name found in the benchmark log, minus the "CSR Light Automatic" family
    (an internal auto-tuning wrapper around the other CSR Light kernels,
    not itself a distinct storage format worth its own row/column).
    """
    formats = list(
        set(input_df["format"].values.tolist())
    )  # list of all formats in the benchmark results
    if "CSR Light Automatic" in formats:
        formats.remove("CSR Light Automatic")
    if "Binary CSR Light Automatic" in formats:
        formats.remove("Binary CSR Light Automatic")
    if "Symmetric CSR Light Automatic" in formats:
        formats.remove("Symmetric CSR Light Automatic")
    if "Symmetric Binary CSR Light Automatic" in formats:
        formats.remove("Symmetric Binary CSR Light Automatic")
    formats.sort()
    return formats


def get_accelerator_devices(input_df):
    """
    Get the sorted list of accelerator backends (everything but "CPU") present
    in the "performer" column, e.g. "CUDA", "HIP", "SYCL".
    """
    # the records of some failed benchmarks (e.g. the matrix cannot be copied to the GPU) have no performer
    return sorted(set(input_df["performer"].dropna().unique()) - {"CPU"})


def get_launch_configs(input_df):
    """
    Build {(format, device): [launch_config, ...]} - the set of launch
    configs actually present in the log for each (format, device) pair, in
    first-seen order. get_multiindex()/add_to_multiindex() use this to know
    which columns to create; convert_data_frame() doesn't need it (it derives
    columns straight from the data via pivot_table).
    """
    launch_configs = {}
    # without the failed benchmarks which have no performer, see get_accelerator_devices()
    combinations = input_df[["format", "performer", "launch cfg."]].dropna().drop_duplicates()
    for format, device, launch_cfg in combinations.itertuples(index=False):
        launch_configs.setdefault((format, device), []).append(launch_cfg)
    return launch_configs


def build_table(input_df, args):
    """
    Convert the records of the input files to the multiindex table and compute speed-ups
    """
    formats = get_formats(input_df)
    accelerator_devices = get_accelerator_devices(input_df)
    print(f"Accelerator devices found in the data: {accelerator_devices}")
    launch_configs = get_launch_configs(input_df)
    if args.verbose:
        print_formats_and_launch_configs(formats, launch_configs, accelerator_devices)

    print("Converting data...")
    multicolumns, df_data = get_multiindex(input_df, formats, launch_configs, accelerator_devices)
    result = convert_data_frame(
        input_df, multicolumns, df_data, begin_idx=0, end_idx=args.max_rows
    )

    print("Computing speed-ups...")
    speedup_getter = Speedup.Speedup(
        result, formats, launch_configs, legacy_counterparts, accelerator_devices
    )
    result = speedup_getter.compute_speedup()
    result.replace(to_replace=" ", value=np.nan, inplace=True)
    return {
        "df": result,
        "formats": formats,
        "launch_configs": launch_configs,
        "accelerator_devices": accelerator_devices,
    }


def fill_transposed_table(original, transposed):
    """
    Add the rows of the structurally symmetric matrices from the table for the
    original matrices to the table for the transposed matrices. The benchmark
    does not benchmark their transposition, since it has the same pattern.
    """
    if original is None:
        return transposed
    df = original["df"]
    name_column = ("Matrix name", "", "", "", "")
    symmetry_column = ("structurally symmetric", "", "", "", "")
    if symmetry_column not in df.columns or df[symmetry_column].isna().all():
        print(
            "WARNING: The logs do not tell which matrices are structurally symmetric, "
            "the table for the transposed matrices is not filled."
        )
        return transposed
    symmetric = df[df[symmetry_column] == True]
    if transposed is not None:
        symmetric = symmetric[~symmetric[name_column].isin(transposed["df"][name_column])]
    if symmetric.empty:
        return transposed
    print(
        f"Filling the table for the transposed matrices with the results for "
        f"{len(symmetric.index)} structurally symmetric matrices."
    )
    if transposed is None:
        return {**original, "df": symmetric.reset_index(drop=True)}
    filled = pd.concat(
        [transposed["df"], symmetric.reindex(columns=transposed["df"].columns)], ignore_index=True
    )
    return {**transposed, "df": filled}


def build_tables(args):
    """
    Parse the input files and build one table for the original and one for the
    transposed matrices (None if there are no results for them). Returns the
    tables and the results of their integrity checks.
    """
    matrix_info = load_matrix_info(args.matrix_info)
    print(f"Parsing input files: {args.input}")
    input_df = parse_input_files(args.input, args.matrices_report, matrix_info)
    # before resolve_duplicates(), so that a wrong result does not replace a correct one
    input_df, bounds_tested = remove_wrong_results(
        input_df, matrix_info, args.wrong_results_report, args.keep_wrong_results
    )
    input_df = resolve_duplicates(input_df, args.duplicates)
    if args.list_matrices:
        write_matrices_list(args.list_matrices, input_df)
    tables = {}
    checks = []
    # the table stores the bandwidth in other units than the logs, see convert_data_frame()
    bandwidth_factor = 1 / 1024 if bw_units == "TB/s" else 1.0
    for name, transposed in [("original", False), ("transposed", True)]:
        records = input_df[input_df["transposed"] == transposed]
        if records.empty:
            print(f"No results for the {name} matrices.")
            tables[name] = None
            continue
        # the variant without the test of the padding elements has its own launch configs in the table
        wide_records = with_wide_launch_configs(records)
        print(f"Building the table for the {name} matrices...")
        tables[name] = build_table(wide_records, args)
        print(f"Checking the table for the {name} matrices...")
        checks.append(TableChecks.check_table(name, tables[name], wide_records, bandwidth_factor))
        print(f"Verifying the table for the {name} matrices...")
        checks.append(
            TableVerification.verify_table(
                name, tables[name], records, bandwidth_factor, bounds_tested and not args.keep_wrong_results
            )
        )
    if args.fill_transposed:
        tables["transposed"] = fill_transposed_table(tables["original"], tables["transposed"])
    return tables, checks


def report_checks(file_name, checks):
    """
    Write the results of the integrity checks to the file, print the errors
    and the warnings and return True if there was no error
    """
    with open(file_name, "w") as file:
        file.write("\n\n".join(check.report() for check in checks) + "\n")
    for check in checks:
        print(check.summary())
    print(f"The results of the integrity checks are written to {file_name}")
    return not any(check.errors for check in checks)


def main():
    argparser = get_arg_parser()
    args = argparser.parse_args()
    tables, checks = build_tables(args)
    save_tables(args.output, tables)
    for file_name in args.export:
        export_tables(file_name, tables)
    for file_name in args.flat_export:
        export_flat_tables(file_name, tables)
    if not report_checks(args.checks_report, checks):
        print("ERROR: The integrity checks of the tables failed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
