"""
Reading of the logs of the SpMV benchmarks (JSONL, one record per line) and of
the matrix info written by tnl-benchmark-spmv-matrix-info into one DataFrame of
records, shared by tnl-spmv-benchmark-parse-logs.py and
tnl-spmv-benchmark-flat-table.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from MatrixStatColumns import MATRIX_STAT_COLUMNS

# Symmetry of the matrix as written by the benchmark ("true"/"false"), older logs do not have it.
symmetry_columns = ["symmetric", "structurally symmetric"]


def read_log(file_name):
    """
    Read a JSONL log file (one record per line) to a DataFrame
    """
    print(f"Parsing input file {file_name}")
    with open(file_name) as file:
        df = pd.read_json(file, orient="records", lines=True)
    # convert "N/A" in the speedup column to nan
    if "speedup" in df.columns:
        df["speedup"] = pd.to_numeric(df["speedup"], errors="coerce")
    return df


# The current TNL benchmark logger writes "time_median"/"time_stddev", older
# builds (e.g. of tnl-benchmark-spmv-reference) wrote "time median"/"time
# stddev" - normalize to the latter, which is what the rest of the scripts use.
time_column_aliases = {
    "time median": "time_median",
    "time stddev": "time_stddev",
}


def normalize_time_columns(df):
    """
    Fill the "time median"/"time stddev" columns from their new-style aliases,
    so that logs from both old and new TNL builds can be mixed.
    """
    for column, alias in time_column_aliases.items():
        if alias not in df.columns:
            continue
        if column in df.columns:
            df[column] = df[column].fillna(df[alias])
        else:
            df[column] = df[alias]
        df.drop(columns=[alias], inplace=True)
    return df


def normalize_transposed_column(df):
    """
    Convert the "transposed" column to bool. Logs from older builds have no
    "transposed" column, their results are taken as non-transposed.
    """
    if "transposed" not in df.columns:
        df["transposed"] = False
    else:
        df["transposed"] = df["transposed"].astype(str).str.lower() == "true"
    return df


def normalize_padding_test_column(df):
    """
    Fill the "padding test" column ("yes"/"no": SpMV with or without the test
    of the padding elements, see the option --padding-free-flag of the
    benchmark). The records of the TNL formats written before the column was
    added were all measured with the test, the logs should be updated by
    scripts/Python/add-padding-test-column.py. The reference libraries have
    "N/A". Records without the value get "N/A" too.
    """
    if "padding test" not in df.columns:
        df["padding test"] = "N/A"
    else:
        df["padding test"] = df["padding test"].fillna("N/A").replace("", "N/A")
    return df


def matrix_name(path):
    """
    Return the name of the matrix as run-tnl-benchmark-spmv writes it, i.e. the
    path relative to the matrix collection, e.g.
    suitesparse/ACUSIM/Pres_Poisson.mtx. Older logs contain the complete path
    of the file, which differs between machines.
    """
    if "mtx_matrices/" in path:
        return path.split("mtx_matrices/", 1)[1]
    return path.removeprefix("./")


# Structural columns written once per matrix by tnl-benchmark-spmv-matrix-info (see
# include/matrix-info.h), instead of being repeated on every record of every
# SpMV benchmark binary.
matrix_info_columns = ["rows", "columns", "nonzeros"] + symmetry_columns + MATRIX_STAT_COLUMNS


def load_matrix_info(path):
    """
    Load the structural matrix info (dimensions, symmetry, MatrixStatistics)
    written by tnl-benchmark-spmv-matrix-info, indexed by (matrix name, transposed). Returns
    an empty DataFrame when `path` does not exist, so combine_with_matrix_info()
    falls back to whatever the benchmark logs themselves carry - logs written
    before tnl-benchmark-spmv-matrix-info existed, or runs where it was not used.
    """
    if not path or not Path(path).is_file():
        print(f"No matrix info file at {path!r}, using the structural columns from the benchmark logs instead.")
        return pd.DataFrame()
    print(f"Loading matrix info from {path}")
    df = read_log(path)
    df = normalize_transposed_column(df)
    df["matrix name"] = df["matrix name"].map(matrix_name)
    df = df.set_index(["matrix name", "transposed"])
    # keep the last record of a (matrix, orientation) pair appearing more than
    # once, e.g. because tnl-benchmark-spmv-matrix-info was re-run with --continue
    return df[~df.index.duplicated(keep="last")]


def combine_with_matrix_info(df, matrix_info):
    """
    Overlay the structural columns (see matrix_info_columns) from `matrix_info`
    (see load_matrix_info()) onto `df`, matched by each row's own ("matrix
    name", "transposed") pair. Falls back to whatever `df` already carries for
    a (matrix, orientation) missing from matrix_info, so logs written before
    tnl-benchmark-spmv-matrix-info existed keep working unchanged.
    """
    if matrix_info.empty:
        return df
    keys = pd.MultiIndex.from_arrays([df["matrix name"], df["transposed"]])
    aligned = matrix_info.reindex(keys)
    aligned.index = df.index
    df = df.copy()
    for column in matrix_info_columns:
        if column not in aligned.columns:
            continue
        if column in df.columns:
            df[column] = aligned[column].combine_first(df[column])
        else:
            df[column] = aligned[column]
    return df


def csr_bytes(rows, nonzeros, precision):
    """
    Estimate the memory needed by the CSR format with 32-bit indexes.
    """
    real_bytes = 4 if precision == "float" else 8
    return nonzeros * (real_bytes + 4) + (rows + 1) * 4


def get_matrices_properties(input_df):
    """
    Return a dataframe indexed by the matrix name with the number of rows,
    columns and nonzeros and the estimated memory of the CSR format, taken from
    the records for the original matrices (or the transposed ones, if there are
    no others).
    """
    df = input_df.sort_values("transposed", kind="stable")
    df = df.groupby("matrix name", sort=True).first()
    properties = pd.DataFrame(index=df.index)
    for column in ["rows", "columns", "nonzeros"]:
        # missing only if both the logs and --matrix-info lack it, e.g. trimmed
        # logs parsed without having run tnl-benchmark-spmv-matrix-info first
        values = df[column] if column in df.columns else pd.Series(np.nan, index=df.index)
        properties[column] = pd.to_numeric(values, errors="coerce").astype("Int64")
    # the dimensions of the transposed matrix are swapped
    swap = df["transposed"]
    properties.loc[swap, ["rows", "columns"]] = properties.loc[swap, ["columns", "rows"]].values
    precision = df["precision"] if "precision" in df.columns else pd.Series("double", index=df.index)
    properties["CSR MB"] = [
        csr_bytes(int(r), int(n), p) / 1e6 if pd.notna(r) and pd.notna(n) else float("nan")
        for r, n, p in zip(properties["rows"], properties["nonzeros"], precision)
    ]
    return properties


def write_matrices_report(file_name, matrices_in_files, properties):
    """
    Write the number of matrices in each input file and the matrices missing in
    it from the union of the matrices in all files, or present in it but not in
    all the files, with their dimensions, nonzeros and the estimated memory of
    the CSR format. The summary is printed also to the standard output.
    """
    all_matrices = set.union(*matrices_in_files.values())
    common_matrices = set.intersection(*matrices_in_files.values())
    summary = [f"Matrices in the input files: {len(all_matrices)} in total, {len(common_matrices)} in all files"]
    for file, matrices in matrices_in_files.items():
        summary.append(
            f"   {file}: {len(matrices)} matrices, {len(all_matrices - matrices)} missing, "
            f"{len(matrices - common_matrices)} not in all files"
        )
    print("\n".join(summary))

    def matrix_line(prefix, matrix):
        rows, columns, nonzeros, mb = (properties.at[matrix, c] for c in ["rows", "columns", "nonzeros", "CSR MB"])
        dimensions = f"{rows} x {columns}"
        return f"   {prefix:7} {matrix:60} {dimensions:>21} {nonzeros:>12} nonzeros {mb:12.1f} MB in CSR"

    with open(file_name, "w") as file:
        file.write("\n".join(summary) + "\n")
        for file_name_in, matrices in matrices_in_files.items():
            missing = sorted(all_matrices - matrices)
            extra = sorted(matrices - common_matrices)
            if not missing and not extra:
                continue
            file.write(f"\n{file_name_in}:\n")
            for matrix in missing:
                file.write(matrix_line("missing", matrix) + "\n")
            for matrix in extra:
                file.write(matrix_line("extra", matrix) + "\n")
    print(f"The matrices missing in the input files are listed in {file_name}")


def write_matrices_list(file_name, input_df):
    """
    Write the names of all processed matrices (one per line) to a text file
    """
    names = sorted(input_df["matrix name"].unique())
    with open(file_name, "w") as file:
        for name in names:
            file.write(f"{name}\n")
    print(f"List of {len(names)} processed matrices written to {file_name}")


def parse_input_files(file_list, matrices_report=None, matrix_info=None):
    """
    Parse input files and return a single dataframe
    """
    input_df = pd.DataFrame()
    matrices_in_files = {}
    for file in file_list:
        df = read_log(file)
        if df.empty or "matrix name" not in df.columns:
            # e.g. the log of an MPI rank which did not run any benchmark
            print(f"WARNING: The input file {file} has no records, it is skipped.")
            continue
        df = normalize_time_columns(df)
        df = normalize_transposed_column(df)
        df = normalize_padding_test_column(df)
        df["matrix name"] = df["matrix name"].map(matrix_name)
        matrices_in_files[file] = set(df["matrix name"])
        input_df = pd.concat([input_df, df])
    if matrix_info is not None:
        input_df = combine_with_matrix_info(input_df, matrix_info)
    if "nonzeros" not in input_df.columns:
        # the logs no longer carry matrix dimensions/statistics themselves (see
        # include/matrix-info.h), so without --matrix-info there is no source for
        # them at all - fail here with a clear message instead of further down,
        # in e.g. TableChecks.py or PosterHeatmapGraphs.py
        raise ValueError(
            "No 'nonzeros' column found in the input files, and no (usable) --matrix-info file "
            "was given either. Run tnl-benchmark-spmv-matrix-info on the same matrices first, or "
            "pass --matrix-info pointing at its output."
        )
    if matrices_report and len(matrices_in_files) > 1:
        write_matrices_report(matrices_report, matrices_in_files, get_matrices_properties(input_df))
    if "time median" not in input_df.columns:
        raise ValueError("No 'time median' (or 'time_median') column found in the input files.")
    # the index must be unique for resolve_duplicates()
    input_df.reset_index(drop=True, inplace=True)
    check_cpu_builds(input_df)
    transposed_count = input_df["transposed"].sum()
    print(
        f"Parsed {len(input_df.index)} records: {len(input_df.index) - transposed_count} for the "
        f"original matrices, {transposed_count} for the transposed matrices"
    )
    return input_df


def check_cpu_builds(input_df):
    """
    Warn if the CPU results come from several builds of the benchmark (the
    "build" metadata column written by newer builds), since the GPU builds
    usually run on a different machine than the host build and so their CPU
    results are not comparable.
    """
    if "build" not in input_df.columns:
        return
    cpu_builds = sorted(input_df.loc[input_df["performer"] == "CPU", "build"].dropna().unique())
    if len(cpu_builds) > 1:
        print(
            f"WARNING: The CPU results come from several builds of the benchmark {cpu_builds}, "
            "they were probably measured on different machines."
        )


# Records with the same values in these columns are results of the same benchmark.
duplicate_key = ["matrix name", "transposed", "format", "performer", "launch cfg.", "padding test"]


def resolve_duplicates(input_df, policy):
    """
    Keep only one record of each benchmark (see duplicate_key) which appears
    more than once in the input files. This happens mainly for the CPU, since
    the CUDA and HIP builds of the benchmark compute the CSR format (and the
    Binary and Symmetric formats) on the CPU too - older builds always, newer
    ones only with --with-cpu-tests. The policy is one of
      - "first"/"last": the first/last record in the order of the input files,
      - "min"/"max": the record with the smaller/larger median time.
    The order of the remaining records is preserved.
    """
    if "precision" in input_df.columns and input_df["precision"].nunique() > 1:
        print(
            f"WARNING: The input files contain results for several precisions "
            f"{sorted(input_df['precision'].dropna().unique())}, they are treated as duplicates."
        )
    duplicated = input_df.duplicated(subset=duplicate_key, keep=False)
    if not duplicated.any():
        return input_df

    groups = input_df[duplicated].groupby(["performer", "format"]).size()
    print(f"Found {duplicated.sum()} records of benchmarks appearing more than once, keeping the {policy} one:")
    for (performer, format), count in groups.items():
        print(f"   {performer} {format}: {count} records")

    if policy in ["first", "last"]:
        return input_df.drop_duplicates(subset=duplicate_key, keep=policy)
    time = pd.to_numeric(input_df["time median"], errors="coerce")
    order = time.sort_values(ascending=(policy == "min"), na_position="last", kind="stable").index
    return input_df.loc[order].drop_duplicates(subset=duplicate_key, keep="first").sort_index()
