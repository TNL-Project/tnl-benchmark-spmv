# tnl-benchmark-spmv

Benchmarks for the sparse matrix–vector multiplication (SpMV) with matrix
formats in [TNL](https://gitlab.com/tnl-project/tnl), compared with the
vendor and third-party libraries (cuSPARSE, hipSPARSE, Hypre, Ginkgo,
LightSpMV).

## Building

1. Install [Git](https://git-scm.com/) and clone the repository:

       git clone <this_repo_url>

2. Install the necessary tools and dependencies:

    - [CMake](https://cmake.org/) build system (version 3.28 or newer)
    - a C++17 host compiler (e.g. [GCC](https://gcc.gnu.org/) or
      [Clang](https://clang.llvm.org/))
    - for GPU benchmarks: the [CUDA](https://docs.nvidia.com/cuda/index.html)
      toolkit or [ROCm](https://rocm.docs.amd.com/) with hipSPARSE
    - optionally MPI with [Hypre](https://github.com/hypre-space/hypre)
      and/or [Ginkgo](https://ginkgo-project.github.io/) for the reference
      benchmarks

   TNL itself is downloaded by CMake during the configuration (branch
   `main`).

3. Configure the build in the root path of the Git repository:

       cmake -B build -S . -DCMAKE_BUILD_TYPE=Release <additional_options...>

   Useful options:

   - `-DCMAKE_CUDA_ARCHITECTURES=<arch>` – build for a CUDA architecture
     other than "native"
   - `-DTNL_USE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=<arch>` – build for HIP
     (e.g. `gfx90a`, `gfx1100`). CUDA takes precedence when both are
     available, so CUDA and HIP need separate build directories.
   - `-DTNL_ENABLE_NATIVE=ON` or `-DTNL_CPU_ARCH=<arch>` – optimize the host
     code for the native or the given CPU architecture
   - `-DHYPRE_ROOT=<path>`, `-DGinkgo_DIR=<path>` – locations of Hypre and
     Ginkgo. Hypre is used only by the binary matching the backend Hypre
     was built for (CPU, CUDA or HIP).
   - `-DFETCHCONTENT_SOURCE_DIR_TNL=<path>` – use a local TNL source tree
     instead of downloading it

   The presets in [CMakePresets.json](./CMakePresets.json) (`cluster`,
   `local-native`) can be used instead, e.g. `cmake --preset cluster`.

4. Build the targets:

       cmake --build build

   The executables are placed in `build/bin`.

## Benchmark binaries

| binary | what it benchmarks |
|---|---|
| `tnl-benchmark-spmv` | TNL formats on the CPU |
| `tnl-benchmark-spmv-cuda`, `tnl-benchmark-spmv-hip` | TNL formats on a CUDA or HIP GPU |
| `tnl-benchmark-spmv-reference` | Hypre and Ginkgo on the CPU |
| `tnl-benchmark-spmv-reference-cuda` | cuSPARSE (CSR and SlicedEll), LightSpMV, Hypre and Ginkgo on a CUDA GPU |
| `tnl-benchmark-spmv-reference-hip` | hipSPARSE, rocSPARSE (all CSR SpMV algorithms and Sliced ELL), Hypre and Ginkgo on a HIP GPU |
| `tnl-benchmark-spmv-legacy`, `tnl-benchmark-spmv-legacy-cuda` | the legacy (pre-segments) TNL formats |

The TNL formats are CSR (with all kernels), Ellpack, SlicedEllpack
(row- and column-major, slice sizes 2–32), ChunkedEllpack and BiEllpack,
each also in variants with sorted segments, Binary (matrix values ignored)
and Symmetric (only for symmetric matrices).

On the GPUs, Ginkgo is benchmarked with its `Csr` matrix and all its SpMV
strategies (the automatic one as the launch configuration `Default`,
`Classical`, `Load balance` and `Merge path`; the strategy calling the vendor
library is logged as the format `Ginkgo Sparselib`) and with its `Ell`,
`Sellp` (slice sizes 64 and 32), `Hybrid` and `Coo` matrices, logged as the
formats `Ginkgo Ell`, `Ginkgo Sellp`, `Ginkgo Hybrid` and `Ginkgo Coo`.
Hypre has only the CSR format, benchmarked with its default SpMV (`Default`),
which calls the vendor library if Hypre is built with it, and with its own
kernel (`Internal`).

Every binary benchmarks one matrix per run, the original and by default
also the transposed one (except the legacy benchmarks). The transposition
is skipped for structurally symmetric matrices, i.e. matrices declared as
symmetric in the MTX file or with a symmetric pattern of the nonzero
elements, since it has the same pattern. Each result is one JSON line
appended to the log file, so the logs of many runs (and binaries) can be
concatenated. The metadata of each record include the matrix name and
statistics, whether the matrix is `symmetric` (declared in the MTX file)
and `structurally symmetric`, the format, the device (`performer`), the
launch configuration, the `build` (`host`, `cuda` or `hip`), the time, the
bandwidth and the difference from the result of CSR on the CPU
(`CSR Diff.Max`, `CSR Diff.L2`).

`CSR Diff.Max` and `CSR Diff.L2` are the maximum norm and the 2-norm of
the difference of the result y = A x, with x = (1, …, 1), from the result
of CSR on the CPU computed in the same precision. The 2-norm is scaled by
the maximum, so it does not overflow even for very large values.
`tnl-benchmark-spmv-matrix-info` writes the statistics of each matrix and
orientation together with the bounds of the rounding error for double and
float (`rounding error bound max double`, `rounding error bound L2 double`,
`rounding error bound max float`, `rounding error bound L2 float`): the
maximum and the 2-norm of b_i = γ(n_i) Σ_j |a_ij|, where n_i is the number
of nonzero elements of row i, γ(n) = n u / (1 − n u) and u is the unit
roundoff (2^-53 for double, 2^-24 for float). Each row of y computed with
any order of the summation differs from the exact value by at most b_i
(Higham, Accuracy and Stability of Numerical Algorithms, Section 3.1), so
two correct results differ by at most twice the bounds. A result with
`CSR Diff.Max` or `CSR Diff.L2` larger than twice the bound in the same
precision is wrong (except the Binary formats, which ignore the matrix
values). The bounds are infinite when n_i u ≥ 1 for some row.
[scripts/run-tnl-benchmark-spmv-matrix-info](./scripts/run-tnl-benchmark-spmv-matrix-info)
runs it on all matrices in a directory, see `--help`.

The CPU runs are labeled with the real number of threads (`1 thread`,
`N threads`). CSR on the CPU is always benchmarked with 1, 2, 4, … threads
up to the maximal number, since it is the reference for the speed-ups.
The GPU builds have no OpenMP and usually run on a different machine, so
they skip the CPU by default.

Basic command line options (see `--help` for all of them):

| option | meaning |
|---|---|
| `--input-file <file.mtx>` | the matrix in the Matrix Market format (required) |
| `--matrix-name <name>` | matrix name written to the log (default: the input file name) |
| `--log-file <file>`, `--output-mode append\|overwrite` | the log file and whether to append to it |
| `--precision float\|double\|all` | precision of the computation (default: `double`) |
| `--with-transposed-matrix true\|false\|only` | benchmark also / not / only the transposed matrix (never for structurally symmetric matrices) |
| `--with-symmetric-matrices`, `--with-sorted-segments`, `--with-sigma-256-sorted-segments`, `--with-ellpack-formats` | enable or disable groups of formats |
| `--with-cpu-tests` | benchmark the CPU (default: yes in the host build, no in the GPU builds) |
| `--with-all-cpu-tests` | on the CPU, benchmark all formats, not only CSR, Binary and Symmetric |
| `--cpu-threads-sweep` | benchmark also the other formats than CSR on the CPU with 1, 2, 4, … threads |
| `--openmp-enabled`, `--openmp-max-threads` | OpenMP settings for the CPU |
| `--loops`, `--max-time`, `--warmup-loops`, `--warmup-max-time`, `--reuse-long-warmup` | maximal number of repetitions and warm-up iterations of every measurement and their time limits, see the [common benchmark options of TNL](https://gitlab.com/tnl-project/tnl/-/blob/main/src/Benchmarks/README.md#number-of-iterations) |

For example:

    build/bin/tnl-benchmark-spmv-cuda --input-file matrix.mtx --log-file spmv.log --output-mode append

## Getting the matrices

[scripts/Python/get-matrices.py](./scripts/Python/get-matrices.py)
downloads matrices from the
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/):

    ./scripts/Python/get-matrices.py --max-gpu-memory 16G --output-dir ./mtx_matrices

It downloads the collection's metadata (`ssstats.csv`, cached in the
output directory) and selects the real matrices whose CSR representation
plus the vectors fit into the given GPU memory and whose dimensions fit
into the index type. The selection is written to `selected-matrices.tsv`.
Each selected matrix is then downloaded and extracted to
`<output-dir>/suitesparse/<group>/<name>.mtx`, including the additional
matrices of the archive but without the right-hand sides (`*_b.mtx`).
With `--main-matrix-only`, only the main matrix `<name>.mtx` is extracted.
Interrupted downloads are resumed and already extracted matrices are
skipped, so the script can simply be run again.

Further options: `--scalar-bytes 4|8` and `--index-bytes 4|8` for the
memory estimate, `--include-complex`, `--keep-archives`,
`--no-extract-matrices`, `--refresh-metadata` and `--dry-run` (only select
the matrices and write the manifest).

## Running the benchmarks on many matrices

[scripts/run-tnl-benchmark-spmv](./scripts/run-tnl-benchmark-spmv) runs
one benchmark binary on all `*.mtx` files found recursively in a directory:

    ./scripts/run-tnl-benchmark-spmv --benchmark build/bin/tnl-benchmark-spmv-cuda \
        --input-dir ./mtx_matrices --log-file log-files/sparse-matrix-benchmark-cuda.log

The list of the remaining matrices is kept in the file `input-files` in the
current directory, so an interrupted run can be resumed with
`--continue yes` (otherwise the log file is deleted first). A crash of the
benchmark on one matrix is recorded in `segfaults.log` and the run goes on
with the next matrix. The matrix name written to the log is derived from
the path relative to the input directory, so that logs from different
machines can be merged. Other options limit the size (`--size-limit`, in
bytes) and the number (`--count-limit`) of the matrices, set OpenMP
(`--openmp-enabled`, `--openmp-max-threads`, default: the number of
physical cores) or run the benchmark via `mpirun` (`--mpi-enabled`,
`--mpi-processes`), see `--help`. With more than one MPI process, each
rank splits the sweep of formats by itself (e.g. to use multiple GPUs on
one node) and writes to its own log file, `<log-file>.rank<N>` for rank
`N` > 0; pass all of them to `tnl-spmv-benchmark-parse-logs.py`.

[scripts/run-all-benchmarks](./scripts/run-all-benchmarks) is an example
which runs `run-tnl-benchmark-spmv` for several binaries one after another,
each with its own log file in `./log-files`. Edit the paths and limits at
its beginning as appropriate.

## Processing the results

The results are processed by the Python scripts in
[scripts/Python](./scripts/Python). They need pandas, NumPy, Matplotlib,
openpyxl (for the Excel export), pyarrow (for the Parquet export) and the
`TNL` Python package (`src/Python` in the TNL repository, installed
together with TNL). The main step is the first one, which builds the
complete table with the speed-ups. Further analyses are meant to be done
by scripts working on this table, preferably on its flat form (see
`--flat-export` below).

1. [tnl-spmv-benchmark-parse-logs.py](./scripts/Python/tnl-spmv-benchmark-parse-logs.py)
   parses the log files and builds one table for the original and one for
   the transposed matrices, with one row per matrix and one column per
   format, device, launch configuration and metric. It also computes the
   speed-ups (compared to the best result of the vendor library, Hypre
   and Ginkgo on the same device over all their formats and algorithms,
   CSR on the CPU with one thread and with the best number of threads, the
   non-Binary/non-Symmetric/non-sorted variants and the legacy formats) and
   the parallel efficiency of the multi-threaded CPU runs. The number of
   threads of the best CSR on the CPU of each matrix is stored too. The
   exact definitions of all speed-ups are
   given by `RATIOS` in
   [TableVerification.py](./scripts/Python/TableVerification.py).
   Both tables are stored in a binary file, which takes most of the
   processing time:

       ./tnl-spmv-benchmark-parse-logs.py -i log-files/*.log -o spmv-benchmark-table.pkl --export spmv-table.xlsx

   - `--export <file.html|file.xlsx>` – export the complete tables also to
     HTML or Excel (one sheet per table)
   - `--flat-export <file.parquet|file.csv>` – export both tables also in
     the flat (long) form to one Parquet or CSV file, see below
   - `--duplicates first|last|min|max` – which record to keep when the same
     benchmark appears more than once in the input (default: `first`). The
     CPU results should come from one machine only, the script warns if
     they come from several builds.
   - `--fill-transposed` – fill the table for the transposed matrices with
     the results for the original ones for the structurally symmetric
     matrices, whose transposition is not benchmarked
   - `--max-rows <n>` – process only the first `n` matrices
   - `--list-matrices [file]` – write the names of all processed matrices,
     one per line (default file: `processed-matrices.txt`)
   - `--wrong-results-report <file>` – the report of the wrong results (see
     below, default: `spmv-benchmark-wrong-results.txt`)
   - `--keep-wrong-results` – keep the wrong results in the tables, only
     report them

   The wrong results are removed from the logs before the tables are built
   (see [WrongResults.py](./scripts/Python/WrongResults.py)): a result is
   wrong if its `CSR Diff.Max` or `CSR Diff.L2` exceeds twice the bound of
   the rounding error of its matrix in its precision, taken from the file
   given by `--matrix-info` (the columns `rounding error bound max <precision>`
   and `rounding error bound L2 <precision>`, see above), or if the
   difference is not a finite number. The Binary formats are not tested,
   they compute with the values 1. The numbers of the wrong results by the
   format, device and launch configuration and the list of all of them with
   the differences and the bounds are written to the report. If the matrix
   info has no bounds (written by an older `tnl-benchmark-spmv-matrix-info`),
   the results are not tested.

   The logs of the benchmark run with `--padding-free-flag both` (or merged
   from such runs) contain each TNL format in two variants, with and without
   the test of the padding elements (the column `padding test` of the logs,
   `yes` or `no`, see [PaddingTest.py](./scripts/Python/PaddingTest.py)). In
   the complete table, the variant without the test has its own columns,
   whose launch configuration has the suffix ` [no padding test]`, e.g.
   `1 TPS [no padding test]`, so the tables of logs without it keep their
   columns. Its speed-up `speed-up vs padding test` is the time of the
   variant with the test divided by its time. Its other speed-ups compare it
   with the same format in the same variant (one thread on the CPU, the
   non-Binary/non-Symmetric/non-sorted formats) and with the other formats
   and libraries in the variant with the test. The best results (e.g. of
   cuSPARSE or of CSR on the CPU, also in the analysis tables) are taken
   over the variant with the test only, so the variant without it does not
   change any other value.

   The tables are checked for integrity (see
   [TableChecks.py](./scripts/Python/TableChecks.py)): the numbers and the
   sums of the times and the bandwidths in the rows and in the columns of
   the table must agree with the logs, the properties of the matrices too,
   and each speed-up must be a ratio of two times in the table. The report
   tells also what each speed-up is computed against and warns about
   suspicious records in the logs (mixed precisions, a bandwidth which does
   not agree with the time, matrices with only a few results).

   The tables are also verified (see
   [TableVerification.py](./scripts/Python/TableVerification.py)): all
   values are computed once more, independently of the code building the
   table, directly from the records of the logs. Each record must be in
   the table exactly once with the same values, and each speed-up and
   parallel efficiency must agree with its definition in `RATIOS`, with no
   speed-up missing or undefined. If the wrong results were not removed by
   the test with the bounds of the rounding error (no bounds in the matrix
   info or `--keep-wrong-results`), a result of the SpMV differing from the
   CSR result on the CPU by orders of magnitude more than the other
   results of the same matrix is reported as a warning.

   The results of both are written to the file given by `--checks-report`
   (default: `spmv-benchmark-checks.txt`). The script prints the errors and
   the warnings and returns a nonzero exit code if a check fails, the table
   is stored anyway.

   The parsing of the logs and the computation of the speed-ups are tested
   on small synthetic logs with the speed-ups computed by hand
   ([tests/test_parse_logs.py](./scripts/Python/tests/test_parse_logs.py),
   [tests/test_padding_test.py](./scripts/Python/tests/test_padding_test.py)
   for the variants with and without the test of the padding elements),
   which needs pytest:

       python3 -m pytest scripts/Python/tests

   The flat table has one row per matrix, orientation, format, device,
   launch configuration and variant with or without the test of the padding
   elements for which there is a result or a failed benchmark, with the columns

   - `matrix name`, `transposed`, `format`, `device` (`CPU`, `CUDA`, `HIP`),
     `launch config` (without the suffix ` [no padding test]`),
     `no padding test` (`True` for the variant without the test),
   - the metrics: `time median` (in seconds), `bandwidth` (in TB/s),
     `diff.max` (the difference from the CSR result on the CPU), the
     speed-ups `speed-up vs <reference>` (e.g. `speed-up vs cusparse`,
     `speed-up vs CSR CPU`, `speed-up vs best CSR CPU`,
     `speed-up vs non-binary`, `speed-up vs padding test`) and, for the multi-threaded CPU runs,
     `speed-up` and `eff.` compared to one thread,
   - the properties of the matrix (`rows`, `columns`, `nonzeros`,
     `symmetric`, `structurally symmetric` and the statistics written by
     `tnl-benchmark-spmv-matrix-info`) and `best CSR CPU threads`, the
     number of threads of the best time of CSR on the CPU, repeated on all
     rows of the matrix,
   - `error`: the message of a failed benchmark (e.g. an overflow of the
     indexes or a matrix which does not fit into the memory), whose row has
     no values, empty for the other rows; the failed benchmarks without the
     format, the device or the launch configuration are left out.

   It can be loaded by `pandas.read_parquet("spmv-table.parquet")`.

   The flat table alone can be built also by the simpler
   [tnl-spmv-benchmark-flat-table.py](./scripts/Python/tnl-spmv-benchmark-flat-table.py),
   which computes the speed-ups directly from the records of the logs by
   their definitions in
   [SpeedupRatios.py](./scripts/Python/SpeedupRatios.py), without the
   complete table:

       ./tnl-spmv-benchmark-flat-table.py -i log-files/*.log -o spmv-table.parquet

   It takes the options `--matrix-info`, `--duplicates`,
   `--fill-transposed`, `--matrices-report`, `--list-matrices`,
   `--wrong-results-report` and `--keep-wrong-results` of the script above. Its table is the same as the one written by
   `--flat-export` (see
   [tests/test_flat_table.py](./scripts/Python/tests/test_flat_table.py)),
   except that the columns without any value, e.g. the speed-ups compared
   to the legacy formats which are not in the logs, are left out.

   The scripts below read the flat table (`.parquet` or `.csv`) instead
   of the stored complete table too: they build the complete table from
   it by [FlatTable.py](./scripts/Python/FlatTable.py), with the same
   rows, columns and values (see
   [tests/test_complete_table.py](./scripts/Python/tests/test_complete_table.py)).
   The flat tables written before the column `error` was added have no rows
   of the failed benchmarks, so the complete table built from them lacks
   the launch configurations of the benchmarks which failed on all
   matrices; they have no values in the complete table either.

2. [tnl-spmv-benchmark-analysis-tables.py](./scripts/Python/tnl-spmv-benchmark-analysis-tables.py)
   loads the stored table and writes the tables analyzing the results (see
   [AnalysisTables.py](./scripts/Python/AnalysisTables.py)), each as HTML,
   LaTeX (a `tabular` to `\input` and a standalone document) and CSV, for
   the original and the transposed matrices, to `Tables/` in the output
   directory (default: `spmv-benchmark-report`): the percentage of matrices
   on which TNL CSR, TNL ELLPACK, the vendor library, Ginkgo and hypre are
   the fastest on each GPU, by the number of nonzeros (`winners-by-size`),
   and the same for the wins by at least 10 % over the second best
   implementation (`winners-by-size-margin-10`):

       ./tnl-spmv-benchmark-analysis-tables.py -i spmv-benchmark-table.pkl -o spmv-benchmark-report
       ./tnl-spmv-benchmark-analysis-tables.py -i spmv-table.parquet -o spmv-benchmark-report

3. [poster-sc2026/tnl-spmv-benchmark-poster-graphs.py](./scripts/Python/poster-sc2026/tnl-spmv-benchmark-poster-graphs.py)
   draws the charts of the poster at SC2026 to the output directory
   (default: `spmv-benchmark-poster`). The scripts in
   [poster-sc2026](./scripts/Python/poster-sc2026) are kept as they were
   for the poster:

       ./poster-sc2026/tnl-spmv-benchmark-poster-graphs.py -i spmv-benchmark-table.pkl -o spmv-benchmark-poster
       ./poster-sc2026/tnl-spmv-benchmark-poster-graphs.py -i spmv-table.parquet -o spmv-benchmark-poster

   The charts include the performance profiles (Dolan-Moré) of TNL CSR, Hypre and Ginkgo on
     the CPU for each number of threads, the heatmap of the fastest library,
     the performance profile with the best number of threads for each
     matrix and library (per-matrix oracle) and the parallel efficiency of
     the libraries for all matrices and for groups of matrices by the
     number of nonzeros, in
     `CPU-libraries/`, and the performance profiles of TNL, cuSPARSE or
     hipSPARSE, Ginkgo and Hypre on the GPUs for the best CSR and for the
     best benchmarked format of each library, in `GPU-libraries/`. The
     comparisons of TNL with the other libraries on the GPUs (the profiles
     and the charts `Poster/speedup-*-vs-<library>-*` with their heatmaps) are drawn for both
     the original and the transposed matrices (files with `-transposed`).
     Each bar chart in `Poster/` comes with two heatmaps of the matrices
     where one side is faster by more than given margins, with the
     percentages (`-margins`) and the numbers of matrices
     (`-margins-counts`), in `GPU-heatmaps/`. The same heatmaps are drawn
     there for the Binary, Symmetric, Sorted and Sigma-256-Sorted variants
     of the CSR and Ellpack formats (`speedup-<variant>-csr-vs-*` and
     `speedup-<variant>-ellpack-vs-*`), with the change w.r.t. the base
     format on the same matrices in parentheses.

   - `--with-cpu-threads <all|list>` – the numbers of threads compared in
     the graphs in `CPU-libraries/`, e.g. `1,4,16,32` (default: `all`)
   - `--transposed` – process the table for the transposed matrices
