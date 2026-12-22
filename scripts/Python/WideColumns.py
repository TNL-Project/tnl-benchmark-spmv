"""
The columns of the complete table built by tnl-spmv-benchmark-parse-logs.py:
one column per matrix property and per (format, device, launch config,
metric, reference). Used by tnl-spmv-benchmark-parse-logs.py and by
FlatTable.py, which builds the complete table from the flat one.
"""

import MultiindexCreator as mic
import Speedup
from FormatFilters import reference_libraries, reference_library_filter
from LegacyCounterparts import legacy_counterparts
from LogRecords import symmetry_columns
from MatrixStatColumns import MATRIX_STAT_COLUMNS
from PaddingTest import REFERENCE as PADDING_TEST_REFERENCE, split_wide_launch_config
from VendorLibraries import vendor_format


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


def get_multiindex(input_df, formats, launch_configs, accelerator_devices, verbose=True):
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
                    if verbose:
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
