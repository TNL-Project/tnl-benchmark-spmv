#pragma once

#include <TNL/Config/ConfigDescription.h>

#include "CpuBenchmarking.h"
#include "MatrixTransposition.h"
#include "matrix-list.h"

namespace TNL::Benchmarks::SpMV {

// Config entries shared by the SpMV benchmarks (tnl-benchmark-spmv, -legacy and -reference):
// the matrix input, the progress files, the precision and the CPU tests. The entries specific
// to one benchmark, the transposed matrix (not supported by the legacy benchmark) and the
// devices are added by each benchmark itself.
inline void
setupCommonBenchmarkConfig( Config::ConfigDescription& config )
{
   setupMatrixInputConfig( config );
   config.addEntry< String >( "progress-dir",
                              "Directory for the per-matrix progress files, used to resume a matrix that was interrupted "
                              "partway through its sweep of formats/launch configs instead of redoing it from scratch.",
                              "progress" );
   config.addEntry< String >( "precision", "Precision of the arithmetics.", "double" );
   config.addEntryEnum( "float" );
   config.addEntryEnum( "double" );
   config.addEntryEnum( "all" );
   config.addEntry< bool >( "with-cpu-tests",
                            "Benchmark also the CPU. The GPU builds skip it by default, the reference result "
                            "the other formats are compared with is computed anyway.",
                            cpuTestsByDefault );
}

}  // namespace TNL::Benchmarks::SpMV
