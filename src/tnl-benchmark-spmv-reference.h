#pragma once

#include <TNL/Devices/Host.h>
#include <TNL/Devices/Cuda.h>
#include <TNL/Config/parseCommandLine.h>
#include <TNL/MPI/ScopedInitializer.h>
#include <TNL/MPI/Utils.h>
#include <TNL/Benchmarks/JsonLogging.h>

#include "spmv-reference.h"
#include "benchmark-config.h"
#include "matrix-list.h"

#ifdef HAVE_PETSC
   #include <petscmat.h>
#endif

using namespace TNL::Matrices;

#include <exception>
#include <filesystem>
#include <fstream>

using namespace TNL;
using namespace TNL::Benchmarks;

template< typename Real >
void
runSpMVBenchmarks( Benchmark& benchmark,
                   const String& inputFileName,
                   const Config::ParameterContainer& parameters,
                   bool verboseMR = false )
{
   // Start the actual benchmark in spmv.h
   try {
      TNL::Benchmarks::SpMV::benchmarkSpmv< Real >( benchmark, inputFileName, parameters, verboseMR );
   }
   catch( const std::exception& ex ) {
      std::cerr << ex.what() << std::endl;
   }
}

void
setupConfig( Config::ConfigDescription& config )
{
   Benchmark::configSetup( config );

   config.addDelimiter( "SpMV reference benchmark settings:" );
   TNL::Benchmarks::SpMV::setupCommonBenchmarkConfig( config );
   TNL::Benchmarks::SpMV::setupTransposedMatrixConfig( config );

   config.addDelimiter( "Device settings:" );
   Devices::Host::configSetup( config );
   Devices::Cuda::configSetup( config );
}

int
main( int argc, char* argv[] )
{
   // MPI must be initialized because this binary links against Hypre/Ginkgo,
   // which require it even when running on a single rank.
#ifdef HAVE_MPI
   TNL::MPI::ScopedInitializer mpi( argc, argv );
#endif

#ifdef HAVE_PETSC
   PetscInitialize( &argc, &argv, nullptr, nullptr );
#endif

   Config::ParameterContainer parameters;
   Config::ConfigDescription conf_desc;

   setupConfig( conf_desc );

   if( ! parseCommandLine( argc, argv, conf_desc, parameters ) )
      return EXIT_FAILURE;

   Devices::Host::setup( parameters );
   Devices::Cuda::setup( parameters );
#ifdef HAVE_MPI
   // Lets several ranks split one matrix's sweep between them, each bound to its own GPU.
   // Overrides whatever --cuda-device/--hip-device set (including the default) - only when
   // actually running with more than one rank, so a single-process run (the common case, which is
   // also why ScopedInitializer above is still constructed even then - Hypre/Ginkgo need it
   // regardless) keeps today's --cuda-device-driven behavior untouched.
   if( TNL::MPI::GetSize() > 1 )
      TNL::MPI::selectGPU();
#endif

   Benchmark benchmark;
   benchmark.setup( parameters, argv[ 0 ] );

   // Benchmark::setup() only wires up logging for rank 0 ("only root rank initializes loggers",
   // TNL's convention for the usual case where every rank computes the same collective result and
   // only rank 0's report matters). Here every rank benchmarks a different, equally significant
   // slice of formats, so every other rank needs its own JSONL log - appended with a rank suffix
   // so it never collides with rank 0's own --log-file. rankLogFile must outlive `benchmark`.
   std::ofstream rankLogFile;
#ifdef HAVE_MPI
   if( TNL::MPI::GetRank() > 0 ) {
      String logFileName = parameters.getParameter< String >( "log-file" );
      if( logFileName.empty() )
         logFileName = std::filesystem::path( argv[ 0 ] ).stem().string() + ".log";
      const std::string rankLogFileName =
         std::string( logFileName.getString() ) + ".rank" + std::to_string( TNL::MPI::GetRank() );
      const String& outputMode = parameters.getParameter< String >( "output-mode" );
      auto mode = std::ios::out;
      if( outputMode == "append" )
         mode |= std::ios::app;
      rankLogFile.open( rankLogFileName, mode );
      benchmark.addLogger( std::make_unique< JsonLogging >( rankLogFile, parameters.getParameter< int >( "verbose" ) ) );
   }
#endif

   auto processCurrentMatrix = [ & ]()
   {
      const String& inputFileName = parameters.getParameter< String >( "input-file" );
      const String& precision = parameters.getParameter< String >( "precision" );
      const int verboseMR = parameters.getParameter< int >( "verbose-MReader" );
      if( precision == "all" || precision == "float" )
         runSpMVBenchmarks< float >( benchmark, inputFileName, parameters, verboseMR );
      if( precision == "all" || precision == "double" )
         runSpMVBenchmarks< double >( benchmark, inputFileName, parameters, verboseMR );
   };

   const String& matrixListFile = parameters.getParameter< String >( "matrix-list" );
   if( ! matrixListFile.empty() ) {
      const std::string basePath = parameters.getParameter< String >( "matrix-list-base-path" ).getString();
      const std::string progressDir = parameters.getParameter< String >( "progress-dir" ).getString();
      // qualified, SpMV alone is ambiguous with the SpMV class of LightSpMV in the CUDA build
      TNL::Benchmarks::SpMV::runOverMatrixList(
         parameters, matrixListFile.getString(), basePath, progressDir, processCurrentMatrix );
   }
   else {
      if( parameters.getParameter< String >( "input-file" ).empty() ) {
         std::cerr << "ERROR: Input file name is required (or pass --matrix-list)." << std::endl;
         return EXIT_FAILURE;
      }
      processCurrentMatrix();
   }

   // Confirm that the benchmark has finished
   std::cout << "\n==> BENCHMARK FINISHED" << std::endl;
   return EXIT_SUCCESS;
}
