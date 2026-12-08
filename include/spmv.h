// Implemented by: Lukas Cejka
//      Original implemented by J. Klinkovsky in Benchmarks/BLAS
//      This is an edited copy of Benchmarks/BLAS/spmv.h by: Lukas Cejka

#pragma once

#include <cstdint>

#include "SpmvBenchmarkResult.h"
#include "CpuBenchmarking.h"
#include "MatrixTransposition.h"
#include "benchmark-progress.h"
#include "padding-test.h"
#include <TNL/Benchmarks/Benchmark.h>
#include <TNL/MPI/Comm.h>

#include <TNL/Algorithms/Segments/BiEllpack.h>
#include <TNL/Algorithms/Segments/CSR.h>
#include <TNL/Algorithms/Segments/ChunkedEllpack.h>
#include <TNL/Algorithms/Segments/Ellpack.h>
#include <TNL/Algorithms/Segments/ReductionLaunchConfigurations.h>
#include <TNL/Algorithms/Segments/SlicedEllpack.h>
#include <TNL/Algorithms/sort.h>
#include <TNL/Matrices/MatrixInfo.h>
#include <TNL/Matrices/MatrixReader.h>
#include <TNL/Matrices/MatrixType.h>
#include <TNL/Matrices/SparseMatrix.h>

using namespace TNL::Matrices;

namespace TNL::Benchmarks::SpMV {

using BenchmarkType = TNL::Benchmarks::Benchmark;

/////
// Segments aliases
//
template< typename Device, typename Index, typename IndexAllocator >
using CSRSegments = Algorithms::Segments::CSR< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using AdaptiveCSRSegments = Algorithms::Segments::AdaptiveCSR< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using EllpackSegments = Algorithms::Segments::Ellpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using RowMajorSlicedEllpackSegments_SliceSize_2 =
   Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 2 >;

template< typename Device, typename Index, typename IndexAllocator >
using RowMajorSlicedEllpackSegments_SliceSize_4 =
   Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 4 >;

template< typename Device, typename Index, typename IndexAllocator >
using RowMajorSlicedEllpackSegments_SliceSize_8 =
   Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 8 >;

template< typename Device, typename Index, typename IndexAllocator >
using RowMajorSlicedEllpackSegments_SliceSize_16 =
   Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 16 >;

template< typename Device, typename Index, typename IndexAllocator >
using RowMajorSlicedEllpackSegments_SliceSize_32 =
   Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 32 >;

template< typename Device, typename Index, typename IndexAllocator >
using ColumnMajorSlicedEllpackSegments_SliceSize_2 =
   Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 2 >;

template< typename Device, typename Index, typename IndexAllocator >
using ColumnMajorSlicedEllpackSegments_SliceSize_4 =
   Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 4 >;

template< typename Device, typename Index, typename IndexAllocator >
using ColumnMajorSlicedEllpackSegments_SliceSize_8 =
   Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 8 >;

template< typename Device, typename Index, typename IndexAllocator >
using ColumnMajorSlicedEllpackSegments_SliceSize_16 =
   Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 16 >;

template< typename Device, typename Index, typename IndexAllocator >
using ColumnMajorSlicedEllpackSegments_SliceSize_32 =
   Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 32 >;

template< typename Device, typename Index, typename IndexAllocator >
using ChunkedEllpackSegments = Algorithms::Segments::ChunkedEllpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using BiEllpackSegments = Algorithms::Segments::BiEllpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedRowMajorSlicedEllpackSegments_SliceSize_2 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 2 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedRowMajorSlicedEllpackSegments_SliceSize_4 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 4 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedRowMajorSlicedEllpackSegments_SliceSize_8 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 8 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedRowMajorSlicedEllpackSegments_SliceSize_16 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 16 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedRowMajorSlicedEllpackSegments_SliceSize_32 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::RowMajorSlicedEllpack< Device, Index, IndexAllocator, 32 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedColumnMajorSlicedEllpackSegments_SliceSize_2 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 2 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedColumnMajorSlicedEllpackSegments_SliceSize_4 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 4 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedColumnMajorSlicedEllpackSegments_SliceSize_8 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 8 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedColumnMajorSlicedEllpackSegments_SliceSize_16 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 16 > >;

template< typename Device, typename Index, typename IndexAllocator >
using SortedColumnMajorSlicedEllpackSegments_SliceSize_32 =
   Algorithms::Segments::SortedSegments< Algorithms::Segments::ColumnMajorSlicedEllpack< Device, Index, IndexAllocator, 32 > >;

/////
// SigmaSparseMatrix
//
// TNL::Algorithms::Segments::SortedSegments sorts segments in blocks of `sigma` elements
// (sigma == -1 sorts all segments together). `sigma` is a runtime property (setSigma()), not
// a template parameter, and it must be set on the matrix's segments *before* setRowCapacities()
// triggers the sort. SparseMatrix::segments is protected and its operator= does not propagate
// sigma from the source object, so the only way to configure it from outside SparseMatrix is a
// subclass that sets it right after construction, before the matrix gets assigned/populated.
//
// NOTE: this is a workaround for a TNL API design gap, not our preferred design -- there is
// currently no way to configure sigma through SparseMatrix's public API at all. In particular,
// matrix.getSegments().setSigma(...) looks like it should work but silently doesn't: getSegments()
// returns a *view*, and SortedSegments::getView() constructs that view without ever passing sigma
// to it, so the view's sigma is always its own independent default (-1), completely disconnected
// from the owning segments' sigma that setSegmentsSizes() actually reads during the sort.
// Tracked upstream: https://gitlab.com/tnl-project/tnl/-/work_items/233
//
template< typename Real,
          typename Device,
          typename Index,
          typename MatrixType,
          template< typename Device_, typename Index_, typename IndexAllocator_ > class Segments,
          typename ComputeReal = std::conditional_t< std::is_same_v< Real, bool >, Index, Real >,
          typename RealAllocator = typename Allocators::Default< Device >::template Allocator< Real >,
          typename IndexAllocator = typename Allocators::Default< Device >::template Allocator< Index > >
class SigmaSparseMatrix
: public Matrices::SparseMatrix< Real, Device, Index, MatrixType, Segments, ComputeReal, RealAllocator, IndexAllocator >
{
public:
   using Base = Matrices::SparseMatrix< Real, Device, Index, MatrixType, Segments, ComputeReal, RealAllocator, IndexAllocator >;
   using Base::Base;
   using Base::operator=;

   // Only meaningful (and only compiles) when Segments is based on TNL::Algorithms::Segments::SortedSegments.
   void
   setSigma( Index sigma )
   {
      this->segments.setSigma( sigma );
   }
};

// Renames the "Sorted" prefix produced by SortedSegments::getSegmentsType() to make the sigma
// value used for a particular benchmark run visible in the log, e.g. "Sorted CSR" with sigma=256
// becomes "Sigma-256-Sorted CSR". No-op when sigma is not a positive block size (i.e. sigma == -1,
// meaning all segments were sorted together, keeps the plain "Sorted" name).
template< typename Index >
std::string
applySigmaToFormatName( std::string format, Index sigma )
{
   if( sigma <= 0 )
      return format;
   const std::string needle = "Sorted";
   const auto pos = format.find( needle );
   if( pos != std::string::npos )
      format.replace( pos, needle.size(), "Sigma-" + std::to_string( sigma ) + "-Sorted" );
   return format;
}

/////
// Main benchmarking
//
template< typename Real,
          typename Device,
          typename Index,
          typename InputMatrix,
          template< typename Device_, typename Index_, typename IndexAllocator_ > class SegmentsType,
          typename TestValue,
          typename MatrixType = TNL::Matrices::GeneralMatrix >
void
benchmarkSpMVWithDevice( BenchmarkType& benchmark,
                         BenchmarkProgress& progress,
                         const InputMatrix& inputMatrix,
                         const TNL::Containers::Vector< Real, Devices::Host, Index >& csrResultVector,
                         const String& inputFileName,
                         const Config::ParameterContainer& parameters,
                         bool verboseMR,
                         Index sigma = -1 )
{
   using DeviceMatrix = SigmaSparseMatrix< TestValue, Device, Index, MatrixType, SegmentsType, Real >;
   using DeviceVector = Containers::Vector< Real, Device, Index >;

#ifdef __CUDACC__
   const char* deviceName = "CUDA";
#elif defined( __HIP__ )
   const char* deviceName = "HIP";
#else
   const char* deviceName = "Unknown device";
#endif

   DeviceMatrix deviceMatrix;
   if constexpr( Algorithms::Segments::isSortedSegments_v< typename DeviceMatrix::SegmentsType > )
      if( sigma > 0 )
         deviceMatrix.setSigma( sigma );
   try {
      deviceMatrix = inputMatrix;
   }
   catch( const std::exception& e ) {
      benchmark.addErrorMessage( "Unable to copy the matrix on GPU: " + String( e.what() ) );
      return;
   }

   const Index nonzeros = deviceMatrix.getNonzeroElementsCount();
   const std::size_t datasetSize =
      static_cast< std::size_t >( nonzeros ) * ( 2 * sizeof( Real ) + sizeof( Index ) );  // in bytes
   benchmark.setDatasetSize( datasetSize );

   DeviceVector deviceInVector( deviceMatrix.getColumns() ), deviceOutVector( deviceMatrix.getRows() );
   const std::vector< std::string > paddingTests = getPaddingTestVariants( deviceMatrix, parameters );

   for( auto [ launch_config, tag ] : TNL::Algorithms::Segments::reductionLaunchConfigurations( deviceMatrix.getSegments() ) )
   for( const std::string& paddingTest : paddingTests ) {
      const std::string format = applySigmaToFormatName( MatrixInfo< typename DeviceMatrix::Base >::getFormat(), sigma );
      const std::string progressTag = getProgressLaunchConfig( tag, paddingTest );
      // This also skips the formats owned by other MPI processes, see BenchmarkProgress::isMine()
      if( progress.isDone( getType< Real >(), format, deviceName, progressTag ) )
         continue;
      benchmark.setMetadataElement( { "format", format } );
      benchmark.setMetadataElement( { "launch cfg.", tag } );
      benchmark.setMetadataElement( { "padding test", paddingTest } );
      setPaddingTest( deviceMatrix, paddingTest );

      auto resetDeviceVectors = [ & ]()
      {
         deviceInVector = 1.0;
         deviceOutVector = 0.0;
      };

      auto launch_config_ = launch_config;  // Just to avoid warning 'captured structured bindings are a C++20 extension'
      auto spmvDevice = [ & ]()
      {
         deviceMatrix.vectorProduct( deviceInVector, deviceOutVector, launch_config_ );
      };
      SpmvBenchmarkResult< Real, Device, Index > deviceBenchmarkResults( csrResultVector, deviceOutVector );
      benchmark.time< Device >( resetDeviceVectors, deviceName, spmvDevice, deviceBenchmarkResults );
      progress.markDone( getType< Real >(), format, deviceName, progressTag );
   }
}

template< typename Real,
          typename Index,
          typename InputMatrix,
          template< typename Device_, typename Index_, typename IndexAllocator_ > class SegmentsType,
          typename TestValue,
          typename MatrixType = TNL::Matrices::GeneralMatrix >
void
benchmarkSpMV( BenchmarkType& benchmark,
               BenchmarkProgress& progress,
               const InputMatrix& inputMatrix,
               const TNL::Containers::Vector< Real, Devices::Host, Index >& csrResultVector,
               const String& inputFileName,
               const Config::ParameterContainer& parameters,
               bool verboseMR,
               Index sigma = -1 )
{
   using TestMatrix = SigmaSparseMatrix< TestValue, TNL::Devices::Host, Index, MatrixType, SegmentsType, Real >;
   using HostVector = Containers::Vector< Real, Devices::Host, Index >;

   const bool cpuTests =
      parameters.getParameter< bool >( "with-cpu-tests" )
      && ( parameters.getParameter< bool >( "with-all-cpu-tests" ) || TestMatrix::isBinary() || TestMatrix::isSymmetric() );
   const std::string format = applySigmaToFormatName( MatrixInfo< typename TestMatrix::Base >::getFormat(), sigma );
   benchmark.setMetadataElement( { "format", format } );
   benchmark.setMetadataElement( { "launch cfg.", "Default" } );
   benchmark.setMetadataElement( { "padding test", "" } );

   // Benchmark SpMV on host. The matrix is converted to the target format on
   // the host only for the CPU tests, the GPU benchmarks convert the input
   // matrix directly on the GPU. In the GPU builds the host code runs
   // sequentially, so the needless conversion took most of the benchmark time
   // for large matrices.
   if( cpuTests ) {
      TestMatrix hostMatrix;
      if constexpr( Algorithms::Segments::isSortedSegments_v< typename TestMatrix::SegmentsType > )
         if( sigma > 0 )
            hostMatrix.setSigma( sigma );
      try {
         hostMatrix = inputMatrix;
      }
      catch( const std::exception& e ) {
         benchmark.addErrorMessage( "Unable to convert the matrix to the target format:" + String( e.what() ) );
         return;
      }

      const Index nonzeros = hostMatrix.getNonzeroElementsCount();
      const std::size_t datasetSize =
         static_cast< std::size_t >( nonzeros ) * ( 2 * sizeof( Real ) + sizeof( Index ) );  // in bytes
      benchmark.setDatasetSize( datasetSize );

      HostVector hostInVector( hostMatrix.getColumns() ), hostOutVector( hostMatrix.getRows() );

      auto resetHostVectors = [ & ]()
      {
         hostInVector = 1.0;
         hostOutVector = 0.0;
      };

      auto spmvHost = [ & ]()
      {
         hostMatrix.vectorProduct( hostInVector, hostOutVector );
      };
      SpmvBenchmarkResult< Real, Devices::Host, Index > hostBenchmarkResults( csrResultVector, hostOutVector );
      for( const std::string& paddingTest : getPaddingTestVariants( hostMatrix, parameters ) ) {
         setPaddingTest( hostMatrix, paddingTest );
         forEachCpuThreadsCount( parameters.getParameter< bool >( "cpu-threads-sweep" ),
                                 [ & ]( const std::string& launchConfig )
                                 {
                                    const std::string progressTag = getProgressLaunchConfig( launchConfig, paddingTest );
                                    if( progress.isDone( getType< Real >(), format, "CPU", progressTag ) )
                                       return;
                                    benchmark.setMetadataElement( { "launch cfg.", launchConfig } );
                                    benchmark.setMetadataElement( { "padding test", paddingTest } );
                                    benchmark.time< Devices::Host >( resetHostVectors, "CPU", spmvHost, hostBenchmarkResults );
                                    progress.markDone( getType< Real >(), format, "CPU", progressTag );
                                 } );
      }
   }

#ifdef __CUDACC__
   // Benchmark SpMV on CUDA
   benchmarkSpMVWithDevice< Real, Devices::Cuda, Index, InputMatrix, SegmentsType, TestValue, MatrixType >(
      benchmark, progress, inputMatrix, csrResultVector, inputFileName, parameters, verboseMR, sigma );
#endif

#ifdef __HIP__
   // Benchmark SpMV on HIP
   benchmarkSpMVWithDevice< Real, Devices::Hip, Index, InputMatrix, SegmentsType, TestValue, MatrixType >(
      benchmark, progress, inputMatrix, csrResultVector, inputFileName, parameters, verboseMR, sigma );
#endif
}

template< typename Real, typename Index, typename TestValue, typename MatrixType, typename InputMatrix >
void
dispatchSpMV( BenchmarkType& benchmark,
              BenchmarkProgress& progress,
              const InputMatrix& hostMatrix,
              const TNL::Containers::Vector< Real, Devices::Host, Index >& hostOutVector,
              const String& inputFileName,
              const Config::ParameterContainer& parameters,
              bool verboseMR )
{
   benchmarkSpMV< Real, Index, InputMatrix, CSRSegments, TestValue, MatrixType >(
      benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
   benchmarkSpMV< Real, Index, InputMatrix, AdaptiveCSRSegments, TestValue, MatrixType >(
      benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
   if( parameters.getParameter< bool >( "with-ellpack-formats" ) ) {
      benchmarkSpMV< Real, Index, InputMatrix, EllpackSegments, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, RowMajorSlicedEllpackSegments_SliceSize_2, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, RowMajorSlicedEllpackSegments_SliceSize_4, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, RowMajorSlicedEllpackSegments_SliceSize_8, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, RowMajorSlicedEllpackSegments_SliceSize_16, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, RowMajorSlicedEllpackSegments_SliceSize_32, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ColumnMajorSlicedEllpackSegments_SliceSize_2, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ColumnMajorSlicedEllpackSegments_SliceSize_4, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ColumnMajorSlicedEllpackSegments_SliceSize_8, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ColumnMajorSlicedEllpackSegments_SliceSize_16, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ColumnMajorSlicedEllpackSegments_SliceSize_32, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, ChunkedEllpackSegments, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
      benchmarkSpMV< Real, Index, InputMatrix, BiEllpackSegments, TestValue, MatrixType >(
         benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
   }
   if( parameters.getParameter< bool >( "with-sorted-segments" ) ) {
      // sigma == -1 sorts all segments together (the historical "Sorted" behavior); sigma == 256
      // sorts within blocks of 256 segments instead, see with-sigma-256-sorted-segments.
      auto benchmarkSortedFormats = [ & ]( Index sigma )
      {
         benchmarkSpMV< Real, Index, InputMatrix, Algorithms::Segments::SortedCSR, TestValue, MatrixType >(
            benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
         benchmarkSpMV< Real, Index, InputMatrix, Algorithms::Segments::SortedAdaptiveCSR, TestValue, MatrixType >(
            benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
         if( parameters.getParameter< bool >( "with-ellpack-formats" ) ) {
            benchmarkSpMV< Real, Index, InputMatrix, Algorithms::Segments::SortedEllpack, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedRowMajorSlicedEllpackSegments_SliceSize_2, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedRowMajorSlicedEllpackSegments_SliceSize_4, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedRowMajorSlicedEllpackSegments_SliceSize_8, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedRowMajorSlicedEllpackSegments_SliceSize_16, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedRowMajorSlicedEllpackSegments_SliceSize_32, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedColumnMajorSlicedEllpackSegments_SliceSize_2, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedColumnMajorSlicedEllpackSegments_SliceSize_4, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, SortedColumnMajorSlicedEllpackSegments_SliceSize_8, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real,
                           Index,
                           InputMatrix,
                           SortedColumnMajorSlicedEllpackSegments_SliceSize_16,
                           TestValue,
                           MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real,
                           Index,
                           InputMatrix,
                           SortedColumnMajorSlicedEllpackSegments_SliceSize_32,
                           TestValue,
                           MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, Algorithms::Segments::SortedChunkedEllpack, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
            benchmarkSpMV< Real, Index, InputMatrix, Algorithms::Segments::SortedBiEllpack, TestValue, MatrixType >(
               benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR, sigma );
         }
      };
      benchmarkSortedFormats( -1 );
      if( parameters.getParameter< bool >( "with-sigma-256-sorted-segments" ) )
         benchmarkSortedFormats( 256 );
   }
}
template< typename Real, typename Index, typename InputMatrix >
void
dispatchGeneral( BenchmarkType& benchmark,
                 BenchmarkProgress& progress,
                 const InputMatrix& hostMatrix,
                 const TNL::Containers::Vector< Real, Devices::Host, Index >& hostOutVector,
                 const String& inputFileName,
                 const Config::ParameterContainer& parameters,
                 bool verboseMR )
{
   dispatchSpMV< Real, Index, Real, TNL::Matrices::GeneralMatrix >(
      benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );

   // Dispatch binary SpMV for general matrices
   dispatchSpMV< Real, Index, bool, TNL::Matrices::GeneralMatrix >(
      benchmark, progress, hostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
}

template< typename Real, typename Index >
void
dispatchSymmetric( BenchmarkType& benchmark,
                   BenchmarkProgress& progress,
                   const TNL::Containers::Vector< Real, Devices::Host, Index >& hostOutVector,
                   const String& inputFileName,
                   const Config::ParameterContainer& parameters,
                   bool verboseMR )
{
   using SymmetricInputMatrix = TNL::Matrices::SparseMatrix< Real, TNL::Devices::Host, Index, TNL::Matrices::SymmetricMatrix >;
   SymmetricInputMatrix symmetricHostMatrix;
   try {
      TNL::Matrices::MatrixReader< SymmetricInputMatrix >::readMtx( inputFileName, symmetricHostMatrix, verboseMR );
   }
   catch( const std::exception& e ) {
      // addErrorMessage logs the current metadata, which still hold the format
      // and launch config of the last benchmark of the general matrix, so the
      // error would look like another record of that format
      benchmark.setMetadataElement( { "format", "Symmetric" } );
      benchmark.setMetadataElement( { "launch cfg.", "" } );
      benchmark.setMetadataElement( { "padding test", "" } );
      benchmark.addErrorMessage( "Unable to read the symmetric matrix: " + String( e.what() ) );
      return;
   }
   compressSparseMatrix( symmetricHostMatrix );
   dispatchSpMV< Real, Index, Real, TNL::Matrices::SymmetricMatrix >(
      benchmark, progress, symmetricHostMatrix, hostOutVector, inputFileName, parameters, verboseMR );

   // Dispatch binary SpMV for general matrices
   dispatchSpMV< Real, Index, bool, TNL::Matrices::SymmetricMatrix >(
      benchmark, progress, symmetricHostMatrix, hostOutVector, inputFileName, parameters, verboseMR );
}

// Runs the full benchmark suite (CSR host scan + dispatchGeneral, and
// dispatchSymmetric for the non-transposed matrix) for one already loaded
// matrix.
template< typename Real, typename Index >
void
runSpmvBenchmarksForMatrix( BenchmarkType& benchmark,
                            Matrices::SparseMatrix< Real, TNL::Devices::Host, Index >& csrHostMatrix,
                            const String& inputFileName,
                            const Config::ParameterContainer& parameters,
                            bool verboseMR,
                            bool transposed,
                            const MatrixSymmetry& symmetry )
{
   using HostVector = Containers::Vector< Real, Devices::Host, Index >;

   ////
   // Set-up benchmark datasize
   //
   const Index nonzeros = csrHostMatrix.getNonzeroElementsCount();
   // in bytes
   const std::size_t datasetSize = static_cast< std::size_t >( nonzeros )
                                    * ( 2 * sizeof( Real )   // matrix value + corresponding x[col] element, read per nonzero
                                        + sizeof( Index ) )  // column index, read per nonzero
                                 + static_cast< std::size_t >( csrHostMatrix.getRows() )
                                      * sizeof( Real );  // accumulated result written to y, once per row
   benchmark.setDatasetSize( datasetSize );

   String matrixName = parameters.getParameter< String >( "matrix-name" );
   if( matrixName.empty() )
      matrixName = inputFileName;

   const std::string progressDir = parameters.getParameter< String >( "progress-dir" ).getString();
   // GetRank()/GetSize() always return 0/1 unless an MPI rank is actually running under mpirun
   // with TNL::MPI::ScopedInitializer constructed (see src/tnl-benchmark-spmv.h), so this is a
   // no-op for the common single-process case.
   BenchmarkProgress progress( progressDir, matrixName, transposed, TNL::MPI::GetRank(), TNL::MPI::GetSize() );

   benchmark.setMetadataColumns( { { "matrix name", matrixName },
                                   { "transposed", transposed ? "true" : "false" },
                                   { "precision", getType< Real >() },
                                   { "build", getBuildName() },
                                   { "format", "" },
                                   { "launch cfg.", "" },
                                   { "padding test", "" } } );

   ////
   // Perform benchmark on host with CSR as a reference CPU format
   HostVector hostInVector( csrHostMatrix.getColumns() ), hostOutVector( csrHostMatrix.getRows() );

   auto resetHostVectors = [ & ]()
   {
      hostInVector = 1.0;
      hostOutVector = 0.0;
   };

   auto spmvCSRHost = [ & ]()
   {
      csrHostMatrix.vectorProduct( hostInVector, hostOutVector );
   };

   // The reference result every other format's Diff.Max/L2 is compared with is established once,
   // unconditionally, as a separate copy - decoupled from the timed/logged sweep below, so that
   // skipping an already-done (precision, launch cfg) combination on resume never leaves it
   // uninitialized (mirrors the pattern already used in spmv-reference.h).
   resetHostVectors();
   spmvCSRHost();
   const HostVector csrResultVector( hostOutVector );

   // CSR on the CPU is benchmarked always with all numbers of threads, since
   // it is the reference for the speed-up of the other formats.
   if( parameters.getParameter< bool >( "with-cpu-tests" ) ) {
      SpmvBenchmarkResult< Real, Devices::Host, Index > csrBenchmarkResults( csrResultVector, hostOutVector );
      const std::string format = "CSR";
      benchmark.setMetadataElement( { "format", format } );
      for( const std::string& paddingTest : getPaddingTestVariants( csrHostMatrix, parameters ) ) {
         setPaddingTest( csrHostMatrix, paddingTest );
         forEachCpuThreadsCount( true,
                                 [ & ]( const std::string& launchConfig )
                                 {
                                    const std::string progressTag = getProgressLaunchConfig( launchConfig, paddingTest );
                                    if( progress.isDone( getType< Real >(), format, "CPU", progressTag ) )
                                       return;
                                    benchmark.setMetadataElement( { "launch cfg.", launchConfig } );
                                    benchmark.setMetadataElement( { "padding test", paddingTest } );
                                    benchmark.time< Devices::Host >( resetHostVectors, "CPU", spmvCSRHost, csrBenchmarkResults );
                                    progress.markDone( getType< Real >(), format, "CPU", progressTag );
                                 } );
      }
      // the other formats are converted from this matrix, the flag of the copies is set for each of them
      setPaddingTest( csrHostMatrix, "yes" );
   }

   dispatchGeneral< Real, Index >( benchmark, progress, csrHostMatrix, hostOutVector, inputFileName, parameters, verboseMR );

   // A symmetric matrix's transpose equals itself, so re-running the
   // symmetric dispatch for the transposed matrix would just duplicate the
   // non-transposed results at double the cost. MatrixReader reads a symmetric
   // matrix only from an MTX file declared as symmetric, for the other ones it
   // would only log an error.
   if( ! transposed && symmetry.symmetric && parameters.getParameter< bool >( "with-symmetric-matrices" ) )
      dispatchSymmetric< Real, Index >( benchmark, progress, hostOutVector, inputFileName, parameters, verboseMR );
}

template< typename Real = double, typename Index = int >
void
benchmarkSpmv( BenchmarkType& benchmark,
               const String& inputFileName,
               const Config::ParameterContainer& parameters,
               bool verboseMR )
{
   using CSRHostMatrix = Matrices::SparseMatrix< Real, TNL::Devices::Host, Index >;

   CSRHostMatrix csrHostMatrix;
   MatrixReader< CSRHostMatrix >::readMtx( inputFileName, csrHostMatrix, verboseMR );
   const Index uncompressedSize = csrHostMatrix.getValues().getSize();
   TNL::Matrices::compressSparseMatrix( csrHostMatrix );
   const Index compressedSize = csrHostMatrix.getValues().getSize();
   std::cout << "Compression ratio: " << (double) uncompressedSize / compressedSize << std::endl;

   const String& withTransposedMatrix = parameters.getParameter< String >( "with-transposed-matrix" );
   const MatrixSymmetry symmetry = getMatrixSymmetry( inputFileName, csrHostMatrix );
   const bool withTransposition = withTransposedMatrix != "false" && ! symmetry.structurallySymmetric;
   if( withTransposedMatrix != "false" && symmetry.structurallySymmetric )
      std::cout << "The matrix is structurally symmetric, its transposition is not benchmarked." << std::endl;

   if( withTransposedMatrix != "only" )
      runSpmvBenchmarksForMatrix< Real, Index >(
         benchmark, csrHostMatrix, inputFileName, parameters, verboseMR, false, symmetry );

   if( withTransposition ) {
      CSRHostMatrix transposedHostMatrix;
      getSortedTransposition( transposedHostMatrix, csrHostMatrix );
      runSpmvBenchmarksForMatrix< Real, Index >(
         benchmark, transposedHostMatrix, inputFileName, parameters, verboseMR, true, symmetry );
   }
}

}  // namespace TNL::Benchmarks::SpMV
