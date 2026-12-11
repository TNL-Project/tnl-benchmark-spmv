#pragma once

#include <cmath>

#include <TNL/Benchmarks/Benchmark.h>

namespace TNL::Benchmarks {

template< typename Real, typename Device, typename Index, typename ResultReal = Real >
struct SpmvBenchmarkResult : public BenchmarkResult
{
   using RealType = Real;
   using DeviceType = Device;
   using IndexType = Index;
   using HostVector = Containers::Vector< Real, Devices::Host, Index >;
   using BenchmarkVector = Containers::Vector< ResultReal, Device, Index >;

   SpmvBenchmarkResult( const HostVector& csrResult, const BenchmarkVector& benchmarkResult )
   : csrResult( csrResult ),
     benchmarkResult( benchmarkResult )
   {}

   [[nodiscard]] HeaderElements
   getTableHeader() const override
   {
      HeaderElements elements = BenchmarkResult::getTableHeader();
      elements.emplace_back( "CSR Diff.Max" );
      elements.emplace_back( "CSR Diff.L2" );
      return elements;
   }

   [[nodiscard]] RowElements
   getRowElements() const override
   {
      HostVector benchmarkResultCopy;
      benchmarkResultCopy = benchmarkResult;
      HostVector diff;
      diff = csrResult - benchmarkResultCopy;
      const Real diffMax = max( abs( diff ) );
      // The 2-norm is scaled by the maximum, so that the squares neither overflow nor underflow. A zero or non-finite
      // maximum is left to the plain 2-norm, which is then 0, inf or nan.
      const double diffL2 = diffMax > 0 && std::isfinite( diffMax ) ? diffMax * l2Norm( diff / diffMax ) : lpNorm( diff, 2.0 );
      RowElements elements = BenchmarkResult::getRowElements();
      elements << diffMax << diffL2;
      return elements;
   }

   const HostVector& csrResult;
   const BenchmarkVector& benchmarkResult;
};

}  // namespace TNL::Benchmarks
