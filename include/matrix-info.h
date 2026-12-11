#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

#include <TNL/Benchmarks/JsonLogging.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Functional.h>
#include <TNL/Matrices/MatrixReader.h>
#include <TNL/Matrices/SparseMatrix.h>
#include <TNL/Matrices/reduce.h>

#include "MatrixStatistics.h"
#include "MatrixTransposition.h"
#include "matrix-name.h"

using namespace TNL::Matrices;

namespace TNL::Benchmarks::SpMV {

template< typename Matrix >
using RowLengthsVector =
   TNL::Containers::Vector< typename Matrix::IndexType, TNL::Devices::Host, typename Matrix::IndexType >;

// Returns the number of nonzeros of each row of `matrix`.
template< typename Matrix >
RowLengthsVector< Matrix >
getRowLengths( const Matrix& matrix )
{
   RowLengthsVector< Matrix > rowLengths( matrix.getRows() );
   matrix.getCompressedRowLengths( rowLengths );
   return rowLengths;
}

// Writes the per-row nonzero counts `rowLengths` into
// `<dir>/<matrixName>[.transposed].txt`, one count per line, in row order.
// Used for offline analysis of the row fill-in without re-parsing the MTX file.
template< typename RowLengths >
void
writeFillingFile( const std::string& dir, const String& matrixName, bool transposed, const RowLengths& rowLengths )
{
   const std::filesystem::path path = matrixFilePath( dir, matrixName, transposed, "txt" );
   std::ofstream file( path );
   for( decltype( rowLengths.getSize() ) i = 0; i < rowLengths.getSize(); i++ )
      file << rowLengths[ i ] << '\n';
   file.flush();
}

// Writes the histogram of the per-row nonzero counts `rowLengths` into
// `<dir>/<matrixName>[.transposed].histogram.txt` in a sparse form: one line
// "<nonzeros per row> <number of rows>" for each row length occurring in the
// matrix, in ascending order of the row length. Row lengths with no rows are
// omitted, empty rows are included as the row length 0.
template< typename RowLengths >
void
writeHistogramFile( const std::string& dir, const String& matrixName, bool transposed, const RowLengths& rowLengths )
{
   const std::filesystem::path path = matrixFilePath( dir, matrixName, transposed, "histogram.txt" );
   std::ofstream file( path );
   if( rowLengths.getSize() > 0 ) {
      std::vector< std::size_t > histogram( max( rowLengths ) + 1, 0 );
      for( decltype( rowLengths.getSize() ) i = 0; i < rowLengths.getSize(); i++ )
         histogram[ rowLengths[ i ] ]++;
      for( std::size_t length = 0; length < histogram.size(); length++ )
         if( histogram[ length ] > 0 )
            file << length << ' ' << histogram[ length ] << '\n';
   }
   file.flush();
}

// Bounds of the rounding error of y = A x with x = (1, ..., 1), the input vector of the SpMV benchmarks. For row i
// with n_i nonzero elements, any order of the summation gives (Higham, Accuracy and Stability of Numerical Algorithms,
// 2nd ed., Section 3.1)
//
//    |fl(y_i) - y_i| <= gamma(n_i) * sum_j |a_ij|,   gamma(n) = n u / (1 - n u),
//
// with the unit roundoff u of the arithmetics `Real` (u = 2^-53 for double, u = 2^-24 for float). Returns
// { max_i b_i, || b ||_2 } for b_i = gamma(n_i) sum_j |a_ij|. The difference of two results computed with any order
// of the summation (e.g. "CSR Diff.Max" and "CSR Diff.L2" of the benchmark) is at most twice these values. Explicit
// zeros are not counted in n_i. The bounds are infinite when n_i u >= 1 for some row. The sums use the values of
// `matrix`; rounding them to a lower precision `Real` changes the bounds only by the relative factor 1 + u.
template< typename Real, typename Matrix >
std::pair< double, double >
getRoundingErrorBounds( const Matrix& matrix )
{
   using Index = typename Matrix::IndexType;
   using MatrixReal = typename Matrix::RealType;
   using Vector = TNL::Containers::Vector< double, TNL::Devices::Host, Index >;

   if( matrix.getRows() == 0 )
      return { 0.0, 0.0 };

   // the number of the nonzero elements and the sum of their absolute values in each row
   Vector lengths;
   matrix.getCompressedRowLengths( lengths );
   Vector sums( matrix.getRows() );
   auto sumsView = sums.getView();
   TNL::Matrices::reduceAllRows(
      matrix,
      [] __cuda_callable__( Index row, Index column, const MatrixReal& value ) -> double
      {
         return TNL::abs( static_cast< double >( value ) );
      },
      TNL::Plus{},
      [ = ] __cuda_callable__( Index row, double sum ) mutable
      {
         sumsView[ row ] = sum;
      },
      0.0 );

   const double u = std::numeric_limits< Real >::epsilon() / 2;
   if( TNL::max( lengths ) * u >= 1.0 )
      return { std::numeric_limits< double >::infinity(), std::numeric_limits< double >::infinity() };
   Vector rowBounds( matrix.getRows() );
   rowBounds = u * lengths / ( 1.0 - u * lengths ) * sums;
   const double max = TNL::max( rowBounds );
   if( max == 0 || ! std::isfinite( max ) )
      return { max, max };
   // scaled by the maximum, so that the squares neither overflow nor underflow
   return { max, max * TNL::l2Norm( rowBounds / max ) };
}

// Writes one JSON line with the structural info (dimensions, symmetry,
// MatrixStatistics) of `matrix` - the original or transposed orientation of
// the matrix named `matrixName` - to `logger`. Optionally also writes the
// per-row fill-in file when `fillingDir` is not empty and the histogram of
// the row lengths when `histogramDir` is not empty.
template< typename Matrix >
void
writeMatrixInfoRecord( TNL::Benchmarks::JsonLogging& logger,
                       const String& matrixName,
                       bool transposed,
                       const Matrix& matrix,
                       const MatrixSymmetry& symmetry,
                       const std::string& fillingDir,
                       const std::string& histogramDir )
{
   const auto nonzeros = matrix.getNonzeroElementsCount();
   MatrixStatistics< Matrix > stats( matrix );
   const auto [ doubleBoundMax, doubleBoundL2 ] = getRoundingErrorBounds< double >( matrix );
   const auto [ floatBoundMax, floatBoundL2 ] = getRoundingErrorBounds< float >( matrix );

   logger.setMetadataColumns( { { "matrix name", matrixName },
                                 { "transposed", transposed ? "true" : "false" },
                                 { "symmetric", symmetry.symmetric ? "true" : "false" },
                                 { "structurally symmetric", symmetry.structurallySymmetric ? "true" : "false" },
                                 { "rows", convertToString( matrix.getRows() ) },
                                 { "columns", convertToString( matrix.getColumns() ) },
                                 { "nonzeros", convertToString( nonzeros ) },
                                 { "nonzeros/row average", convertToString( stats.getAverage() ) },
                                 { "nonzeros/row std_dev", convertToString( stats.getStddev() ) },
                                 { "nonzeros/row P50", convertToString( stats.getP50() ) },
                                 { "nonzeros/row P95", convertToString( stats.getP95() ) },
                                 { "nonzeros/row P99", convertToString( stats.getP99() ) },
                                 { "nonzeros/row R50", convertToString( stats.getR50() ) },
                                 { "nonzeros/row R95", convertToString( stats.getR95() ) },
                                 { "nonzeros/row R99", convertToString( stats.getR99() ) },
                                 { "warps/row average", convertToString( stats.getAverageWarpsPerRow() ) },
                                 { "rho ELL", convertToString( stats.getRhoELL() ) },
                                 { "rho SELL 2", convertToString( stats.getRhoSELL()[ 0 ] ) },
                                 { "rho SELL 4", convertToString( stats.getRhoSELL()[ 1 ] ) },
                                 { "rho SELL 8", convertToString( stats.getRhoSELL()[ 2 ] ) },
                                 { "rho SELL 16", convertToString( stats.getRhoSELL()[ 3 ] ) },
                                 { "rho SELL 32", convertToString( stats.getRhoSELL()[ 4 ] ) },
                                 { "eta SELL 2", convertToString( stats.getEtaSELL()[ 0 ] ) },
                                 { "eta SELL 4", convertToString( stats.getEtaSELL()[ 1 ] ) },
                                 { "eta SELL 8", convertToString( stats.getEtaSELL()[ 2 ] ) },
                                 { "eta SELL 16", convertToString( stats.getEtaSELL()[ 3 ] ) },
                                 { "eta SELL 32", convertToString( stats.getEtaSELL()[ 4 ] ) },
                                 { "entropy", convertToString( stats.getEntropy() ) },
                                 { "Gini", convertToString( stats.getGini() ) },
                                 { "rounding error bound max double", convertToString( doubleBoundMax ) },
                                 { "rounding error bound L2 double", convertToString( doubleBoundL2 ) },
                                 { "rounding error bound max float", convertToString( floatBoundMax ) },
                                 { "rounding error bound L2 float", convertToString( floatBoundL2 ) } } );
   logger.writeRow( {}, {}, "" );

   if( ! fillingDir.empty() || ! histogramDir.empty() ) {
      const auto rowLengths = getRowLengths( matrix );
      if( ! fillingDir.empty() )
         writeFillingFile( fillingDir, matrixName, transposed, rowLengths );
      if( ! histogramDir.empty() )
         writeHistogramFile( histogramDir, matrixName, transposed, rowLengths );
   }
}

// Reads the matrix named by the "input-file" parameter and appends its
// structural info (and the transposed orientation's, when applicable) to the
// "output-file". Mirrors the symmetry/transposition logic of benchmarkSpmv()
// in spmv.h, so that the records written here match exactly what
// tnl-benchmark-spmv (and the other SpMV benchmark binaries) will benchmark.
template< typename Index = int >
void
writeMatrixInfo( const String& inputFileName, const Config::ParameterContainer& parameters, bool verboseMR )
{
   using CSRHostMatrix = Matrices::SparseMatrix< double, TNL::Devices::Host, Index >;

   CSRHostMatrix csrHostMatrix;
   MatrixReader< CSRHostMatrix >::readMtx( inputFileName, csrHostMatrix, verboseMR );
   TNL::Matrices::compressSparseMatrix( csrHostMatrix );

   String matrixName = parameters.getParameter< String >( "matrix-name" );
   if( matrixName.empty() )
      matrixName = inputFileName;

   const MatrixSymmetry symmetry = getMatrixSymmetry( inputFileName.getString(), csrHostMatrix );

   const String& outputFileName = parameters.getParameter< String >( "output-file" );
   const String& outputMode = parameters.getParameter< String >( "output-mode" );
   auto mode = std::ios::out;
   if( outputMode == "append" )
      mode |= std::ios::app;
   std::ofstream outputFile( outputFileName.getString(), mode );
   TNL::Benchmarks::JsonLogging logger( outputFile );

   const std::string fillingDir = parameters.getParameter< String >( "filling-dir" ).getString();
   const std::string histogramDir = parameters.getParameter< String >( "histogram-dir" ).getString();

   const String& withTransposedMatrix = parameters.getParameter< String >( "with-transposed-matrix" );
   const bool withTransposition = withTransposedMatrix != "false" && ! symmetry.structurallySymmetric;

   if( withTransposedMatrix != "only" )
      writeMatrixInfoRecord( logger, matrixName, false, csrHostMatrix, symmetry, fillingDir, histogramDir );

   if( withTransposition ) {
      CSRHostMatrix transposedMatrix;
      getSortedTransposition( transposedMatrix, csrHostMatrix );
      writeMatrixInfoRecord( logger, matrixName, true, transposedMatrix, symmetry, fillingDir, histogramDir );
   }
}

}  // namespace TNL::Benchmarks::SpMV
