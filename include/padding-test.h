#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <TNL/Config/ConfigDescription.h>
#include <TNL/Config/ParameterContainer.h>

namespace TNL::Benchmarks::SpMV {

// The test of the padding elements in SparseMatrix::vectorProduct.
//
// TNL skips the test for matrices known to contain no padding elements (SparseMatrixBase::isPaddingFree).
// The option padding-free-flag selects which variants are benchmarked and the column "padding test" of the
// results tells which one was measured: "yes" with the test, "no" without it. Matrices with padding elements
// are always benchmarked with the test. With TNL without the flag, the test is always performed.

inline void
setupPaddingTestConfig( Config::ConfigDescription& config )
{
   config.addEntry< String >( "padding-free-flag",
                              "Use the flag of sparse matrices without padding elements, which skips the test of the "
                              "padding elements in SpMV: false - always test the padding elements, true - skip the test "
                              "for matrices without padding elements, both or all - benchmark both variants for matrices "
                              "without padding elements. The variant is logged in the column 'padding test'.",
                              "true" );
   config.addEntryEnum( "false" );
   config.addEntryEnum( "true" );
   config.addEntryEnum( "both" );
   config.addEntryEnum( "all" );
}

template< typename Matrix, typename = void >
struct HasPaddingFreeFlag : std::false_type
{};

template< typename Matrix >
struct HasPaddingFreeFlag< Matrix, std::void_t< decltype( std::declval< Matrix& >().detectPaddingFree() ) > >
: std::true_type
{};

// Values of the column "padding test" to benchmark for the matrix.
template< typename Matrix >
std::vector< std::string >
getPaddingTestVariants( Matrix& matrix, const Config::ParameterContainer& parameters )
{
   if constexpr( HasPaddingFreeFlag< Matrix >::value ) {
      const String option = parameters.getParameter< String >( "padding-free-flag" );
      if( option == "false" || ! matrix.detectPaddingFree() )
         return { "yes" };
      if( option == "true" )
         return { "no" };
      return { "yes", "no" };
   }
   else
      return { "yes" };
}

// Sets the flag of the matrix for the given value of the column "padding test".
template< typename Matrix >
void
setPaddingTest( Matrix& matrix, const std::string& paddingTest )
{
   if constexpr( HasPaddingFreeFlag< Matrix >::value )
      matrix.setPaddingFree( paddingTest == "no" );
}

// Launch configuration used in the key of the progress files: the variant without the test is recorded separately,
// the key of the variant with the test is the same as in the results without the column "padding test".
inline std::string
getProgressLaunchConfig( const std::string& launchConfig, const std::string& paddingTest )
{
   return paddingTest == "no" ? launchConfig + " [no padding test]" : launchConfig;
}

}  // namespace TNL::Benchmarks::SpMV
