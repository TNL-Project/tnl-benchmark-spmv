/***
 * Wrapper of original LightSpMV kernels for TNL benchmarks.
 */

#include <stdexcept>
#ifdef __CUDACC__
   #include "../src/LightSpMV-1.0/SpMV.h"
#endif
#include <TNL/Matrices/SparseMatrix.h>

namespace TNL {

enum LightSpMVBenchmarkKernelType
{
   LightSpMVBenchmarkKernelVector,
   LightSpMVBenchmarkKernelWarp
};

template< typename Real1, typename Real2 >
struct LightSpMVVectorsBinder
{
   template< typename Index >
   static void
   bind( TNL::Containers::VectorView< Real1, TNL::Devices::Cuda, Index >& vectorView, Real2* data, Index size )
   {}
};

template< typename Real >
struct LightSpMVVectorsBinder< Real, Real >
{
   template< typename Index >
   static void
   bind( TNL::Containers::VectorView< Real, TNL::Devices::Cuda, Index >& vectorView, Real* data, Index size )
   {
      vectorView.bind( data, size );
   }
};

template< typename Real >
struct LightSpMVBenchmark
{
   using RealType = Real;
   using DeviceType = TNL::Devices::Host;
   using IndexType = uint32_t;
   using VectorType = TNL::Containers::Vector< RealType, DeviceType, IndexType >;
   using CudaVectorView = TNL::Containers::VectorView< RealType, TNL::Devices::Cuda, IndexType >;

   template< typename Matrix >
   LightSpMVBenchmark( Matrix& matrix, LightSpMVBenchmarkKernelType kernelType )
   : inVector( matrix.getColumns(), 1.0 ),
     outVector( matrix.getRows(), 0.0 ),
     kernelType( kernelType )
   {
      static_assert( std::is_same< typename Matrix::DeviceType, TNL::Devices::Host >::value,
                     "The only device type accepted here is TNL::Devices::Host." );
#ifdef __CUDACC__
      cudaDeviceProp prop;
      // LightSpMV activates the GPU given here, it must be the one selected for this MPI rank
      const int gpu = TNL::Backend::getDevice();
      cudaGetDeviceProperties( &prop, gpu );
      opt._gpus.push_back( make_pair( gpu, prop ) );
      opt._numGPUs = 1;
      opt._numRows = matrix.getRows();
      opt._numCols = matrix.getColumns();
      opt._rowOffsets = matrix.getSegments().getOffsets().getData();
      opt._numValues = matrix.getValues().getSize();
      opt._colIndexValues = matrix.getColumnIndexes().getData();
      opt._numericalValues = matrix.getValues().getData();
      opt._alpha = 1.0;  // matrix multiplicator
      opt._beta = 0.0;   // output vector multiplicator
      opt._vectorX = inVector.getData();
      opt._vectorY = outVector.getData();
      opt._formula = 0;
      // the kernel type is given by the class of the LightSpMV object, it cannot be changed later
      try {
         createSpMV( matrix, kernelType );
      }
      catch( ... ) {
         // the destructor is not called when the constructor throws
         release();
         throw;
      }
#endif
   }

   void
   resetVectors()
   {
      this->inVectorView = 1.0;
      this->outVectorView = 0.0;
   }

   void
   vectorProduct()
   {
#ifdef __CUDACC__
      this->spmv->spmvKernel();
      cudaDeviceSynchronize();
#endif
   }

   const CudaVectorView&
   getCudaOutVector()
   {
      return this->outVectorView;
   }

   ~LightSpMVBenchmark()
   {
#ifdef __CUDACC__
      release();
#endif
   }

protected:
#ifdef __CUDACC__
   template< typename Matrix >
   void
   createSpMV( Matrix& matrix, LightSpMVBenchmarkKernelType kernelType )
   {
      if( std::is_same< Real, float >::value ) {
         if( kernelType == LightSpMVBenchmarkKernelVector )
            this->spmv = new SpMVFloatVector( &opt );
         else
            this->spmv = new SpMVFloatWarp( &opt );
      }
      else if( std::is_same< Real, double >::value ) {
         if( kernelType == LightSpMVBenchmarkKernelVector )
            this->spmv = new SpMVDoubleVector( &opt );
         else
            this->spmv = new SpMVDoubleWarp( &opt );
      }
      else
         throw std::runtime_error( "Unknown real type for LightSpMV." );
      this->spmv->loadData();
      if( std::is_same< Real, float >::value ) {
         if( kernelType == LightSpMVBenchmarkKernelVector ) {
            SpMVFloatVector* floatSpMV = dynamic_cast< SpMVFloatVector* >( this->spmv );
            LightSpMVVectorsBinder< Real, float >::bind( this->inVectorView, floatSpMV->_vectorX[ 0 ], matrix.getColumns() );
            LightSpMVVectorsBinder< Real, float >::bind( this->outVectorView, floatSpMV->_vectorY[ 0 ], matrix.getRows() );
         }
         else {
            SpMVFloatVector* floatSpMV = dynamic_cast< SpMVFloatWarp* >( this->spmv );
            LightSpMVVectorsBinder< Real, float >::bind( this->inVectorView, floatSpMV->_vectorX[ 0 ], matrix.getColumns() );
            LightSpMVVectorsBinder< Real, float >::bind( this->outVectorView, floatSpMV->_vectorY[ 0 ], matrix.getRows() );
         }
      }
      else if( std::is_same< Real, double >::value ) {
         if( kernelType == LightSpMVBenchmarkKernelVector ) {
            SpMVDoubleVector* doubleSpMV = dynamic_cast< SpMVDoubleVector* >( this->spmv );
            LightSpMVVectorsBinder< Real, double >::bind( this->inVectorView, doubleSpMV->_vectorX[ 0 ], matrix.getColumns() );
            LightSpMVVectorsBinder< Real, double >::bind( this->outVectorView, doubleSpMV->_vectorY[ 0 ], matrix.getRows() );
         }
         else {
            SpMVDoubleVector* doubleSpMV = dynamic_cast< SpMVDoubleWarp* >( this->spmv );
            LightSpMVVectorsBinder< Real, double >::bind( this->inVectorView, doubleSpMV->_vectorX[ 0 ], matrix.getColumns() );
            LightSpMVVectorsBinder< Real, double >::bind( this->outVectorView, doubleSpMV->_vectorY[ 0 ], matrix.getRows() );
         }
      }
      else
         std::runtime_error( "Unknown real type for LightSpMV." );
   }

   void
   release()
   {
      if( spmv ) {
         delete spmv;
         spmv = nullptr;
      }
      // the arrays belong to the TNL matrix and vectors, Options must not free them
      opt._rowOffsets = nullptr;
      opt._colIndexValues = nullptr;
      opt._numericalValues = nullptr;
      opt._vectorX = nullptr;
      opt._vectorY = nullptr;
   }

   Options opt;
   SpMV* spmv = nullptr;
#endif
   VectorType inVector, outVector;
   CudaVectorView inVectorView, outVectorView;
   LightSpMVBenchmarkKernelType kernelType = LightSpMVBenchmarkKernelVector;
};

}  // namespace TNL
