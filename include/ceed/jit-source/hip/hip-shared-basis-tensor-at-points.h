// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

/// @file
/// Internal header for HIP tensor product basis with AtPoints evaluation
#include <ceed/types.h>

#include "hip-shared-basis-read-write-templates.h"
#include "hip-shared-basis-tensor-at-points-templates.h"
#include "hip-shared-basis-tensor-templates.h"

//------------------------------------------------------------------------------
// Tensor Basis Kernels AtPoints
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// Interp
//------------------------------------------------------------------------------
extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void InterpAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                        const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  extern __shared__ CeedScalar slice[];

  const CeedInt slice_stride = BASIS_T_1D * (BASIS_DIM > 1 ? BASIS_T_1D : 1);
  const CeedInt cheb_stride  = BASIS_NUM_COMP * BASIS_NUM_QPTS;

  SharedData_Hip data;
  data.t_id_x     = threadIdx.x;
  data.t_id_y     = threadIdx.y;
  data.t_id_z     = threadIdx.z;
  data.t_id       = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x;
  data.slice      = slice + data.t_id_z * slice_stride;
  CeedScalar *s_C = slice + blockDim.z * slice_stride + data.t_id_z * cheb_stride;

  CeedScalar r_X[BASIS_DIM];
  CeedScalar r_U[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_P_1D : 1)];
  CeedScalar r_C[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_Q_1D : 1)];
  CeedScalar r_V[BASIS_NUM_COMP];

  // Load chebyshev_interp_1d into shared memory
  __shared__ CeedScalar s_B[BASIS_P_1D * BASIS_Q_1D];
  LoadMatrix<BASIS_P_1D, BASIS_Q_1D>(data, c_B, s_B);
  __syncthreads();

  // Apply basis element by element
#if CEED_HIP_USE_CHIPSTAR
  // Pad out elements so all threads hit syncthreads()
  const CeedInt elem_loop_bound = (gridDim.x * blockDim.z) * ceil((CeedScalar)1.0 * num_elem / (gridDim.x * blockDim.z));
#else
  const CeedInt elem_loop_bound = num_elem;
#endif

  for (CeedInt e = blockIdx.x * blockDim.z + threadIdx.z; e < elem_loop_bound; e += gridDim.x * blockDim.z) {
    const CeedInt elem           = e % num_elem;
    const CeedInt points_in_elem = points_per_elem[elem];

    if (blockDim.z == 1 && points_in_elem == 0) continue;

    // Map to Chebyshev coefficients in persistent shared memory
    if (BASIS_DIM == 1) {
      ReadElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, d_U, r_U);
      Interp1d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    } else if (BASIS_DIM == 2) {
      ReadElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, d_U, r_U);
      InterpTensor2d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    } else if (BASIS_DIM == 3) {
      ReadElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                       BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, d_U, r_U);
      InterpTensor3d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    }
    __syncthreads();

    // Map to points
    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < points_in_elem; i += blockDim.x * blockDim.y) {
      ReadPoint<BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_X, r_X);
      if (BASIS_DIM == 1) {
        CeedScalar cheb_x[BASIS_Q_1D];

        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        InterpAtPoints1d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_x, r_V);
      } else if (BASIS_DIM == 2) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_y[BASIS_Q_1D];

        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
        InterpAtPoints2d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_x, cheb_y, r_V);
      } else if (BASIS_DIM == 3) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_z[BASIS_Q_1D];

        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[2], cheb_z);
        InterpAtPoints3d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_x, cheb_y, cheb_z, r_V);
      }
      if (e < num_elem) {
        WritePoint<BASIS_NUM_COMP, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, r_V, d_V);
      }
    }
    __syncthreads();
  }
}

template <bool APPLY_ADD>
inline __device__ void InterpTransposeAtPointsCore(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem,
                                                   const CeedScalar *__restrict__ d_X, const CeedScalar *__restrict__ d_U,
                                                   CeedScalar *__restrict__ d_V) {
  extern __shared__ CeedScalar slice[];

  const CeedInt slice_stride = BASIS_T_1D * (BASIS_DIM > 1 ? BASIS_T_1D : 1);
  const CeedInt cheb_stride  = BASIS_NUM_COMP * BASIS_NUM_QPTS;

  SharedData_Hip data;
  data.t_id_x     = threadIdx.x;
  data.t_id_y     = threadIdx.y;
  data.t_id_z     = threadIdx.z;
  data.t_id       = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x;
  data.slice      = slice + data.t_id_z * slice_stride;
  CeedScalar *s_C = slice + blockDim.z * slice_stride + data.t_id_z * cheb_stride;

  CeedScalar r_X[BASIS_DIM];
  CeedScalar r_U[BASIS_NUM_COMP];
  CeedScalar r_C[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_Q_1D : 1)];
  CeedScalar r_V[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_P_1D : 1)];

  // Load chebyshev_interp_1d into shared memory
  __shared__ CeedScalar s_B[BASIS_P_1D * BASIS_Q_1D];
  LoadMatrix<BASIS_P_1D, BASIS_Q_1D>(data, c_B, s_B);
  __syncthreads();

  // Apply basis element by element
#if CEED_HIP_USE_CHIPSTAR
  // Pad out elements so all threads hit syncthreads()
  const CeedInt elem_loop_bound = (gridDim.x * blockDim.z) * ceil((CeedScalar)1.0 * num_elem / (gridDim.x * blockDim.z));
#else
  const CeedInt elem_loop_bound = num_elem;
#endif

  for (CeedInt e = blockIdx.x * blockDim.z + threadIdx.z; e < elem_loop_bound; e += gridDim.x * blockDim.z) {
    const CeedInt elem           = e % num_elem;
    const CeedInt points_in_elem = points_per_elem[elem];

    if (APPLY_ADD && blockDim.z == 1 && points_in_elem == 0) continue;

    // Zero Chebyshev shared memory accumulator
    if (BASIS_DIM == 1) {
      ZeroChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    } else if (BASIS_DIM == 2) {
      ZeroChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    } else if (BASIS_DIM == 3) {
      ZeroChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    }
    __syncthreads();

    // Map from points
    const CeedInt point_block_size = blockDim.x * blockDim.y;
#if defined(BASIS_USE_WARP_REDUCE) && BASIS_USE_WARP_REDUCE
    const CeedInt point_loop_bound = ((points_in_elem + point_block_size - 1) / point_block_size) * point_block_size;

    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < point_loop_bound; i += point_block_size) {
      const bool valid_point = i < points_in_elem;
#else
    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < points_in_elem; i += point_block_size) {
      const bool valid_point = true;
#endif
      if (valid_point) {
        ReadPoint<BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_X, r_X);
        ReadPoint<BASIS_NUM_COMP, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_U, r_U);
      }
      if (BASIS_DIM == 1) {
        CeedScalar cheb_x[BASIS_Q_1D];

        if (valid_point) ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        InterpTransposeAtPoints1d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, s_C);
      } else if (BASIS_DIM == 2) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_y[BASIS_Q_1D];

        if (valid_point) {
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
        }
        InterpTransposeAtPoints2d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_y,
                                                                                                             s_C);
      } else if (BASIS_DIM == 3) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_z[BASIS_Q_1D];

        if (valid_point) {
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[2], cheb_z);
        }
        InterpTransposeAtPoints3d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_y,
                                                                                                             cheb_z, s_C);
      }
    }
    __syncthreads();

    // Map from coefficients
    if (BASIS_DIM == 1) {
      LoadChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTranspose1d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, r_V, d_V);
        }
      }
    } else if (BASIS_DIM == 2) {
      LoadChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTransposeTensor2d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        }
      }
    } else if (BASIS_DIM == 3) {
      LoadChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTransposeTensor3d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                          BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                            BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void InterpTransposeAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                                 const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  InterpTransposeAtPointsCore<false>(num_elem, c_B, points_per_elem, d_X, d_U, d_V);
}

extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void InterpTransposeAddAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                                    const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  InterpTransposeAtPointsCore<true>(num_elem, c_B, points_per_elem, d_X, d_U, d_V);
}

//------------------------------------------------------------------------------
// Grad
//------------------------------------------------------------------------------
extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void GradAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                      const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  extern __shared__ CeedScalar slice[];

  const CeedInt slice_stride = BASIS_T_1D * (BASIS_DIM > 1 ? BASIS_T_1D : 1);
  const CeedInt cheb_stride  = BASIS_NUM_COMP * BASIS_NUM_QPTS;

  SharedData_Hip data;
  data.t_id_x     = threadIdx.x;
  data.t_id_y     = threadIdx.y;
  data.t_id_z     = threadIdx.z;
  data.t_id       = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x;
  data.slice      = slice + data.t_id_z * slice_stride;
  CeedScalar *s_C = slice + blockDim.z * slice_stride + data.t_id_z * cheb_stride;

  CeedScalar r_X[BASIS_DIM];
  CeedScalar r_U[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_P_1D : 1)];
  CeedScalar r_C[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_Q_1D : 1)];
  CeedScalar r_V[BASIS_NUM_COMP * BASIS_DIM];

  // Load chebyshev_interp_1d into shared memory
  __shared__ CeedScalar s_B[BASIS_P_1D * BASIS_Q_1D];
  LoadMatrix<BASIS_P_1D, BASIS_Q_1D>(data, c_B, s_B);
  __syncthreads();

  // Apply basis element by element
#if CEED_HIP_USE_CHIPSTAR
  // Pad out elements so all threads hit syncthreads()
  const CeedInt elem_loop_bound = (gridDim.x * blockDim.z) * ceil((CeedScalar)1.0 * num_elem / (gridDim.x * blockDim.z));
#else
  const CeedInt elem_loop_bound = num_elem;
#endif

  for (CeedInt e = blockIdx.x * blockDim.z + threadIdx.z; e < elem_loop_bound; e += gridDim.x * blockDim.z) {
    const CeedInt elem           = e % num_elem;
    const CeedInt points_in_elem = points_per_elem[elem];

    if (blockDim.z == 1 && points_in_elem == 0) continue;

    // Map to Chebyshev coefficients in persistent shared memory
    if (BASIS_DIM == 1) {
      ReadElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, d_U, r_U);
      Interp1d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    } else if (BASIS_DIM == 2) {
      ReadElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, d_U, r_U);
      InterpTensor2d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    } else if (BASIS_DIM == 3) {
      ReadElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                       BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, d_U, r_U);
      InterpTensor3d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_U, s_B, r_C);
      StoreChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, r_C, s_C);
    }
    __syncthreads();

    // Map to points
    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < points_in_elem; i += blockDim.x * blockDim.y) {
      ReadPoint<BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_X, r_X);
      if (BASIS_DIM == 1) {
        CeedScalar cheb_dx[BASIS_Q_1D];

        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
        GradAtPoints1d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_dx, r_V);
      } else if (BASIS_DIM == 2) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_dx[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_dy[BASIS_Q_1D];

        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[1], cheb_dy);
        GradAtPoints2d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_x, cheb_dx, cheb_y, cheb_dy, r_V);
      } else if (BASIS_DIM == 3) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_dx[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_dy[BASIS_Q_1D], cheb_z[BASIS_Q_1D], cheb_dz[BASIS_Q_1D];

        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[1], cheb_dy);
        ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[2], cheb_z);
        ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[2], cheb_dz);
        GradAtPoints3d<BASIS_NUM_COMP, BASIS_Q_1D>(s_C, cheb_x, cheb_dx, cheb_y, cheb_dy, cheb_z, cheb_dz, r_V);
      }
      if (e < num_elem) {
        WritePoint<BASIS_NUM_COMP * BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, r_V, d_V);
      }
    }
    __syncthreads();
  }
}

template <bool APPLY_ADD>
inline __device__ void GradTransposeAtPointsCore(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem,
                                                 const CeedScalar *__restrict__ d_X, const CeedScalar *__restrict__ d_U,
                                                 CeedScalar *__restrict__ d_V) {
  extern __shared__ CeedScalar slice[];

  const CeedInt slice_stride = BASIS_T_1D * (BASIS_DIM > 1 ? BASIS_T_1D : 1);
  const CeedInt cheb_stride  = BASIS_NUM_COMP * BASIS_NUM_QPTS;

  SharedData_Hip data;
  data.t_id_x     = threadIdx.x;
  data.t_id_y     = threadIdx.y;
  data.t_id_z     = threadIdx.z;
  data.t_id       = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.y * blockDim.x;
  data.slice      = slice + data.t_id_z * slice_stride;
  CeedScalar *s_C = slice + blockDim.z * slice_stride + data.t_id_z * cheb_stride;

  CeedScalar r_X[BASIS_DIM];
  CeedScalar r_U[BASIS_NUM_COMP * BASIS_DIM];
  CeedScalar r_C[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_Q_1D : 1)];
  CeedScalar r_V[BASIS_NUM_COMP * (BASIS_DIM > 2 ? BASIS_P_1D : 1)];

  // Load chebyshev_interp_1d into shared memory
  __shared__ CeedScalar s_B[BASIS_P_1D * BASIS_Q_1D];
  LoadMatrix<BASIS_P_1D, BASIS_Q_1D>(data, c_B, s_B);
  __syncthreads();

  // Apply basis element by element
#if CEED_HIP_USE_CHIPSTAR
  // Pad out elements so all threads hit syncthreads()
  const CeedInt elem_loop_bound = (gridDim.x * blockDim.z) * ceil((CeedScalar)1.0 * num_elem / (gridDim.x * blockDim.z));
#else
  const CeedInt elem_loop_bound = num_elem;
#endif

  for (CeedInt e = blockIdx.x * blockDim.z + threadIdx.z; e < elem_loop_bound; e += gridDim.x * blockDim.z) {
    const CeedInt elem           = e % num_elem;
    const CeedInt points_in_elem = points_per_elem[elem];

    if (APPLY_ADD && blockDim.z == 1 && points_in_elem == 0) continue;

    // Zero Chebyshev shared memory accumulator
    if (BASIS_DIM == 1) {
      ZeroChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    } else if (BASIS_DIM == 2) {
      ZeroChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    } else if (BASIS_DIM == 3) {
      ZeroChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C);
    }
    __syncthreads();

    // Map from points
    const CeedInt point_block_size = blockDim.x * blockDim.y;
#if defined(BASIS_USE_WARP_REDUCE) && BASIS_USE_WARP_REDUCE
    const CeedInt point_loop_bound = ((points_in_elem + point_block_size - 1) / point_block_size) * point_block_size;

    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < point_loop_bound; i += point_block_size) {
      const bool valid_point = i < points_in_elem;
#else
    for (CeedInt i = threadIdx.x + threadIdx.y * blockDim.x; i < points_in_elem; i += point_block_size) {
      const bool valid_point = true;
#endif
      if (valid_point) {
        ReadPoint<BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_X, r_X);
        ReadPoint<BASIS_NUM_COMP * BASIS_DIM, BASIS_NUM_PTS>(data, elem, i, points_in_elem, 1, num_elem * BASIS_NUM_PTS, BASIS_NUM_PTS, d_U, r_U);
      }
      if (BASIS_DIM == 1) {
        CeedScalar cheb_dx[BASIS_Q_1D];

        if (valid_point) ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
        GradTransposeAtPoints1d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_dx, s_C);
      } else if (BASIS_DIM == 2) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_dx[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_dy[BASIS_Q_1D];

        if (valid_point) {
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
          ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
          ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[1], cheb_dy);
        }
        GradTransposeAtPoints2d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_dx,
                                                                                                           cheb_y, cheb_dy, s_C);
      } else if (BASIS_DIM == 3) {
        CeedScalar cheb_x[BASIS_Q_1D], cheb_dx[BASIS_Q_1D], cheb_y[BASIS_Q_1D], cheb_dy[BASIS_Q_1D], cheb_z[BASIS_Q_1D], cheb_dz[BASIS_Q_1D];

        if (valid_point) {
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[0], cheb_x);
          ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[0], cheb_dx);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[1], cheb_y);
          ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[1], cheb_dy);
          ChebyshevPolynomialsAtPoint<BASIS_Q_1D>(r_X[2], cheb_z);
          ChebyshevDerivativeAtPoint<BASIS_Q_1D>(r_X[2], cheb_dz);
        }
        GradTransposeAtPoints3d<BASIS_NUM_COMP, BASIS_Q_1D, BASIS_USE_WARP_REDUCE, BASIS_SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_dx,
                                                                                                           cheb_y, cheb_dy, cheb_z, cheb_dz, s_C);
      }
    }
    __syncthreads();

    // Map from coefficients
    if (BASIS_DIM == 1) {
      LoadChebShared1d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTranspose1d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided1d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * num_elem, BASIS_P_1D, r_V, d_V);
        }
      }
    } else if (BASIS_DIM == 2) {
      LoadChebShared2d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTransposeTensor2d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided2d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * num_elem, BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        }
      }
    } else if (BASIS_DIM == 3) {
      LoadChebShared3d<BASIS_NUM_COMP, BASIS_Q_1D>(data, s_C, r_C);
      InterpTransposeTensor3d<BASIS_NUM_COMP, BASIS_P_1D, BASIS_Q_1D, BASIS_T_1D>(data, r_C, s_B, r_V);
      if (e < num_elem) {
        if (APPLY_ADD) {
          SumElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                          BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        } else {
          WriteElementStrided3d<BASIS_NUM_COMP, BASIS_P_1D>(data, elem, 1, BASIS_P_1D * BASIS_P_1D * BASIS_P_1D * num_elem,
                                                            BASIS_P_1D * BASIS_P_1D * BASIS_P_1D, r_V, d_V);
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void GradTransposeAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                               const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  GradTransposeAtPointsCore<false>(num_elem, c_B, points_per_elem, d_X, d_U, d_V);
}

extern "C" __launch_bounds__(BASIS_MAX_THREADS_PER_BLOCK, 2) __global__
    void GradTransposeAddAtPoints(const CeedInt num_elem, const CeedScalar *c_B, const CeedInt *points_per_elem, const CeedScalar *__restrict__ d_X,
                                  const CeedScalar *__restrict__ d_U, CeedScalar *__restrict__ d_V) {
  GradTransposeAtPointsCore<true>(num_elem, c_B, points_per_elem, d_X, d_U, d_V);
}
