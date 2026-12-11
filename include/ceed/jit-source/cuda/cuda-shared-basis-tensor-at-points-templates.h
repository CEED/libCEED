// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

/// @file
/// Internal header for CUDA shared memory tensor product basis AtPoints templates
#pragma once

#include <ceed/types.h>

#include "cuda-shared-basis-tensor-templates.h"

//------------------------------------------------------------------------------
// Chebyshev values
//------------------------------------------------------------------------------
template <int Q_1D>
inline __device__ void ChebyshevPolynomialsAtPoint(const CeedScalar x, CeedScalar *chebyshev_x) {
  chebyshev_x[0] = (CeedScalar)1.0;
  chebyshev_x[1] = x;
#pragma unroll
  for (CeedInt i = 2; i < Q_1D; i++) chebyshev_x[i] = (CeedScalar)2.0 * x * chebyshev_x[i - 1] - chebyshev_x[i - 2];
}

template <int Q_1D>
inline __device__ void ChebyshevDerivativeAtPoint(const CeedScalar x, CeedScalar *chebyshev_dx) {
  CeedScalar chebyshev_x[2];

  chebyshev_x[0]  = (CeedScalar)1.0;
  chebyshev_x[1]  = (CeedScalar)2.0 * x;
  chebyshev_dx[0] = (CeedScalar)0.0;
  chebyshev_dx[1] = (CeedScalar)1.0;
#pragma unroll
  for (CeedInt i = 2; i < Q_1D; i++) {
    // dT_i/dx = i * dU_{i-1}/dx
    chebyshev_dx[i] = i * chebyshev_x[(i + 1) % 2];
    if (i < Q_1D - 1) chebyshev_x[i % 2] = (CeedScalar)2.0 * x * chebyshev_x[(i + 1) % 2] - chebyshev_x[i % 2];
  }
}

//------------------------------------------------------------------------------
// Warp reduction helpers for low-order AtPoints transpose
//------------------------------------------------------------------------------
template <int REDUCE_WIDTH>
inline __device__ CeedScalar WarpReduceSumAtPoints(CeedScalar val) {
  if (REDUCE_WIDTH == warpSize) {
#pragma unroll
    for (CeedInt offset = REDUCE_WIDTH / 2; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffffu, val, offset);
  } else {
    const unsigned lane_in_warp = (threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) & 31u;
    const unsigned mask         = ((1u << (REDUCE_WIDTH < 32 ? REDUCE_WIDTH : 1)) - 1u) << (lane_in_warp & ~(unsigned)(REDUCE_WIDTH - 1));
#pragma unroll
    for (CeedInt offset = REDUCE_WIDTH / 2; offset > 0; offset >>= 1) val += __shfl_xor_sync(mask, val, offset, REDUCE_WIDTH);
  }
  return val;
}

template <int SINGLE_WARP_ELEM>
inline __device__ void WarpStoreChebAtPoints(const CeedInt lane_id, CeedScalar *__restrict__ dst, const CeedScalar val) {
  if (lane_id == 0) {
    if (SINGLE_WARP_ELEM) {
      *dst += val;
    } else {
      atomicAdd(dst, val);
    }
  }
}

//------------------------------------------------------------------------------
// 1D
//------------------------------------------------------------------------------
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared1d(SharedData_Cuda &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D) {
#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[data.t_id_x + comp * Q_1D] = r_C[comp];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared1d(SharedData_Cuda &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D) {
#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[data.t_id_x + comp * Q_1D] = (CeedScalar)0.0;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared1d(SharedData_Cuda &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D) {
#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) r_C[comp] = s_C[data.t_id_x + comp * Q_1D];
  }
}

// 1D interpolate to points
template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPoints1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt i = 0; i < Q_1D; i++) val += cheb_x[i] * s_c_comp[i];
    r_V[comp] = val;
  }
}

// 1D derivatives at points
template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPoints1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_dx, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt i = 0; i < Q_1D; i++) val += cheb_dx[i] * s_c_comp[i];
    r_V[comp] = val;
  }
}

// 1D interpolate transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPoints1d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ cheb_x, CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = data.t_id_x & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? cheb_x[i] * r_u : (CeedScalar)0.0);

        WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[i], val);
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D;
    const CeedScalar r_u      = r_U[comp];

    for (CeedInt i = 0; i < Q_1D; i++) {
      const CeedInt ii = (i + data.t_id_x) % Q_1D;

      atomicAdd(&s_c_comp[ii], cheb_x[ii] * r_u);
    }
  }
}

// 1D derivatives transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPoints1d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ cheb_dx, CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = data.t_id_x & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? cheb_dx[i] * r_u : (CeedScalar)0.0);

        WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[i], val);
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D;
    const CeedScalar r_u      = r_U[comp];

    for (CeedInt i = 0; i < Q_1D; i++) {
      const CeedInt ii = (i + data.t_id_x) % Q_1D;

      atomicAdd(&s_c_comp[ii], cheb_dx[ii] * r_u);
    }
  }
}

//------------------------------------------------------------------------------
// 2D
//------------------------------------------------------------------------------
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared2d(SharedData_Cuda &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[idx + comp * Q_1D * Q_1D] = r_C[comp];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared2d(SharedData_Cuda &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[idx + comp * Q_1D * Q_1D] = (CeedScalar)0.0;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared2d(SharedData_Cuda &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) r_C[comp] = s_C[idx + comp * Q_1D * Q_1D];
  }
}

// 2D interpolate to points
template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPoints2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                        const CeedScalar *__restrict__ cheb_y, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt i = 0; i < Q_1D; i++) {
      CeedScalar row = (CeedScalar)0.0;

#pragma unroll
      for (CeedInt j = 0; j < Q_1D; j++) row += cheb_x[j] * s_c_comp[j + i * Q_1D];
      val += cheb_y[i] * row;
    }
    r_V[comp] = val;
  }
}

// 2D derivatives at points
template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPoints2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                      const CeedScalar *__restrict__ cheb_dx, const CeedScalar *__restrict__ cheb_y,
                                      const CeedScalar *__restrict__ cheb_dy, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D;
    CeedScalar        gx       = (CeedScalar)0.0;
    CeedScalar        gy       = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt i = 0; i < Q_1D; i++) {
      CeedScalar row_x  = (CeedScalar)0.0;
      CeedScalar row_dx = (CeedScalar)0.0;

#pragma unroll
      for (CeedInt j = 0; j < Q_1D; j++) {
        const CeedScalar c = s_c_comp[j + i * Q_1D];

        row_x += cheb_x[j] * c;
        row_dx += cheb_dx[j] * c;
      }
      gx += cheb_y[i] * row_dx;
      gy += cheb_dy[i] * row_x;
    }
    r_V[comp + 0 * NUM_COMP] = gx;
    r_V[comp + 1 * NUM_COMP] = gy;
  }
}

// 2D interpolate transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPoints2d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_y,
                                                 CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar y_u = valid_point ? cheb_y[i] * r_u : (CeedScalar)0.0;

#pragma unroll
        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? cheb_x[j] * y_u : (CeedScalar)0.0);

          WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[j + i * Q_1D], val);
        }
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
    const CeedScalar r_u      = r_U[comp];

    for (CeedInt i = 0; i < Q_1D; i++) {
      const CeedInt    ii  = (i + data.t_id_y) % Q_1D;
      const CeedScalar y_u = cheb_y[ii] * r_u;

      for (CeedInt j = 0; j < Q_1D; j++) {
        const CeedInt jj = (j + data.t_id_x) % Q_1D;

        atomicAdd(&s_c_comp[jj + ii * Q_1D], cheb_x[jj] * y_u);
      }
    }
  }
}

// 2D derivatives transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPoints2d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_dx,
                                               const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_dy,
                                               CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
      const CeedScalar r_u_x    = valid_point ? r_U[comp + 0 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_y    = valid_point ? r_U[comp + 1 * NUM_COMP] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar y_ux  = valid_point ? cheb_y[i] * r_u_x : (CeedScalar)0.0;
        const CeedScalar dy_uy = valid_point ? cheb_dy[i] * r_u_y : (CeedScalar)0.0;

#pragma unroll
        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? (cheb_dx[j] * y_ux + cheb_x[j] * dy_uy) : (CeedScalar)0.0);

          WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[j + i * Q_1D], val);
        }
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
    const CeedScalar r_u_x    = r_U[comp + 0 * NUM_COMP];
    const CeedScalar r_u_y    = r_U[comp + 1 * NUM_COMP];

    for (CeedInt i = 0; i < Q_1D; i++) {
      const CeedInt    ii    = (i + data.t_id_y) % Q_1D;
      const CeedScalar y_ux  = cheb_y[ii] * r_u_x;
      const CeedScalar dy_uy = cheb_dy[ii] * r_u_y;

      for (CeedInt j = 0; j < Q_1D; j++) {
        const CeedInt jj = (j + data.t_id_x) % Q_1D;

        atomicAdd(&s_c_comp[jj + ii * Q_1D], cheb_dx[jj] * y_ux + cheb_x[jj] * dy_uy);
      }
    }
  }
}

//------------------------------------------------------------------------------
// 3D
//------------------------------------------------------------------------------
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared3d(SharedData_Cuda &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
#pragma unroll
      for (CeedInt k = 0; k < Q_1D; k++) s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D] = r_C[k + comp * Q_1D];
    }
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared3d(SharedData_Cuda &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
#pragma unroll
      for (CeedInt k = 0; k < Q_1D; k++) s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D] = (CeedScalar)0.0;
    }
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared3d(SharedData_Cuda &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
#pragma unroll
      for (CeedInt k = 0; k < Q_1D; k++) r_C[k + comp * Q_1D] = s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D];
    }
  }
}

// 3D interpolate to points
template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPoints3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                        const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_z, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt k = 0; k < Q_1D; k++) {
      CeedScalar plane = (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        CeedScalar row = (CeedScalar)0.0;

#pragma unroll
        for (CeedInt j = 0; j < Q_1D; j++) row += cheb_x[j] * s_c_comp[j + (i + k * Q_1D) * Q_1D];
        plane += cheb_y[i] * row;
      }
      val += cheb_z[k] * plane;
    }
    r_V[comp] = val;
  }
}

// 3D derivatives at points
template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPoints3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                      const CeedScalar *__restrict__ cheb_dx, const CeedScalar *__restrict__ cheb_y,
                                      const CeedScalar *__restrict__ cheb_dy, const CeedScalar *__restrict__ cheb_z,
                                      const CeedScalar *__restrict__ cheb_dz, CeedScalar *__restrict__ r_V) {
#pragma unroll
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    CeedScalar        gx       = (CeedScalar)0.0;
    CeedScalar        gy       = (CeedScalar)0.0;
    CeedScalar        gz       = (CeedScalar)0.0;

#pragma unroll
    for (CeedInt k = 0; k < Q_1D; k++) {
      CeedScalar plane_x  = (CeedScalar)0.0;
      CeedScalar plane_dx = (CeedScalar)0.0;
      CeedScalar plane_dy = (CeedScalar)0.0;

#pragma unroll
      for (CeedInt i = 0; i < Q_1D; i++) {
        CeedScalar row_x  = (CeedScalar)0.0;
        CeedScalar row_dx = (CeedScalar)0.0;

#pragma unroll
        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar c = s_c_comp[j + (i + k * Q_1D) * Q_1D];

          row_x += cheb_x[j] * c;
          row_dx += cheb_dx[j] * c;
        }
        plane_x += cheb_y[i] * row_x;
        plane_dx += cheb_y[i] * row_dx;
        plane_dy += cheb_dy[i] * row_x;
      }
      gx += cheb_z[k] * plane_dx;
      gy += cheb_z[k] * plane_dy;
      gz += cheb_dz[k] * plane_x;
    }
    r_V[comp + 0 * NUM_COMP] = gx;
    r_V[comp + 1 * NUM_COMP] = gy;
    r_V[comp + 2 * NUM_COMP] = gz;
  }
}

// 3D interpolate transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPoints3d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_y,
                                                 const CeedScalar *__restrict__ cheb_z, CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt k = 0; k < Q_1D; k++) {
        const CeedScalar z_u = valid_point ? cheb_z[k] * r_u : (CeedScalar)0.0;

#pragma unroll
        for (CeedInt i = 0; i < Q_1D; i++) {
          const CeedScalar yz_u = valid_point ? cheb_y[i] * z_u : (CeedScalar)0.0;

#pragma unroll
          for (CeedInt j = 0; j < Q_1D; j++) {
            const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? cheb_x[j] * yz_u : (CeedScalar)0.0);

            WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[j + (i + k * Q_1D) * Q_1D], val);
          }
        }
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    const CeedScalar r_u      = r_U[comp];

    for (CeedInt k = 0; k < Q_1D; k++) {
      const CeedScalar z_u = cheb_z[k] * r_u;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedInt    ii   = (i + data.t_id_y) % Q_1D;
        const CeedScalar yz_u = cheb_y[ii] * z_u;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedInt jj = (j + data.t_id_x) % Q_1D;

          atomicAdd(&s_c_comp[jj + (ii + k * Q_1D) * Q_1D], cheb_x[jj] * yz_u);
        }
      }
    }
  }
}

// 3D derivatives transpose
template <int NUM_COMP, int Q_1D, int WARP_REDUCE_SIZE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPoints3d(SharedData_Cuda &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_dx,
                                               const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_dy,
                                               const CeedScalar *__restrict__ cheb_z, const CeedScalar *__restrict__ cheb_dz,
                                               CeedScalar *__restrict__ s_C) {
  if (WARP_REDUCE_SIZE > 0) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & ((WARP_REDUCE_SIZE > 0 ? WARP_REDUCE_SIZE : 1) - 1);

#pragma unroll
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
      const CeedScalar r_u_x    = valid_point ? r_U[comp + 0 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_y    = valid_point ? r_U[comp + 1 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_z    = valid_point ? r_U[comp + 2 * NUM_COMP] : (CeedScalar)0.0;

#pragma unroll
      for (CeedInt k = 0; k < Q_1D; k++) {
        const CeedScalar z_ux  = valid_point ? cheb_z[k] * r_u_x : (CeedScalar)0.0;
        const CeedScalar z_uy  = valid_point ? cheb_z[k] * r_u_y : (CeedScalar)0.0;
        const CeedScalar dz_uz = valid_point ? cheb_dz[k] * r_u_z : (CeedScalar)0.0;

#pragma unroll
        for (CeedInt i = 0; i < Q_1D; i++) {
          const CeedScalar yz_ux  = valid_point ? cheb_y[i] * z_ux : (CeedScalar)0.0;
          const CeedScalar dyz_uy = valid_point ? (cheb_dy[i] * z_uy + cheb_y[i] * dz_uz) : (CeedScalar)0.0;

#pragma unroll
          for (CeedInt j = 0; j < Q_1D; j++) {
            const CeedScalar val = WarpReduceSumAtPoints<WARP_REDUCE_SIZE>(valid_point ? (cheb_dx[j] * yz_ux + cheb_x[j] * dyz_uy) : (CeedScalar)0.0);

            WarpStoreChebAtPoints<SINGLE_WARP_ELEM>(lane_id, &s_c_comp[j + (i + k * Q_1D) * Q_1D], val);
          }
        }
      }
    }
    return;
  }
  if (!valid_point) return;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    const CeedScalar r_u_x    = r_U[comp + 0 * NUM_COMP];
    const CeedScalar r_u_y    = r_U[comp + 1 * NUM_COMP];
    const CeedScalar r_u_z    = r_U[comp + 2 * NUM_COMP];

    for (CeedInt k = 0; k < Q_1D; k++) {
      const CeedScalar z_ux  = cheb_z[k] * r_u_x;
      const CeedScalar z_uy  = cheb_z[k] * r_u_y;
      const CeedScalar dz_uz = cheb_dz[k] * r_u_z;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedInt    ii     = (i + data.t_id_y) % Q_1D;
        const CeedScalar yz_ux  = cheb_y[ii] * z_ux;
        const CeedScalar dyz_uy = cheb_dy[ii] * z_uy + cheb_y[ii] * dz_uz;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedInt jj = (j + data.t_id_x) % Q_1D;

          atomicAdd(&s_c_comp[jj + (ii + k * Q_1D) * Q_1D], cheb_dx[jj] * yz_ux + cheb_x[jj] * dyz_uy);
        }
      }
    }
  }
}
