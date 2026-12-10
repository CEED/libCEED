// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

/// @file
/// Internal header for HIP shared memory tensor product basis AtPoints templates
#include <ceed/types.h>

//------------------------------------------------------------------------------
// Chebyshev values
//------------------------------------------------------------------------------
template <int Q_1D>
inline __device__ void ChebyshevPolynomialsAtPoint(const CeedScalar x, CeedScalar *chebyshev_x) {
  chebyshev_x[0] = (CeedScalar)1.0;
  chebyshev_x[1] = x;
  for (CeedInt i = 2; i < Q_1D; i++) chebyshev_x[i] = (CeedScalar)2 * x * chebyshev_x[i - 1] - chebyshev_x[i - 2];
}

template <int Q_1D>
inline __device__ void ChebyshevDerivativeAtPoint(const CeedScalar x, CeedScalar *chebyshev_dx) {
  CeedScalar chebyshev_x[2];

  chebyshev_x[0]  = (CeedScalar)1.0;
  chebyshev_x[1]  = (CeedScalar)2.0 * x;
  chebyshev_dx[0] = (CeedScalar)0.0;
  chebyshev_dx[1] = (CeedScalar)1.0;
  for (CeedInt i = 2; i < Q_1D; i++) {
    // dT_i/dx = i * dU_{i-1}/dx
    chebyshev_dx[i]    = i * chebyshev_x[(i + 1) % 2];
    chebyshev_x[i % 2] = (CeedScalar)2 * x * chebyshev_x[(i + 1) % 2] - chebyshev_x[i % 2];
  }
}

//------------------------------------------------------------------------------
// 1D
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 1D interpolate to points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpAtPoints1d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                        CeedScalar *__restrict__ r_V) {
  CeedScalar chebyshev_x[Q_1D];

  for (CeedInt i = 0; i < NUM_COMP; i++) r_V[i] = (CeedScalar)0.0;
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    // Load coefficients
    __syncthreads();
    if (data.t_id_x < Q_1D) data.slice[data.t_id_x] = r_C[comp];
    __syncthreads();
    // Contract x direction
    for (CeedInt i = 0; i < Q_1D; i++) {
      r_V[comp] += chebyshev_x[i] * data.slice[i];
    }
  }
}

//------------------------------------------------------------------------------
// 1D interpolate transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpTransposeAtPoints1d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  CeedScalar chebyshev_x[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    // Clear shared memory
    if (data.t_id_x < Q_1D) data.slice[data.t_id_x] = (CeedScalar)0.0;
    __syncthreads();
    // Contract x direction
    if (p < NUM_POINTS) {
      for (CeedInt i = 0; i < Q_1D; i++) {
        atomicAdd(&data.slice[comp * Q_1D + (i + data.t_id_x) % Q_1D], chebyshev_x[(i + data.t_id_x) % Q_1D] * r_U[comp]);
      }
    }
    // Pull from shared to register
    __syncthreads();
    if (data.t_id_x < Q_1D) r_C[comp] += data.slice[data.t_id_x];
  }
}

//------------------------------------------------------------------------------
// 1D derivatives at points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradAtPoints1d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                      CeedScalar *__restrict__ r_V) {
  CeedScalar chebyshev_x[Q_1D];

  ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
  for (CeedInt i = 0; i < NUM_COMP; i++) r_V[i] = (CeedScalar)0.0;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    __syncthreads();
    // Load coefficients
    if (data.t_id_x < Q_1D) data.slice[data.t_id_x] = r_C[comp];
    __syncthreads();
    // Contract x direction
    for (CeedInt i = 0; i < Q_1D; i++) {
      r_V[comp] += chebyshev_x[i] * data.slice[i];
    }
  }
}

//------------------------------------------------------------------------------
// 1D derivatives transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradTransposeAtPoints1d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  CeedScalar chebyshev_x[Q_1D];

  ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    // Clear shared memory
    if (data.t_id_x < Q_1D) data.slice[data.t_id_x] = (CeedScalar)0.0;
    __syncthreads();
    // Contract x direction
    if (p < NUM_POINTS) {
      for (CeedInt i = 0; i < Q_1D; i++) {
        atomicAdd(&data.slice[comp * Q_1D + (i + data.t_id_x) % Q_1D], chebyshev_x[(i + data.t_id_x) % Q_1D] * r_U[comp]);
      }
    }
    // Pull from shared to register
    __syncthreads();
    if (data.t_id_x < Q_1D) r_C[comp] += data.slice[data.t_id_x];
  }
}

//------------------------------------------------------------------------------
// 2D
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 2D interpolate to points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpAtPoints2d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                        CeedScalar *__restrict__ r_V) {
  for (CeedInt i = 0; i < NUM_COMP; i++) r_V[i] = (CeedScalar)0.0;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Load coefficients
    __syncthreads();
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = r_C[comp];
    __syncthreads();
    // Contract x direction
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
    for (CeedInt i = 0; i < Q_1D; i++) {
      buffer[i] = (CeedScalar)0.0;
      for (CeedInt j = 0; j < Q_1D; j++) {
        buffer[i] += chebyshev_x[j] * data.slice[j + i * Q_1D];
      }
    }
    // Contract y direction
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
    for (CeedInt i = 0; i < Q_1D; i++) {
      r_V[comp] += chebyshev_x[i] * buffer[i];
    }
  }
}

//------------------------------------------------------------------------------
// 2D interpolate transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpTransposeAtPoints2d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Clear shared memory
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = (CeedScalar)0.0;
    __syncthreads();
    // Contract y direction
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
    const CeedScalar r_u = p < NUM_POINTS ? r_U[comp] : (CeedScalar)0.0;

    for (CeedInt i = 0; i < Q_1D; i++) {
      buffer[i] = chebyshev_x[i] * r_u;
    }
    // Contract x direction
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
    for (CeedInt i = 0; i < Q_1D; i++) {
      // Note: shifting to avoid atomic adds
      const CeedInt ii = (i + data.t_id_y) % Q_1D;

      for (CeedInt j = 0; j < Q_1D; j++) {
        const CeedInt jj = (j + data.t_id_x) % Q_1D;

        if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) atomicAdd(&data.slice[jj + ii * Q_1D], chebyshev_x[jj] * buffer[ii]);
      }
    }
    // Pull from shared to register
    __syncthreads();
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) r_C[comp] += data.slice[data.t_id_x + data.t_id_y * Q_1D];
  }
}

//------------------------------------------------------------------------------
// 2D derivatives at points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradAtPoints2d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                      CeedScalar *__restrict__ r_V) {
  for (CeedInt i = 0; i < NUM_COMP * 2; i++) r_V[i] = (CeedScalar)0.0;
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Load coefficients
    __syncthreads();
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = r_C[comp];
    __syncthreads();
    for (CeedInt dim = 0; dim < 2; dim++) {
      // Contract x direction
      if (dim == 0) {
        ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
      } else {
        ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
      }
      for (CeedInt i = 0; i < Q_1D; i++) {
        buffer[i] = (CeedScalar)0.0;
        for (CeedInt j = 0; j < Q_1D; j++) {
          buffer[i] += chebyshev_x[j] * data.slice[j + i * Q_1D];
        }
      }
      // Contract y direction
      if (dim == 1) {
        ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], chebyshev_x);
      } else {
        ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
      }
      for (CeedInt i = 0; i < Q_1D; i++) {
        r_V[comp + dim * NUM_COMP] += chebyshev_x[i] * buffer[i];
      }
    }
  }
}

//------------------------------------------------------------------------------
// 2D derivatives transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradTransposeAtPoints2d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Clear shared memory
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = (CeedScalar)0.0;
    __syncthreads();
    for (CeedInt dim = 0; dim < 2; dim++) {
      // Contract y direction
      if (dim == 1) {
        ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], chebyshev_x);
      } else {
        ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
      }
      const CeedScalar r_u = p < NUM_POINTS ? r_U[comp + dim * NUM_COMP] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        buffer[i] = chebyshev_x[i] * r_u;
      }
      // Contract x direction
      if (dim == 0) {
        ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
      } else {
        ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
      }
      for (CeedInt i = 0; i < Q_1D; i++) {
        // Note: shifting to avoid atomic adds
        const CeedInt ii = (i + data.t_id_y) % Q_1D;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedInt jj = (j + data.t_id_x) % Q_1D;

          if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) atomicAdd(&data.slice[jj + ii * Q_1D], chebyshev_x[jj] * buffer[ii]);
        }
      }
    }
    // Pull from shared to register
    __syncthreads();
    if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) r_C[comp] += data.slice[data.t_id_x + data.t_id_y * Q_1D];
  }
}

//------------------------------------------------------------------------------
// 3D
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 3D interpolate to points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpAtPoints3d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                        CeedScalar *__restrict__ r_V) {
  for (CeedInt i = 0; i < NUM_COMP; i++) r_V[i] = (CeedScalar)0.0;
  for (CeedInt k = 0; k < Q_1D; k++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Get z contraction value
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar z = chebyshev_x[k];

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      // Load coefficients
      __syncthreads();
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = r_C[k + comp * Q_1D];
      __syncthreads();
      // Contract x direction
      ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
      for (CeedInt i = 0; i < Q_1D; i++) {
        buffer[i] = (CeedScalar)0.0;
        for (CeedInt j = 0; j < Q_1D; j++) {
          buffer[i] += chebyshev_x[j] * data.slice[j + i * Q_1D];
        }
      }
      // Contract y and z direction
      ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
      for (CeedInt i = 0; i < Q_1D; i++) {
        r_V[comp] += chebyshev_x[i] * buffer[i] * z;
      }
    }
  }
}

//------------------------------------------------------------------------------
// 3D interpolate transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void InterpTransposeAtPoints3d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                                 const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  for (CeedInt k = 0; k < Q_1D; k++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Get z contraction value
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar z = chebyshev_x[k];

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      // Clear shared memory
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = (CeedScalar)0.0;
      __syncthreads();
      // Contract y and z direction
      ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
      const CeedScalar r_u = p < NUM_POINTS ? r_U[comp] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        buffer[i] = chebyshev_x[i] * r_u * z;
      }
      // Contract x direction
      ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
      for (CeedInt i = 0; i < Q_1D; i++) {
        // Note: shifting to avoid atomic adds
        const CeedInt ii = (i + data.t_id_y) % Q_1D;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedInt jj = (j + data.t_id_x) % Q_1D;

          if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) atomicAdd(&data.slice[jj + ii * Q_1D], chebyshev_x[jj] * buffer[ii]);
        }
      }
      // Pull from shared to register
      __syncthreads();
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) r_C[k + comp * Q_1D] += data.slice[data.t_id_x + data.t_id_y * Q_1D];
    }
  }
}

//------------------------------------------------------------------------------
// 3D derivatives at points
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradAtPoints3d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_C, const CeedScalar *__restrict__ r_X,
                                      CeedScalar *__restrict__ r_V) {
  for (CeedInt i = 0; i < NUM_COMP * 3; i++) r_V[i] = (CeedScalar)0.0;
  for (CeedInt k = 0; k < Q_1D; k++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Get z contraction values
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar z = chebyshev_x[k];

    ChebyshevDerivativeAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar dz = chebyshev_x[k];

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      // Load coefficients
      __syncthreads();
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = r_C[k + comp * Q_1D];
      __syncthreads();
      // Gradient directions
      for (CeedInt dim = 0; dim < 3; dim++) {
        // Contract x direction
        if (dim == 0) {
          ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
        } else {
          ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
        }
        for (CeedInt i = 0; i < Q_1D; i++) {
          buffer[i] = (CeedScalar)0.0;
          for (CeedInt j = 0; j < Q_1D; j++) {
            buffer[i] += chebyshev_x[j] * data.slice[j + i * Q_1D];
          }
        }
        // Contract y and z direction
        if (dim == 1) {
          ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], chebyshev_x);
        } else {
          ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
        }
        const CeedScalar zz = dim == 2 ? dz : z;

        for (CeedInt i = 0; i < Q_1D; i++) {
          r_V[comp + dim * NUM_COMP] += chebyshev_x[i] * buffer[i] * zz;
        }
      }
    }
  }
}

//------------------------------------------------------------------------------
// 3D derivatives transpose
//------------------------------------------------------------------------------
template <int NUM_COMP, int NUM_POINTS, int P_1D, int Q_1D>
inline __device__ void GradTransposeAtPoints3d(SharedData_Hip &data, const CeedInt p, const CeedScalar *__restrict__ r_U,
                                               const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_C) {
  for (CeedInt k = 0; k < Q_1D; k++) {
    CeedScalar buffer[Q_1D];
    CeedScalar chebyshev_x[Q_1D];

    // Get z contraction values
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar z = chebyshev_x[k];

    ChebyshevDerivativeAtPoint<Q_1D>(r_X[2], chebyshev_x);
    const CeedScalar dz = chebyshev_x[k];

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      // Clear shared memory
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) data.slice[data.t_id_x + data.t_id_y * Q_1D] = (CeedScalar)0.0;
      __syncthreads();
      // Gradient directions
      for (CeedInt dim = 0; dim < 3; dim++) {
        // Contract y and z direction
        if (dim == 1) {
          ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], chebyshev_x);
        } else {
          ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], chebyshev_x);
        }
        const CeedScalar zz  = dim == 2 ? dz : z;
        const CeedScalar r_u = p < NUM_POINTS ? r_U[comp + dim * NUM_COMP] : (CeedScalar)0.0;

        for (CeedInt i = 0; i < Q_1D; i++) {
          buffer[i] = chebyshev_x[i] * r_u * zz;
        }
        // Contract x direction
        if (dim == 0) {
          ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], chebyshev_x);
        } else {
          ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], chebyshev_x);
        }
        for (CeedInt i = 0; i < Q_1D; i++) {
          // Note: shifting to avoid atomic adds
          const CeedInt ii = (i + data.t_id_y) % Q_1D;

          for (CeedInt j = 0; j < Q_1D; j++) {
            const CeedInt jj = (j + data.t_id_x) % Q_1D;

            if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) atomicAdd(&data.slice[jj + ii * Q_1D], chebyshev_x[jj] * buffer[ii]);
          }
        }
      }
      // Pull from shared to register
      __syncthreads();
      if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) r_C[k + comp * Q_1D] += data.slice[data.t_id_x + data.t_id_y * Q_1D];
    }
  }
}

//------------------------------------------------------------------------------
// Persistent shared-memory Chebyshev coefficient helpers (barrier-free point loop)
//------------------------------------------------------------------------------

// Wavefront reduction helpers for low-order AtPoints transpose
inline __device__ CeedScalar WarpReduceSumAtPoints(CeedScalar val) {
  for (CeedInt offset = warpSize >> 1; offset > 0; offset >>= 1) {
    val += __shfl_down(val, offset);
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

// 1D helpers
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared1d(SharedData_Hip &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D) {
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[data.t_id_x + comp * Q_1D] = r_C[comp];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared1d(SharedData_Hip &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D) {
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[data.t_id_x + comp * Q_1D] = (CeedScalar)0.0;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared1d(SharedData_Hip &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D) {
    for (CeedInt comp = 0; comp < NUM_COMP; comp++) r_C[comp] = s_C[data.t_id_x + comp * Q_1D];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsSharedPrecomp1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                                     CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

    for (CeedInt i = 0; i < Q_1D; i++) val += cheb_x[i] * s_c_comp[i];
    r_V[comp] = val;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsShared1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_x[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  InterpAtPointsSharedPrecomp1d<NUM_COMP, Q_1D>(s_C, cheb_x, r_V);
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsSharedPrecomp1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_dx,
                                                   CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

    for (CeedInt i = 0; i < Q_1D; i++) val += cheb_dx[i] * s_c_comp[i];
    r_V[comp] = val;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsShared1d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_dx[Q_1D];

  ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
  GradAtPointsSharedPrecomp1d<NUM_COMP, Q_1D>(s_C, cheb_dx, r_V);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsSharedPrecomp1d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                              const CeedScalar *__restrict__ cheb_x, CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = data.t_id_x & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar val = WarpReduceSumAtPoints(valid_point ? cheb_x[i] * r_u : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsShared1d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                       const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_x[Q_1D];

  if (valid_point) ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  InterpTransposeAtPointsSharedPrecomp1d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, s_C);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsSharedPrecomp1d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                            const CeedScalar *__restrict__ cheb_dx, CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = data.t_id_x & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar val = WarpReduceSumAtPoints(valid_point ? cheb_dx[i] * r_u : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsShared1d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                     const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_dx[Q_1D];

  if (valid_point) ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
  GradTransposeAtPointsSharedPrecomp1d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_dx, s_C);
}

// 2D helpers
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared2d(SharedData_Hip &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[idx + comp * Q_1D * Q_1D] = r_C[comp];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared2d(SharedData_Hip &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) s_C[idx + comp * Q_1D * Q_1D] = (CeedScalar)0.0;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared2d(SharedData_Hip &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) r_C[comp] = s_C[idx + comp * Q_1D * Q_1D];
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsSharedPrecomp2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                                     const CeedScalar *__restrict__ cheb_y, CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

    for (CeedInt i = 0; i < Q_1D; i++) {
      CeedScalar row = (CeedScalar)0.0;

      for (CeedInt j = 0; j < Q_1D; j++) row += cheb_x[j] * s_c_comp[j + i * Q_1D];
      val += cheb_y[i] * row;
    }
    r_V[comp] = val;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsShared2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_x[Q_1D], cheb_y[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
  InterpAtPointsSharedPrecomp2d<NUM_COMP, Q_1D>(s_C, cheb_x, cheb_y, r_V);
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsSharedPrecomp2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                                   const CeedScalar *__restrict__ cheb_dx, const CeedScalar *__restrict__ cheb_y,
                                                   const CeedScalar *__restrict__ cheb_dy, CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D;
    CeedScalar        dv_dx = (CeedScalar)0.0, dv_dy = (CeedScalar)0.0;

    for (CeedInt i = 0; i < Q_1D; i++) {
      CeedScalar row_x = (CeedScalar)0.0, row_dx = (CeedScalar)0.0;

      for (CeedInt j = 0; j < Q_1D; j++) {
        const CeedScalar c = s_c_comp[j + i * Q_1D];

        row_dx += cheb_dx[j] * c;
        row_x += cheb_x[j] * c;
      }
      dv_dx += cheb_y[i] * row_dx;
      dv_dy += cheb_dy[i] * row_x;
    }
    r_V[comp + 0 * NUM_COMP] = dv_dx;
    r_V[comp + 1 * NUM_COMP] = dv_dy;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsShared2d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_x[Q_1D], cheb_dx[Q_1D], cheb_y[Q_1D], cheb_dy[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
  ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], cheb_dy);
  GradAtPointsSharedPrecomp2d<NUM_COMP, Q_1D>(s_C, cheb_x, cheb_dx, cheb_y, cheb_dy, r_V);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsSharedPrecomp2d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                              const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_y,
                                                              CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar y_u = valid_point ? cheb_y[i] * r_u : (CeedScalar)0.0;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar val = WarpReduceSumAtPoints(valid_point ? cheb_x[j] * y_u : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsShared2d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                       const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_x[Q_1D], cheb_y[Q_1D];

  if (valid_point) {
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
  }
  InterpTransposeAtPointsSharedPrecomp2d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_y, s_C);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsSharedPrecomp2d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                            const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_dx,
                                                            const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_dy,
                                                            CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D;
      const CeedScalar r_u_x    = valid_point ? r_U[comp + 0 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_y    = valid_point ? r_U[comp + 1 * NUM_COMP] : (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        const CeedScalar y_ux  = valid_point ? cheb_y[i] * r_u_x : (CeedScalar)0.0;
        const CeedScalar dy_uy = valid_point ? cheb_dy[i] * r_u_y : (CeedScalar)0.0;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar val = WarpReduceSumAtPoints(valid_point ? (cheb_dx[j] * y_ux + cheb_x[j] * dy_uy) : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsShared2d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                     const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_x[Q_1D], cheb_dx[Q_1D], cheb_y[Q_1D], cheb_dy[Q_1D];

  if (valid_point) {
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
    ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
    ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], cheb_dy);
  }
  GradTransposeAtPointsSharedPrecomp2d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_dx, cheb_y, cheb_dy,
                                                                                          s_C);
}

// 3D helpers
template <int NUM_COMP, int Q_1D>
inline __device__ void StoreChebShared3d(SharedData_Hip &data, const CeedScalar *__restrict__ r_C, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      for (CeedInt k = 0; k < Q_1D; k++) s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D] = r_C[k + comp * Q_1D];
    }
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void ZeroChebShared3d(SharedData_Hip &data, CeedScalar *__restrict__ s_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      for (CeedInt k = 0; k < Q_1D; k++) s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D] = (CeedScalar)0.0;
    }
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void LoadChebShared3d(SharedData_Hip &data, const CeedScalar *__restrict__ s_C, CeedScalar *__restrict__ r_C) {
  if (data.t_id_x < Q_1D && data.t_id_y < Q_1D) {
    const CeedInt idx = data.t_id_x + data.t_id_y * Q_1D;

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      for (CeedInt k = 0; k < Q_1D; k++) r_C[k + comp * Q_1D] = s_C[idx + (k + comp * Q_1D) * Q_1D * Q_1D];
    }
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsSharedPrecomp3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                                     const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_z,
                                                     CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    CeedScalar        val      = (CeedScalar)0.0;

    for (CeedInt k = 0; k < Q_1D; k++) {
      CeedScalar plane = (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        CeedScalar row = (CeedScalar)0.0;

        for (CeedInt j = 0; j < Q_1D; j++) row += cheb_x[j] * s_c_comp[j + (i + k * Q_1D) * Q_1D];
        plane += cheb_y[i] * row;
      }
      val += cheb_z[k] * plane;
    }
    r_V[comp] = val;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void InterpAtPointsShared3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_x[Q_1D], cheb_y[Q_1D], cheb_z[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], cheb_z);
  InterpAtPointsSharedPrecomp3d<NUM_COMP, Q_1D>(s_C, cheb_x, cheb_y, cheb_z, r_V);
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsSharedPrecomp3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ cheb_x,
                                                   const CeedScalar *__restrict__ cheb_dx, const CeedScalar *__restrict__ cheb_y,
                                                   const CeedScalar *__restrict__ cheb_dy, const CeedScalar *__restrict__ cheb_z,
                                                   const CeedScalar *__restrict__ cheb_dz, CeedScalar *__restrict__ r_V) {
  for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
    const CeedScalar *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
    CeedScalar        dv_dx = (CeedScalar)0.0, dv_dy = (CeedScalar)0.0, dv_dz = (CeedScalar)0.0;

    for (CeedInt k = 0; k < Q_1D; k++) {
      CeedScalar plane_dx = (CeedScalar)0.0, plane_dy = (CeedScalar)0.0, plane_xy = (CeedScalar)0.0;

      for (CeedInt i = 0; i < Q_1D; i++) {
        CeedScalar row_x = (CeedScalar)0.0, row_dx = (CeedScalar)0.0;

        for (CeedInt j = 0; j < Q_1D; j++) {
          const CeedScalar c = s_c_comp[j + (i + k * Q_1D) * Q_1D];

          row_dx += cheb_dx[j] * c;
          row_x += cheb_x[j] * c;
        }
        plane_dx += cheb_y[i] * row_dx;
        plane_dy += cheb_dy[i] * row_x;
        plane_xy += cheb_y[i] * row_x;
      }
      dv_dx += cheb_z[k] * plane_dx;
      dv_dy += cheb_z[k] * plane_dy;
      dv_dz += cheb_dz[k] * plane_xy;
    }
    r_V[comp + 0 * NUM_COMP] = dv_dx;
    r_V[comp + 1 * NUM_COMP] = dv_dy;
    r_V[comp + 2 * NUM_COMP] = dv_dz;
  }
}

template <int NUM_COMP, int Q_1D>
inline __device__ void GradAtPointsShared3d(const CeedScalar *__restrict__ s_C, const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ r_V) {
  CeedScalar cheb_x[Q_1D], cheb_dx[Q_1D], cheb_y[Q_1D], cheb_dy[Q_1D], cheb_z[Q_1D], cheb_dz[Q_1D];

  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
  ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
  ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], cheb_dy);
  ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], cheb_z);
  ChebyshevDerivativeAtPoint<Q_1D>(r_X[2], cheb_dz);
  GradAtPointsSharedPrecomp3d<NUM_COMP, Q_1D>(s_C, cheb_x, cheb_dx, cheb_y, cheb_dy, cheb_z, cheb_dz, r_V);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsSharedPrecomp3d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                              const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_y,
                                                              const CeedScalar *__restrict__ cheb_z, CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
      const CeedScalar r_u      = valid_point ? r_U[comp] : (CeedScalar)0.0;

      for (CeedInt k = 0; k < Q_1D; k++) {
        const CeedScalar z_u = valid_point ? cheb_z[k] * r_u : (CeedScalar)0.0;

        for (CeedInt i = 0; i < Q_1D; i++) {
          const CeedScalar yz_u = valid_point ? cheb_y[i] * z_u : (CeedScalar)0.0;

          for (CeedInt j = 0; j < Q_1D; j++) {
            const CeedScalar val = WarpReduceSumAtPoints(valid_point ? cheb_x[j] * yz_u : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void InterpTransposeAtPointsShared3d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                       const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_x[Q_1D], cheb_y[Q_1D], cheb_z[Q_1D];

  if (valid_point) {
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], cheb_z);
  }
  InterpTransposeAtPointsSharedPrecomp3d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_y, cheb_z, s_C);
}

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsSharedPrecomp3d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                            const CeedScalar *__restrict__ cheb_x, const CeedScalar *__restrict__ cheb_dx,
                                                            const CeedScalar *__restrict__ cheb_y, const CeedScalar *__restrict__ cheb_dy,
                                                            const CeedScalar *__restrict__ cheb_z, const CeedScalar *__restrict__ cheb_dz,
                                                            CeedScalar *__restrict__ s_C) {
  if (USE_WARP_REDUCE) {
    const CeedInt lane_id = (data.t_id_x + data.t_id_y * blockDim.x) & (warpSize - 1);

    for (CeedInt comp = 0; comp < NUM_COMP; comp++) {
      CeedScalar      *s_c_comp = s_C + comp * Q_1D * Q_1D * Q_1D;
      const CeedScalar r_u_x    = valid_point ? r_U[comp + 0 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_y    = valid_point ? r_U[comp + 1 * NUM_COMP] : (CeedScalar)0.0;
      const CeedScalar r_u_z    = valid_point ? r_U[comp + 2 * NUM_COMP] : (CeedScalar)0.0;

      for (CeedInt k = 0; k < Q_1D; k++) {
        const CeedScalar z_ux  = valid_point ? cheb_z[k] * r_u_x : (CeedScalar)0.0;
        const CeedScalar z_uy  = valid_point ? cheb_z[k] * r_u_y : (CeedScalar)0.0;
        const CeedScalar dz_uz = valid_point ? cheb_dz[k] * r_u_z : (CeedScalar)0.0;

        for (CeedInt i = 0; i < Q_1D; i++) {
          const CeedScalar yz_ux  = valid_point ? cheb_y[i] * z_ux : (CeedScalar)0.0;
          const CeedScalar dyz_uy = valid_point ? (cheb_dy[i] * z_uy + cheb_y[i] * dz_uz) : (CeedScalar)0.0;

          for (CeedInt j = 0; j < Q_1D; j++) {
            const CeedScalar val = WarpReduceSumAtPoints(valid_point ? (cheb_dx[j] * yz_ux + cheb_x[j] * dyz_uy) : (CeedScalar)0.0);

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

template <int NUM_COMP, int Q_1D, int USE_WARP_REDUCE = 0, int SINGLE_WARP_ELEM = 0>
inline __device__ void GradTransposeAtPointsShared3d(SharedData_Hip &data, const bool valid_point, const CeedScalar *__restrict__ r_U,
                                                     const CeedScalar *__restrict__ r_X, CeedScalar *__restrict__ s_C) {
  CeedScalar cheb_x[Q_1D], cheb_dx[Q_1D], cheb_y[Q_1D], cheb_dy[Q_1D], cheb_z[Q_1D], cheb_dz[Q_1D];

  if (valid_point) {
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[0], cheb_x);
    ChebyshevDerivativeAtPoint<Q_1D>(r_X[0], cheb_dx);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[1], cheb_y);
    ChebyshevDerivativeAtPoint<Q_1D>(r_X[1], cheb_dy);
    ChebyshevPolynomialsAtPoint<Q_1D>(r_X[2], cheb_z);
    ChebyshevDerivativeAtPoint<Q_1D>(r_X[2], cheb_dz);
  }
  GradTransposeAtPointsSharedPrecomp3d<NUM_COMP, Q_1D, USE_WARP_REDUCE, SINGLE_WARP_ELEM>(data, valid_point, r_U, cheb_x, cheb_dx, cheb_y, cheb_dy,
                                                                                          cheb_z, cheb_dz, s_C);
}
