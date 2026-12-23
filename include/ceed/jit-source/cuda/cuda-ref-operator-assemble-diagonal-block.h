// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

/// @file
/// Internal header for CUDA operator diagonal assembly for multiple active bases
#include <ceed/types.h>

#if USE_CEEDSIZE
typedef CeedSize IndexType;
#else
typedef CeedInt IndexType;
#endif

//------------------------------------------------------------------------------
// Core code for diagonal assembly
//------------------------------------------------------------------------------
extern "C" __launch_bounds__(BLOCK_SIZE) __global__
    void LinearDiagonalBlock(const CeedInt num_elem, const CeedScalar *B_in, const CeedScalar *B_out,
                             const CeedScalar *__restrict__ assembled_qf_array, CeedScalar *__restrict__ elem_diag_array) {
  const int tid = threadIdx.x;  // Running with P threads

  if (tid >= NUM_NODES) return;

  // Compute the diagonal of B^T D B
  // Each element
  for (IndexType e = blockIdx.x * blockDim.z + threadIdx.z; e < num_elem; e += gridDim.x * blockDim.z) {
    for (IndexType e_out = 0; e_out < NUM_EVAL_MODES_OUT; e_out++) {
      for (IndexType e_in = 0; e_in < NUM_EVAL_MODES_IN; e_in++) {
        // Each component
        for (IndexType comp_out = 0; comp_out < NUM_COMP; comp_out++) {
          // Diagonal only
          const IndexType row     = EVAL_MODE_OFFSETS_IN[e_in] + comp_out;
          const IndexType col     = EVAL_MODE_OFFSETS_OUT[e_out] + comp_out;
          CeedScalar      e_value = 0.;

          for (IndexType q = 0; q < NUM_QPTS; q++) {
            const IndexType  b_out_index = (e_out + q * NUM_EVAL_MODES_OUT) * NUM_NODES + tid;
            const IndexType  b_in_index  = (e_in + q * NUM_EVAL_MODES_IN) * NUM_NODES + tid;
            const CeedScalar qf_value    = assembled_qf_array[((row * TOTAL_NUM_COMP_OUT + col) * num_elem + e) * NUM_QPTS + q];

            e_value += B_out[b_out_index] * qf_value * B_in[b_in_index];
          }
          elem_diag_array[(comp_out * num_elem + e) * NUM_NODES + tid] += e_value;
        }
      }
    }
  }
}
