// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <ceed.h>
#include <ceed/backend.h>
#include <ceed/cuda.h>
#include <ceed/jit-source/cuda/cuda-types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../cuda/ceed-cuda-common.h"
#include "../cuda/ceed-cuda-compile.h"
#include "ceed-cuda-gen-operator-build.h"
#include "ceed-cuda-gen.h"

//------------------------------------------------------------------------------
// Destroy operator
//------------------------------------------------------------------------------
static int CeedOperatorDestroy_Cuda_gen(CeedOperator op) {
  Ceed                   ceed;
  CeedOperator_Cuda_gen *impl;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetData(op, &impl));
  if (impl->module) CeedCallCuda(ceed, cuModuleUnload(impl->module));
  if (impl->module_assemble_full) CeedCallCuda(ceed, cuModuleUnload(impl->module_assemble_full));
  if (impl->module_assemble_diagonal) CeedCallCuda(ceed, cuModuleUnload(impl->module_assemble_diagonal));
  if (impl->module_assemble_qfunction) CeedCallCuda(ceed, cuModuleUnload(impl->module_assemble_qfunction));
  if (impl->points.num_per_elem) CeedCallCuda(ceed, cudaFree((void *)impl->points.num_per_elem));
  if (impl->graph_instance) {
    CeedCallCuda(ceed, cudaGraphExecDestroy(impl->graph_instance));
    impl->graph_instance = NULL;
  }
  impl->captured_input_ptr  = NULL;
  impl->captured_output_ptr = NULL;
  CeedCallBackend(CeedFree(&impl->captured_passive_ptrs));
  CeedCallBackend(CeedFree(&impl));
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

static int Waste(int threads_per_sm, int warp_size, int threads_per_elem, int elems_per_block) {
  int useful_threads_per_block = threads_per_elem * elems_per_block;
  // round up to nearest multiple of warp_size
  int block_size    = CeedDivUpInt(useful_threads_per_block, warp_size) * warp_size;
  int blocks_per_sm = threads_per_sm / block_size;
  return threads_per_sm - useful_threads_per_block * blocks_per_sm;
}

// Choose the least wasteful block size constrained by blocks_per_sm of max_threads_per_block.
//
// The x and y part of block[] contains per-element sizes (specified on input) while the z part is number of elements.
//
// Problem setting: we'd like to make occupancy high with relatively few inactive threads. CUDA (cuOccupancyMaxPotentialBlockSize) can tell us how
// many threads can run.
//
// Note that full occupancy sometimes can't be achieved by one thread block.
// For example, an SM might support 1536 threads in total, but only 1024 within a single thread block.
// So cuOccupancyMaxPotentialBlockSize may suggest a block size of 768 so that two blocks can run, versus one block of 1024 will prevent a second
// block from running. The cuda-gen kernels are pretty heavy with lots of instruction-level parallelism (ILP) so we'll generally be okay with
// relatively low occupancy and smaller thread blocks, but we solve a reasonably general problem here. Empirically, we find that blocks bigger than
// about 256 have higher latency and worse load balancing when the number of elements is modest.
//
// cuda-gen can't choose block sizes arbitrarily; they need to be a multiple of the number of quadrature points (or number of basis functions).
// They also have a lot of __syncthreads(), which is another point against excessively large thread blocks.
// Suppose I have elements with 7x7x7 quadrature points.
// This will loop over the last dimension, so we have 7*7=49 threads per element.
// Suppose we have two elements = 2*49=98 useful threads.
// CUDA schedules in units of full warps (32 threads), so 128 CUDA hardware threads are effectively committed to that block.
// Now suppose cuOccupancyMaxPotentialBlockSize returned 352.
// We can schedule 2 blocks of size 98 (196 useful threads using 256 hardware threads), but not a third block (which would need a total of 384
// hardware threads).
//
// If instead, we had packed 3 elements, we'd have 3*49=147 useful threads occupying 160 slots, and could schedule two blocks.
// Alternatively, we could pack a single block of 7 elements (2*49=343 useful threads) into the 354 slots.
// The latter has the least "waste", but __syncthreads() over-synchronizes and it might not pay off relative to smaller blocks.
static int BlockGridCalculate(CeedInt num_elem, int blocks_per_sm, int max_threads_per_block, int max_threads_z, int warp_size, int block[3],
                              int *grid) {
  const int threads_per_sm   = blocks_per_sm * max_threads_per_block;
  const int threads_per_elem = block[0] * block[1];
  int       elems_per_block  = 1;
  int       waste            = Waste(threads_per_sm, warp_size, threads_per_elem, 1);

  for (int i = 2; i <= CeedIntMin(max_threads_per_block / threads_per_elem, num_elem); i++) {
    int i_waste = Waste(threads_per_sm, warp_size, threads_per_elem, i);

    // We want to minimize waste, but smaller kernels have lower latency and less __syncthreads() overhead so when a larger block size has the same
    // waste as a smaller one, go ahead and prefer the smaller block.
    if (i_waste < waste || (i_waste == waste && threads_per_elem * i <= 128)) {
      elems_per_block = i;
      waste           = i_waste;
    }
  }
  // In low-order elements, threads_per_elem may be sufficiently low to give an elems_per_block greater than allowable for the device, so we must
  // check before setting the z-dimension size of the block.
  block[2] = CeedIntMin(elems_per_block, max_threads_z);
  *grid    = CeedDivUpInt(num_elem, elems_per_block);
  return CEED_ERROR_SUCCESS;
}

static int BlockGridCalculateAtPoints_Cuda_gen(const CeedOperator_Cuda_gen *data, const Ceed_Cuda *cuda_data, CeedInt num_elem, int block[3],
                                               int *grid) {
  const CeedInt threads_per_elem = data->point_block_x * data->point_block_y;
  const CeedInt warp_size        = cuda_data->device_prop.warpSize > 0 ? cuda_data->device_prop.warpSize : 32;

  block[0] = data->point_block_x;
  block[1] = data->point_block_y;
  // Pack multiple elements per block only when a single element does not fill a warp
  block[2] = threads_per_elem < warp_size ? CeedIntMax(warp_size / threads_per_elem, 1) : 1;
  *grid    = CeedDivUpInt(num_elem, block[2]);
  return CEED_ERROR_SUCCESS;
}

// callback for cuOccupancyMaxPotentialBlockSize, providing the amount of dynamic shared memory required for a thread block of size threads.
static size_t dynamicSMemSize(int threads) { return threads * sizeof(CeedScalar); }

//------------------------------------------------------------------------------
// Apply and add to output
//------------------------------------------------------------------------------
static int CeedOperatorApplyAddCore_Cuda_gen(CeedOperator op, CUstream stream, const CeedScalar *input_arr, CeedScalar *output_arr, bool *is_run_good,
                                             CeedRequest *request) {
  bool                    is_at_points, is_tensor;
  Ceed                    ceed;
  Ceed_Cuda              *cuda_data;
  CeedInt                 num_elem, num_input_fields, num_output_fields;
  CeedEvalMode            eval_mode;
  CeedQFunctionField     *qf_input_fields, *qf_output_fields;
  CeedQFunction_Cuda_gen *qf_data;
  CeedQFunction           qf;
  CeedOperatorField      *op_input_fields, *op_output_fields;
  CeedOperator_Cuda_gen  *data;

  // Build the operator kernel
  CeedCallBackend(CeedOperatorBuildKernel_Cuda_gen(op, is_run_good));
  if (!(*is_run_good)) return CEED_ERROR_SUCCESS;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedGetData(ceed, &cuda_data));
  CeedCallBackend(CeedOperatorGetData(op, &data));
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
  CeedCallBackend(CeedOperatorGetNumElements(op, &num_elem));
  CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
  CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

  // Input vectors
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
      data->fields.inputs[i] = NULL;
    } else {
      bool       is_active;
      CeedVector vec;

      // Get input vector
      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      if (is_active) {
        data->fields.inputs[i] = input_arr;
      } else {
        CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->fields.inputs[i]));
      }
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
  }

  // Output vectors
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
      data->fields.outputs[i] = NULL;
    } else {
      bool       is_active;
      CeedVector vec;

      // Get output vector
      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      if (is_active) {
        data->fields.outputs[i] = output_arr;
      } else {
        CeedCallBackend(CeedVectorGetArray(vec, CEED_MEM_DEVICE, &data->fields.outputs[i]));
      }
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
  }

  // Point coordinates, if needed
  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  if (is_at_points) {
    // Coords
    CeedVector vec;

    CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
    CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->points.coords));
    CeedCallBackend(CeedVectorDestroy(&vec));

    // Points per elem
    if (num_elem != data->points.num_elem) {
      CeedInt            *points_per_elem;
      const CeedInt       num_bytes   = num_elem * sizeof(CeedInt);
      CeedElemRestriction rstr_points = NULL;

      data->points.num_elem = num_elem;
      CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
      CeedCallBackend(CeedCalloc(num_elem, &points_per_elem));
      for (CeedInt e = 0; e < num_elem; e++) {
        CeedInt num_points_elem;

        CeedCallBackend(CeedElemRestrictionGetNumPointsInElement(rstr_points, e, &num_points_elem));
        points_per_elem[e] = num_points_elem;
      }
      if (data->points.num_per_elem) CeedCallCuda(ceed, cudaFree((void **)data->points.num_per_elem));
      CeedCallCuda(ceed, cudaMalloc((void **)&data->points.num_per_elem, num_bytes));
      CeedCallCuda(ceed, cudaMemcpy((void *)data->points.num_per_elem, points_per_elem, num_bytes, cudaMemcpyHostToDevice));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
      CeedCallBackend(CeedFree(&points_per_elem));
    }
  }

  // Get context data
  CeedCallBackend(CeedQFunctionGetInnerContextData(qf, CEED_MEM_DEVICE, &qf_data->d_c));

  // Apply operator
  void *opargs[] = {(void *)&num_elem, &qf_data->d_c, &data->indices, &data->fields, &data->B, &data->G, &data->W, &data->points};
  int   max_threads_per_block, min_grid_size, grid;

  CeedCallBackend(CeedOperatorHasTensorBases(op, &is_tensor));
  CeedCallCuda(ceed, cuOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, data->op, dynamicSMemSize, 0, 0x10000));
  int block[3] = {data->thread_1d, ((!is_tensor || data->dim == 1) ? 1 : data->thread_1d), -1};

  if (is_tensor) {
    if (is_at_points && data->point_block_x > 0) {
      CeedCallBackend(BlockGridCalculateAtPoints_Cuda_gen(data, cuda_data, num_elem, block, &grid));
    } else {
      CeedCallBackend(BlockGridCalculate(num_elem, min_grid_size / cuda_data->device_prop.multiProcessorCount, max_threads_per_block,
                                         cuda_data->device_prop.maxThreadsDim[2], cuda_data->device_prop.warpSize, block, &grid));
    }
  } else {
    CeedInt elems_per_block =
        CeedIntMin(cuda_data->device_prop.maxThreadsDim[2], CeedIntMax(CeedIntMin(max_threads_per_block, 512) / data->thread_1d, 1));

    grid     = num_elem / elems_per_block + (num_elem % elems_per_block > 0);
    block[2] = elems_per_block;
  }
  const CeedInt slice_per_elem        = (is_tensor && data->dim > 1) ? (data->thread_1d * data->thread_1d) : data->thread_1d;
  const CeedInt per_elem_shared_bytes = (slice_per_elem + data->shared_mem_per_elem) * sizeof(CeedScalar);
  const CeedInt max_shared_bytes      = cuda_data->device_prop.sharedMemPerBlock > 4096 ? cuda_data->device_prop.sharedMemPerBlock - 4096
                                                                                        : cuda_data->device_prop.sharedMemPerBlock;

  if ((data->shared_mem_per_elem > 0 || data->point_block_x > 0) && block[2] * per_elem_shared_bytes > max_shared_bytes) {
    block[2] = CeedIntMax(max_shared_bytes / per_elem_shared_bytes, 1);
    grid     = CeedDivUpInt(num_elem, block[2]);
  }
  CeedInt shared_mem = block[2] * per_elem_shared_bytes;

  CeedCallBackend(CeedTryRunKernelDimShared_Cuda(ceed, data->op, stream, grid, block[0], block[1], block[2], shared_mem, is_run_good, opargs));

  // Restore input arrays
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
    } else {
      bool       is_active;
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      if (!is_active) CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->fields.inputs[i]));
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
  }

  // Restore output arrays
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
    } else {
      bool       is_active;
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      if (!is_active) CeedCallBackend(CeedVectorRestoreArray(vec, &data->fields.outputs[i]));
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
  }

  // Restore point coordinates, if needed
  if (is_at_points) {
    CeedVector vec;

    CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
    CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->points.coords));
    CeedCallBackend(CeedVectorDestroy(&vec));
  }

  // Restore context data
  CeedCallBackend(CeedQFunctionRestoreInnerContextData(qf, &qf_data->d_c));

  // Cleanup
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  if (!(*is_run_good)) data->use_fallback = true;
  return CEED_ERROR_SUCCESS;
}

static int CeedOperatorApplyAdd_Cuda_gen(CeedOperator op, CeedVector input_vec, CeedVector output_vec, CeedRequest *request) {
  bool                         is_run_good = false;
  const CeedScalar            *input_arr   = NULL;
  CeedScalar                  *output_arr  = NULL;
  enum cudaStreamCaptureStatus capture_status;
  CUstream                     stream_to_use;

  // Try to run kernel
  if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArrayRead(input_vec, CEED_MEM_DEVICE, &input_arr));
  if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArray(output_vec, CEED_MEM_DEVICE, &output_arr));
  CeedCallCuda(CeedOperatorReturnCeed(op), cudaStreamIsCapturing(cudaStreamPerThread, &capture_status));
  stream_to_use = (capture_status != cudaStreamCaptureStatusNone) ? cudaStreamPerThread : NULL;
  CeedCallBackend(CeedOperatorApplyAddCore_Cuda_gen(op, stream_to_use, input_arr, output_arr, &is_run_good, request));
  if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArrayRead(input_vec, &input_arr));
  if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArray(output_vec, &output_arr));

  // Fallback on unsuccessful run
  if (!is_run_good) {
    CeedOperator op_fallback;

    CeedDebug(CeedOperatorReturnCeed(op), "\nFalling back to /gpu/cuda/ref CeedOperator for ApplyAdd\n");
    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedOperatorApplyAdd(op_fallback, input_vec, output_vec, request));
  }
  return CEED_ERROR_SUCCESS;
}

// Push passive inputs, passive outputs, point coordinates, and QFunction context to device before graph replay.
// The kernel arguments captured in the graph hold these device pointers, so the pointers are returned to check if the graph must be rebuilt.
// `ptrs` should be preallocated to be at least sum_{sub operators} (#inputs + #outputs + 2)
static int CeedCompositeRefreshForReplay_Cuda_gen(CeedOperator *sub_operators, CeedInt num_suboperators, CeedInt *num_ptrs, const void **ptrs,
                                                  bool *changed) {
  CeedInt num_ptrs_new = 0;
  *changed             = false;

  for (CeedInt i = 0; i < num_suboperators; i++) {
    bool                is_at_points;
    CeedInt             num_input_fields, num_output_fields;
    CeedOperatorField  *op_input_fields, *op_output_fields;
    CeedQFunction       qf = NULL;
    CeedQFunctionField *qf_input_fields, *qf_output_fields;
    void               *ctx_data = NULL;

    CeedCallBackend(CeedOperatorGetFields(sub_operators[i], &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
    CeedCallBackend(CeedOperatorGetQFunction(sub_operators[i], &qf));
    CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

    for (CeedInt j = 0; j < num_input_fields; j++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) continue;
      {
        const CeedScalar *arr;
        CeedVector        vec;

        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[j], &vec));
        if (vec != CEED_VECTOR_ACTIVE && vec != CEED_VECTOR_NONE) {
          CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &arr));
          if (ptrs[num_ptrs_new] != arr) {
            *changed = true;
            CeedDebug(CeedOperatorReturnCeed(sub_operators[i]),
                      "/gpu/cuda/gen: Graph update required: change in input passive pointer for sub-operator %" CeedInt_FMT ", input %" CeedInt_FMT,
                      i, j);
          }
          ptrs[num_ptrs_new++] = arr;
          CeedCallBackend(CeedVectorRestoreArrayRead(vec, &arr));
        }
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    for (CeedInt j = 0; j < num_output_fields; j++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[j], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) continue;
      {
        CeedScalar *arr;
        CeedVector  vec;

        CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[j], &vec));
        if (vec != CEED_VECTOR_ACTIVE && vec != CEED_VECTOR_NONE) {
          CeedCallBackend(CeedVectorGetArray(vec, CEED_MEM_DEVICE, &arr));
          if (ptrs[num_ptrs_new] != arr) {
            *changed = true;
            CeedDebug(CeedOperatorReturnCeed(sub_operators[i]),
                      "/gpu/cuda/gen: Graph update required: change in output passive pointer for sub-operator %" CeedInt_FMT ", ouput %" CeedInt_FMT,
                      i, j);
          }
          ptrs[num_ptrs_new++] = arr;
          CeedCallBackend(CeedVectorRestoreArray(vec, &arr));
        }
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    CeedCallBackend(CeedOperatorIsAtPoints(sub_operators[i], &is_at_points));
    if (is_at_points) {
      const CeedScalar *arr;
      CeedVector        vec;

      CeedCallBackend(CeedOperatorAtPointsGetPoints(sub_operators[i], NULL, &vec));
      CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &arr));
      if (ptrs[num_ptrs_new] != arr) {
        *changed = true;
        CeedDebug(CeedOperatorReturnCeed(sub_operators[i]),
                  "/gpu/cuda/gen: Graph update required: change in point coordinates for sub-operator %" CeedInt_FMT, i);
      }
      ptrs[num_ptrs_new++] = arr;
      CeedCallBackend(CeedVectorRestoreArrayRead(vec, &arr));
      CeedCallBackend(CeedVectorDestroy(&vec));
    }

    CeedCallBackend(CeedQFunctionGetInnerContextData(qf, CEED_MEM_DEVICE, &ctx_data));
    if (ptrs[num_ptrs_new] != ctx_data) {
      *changed = true;
      CeedDebug(CeedOperatorReturnCeed(sub_operators[i]),
                "/gpu/cuda/gen: Graph update required: change in context data pointer for sub-operator %" CeedInt_FMT, i);
    }
    ptrs[num_ptrs_new++] = ctx_data;
    CeedCallBackend(CeedQFunctionRestoreInnerContextData(qf, &ctx_data));
    CeedCallBackend(CeedQFunctionDestroy(&qf));
  }
  if (num_ptrs_new != *num_ptrs) {
    *changed = true;
    CeedDebug(CeedOperatorReturnCeed(sub_operators[0]),
              "/gpu/cuda/gen: Graph update required: change in number of passive pointers: old=%" CeedInt_FMT ", new=%" CeedInt_FMT, *num_ptrs,
              num_ptrs_new);
  }
  if (*num_ptrs > num_ptrs_new) memset(&ptrs[num_ptrs_new], 0, (*num_ptrs - num_ptrs_new) * sizeof(*ptrs));
  *num_ptrs = num_ptrs_new;
  return CEED_ERROR_SUCCESS;
}

// Composite apply without CUDA graphs.
static int CeedOperatorApplyAddComposite_NoGraph_Cuda_gen(CeedOperator op, CeedVector input_vec, CeedVector output_vec, CeedRequest *request) {
  bool              is_run_good[CEED_COMPOSITE_MAX] = {false}, is_sequential;
  CeedInt           num_suboperators;
  const CeedScalar *input_arr  = NULL;
  CeedScalar       *output_arr = NULL;
  Ceed              ceed;
  CeedOperator     *sub_operators;
  cudaStream_t      streams[CEED_COMPOSITE_MAX] = {NULL};

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorCompositeGetNumSub(op, &num_suboperators));
  CeedCallBackend(CeedOperatorCompositeGetSubList(op, &sub_operators));
  CeedCallBackend(CeedOperatorCompositeIsSequential(op, &is_sequential));
  if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArrayRead(input_vec, CEED_MEM_DEVICE, &input_arr));
  if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArray(output_vec, CEED_MEM_DEVICE, &output_arr));
  if (is_sequential) CeedCallCuda(ceed, cudaStreamCreate(&streams[0]));
  for (CeedInt i = 0; i < num_suboperators; i++) {
    CeedInt num_elem = 0;

    CeedCallBackend(CeedOperatorGetNumElements(sub_operators[i], &num_elem));
    if (num_elem > 0) {
      if (!is_sequential) CeedCallCuda(ceed, cudaStreamCreate(&streams[i]));
      CeedCallBackend(CeedOperatorApplyAddCore_Cuda_gen(sub_operators[i], is_sequential ? streams[0] : streams[i], input_arr, output_arr,
                                                        &is_run_good[i], request));
    }
  }
  CeedCallCuda(ceed, cudaDeviceSynchronize());
  for (CeedInt i = 0; i < num_suboperators; i++) {
    if (streams[i]) CeedCallCuda(ceed, cudaStreamDestroy(streams[i]));
  }
  if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArrayRead(input_vec, &input_arr));
  if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArray(output_vec, &output_arr));

  // Fall back to /gpu/cuda/ref for any sub-operator that couldn't run here
  for (CeedInt i = 0; i < num_suboperators; i++) {
    if (!is_run_good[i]) {
      CeedOperator op_fallback;

      CeedDebug(ceed, "\nFalling back to /gpu/cuda/ref CeedOperator for ApplyAdd\n");
      CeedCallBackend(CeedOperatorGetFallback(sub_operators[i], &op_fallback));
      CeedCallBackend(CeedOperatorApplyAdd(op_fallback, input_vec, output_vec, request));
    }
  }
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

static int CeedOperatorApplyAddComposite_Cuda_gen(CeedOperator op, CeedVector input_vec, CeedVector output_vec, CeedRequest *request) {
  CeedOperator_Cuda_gen *impl;
  CeedOperator          *sub_operators;
  CeedInt                num_suboperators;
  bool                   need_build, need_update = false;

  CeedCallBackend(CeedOperatorCompositeGetNumSub(op, &num_suboperators));
  CeedCallBackend(CeedOperatorCompositeGetSubList(op, &sub_operators));
  CeedCallBackend(CeedOperatorGetData(op, &impl));
  if (!impl->use_graph || (input_vec == CEED_VECTOR_NONE && output_vec == CEED_VECTOR_NONE)) {
    CeedCallBackend(CeedOperatorApplyAddComposite_NoGraph_Cuda_gen(op, input_vec, output_vec, request));
    return CEED_ERROR_SUCCESS;
  }
  if (!impl->warmup_done) {
    CeedCallBackend(CeedOperatorApplyAddComposite_NoGraph_Cuda_gen(op, input_vec, output_vec, request));
    impl->warmup_done = true;
    return CEED_ERROR_SUCCESS;
  }
  need_build = !impl->graph_instance;

  // Refresh device data prior to building/executing graph to prevent needed to copy vectors or qf context during capture
  // Mark graph for update if pointers for active vectors, passive vectors, or QF context data changed
  if (input_vec != CEED_VECTOR_NONE) {
    const CeedScalar *in_arr;

    CeedCallBackend(CeedVectorGetArrayRead(input_vec, CEED_MEM_DEVICE, &in_arr));
    if (!need_build && in_arr != impl->captured_input_ptr) {
      need_update = true;
      CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph update required: change in active input pointer");
    }
    impl->captured_input_ptr = in_arr;
    CeedCallBackend(CeedVectorRestoreArrayRead(input_vec, &in_arr));
  }
  if (output_vec != CEED_VECTOR_NONE) {
    CeedScalar *out_arr;

    CeedCallBackend(CeedVectorGetArray(output_vec, CEED_MEM_DEVICE, &out_arr));
    if (!need_build && out_arr != impl->captured_output_ptr) {
      need_update = true;
      CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph update required: change in active output pointer");
    }
    impl->captured_output_ptr = out_arr;
    CeedCallBackend(CeedVectorRestoreArray(output_vec, &out_arr));
  }
  if (!impl->captured_passive_ptrs) {
    CeedInt max_num_ptrs = 0;

    for (CeedInt i = 0; i < num_suboperators; i++) {
      CeedInt num_input_fields, num_output_fields;

      CeedCallBackend(CeedOperatorGetFields(sub_operators[i], &num_input_fields, NULL, &num_output_fields, NULL));
      max_num_ptrs += num_input_fields + num_output_fields + 2;
    }
    CeedCallBackend(CeedCalloc(max_num_ptrs, &impl->captured_passive_ptrs));
  }
  {
    bool need_passive_update;

    CeedCallBackend(CeedCompositeRefreshForReplay_Cuda_gen(sub_operators, num_suboperators, &impl->num_captured_passive_ptrs,
                                                           impl->captured_passive_ptrs, &need_passive_update));
    if (!need_build && need_passive_update) need_update = true;
  }

  // Only try to update if the GraphExec exists (otherwise we are just building)
  need_update = need_update && impl->graph_instance;

  if (need_build || need_update) {
    const CeedScalar *input_arr      = NULL;
    CeedScalar       *output_arr     = NULL;
    cudaStream_t      capture_stream = cudaStreamPerThread;
    cudaGraph_t       graph          = NULL;
    bool              capture_ok     = true;
    cudaError_t       err;

    CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Capturing graph");
    if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArrayRead(input_vec, CEED_MEM_DEVICE, &input_arr));
    if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorGetArray(output_vec, CEED_MEM_DEVICE, &output_arr));

    err = cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) capture_ok = false;
    if (capture_ok) {
      // Still call EndCapture if capture is invalidated mid-way.
      for (CeedInt i = 0; i < num_suboperators; i++) {
        bool is_run_good = true;

        // Critical: still need to error if this function returns non-zero; we do not know what state the vectors are in and
        // ignoring the error leads to issues at destruction-time (vectors that think there are readers when there are none)
        CeedCallBackend(CeedOperatorApplyAddCore_Cuda_gen(sub_operators[i], capture_stream, input_arr, output_arr, &is_run_good, request));
        if (!is_run_good) {
          capture_ok = false;
          break;
        }
      }
    }
    err = cudaStreamEndCapture(capture_stream, &graph);

    if (capture_ok && (err != cudaSuccess || !graph)) capture_ok = false;
    if (capture_ok) {
      if (need_update) {
        cudaGraphExecUpdateResultInfo update_result_info;

        if ((err = cudaGraphExecUpdate(impl->graph_instance, graph, &update_result_info)) != cudaSuccess ||
            update_result_info.result != cudaGraphExecUpdateSuccess) {
          // LCOV_EXCL_START
          CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph update failure:\n%s\n%s", cudaGetErrorString(err),
                    CeedCudaGetGraphExecUpdateResultInfoString(update_result_info));
          need_build = true;
          // LCOV_EXCL_STOP
        } else {
          CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph updated successfully");
        }
      }
      if (need_build) {
        if (impl->graph_instance) CeedCallCuda(CeedOperatorReturnCeed(op), cudaGraphExecDestroy(impl->graph_instance));
        impl->graph_instance = NULL;
        if ((err = cudaGraphInstantiate(&impl->graph_instance, graph, 0)) != cudaSuccess) {
          // LCOV_EXCL_START
          CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph instantiation failure: %s", cudaGetErrorString(err));
          capture_ok = false;
          // LCOV_EXCL_STOP
        } else {
          CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph instantiated successfully");
        }
      }
    }
    if (graph) CeedCallCuda(CeedOperatorReturnCeed(op), cudaGraphDestroy(graph));

    if (input_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArrayRead(input_vec, &input_arr));
    if (output_vec != CEED_VECTOR_NONE) CeedCallBackend(CeedVectorRestoreArray(output_vec, &output_arr));
    if (!capture_ok) {
      // LCOV_EXCL_START
      CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph capture failure");
      cudaGetLastError();
      CeedCallCuda(CeedOperatorReturnCeed(op), cudaDeviceSynchronize());
      cudaGetLastError();
      impl->captured_input_ptr        = NULL;
      impl->captured_output_ptr       = NULL;
      impl->num_captured_passive_ptrs = 0;
      CeedCallBackend(CeedFree(&impl->captured_passive_ptrs));
      CeedCallBackend(CeedOperatorSetEnableCudaGraph(op, false));
      CeedCallBackend(CeedOperatorApplyAddComposite_NoGraph_Cuda_gen(op, input_vec, output_vec, request));
      return CEED_ERROR_SUCCESS;
      // LCOV_EXCL_STOP
    }
  }
  if (cudaGraphLaunch(impl->graph_instance, NULL) != cudaSuccess) {
    // LCOV_EXCL_START
    CeedDebug(CeedOperatorReturnCeed(op), "/gpu/cuda/gen: Graph launch failure");
    cudaGetLastError();
    CeedCallCuda(CeedOperatorReturnCeed(op), cudaGraphExecDestroy(impl->graph_instance));
    impl->graph_instance            = NULL;
    impl->captured_input_ptr        = NULL;
    impl->captured_output_ptr       = NULL;
    impl->num_captured_passive_ptrs = 0;
    CeedCallBackend(CeedFree(&impl->captured_passive_ptrs));
    CeedCallBackend(CeedOperatorSetEnableCudaGraph(op, false));
    CeedCallBackend(CeedOperatorApplyAddComposite_NoGraph_Cuda_gen(op, input_vec, output_vec, request));
    return CEED_ERROR_SUCCESS;
    // LCOV_EXCL_STOP
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// QFunction assembly
//------------------------------------------------------------------------------
static int CeedOperatorLinearAssembleQFunctionCore_Cuda_gen(CeedOperator op, bool build_objects, CeedVector *assembled, CeedElemRestriction *rstr,
                                                            CeedRequest *request) {
  Ceed                   ceed;
  CeedOperator_Cuda_gen *data;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetData(op, &data));

  // Build the assembly kernel
  if (!data->assemble_qfunction && !data->use_assembly_fallback) {
    bool is_build_good = false;

    CeedCallBackend(CeedOperatorBuildKernel_Cuda_gen(op, &is_build_good));
    if (is_build_good) CeedCallBackend(CeedOperatorBuildKernelLinearAssembleQFunction_Cuda_gen(op, &is_build_good));
    if (!is_build_good) data->use_assembly_fallback = true;
  }

  // Try assembly
  if (!data->use_assembly_fallback) {
    bool                    is_run_good = true;
    Ceed_Cuda              *cuda_data;
    CeedInt                 num_elem, num_input_fields, num_output_fields;
    CeedEvalMode            eval_mode;
    CeedScalar             *assembled_array;
    CeedQFunctionField     *qf_input_fields, *qf_output_fields;
    CeedQFunction_Cuda_gen *qf_data;
    CeedQFunction           qf;
    CeedOperatorField      *op_input_fields, *op_output_fields;

    CeedCallBackend(CeedGetData(ceed, &cuda_data));
    CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
    CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
    CeedCallBackend(CeedOperatorGetNumElements(op, &num_elem));
    CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
    CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

    // Input vectors
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
        data->fields.inputs[i] = NULL;
      } else {
        bool       is_active;
        CeedVector vec;

        // Get input vector
        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (is_active) {
          data->fields.inputs[i] = NULL;
        } else {
          CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->fields.inputs[i]));
        }
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Get context data
    CeedCallBackend(CeedQFunctionGetInnerContextData(qf, CEED_MEM_DEVICE, &qf_data->d_c));

    // Build objects if needed
    if (build_objects) {
      CeedInt qf_size_in = 0, qf_size_out = 0, Q;

      // Count number of active input fields
      {
        for (CeedInt i = 0; i < num_input_fields; i++) {
          CeedInt    field_size;
          CeedVector vec;

          // Get input vector
          CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
          // Check if active input
          if (vec == CEED_VECTOR_ACTIVE) {
            CeedCallBackend(CeedQFunctionFieldGetSize(qf_input_fields[i], &field_size));
            qf_size_in += field_size;
          }
          CeedCallBackend(CeedVectorDestroy(&vec));
        }
        CeedCheck(qf_size_in > 0, ceed, CEED_ERROR_BACKEND, "Cannot assemble QFunction without active inputs and outputs");
      }

      // Count number of active output fields
      {
        for (CeedInt i = 0; i < num_output_fields; i++) {
          CeedInt    field_size;
          CeedVector vec;

          // Get output vector
          CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
          // Check if active output
          if (vec == CEED_VECTOR_ACTIVE) {
            CeedCallBackend(CeedQFunctionFieldGetSize(qf_output_fields[i], &field_size));
            qf_size_out += field_size;
          }
          CeedCallBackend(CeedVectorDestroy(&vec));
        }
        CeedCheck(qf_size_out > 0, ceed, CEED_ERROR_BACKEND, "Cannot assemble QFunction without active inputs and outputs");
      }
      CeedCallBackend(CeedOperatorGetNumQuadraturePoints(op, &Q));

      // Actually build objects now
      const CeedSize l_size     = (CeedSize)num_elem * Q * qf_size_in * qf_size_out;
      CeedInt        strides[3] = {1, num_elem * Q, Q}; /* *NOPAD* */

      // Create output restriction
      CeedCallBackend(CeedElemRestrictionCreateStrided(ceed, num_elem, Q, qf_size_in * qf_size_out,
                                                       (CeedSize)qf_size_in * (CeedSize)qf_size_out * (CeedSize)num_elem * (CeedSize)Q, strides,
                                                       rstr));
      // Create assembled vector
      CeedCallBackend(CeedVectorCreate(ceed, l_size, assembled));
    }

    // Assembly array
    CeedCallBackend(CeedVectorGetArrayWrite(*assembled, CEED_MEM_DEVICE, &assembled_array));

    // Assemble QFunction
    void *opargs[] = {(void *)&num_elem, &qf_data->d_c, &data->indices, &data->fields, &data->B, &data->G, &data->W, &data->points, &assembled_array};
    bool  is_tensor;
    int   max_threads_per_block, min_grid_size, grid;

    CeedCallBackend(CeedOperatorHasTensorBases(op, &is_tensor));
    CeedCallCuda(ceed, cuOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, data->op, dynamicSMemSize, 0, 0x10000));
    int block[3] = {data->thread_1d, ((!is_tensor || data->dim == 1) ? 1 : data->thread_1d), -1};

    if (is_tensor) {
      CeedCallBackend(BlockGridCalculate(num_elem, min_grid_size / cuda_data->device_prop.multiProcessorCount, max_threads_per_block,
                                         cuda_data->device_prop.maxThreadsDim[2], cuda_data->device_prop.warpSize, block, &grid));
    } else {
      CeedInt elems_per_block =
          CeedIntMin(cuda_data->device_prop.maxThreadsDim[2], CeedIntMax(CeedIntMin(max_threads_per_block, 512) / data->thread_1d, 1));

      grid     = num_elem / elems_per_block + (num_elem % elems_per_block > 0);
      block[2] = elems_per_block;
    }
    CeedInt shared_mem = block[0] * block[1] * block[2] * sizeof(CeedScalar);

    CeedCallBackend(CeedTryRunKernelDimShared_Cuda(ceed, data->assemble_qfunction, NULL, grid, block[0], block[1], block[2], shared_mem, &is_run_good,
                                                   opargs));
    CeedCallCuda(ceed, cudaDeviceSynchronize());

    // Restore input arrays
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
      } else {
        bool       is_active;
        CeedVector vec;

        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (!is_active) CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->fields.inputs[i]));
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Restore context data
    CeedCallBackend(CeedQFunctionRestoreInnerContextData(qf, &qf_data->d_c));

    // Restore assembly array
    CeedCallBackend(CeedVectorRestoreArray(*assembled, &assembled_array));

    // Cleanup
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    if (!is_run_good) {
      data->use_assembly_fallback = true;
      if (build_objects) {
        CeedCallBackend(CeedVectorDestroy(assembled));
        CeedCallBackend(CeedElemRestrictionDestroy(rstr));
      }
    }
  }
  CeedCallBackend(CeedDestroy(&ceed));

  // Fallback, if needed
  if (data->use_assembly_fallback) {
    CeedOperator op_fallback;

    CeedDebug(CeedOperatorReturnCeed(op), "\nFalling back to /gpu/cuda/ref CeedOperator for LinearAssemblyQFunction\n");
    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedOperatorLinearAssembleQFunctionBuildOrUpdateFallback(op_fallback, build_objects, assembled, rstr, request));
    return CEED_ERROR_SUCCESS;
  }
  return CEED_ERROR_SUCCESS;
}

static int CeedOperatorLinearAssembleQFunction_Cuda_gen(CeedOperator op, CeedVector *assembled, CeedElemRestriction *rstr, CeedRequest *request) {
  CeedCallBackend(CeedOperatorLinearAssembleQFunctionCore_Cuda_gen(op, true, assembled, rstr, request));
  return CEED_ERROR_SUCCESS;
}

static int CeedOperatorLinearAssembleQFunctionUpdate_Cuda_gen(CeedOperator op, CeedVector assembled, CeedElemRestriction rstr, CeedRequest *request) {
  CeedCallBackend(CeedOperatorLinearAssembleQFunctionCore_Cuda_gen(op, false, &assembled, &rstr, request));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// AtPoints diagonal assembly
//------------------------------------------------------------------------------
static int CeedOperatorLinearAssembleAddDiagonalAtPoints_Cuda_gen(CeedOperator op, CeedVector assembled, CeedRequest *request) {
  Ceed                   ceed;
  CeedOperator_Cuda_gen *data;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetData(op, &data));

  // Build the assembly kernel
  if (!data->assemble_diagonal && !data->use_assembly_fallback) {
    bool                     is_build_good = false;
    CeedInt                  num_active_bases_in, num_active_bases_out;
    CeedOperatorAssemblyData assembly_data;

    CeedCallBackend(CeedOperatorGetOperatorAssemblyData(op, &assembly_data));
    CeedCallBackend(CeedOperatorAssemblyDataGetEvalModes(assembly_data, &num_active_bases_in, NULL, NULL, NULL, &num_active_bases_out, NULL, NULL,
                                                         NULL, NULL));
    if (num_active_bases_in == num_active_bases_out) {
      CeedCallBackend(CeedOperatorBuildKernel_Cuda_gen(op, &is_build_good));
      if (is_build_good) CeedCallBackend(CeedOperatorBuildKernelDiagonalAssemblyAtPoints_Cuda_gen(op, &is_build_good));
    }
    if (!is_build_good) data->use_assembly_fallback = true;
  }

  // Try assembly
  if (!data->use_assembly_fallback) {
    bool                    is_run_good = true;
    Ceed_Cuda              *cuda_data;
    CeedInt                 num_elem, num_input_fields, num_output_fields;
    CeedEvalMode            eval_mode;
    CeedScalar             *assembled_array;
    CeedQFunctionField     *qf_input_fields, *qf_output_fields;
    CeedQFunction_Cuda_gen *qf_data;
    CeedQFunction           qf;
    CeedOperatorField      *op_input_fields, *op_output_fields;

    CeedCallBackend(CeedGetData(ceed, &cuda_data));
    CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
    CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
    CeedCallBackend(CeedOperatorGetNumElements(op, &num_elem));
    CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
    CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

    // Input vectors
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
        data->fields.inputs[i] = NULL;
      } else {
        bool       is_active;
        CeedVector vec;

        // Get input vector
        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (is_active) {
          data->fields.inputs[i] = NULL;
        } else {
          CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->fields.inputs[i]));
        }
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Point coordinates
    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
      CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->points.coords));
      CeedCallBackend(CeedVectorDestroy(&vec));

      // Points per elem
      if (num_elem != data->points.num_elem) {
        CeedInt            *points_per_elem;
        const CeedInt       num_bytes   = num_elem * sizeof(CeedInt);
        CeedElemRestriction rstr_points = NULL;

        data->points.num_elem = num_elem;
        CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
        CeedCallBackend(CeedCalloc(num_elem, &points_per_elem));
        for (CeedInt e = 0; e < num_elem; e++) {
          CeedInt num_points_elem;

          CeedCallBackend(CeedElemRestrictionGetNumPointsInElement(rstr_points, e, &num_points_elem));
          points_per_elem[e] = num_points_elem;
        }
        if (data->points.num_per_elem) CeedCallCuda(ceed, cudaFree((void **)data->points.num_per_elem));
        CeedCallCuda(ceed, cudaMalloc((void **)&data->points.num_per_elem, num_bytes));
        CeedCallCuda(ceed, cudaMemcpy((void *)data->points.num_per_elem, points_per_elem, num_bytes, cudaMemcpyHostToDevice));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
        CeedCallBackend(CeedFree(&points_per_elem));
      }
    }

    // Get context data
    CeedCallBackend(CeedQFunctionGetInnerContextData(qf, CEED_MEM_DEVICE, &qf_data->d_c));

    // Assembly array
    CeedCallBackend(CeedVectorGetArray(assembled, CEED_MEM_DEVICE, &assembled_array));

    // Assemble diagonal
    void *opargs[] = {(void *)&num_elem, &qf_data->d_c, &data->indices, &data->fields, &data->B, &data->G, &data->W, &data->points, &assembled_array};
    int   max_threads_per_block, min_grid_size, grid;

    CeedCallCuda(ceed, cuOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, data->op, dynamicSMemSize, 0, 0x10000));
    int block[3] = {data->thread_1d, (data->dim == 1 ? 1 : data->thread_1d), -1};

    if (data->point_block_x > 0) {
      CeedCallBackend(BlockGridCalculateAtPoints_Cuda_gen(data, cuda_data, num_elem, block, &grid));
    } else {
      CeedCallBackend(BlockGridCalculate(num_elem, min_grid_size / cuda_data->device_prop.multiProcessorCount, 1,
                                         cuda_data->device_prop.maxThreadsDim[2], cuda_data->device_prop.warpSize, block, &grid));
    }
    const CeedInt slice_per_elem        = data->dim > 1 ? (data->thread_1d * data->thread_1d) : data->thread_1d;
    const CeedInt per_elem_shared_bytes = (slice_per_elem + data->shared_mem_per_elem) * sizeof(CeedScalar);
    const CeedInt max_shared_bytes      = cuda_data->device_prop.sharedMemPerBlock > 4096 ? cuda_data->device_prop.sharedMemPerBlock - 4096
                                                                                          : cuda_data->device_prop.sharedMemPerBlock;

    if ((data->shared_mem_per_elem > 0 || data->point_block_x > 0) && block[2] * per_elem_shared_bytes > max_shared_bytes) {
      block[2] = CeedIntMax(max_shared_bytes / per_elem_shared_bytes, 1);
      grid     = CeedDivUpInt(num_elem, block[2]);
    }
    CeedInt shared_mem = block[2] * per_elem_shared_bytes;

    CeedCallBackend(CeedTryRunKernelDimShared_Cuda(ceed, data->assemble_diagonal, NULL, grid, block[0], block[1], block[2], shared_mem, &is_run_good,
                                                   opargs));
    CeedCallCuda(ceed, cudaDeviceSynchronize());

    // Restore input arrays
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
      } else {
        bool       is_active;
        CeedVector vec;

        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (!is_active) CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->fields.inputs[i]));
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Restore point coordinates
    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
      CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->points.coords));
      CeedCallBackend(CeedVectorDestroy(&vec));
    }

    // Restore context data
    CeedCallBackend(CeedQFunctionRestoreInnerContextData(qf, &qf_data->d_c));

    // Restore assembly array
    CeedCallBackend(CeedVectorRestoreArray(assembled, &assembled_array));

    // Cleanup
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    if (!is_run_good) data->use_assembly_fallback = true;
  }
  CeedCallBackend(CeedDestroy(&ceed));

  // Fallback, if needed
  if (data->use_assembly_fallback) {
    CeedOperator op_fallback;

    CeedDebug(CeedOperatorReturnCeed(op), "\nFalling back to /gpu/cuda/ref CeedOperator for AtPoints LinearAssembleAddDiagonal\n");
    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedOperatorLinearAssembleAddDiagonal(op_fallback, assembled, request));
    return CEED_ERROR_SUCCESS;
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// AtPoints full assembly
//------------------------------------------------------------------------------
static int CeedOperatorAssembleSingleAtPoints_Cuda_gen(CeedOperator op, CeedInt offset, CeedVector assembled) {
  Ceed                   ceed;
  CeedOperator_Cuda_gen *data;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetData(op, &data));

  // Build the assembly kernel
  if (!data->assemble_full && !data->use_assembly_fallback) {
    bool                     is_build_good = false;
    CeedInt                  num_active_bases_in, num_active_bases_out;
    CeedOperatorAssemblyData assembly_data;

    CeedCallBackend(CeedOperatorGetOperatorAssemblyData(op, &assembly_data));
    CeedCallBackend(CeedOperatorAssemblyDataGetEvalModes(assembly_data, &num_active_bases_in, NULL, NULL, NULL, &num_active_bases_out, NULL, NULL,
                                                         NULL, NULL));
    if (num_active_bases_in == num_active_bases_out) {
      CeedCallBackend(CeedOperatorBuildKernel_Cuda_gen(op, &is_build_good));
      if (is_build_good) CeedCallBackend(CeedOperatorBuildKernelFullAssemblyAtPoints_Cuda_gen(op, &is_build_good));
    }
    if (!is_build_good) data->use_assembly_fallback = true;
  }

  // Try assembly
  if (!data->use_assembly_fallback) {
    bool                    is_run_good = true;
    Ceed_Cuda              *cuda_data;
    CeedInt                 num_elem, num_input_fields, num_output_fields;
    CeedEvalMode            eval_mode;
    CeedScalar             *assembled_array;
    CeedQFunctionField     *qf_input_fields, *qf_output_fields;
    CeedQFunction_Cuda_gen *qf_data;
    CeedQFunction           qf;
    CeedOperatorField      *op_input_fields, *op_output_fields;

    CeedCallBackend(CeedGetData(ceed, &cuda_data));
    CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
    CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
    CeedCallBackend(CeedOperatorGetNumElements(op, &num_elem));
    CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
    CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

    // Input vectors
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
        data->fields.inputs[i] = NULL;
      } else {
        bool       is_active;
        CeedVector vec;

        // Get input vector
        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (is_active) {
          data->fields.inputs[i] = NULL;
        } else {
          CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->fields.inputs[i]));
        }
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Point coordinates
    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
      CeedCallBackend(CeedVectorGetArrayRead(vec, CEED_MEM_DEVICE, &data->points.coords));
      CeedCallBackend(CeedVectorDestroy(&vec));

      // Points per elem
      if (num_elem != data->points.num_elem) {
        CeedInt            *points_per_elem;
        const CeedInt       num_bytes   = num_elem * sizeof(CeedInt);
        CeedElemRestriction rstr_points = NULL;

        data->points.num_elem = num_elem;
        CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
        CeedCallBackend(CeedCalloc(num_elem, &points_per_elem));
        for (CeedInt e = 0; e < num_elem; e++) {
          CeedInt num_points_elem;

          CeedCallBackend(CeedElemRestrictionGetNumPointsInElement(rstr_points, e, &num_points_elem));
          points_per_elem[e] = num_points_elem;
        }
        if (data->points.num_per_elem) CeedCallCuda(ceed, cudaFree((void **)data->points.num_per_elem));
        CeedCallCuda(ceed, cudaMalloc((void **)&data->points.num_per_elem, num_bytes));
        CeedCallCuda(ceed, cudaMemcpy((void *)data->points.num_per_elem, points_per_elem, num_bytes, cudaMemcpyHostToDevice));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
        CeedCallBackend(CeedFree(&points_per_elem));
      }
    }

    // Get context data
    CeedCallBackend(CeedQFunctionGetInnerContextData(qf, CEED_MEM_DEVICE, &qf_data->d_c));

    // Assembly array
    CeedCallBackend(CeedVectorGetArray(assembled, CEED_MEM_DEVICE, &assembled_array));
    CeedScalar *assembled_offset_array = &assembled_array[offset];

    // Assemble diagonal
    void *opargs[] = {(void *)&num_elem, &qf_data->d_c, &data->indices, &data->fields,          &data->B,
                      &data->G,          &data->W,      &data->points,  &assembled_offset_array};
    int   max_threads_per_block, min_grid_size, grid;

    CeedCallCuda(ceed, cuOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, data->op, dynamicSMemSize, 0, 0x10000));
    int block[3] = {data->thread_1d, (data->dim == 1 ? 1 : data->thread_1d), -1};

    if (data->point_block_x > 0) {
      CeedCallBackend(BlockGridCalculateAtPoints_Cuda_gen(data, cuda_data, num_elem, block, &grid));
    } else {
      CeedCallBackend(BlockGridCalculate(num_elem, min_grid_size / cuda_data->device_prop.multiProcessorCount, 1,
                                         cuda_data->device_prop.maxThreadsDim[2], cuda_data->device_prop.warpSize, block, &grid));
    }
    const CeedInt slice_per_elem        = data->dim > 1 ? (data->thread_1d * data->thread_1d) : data->thread_1d;
    const CeedInt per_elem_shared_bytes = (slice_per_elem + data->shared_mem_per_elem) * sizeof(CeedScalar);
    const CeedInt max_shared_bytes      = cuda_data->device_prop.sharedMemPerBlock > 4096 ? cuda_data->device_prop.sharedMemPerBlock - 4096
                                                                                          : cuda_data->device_prop.sharedMemPerBlock;

    if ((data->shared_mem_per_elem > 0 || data->point_block_x > 0) && block[2] * per_elem_shared_bytes > max_shared_bytes) {
      block[2] = CeedIntMax(max_shared_bytes / per_elem_shared_bytes, 1);
      grid     = CeedDivUpInt(num_elem, block[2]);
    }
    CeedInt shared_mem = block[2] * per_elem_shared_bytes;

    CeedCallBackend(CeedTryRunKernelDimShared_Cuda(ceed, data->assemble_full, NULL, grid, block[0], block[1], block[2], shared_mem, &is_run_good,
                                                   opargs));
    CeedCallCuda(ceed, cudaDeviceSynchronize());

    // Restore input arrays
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_WEIGHT) {  // Skip
      } else {
        bool       is_active;
        CeedVector vec;

        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec));
        is_active = vec == CEED_VECTOR_ACTIVE;
        if (!is_active) CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->fields.inputs[i]));
        CeedCallBackend(CeedVectorDestroy(&vec));
      }
    }

    // Restore point coordinates
    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorAtPointsGetPoints(op, NULL, &vec));
      CeedCallBackend(CeedVectorRestoreArrayRead(vec, &data->points.coords));
      CeedCallBackend(CeedVectorDestroy(&vec));
    }

    // Restore context data
    CeedCallBackend(CeedQFunctionRestoreInnerContextData(qf, &qf_data->d_c));

    // Restore assembly array
    CeedCallBackend(CeedVectorRestoreArray(assembled, &assembled_array));

    // Cleanup
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    if (!is_run_good) data->use_assembly_fallback = true;
  }
  CeedCallBackend(CeedDestroy(&ceed));

  // Fallback, if needed
  if (data->use_assembly_fallback) {
    CeedOperator op_fallback;

    CeedDebug(CeedOperatorReturnCeed(op), "\nFalling back to /gpu/cuda/ref CeedOperator for AtPoints SingleOperatorAssemble\n");
    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedOperatorAssembleSingle(op_fallback, offset, assembled));
    return CEED_ERROR_SUCCESS;
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Set CUDA Graph use
//------------------------------------------------------------------------------
static int CeedOperatorSetEnableCudaGraph_Cuda_gen(CeedOperator op, bool enable_graph) {
  CeedOperator_Cuda_gen *impl;

  CeedCallBackend(CeedOperatorGetData(op, &impl));
  impl->use_graph = enable_graph;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Create operator
//------------------------------------------------------------------------------
int CeedOperatorCreate_Cuda_gen(CeedOperator op) {
  bool                   is_composite, is_at_points;
  Ceed                   ceed;
  CeedOperator_Cuda_gen *impl;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedCalloc(1, &impl));
  CeedCallBackend(CeedOperatorSetData(op, impl));
  CeedCallBackend(CeedOperatorIsComposite(op, &is_composite));
  if (is_composite) {
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "ApplyAddComposite", CeedOperatorApplyAddComposite_Cuda_gen));
  } else {
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "ApplyAdd", CeedOperatorApplyAdd_Cuda_gen));
  }
  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  if (is_at_points) {
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "LinearAssembleAddDiagonal",
                                           CeedOperatorLinearAssembleAddDiagonalAtPoints_Cuda_gen));
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "LinearAssembleSingle", CeedOperatorAssembleSingleAtPoints_Cuda_gen));
  }
  if (!is_at_points) {
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "LinearAssembleQFunction", CeedOperatorLinearAssembleQFunction_Cuda_gen));
    CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "LinearAssembleQFunctionUpdate",
                                           CeedOperatorLinearAssembleQFunctionUpdate_Cuda_gen));
  }
  CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "SetEnableCudaGraph", CeedOperatorSetEnableCudaGraph_Cuda_gen));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "Destroy", CeedOperatorDestroy_Cuda_gen));

  {
    bool enable_graph;

    CeedCallBackend(CeedGetCudaEnableGraph(ceed, &enable_graph));
    CeedCallBackend(CeedOperatorSetEnableCudaGraph(op, enable_graph));
  }

  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
