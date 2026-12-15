// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed
#pragma once

#include <ceed.h>
#include <ceed/backend.h>
#include <ceed/jit-source/cuda/cuda-types.h>
#include <cuda.h>
#include <cuda_runtime.h>

typedef struct {
  bool           use_fallback, use_assembly_fallback;
  CeedInt        dim;
  CeedInt        Q, Q_1d;
  CeedInt        max_P_1d;
  CeedInt        thread_1d;
  CeedInt        point_block_x, point_block_y;
  CeedInt        shared_mem_per_elem, shared_mem_per_elem_assemble_diagonal, shared_mem_per_elem_assemble_full;
  CUmodule       module, module_assemble_full, module_assemble_diagonal, module_assemble_qfunction;
  CUfunction     op, assemble_full, assemble_diagonal, assemble_qfunction;
  FieldsInt_Cuda indices;
  Fields_Cuda    fields;
  Fields_Cuda    B;
  Fields_Cuda    G;
  CeedScalar    *W;
  Points_Cuda    points;

  // Graph capture data
  bool              use_graph;
  bool              warmup_done;
  cudaGraphExec_t   graph_instance;
  const CeedScalar *captured_input_ptr;
  CeedScalar       *captured_output_ptr;
  CeedInt           num_captured_passive_ptrs;
  const void      **captured_passive_ptrs;
} CeedOperator_Cuda_gen;

typedef struct {
  const char *qfunction_name;
  void       *d_c;
} CeedQFunction_Cuda_gen;

CEED_INTERN int CeedQFunctionCreate_Cuda_gen(CeedQFunction qf);

CEED_INTERN int CeedOperatorCreate_Cuda_gen(CeedOperator op);
