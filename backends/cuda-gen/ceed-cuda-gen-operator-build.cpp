// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#define CEED_DEBUG_COLOR 12

#include <ceed.h>
#include <ceed/backend.h>
#include <ceed/jit-tools.h>
#include <ceed/gen-tools.hpp>
#include <cuda_runtime.h>

#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

#include "../cuda-ref/ceed-cuda-ref.h"
#include "../cuda-shared/ceed-cuda-shared.h"
#include "../cuda/ceed-cuda-common.h"
#include "../cuda/ceed-cuda-compile.h"
#include "ceed-cuda-gen.h"

struct FieldReuse_Cuda {
  CeedInt      index;
  bool         is_input;
  CeedEvalMode eval_mode;
};

//------------------------------------------------------------------------------
// Determine type of operator
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelData_Cuda_gen(Ceed ceed, CeedInt num_input_fields, CeedOperatorField *op_input_fields,
                                                CeedQFunctionField *qf_input_fields, CeedInt num_output_fields, CeedOperatorField *op_output_fields,
                                                CeedQFunctionField *qf_output_fields, CeedInt *max_P, CeedInt *max_P_1d, CeedInt *Q, CeedInt *Q_1d,
                                                CeedInt *max_dim, bool *is_all_tensor, bool *use_3d_slices) {
  // Check if all are tensor
  *is_all_tensor = true;
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedBasis basis;

    CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
    if (basis != CEED_BASIS_NONE) {
      bool is_field_tensor;

      CeedCallBackend(CeedBasisIsTensor(basis, &is_field_tensor));
      *is_all_tensor = *is_all_tensor && is_field_tensor;
    }
    CeedCallBackend(CeedBasisDestroy(&basis));
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedBasis basis;

    CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
    if (basis != CEED_BASIS_NONE) {
      bool is_field_tensor;

      CeedCallBackend(CeedBasisIsTensor(basis, &is_field_tensor));
      *is_all_tensor = *is_all_tensor && is_field_tensor;
    }
    CeedCallBackend(CeedBasisDestroy(&basis));
  }

  // Find max_P, max_P_1d, Q, and Q_1d
  bool is_all_3d = true;

  *max_P    = 0;
  *max_P_1d = 0;
  *Q        = 0;
  *Q_1d     = 0;
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedBasis basis;

    CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
    if (basis != CEED_BASIS_NONE) {
      bool    is_field_tensor;
      CeedInt field_dim = 0, field_P = 0, field_P_1d = 0, field_Q = 0, field_Q_1d = 0;

      // Check if 3D
      CeedCallBackend(CeedBasisGetDimension(basis, &field_dim));
      is_all_3d = is_all_3d && (field_dim == 3);
      *max_dim  = CeedIntMax(*max_dim, field_dim);

      // Collect P, P_1d, Q, and Q_1d
      CeedCallBackend(CeedBasisGetNumNodes(basis, &field_P));
      *max_P = CeedIntMax(*max_P, field_P);
      CeedCallBackend(CeedBasisIsTensor(basis, &is_field_tensor));
      if (is_field_tensor) {
        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &field_P_1d));
        *max_P_1d = CeedIntMax(*max_P_1d, field_P_1d);
      }
      CeedCallBackend(CeedBasisGetNumQuadraturePoints(basis, &field_Q));
      CeedCheck(*Q == 0 || field_Q == *Q, ceed, CEED_ERROR_BACKEND, "Quadrature spaces must be compatible");
      *Q = field_Q;
      if (is_field_tensor) {
        CeedCallBackend(CeedBasisGetNumQuadraturePoints1D(basis, &field_Q_1d));
        CeedCheck(*Q_1d == 0 || field_Q_1d == *Q_1d, ceed, CEED_ERROR_BACKEND, "Quadrature spaces must be compatible");
        *Q_1d = field_Q_1d;
      }
    }
    CeedCallBackend(CeedBasisDestroy(&basis));
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedBasis basis;

    CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
    if (basis != CEED_BASIS_NONE) {
      bool    is_field_tensor;
      CeedInt field_dim = 0, field_P = 0, field_P_1d = 0, field_Q = 0, field_Q_1d = 0;

      // Check if 3D
      CeedCallBackend(CeedBasisGetDimension(basis, &field_dim));
      is_all_3d = is_all_3d && (field_dim == 3);
      *max_dim  = CeedIntMax(*max_dim, field_dim);

      // Collect P, P_1d, Q, and Q_1d
      CeedCallBackend(CeedBasisGetNumNodes(basis, &field_P));
      *max_P = CeedIntMax(*max_P, field_P);
      CeedCallBackend(CeedBasisIsTensor(basis, &is_field_tensor));
      if (is_field_tensor) {
        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &field_P_1d));
        *max_P_1d = CeedIntMax(*max_P_1d, field_P_1d);
      }
      CeedCallBackend(CeedBasisGetNumQuadraturePoints(basis, &field_Q));
      CeedCheck(*Q == 0 || field_Q == *Q, ceed, CEED_ERROR_BACKEND, "Quadrature spaces must be compatible");
      *Q = field_Q;
      if (is_field_tensor) {
        CeedCallBackend(CeedBasisGetNumQuadraturePoints1D(basis, &field_Q_1d));
        CeedCheck(*Q_1d == 0 || field_Q_1d == *Q_1d, ceed, CEED_ERROR_BACKEND, "Quadrature spaces must be compatible");
        *Q_1d = field_Q_1d;
      }
    }
    CeedCallBackend(CeedBasisDestroy(&basis));
  }

  // Only use 3D collocated gradient parallelization strategy when gradient is computed
  *use_3d_slices = false;
  if (is_all_3d && *is_all_tensor) {
    bool was_grad_found = false;

    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_GRAD) {
        CeedBasis_Cuda_shared *basis_data;
        CeedBasis              basis;

        CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
        CeedCallBackend(CeedBasisGetData(basis, &basis_data));
        *use_3d_slices = basis_data->d_collo_grad_1d && (was_grad_found ? *use_3d_slices : true);
        was_grad_found = true;
        CeedCallBackend(CeedBasisDestroy(&basis));
      }
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_GRAD) {
        CeedBasis_Cuda_shared *basis_data;
        CeedBasis              basis;

        CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
        CeedCallBackend(CeedBasisGetData(basis, &basis_data));
        *use_3d_slices = basis_data->d_collo_grad_1d && (was_grad_found ? *use_3d_slices : true);
        was_grad_found = true;
        CeedCallBackend(CeedBasisDestroy(&basis));
      }
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Setup fields
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelFieldData_Cuda_gen(std::ostringstream &code, CeedOperator_Cuda_gen *data, Tab &tab, CeedInt i,
                                                     CeedOperatorField op_field, CeedQFunctionField qf_field, FieldReuse_Cuda field_reuse,
                                                     CeedInt max_dim, CeedInt Q, CeedInt Q_1d, bool is_input, bool is_all_tensor, bool is_at_points,
                                                     bool use_3d_slices, bool skip_active_load) {
  bool      is_tensor = true, is_active = true;
  CeedBasis basis;

  CeedCallBackend(CeedOperatorFieldGetBasis(op_field, &basis));
  if (basis != CEED_BASIS_NONE) CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
  {
    CeedVector vec;

    CeedCallBackend(CeedOperatorFieldGetVector(op_field, &vec));
    is_active = vec == CEED_VECTOR_ACTIVE;
    CeedCallBackend(CeedVectorDestroy(&vec));
  }

  const char            *field_name;
  std::string            var_suffix = (is_input ? "_in_" : "_out_") + std::to_string(i);
  std::string            P_name = (is_tensor ? "P_1d" : "P") + var_suffix, Q_name = is_tensor ? "Q_1d" : "Q";
  std::string            option_name = (is_input ? "inputs" : "outputs");
  CeedEvalMode           eval_mode   = CEED_EVAL_NONE;
  CeedInt                elem_size = 0, num_comp = 0, dim = max_dim, P_1d = 0;
  CeedElemRestriction    elem_rstr;
  CeedBasis_Cuda_shared *basis_data;

  // Field reuse info
  bool use_previous_field = field_reuse.index != -1;

  CeedCallBackend(CeedOperatorFieldGetName(op_field, &field_name));
  code << tab << "// -- " << (is_input ? "Input" : "Output") << " field " << i << ": " << field_name << "\n";

  // Get field data
  CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_field, &elem_rstr));
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    CeedRestrictionType rstr_type;

    CeedCallBackend(CeedElemRestrictionGetType(elem_rstr, &rstr_type));
    CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
    code << tab << "// ------ Restriction Type: " << CeedRestrictionTypes[rstr_type] << "\n";
  } else {
    code << tab << "// ------ Restriction Type: none\n";
  }
  CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
  if (basis != CEED_BASIS_NONE) {
    CeedCallBackend(CeedBasisGetData(basis, &basis_data));
    CeedCallBackend(CeedBasisGetDimension(basis, &dim));
    if (is_tensor) {
      CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
    } else {
      CeedCallBackend(CeedBasisGetNumNodes(basis, &P_1d));
    }
  }
  CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_field, &eval_mode));

  // Set field constants
  code << tab << "const CeedInt dim" << var_suffix << " = " << dim << ";\n";
  if (is_tensor && !is_all_tensor) {
    CeedInt P = 0;

    CeedCallBackend(CeedBasisGetNumNodes(basis, &P));
    code << tab << "const CeedInt P" << var_suffix << " = " << (basis == CEED_BASIS_NONE ? Q : P) << ";\n";
  }
  code << tab << "const CeedInt " << P_name << " = " << (basis == CEED_BASIS_NONE ? Q_1d : P_1d) << ";\n";
  if (eval_mode != CEED_EVAL_WEIGHT) {
    code << tab << "const CeedInt num_comp" << var_suffix << " = " << num_comp << ";\n";
  }

  // Load basis data
  code << tab << "// Basis Evaluation Mode: " << CeedEvalModes[eval_mode] << "\n";
  switch (eval_mode) {
    case CEED_EVAL_NONE:
      break;
    case CEED_EVAL_INTERP:
      if (is_at_points) {
        // AtPoints
        if (!basis_data->d_chebyshev_interp_1d) {
          CeedSize          interp_bytes;
          const CeedScalar *chebyshev_interp_1d;
          CeedBasis         basis_chebyshev;

          CeedCallBackend(CeedBasisGetChebyshevData(basis, &basis_chebyshev, NULL));
          CeedCallBackend(CeedBasisGetInterp1D(basis_chebyshev, &chebyshev_interp_1d));
          interp_bytes = P_1d * Q_1d * sizeof(CeedScalar);
          CeedCallCuda(CeedBasisReturnCeed(basis), cudaMalloc((void **)&basis_data->d_chebyshev_interp_1d, interp_bytes));
          CeedCallCuda(CeedBasisReturnCeed(basis),
                       cudaMemcpy(basis_data->d_chebyshev_interp_1d, chebyshev_interp_1d, interp_bytes, cudaMemcpyHostToDevice));
          CeedCallBackend(CeedBasisDestroy(&basis_chebyshev));
        }
        if (is_input) {
          data->B.inputs[i] = basis_data->d_chebyshev_interp_1d;
        } else {
          data->B.outputs[i] = basis_data->d_chebyshev_interp_1d;
        }
      } else {
        // Standard quadrature
        if (is_input) {
          data->B.inputs[i] = basis_data->d_interp_1d;
        } else {
          data->B.outputs[i] = basis_data->d_interp_1d;
        }
      }
      if (use_previous_field && !skip_active_load) {
        std::string reuse_var = "s_B" + ((field_reuse.is_input ? "_in_" : "_out_") + std::to_string(field_reuse.index));

        code << tab << "CeedScalar *s_B" << var_suffix << " = " << reuse_var << ";\n";
      } else {
        bool is_collocated = false;

        CeedCallBackend(CeedBasisIsCollocated(basis, &is_collocated));
        if ((is_active && skip_active_load) || (is_collocated && !is_at_points)) {
          code << tab << "CeedScalar *s_B" << var_suffix << " = NULL;\n";
        } else {
          code << tab << "__shared__ CeedScalar s_B" << var_suffix << "[" << P_name << "*" << Q_name << "];\n";
          code << tab << "LoadMatrix<" << P_name << ", " << Q_name << ">(data, B." << option_name << "[" << i << "], s_B" << var_suffix << ");\n";
        }
      }
      break;
    case CEED_EVAL_GRAD:
      if (is_at_points) {
        // AtPoints
        if (!basis_data->d_chebyshev_interp_1d) {
          CeedSize          interp_bytes;
          const CeedScalar *chebyshev_interp_1d;
          CeedBasis         basis_chebyshev;

          CeedCallBackend(CeedBasisGetChebyshevData(basis, &basis_chebyshev, NULL));
          CeedCallBackend(CeedBasisGetInterp1D(basis_chebyshev, &chebyshev_interp_1d));
          interp_bytes = P_1d * Q_1d * sizeof(CeedScalar);
          CeedCallCuda(CeedBasisReturnCeed(basis), cudaMalloc((void **)&basis_data->d_chebyshev_interp_1d, interp_bytes));
          CeedCallCuda(CeedBasisReturnCeed(basis),
                       cudaMemcpy(basis_data->d_chebyshev_interp_1d, chebyshev_interp_1d, interp_bytes, cudaMemcpyHostToDevice));
          CeedCallBackend(CeedBasisDestroy(&basis_chebyshev));
        }
        if (is_input) {
          data->B.inputs[i] = basis_data->d_chebyshev_interp_1d;
        } else {
          data->B.outputs[i] = basis_data->d_chebyshev_interp_1d;
        }
      } else {
        // Standard quadrature
        if (is_input) {
          data->B.inputs[i] = basis_data->d_interp_1d;
        } else {
          data->B.outputs[i] = basis_data->d_interp_1d;
        }
      }
      if (is_tensor) {
        if (use_previous_field && !skip_active_load) {
          std::string reuse_var = "s_B" + ((field_reuse.is_input ? "_in_" : "_out_") + std::to_string(field_reuse.index));

          code << tab << "CeedScalar *s_B" << var_suffix << " = " << reuse_var << ";\n";
        } else {
          bool is_collocated = false;

          CeedCallBackend(CeedBasisIsCollocated(basis, &is_collocated));
          if ((is_active && skip_active_load) || (is_collocated && !is_at_points)) {
            code << tab << "CeedScalar *s_B" << var_suffix << " = NULL;\n";
          } else {
            code << tab << "__shared__ CeedScalar s_B" << var_suffix << "[" << P_name << "*" << Q_name << "];\n";
            code << tab << "LoadMatrix<" << P_name << ", " << Q_name << ">(data, B." << option_name << "[" << i << "], s_B" << var_suffix << ");\n";
          }
        }
      }
      if (is_at_points) break;  // No G mat for AtPoints
      if (use_3d_slices) {
        if (is_input) {
          data->G.inputs[i] = basis_data->d_collo_grad_1d;
        } else {
          data->G.outputs[i] = basis_data->d_collo_grad_1d;
        }
        if (use_previous_field && field_reuse.eval_mode == CEED_EVAL_GRAD && !skip_active_load) {
          std::string reuse_var = "s_G" + ((field_reuse.is_input ? "_in_" : "_out_") + std::to_string(field_reuse.index));

          code << tab << "CeedScalar *s_G" << var_suffix << " = " << reuse_var << ";\n";
        } else if (is_active && skip_active_load) {
          code << tab << "CeedScalar *s_G" << var_suffix << " = NULL;\n";
        } else {
          code << tab << "__shared__ CeedScalar s_G" << var_suffix << "[" << Q_name << "*" << Q_name << "];\n";
          code << tab << "LoadMatrix<" << Q_name << ", " << Q_name << ">(data, G." << option_name << "[" << i << "], s_G" << var_suffix << ");\n";
        }
      } else {
        bool has_collo_grad = basis_data->d_collo_grad_1d;

        if (is_input) {
          data->G.inputs[i] = has_collo_grad ? basis_data->d_collo_grad_1d : basis_data->d_grad_1d;
        } else {
          data->G.outputs[i] = has_collo_grad ? basis_data->d_collo_grad_1d : basis_data->d_grad_1d;
        }
        if (has_collo_grad) {
          if (use_previous_field && field_reuse.eval_mode == CEED_EVAL_GRAD && !skip_active_load) {
            std::string reuse_var = "s_G" + ((field_reuse.is_input ? "_in_" : "_out_") + std::to_string(field_reuse.index));

            code << tab << "CeedScalar *s_G" << var_suffix << " = " << reuse_var << ";\n";
          } else if (is_active && skip_active_load) {
            code << tab << "CeedScalar *s_G" << var_suffix << " = NULL;\n";
          } else {
            code << tab << "__shared__ CeedScalar s_G" << var_suffix << "[" << Q_name << "*" << Q_name << "];\n";
            code << tab << "LoadMatrix<" << Q_name << ", " << Q_name << ">(data, G." << option_name << "[" << i << "], s_G" << var_suffix << ");\n";
          }
        } else {
          if (use_previous_field && field_reuse.eval_mode == CEED_EVAL_GRAD && !skip_active_load) {
            std::string reuse_var = "s_G" + ((field_reuse.is_input ? "_in_" : "_out_") + std::to_string(field_reuse.index));

            code << tab << "CeedScalar *s_G" << var_suffix << " = " << reuse_var << ";\n";
          } else if (is_active && skip_active_load) {
            code << tab << "CeedScalar *s_G" << var_suffix << " = NULL;\n";
          } else {
            code << tab << "__shared__ CeedScalar s_G" << var_suffix << "[" << P_name << "*" << Q_name << (is_tensor ? "" : "*dim")
                 << (is_tensor ? "" : var_suffix) << "];\n";
            code << tab << "LoadMatrix<" << P_name << ", " << Q_name << (is_tensor ? "" : "*dim") << (is_tensor ? "" : var_suffix) << ">(data, G."
                 << option_name << "[" << i << "], s_G" << var_suffix << ");\n";
          }
        }
      }
      break;
    case CEED_EVAL_WEIGHT:
      break;  // No action
    case CEED_EVAL_DIV:
    case CEED_EVAL_CURL:
      data->use_fallback = true;
      break;  // TODO: Not implemented
  }
  CeedCallBackend(CeedBasisDestroy(&basis));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Restriction
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelRestriction_Cuda_gen(std::ostringstream &code, CeedOperator_Cuda_gen *data, Tab &tab, CeedInt i,
                                                       CeedInt field_input_buffer[], CeedOperatorField op_field, CeedQFunctionField qf_field,
                                                       CeedInt max_dim, CeedInt Q_1d, bool is_input, bool is_all_tensor, bool is_at_points,
                                                       bool use_3d_slices) {
  std::string               var_suffix = (is_input ? "_in_" : "_out_") + std::to_string(i);
  std::string               P_name     = (is_all_tensor ? "P_1d" : "P") + var_suffix;
  CeedEvalMode              eval_mode  = CEED_EVAL_NONE;
  CeedInt                   elem_size = 0, num_comp = 0;
  CeedRestrictionType       rstr_type = CEED_RESTRICTION_STANDARD;
  CeedElemRestriction_Cuda *rstr_data;
  CeedElemRestriction       elem_rstr;

  // Verify bounds
  assert(i >= 0 && i < CEED_CUDA_NUMBER_FIELDS);

  // Get field data
  CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_field, &elem_rstr));
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    CeedCallBackend(CeedElemRestrictionGetType(elem_rstr, &rstr_type));
    CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
    CeedCallBackend(CeedElemRestrictionGetData(elem_rstr, &rstr_data));
  }
  CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_field, &eval_mode));

  // Restriction
  if (is_input) {
    // Input
    if (field_input_buffer[i] != i) {
      std::string buffer_name = "r_e_in_" + std::to_string(field_input_buffer[i]);

      // Restriction was already done for previous input
      code << tab << "CeedScalar *r_e" << var_suffix << " = " << buffer_name << ";\n";
    } else if (eval_mode != CEED_EVAL_WEIGHT && !((eval_mode == CEED_EVAL_NONE) && use_3d_slices && is_at_points)) {
      if (eval_mode == CEED_EVAL_NONE && rstr_type != CEED_RESTRICTION_POINTS) {
        // No basis action, so r_e_in_* in also r_q_in_* and needs to be allocated
        code << tab << "CeedScalar r_e" << var_suffix << "[num_comp" << var_suffix << "*" << P_name << "];\n";
      } else if (rstr_type != CEED_RESTRICTION_POINTS) {
        // Otherwise we're using the scratch space
        code << tab << "CeedScalar *r_e" << var_suffix << " = r_e_scratch;\n";
      }
      switch (rstr_type) {
        case CEED_RESTRICTION_STANDARD: {
          CeedInt comp_stride;

          CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
          code << tab << "const CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
          data->indices.inputs[i] = (CeedInt *)rstr_data->d_offsets;
          code << tab << "ReadLVecStandard" << (is_all_tensor ? max_dim : 1) << "d<num_comp" << var_suffix << ", comp_stride" << var_suffix << ", "
               << P_name << ">(data, elem, indices.inputs[" << i << "], d" << var_suffix << ", r_e" << var_suffix << ");\n";
          break;
        }
        case CEED_RESTRICTION_STRIDED: {
          bool    has_backend_strides;
          CeedInt num_elem;

          CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
          CeedCallBackend(CeedElemRestrictionGetNumElements(elem_rstr, &num_elem));
          CeedInt strides[3] = {1, elem_size * num_elem, elem_size};

          if (!has_backend_strides) {
            CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
          }
          code << tab << "const CeedInt strides" << var_suffix << "_0 = " << strides[0] << ", strides" << var_suffix << "_1 = " << strides[1]
               << ", strides" << var_suffix << "_2 = " << strides[2] << ";\n";
          code << tab << "ReadLVecStrided" << (is_all_tensor ? max_dim : 1) << "d<num_comp" << var_suffix << ", " << P_name << ", strides"
               << var_suffix << "_0, strides" << var_suffix << "_1, strides" << var_suffix << "_2>(data, elem, d" << var_suffix << ", r_e"
               << var_suffix << ");\n";
          break;
        }
        case CEED_RESTRICTION_POINTS:
          data->indices.inputs[i] = (CeedInt *)rstr_data->d_offsets_at_points;
          break;
        case CEED_RESTRICTION_ORIENTED:
        case CEED_RESTRICTION_CURL_ORIENTED:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
  } else {
    // Output
    switch (rstr_type) {
      case CEED_RESTRICTION_STANDARD: {
        CeedInt comp_stride;

        code << tab << "{\n";
        tab.push();
        CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
        code << tab << "const CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n\n";
        data->indices.outputs[i] = (CeedInt *)rstr_data->d_offsets;
        code << tab << "WriteLVecStandard" << (is_all_tensor ? max_dim : 1) << "d<num_comp" << var_suffix << ", comp_stride" << var_suffix << ", "
             << P_name << ">(data, elem, indices.outputs[" << i << "], r_e" << var_suffix << ", d" << var_suffix << ");\n";
        tab.pop();
        code << tab << "}\n";
        break;
      }
      case CEED_RESTRICTION_STRIDED: {
        bool    has_backend_strides;
        CeedInt num_elem;

        CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
        CeedCallBackend(CeedElemRestrictionGetNumElements(elem_rstr, &num_elem));
        CeedInt strides[3] = {1, elem_size * num_elem, elem_size};

        if (!has_backend_strides) {
          CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
        }
        code << tab << "{\n";
        tab.push();
        code << tab << "const CeedInt strides" << var_suffix << "_0 = " << strides[0] << ", strides" << var_suffix << "_1 = " << strides[1]
             << ", strides" << var_suffix << "_2 = " << strides[2] << ";\n\n";
        code << tab << "WriteLVecStrided" << (is_all_tensor ? max_dim : 1) << "d<num_comp" << var_suffix << ", " << P_name << ", strides"
             << var_suffix << "_0, strides" << var_suffix << "_1, strides" << var_suffix << "_2>(data, elem, r_e" << var_suffix << ", d" << var_suffix
             << ");\n";
        tab.pop();
        code << tab << "}\n";
        break;
      }
      case CEED_RESTRICTION_POINTS:
        data->indices.outputs[i] = (CeedInt *)rstr_data->d_offsets_at_points;
        break;
      case CEED_RESTRICTION_ORIENTED:
      case CEED_RESTRICTION_CURL_ORIENTED:
        data->use_fallback = true;
        break;  // TODO: Not implemented
    }
  }
  CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Check whether an operator field uses CEED_VECTOR_ACTIVE
//------------------------------------------------------------------------------
static int CeedOperatorFieldIsActive_Cuda_gen(CeedOperatorField op_field, bool *is_active) {
  CeedVector vec;

  CeedCallBackend(CeedOperatorFieldGetVector(op_field, &vec));
  *is_active = (vec == CEED_VECTOR_ACTIVE);
  CeedCallBackend(CeedVectorDestroy(&vec));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Compute persistent shared memory offsets for AtPoints Chebyshev coefficients
//------------------------------------------------------------------------------
static int CeedOperatorComputeAtPointsSharedCheb_Cuda_gen(CeedInt num_input_fields, CeedOperatorField *op_input_fields,
                                                          CeedQFunctionField *qf_input_fields, const CeedInt field_cheb_in_buffer[],
                                                          CeedInt num_output_fields, CeedOperatorField *op_output_fields,
                                                          CeedQFunctionField *qf_output_fields, CeedInt max_dim, CeedInt Q_1d,
                                                          CeedInt cheb_in_offset[], CeedInt cheb_out_offset[], CeedInt *cheb_shared_stride,
                                                          bool *use_shared_cheb, bool is_assemble = false, bool is_full = false) {
  const CeedInt max_cheb_shared_scalars = 4096;  // 32 KiB per element (double)
  CeedInt       q_pow                   = 1;

  *cheb_shared_stride = 0;
  *use_shared_cheb    = false;
  for (CeedInt i = 0; i < num_input_fields; i++) cheb_in_offset[i] = -1;
  for (CeedInt i = 0; i < num_output_fields; i++) cheb_out_offset[i] = -1;
  if (Q_1d <= 0) {
    *use_shared_cheb = true;
    return CEED_ERROR_SUCCESS;
  }

  for (CeedInt d = 0; d < max_dim; d++) q_pow *= Q_1d;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if ((eval_mode == CEED_EVAL_INTERP || eval_mode == CEED_EVAL_GRAD) && field_cheb_in_buffer[i] == i) {
      bool    is_active = false;
      CeedInt num_comp  = 0;

      if (is_assemble) CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_input_fields[i], &is_active));
      if (is_active) {
        num_comp = 1;
      } else {
        CeedElemRestriction elem_rstr;

        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
        CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
        CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
      }
      cheb_in_offset[i] = *cheb_shared_stride;
      *cheb_shared_stride += num_comp * q_pow;
    }
  }
  for (CeedInt i = 0; i < num_input_fields; i++) {
    if (field_cheb_in_buffer[i] != i) cheb_in_offset[i] = cheb_in_offset[field_cheb_in_buffer[i]];
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode == CEED_EVAL_INTERP || eval_mode == CEED_EVAL_GRAD) {
      bool    is_active = false;
      CeedInt num_comp  = 0;

      if (is_assemble && !is_full) CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_output_fields[i], &is_active));
      if (is_active) {
        num_comp = 1;
      } else {
        CeedElemRestriction elem_rstr;

        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
        CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
        CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
      }
      cheb_out_offset[i] = *cheb_shared_stride;
      *cheb_shared_stride += num_comp * q_pow;
    }
  }
  // Avoid 128-byte (32-bank) stride collisions between elements packed in blockDim.z > 1
  if (*cheb_shared_stride > 0 && (*cheb_shared_stride % 16) == 0) *cheb_shared_stride += 1;
  *use_shared_cheb = (*cheb_shared_stride <= max_cheb_shared_scalars);
  if (!(*use_shared_cheb)) *cheb_shared_stride = 0;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Compute per-element thread block dimensions for AtPoints operators
//------------------------------------------------------------------------------
static int CeedOperatorComputeAtPointsThreadBlock_Cuda_gen(Ceed ceed, CeedInt dim, CeedInt T_1d_min, CeedInt max_num_points, bool is_all_tensor,
                                                           CeedInt *block_x, CeedInt *block_y, CeedInt *T_1d) {
  *block_x = T_1d_min;
  *block_y = (dim == 1 || !is_all_tensor) ? 1 : T_1d_min;
  *T_1d    = T_1d_min;
  if (!is_all_tensor) return CEED_ERROR_SUCCESS;

  Ceed_Cuda *cuda_data;
  CeedCallBackend(CeedGetData(ceed, &cuda_data));
  const CeedInt warp_size   = cuda_data->device_prop.warpSize > 0 ? cuda_data->device_prop.warpSize : 32;
  const CeedInt max_threads = cuda_data->device_prop.maxThreadsPerBlock > 0 ? CeedIntMin(cuda_data->device_prop.maxThreadsPerBlock, 1024) : 256;
  CeedInt       target_threads;

  // Target threads per element based on max_num_points, aligned to warp size.
  // Prefer 1 warp (e.g. 8x4 = 32 on NVIDIA) up to 512 points to keep data.slice small
  // and enable lock-free single-warp reductions in the transpose basis action.
  if (max_num_points <= warp_size / 2) {
    target_threads = 16;
  } else if (max_num_points <= 512) {
    target_threads = warp_size;
  } else if (max_num_points <= 1024) {
    target_threads = CeedIntMin(2 * warp_size, 256);
  } else {
    target_threads = CeedIntMin(4 * warp_size, 256);
  }
  target_threads = CeedIntMin(target_threads, max_threads);

  if (dim == 1) {
    const CeedInt bx = CeedIntMin(CeedIntMax(T_1d_min, target_threads), max_threads);
    *block_x         = bx;
    *block_y         = 1;
    *T_1d            = bx;
  } else {
    // 2D/3D: require block_x >= T_1d_min, block_y >= T_1d_min, and OP_T_1D = max(block_x, block_y)
    // so tensor contractions index data.slice[t_id_x + t_id_y * OP_T_1D] without collisions.
    CeedInt bx = T_1d_min, by = T_1d_min;
    if (target_threads <= 16 && T_1d_min <= 4) {
      bx = 4;
      by = 4;
    } else if (target_threads <= 32 && T_1d_min <= 4) {
      bx = 8;
      by = 4;
    } else if (target_threads <= 64 && T_1d_min <= 8) {
      bx = 8;
      by = 8;
    } else if (target_threads <= 128 && T_1d_min <= 8) {
      bx = 16;
      by = 8;
    } else if (T_1d_min <= 16) {
      bx = 16;
      by = (target_threads + 15) / 16;
      if (by < T_1d_min) by = T_1d_min;
      if (by > 16) by = 16;
    }
    if (bx * by > max_threads) {
      bx = T_1d_min;
      by = T_1d_min;
    }
    *block_x = bx;
    *block_y = by;
    *T_1d    = CeedIntMax(bx, by);
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelBasis_Cuda_gen(std::ostringstream &code, CeedOperator_Cuda_gen *data, Tab &tab, CeedInt i,
                                                 const CeedInt field_cheb_in_buffer[], const CeedInt cheb_in_offset[], CeedOperatorField op_field,
                                                 CeedQFunctionField qf_field, CeedInt max_dim, CeedInt Q_1d, bool is_input, bool is_all_tensor,
                                                 bool is_at_points, bool use_3d_slices, bool use_single_comp = false) {
  bool      is_tensor = true, is_collocated = true;
  CeedBasis basis;
  CeedCallBackend(CeedOperatorFieldGetBasis(op_field, &basis));
  CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
  CeedCallBackend(CeedBasisIsCollocated(basis, &is_collocated));

  std::string         var_suffix   = (is_input ? "_in_" : "_out_") + std::to_string(i);
  std::string         num_comp_str = use_single_comp ? "1" : ("num_comp" + var_suffix);
  std::string         P_name = (is_tensor ? "P_1d" : "P") + var_suffix, Q_name = is_tensor ? "Q_1d" : "Q";
  CeedEvalMode        eval_mode = CEED_EVAL_NONE;
  CeedInt             dim = max_dim, elem_size = 0, num_comp = 0, P_1d = 0;
  CeedElemRestriction elem_rstr;

  // Get field data
  CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_field, &elem_rstr));
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
  }
  CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
  if (basis != CEED_BASIS_NONE) {
    CeedCallBackend(CeedBasisGetDimension(basis, &dim));
    if (is_tensor) {
      CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
    } else {
      CeedCallBackend(CeedBasisGetNumNodes(basis, &P_1d));
    }
  }
  CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_field, &eval_mode));

  // Basis
  code << tab << "// EvalMode: " << CeedEvalModes[eval_mode] << "\n";
  if (is_input) {
    switch (eval_mode) {
      case CEED_EVAL_NONE:
        if (!use_3d_slices && !is_at_points) {
          code << tab << "CeedScalar *r_q" << var_suffix << " = r_e" << var_suffix << ";\n";
        }
        break;
      case CEED_EVAL_INTERP:
        if (is_at_points) {
          if (field_cheb_in_buffer && field_cheb_in_buffer[i] != i) {
            code << tab << "CeedScalar *s_c" << var_suffix << " = s_c_in_" << field_cheb_in_buffer[i] << ";\n";
          } else {
            std::string function_name = (dim == 1 ? "Interp" : "InterpTensor") + std::to_string(dim) + "d";

            code << tab << "CeedScalar *s_c" << var_suffix << " = s_cheb_elem + " << cheb_in_offset[i] << ";\n";
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_c" << var_suffix << "[" << num_comp_str << "*" << (dim >= 3 ? Q_name : "1") << "];\n";
            code << tab << function_name << "<" << num_comp_str << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_e" << var_suffix << ", s_B"
                 << var_suffix << ", r_c" << var_suffix << ");\n";
            code << tab << "StoreChebShared" << dim << "d<" << num_comp_str << ", " << Q_name << ">(data, r_c" << var_suffix << ", s_c" << var_suffix
                 << ");\n";
            tab.pop();
            code << tab << "}\n";
          }
        } else {
          std::string function_name = is_tensor ? ((dim == 1 ? "Interp" : "InterpTensor") + std::string(is_collocated ? "CollocatedNodes" : "") +
                                                   std::to_string(dim) + "d" + (is_all_tensor ? "" : "Flattened"))
                                                : "InterpNonTensor";
          std::string op_t_1d_name  = (is_all_tensor || !is_tensor) ? "OP_T_1D" : (P_1d > Q_1d ? P_name : Q_name);

          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*" << (is_all_tensor && (dim >= 3) ? Q_name : "1") << "];\n";
          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", " << op_t_1d_name << ">(data, r_e"
               << var_suffix << ", s_B" << var_suffix << ", r_q" << var_suffix << ");\n";
        }
        break;
      case CEED_EVAL_GRAD:
        if (is_at_points) {
          if (field_cheb_in_buffer && field_cheb_in_buffer[i] != i) {
            code << tab << "CeedScalar *s_c" << var_suffix << " = s_c_in_" << field_cheb_in_buffer[i] << ";\n";
          } else {
            std::string function_name = (dim == 1 ? "Interp" : "InterpTensor") + std::to_string(dim) + "d";

            code << tab << "CeedScalar *s_c" << var_suffix << " = s_cheb_elem + " << cheb_in_offset[i] << ";\n";
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_c" << var_suffix << "[" << num_comp_str << "*" << (dim >= 3 ? Q_name : "1") << "];\n";
            code << tab << function_name << "<" << num_comp_str << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_e" << var_suffix << ", s_B"
                 << var_suffix << ", r_c" << var_suffix << ");\n";
            code << tab << "StoreChebShared" << dim << "d<" << num_comp_str << ", " << Q_name << ">(data, r_c" << var_suffix << ", s_c" << var_suffix
                 << ");\n";
            tab.pop();
            code << tab << "}\n";
          }
        } else if (use_3d_slices) {
          std::string function_name =
              (dim > 1 ? "InterpTensor" : "Interp") + std::string(is_collocated ? "CollocatedNodes" : "") + std::to_string(dim) + "d";

          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*" << Q_name << "];\n";
          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_e" << var_suffix
               << ", s_B" << var_suffix << ", r_q" << var_suffix << ");\n";
        } else if (is_tensor) {
          bool        is_collocated_grad = dim == 3 && Q_1d >= P_1d;
          std::string function_name =
              (dim == 1 ? "Grad" : ("GradTensor" + std::string(is_collocated ? "CollocatedNodes" : (is_collocated_grad ? "Collocated" : "")))) +
              std::to_string(dim) + "d" + (is_all_tensor ? "" : "Flattened");
          std::string op_t_1d_name = is_all_tensor ? "OP_T_1D" : (P_1d > Q_1d ? P_name : Q_name);

          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "*"
               << (is_all_tensor && dim >= 3 ? Q_name : "1") << "];\n";
          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", " << op_t_1d_name << ">(data, r_e"
               << var_suffix << ", s_B" << var_suffix << ", s_G" << var_suffix << ", r_q" << var_suffix << ");\n";
        } else {
          std::string function_name = "GradNonTensor";

          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
          code << tab << function_name << "<num_comp" << var_suffix << ", dim" << var_suffix << ", " << P_name << ", " << Q_name
               << ", OP_T_1D>(data, r_e" << var_suffix << ", s_G" << var_suffix << ", r_q" << var_suffix << ");\n";
        }
        break;
      case CEED_EVAL_WEIGHT: {
        if (is_at_points) {
          code << tab << "// Nothing to do AtPoints\n";
        } else {
          CeedBasis_Cuda_shared *basis_data;
          std::string function_name = is_tensor
                                          ? ((dim == 1 ? "Weight" : "WeightTensor") + std::to_string(dim) + "d" + (is_all_tensor ? "" : "Flattened"))
                                          : "WeightNonTensor";

          code << tab << "CeedScalar r_q" << var_suffix << "[" << (is_all_tensor && (dim >= 3) ? Q_name : "1") << "];\n";
          CeedCallBackend(CeedBasisGetData(basis, &basis_data));
          data->W = basis_data->d_q_weight_1d;
          code << tab << function_name << "<" << P_name << ", " << Q_name << ">(data, W, r_q" << var_suffix << ");\n";
        }
        break;
      }
      case CEED_EVAL_DIV:
      case CEED_EVAL_CURL:
        data->use_fallback = true;
        break;  // TODO: Not implemented
    }
  } else {
    switch (eval_mode) {
      case CEED_EVAL_NONE:
        code << tab << "CeedScalar *r_e" << var_suffix << " = r_q" << var_suffix << ";\n";
        break;  // No action
      case CEED_EVAL_INTERP:
        code << tab << "CeedScalar *r_e" << var_suffix << " = r_e_scratch;\n";
        if (is_at_points) {
          std::string function_name = (dim == 1 ? "InterpTranspose" : "InterpTransposeTensor") + std::to_string(dim) + "d";

          code << tab << function_name << "<" << num_comp_str << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_c" << var_suffix << ", s_B"
               << var_suffix << ", r_e" << var_suffix << ");\n";
        } else {
          std::string function_name =
              is_tensor ? ((dim == 1 ? "InterpTranspose" : "InterpTransposeTensor") + std::string(is_collocated ? "CollocatedNodes" : "") +
                           std::to_string(dim) + "d" + (is_all_tensor ? "" : "Flattened"))
                        : "InterpTransposeNonTensor";
          std::string op_t_1d_name = (is_all_tensor || !is_tensor) ? "OP_T_1D" : (P_1d > Q_1d ? P_name : Q_name);

          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", " << op_t_1d_name << ">(data, r_q"
               << var_suffix << ", s_B" << var_suffix << ", r_e" << var_suffix << ");\n";
        }
        break;
      case CEED_EVAL_GRAD:
        code << tab << "CeedScalar *r_e" << var_suffix << " = r_e_scratch;\n";
        if (is_at_points) {
          std::string function_name = (dim == 1 ? "InterpTranspose" : "InterpTransposeTensor") + std::to_string(dim) + "d";

          code << tab << function_name << "<" << num_comp_str << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_c" << var_suffix << ", s_B"
               << var_suffix << ", r_e" << var_suffix << ");\n";
        } else if (use_3d_slices) {
          std::string function_name = (dim == 1 ? "InterpTranspose" : "InterpTransposeTensor") + std::string(is_collocated ? "CollocatedNodes" : "") +
                                      std::to_string(dim) + "d";

          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", OP_T_1D>(data, r_q" << var_suffix
               << ", s_B" << var_suffix << ", r_e" << var_suffix << ");\n";
        } else if (is_tensor) {
          bool        is_collocated_grad = dim == 3 && Q_1d >= P_1d;
          std::string function_name =
              (dim == 1 ? "GradTranspose"
                        : ("GradTransposeTensor" + std::string(is_collocated ? "CollocatedNodes" : (is_collocated_grad ? "Collocated" : "")))) +
              std::to_string(dim) + "d" + (is_all_tensor ? "" : "Flattened");
          std::string op_t_1d_name = is_all_tensor ? "OP_T_1D" : (P_1d > Q_1d ? P_name : Q_name);

          code << tab << function_name << "<num_comp" << var_suffix << ", " << P_name << ", " << Q_name << ", " << op_t_1d_name << ">(data, r_q"
               << var_suffix << ", s_B" << var_suffix << ", s_G" << var_suffix << ", r_e" << var_suffix << ");\n";
        } else {
          std::string function_name = "GradTransposeNonTensor";

          code << tab << function_name << "<num_comp" << var_suffix << ", dim" << var_suffix << ", " << P_name << ", " << Q_name
               << ", OP_T_1D>(data, r_q" << var_suffix << ", s_G" << var_suffix << ", r_e" << var_suffix << ");\n";
        }
        break;
      // LCOV_EXCL_START
      case CEED_EVAL_WEIGHT:
        break;  // Should not occur
                // LCOV_EXCL_STOP
      case CEED_EVAL_DIV:
      case CEED_EVAL_CURL:
        data->use_fallback = true;
        break;  // TODO: Not implemented
    }
  }
  CeedCallBackend(CeedBasisDestroy(&basis));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// QFunction
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelQFunction_Cuda_gen(std::ostringstream &code, CeedOperator_Cuda_gen *data, Tab &tab, CeedInt max_dim,
                                                     CeedInt num_input_fields, const CeedInt *input_field_order, CeedOperatorField *op_input_fields,
                                                     CeedQFunctionField *qf_input_fields, CeedInt num_output_fields,
                                                     const CeedInt *output_field_order, const CeedInt *cheb_out_offset,
                                                     CeedOperatorField *op_output_fields, CeedQFunctionField *qf_output_fields,
                                                     std::string qfunction_name, bool is_all_tensor, bool is_at_points, bool use_3d_slices,
                                                     bool is_assemble, bool is_full = false) {
  std::string         Q_name    = is_all_tensor ? "Q_1d" : "Q";
  CeedEvalMode        eval_mode = CEED_EVAL_NONE;
  CeedElemRestriction elem_rstr;
  const bool          is_at_points_asm             = is_at_points && is_assemble;
  const bool          is_diag_single_comp          = is_at_points_asm && !is_full;
  bool                is_active_in[CEED_FIELD_MAX] = {false}, is_active_out[CEED_FIELD_MAX] = {false};

  if (is_at_points_asm) {
    for (CeedInt i = 0; i < num_input_fields; i++) CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_input_fields[i], &is_active_in[i]));
    if (is_diag_single_comp) {
      for (CeedInt i = 0; i < num_output_fields; i++) CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_output_fields[i], &is_active_out[i]));
    }
  }

  // Setup output arrays
  code << "\n";
  code << tab << "// -- Output field setup\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    const char *field_name;
    std::string var_suffix   = "_out_" + std::to_string(i);
    std::string out_num_comp = (is_diag_single_comp && is_active_out[i]) ? "1" : ("num_comp" + var_suffix);

    CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
    code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    switch (eval_mode) {
      case CEED_EVAL_NONE:
        if (is_at_points) {
          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "];\n";
        } else {
          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*" << (is_all_tensor && (max_dim >= 3) ? Q_name : "1")
               << "];\n";
        }
        break;
      case CEED_EVAL_INTERP:
        if (is_at_points) {
          // Accumulator for point data
          code << tab << "CeedScalar *s_c" << var_suffix << " = s_cheb_elem + " << cheb_out_offset[i] << ";\n";
          code << tab << "ZeroChebShared" << max_dim << "d<" << out_num_comp << ", " << Q_name << ">(data, s_c" << var_suffix << ");\n";
        } else {
          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*" << (is_all_tensor && (max_dim >= 3) ? Q_name : "1")
               << "];\n";
        }
        break;
      case CEED_EVAL_GRAD:
        if (is_at_points) {
          // Accumulator for point data
          code << tab << "CeedScalar *s_c" << var_suffix << " = s_cheb_elem + " << cheb_out_offset[i] << ";\n";
          code << tab << "ZeroChebShared" << max_dim << "d<" << out_num_comp << ", " << Q_name << ">(data, s_c" << var_suffix << ");\n";
        } else if (use_3d_slices) {
          // Accumulator for gradient slices
          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*" << Q_name << "];\n";
          code << tab << "for (CeedInt i = 0; i < num_comp" << var_suffix << "*" << Q_name << "; i++) r_q" << var_suffix
               << "[i] = (CeedScalar)0.0;\n";
        } else {
          code << tab << "CeedScalar r_q" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "*"
               << (is_all_tensor && (max_dim >= 3) ? Q_name : "1") << "];\n";
        }
        break;
      case CEED_EVAL_WEIGHT:
        break;
      case CEED_EVAL_DIV:
      case CEED_EVAL_CURL:
        data->use_fallback = true;
        break;  // TODO: Not implemented
    }
  }

  bool has_in_interp = false, has_in_grad = false;
  bool has_out_interp = false, has_out_grad = false;

  if (is_at_points) {
    // We need to handle batches of points
    code << "\n";
    code << tab << "// Note: Using batches of points\n";
    code << tab << "const CeedInt point_block_size = blockDim.x*blockDim.y;\n";

    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode mode = CEED_EVAL_NONE;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &mode));
      if (mode == CEED_EVAL_INTERP) has_in_interp = true;
      if (mode == CEED_EVAL_GRAD) has_in_grad = true;
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode mode = CEED_EVAL_NONE;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &mode));
      if (mode == CEED_EVAL_INTERP) has_out_interp = true;
      if (mode == CEED_EVAL_GRAD) has_out_grad = true;
    }
    code << tab << "__syncthreads();\n";
    code << "#if defined(OP_WARP_REDUCE_SIZE) && OP_WARP_REDUCE_SIZE\n";
    code << tab << "const CeedInt point_loop_bound = ((points_in_elem + point_block_size - 1) / point_block_size) * point_block_size;\n";
    code << tab << "for (CeedInt i = threadIdx.x + threadIdx.y*blockDim.x; i < point_loop_bound; i += point_block_size) {\n";
    tab.push();
    code << tab << "const bool valid_point = i < points_in_elem;\n";
    tab.pop();
    code << "#else\n";
    code << tab << "for (CeedInt i = threadIdx.x + threadIdx.y*blockDim.x; i < points_in_elem; i += point_block_size) {\n";
    tab.push();
    code << tab << "const bool valid_point = true;\n";
    code << "#endif\n";

    code << tab << "// -- Coordinates\n";
    code << tab << "CeedScalar r_x[max_dim] = {(CeedScalar)0.0};\n";
    code << tab << "if (valid_point) {\n";
    tab.push();
    code << tab << "ReadPoint<max_dim>(data, points_elem_offset, i, points.indices, points.coords, r_x);\n";
    tab.pop();
    code << tab << "}\n\n";

    const bool need_in_val = has_in_interp || (max_dim > 1 && has_in_grad);
    const bool need_in_der = has_in_grad;

    if (need_in_val || need_in_der) {
      code << tab << "// -- Shared Chebyshev basis evaluation (inputs)\n";
      if (need_in_val) {
        code << tab << "CeedScalar cheb_in_x[" << Q_name << "]";
        if (max_dim >= 2) code << ", cheb_in_y[" << Q_name << "]";
        if (max_dim >= 3) code << ", cheb_in_z[" << Q_name << "]";
        code << ";\n";
      }
      if (need_in_der) {
        code << tab << "CeedScalar cheb_in_dx[" << Q_name << "]";
        if (max_dim >= 2) code << ", cheb_in_dy[" << Q_name << "]";
        if (max_dim >= 3) code << ", cheb_in_dz[" << Q_name << "]";
        code << ";\n";
      }
      code << tab << "if (valid_point) {\n";
      tab.push();
      if (need_in_val) {
        code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[0], cheb_in_x);\n";
        if (max_dim >= 2) code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[1], cheb_in_y);\n";
        if (max_dim >= 3) code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[2], cheb_in_z);\n";
      }
      if (need_in_der) {
        code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[0], cheb_in_dx);\n";
        if (max_dim >= 2) code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[1], cheb_in_dy);\n";
        if (max_dim >= 3) code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[2], cheb_in_dz);\n";
      }
      tab.pop();
      code << tab << "}\n\n";
    }

    code << tab << "// -- Input fields\n";
    for (CeedInt i = 0; i < num_input_fields; i++) {
      const char   *field_name;
      const CeedInt f          = input_field_order[i];
      std::string   var_suffix = "_in_" + std::to_string(f);

      // Clang-tidy doesn't know this
      assert(f < num_input_fields && f < CEED_FIELD_MAX && f >= 0);

      CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[f], &field_name));
      code << tab << "// ---- Input field " << f << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[f], &eval_mode));
      // Basis action
      code << tab << "// EvalMode: " << CeedEvalModes[eval_mode] << "\n";
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          code << tab << "if (valid_point) {\n";
          tab.push();
          code << tab << "ReadPoint<num_comp" << var_suffix << ">(data, points_elem_offset, i, indices.inputs[" << f << "], d" << var_suffix
               << ", r_s" << var_suffix << ");\n";
          tab.pop();
          code << tab << "}\n";
          break;
        case CEED_EVAL_INTERP:
          if (is_at_points_asm && is_active_in[f]) {
            code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_s_1comp" << var_suffix << "[1] = {(CeedScalar)0.0};\n";
            code << tab << "if (valid_point) InterpAtPoints" << max_dim << "d<1, " << Q_name << ">(s_c" << var_suffix << ", cheb_in_x";
            if (max_dim >= 2) code << ", cheb_in_y";
            if (max_dim >= 3) code << ", cheb_in_z";
            code << ", r_s_1comp" << var_suffix << ");\n";
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt c = 0; c < num_comp" << var_suffix << "; c++) r_s" << var_suffix
                 << "[c] = (valid_point && c == active_comp) ? r_s_1comp" << var_suffix << "[0] : (CeedScalar)0.0;\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
            code << tab << "if (valid_point) InterpAtPoints" << max_dim << "d<num_comp" << var_suffix << ", " << Q_name << ">(s_c" << var_suffix
                 << ", cheb_in_x";
            if (max_dim >= 2) code << ", cheb_in_y";
            if (max_dim >= 3) code << ", cheb_in_z";
            code << ", r_s" << var_suffix << ");\n";
          }
          break;
        case CEED_EVAL_GRAD:
          if (is_at_points_asm && is_active_in[f]) {
            code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_s_1comp" << var_suffix << "[dim" << var_suffix << "] = {(CeedScalar)0.0};\n";
            code << tab << "if (valid_point) GradAtPoints" << max_dim << "d<1, " << Q_name << ">(s_c" << var_suffix;
            if (max_dim == 1) {
              code << ", cheb_in_dx";
            } else if (max_dim == 2) {
              code << ", cheb_in_x, cheb_in_dx, cheb_in_y, cheb_in_dy";
            } else {
              code << ", cheb_in_x, cheb_in_dx, cheb_in_y, cheb_in_dy, cheb_in_z, cheb_in_dz";
            }
            code << ", r_s_1comp" << var_suffix << ");\n";
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt c = 0; c < num_comp" << var_suffix << "; c++) {\n";
            tab.push();
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt d = 0; d < dim" << var_suffix << "; d++) r_s" << var_suffix << "[c + d*num_comp" << var_suffix
                 << "] = (valid_point && c == active_comp) ? r_s_1comp" << var_suffix << "[d] : (CeedScalar)0.0;\n";
            tab.pop();
            code << tab << "}\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
            code << tab << "if (valid_point) GradAtPoints" << max_dim << "d<num_comp" << var_suffix << ", " << Q_name << ">(s_c" << var_suffix;
            if (max_dim == 1) {
              code << ", cheb_in_dx";
            } else if (max_dim == 2) {
              code << ", cheb_in_x, cheb_in_dx, cheb_in_y, cheb_in_dy";
            } else {
              code << ", cheb_in_x, cheb_in_dx, cheb_in_y, cheb_in_dy, cheb_in_z, cheb_in_dz";
            }
            code << ", r_s" << var_suffix << ");\n";
          }
          break;
        case CEED_EVAL_WEIGHT:
          code << tab << "CeedScalar r_s" << var_suffix << "[1];\n";
          code << tab << "r_s" << var_suffix << "[0] = (CeedScalar)1.0;\n";
          break;
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
    code << "\n";
    code << tab << "// -- Output fields\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      const char *field_name;
      std::string var_suffix = "_out_" + std::to_string(i);

      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
      code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      // Basis action
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          break;
        case CEED_EVAL_INTERP:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          break;
        case CEED_EVAL_GRAD:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
          break;
          // LCOV_EXCL_START
        case CEED_EVAL_WEIGHT:
          break;  // Should not occur
                  // LCOV_EXCL_STOP
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }

  } else if (use_3d_slices) {
    // We treat quadrature points per slice in 3d to save registers
    code << "\n";
    code << tab << "// Note: Using planes of 3D elements\n";
    code << tab << "#pragma unroll\n";
    code << tab << "for (CeedInt q = 0; q < " << Q_name << "; q++) {\n";
    tab.push();
    code << tab << "// -- Input fields\n";
    for (CeedInt i = 0; i < num_input_fields; i++) {
      const char *field_name;
      std::string var_suffix = "_in_" + std::to_string(i);

      CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[i], &field_name));
      code << tab << "// ---- Input field " << i << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      // Basis action
      code << tab << "// EvalMode: " << CeedEvalModes[eval_mode] << "\n";
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          bool is_strided;

          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";

          CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
          CeedCallBackend(CeedElemRestrictionIsStrided(elem_rstr, &is_strided));
          if (is_strided) {
            bool    has_backend_strides;
            CeedInt num_elem, elem_size;

            CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
            CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
            CeedCallBackend(CeedElemRestrictionGetNumElements(elem_rstr, &num_elem));
            CeedInt strides[3] = {1, elem_size * num_elem, elem_size};

            if (!has_backend_strides) {
              CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
            }
            code << tab << "const CeedInt strides" << var_suffix << "_0 = " << strides[0] << ", strides" << var_suffix << "_1 = " << strides[1]
                 << ", strides" << var_suffix << "_2 = " << strides[2] << ";\n";
            code << tab << "ReadEVecSliceStrided3d<num_comp" << var_suffix << ", " << Q_name << ", strides" << var_suffix << "_0, strides"
                 << var_suffix << "_1, strides" << var_suffix << "_2>(data, elem, q, d" << var_suffix << ", r_s" << var_suffix << ");\n";
          } else {
            CeedInt                   comp_stride;
            CeedElemRestriction_Cuda *rstr_data;

            CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
            code << tab << "const CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
            CeedCallBackend(CeedElemRestrictionGetData(elem_rstr, &rstr_data));
            data->indices.inputs[i] = (CeedInt *)rstr_data->d_offsets;
            code << tab << "ReadEVecSliceStandard3d<num_comp" << var_suffix << ", comp_stride" << var_suffix << ", " << Q_name
                 << ">(data, elem, q, indices.inputs[" << i << "], d" << var_suffix << ", r_s" << var_suffix << ");\n";
          }
          CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
          break;
        case CEED_EVAL_INTERP:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          code << tab << "for (CeedInt j = 0; j < num_comp" << var_suffix << "; j++) {\n";
          tab.push();
          code << tab << "r_s" << var_suffix << "[j] = r_q" << var_suffix << "[q + j*" << Q_name << "];\n";
          tab.pop();
          code << tab << "}\n";
          break;
        case CEED_EVAL_GRAD:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
          code << tab << "GradColloSlice3d<num_comp" << var_suffix << ", " << Q_name << ", OP_T_1D>(data, q, r_q" << var_suffix << ", s_G"
               << var_suffix << ", r_s" << var_suffix << ");\n";
          break;
        case CEED_EVAL_WEIGHT:
          code << tab << "CeedScalar r_s" << var_suffix << "[1];\n";
          code << tab << "r_s" << var_suffix << "[0] = r_q" << var_suffix << "[q];\n";
          break;
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
    code << "\n";
    code << tab << "// -- Output fields\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      const char *field_name;
      std::string var_suffix = "_out_" + std::to_string(i);

      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
      code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      // Basis action
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          break;
        case CEED_EVAL_INTERP:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "];\n";
          break;
        case CEED_EVAL_GRAD:
          code << tab << "CeedScalar r_s" << var_suffix << "[num_comp" << var_suffix << "*dim" << var_suffix << "];\n";
          break;
          // LCOV_EXCL_START
        case CEED_EVAL_WEIGHT:
          break;  // Should not occur
                  // LCOV_EXCL_STOP
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
  } else {
    code << "\n";
    code << tab << "// Note: Using full elements\n";
    code << tab << "{\n";
    tab.push();
    code << tab << "// -- Input fields\n";
    for (CeedInt i = 0; i < num_input_fields; i++) {
      const char *field_name;

      CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[i], &field_name));
      code << tab << "// ---- Input field " << i << ": " << field_name << "\n";
      code << tab << "CeedScalar *r_s_in_" << i << " = r_q_in_" << i << ";\n";
    }
    code << tab << "// -- Output fields\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      const char *field_name;

      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
      code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
      code << tab << "CeedScalar *r_s_out_" << i << " = r_q_out_" << i << ";\n";
    }
  }

  // Input and output buffers
  code << "\n";
  code << tab << "// -- QFunction inputs and outputs\n";
  code << tab << "// ---- Inputs\n";
  code << tab << "CeedScalar *inputs[" << CeedIntMax(num_input_fields, 1) << "];\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    const char *field_name;

    CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[i], &field_name));
    code << tab << "// ------ Input field " << i << ": " << field_name << "\n";
    code << tab << "inputs[" << i << "] = r_s_in_" << i << ";\n";
  }
  code << tab << "// ---- Outputs\n";
  code << tab << "CeedScalar *outputs[" << CeedIntMax(num_output_fields, 1) << "];\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    const char *field_name;

    CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
    code << tab << "// ------ Output field " << i << ": " << field_name << "\n";
    code << tab << "outputs[" << i << "] = r_s_out_" << i << ";\n";
  }

  // Apply QFunction
  code << "\n";
  code << tab << "// -- Apply QFunction\n";
  if (is_at_points) {
    code << tab << "if (valid_point) {\n";
    tab.push();
  }
  code << tab << "" << qfunction_name << "(ctx, ";
  if (max_dim != 3 || is_at_points || use_3d_slices || !is_all_tensor) {
    code << "1";
  } else {
    code << Q_name;
  }
  code << ", inputs, outputs);\n";
  if (is_at_points) {
    tab.pop();
    code << tab << "}\n";
  }

  if (is_at_points) {
    const bool need_out_val = has_out_interp || (max_dim > 1 && has_out_grad);
    const bool need_out_der = has_out_grad;

    // Map back to coefficients
    code << "\n";
    if (need_out_val || need_out_der) {
      code << tab << "// -- Shared Chebyshev basis evaluation (outputs)\n";
      if (need_out_val) {
        code << tab << "CeedScalar cheb_out_x[" << Q_name << "]";
        if (max_dim >= 2) code << ", cheb_out_y[" << Q_name << "]";
        if (max_dim >= 3) code << ", cheb_out_z[" << Q_name << "]";
        code << ";\n";
      }
      if (need_out_der) {
        code << tab << "CeedScalar cheb_out_dx[" << Q_name << "]";
        if (max_dim >= 2) code << ", cheb_out_dy[" << Q_name << "]";
        if (max_dim >= 3) code << ", cheb_out_dz[" << Q_name << "]";
        code << ";\n";
      }
      code << tab << "if (valid_point) {\n";
      tab.push();
      if (need_out_val) {
        code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[0], cheb_out_x);\n";
        if (max_dim >= 2) code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[1], cheb_out_y);\n";
        if (max_dim >= 3) code << tab << "ChebyshevPolynomialsAtPoint<" << Q_name << ">(r_x[2], cheb_out_z);\n";
      }
      if (need_out_der) {
        code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[0], cheb_out_dx);\n";
        if (max_dim >= 2) code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[1], cheb_out_dy);\n";
        if (max_dim >= 3) code << tab << "ChebyshevDerivativeAtPoint<" << Q_name << ">(r_x[2], cheb_out_dz);\n";
      }
      tab.pop();
      code << tab << "}\n";
    }

    code << tab << "// -- Output fields\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      const char   *field_name;
      const CeedInt f          = output_field_order[i];
      std::string   var_suffix = "_out_" + std::to_string(f);

      // Clang-tidy doesn't know this
      assert(f < num_output_fields && f < CEED_FIELD_MAX && f >= 0);

      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[f], &field_name));
      code << tab << "// ---- Output field " << f << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[f], &eval_mode));
      // Basis action
      code << tab << "// EvalMode: " << CeedEvalModes[eval_mode] << "\n";
      switch (eval_mode) {
        case CEED_EVAL_NONE: {
          if (is_assemble) break;
          code << tab << "if (valid_point) {\n";
          tab.push();
          code << tab << "WritePoint<num_comp" << var_suffix << ">(data, points_elem_offset, i, indices.outputs[" << f << "]"
               << ", r_s" << var_suffix << ", d" << var_suffix << ");\n";
          tab.pop();
          code << tab << "}\n";
          break;
        }
        case CEED_EVAL_INTERP:
          if (is_diag_single_comp && is_active_out[f]) {
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_s_1comp" << var_suffix << "[1] = {(CeedScalar)0.0};\n";
            code << tab << "if (valid_point) {\n";
            tab.push();
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt c = 0; c < num_comp" << var_suffix << "; c++) {\n";
            tab.push();
            code << tab << "if (c == active_comp) r_s_1comp" << var_suffix << "[0] = r_s" << var_suffix << "[c];\n";
            tab.pop();
            code << tab << "}\n";
            tab.pop();
            code << tab << "}\n";
            code << tab << "InterpTransposeAtPoints" << max_dim << "d<1, " << Q_name
                 << ", OP_WARP_REDUCE_SIZE, OP_SINGLE_WARP_ELEM>(data, valid_point, r_s_1comp" << var_suffix << ", cheb_out_x";
            if (max_dim >= 2) code << ", cheb_out_y";
            if (max_dim >= 3) code << ", cheb_out_z";
            code << ", s_c" << var_suffix << ");\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            code << tab << "InterpTransposeAtPoints" << max_dim << "d<num_comp" << var_suffix << ", " << Q_name
                 << ", OP_WARP_REDUCE_SIZE, OP_SINGLE_WARP_ELEM>(data, valid_point, r_s" << var_suffix << ", cheb_out_x";
            if (max_dim >= 2) code << ", cheb_out_y";
            if (max_dim >= 3) code << ", cheb_out_z";
            code << ", s_c" << var_suffix << ");\n";
          }
          break;
        case CEED_EVAL_GRAD:
          if (is_diag_single_comp && is_active_out[f]) {
            code << tab << "{\n";
            tab.push();
            code << tab << "CeedScalar r_s_1comp" << var_suffix << "[dim" << var_suffix << "] = {(CeedScalar)0.0};\n";
            code << tab << "if (valid_point) {\n";
            tab.push();
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt c = 0; c < num_comp" << var_suffix << "; c++) {\n";
            tab.push();
            code << tab << "if (c == active_comp) {\n";
            tab.push();
            code << tab << "#pragma unroll\n";
            code << tab << "for (CeedInt d = 0; d < dim" << var_suffix << "; d++) r_s_1comp" << var_suffix << "[d] = r_s" << var_suffix
                 << "[c + d*num_comp" << var_suffix << "];\n";
            tab.pop();
            code << tab << "}\n";
            tab.pop();
            code << tab << "}\n";
            tab.pop();
            code << tab << "}\n";
            code << tab << "GradTransposeAtPoints" << max_dim << "d<1, " << Q_name
                 << ", OP_WARP_REDUCE_SIZE, OP_SINGLE_WARP_ELEM>(data, valid_point, r_s_1comp" << var_suffix;
            if (max_dim == 1) {
              code << ", cheb_out_dx";
            } else if (max_dim == 2) {
              code << ", cheb_out_x, cheb_out_dx, cheb_out_y, cheb_out_dy";
            } else {
              code << ", cheb_out_x, cheb_out_dx, cheb_out_y, cheb_out_dy, cheb_out_z, cheb_out_dz";
            }
            code << ", s_c" << var_suffix << ");\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            code << tab << "GradTransposeAtPoints" << max_dim << "d<num_comp" << var_suffix << ", " << Q_name
                 << ", OP_WARP_REDUCE_SIZE, OP_SINGLE_WARP_ELEM>(data, valid_point, r_s" << var_suffix;
            if (max_dim == 1) {
              code << ", cheb_out_dx";
            } else if (max_dim == 2) {
              code << ", cheb_out_x, cheb_out_dx, cheb_out_y, cheb_out_dy";
            } else {
              code << ", cheb_out_x, cheb_out_dx, cheb_out_y, cheb_out_dy, cheb_out_z, cheb_out_dz";
            }
            code << ", s_c" << var_suffix << ");\n";
          }
          break;
          // LCOV_EXCL_START
        case CEED_EVAL_WEIGHT:
          break;  // Should not occur
                  // LCOV_EXCL_STOP
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
  } else if (use_3d_slices) {
    // Copy or apply transpose grad, if needed
    code << "\n";
    code << tab << "// -- Output fields\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      const char *field_name;
      std::string var_suffix = "_out_" + std::to_string(i);

      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
      code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      // Basis action
      code << tab << "// EvalMode: " << CeedEvalModes[eval_mode] << "\n";
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          code << tab << "for (CeedInt j = 0; j < num_comp" << var_suffix << " ; j++) {\n";
          tab.push();
          code << tab << "r_q" << var_suffix << "[q + j*" << Q_name << "] = r_s" << var_suffix << "[j];\n";
          tab.pop();
          code << tab << "}\n";
          break;
        case CEED_EVAL_INTERP:
          code << tab << "for (CeedInt j = 0; j < num_comp" << var_suffix << " ; j++) {\n";
          tab.push();
          code << tab << "r_q" << var_suffix << "[q + j*" << Q_name << "] = r_s" << var_suffix << "[j];\n";
          tab.pop();
          code << tab << "}\n";
          break;
        case CEED_EVAL_GRAD:
          code << tab << "GradColloSliceTranspose3d<num_comp" << var_suffix << ", " << Q_name << ", OP_T_1D>(data, q, r_s" << var_suffix << ", s_G"
               << var_suffix << ", r_q" << var_suffix << ");\n";
          break;
          // LCOV_EXCL_START
        case CEED_EVAL_WEIGHT:
          break;  // Should not occur
                  // LCOV_EXCL_STOP
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          data->use_fallback = true;
          break;  // TODO: Not implemented
      }
    }
  }
  tab.pop();
  code << tab << "}\n";
  if (is_at_points) {
    code << tab << "__syncthreads();\n";
    for (CeedInt i = 0; i < num_output_fields; i++) {
      std::string var_suffix   = "_out_" + std::to_string(i);
      std::string out_num_comp = (is_diag_single_comp && is_active_out[i]) ? "1" : ("num_comp" + var_suffix);

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_INTERP || eval_mode == CEED_EVAL_GRAD) {
        code << tab << "CeedScalar r_c" << var_suffix << "[" << out_num_comp << "*" << (max_dim >= 3 ? Q_name : "1") << "];\n";
        code << tab << "LoadChebShared" << max_dim << "d<" << out_num_comp << ", " << Q_name << ">(data, s_c" << var_suffix << ", r_c" << var_suffix
             << ");\n";
      }
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Build single operator kernel
//------------------------------------------------------------------------------
// Choose minBlocksPerMultiprocessor for AtPoints __launch_bounds__ based on a target warp count per SM.
// On 32-thread warps, hardcoding 2 blocks/SM imposes no register cap (65536 / 64 > 255 regs/thread).
// Clamp against device_prop.maxBlocksPerMultiProcessor (16 on SM 7.5/8.6/8.9, 32 on SM 7.0/8.0/9.0+).
static CeedInt CeedOperatorAtPointsMinBlocksPerSM_Cuda_gen(const CeedInt max_block_threads, const CeedInt warp_size, const CeedInt max_blocks_per_sm,
                                                           const CeedInt Q_1d) {
  const CeedInt target_warps_per_sm = (Q_1d <= 4) ? 20 : 16;
  const CeedInt warps_per_block     = CeedDivUpInt(max_block_threads, warp_size);
  const CeedInt max_blocks          = max_blocks_per_sm > 0 ? max_blocks_per_sm : 16;

  return CeedIntMin(CeedIntMax(target_warps_per_sm / warps_per_block, 2), max_blocks);
}

extern "C" int CeedOperatorBuildKernel_Cuda_gen(CeedOperator op, bool *is_good_build) {
  bool                    is_all_tensor = true, is_all_nontensor = true, is_at_points = false, use_3d_slices = false;
  Ceed                    ceed;
  CeedInt                 Q = 0, Q_1d = 0, num_input_fields, num_output_fields, max_dim = 1, max_num_points = 0;
  CeedQFunctionField     *qf_input_fields, *qf_output_fields;
  CeedQFunction_Cuda_gen *qf_data;
  CeedQFunction           qf;
  CeedOperatorField      *op_input_fields, *op_output_fields;
  CeedOperator_Cuda_gen  *data;
  std::ostringstream      code;
  Tab                     tab;

  CeedCallBackend(CeedOperatorGetData(op, &data));
  {
    bool is_setup_done;

    CeedCallBackend(CeedOperatorIsSetupDone(op, &is_setup_done));
    if (is_setup_done) {
      *is_good_build = !data->use_fallback;
      return CEED_ERROR_SUCCESS;
    }
  }

  // Check field compatibility
  CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
  {
    bool has_shared_bases = true;

    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor    = is_all_tensor && is_tensor;
        is_all_nontensor = is_all_nontensor && !is_tensor;
        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor    = is_all_tensor && is_tensor;
        is_all_nontensor = is_all_nontensor && !is_tensor;

        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    // -- Fallback to ref if not all bases are shared
    if (!has_shared_bases) {
      *is_good_build = false;
      return CEED_ERROR_SUCCESS;
    }
  }
  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
  CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

  // Get operator data
  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  {
    CeedInt max_P = 0, max_P_1d = 0;

    CeedCallBackend(CeedOperatorBuildKernelData_Cuda_gen(ceed, num_input_fields, op_input_fields, qf_input_fields, num_output_fields,
                                                         op_output_fields, qf_output_fields, &max_P, &max_P_1d, &Q, &Q_1d, &max_dim, &is_all_tensor,
                                                         &use_3d_slices));
    if (data->use_fallback) {
      *is_good_build = false;
      CeedCallBackend(CeedOperatorSetSetupDone(op));
      CeedCallBackend(CeedDestroy(&ceed));
      CeedCallBackend(CeedQFunctionDestroy(&qf));
      return CEED_ERROR_SUCCESS;
    }
    data->max_P_1d = is_all_tensor ? max_P_1d : max_P;
  }
  // Not "Backend does not implement" because I would like this to error loudly in CI
  CeedCheck(!is_at_points || is_all_tensor, ceed, CEED_ERROR_UNSUPPORTED, "At-points operator application requires tensor-product bases");
  if (is_at_points) {
    CeedInt                   coords_dim = 0;
    CeedElemRestriction_Cuda *rstr_data;
    CeedElemRestriction       rstr_points = NULL;

    CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
    CeedCallBackend(CeedElemRestrictionGetMaxPointsInElement(rstr_points, &max_num_points));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(rstr_points, &coords_dim));
    CeedCallBackend(CeedElemRestrictionGetData(rstr_points, &rstr_data));
    data->points.indices = (CeedInt *)rstr_data->d_offsets_at_points;
    CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
    if (max_dim == 0) max_dim = coords_dim;
  }
  if (max_dim == 0) max_dim = 1;
  data->dim = max_dim;
  if (is_at_points) use_3d_slices = false;
  if (Q_1d == 0) {
    if (is_at_points) {
      Q_1d = 1;
    } else {
      CeedCallBackend(CeedOperatorGetNumQuadraturePoints(op, &Q_1d));
    }
  }
  if (Q == 0) Q = Q_1d;
  data->Q    = Q;
  data->Q_1d = Q_1d;

  // Check for restriction only identity operator
  {
    bool is_identity_qf;

    CeedCallBackend(CeedQFunctionIsIdentity(qf, &is_identity_qf));
    if (is_identity_qf) {
      CeedEvalMode eval_mode_in, eval_mode_out;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[0], &eval_mode_in));
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[0], &eval_mode_out));
      CeedCheck(eval_mode_in != CEED_EVAL_NONE || eval_mode_out != CEED_EVAL_NONE, ceed, CEED_ERROR_BACKEND,
                "Backend does not implement restriction only identity operators");
    }
  }

  // Add atomicAdd function for old NVidia architectures
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallBackend(cudaGetDeviceProperties(&prop, ceed_data->device_id));
    if ((prop.major < 6) && (CEED_SCALAR_TYPE != CEED_SCALAR_FP32)) {
      code << tab << "// AtomicAdd fallback source\n";
      code << tab << "#include <ceed/jit-source/cuda/cuda-atomic-add-fallback.h>\n\n";
    }
  }

  // Load basis source files
  if (!is_all_nontensor) {
    code << tab << "// Tensor basis source\n";
    code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-templates.h>\n\n";
  }
  if (!is_all_tensor) {
    code << tab << "// Non-tensor basis source\n";
    code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-nontensor-templates.h>\n\n";
  }
  if (!is_all_tensor && !is_all_nontensor) {
    code << "// Tensor basis source\n";
    code << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-flattened-templates.h>\n\n";
  }
  if (is_at_points) {
    code << "// AtPoints basis source\n";
    code << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-at-points-templates.h>\n\n";
  }
  code << "// CodeGen operator source\n";
  code << "#include <ceed/jit-source/cuda/cuda-gen-templates.h>\n\n";

  // Get QFunction name
  std::string qfunction_name(qf_data->qfunction_name);
  std::string operator_name;

  operator_name = "CeedOperator_" + qfunction_name + "_Cuda_Gen";

  // Define CEED_Q_VLA
  code << "\n" << tab << "#undef CEED_Q_VLA\n";
  if (max_dim != 3 || is_at_points || use_3d_slices || !is_all_tensor) {
    code << tab << "#define CEED_Q_VLA 1\n\n";
  } else {
    code << tab << "#define CEED_Q_VLA " << Q_1d << "\n\n";
  }

  // Add user QFunction source
  {
    const char *source_path;

    CeedCallBackend(CeedQFunctionGetSourcePath(qf, &source_path));
    CeedCheck(source_path, ceed, CEED_ERROR_UNSUPPORTED, "/gpu/cuda/gen backend requires QFunction source code file");

    code << tab << "// User QFunction source\n";
    code << tab << "#include \"" << source_path << "\"\n\n";
  }

  // Setup
  code << "\n" << tab << "// -----------------------------------------------------------------------------\n";
  code << tab << "// Operator Kernel\n";
  code << tab << "// \n";
  code << tab << "// d_[in,out]_i:   CeedVector device array\n";
  code << tab << "// r_[in,out]_e_i: Element vector register\n";
  code << tab << "// r_[in,out]_q_i: Quadrature space vector register\n";
  code << tab << "// r_[in,out]_c_i: AtPoints Chebyshev coefficients register\n";
  code << tab << "// r_[in,out]_s_i: Quadrature space slice vector register\n";
  code << tab << "// \n";
  code << tab << "// s_B_[in,out]_i: Interpolation matrix, shared memory\n";
  code << tab << "// s_G_[in,out]_i: Gradient matrix, shared memory\n";
  code << tab << "// -----------------------------------------------------------------------------\n";
  if (is_at_points) {
    code << tab << "extern \"C\" __global__ __launch_bounds__(OP_MAX_THREADS_PER_BLOCK, OP_MIN_BLOCKS_PER_SM) void " << operator_name
         << "(CeedInt num_elem, void* ctx, FieldsInt_Cuda indices, Fields_Cuda fields, Fields_Cuda B, Fields_Cuda G, CeedScalar *W, Points_Cuda "
            "points) {\n";
  } else {
    code << tab << "extern \"C\" __global__ void " << operator_name
         << "(CeedInt num_elem, void* ctx, FieldsInt_Cuda indices, Fields_Cuda fields, Fields_Cuda B, Fields_Cuda G, CeedScalar *W, Points_Cuda "
            "points) {\n";
  }
  tab.push();

  // Scratch buffers
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_WEIGHT) {  // Skip CEED_EVAL_WEIGHT
      code << tab << "const CeedScalar *__restrict__ d_in_" << i << " = fields.inputs[" << i << "];\n";
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    code << tab << "CeedScalar *__restrict__ d_out_" << i << " = fields.outputs[" << i << "];\n";
  }

  code << tab << "const CeedInt max_dim = " << max_dim << ";\n";
  if (!is_all_tensor) {
    code << tab << "const CeedInt Q = " << Q << ";\n";
  }
  if (!is_all_nontensor) {
    code << tab << "const CeedInt Q_1d = " << Q_1d << ";\n";
  }

  // Shared data
  code << tab << "extern __shared__ CeedScalar slice[];\n";
  code << tab << "SharedData_Cuda data;\n";
  code << tab << "data.t_id_x = threadIdx.x;\n";
  code << tab << "data.t_id_y = threadIdx.y;\n";
  code << tab << "data.t_id_z = threadIdx.z;\n";
  code << tab << "data.t_id   = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.y*blockDim.x;\n";
  if (is_at_points) {
    code << tab << "const CeedInt slice_stride = OP_T_1D" << ((!is_all_tensor || max_dim == 1) ? "" : "*OP_T_1D") << " + (blockDim.z > 1 ? 1 : 0);\n";
    code << tab << "data.slice  = slice + data.t_id_z*slice_stride;\n";
  } else {
    code << tab << "data.slice  = slice + data.t_id_z*OP_T_1D" << ((!is_all_tensor || max_dim == 1) ? "" : "*OP_T_1D") << ";\n";
  }

  // -- Determine input mat reuse
  FieldReuse_Cuda input_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    input_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_input_fields; i++) {
    bool         is_tensor = true;
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode_i));
    if (eval_mode_i == CEED_EVAL_WEIGHT) continue;
    CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis_i));
    CeedCallBackend(CeedBasisIsTensor(basis_i, &is_tensor));
    for (CeedInt j = 0; (input_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          input_matrix_reuse[i].index     = j;
          input_matrix_reuse[i].is_input  = true;
          input_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            input_matrix_reuse[i].index     = j;
            input_matrix_reuse[i].is_input  = true;
            input_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // -- Determine output mat reuse
  FieldReuse_Cuda output_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_output_fields; i++) {
    output_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool         is_tensor = true;
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode_i));
    CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis_i));
    CeedCallBackend(CeedBasisIsTensor(basis_i, &is_tensor));
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < num_input_fields); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          output_matrix_reuse[i].index     = j;
          output_matrix_reuse[i].is_input  = true;
          output_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            output_matrix_reuse[i].index     = j;
            output_matrix_reuse[i].is_input  = true;
            output_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          output_matrix_reuse[i].index     = j;
          output_matrix_reuse[i].is_input  = false;
          output_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            output_matrix_reuse[i].index     = j;
            output_matrix_reuse[i].is_input  = false;
            output_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // Initialize constants, and matrices B and G
  code << "\n" << tab << "// Input field constants and basis data\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_input_fields[i], qf_input_fields[i], input_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, true, is_all_tensor, is_at_points, use_3d_slices, false));
  }
  code << "\n" << tab << "// Output field constants and basis data\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_output_fields[i], qf_output_fields[i], output_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, false, is_all_tensor, is_at_points, use_3d_slices, false));
  }

  // Loop over all elements
  code << "\n" << tab << "// Element loop\n";
  code << tab << "__syncthreads();\n";
  code << tab << "for (CeedInt elem = blockIdx.x*blockDim.z + threadIdx.z; elem < num_elem; elem += gridDim.x*blockDim.z) {\n";
  tab.push();

  // -- Compute minimum buffer space needed
  CeedInt max_rstr_buffer_size = 1;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE && eval_mode != CEED_EVAL_WEIGHT) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  code << tab << "// Scratch restriction buffer space\n";
  code << tab << "CeedScalar r_e_scratch[" << max_rstr_buffer_size << "];\n";

  // -- Determine best input field processing order
  CeedInt field_rstr_in_buffer[CEED_FIELD_MAX], field_cheb_in_buffer[CEED_FIELD_MAX], input_field_order[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    field_rstr_in_buffer[i] = -1;
    field_cheb_in_buffer[i] = i;
    input_field_order[i]    = -1;
  }
  {
    bool    is_ordered[CEED_FIELD_MAX];
    CeedInt curr_index = 0;

    for (CeedInt i = 0; i < num_input_fields; i++) is_ordered[i] = false;
    // Always do direct global reads (CEED_EVAL_NONE) first to avoid syncing between reads
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        field_rstr_in_buffer[i]         = i;
        is_ordered[i]                   = true;
        input_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedVector          vec_i;
      CeedElemRestriction rstr_i;
      CeedBasis           basis_i;

      if (is_ordered[i]) continue;
      field_rstr_in_buffer[i]       = i;
      is_ordered[i]                 = true;
      input_field_order[curr_index] = i;
      curr_index++;
      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec_i));
      if (vec_i == CEED_VECTOR_NONE) continue;  // CEED_EVAL_WEIGHT
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &rstr_i));
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis_i));
      for (CeedInt j = i + 1; j < num_input_fields; j++) {
        CeedVector          vec_j;
        CeedElemRestriction rstr_j;
        CeedBasis           basis_j;

        if (is_ordered[j]) continue;
        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[j], &vec_j));
        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[j], &rstr_j));
        CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
        if (rstr_i == rstr_j && vec_i == vec_j) {
          field_rstr_in_buffer[j] = i;
          if (is_at_points && basis_i != CEED_BASIS_NONE && basis_i == basis_j) {
            field_cheb_in_buffer[j] = i;
          }
          is_ordered[j]                 = true;
          input_field_order[curr_index] = j;
          curr_index++;
        }
        CeedCallBackend(CeedVectorDestroy(&vec_j));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_j));
        CeedCallBackend(CeedBasisDestroy(&basis_j));
      }
      CeedCallBackend(CeedVectorDestroy(&vec_i));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_i));
      CeedCallBackend(CeedBasisDestroy(&basis_i));
    }
  }

  CeedInt output_field_order[CEED_FIELD_MAX] = {-1};
  {
    bool    is_ordered[CEED_FIELD_MAX] = {false};
    CeedInt curr_index                 = 0;

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        is_ordered[i]                    = true;
        output_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      if (is_ordered[i]) continue;
      is_ordered[i]                    = true;
      output_field_order[curr_index++] = i;
    }
  }

  CeedInt cheb_shared_stride = 0, cheb_in_offset[CEED_FIELD_MAX], cheb_out_offset[CEED_FIELD_MAX];
  if (is_at_points) {
    // -- Persistent shared memory for AtPoints Chebyshev coefficients
    bool use_shared_cheb = false;

    CeedCallBackend(CeedOperatorComputeAtPointsSharedCheb_Cuda_gen(num_input_fields, op_input_fields, qf_input_fields, field_cheb_in_buffer,
                                                                   num_output_fields, op_output_fields, qf_output_fields, max_dim, Q_1d,
                                                                   cheb_in_offset, cheb_out_offset, &cheb_shared_stride, &use_shared_cheb));
    if (!use_shared_cheb) {
      data->use_fallback = true;
      *is_good_build     = false;
      CeedCallBackend(CeedOperatorSetSetupDone(op));
      CeedCallBackend(CeedDestroy(&ceed));
      CeedCallBackend(CeedQFunctionDestroy(&qf));
      return CEED_ERROR_SUCCESS;
    }
    data->shared_mem_per_elem = cheb_shared_stride;
    code << tab << "const CeedInt points_elem_offset = points.indices[elem];\n";
    code << tab << "const CeedInt points_in_elem = points.indices[elem + 1] - points_elem_offset;\n";
    code << tab << "if (blockDim.z == 1 && points_in_elem == 0) continue;\n";
    if (cheb_shared_stride > 0) {
      code << tab << "CeedScalar *s_cheb_elem = slice + blockDim.z*slice_stride + data.t_id_z*" << cheb_shared_stride << ";\n";
    }
  }

  // -- Input restriction and basis
  code << "\n" << tab << "// -- Input field restrictions and basis actions\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    const char   *field_name;
    const CeedInt f = input_field_order[i];

    CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[f], &field_name));
    code << tab << "// ---- Input field " << f << ": " << field_name << "\n";

    // ---- Restriction
    CeedCallBackend(CeedOperatorBuildKernelRestriction_Cuda_gen(code, data, tab, f, field_rstr_in_buffer, op_input_fields[f], qf_input_fields[f],
                                                                max_dim, Q_1d, true, is_all_tensor, is_at_points, use_3d_slices));

    // ---- Basis action
    CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, f, field_cheb_in_buffer, cheb_in_offset, op_input_fields[f],
                                                          qf_input_fields[f], max_dim, Q_1d, true, is_all_tensor, is_at_points, use_3d_slices));
  }

  // -- Q function
  CeedCallBackend(CeedOperatorBuildKernelQFunction_Cuda_gen(code, data, tab, max_dim, num_input_fields, input_field_order, op_input_fields,
                                                            qf_input_fields, num_output_fields, output_field_order, cheb_out_offset, op_output_fields,
                                                            qf_output_fields, qfunction_name, is_all_tensor, is_at_points, use_3d_slices, false));

  // -- Output basis and restriction
  code << "\n" << tab << "// -- Output field basis action and restrictions\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    const char *field_name;

    CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
    code << tab << "// ---- Output field " << i << ": " << field_name << "\n";

    // ---- Basis action
    CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, i, NULL, NULL, op_output_fields[i], qf_output_fields[i], max_dim, Q_1d,
                                                          false, is_all_tensor, is_at_points, use_3d_slices));

    // ---- Restriction
    CeedCallBackend(CeedOperatorBuildKernelRestriction_Cuda_gen(code, data, tab, i, NULL, op_output_fields[i], qf_output_fields[i], max_dim, Q_1d,
                                                                false, is_all_tensor, is_at_points, use_3d_slices));
  }

  // Close loop and function
  tab.pop();
  code << tab << "}\n";
  tab.pop();
  code << tab << "}\n";
  code << tab << "// -----------------------------------------------------------------------------\n\n";

  // Compile
  {
    bool          is_compile_good = false;
    const CeedInt T_1d            = CeedIntMax(is_all_tensor ? Q_1d : Q, data->max_P_1d);

    if (is_at_points) {
      CeedInt    point_block_x, point_block_y, T_1d_points;
      Ceed_Cuda *cuda_data;

      CeedCallBackend(CeedGetData(ceed, &cuda_data));
      CeedCallBackend(CeedOperatorComputeAtPointsThreadBlock_Cuda_gen(ceed, max_dim, T_1d, max_num_points, is_all_tensor, &point_block_x,
                                                                      &point_block_y, &T_1d_points));
      data->thread_1d     = T_1d_points;
      data->point_block_x = point_block_x;
      data->point_block_y = point_block_y;

      const CeedInt warp_size         = cuda_data->device_prop.warpSize > 0 ? cuda_data->device_prop.warpSize : 32;
      const CeedInt elem_threads      = point_block_x * point_block_y;
      const CeedInt block_z           = elem_threads < warp_size ? CeedIntMax(warp_size / elem_threads, 1) : 1;
      const CeedInt max_blocks_per_sm = cuda_data->device_prop.maxBlocksPerMultiProcessor;

      const CeedInt max_block_threads = elem_threads * block_z;
      const CeedInt min_blocks_per_sm = CeedOperatorAtPointsMinBlocksPerSM_Cuda_gen(max_block_threads, warp_size, max_blocks_per_sm, Q_1d);
      const bool    is_subwarp_pow2   = (elem_threads > 0) && (elem_threads <= warp_size) && ((elem_threads & (elem_threads - 1)) == 0);
      const bool    is_warp_mult      = (elem_threads >= warp_size) && ((elem_threads % warp_size) == 0);
      const bool    q_low_order       = (max_dim == 1 && Q_1d <= 16) || (max_dim >= 2 && Q_1d <= 4);
      const CeedInt warp_reduce_size  = ((is_subwarp_pow2 || is_warp_mult) && q_low_order) ? CeedIntMin(elem_threads, warp_size) : 0;
      const CeedInt single_warp_elem  = (elem_threads <= warp_size) ? 1 : 0;

      CeedCallBackend(CeedTryCompile_Cuda(ceed, code.str().c_str(), operator_name.c_str(), &is_compile_good, &data->module, 5, "OP_T_1D", T_1d_points,
                                          "OP_MAX_THREADS_PER_BLOCK", max_block_threads, "OP_MIN_BLOCKS_PER_SM", min_blocks_per_sm,
                                          "OP_WARP_REDUCE_SIZE", warp_reduce_size, "OP_SINGLE_WARP_ELEM", single_warp_elem));
    } else {
      data->thread_1d = T_1d;
      CeedCallBackend(CeedTryCompile_Cuda(ceed, code.str().c_str(), operator_name.c_str(), &is_compile_good, &data->module, 1, "OP_T_1D", T_1d));
    }
    if (is_compile_good) {
      *is_good_build = true;
      CeedCallBackend(CeedGetKernel_Cuda(ceed, data->module, operator_name.c_str(), &data->op));
    } else {
      *is_good_build     = false;
      data->use_fallback = true;
    }
  }
  CeedCallBackend(CeedOperatorSetSetupDone(op));
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Build AtPoints assembly operator kernel
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelAssemblyAtPoints_Cuda_gen(CeedOperator op, bool is_full, bool *is_good_build) {
  bool                    is_all_tensor = true, use_3d_slices = false;
  Ceed                    ceed;
  CeedInt                 Q, Q_1d, num_input_fields, num_output_fields, max_dim = 1, max_num_points = 0;
  CeedQFunctionField     *qf_input_fields, *qf_output_fields;
  CeedQFunction_Cuda_gen *qf_data;
  CeedQFunction           qf;
  CeedOperatorField      *op_input_fields, *op_output_fields;
  CeedOperator_Cuda_gen  *data;
  std::ostringstream      code;
  Tab                     tab;

  // Retrieve operator data
  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetData(op, &data));

  // Check compatibility
  {
    bool is_at_points;

    CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
    CeedCheck(is_at_points, ceed, CEED_ERROR_BACKEND, "Only AtPoints operator assembly supported");
  }

  // Check field compatibility
  CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
  {
    bool has_shared_bases = true;

    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor = is_all_tensor && is_tensor;
        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor = is_all_tensor && is_tensor;

        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    // -- Fallback to ref if not all bases are shared
    if (!has_shared_bases) {
      data->use_assembly_fallback = true;
      *is_good_build              = false;
      CeedCallBackend(CeedDestroy(&ceed));
      return CEED_ERROR_SUCCESS;
    }
    // Not "Backend does not implement" because I would like this to error loudly in CI
    CeedCheck(is_all_tensor, ceed, CEED_ERROR_UNSUPPORTED, "At-points assembly is only supported for tensor-product bases");
  }

  Q       = data->Q;
  Q_1d    = data->Q_1d;
  max_dim = data->dim;
  {
    CeedElemRestriction rstr_points = NULL;

    CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
    CeedCallBackend(CeedElemRestrictionGetMaxPointsInElement(rstr_points, &max_num_points));
    CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
  }
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
  CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

  // Verify active fields support 1-component assembly skipping
  {
    bool    has_active_in = false, is_active_ok = true;
    CeedInt active_num_comp = 0, active_P_1d = 0;

    for (CeedInt i = 0; i < num_input_fields && is_active_ok; i++) {
      bool is_active = false;

      CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_input_fields[i], &is_active));
      if (!is_active) continue;
      has_active_in                 = true;
      bool                is_tensor = true;
      CeedEvalMode        eval_mode;
      CeedBasis           basis;
      CeedElemRestriction elem_rstr;
      CeedInt             num_comp = 0, P_1d = 0;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
      if (basis != CEED_BASIS_NONE) CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (basis == CEED_BASIS_NONE || !is_tensor || (eval_mode != CEED_EVAL_INTERP && eval_mode != CEED_EVAL_GRAD)) {
        is_active_ok = false;
      } else {
        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
        CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
        if (active_num_comp == 0) {
          active_num_comp = num_comp;
          active_P_1d     = P_1d;
        } else if (num_comp != active_num_comp || P_1d != active_P_1d) {
          is_active_ok = false;
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
    for (CeedInt i = 0; i < num_output_fields && is_active_ok; i++) {
      bool is_active = false;

      CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_output_fields[i], &is_active));
      if (!is_active) continue;
      bool                is_tensor = true;
      CeedEvalMode        eval_mode;
      CeedBasis           basis;
      CeedElemRestriction elem_rstr;
      CeedInt             num_comp = 0, P_1d = 0;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      if (basis != CEED_BASIS_NONE) CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (basis == CEED_BASIS_NONE || !is_tensor || (eval_mode != CEED_EVAL_INTERP && eval_mode != CEED_EVAL_GRAD)) {
        is_active_ok = false;
      } else if (!is_full) {
        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
        CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
        if (num_comp != active_num_comp || P_1d != active_P_1d) is_active_ok = false;
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
    if (!has_active_in || !is_active_ok) {
      data->use_assembly_fallback = true;
      *is_good_build              = false;
      CeedCallBackend(CeedDestroy(&ceed));
      CeedCallBackend(CeedQFunctionDestroy(&qf));
      return CEED_ERROR_SUCCESS;
    }
  }

  // Add atomicAdd function for old NVidia architectures
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallBackend(cudaGetDeviceProperties(&prop, ceed_data->device_id));
    if ((prop.major < 6) && (CEED_SCALAR_TYPE != CEED_SCALAR_FP32)) {
      code << tab << "// AtomicAdd fallback source\n";
      code << tab << "#include <ceed/jit-source/cuda/cuda-atomic-add-fallback.h>\n\n";
    }
  }

  // Load basis source files
  code << tab << "// Tensor basis source\n";
  code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-templates.h>\n\n";
  code << tab << "// AtPoints basis source\n";
  code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-at-points-templates.h>\n\n";
  code << tab << "// CodeGen operator source\n";
  code << tab << "#include <ceed/jit-source/cuda/cuda-gen-templates.h>\n\n";

  // Get QFunction name
  std::string qfunction_name(qf_data->qfunction_name);
  std::string operator_name;

  if (is_full) {
    operator_name = "CeedOperatorLinearAssembleSingleAtPoints_" + qfunction_name + "_Cuda_Gen";
  } else {
    operator_name = "CeedOperatorLinearAssembleDiagonalAtPoints_" + qfunction_name + "_Cuda_Gen";
  }

  // Define CEED_Q_VLA
  code << "\n" << tab << "#undef CEED_Q_VLA\n";
  code << tab << "#define CEED_Q_VLA 1\n\n";

  // Add user QFunction source
  {
    const char *source_path;

    CeedCallBackend(CeedQFunctionGetSourcePath(qf, &source_path));
    CeedCheck(source_path, ceed, CEED_ERROR_UNSUPPORTED, "/gpu/cuda/gen backend requires QFunction source code file");

    code << tab << "// User QFunction source\n";
    code << tab << "#include \"" << source_path << "\"\n\n";
  }

  // Setup
  code << "\n" << tab << "// -----------------------------------------------------------------------------\n";
  code << tab << "// Operator Assembly Kernel\n";
  code << tab << "// \n";
  code << tab << "// d_[in,out]_i:   CeedVector device array\n";
  code << tab << "// r_[in,out]_e_i: Element vector register\n";
  code << tab << "// r_[in,out]_q_i: Quadrature space vector register\n";
  code << tab << "// r_[in,out]_c_i: AtPoints Chebyshev coefficients register\n";
  code << tab << "// r_[in,out]_s_i: Quadrature space slice vector register\n";
  code << tab << "// \n";
  code << tab << "// s_B_[in,out]_i: Interpolation matrix, shared memory\n";
  code << tab << "// s_G_[in,out]_i: Gradient matrix, shared memory\n";
  code << tab << "// -----------------------------------------------------------------------------\n";
  code << tab << "extern \"C\" __global__ __launch_bounds__(OP_MAX_THREADS_PER_BLOCK, OP_MIN_BLOCKS_PER_SM) void " << operator_name
       << "(CeedInt num_elem, void* ctx, FieldsInt_Cuda indices, Fields_Cuda fields, Fields_Cuda B, Fields_Cuda G, CeedScalar *W, Points_Cuda "
          "points, CeedScalar *__restrict__ values_array) {\n";
  tab.push();

  // Scratch buffers
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_WEIGHT) {  // Skip CEED_EVAL_WEIGHT
      code << tab << "const CeedScalar *__restrict__ d_in_" << i << " = fields.inputs[" << i << "];\n";
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    code << tab << "CeedScalar *__restrict__ d_out_" << i << " = fields.outputs[" << i << "];\n";
  }

  code << tab << "const CeedInt max_dim = " << max_dim << ";\n";
  code << tab << "const CeedInt Q_1d = " << Q_1d << ";\n";

  // Shared data
  code << tab << "extern __shared__ CeedScalar slice[];\n";
  code << tab << "SharedData_Cuda data;\n";
  code << tab << "data.t_id_x = threadIdx.x;\n";
  code << tab << "data.t_id_y = threadIdx.y;\n";
  code << tab << "data.t_id_z = threadIdx.z;\n";
  code << tab << "data.t_id   = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.y*blockDim.x;\n";
  code << tab << "const CeedInt slice_stride = OP_T_1D" << ((!is_all_tensor || max_dim == 1) ? "" : "*OP_T_1D") << " + (blockDim.z > 1 ? 1 : 0);\n";
  code << tab << "data.slice  = slice + data.t_id_z*slice_stride;\n";

  // -- Determine input mat reuse
  FieldReuse_Cuda input_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    input_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode_i));
    if (eval_mode_i == CEED_EVAL_WEIGHT) continue;
    CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis_i));
    for (CeedInt j = 0; (input_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        input_matrix_reuse[i].index     = j;
        input_matrix_reuse[i].is_input  = true;
        input_matrix_reuse[i].eval_mode = eval_mode_j;
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // -- Determine output mat reuse
  FieldReuse_Cuda output_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_output_fields; i++) {
    output_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode_i));
    CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis_i));
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < num_input_fields); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        output_matrix_reuse[i].index     = j;
        output_matrix_reuse[i].is_input  = true;
        output_matrix_reuse[i].eval_mode = eval_mode_j;
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[j], &basis_j));
      if (basis_i == basis_j) {
        output_matrix_reuse[i].index     = j;
        output_matrix_reuse[i].is_input  = false;
        output_matrix_reuse[i].eval_mode = eval_mode_j;
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // Initialize constants, and matrices B and G
  code << "\n" << tab << "// Input field constants and basis data\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_input_fields[i], qf_input_fields[i], input_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, true, is_all_tensor, true, use_3d_slices, false));
  }
  code << "\n" << tab << "// Output field constants and basis data\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_output_fields[i], qf_output_fields[i], output_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, false, is_all_tensor, true, use_3d_slices, false));
  }

  // Loop over all elements
  code << "\n" << tab << "// Element loop\n";
  code << tab << "__syncthreads();\n";
  code << tab << "for (CeedInt elem = blockIdx.x*blockDim.z + threadIdx.z; elem < num_elem; elem += gridDim.x*blockDim.z) {\n";
  tab.push();

  // -- Compute minimum buffer space needed
  CeedInt max_rstr_buffer_size = 1;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE && eval_mode != CEED_EVAL_WEIGHT) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  code << tab << "// Scratch restriction buffer space\n";
  code << tab << "CeedScalar r_e_scratch[" << max_rstr_buffer_size << "];\n";

  // -- Determine best input field processing order
  CeedInt field_rstr_in_buffer[CEED_FIELD_MAX], field_cheb_in_buffer[CEED_FIELD_MAX], input_field_order[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    field_rstr_in_buffer[i] = -1;
    field_cheb_in_buffer[i] = i;
    input_field_order[i]    = -1;
  }
  {
    bool    is_ordered[CEED_FIELD_MAX];
    CeedInt curr_index = 0;

    for (CeedInt i = 0; i < num_input_fields; i++) is_ordered[i] = false;
    // Always do direct global reads (CEED_EVAL_NONE) first to avoid syncing between reads
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        field_rstr_in_buffer[i]         = i;
        is_ordered[i]                   = true;
        input_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedVector          vec_i;
      CeedElemRestriction rstr_i;
      CeedBasis           basis_i;

      if (is_ordered[i]) continue;
      field_rstr_in_buffer[i]       = i;
      is_ordered[i]                 = true;
      input_field_order[curr_index] = i;
      curr_index++;
      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec_i));
      if (vec_i == CEED_VECTOR_NONE) continue;  // CEED_EVAL_WEIGHT
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &rstr_i));
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis_i));
      for (CeedInt j = i + 1; j < num_input_fields; j++) {
        CeedVector          vec_j;
        CeedElemRestriction rstr_j;
        CeedBasis           basis_j;

        if (is_ordered[j]) continue;
        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[j], &vec_j));
        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[j], &rstr_j));
        CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
        if (rstr_i == rstr_j && vec_i == vec_j) {
          field_rstr_in_buffer[j] = i;
          if (basis_i != CEED_BASIS_NONE && basis_i == basis_j) {
            field_cheb_in_buffer[j] = i;
          }
          is_ordered[j]                 = true;
          input_field_order[curr_index] = j;
          curr_index++;
        }
        CeedCallBackend(CeedVectorDestroy(&vec_j));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_j));
        CeedCallBackend(CeedBasisDestroy(&basis_j));
      }
      CeedCallBackend(CeedVectorDestroy(&vec_i));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_i));
      CeedCallBackend(CeedBasisDestroy(&basis_i));
    }
  }

  CeedInt output_field_order[CEED_FIELD_MAX] = {-1};
  {
    bool    is_ordered[CEED_FIELD_MAX] = {false};
    CeedInt curr_index                 = 0;

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        is_ordered[i]                    = true;
        output_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      if (is_ordered[i]) continue;
      is_ordered[i]                    = true;
      output_field_order[curr_index++] = i;
    }
  }

  // -- Persistent shared memory for AtPoints Chebyshev coefficients
  CeedInt cheb_shared_stride = 0, cheb_in_offset[CEED_FIELD_MAX], cheb_out_offset[CEED_FIELD_MAX];
  {
    bool use_shared_cheb = false;

    CeedCallBackend(CeedOperatorComputeAtPointsSharedCheb_Cuda_gen(num_input_fields, op_input_fields, qf_input_fields, field_cheb_in_buffer,
                                                                   num_output_fields, op_output_fields, qf_output_fields, max_dim, Q_1d,
                                                                   cheb_in_offset, cheb_out_offset, &cheb_shared_stride, &use_shared_cheb, true,
                                                                   is_full));
    if (!use_shared_cheb) {
      data->use_assembly_fallback = true;
      *is_good_build              = false;
      CeedCallBackend(CeedDestroy(&ceed));
      CeedCallBackend(CeedQFunctionDestroy(&qf));
      return CEED_ERROR_SUCCESS;
    }
  }
  if (is_full) {
    data->shared_mem_per_elem_assemble_full = cheb_shared_stride;
  } else {
    data->shared_mem_per_elem_assemble_diagonal = cheb_shared_stride;
  }
  code << tab << "const CeedInt points_elem_offset = points.indices[elem];\n";
  code << tab << "const CeedInt points_in_elem = points.indices[elem + 1] - points_elem_offset;\n";
  code << tab << "if (blockDim.z == 1 && points_in_elem == 0) continue;\n";
  if (cheb_shared_stride > 0) {
    code << tab << "CeedScalar *s_cheb_elem = slice + blockDim.z*slice_stride + data.t_id_z*" << cheb_shared_stride << ";\n";
  }

  // -- Input restriction and basis
  code << "\n" << tab << "// -- Input field restrictions and basis actions\n";
  CeedInt active_field_index = -1;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    bool          is_active = false;
    const char   *field_name;
    const CeedInt f = input_field_order[i];

    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[f], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      CeedCallBackend(CeedVectorDestroy(&vec));
    }

    CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[f], &field_name));
    code << tab << "// ---- Input field " << f << ": " << field_name << "\n";

    if (is_active) {
      std::string var_suffix = "_in_" + std::to_string(f);

      code << tab << "// Active field - no restriction or basis action here\n";
      if (active_field_index == -1) {
        active_field_index = f;
        code << tab << "CeedScalar r_e" << var_suffix << "[" << (max_dim >= 3 ? "P_1d" + var_suffix : "1") << "] = {(CeedScalar)0.0};\n";
      } else {
        code << tab << "CeedScalar *r_e" << var_suffix << " = r_e_in_" << active_field_index << ";\n";
      }
    } else {
      // ---- Restriction
      CeedCallBackend(CeedOperatorBuildKernelRestriction_Cuda_gen(code, data, tab, f, field_rstr_in_buffer, op_input_fields[f], qf_input_fields[f],
                                                                  max_dim, Q_1d, true, is_all_tensor, true, use_3d_slices));

      // ---- Basis action
      CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, f, field_cheb_in_buffer, cheb_in_offset, op_input_fields[f],
                                                            qf_input_fields[f], max_dim, Q_1d, true, is_all_tensor, true, use_3d_slices));
    }
  }

  // -- Loop over active field
  std::string active_var_suffix = "_in_" + std::to_string(active_field_index);
  std::string active_elem_size =
      "P_1d" + active_var_suffix + (max_dim > 1 ? "*P_1d" + active_var_suffix : "") + (max_dim > 2 ? "*P_1d" + active_var_suffix : "");

  code << "\n" << tab << "// Loop over nodes in active field\n";
  code << tab << "for (CeedInt active_node = 0; active_node < " << active_elem_size << "; active_node++) {\n";
  tab.push();

  // -- Set 1-component unit vector at active_node
  code << tab << "// Set 1-component unit vector at active_node\n";
  code << tab << "SetEVecStandard" << max_dim << "d_Single<1, P_1d" << active_var_suffix << ">(data, active_node, (CeedScalar)1.0, r_e"
       << active_var_suffix << ");\n\n";

  for (CeedInt i = 0; i < num_input_fields; i++) {
    bool          is_active = false;
    const char   *field_name;
    const CeedInt f = input_field_order[i];

    CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_input_fields[f], &is_active));
    if (!is_active) continue;

    CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[f], &field_name));
    code << tab << "// ---- Input field " << f << ": " << field_name << "\n";

    // ---- Basis action (1-component, shared across all active_comp)
    CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, f, field_cheb_in_buffer, cheb_in_offset, op_input_fields[f],
                                                          qf_input_fields[f], max_dim, Q_1d, true, is_all_tensor, true, use_3d_slices, true));
  }
  code << tab << "__syncthreads();\n\n";

  // -- Loop over active component
  code << tab << "for (CeedInt active_comp = 0; active_comp < num_comp" << active_var_suffix << "; active_comp++) {\n";
  tab.push();
  code << tab << "const CeedInt n = active_comp*" << active_elem_size << " + active_node;\n";

  // -- Q function
  CeedCallBackend(CeedOperatorBuildKernelQFunction_Cuda_gen(code, data, tab, max_dim, num_input_fields, input_field_order, op_input_fields,
                                                            qf_input_fields, num_output_fields, output_field_order, cheb_out_offset, op_output_fields,
                                                            qf_output_fields, qfunction_name, is_all_tensor, true, use_3d_slices, true, is_full));

  // -- Output basis and restriction
  code << "\n" << tab << "// -- Output field basis action and restrictions\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool        is_active = false;
    const char *field_name;

    CeedCallBackend(CeedOperatorFieldIsActive_Cuda_gen(op_output_fields[i], &is_active));
    if (!is_active) continue;

    CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
    code << tab << "// ---- Output field " << i << ": " << field_name << "\n";

    // ---- Basis action
    CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, i, NULL, NULL, op_output_fields[i], qf_output_fields[i], max_dim, Q_1d,
                                                          false, is_all_tensor, true, use_3d_slices, !is_full));

    // ---- Restriction
    if (is_full) {
      std::string         var_suffix = "_out_" + std::to_string(i);
      CeedInt             comp_stride;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      code << tab << "{\n";
      tab.push();
      CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
      code << tab << "const CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n\n";
      code << tab << "WriteLVecStandard" << max_dim << "d_Assembly<num_comp" << var_suffix << ", comp_stride" << var_suffix << ", P_1d" + var_suffix
           << ">(data, elem, n, r_e" << var_suffix << ", values_array);\n";
      tab.pop();
      code << tab << "}\n";
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    } else {
      std::string         var_suffix = "_out_" + std::to_string(i);
      CeedElemRestriction elem_rstr;
      CeedRestrictionType out_rstr_type;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetType(elem_rstr, &out_rstr_type));
      code << tab << "{\n";
      tab.push();

      switch (out_rstr_type) {
        case CEED_RESTRICTION_STANDARD: {
          CeedInt comp_stride;

          CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
          code << tab << "const CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n\n";
          code << tab << "WriteLVecStandard" << max_dim << "d_SingleComp<comp_stride" << var_suffix << ", P_1d" + var_suffix
               << ">(data, elem, active_node, active_comp, indices.outputs[" << i << "], r_e" << var_suffix << ", values_array);\n";
          break;
        }
        case CEED_RESTRICTION_STRIDED: {
          bool    has_backend_strides;
          CeedInt num_elem, elem_size;

          CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
          CeedCallBackend(CeedElemRestrictionGetNumElements(elem_rstr, &num_elem));
          CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
          CeedInt strides[3] = {1, elem_size * num_elem, elem_size};

          if (!has_backend_strides) {
            CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
          }
          code << tab << "const CeedInt strides" << var_suffix << "_0 = " << strides[0] << ", strides" << var_suffix << "_1 = " << strides[1]
               << ", strides" << var_suffix << "_2 = " << strides[2] << ";\n";
          code << tab << "WriteLVecStrided" << (is_all_tensor ? max_dim : 1) << "d_SingleComp<P_1d" << var_suffix << ", strides" << var_suffix
               << "_0, strides" << var_suffix << "_1, strides" << var_suffix << "_2>(data, elem, active_node, active_comp, r_e" << var_suffix
               << ", values_array);\n";
          break;
        }
        default:
          // LCOV_EXCL_START
          data->use_assembly_fallback = true;
          break;
          // LCOV_EXCL_STOP
      }
      tab.pop();
      code << tab << "}\n";
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }

  code << "\n" << tab << "__syncthreads();\n";
  tab.pop();
  code << tab << "}\n";

  // -- Reset 1-component unit vector at active_node
  code << "\n" << tab << "// Reset 1-component unit vector at active_node to 0.0\n";
  code << tab << "SetEVecStandard" << max_dim << "d_Single<1, P_1d" << active_var_suffix << ">(data, active_node, (CeedScalar)0.0, r_e"
       << active_var_suffix << ");\n";

  // -- End of loop over active field
  tab.pop();
  code << tab << "}\n";

  // Close loop and function
  tab.pop();
  code << tab << "}\n";
  tab.pop();
  code << tab << "}\n";
  code << tab << "// -----------------------------------------------------------------------------\n\n";

  // Compile
  if (!data->use_assembly_fallback) {
    bool          is_compile_good = false;
    const CeedInt T_1d            = CeedIntMax(is_all_tensor ? Q_1d : Q, data->max_P_1d);
    CeedInt       point_block_x = 0, point_block_y = 0, T_1d_points = T_1d;

    CeedCallBackend(CeedOperatorComputeAtPointsThreadBlock_Cuda_gen(ceed, max_dim, T_1d, max_num_points, is_all_tensor, &point_block_x,
                                                                    &point_block_y, &T_1d_points));
    data->thread_1d     = T_1d_points;
    data->point_block_x = point_block_x;
    data->point_block_y = point_block_y;

    Ceed_Cuda *cuda_data;

    CeedCallBackend(CeedGetData(ceed, &cuda_data));
    const CeedInt warp_size         = cuda_data->device_prop.warpSize > 0 ? cuda_data->device_prop.warpSize : 32;
    const CeedInt elem_threads      = point_block_x * point_block_y;
    const CeedInt block_z           = elem_threads < warp_size ? CeedIntMax(warp_size / elem_threads, 1) : 1;
    const CeedInt max_blocks_per_sm = cuda_data->device_prop.maxBlocksPerMultiProcessor;
    const CeedInt max_block_threads = elem_threads * block_z;
    const CeedInt min_blocks_per_sm = CeedOperatorAtPointsMinBlocksPerSM_Cuda_gen(max_block_threads, warp_size, max_blocks_per_sm, Q_1d);
    const bool    is_subwarp_pow2   = (elem_threads > 0) && (elem_threads <= warp_size) && ((elem_threads & (elem_threads - 1)) == 0);
    const bool    is_warp_mult      = (elem_threads >= warp_size) && ((elem_threads % warp_size) == 0);
    const bool    q_low_order       = (max_dim == 1 && Q_1d <= 16) || (max_dim >= 2 && Q_1d <= 4);
    const CeedInt warp_reduce_size  = ((is_subwarp_pow2 || is_warp_mult) && q_low_order) ? CeedIntMin(elem_threads, warp_size) : 0;
    const CeedInt single_warp_elem  = (elem_threads <= warp_size) ? 1 : 0;

    CeedCallBackend(CeedTryCompile_Cuda(ceed, code.str().c_str(), operator_name.c_str(), &is_compile_good,
                                        is_full ? &data->module_assemble_full : &data->module_assemble_diagonal, 5, "OP_T_1D", T_1d_points,
                                        "OP_MAX_THREADS_PER_BLOCK", max_block_threads, "OP_MIN_BLOCKS_PER_SM", min_blocks_per_sm,
                                        "OP_WARP_REDUCE_SIZE", warp_reduce_size, "OP_SINGLE_WARP_ELEM", single_warp_elem));

    if (is_compile_good) {
      *is_good_build = true;
      CeedCallBackend(CeedGetKernel_Cuda(ceed, is_full ? data->module_assemble_full : data->module_assemble_diagonal, operator_name.c_str(),
                                         is_full ? &data->assemble_full : &data->assemble_diagonal));
    } else {
      *is_good_build              = false;
      data->use_assembly_fallback = true;
    }
  }
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  return CEED_ERROR_SUCCESS;
}

extern "C" int CeedOperatorBuildKernelDiagonalAssemblyAtPoints_Cuda_gen(CeedOperator op, bool *is_good_build) {
  CeedCallBackend(CeedOperatorBuildKernelAssemblyAtPoints_Cuda_gen(op, false, is_good_build));
  return CEED_ERROR_SUCCESS;
}

extern "C" int CeedOperatorBuildKernelFullAssemblyAtPoints_Cuda_gen(CeedOperator op, bool *is_good_build) {
  CeedCallBackend(CeedOperatorBuildKernelAssemblyAtPoints_Cuda_gen(op, true, is_good_build));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Build QFunction assembly operator kernel
//------------------------------------------------------------------------------
extern "C" int CeedOperatorBuildKernelLinearAssembleQFunction_Cuda_gen(CeedOperator op, bool *is_good_build) {
  bool                    is_all_tensor = true, is_all_nontensor = true, is_at_points = false, use_3d_slices = false;
  Ceed                    ceed;
  CeedInt                 Q, Q_1d, num_input_fields, num_output_fields, max_dim = 1;
  CeedQFunctionField     *qf_input_fields, *qf_output_fields;
  CeedQFunction_Cuda_gen *qf_data;
  CeedQFunction           qf;
  CeedOperatorField      *op_input_fields, *op_output_fields;
  CeedOperator_Cuda_gen  *data;
  std::ostringstream      code;
  Tab                     tab;

  // Check compatibility
  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  CeedCheck(!is_at_points, ceed, CEED_ERROR_BACKEND, "AtPoints QFunction assembly is not supported");

  // Check field compatibility
  CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
  {
    bool has_shared_bases = true;

    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor    = is_all_tensor && is_tensor;
        is_all_nontensor = is_all_nontensor && !is_tensor;
        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      if (basis != CEED_BASIS_NONE) {
        bool        is_tensor = true;
        const char *resource;
        char       *resource_root;
        Ceed        basis_ceed;

        CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
        is_all_tensor    = is_all_tensor && is_tensor;
        is_all_nontensor = is_all_nontensor && !is_tensor;

        CeedCallBackend(CeedBasisGetCeed(basis, &basis_ceed));
        CeedCallBackend(CeedGetResource(basis_ceed, &resource));
        CeedCallBackend(CeedGetResourceRoot(basis_ceed, resource, ":", &resource_root));
        has_shared_bases = has_shared_bases && !strcmp(resource_root, "/gpu/cuda/shared");
        CeedCallBackend(CeedFree(&resource_root));
        CeedCallBackend(CeedDestroy(&basis_ceed));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
  }

  // Retrieve operator data
  CeedCallBackend(CeedOperatorGetData(op, &data));
  Q       = data->Q;
  Q_1d    = data->Q_1d;
  max_dim = data->dim;
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedQFunctionGetData(qf, &qf_data));
  CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));

  // Add atomicAdd function for old NVidia architectures
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallBackend(cudaGetDeviceProperties(&prop, ceed_data->device_id));
    if ((prop.major < 6) && (CEED_SCALAR_TYPE != CEED_SCALAR_FP32)) {
      code << tab << "// AtomicAdd fallback source\n";
      code << tab << "#include <ceed/jit-source/cuda/cuda-atomic-add-fallback.h>\n\n";
    }
  }

  // Load basis source files
  if (!is_all_nontensor) {
    code << tab << "// Tensor basis source\n";
    code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-templates.h>\n\n";
  }
  if (!is_all_tensor) {
    code << tab << "// Non-tensor basis source\n";
    code << tab << "#include <ceed/jit-source/cuda/cuda-shared-basis-nontensor-templates.h>\n\n";
  }
  if (!is_all_tensor && !is_all_nontensor) {
    code << "// Tensor basis source\n";
    code << "#include <ceed/jit-source/cuda/cuda-shared-basis-tensor-flattened-templates.h>\n\n";
  }
  code << "// CodeGen operator source\n";
  code << "#include <ceed/jit-source/cuda/cuda-gen-templates.h>\n\n";

  // Get QFunction name
  std::string qfunction_name(qf_data->qfunction_name);
  std::string operator_name;

  operator_name = "CeedOperatorLinearAssembleQFunction_" + qfunction_name + "_Cuda_Gen";

  // Define CEED_Q_VLA
  code << "\n" << tab << "#undef CEED_Q_VLA\n";
  if (max_dim != 3 || is_at_points || use_3d_slices || !is_all_tensor) {
    code << tab << "#define CEED_Q_VLA 1\n\n";
  } else {
    code << tab << "#define CEED_Q_VLA " << Q_1d << "\n\n";
  }

  // Add user QFunction source
  {
    const char *source_path;

    CeedCallBackend(CeedQFunctionGetSourcePath(qf, &source_path));
    CeedCheck(source_path, ceed, CEED_ERROR_UNSUPPORTED, "/gpu/cuda/gen backend requires QFunction source code file");

    code << tab << "// User QFunction source\n";
    code << tab << "#include \"" << source_path << "\"\n\n";
  }

  // Setup
  code << "\n" << tab << "// -----------------------------------------------------------------------------\n";
  code << tab << "// Operator Assembly Kernel\n";
  code << tab << "// \n";
  code << tab << "// d_[in,out]_i:   CeedVector device array\n";
  code << tab << "// r_[in,out]_e_i: Element vector register\n";
  code << tab << "// r_[in,out]_q_i: Quadrature space vector register\n";
  code << tab << "// r_[in,out]_c_i: AtPoints Chebyshev coefficients register\n";
  code << tab << "// r_[in,out]_s_i: Quadrature space slice vector register\n";
  code << tab << "// \n";
  code << tab << "// s_B_[in,out]_i: Interpolation matrix, shared memory\n";
  code << tab << "// s_G_[in,out]_i: Gradient matrix, shared memory\n";
  code << tab << "// -----------------------------------------------------------------------------\n";
  code << tab << "extern \"C\" __global__ void " << operator_name
       << "(CeedInt num_elem, void* ctx, FieldsInt_Cuda indices, Fields_Cuda fields, Fields_Cuda B, Fields_Cuda G, CeedScalar *W, Points_Cuda "
          "points, CeedScalar *__restrict__ values_array) {\n";
  tab.push();

  // Scratch buffers
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_WEIGHT) {  // Skip CEED_EVAL_WEIGHT
      code << tab << "const CeedScalar *__restrict__ d_in_" << i << " = fields.inputs[" << i << "];\n";
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool is_active = false;

    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
    if (is_active) {
      code << tab << "CeedScalar *__restrict__ d_out_" << i << " = fields.outputs[" << i << "];\n";
    }
  }

  code << tab << "const CeedInt max_dim = " << max_dim << ";\n";
  if (!is_all_tensor) {
    code << tab << "const CeedInt Q = " << Q << ";\n";
  }
  if (!is_all_nontensor) {
    code << tab << "const CeedInt Q_1d = " << Q_1d << ";\n";
  }

  // Shared data
  code << tab << "extern __shared__ CeedScalar slice[];\n";
  code << tab << "SharedData_Cuda data;\n";
  code << tab << "data.t_id_x = threadIdx.x;\n";
  code << tab << "data.t_id_y = threadIdx.y;\n";
  code << tab << "data.t_id_z = threadIdx.z;\n";
  code << tab << "data.t_id   = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.y*blockDim.x;\n";
  code << tab << "data.slice  = slice + data.t_id_z*OP_T_1D" << ((!is_all_tensor || max_dim == 1) ? "" : "*OP_T_1D") << ";\n";

  // -- Determine input mat reuse
  FieldReuse_Cuda input_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    input_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_input_fields; i++) {
    bool         is_tensor = true;
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode_i));
    if (eval_mode_i == CEED_EVAL_WEIGHT) continue;
    CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis_i));
    CeedCallBackend(CeedBasisIsTensor(basis_i, &is_tensor));
    for (CeedInt j = 0; (input_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          input_matrix_reuse[i].index     = j;
          input_matrix_reuse[i].is_input  = true;
          input_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            input_matrix_reuse[i].index     = j;
            input_matrix_reuse[i].is_input  = true;
            input_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // -- Determine output mat reuse
  FieldReuse_Cuda output_matrix_reuse[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_output_fields; i++) {
    output_matrix_reuse[i].index = -1;
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool         is_tensor = true;
    CeedEvalMode eval_mode_i;
    CeedBasis    basis_i;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode_i));
    CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis_i));
    CeedCallBackend(CeedBasisIsTensor(basis_i, &is_tensor));
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < num_input_fields); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          output_matrix_reuse[i].index     = j;
          output_matrix_reuse[i].is_input  = true;
          output_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            output_matrix_reuse[i].index     = j;
            output_matrix_reuse[i].is_input  = true;
            output_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    for (CeedInt j = 0; (output_matrix_reuse[i].index == -1) && (j < i); j++) {
      CeedEvalMode eval_mode_j;
      CeedBasis    basis_j;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[j], &eval_mode_j));
      if (eval_mode_j == CEED_EVAL_WEIGHT) continue;
      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[j], &basis_j));
      if (basis_i == basis_j) {
        if (is_tensor) {
          output_matrix_reuse[i].index     = j;
          output_matrix_reuse[i].is_input  = false;
          output_matrix_reuse[i].eval_mode = eval_mode_j;
        } else {
          // For non-tensor can only re-use with the same eval mode
          if (eval_mode_i == eval_mode_j) {
            output_matrix_reuse[i].index     = j;
            output_matrix_reuse[i].is_input  = false;
            output_matrix_reuse[i].eval_mode = eval_mode_j;
          }
        }
      }
      CeedCallBackend(CeedBasisDestroy(&basis_j));
    }
    CeedCallBackend(CeedBasisDestroy(&basis_i));
  }

  // Initialize constants, and matrices B and G
  code << "\n" << tab << "// Input field constants and basis data\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_input_fields[i], qf_input_fields[i], input_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, true, is_all_tensor, is_at_points, use_3d_slices, true));
  }
  code << "\n" << tab << "// Output field constants and basis data\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cuda_gen(code, data, tab, i, op_output_fields[i], qf_output_fields[i], output_matrix_reuse[i],
                                                              max_dim, Q, Q_1d, false, is_all_tensor, is_at_points, use_3d_slices, true));
  }

  // Loop over all elements
  code << "\n" << tab << "// Element loop\n";
  code << tab << "__syncthreads();\n";
  code << tab << "for (CeedInt elem = blockIdx.x*blockDim.z + threadIdx.z; elem < num_elem; elem += gridDim.x*blockDim.z) {\n";
  tab.push();

  // -- Compute minimum buffer space needed
  CeedInt max_rstr_buffer_size = 1;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE && eval_mode != CEED_EVAL_WEIGHT) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE) {
      CeedInt             num_comp;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * (is_all_tensor && (max_dim >= 3) ? Q_1d : 1));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  code << tab << "// Scratch restriction buffer space\n";
  code << tab << "CeedScalar r_e_scratch[" << max_rstr_buffer_size << "];\n";

  // -- Determine best input field processing order
  CeedInt field_rstr_in_buffer[CEED_FIELD_MAX], input_field_order[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    field_rstr_in_buffer[i] = -1;
    input_field_order[i]    = -1;
  }
  {
    bool    is_ordered[CEED_FIELD_MAX];
    CeedInt curr_index = 0;

    for (CeedInt i = 0; i < num_input_fields; i++) is_ordered[i] = false;
    // Always do direct global reads (CEED_EVAL_NONE) first to avoid syncing between reads
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        field_rstr_in_buffer[i]         = i;
        is_ordered[i]                   = true;
        input_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedVector          vec_i;
      CeedElemRestriction rstr_i;

      if (is_ordered[i]) continue;
      field_rstr_in_buffer[i]       = i;
      is_ordered[i]                 = true;
      input_field_order[curr_index] = i;
      curr_index++;
      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[i], &vec_i));
      if (vec_i == CEED_VECTOR_NONE) continue;  // CEED_EVAL_WEIGHT
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &rstr_i));
      for (CeedInt j = i + 1; j < num_input_fields; j++) {
        CeedVector          vec_j;
        CeedElemRestriction rstr_j;

        CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[j], &vec_j));
        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[j], &rstr_j));
        if (rstr_i == rstr_j && vec_i == vec_j) {
          field_rstr_in_buffer[j]       = i;
          is_ordered[j]                 = true;
          input_field_order[curr_index] = j;
          curr_index++;
        }
        CeedCallBackend(CeedVectorDestroy(&vec_j));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_j));
      }
      CeedCallBackend(CeedVectorDestroy(&vec_i));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_i));
    }
  }

  CeedInt output_field_order[CEED_FIELD_MAX] = {-1};
  {
    bool    is_ordered[CEED_FIELD_MAX] = {false};
    CeedInt curr_index                 = 0;

    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      if (eval_mode == CEED_EVAL_NONE) {
        is_ordered[i]                    = true;
        output_field_order[curr_index++] = i;
      }
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      if (is_ordered[i]) continue;
      is_ordered[i]                    = true;
      output_field_order[curr_index++] = i;
    }
  }

  // -- Input restriction and basis
  code << "\n" << tab << "// -- Input field restrictions and basis actions\n";
  CeedInt num_active_in = 0, num_active_out = 0, qf_assembly_size_out = 0;
  CeedInt active_fields_in[CEED_FIELD_MAX], active_fields_out[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    bool          is_active = false;
    const char   *field_name;
    const CeedInt f = input_field_order[i];

    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_input_fields[f], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      CeedCallBackend(CeedVectorDestroy(&vec));
    }

    CeedCallBackend(CeedOperatorFieldGetName(op_input_fields[f], &field_name));
    code << tab << "// ---- Input field " << f << ": " << field_name << "\n";

    if (is_active) {
      CeedEvalMode eval_mode;
      CeedInt      field_size;

      active_fields_in[num_active_in] = f;
      num_active_in++;
      CeedCallBackend(CeedQFunctionFieldGetSize(qf_input_fields[f], &field_size));
      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[f], &eval_mode));
      if (eval_mode == CEED_EVAL_GRAD) {
        code << tab << "CeedScalar r_q_in_" << f << "[num_comp_in_" << f << "*" << "dim_in_" << f << "*"
             << (is_all_tensor && (max_dim >= 3) ? "Q_1d" : "1") << "] = {0.};\n";
      } else {
        code << tab << "CeedScalar r_q_in_" << f << "[num_comp_in_" << f << "*" << (is_all_tensor && (max_dim >= 3) ? "Q_1d" : "1") << "] = {0.};\n";
      }
      code << tab << "const CeedInt field_size_in_" << f << " = " << field_size << ";\n";
    } else {
      // ---- Restriction
      CeedCallBackend(CeedOperatorBuildKernelRestriction_Cuda_gen(code, data, tab, f, field_rstr_in_buffer, op_input_fields[f], qf_input_fields[f],
                                                                  max_dim, Q_1d, true, is_all_tensor, is_at_points, use_3d_slices));

      // ---- Basis action
      CeedCallBackend(CeedOperatorBuildKernelBasis_Cuda_gen(code, data, tab, f, NULL, NULL, op_input_fields[f], qf_input_fields[f], max_dim, Q_1d,
                                                            true, is_all_tensor, is_at_points, use_3d_slices));
    }
  }
  code << tab << "const CeedInt field_sizes_in[" << num_active_in << "] = {";
  for (CeedInt i = 0; i < num_active_in; i++) {
    code << "field_size_in_" << active_fields_in[i] << (i < num_active_in - 1 ? ", " : "");
  }
  code << "};\n";
  code << tab << "CeedScalar * r_q_in[" << num_active_in << "] = {";
  for (CeedInt i = 0; i < num_active_in; i++) {
    code << "r_q_in_" << active_fields_in[i] << (i < num_active_in - 1 ? ", " : "");
  }
  code << "};\n";

  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool is_active = false;

    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
    if (is_active) {
      const char *field_name;
      CeedInt     field_size;

      active_fields_out[num_active_out] = i;
      num_active_out++;
      CeedCallBackend(CeedQFunctionFieldGetSize(qf_output_fields[i], &field_size));
      qf_assembly_size_out += field_size;
      CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
      code << tab << "// ---- Output field " << i << ": " << field_name << "\n";
      code << tab << "const CeedInt field_size_out_" << i << " = " << field_size << ";\n";
    }
  }
  code << tab << "const CeedInt field_sizes_out[" << num_active_out << "] = {";
  for (CeedInt i = 0; i < num_active_out; i++) {
    code << "field_size_out_" << active_fields_out[i] << (i < num_active_out - 1 ? ", " : "");
  }
  code << "};\n";
  code << tab << "const CeedInt total_size_out = " << qf_assembly_size_out << ";\n";

  // -- Loop over active field
  code << "\n" << tab << "CeedInt input_offset = 0;\n";
  code << tab << "// Loop over active QFunction input fields\n";
  code << tab << "const CeedInt num_active_in = " << num_active_in << ";\n";
  code << tab << "for (CeedInt a = 0; a < num_active_in; a++) {\n";
  tab.push();

  // -- Loop over size of active field
  code << "\n" << tab << "// Loop over current active input field size\n";
  code << tab << "const CeedInt field_size_in = field_sizes_in[a];\n";
  code << tab << "for (CeedInt s = 0; s < field_size_in; s++) {\n";
  tab.push();

  // -- Set current active point and component to 1
  code << tab << "// Set current active point and component to 1.0\n";
  if (is_all_tensor && (max_dim >= 3)) {
    code << tab << "for (CeedInt i = 0; i < Q_1d; i++) r_q_in[a][i + s * Q_1d] = (CeedScalar)1.0;\n";
  } else {
    code << tab << "r_q_in[a][s] = (CeedScalar)1.0;\n";
  }

  // -- Q function
  CeedCallBackend(CeedOperatorBuildKernelQFunction_Cuda_gen(code, data, tab, max_dim, num_input_fields, input_field_order, op_input_fields,
                                                            qf_input_fields, num_output_fields, output_field_order, NULL, op_output_fields,
                                                            qf_output_fields, qfunction_name, is_all_tensor, is_at_points, use_3d_slices, true));

  // -- Output basis and restriction
  code << "\n" << tab << "// -- Output field basis action and restrictions\n";
  CeedScalar offset = 0;

  for (CeedInt i = 0; i < num_output_fields; i++) {
    bool        is_active = false;
    const char *field_name;

    {
      CeedVector vec;

      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec));
      is_active = vec == CEED_VECTOR_ACTIVE;
      CeedCallBackend(CeedVectorDestroy(&vec));
    }
    if (!is_active) continue;

    CeedCallBackend(CeedOperatorFieldGetName(op_output_fields[i], &field_name));
    code << tab << "// ---- Output field " << i << ": " << field_name << "\n";

    // ---- Restriction
    CeedInt field_size;

    code << tab << "{\n";
    tab.push();
    code << tab << "WriteLVecStandard" << (is_all_tensor ? max_dim : 1) << "d_QFAssembly<total_size_out, field_size_out_" << i << ", "
         << (is_all_tensor ? "Q_1d" : "Q") << ">(data, num_elem, elem, input_offset + s, " << offset << ", r_q_out_" << i << ", values_array);\n";
    tab.pop();
    code << tab << "}\n";
    CeedCallBackend(CeedQFunctionFieldGetSize(qf_output_fields[i], &field_size));
    offset += field_size;
  }

  // -- Reset current active node and component
  code << "\n" << tab << "// Reset current active node and component to 0.0\n";
  if (is_all_tensor && (max_dim >= 3)) {
    code << tab << "for (CeedInt i = 0; i < Q_1d; i++) r_q_in[a][i + s * Q_1d] = (CeedScalar)0.0;\n";
  } else {
    code << tab << "r_q_in[a][s] = (CeedScalar)0.0;\n";
  }

  // -- End of loop over size of active field
  tab.pop();
  code << tab << "}\n";
  code << tab << "input_offset += field_size_in;\n";

  // -- End of loop over active field
  tab.pop();
  code << tab << "}\n";

  // Close loop and function
  tab.pop();
  code << tab << "}\n";
  tab.pop();
  code << tab << "}\n";
  code << tab << "// -----------------------------------------------------------------------------\n\n";

  // Compile
  {
    bool          is_compile_good = false;
    const CeedInt T_1d            = CeedIntMax(is_all_tensor ? Q_1d : Q, data->max_P_1d);

    data->thread_1d = T_1d;
    CeedCallBackend(CeedTryCompile_Cuda(ceed, code.str().c_str(), (std::string("operator_assembly_") + qfunction_name).c_str(), &is_compile_good,
                                        &data->module_assemble_qfunction, 1, "OP_T_1D", T_1d));
    if (is_compile_good) {
      *is_good_build = true;
      CeedCallBackend(CeedGetKernel_Cuda(ceed, data->module_assemble_qfunction, operator_name.c_str(), &data->assemble_qfunction));
    } else {
      *is_good_build              = false;
      data->use_assembly_fallback = true;
    }
  }
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
