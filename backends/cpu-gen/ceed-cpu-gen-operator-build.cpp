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

#include <cassert>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>

#include "ceed-cpu-compile.h"
#include "ceed-cpu-gen.h"

#include "../ref/ceed-ref.h"

//------------------------------------------------------------------------------
// Helper to get allocated work arrays
//------------------------------------------------------------------------------
static int CeedOperatorGetWorkVectorAndArrayHelper(std::ostringstream &code, Tab &tab, std::string var_suffix, std::string vec_size, bool is_e_vec) {
  std::string size_name = (is_e_vec ? "max_e" : "max_q") + var_suffix + "_buff_size";
  std::string vec_name  = (is_e_vec ? "e_vec" : "q_vec") + var_suffix;
  std::string arr_name  = (is_e_vec ? "e_arr" : "q_arr") + var_suffix;

  code << tab << "constexpr CeedInt " << size_name << " = " << vec_size << ";\n";
  code << tab << "CeedVector " << vec_name << ";\n";
  code << tab << "CeedScalar *" << arr_name << ";\n";
  code << tab << "CeedGetWorkVector(ceed, " << size_name << ", &" << vec_name << ");\n";
  code << tab << "CeedVectorGetArrayWrite(" << vec_name << ", CEED_MEM_HOST, &" << arr_name << ");\n";
  return CEED_ERROR_SUCCESS;
}

static int CeedOperatorRestoreWorkVectorAndArrayHelper(std::ostringstream &code, Tab &tab, std::string var_suffix, bool is_e_vec) {
  std::string vec_name = (is_e_vec ? "e_vec" : "q_vec") + var_suffix;
  std::string arr_name = (is_e_vec ? "e_arr" : "q_arr") + var_suffix;

  code << tab << "CeedVectorRestoreArray(" << vec_name << ", &" << arr_name << ");\n";
  code << tab << "CeedRestoreWorkVector(ceed, &" << vec_name << ");\n";
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Setup fields
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelFieldData_Cpu_Gen(std::ostringstream &code, CeedOperator_Cpu_Gen *data, Tab &tab, CeedInt i,
                                                    CeedOperatorField op_field, CeedQFunctionField qf_field, bool is_input) {
  const char         *field_name;
  std::string         var_suffix = (is_input ? "_in_" : "_out_") + std::to_string(i);
  CeedElemRestriction elem_rstr;
  CeedBasis           basis;

  assert(i >= 0 && i < CEED_FIELD_MAX);

  CeedCallBackend(CeedQFunctionFieldGetName(qf_field, &field_name));
  code << tab << "// ---- " << (is_input ? "Input" : "Output") << " Field " << i << ": " << field_name << "\n";

  // ElemRestriction data
  CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_field, &elem_rstr));
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    CeedInt elem_size, num_comp;

    CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
    code << tab << "constexpr CeedInt elem_size" << var_suffix << " = " << elem_size << ";\n";
    code << tab << "constexpr CeedInt num_comp" << var_suffix << " = " << num_comp << ";\n";
  }
  CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));

  // Basis data
  CeedCallBackend(CeedOperatorFieldGetBasis(op_field, &basis));
  if (basis != CEED_BASIS_NONE) {
    bool         is_tensor;
    CeedInt      dim, num_q_comp;
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_field, &eval_mode));
    CeedCallBackend(CeedBasisGetNumQuadratureComponents(basis, eval_mode, &num_q_comp));
    code << tab << "constexpr CeedInt num_q_comp" << var_suffix << " = " << num_q_comp << ";\n";
    CeedCallBackend(CeedBasisGetDimension(basis, &dim));
    code << tab << "constexpr CeedInt dim" << var_suffix << " = " << dim << ";\n";
    CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
    if (is_tensor) {
      CeedInt P_1d;

      CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
      code << tab << "constexpr CeedInt P_1d" << var_suffix << " = " << P_1d << ";\n";
    } else {
      CeedInt P;

      CeedCallBackend(CeedBasisGetNumNodes(basis, &P));
      code << tab << "constexpr CeedInt P" << var_suffix << " = " << P << ";\n";
    }
  } else {
    code << tab << "constexpr CeedInt num_q_comp" << var_suffix << " = num_comp" << var_suffix << ";\n";
    code << tab << "constexpr CeedInt dim" << var_suffix << " = 1;\n";
    code << tab << "constexpr CeedInt P" << var_suffix << " = elem_size" << var_suffix << ";\n";
  }
  CeedCallBackend(CeedBasisDestroy(&basis));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Restriction
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelRestriction_Cpu_Gen(std::ostringstream &code, CeedOperator_Cpu_Gen *data, Tab &tab, CeedInt i,
                                                      const CeedInt field_input_buffer[], CeedOperatorField op_field, CeedQFunctionField qf_field,
                                                      bool is_input, const CeedInt block_size) {
  std::string         var_suffix = (is_input ? "_in_" : "_out_") + std::to_string(i);
  CeedEvalMode        eval_mode  = CEED_EVAL_NONE;
  CeedInt             elem_size = 0, num_comp = 0;
  CeedRestrictionType rstr_type = CEED_RESTRICTION_STANDARD;
  CeedElemRestriction elem_rstr;

  assert(i >= 0 && i < CEED_FIELD_MAX);
  assert(!is_input || field_input_buffer != NULL);

  // Label
  if (is_input) {
    const char *field_name;

    CeedCallBackend(CeedQFunctionFieldGetName(qf_field, &field_name));
    code << tab << "// ---- Input Field " << i << ": " << field_name << "\n";
  }

  // Get field data
  CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_field, &elem_rstr));
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    CeedCallBackend(CeedElemRestrictionGetType(elem_rstr, &rstr_type));
    CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
    code << tab << "// ------ Restriction Type: " << CeedRestrictionTypes[rstr_type] << "\n";
  } else {
    code << tab << "// ------ Restriction Type: none\n";
  }
  CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_field, &eval_mode));

  // Create blockend restriction
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE && block_size != 1 && (!is_input || (field_input_buffer && field_input_buffer[i] == i))) {
    CeedElemRestriction block_rstr;

    CeedCallBackend(CeedElemRestrictionGetBlockedElemRestriction(elem_rstr, block_size, &block_rstr));
    if (is_input) {
      CeedCallBackend(CeedElemRestrictionReferenceCopy(block_rstr, &data->inputs_block_elem_rstr[i]));
    } else {
      CeedCallBackend(CeedElemRestrictionReferenceCopy(block_rstr, &data->outputs_block_elem_rstr[i]));
    }
    CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    elem_rstr = block_rstr;
  }

  // Restriction
  if (is_input) {
    // Input
    if (field_input_buffer[i] != i) {
      // Restriction was already done for previous input
      std::string buffer_name = "e_arr_in_" + std::to_string(field_input_buffer[i]);

      code << tab << "CeedScalar *e_arr" << var_suffix << " = " << buffer_name << ";\n";
    } else if (eval_mode != CEED_EVAL_WEIGHT) {
      if (rstr_type == CEED_RESTRICTION_POINTS) {
        // No basis action, so space for e_arr_in_*/q_arr_in_* needs to be allocated
        std::string vec_size = "num_comp" + var_suffix + " * max_num_points * block_size";

        CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, true));
      } else if (eval_mode == CEED_EVAL_NONE) {
        // No basis action, so space for e_arr_in_*/q_arr_in_* needs to be allocated
        std::string vec_size = "num_comp" + var_suffix + " * elem_size" + var_suffix + " * block_size";

        CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, true));
      } else {
        // Otherwise we're using the scratch space
        code << tab << "CeedScalar *e_arr" << var_suffix << " = e_arr_scratch;\n";
      }
      switch (rstr_type) {
        case CEED_RESTRICTION_STRIDED: {
          bool has_backend_strides;

          CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
          CeedInt strides[3] = {1, elem_size, elem_size * num_comp};

          if (!has_backend_strides) {
            CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
          }
          code << tab << "{\n";
          tab.push();
          code << tab << "constexpr CeedInt strides_0 = " << strides[0] << ", strides_1 = " << strides[1] << ", strides_2 = " << strides[2] << ";\n";
          code << tab << "\n";
          code << tab << "CeedElemRestriction_Apply_NoTranspose_Strided<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
               << ", num_elem, strides_0, strides_1, strides_2>(block, inputs[" << i << "].l_arr, e_arr" << var_suffix << ");\n";
          tab.pop();
          code << tab << "}\n";
        } break;
        case CEED_RESTRICTION_STANDARD: {
          CeedInt comp_stride;

          CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
          code << tab << "{\n";
          tab.push();
          code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
          code << tab << "\n";
          code << tab << "CeedElemRestriction_Apply_NoTranspose_Offset<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
               << ", num_elem, comp_stride" << var_suffix << ">(block, inputs[" << i << "].offsets, inputs[" << i << "].l_arr, e_arr" << var_suffix
               << ");\n";
          tab.pop();
          code << tab << "}\n";
        } break;
        case CEED_RESTRICTION_ORIENTED: {
          CeedInt comp_stride;

          CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
          code << tab << "{\n";
          tab.push();
          code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
          code << tab << "\n";
          code << tab << "CeedElemRestriction_Apply_NoTranspose_Oriented<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
               << ", num_elem, comp_stride" << var_suffix << ">(block, inputs[" << i << "].offsets, inputs[" << i << "].orients, inputs[" << i
               << "].l_arr, e_arr" << var_suffix << ");\n";
          tab.pop();
          code << tab << "}\n";
        } break;
        case CEED_RESTRICTION_CURL_ORIENTED: {
          CeedInt comp_stride;

          CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
          code << tab << "{\n";
          tab.push();
          code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
          code << tab << "\n";
          code << tab << "CeedElemRestriction_Apply_NoTranspose_CurlOriented<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
               << ", num_elem, comp_stride" << var_suffix << ">(block, inputs[" << i << "].offsets, inputs[" << i << "].curl_orients, inputs[" << i
               << "].l_arr, e_arr" << var_suffix << ");\n";
          tab.pop();
          code << tab << "}\n";
        } break;
        case CEED_RESTRICTION_POINTS: {
          code << tab << "CeedElemRestriction_Apply_NoTranspose_AtPoints<block_size, max_num_points, num_comp" << var_suffix << ">(block, inputs["
               << i << "].offsets, inputs[" << i << "].l_arr, e_arr" << var_suffix << ");\n";
          break;
        }
      }
    }
  } else {
    // Output
    switch (rstr_type) {
      case CEED_RESTRICTION_STRIDED: {
        bool has_backend_strides;

        CeedCallBackend(CeedElemRestrictionHasBackendStrides(elem_rstr, &has_backend_strides));
        CeedInt strides[3] = {1, elem_size, elem_size * num_comp};

        if (!has_backend_strides) {
          CeedCallBackend(CeedElemRestrictionGetStrides(elem_rstr, strides));
        }
        code << tab << "{\n";
        tab.push();
        code << tab << "constexpr CeedInt strides_0 = " << strides[0] << ", strides_1 = " << strides[1] << ", strides_2 = " << strides[2] << ";\n";
        code << tab << "\n";
        code << tab << "CeedElemRestriction_ApplyAdd_Transpose_Strided<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
             << ", num_elem, strides_0, strides_1, strides_2>(block, e_arr" << var_suffix << ", outputs[" << i << "].l_arr);\n";
        tab.pop();
        code << tab << "}\n";
      } break;
      case CEED_RESTRICTION_STANDARD: {
        CeedInt comp_stride;

        CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
        code << tab << "{\n";
        tab.push();
        code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
        code << tab << "\n";
        code << tab << "CeedElemRestriction_ApplyAdd_Transpose_Offset<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
             << ", num_elem, comp_stride" << var_suffix << ">(block, outputs[" << i << "].offsets, e_arr" << var_suffix << ", outputs[" << i
             << "].l_arr);\n";
        tab.pop();
        code << tab << "}\n";
      } break;
      case CEED_RESTRICTION_ORIENTED: {
        CeedInt comp_stride;

        CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
        code << tab << "{\n";
        tab.push();
        code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
        code << tab << "\n";
        code << tab << "CeedElemRestriction_ApplyAdd_Transpose_Oriented<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
             << ", num_elem, comp_stride" << var_suffix << ">(block, outputs[" << i << "].offsets, outputs[" << i << "].orients, e_arr" << var_suffix
             << ", outputs[" << i << "].l_arr);\n";
        tab.pop();
        code << tab << "}\n";
      } break;
      case CEED_RESTRICTION_CURL_ORIENTED: {
        CeedInt comp_stride;

        CeedCallBackend(CeedElemRestrictionGetCompStride(elem_rstr, &comp_stride));
        code << tab << "{\n";
        tab.push();
        code << tab << "constexpr CeedInt comp_stride" << var_suffix << " = " << comp_stride << ";\n";
        code << tab << "\n";
        code << tab << "CeedElemRestriction_ApplyAdd_Transpose_CurlOriented<block_size, num_comp" << var_suffix << ", elem_size" << var_suffix
             << ", num_elem, comp_stride" << var_suffix << ">(block, outputs[" << i << "].offsets, outputs[" << i << "].curl_orients, e_arr"
             << var_suffix << ", outputs[" << i << "].l_arr);\n";
        tab.pop();
        code << tab << "}\n";
      } break;
      case CEED_RESTRICTION_POINTS: {
        code << tab << "CeedElemRestriction_ApplyAdd_Transpose_AtPoints<block_size, max_num_points, num_comp" << var_suffix << ">(block, outputs["
             << i << "].offsets, e_arr" << var_suffix << ", outputs[" << i << "].l_arr);\n";
      } break;
    }
  }
  // Reference backend data
  if (elem_rstr != CEED_ELEMRESTRICTION_NONE) {
    if (is_input) {
      CeedElemRestriction_Ref *ref_data;

      CeedCallBackend(CeedElemRestrictionGetData(elem_rstr, &ref_data));
      data->inputs[i].offsets      = ref_data->offsets;
      data->inputs[i].orients      = ref_data->orients;
      data->inputs[i].curl_orients = ref_data->curl_orients;
    } else {
      CeedElemRestriction_Ref *ref_data;

      CeedCallBackend(CeedElemRestrictionGetData(elem_rstr, &ref_data));
      data->outputs[i].offsets      = ref_data->offsets;
      data->outputs[i].orients      = ref_data->orients;
      data->outputs[i].curl_orients = ref_data->curl_orients;
    }
  }
  CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelBasis_Cpu_Gen(std::ostringstream &code, CeedOperator_Cpu_Gen *data, Tab &tab, CeedInt i,
                                                const bool output_apply_add[], CeedOperatorField op_field, CeedQFunctionField qf_field, bool is_input,
                                                bool is_at_points) {
  bool      is_tensor, is_collocated, has_collocated_grad;
  CeedBasis basis;
  CeedCallBackend(CeedOperatorFieldGetBasis(op_field, &basis));
  CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
  CeedCallBackend(CeedBasisIsCollocated(basis, &is_collocated));
  CeedCallBackend(CeedBasisHasCollocatedGrad(basis, &has_collocated_grad));

  std::string         var_suffix = (is_input ? "_in_" : "_out_") + std::to_string(i);
  std::string         P_name     = (is_tensor ? "P_1d" : "P") + var_suffix;
  CeedEvalMode        eval_mode  = CEED_EVAL_NONE;
  CeedInt             dim, elem_size, num_comp, P_1d;
  CeedElemRestriction elem_rstr;

  assert(i >= 0 && i < CEED_FIELD_MAX);

  // Label
  if (!is_input) {
    const char *field_name;

    CeedCallBackend(CeedQFunctionFieldGetName(qf_field, &field_name));
    code << tab << "// ---- Output Field " << i << ": " << field_name << "\n";
  }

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
  code << tab << "// ------ Evaluation Mode: " << CeedEvalModes[eval_mode] << "\n";
  if (is_input) {
    if (eval_mode == CEED_EVAL_WEIGHT) {
      // Handled separately
    } else if (eval_mode != CEED_EVAL_NONE) {
      std::string vec_size =
          "num_q_comp" + var_suffix + " * num_comp" + var_suffix + " * " + (is_at_points ? "max_num_points" : "Q") + " * block_size";

      CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, false));
    } else {
      code << tab << "CeedScalar *q_arr" << var_suffix << " = e_arr" << var_suffix << ";\n";
    }
    if (is_tensor) {
      switch (eval_mode) {
        // LCOV_EXCL_START
        case CEED_EVAL_NONE:
          break;
        // LCOV_EXCL_STOP
        case CEED_EVAL_INTERP: {
          if (is_at_points) {
            code << tab << "CeedBasis_Apply_NoTranspose_Interp_AtPoints_Tensor_" << dim << "D<block_size, max_num_points, num_comp" << var_suffix
                 << ", " << P_name << ", Q_1d>(inputs[" << i << "].interp, e_arr_points_cheby, e_arr" << var_suffix << ", q_arr" << var_suffix
                 << ", t_cheby_arr" << (dim > 1 ? ", t_arr_0" : "") << (dim > 2 ? ", t_arr_1" : "") << ");\n";

          } else if (is_collocated) {
            code << tab << "{\n";
            tab.push();
            code << tab << "for (CeedInt i = 0; i < num_comp" << var_suffix << " * Q * block_size; i++) q_arr" << var_suffix << "[i] = e_arr"
                 << var_suffix << "[i];\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            std::string name = "Tensor_" + std::to_string(dim) + "D";

            code << tab << "CeedBasis_Apply_NoTranspose_Interp_Tensor_" << dim << "D<block_size, num_comp" << var_suffix << ", " << P_name
                 << ", Q_1d>(inputs[" << i << "].interp, e_arr" << var_suffix << ", q_arr" << var_suffix << (dim > 1 ? ", t_arr_0" : "")
                 << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          }
        } break;
        case CEED_EVAL_GRAD: {
          if (is_at_points) {
            code << tab << "CeedBasis_Apply_NoTranspose_Grad_AtPoints_Tensor_" << dim << "D<block_size, max_num_points, num_comp" << var_suffix
                 << ", " << P_name << ", Q_1d>(inputs[" << i << "].interp, e_arr_points_cheby, e_arr_points_dcheby, e_arr" << var_suffix << ", q_arr"
                 << var_suffix << ", t_cheby_arr" << (dim > 1 ? ", t_arr_0" : "") << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          } else {
            std::string name = (dim > 2 && has_collocated_grad ? "Collo_Tensor_" : "Tensor_") + std::to_string(dim) + "D";

            code << tab << "CeedBasis_Apply_NoTranspose_Grad_" << name << "<block_size, num_comp" << var_suffix << ", " << P_name << ", Q_1d>(inputs["
                 << i << "].interp, inputs[" << i << "].grad, e_arr" << var_suffix << ", q_arr" << var_suffix << (dim > 1 ? ", t_arr_0" : "")
                 << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          }
        } break;
        case CEED_EVAL_WEIGHT: {
          if (is_at_points) {
            std::string vec_size = "max_num_points * block_size";

            CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, false));
            code << tab << "CeedBasis_Apply_Weight_AtPoints<block_size, max_num_points>(q_arr" << var_suffix << ");\n";
          } else {
            std::string name     = "Tensor_" + std::to_string(dim) + "D";
            std::string vec_size = "Q * block_size";

            CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, false));
            code << tab << "CeedBasis_Apply_Weight_" << name << "<block_size, Q_1d>(inputs[" << i << "].weights, q_arr" << var_suffix << ");\n";
          }
        } break;
        // LCOV_EXCL_START
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          // TODO: Not implemented
          data->use_fallback = true;
          break;
          // LCOV_EXCL_STOP
      }
    } else {
      if (eval_mode == CEED_EVAL_WEIGHT) {
        std::string vec_size = is_at_points ? "max_num_points * block_size" : "Q * block_size";

        CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, false));
        code << tab << "CeedBasis_Apply_Weight_NonTensor<block_size, Q>(inputs[" << i << "].weights, q_arr" << var_suffix << ");\n";
      } else if (eval_mode != CEED_EVAL_NONE) {
        code << tab << "CeedBasis_Apply_NoTranspose_NonTensor<block_size, num_comp" << var_suffix << ", num_q_comp" << var_suffix << ", " << P_name
             << ", Q>(inputs[" << i << "].";
        switch (eval_mode) {
          case CEED_EVAL_INTERP:
            code << "interp";
            break;
          case CEED_EVAL_GRAD:
            code << "grad";
            break;
          case CEED_EVAL_DIV:
            code << "div";
            break;
          case CEED_EVAL_CURL:
            code << "curl";
            break;
          // LCOV_EXCL_START
          case CEED_EVAL_NONE:
          case CEED_EVAL_WEIGHT:
            // excluded above
            break;
            // LCOV_EXCL_STOP
        }
        code << ", e_arr" << var_suffix << ", q_arr" << var_suffix << ");\n";
      }
    }
  } else {
    if (eval_mode == CEED_EVAL_NONE) {
      code << tab << "CeedScalar *e_arr" << var_suffix << " = q_arr" << var_suffix << ";\n";
    } else {
      code << tab << "CeedScalar *e_arr" << var_suffix << " = e_arr_scratch;\n";
    }
    if (is_tensor) {
      switch (eval_mode) {
        case CEED_EVAL_NONE:
          break;
        case CEED_EVAL_INTERP: {
          if (is_at_points) {
            code << tab << "CeedBasis_Apply_Transpose_Interp_AtPoints_Tensor_" << dim << "D<block_size, max_num_points, num_comp" << var_suffix
                 << ", " << P_name << ", Q_1d, " << (output_apply_add[i] ? "true" : "false") << ">(outputs[" << i
                 << "].interp, e_arr_points_cheby, q_arr" << var_suffix << ", e_arr" << var_suffix << ", t_cheby_arr" << (dim > 1 ? ", t_arr_0" : "")
                 << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          } else if (is_collocated) {
            code << tab << "{\n";
            tab.push();
            code << tab << "for (CeedInt i = 0; i < num_comp" << var_suffix << " * Q * block_size; i++) e_arr" << var_suffix << "[i] "
                 << (output_apply_add[i] ? "+" : "") << "= q_arr" << var_suffix << "[i];\n";
            tab.pop();
            code << tab << "}\n";
          } else {
            code << tab << "CeedBasis_Apply_Transpose_Interp_Tensor_" << dim << "D<block_size, num_comp" << var_suffix << ", " << P_name << ", Q_1d, "
                 << (output_apply_add[i] ? "true" : "false") << ">(outputs[" << i << "].interp, q_arr" << var_suffix << ", e_arr" << var_suffix
                 << (dim > 1 ? ", t_arr_0" : "") << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          }
        } break;
        case CEED_EVAL_GRAD: {
          if (is_at_points) {
            code << tab << "CeedBasis_Apply_Transpose_Grad_AtPoints_Tensor_" << dim << "D<block_size, max_num_points, num_comp" << var_suffix << ", "
                 << P_name << ", Q_1d, " << (output_apply_add[i] ? "true" : "false") << ">(outputs[" << i
                 << "].interp, e_arr_points_cheby, e_arr_points_dcheby, q_arr" << var_suffix << ", e_arr" << var_suffix << ", t_cheby_arr"
                 << (dim > 1 ? ", t_arr_0" : "") << (dim > 2 ? ", t_arr_1" : "") << ");\n";

          } else {
            std::string name = (dim > 2 && has_collocated_grad ? "Collo_Tensor_" : "Tensor_") + std::to_string(dim) + "D";

            code << tab << "CeedBasis_Apply_Transpose_Grad_" << name << "<block_size, num_comp" << var_suffix << ", " << P_name << ", Q_1d, "
                 << (output_apply_add[i] ? "true" : "false") << ">(outputs[" << i << "].interp, outputs[" << i << "].grad, q_arr" << var_suffix
                 << ", e_arr" << var_suffix << (dim > 1 ? ", t_arr_0" : "") << (dim > 2 ? ", t_arr_1" : "") << ");\n";
          }
        } break;
        // LCOV_EXCL_START
        case CEED_EVAL_WEIGHT:
        case CEED_EVAL_DIV:
        case CEED_EVAL_CURL:
          // TODO: Not implemented
          data->use_fallback = true;
          break;
          // LCOV_EXCL_STOP
      }
    } else {
      if (eval_mode == CEED_EVAL_WEIGHT) {
        // Should not occur
      } else if (eval_mode != CEED_EVAL_NONE) {
        code << tab << "CeedBasis_Apply_Transpose_NonTensor<block_size, num_comp" << var_suffix << ", num_q_comp" << var_suffix << ", " << P_name
             << ", Q, " << (output_apply_add[i] ? "true" : "false") << ">(outputs[" << i << "].";
        switch (eval_mode) {
          case CEED_EVAL_INTERP:
            code << "interp";
            break;
          case CEED_EVAL_GRAD:
            code << "grad";
            break;
          case CEED_EVAL_DIV:
            code << "div";
            break;
          case CEED_EVAL_CURL:
            code << "curl";
            break;
          // LCOV_EXCL_START
          case CEED_EVAL_NONE:
          case CEED_EVAL_WEIGHT:
            break;
            // LCOV_EXCL_STOP
        }
        code << ", q_arr" << var_suffix << ", e_arr" << var_suffix << ");\n";
      }
    }
  }
  // Reference Basis data
  switch (eval_mode) {
    case CEED_EVAL_NONE:
      break;
    case CEED_EVAL_WEIGHT:
      CeedCallBackend(CeedBasisGetQWeights(basis, &data->inputs[i].weights));
      break;
    case CEED_EVAL_INTERP: {
      const CeedScalar **ptr = is_input ? &data->inputs[i].interp : &data->outputs[i].interp;

      if (is_at_points) {
        CeedBasis basis_chebyshev;

        CeedCallBackend(CeedBasisGetChebyshevData(basis, &basis_chebyshev, NULL));
        CeedCallBackend(CeedBasisGetInterp1D(basis_chebyshev, ptr));
        CeedCallBackend(CeedBasisDestroy(&basis_chebyshev));
      } else if (is_tensor) {
        CeedCallBackend(CeedBasisGetInterp1D(basis, ptr));
      } else {
        CeedCallBackend(CeedBasisGetInterp(basis, ptr));
      }
    } break;
    case CEED_EVAL_GRAD: {
      if (is_tensor) {
        const CeedScalar **interp_ptr = is_input ? &data->inputs[i].interp : &data->outputs[i].interp;
        const CeedScalar **grad_ptr   = is_input ? &data->inputs[i].grad : &data->outputs[i].grad;

        if (is_at_points) {
          CeedBasis basis_chebyshev;

          CeedCallBackend(CeedBasisGetChebyshevData(basis, &basis_chebyshev, NULL));
          CeedCallBackend(CeedBasisGetInterp1D(basis_chebyshev, interp_ptr));
          CeedCallBackend(CeedBasisDestroy(&basis_chebyshev));
        } else {
          CeedCallBackend(CeedBasisGetInterp1D(basis, interp_ptr));
          if (dim > 2 && has_collocated_grad) {
            CeedCallBackend(CeedBasisGetCollocatedGrad1D(basis, grad_ptr));
          } else {
            CeedCallBackend(CeedBasisGetGrad1D(basis, grad_ptr));
          }
        }
      } else {
        const CeedScalar **ptr = is_input ? &data->inputs[i].grad : &data->outputs[i].grad;

        CeedCallBackend(CeedBasisGetGrad(basis, ptr));
      }
    } break;
    case CEED_EVAL_DIV: {
      const CeedScalar **ptr = is_input ? &data->inputs[i].div : &data->outputs[i].div;

      CeedCallBackend(CeedBasisGetDiv(basis, ptr));
    } break;
    case CEED_EVAL_CURL: {
      const CeedScalar **ptr = is_input ? &data->inputs[i].curl : &data->outputs[i].curl;

      CeedCallBackend(CeedBasisGetCurl(basis, ptr));
    } break;
  }
  CeedCallBackend(CeedBasisDestroy(&basis));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// QFunction
//------------------------------------------------------------------------------
static int CeedOperatorBuildKernelQFunction_Cpu_Gen(std::ostringstream &code, CeedOperator_Cpu_Gen *data, Tab &tab, CeedInt num_input_fields,
                                                    CeedOperatorField *op_input_fields, CeedQFunctionField *qf_input_fields,
                                                    CeedInt num_output_fields, CeedOperatorField *op_output_fields,
                                                    CeedQFunctionField *qf_output_fields, const char *qfunction_name, bool is_at_points) {
  // Setup input array
  code << tab << "// ---- QFunction inputs\n";
  code << tab << "const CeedScalar* q_arrs_in[" << num_input_fields << "] = {\n";
  tab.push();
  for (CeedInt i = 0; i < num_input_fields; i++) {
    code << tab << "q_arr_in_" << i << ",\n";
  }
  tab.pop();
  code << tab << "};\n\n";
  // Setup input array
  code << tab << "// ---- QFunction outputs\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    std::string var_suffix = "_out_" + std::to_string(i);
    std::string vec_size   = "num_q_comp_out_" + std::to_string(i) + " * num_comp_out_" + std::to_string(i) + " * " +
                             (is_at_points ? "max_num_points" : "Q") + " * block_size";

    CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, var_suffix, vec_size, false));
    if (is_at_points) {
      code << tab << "for (CeedInt p = 0; p < " << vec_size << "; p++) q_arr" << var_suffix << "[p] = 0.;\n";
    }
  }
  code << tab << "CeedScalar* q_arrs_out[" << num_output_fields << "] = {\n";
  tab.push();
  for (CeedInt i = 0; i < num_output_fields; i++) {
    code << tab << "q_arr_out_" << i << ",\n";
  }
  tab.pop();
  code << tab << "};\n\n";
  // Call QFunction
  code << tab << "// ---- Call User QFunction\n";
  if (is_at_points) {
    code << tab << "{\n";
    tab.push();
    code << tab << "const CeedInt num_elem_apply = (block * block_size < num_elem) ? block_size : (num_elem % block_size);\n\n";
    code << tab << "for (CeedInt elem = 0; elem < num_elem_apply; elem++) {\n";
    tab.push();
    code << tab << "const CeedInt num_points = points->offsets[block * block_size + elem + 1] - points->offsets[block * block_size + elem];\n\n";
    code << tab << "CeedCall(" << std::string(qfunction_name) << "(ctx, num_points, q_arrs_in, q_arrs_out));\n";
    tab.pop();
    code << tab << "}\n";
    tab.pop();
    code << tab << "}\n";
  } else {
    code << tab << "CeedCall(" << std::string(qfunction_name) << "(ctx, Q * block_size, q_arrs_in, q_arrs_out));\n\n";
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Operator Build
//------------------------------------------------------------------------------

extern "C" int CeedOperatorBuildKernel_Cpu_Gen(CeedOperator op, bool *is_good_build) {
  const char           *qfunction_name;
  bool                  is_at_points = false, has_interp_at_points = false, has_grad_at_points = false, is_xsmm;
  CeedInt               num_input_fields, num_output_fields, block_size = 1, max_num_points = 1, dim_points = 1, max_dim = 1;
  Ceed                  ceed;
  CeedQFunction         qf;
  CeedQFunctionField   *qf_input_fields, *qf_output_fields;
  CeedOperatorField    *op_input_fields, *op_output_fields;
  CeedOperator_Cpu_Gen *data;
  std::ostringstream    code;
  Tab                   tab;

  CeedCallBackend(CeedOperatorGetData(op, &data));
  {
    bool is_setup_done;

    CeedCallBackend(CeedOperatorIsSetupDone(op, &is_setup_done));
    if (is_setup_done) {
      *is_good_build = !data->use_fallback;
      return CEED_ERROR_SUCCESS;
    }
  }
  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  {
    Ceed_Cpu_Gen *ceed_data;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    is_xsmm = ceed_data->is_xsmm;
    if (!is_at_points) block_size = ceed_data->block_size;
  }
  if (is_at_points) {
    CeedElemRestriction      rstr_points;
    CeedElemRestriction_Ref *rstr_data;

    CeedCallBackend(CeedOperatorAtPointsGetPoints(op, &rstr_points, NULL));
    CeedCallBackend(CeedElemRestrictionGetMaxPointsInElement(rstr_points, &max_num_points));
    CeedCallBackend(CeedElemRestrictionGetNumComponents(rstr_points, &dim_points));
    CeedCallBackend(CeedElemRestrictionGetData(rstr_points, &rstr_data));
    data->points.offsets = rstr_data->offsets;
    CeedCallBackend(CeedElemRestrictionDestroy(&rstr_points));
  }
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedQFunctionGetFields(qf, NULL, &qf_input_fields, NULL, &qf_output_fields));
  CeedCallBackend(CeedOperatorGetFields(op, &num_input_fields, &op_input_fields, &num_output_fields, &op_output_fields));
  assert(num_input_fields >= 0 && num_input_fields < CEED_FIELD_MAX);
  assert(num_output_fields >= 0 && num_output_fields < CEED_FIELD_MAX);

  // Load object source files
  code << tab << "// Ceed headers\n";
  code << tab << "#include <ceed.h>\n";
  code << tab << "#include <ceed/backend.h>\n\n";
  code << tab << "// Ceed object templates\n";
  code << tab << "#include <ceed/jit-source/cpu-gen/cpu-gen-restriction-templates.h>\n";
  if (is_xsmm) {
    code << tab << "#include <ceed/jit-source/cpu-gen/cpu-gen-tensor-contract-templates-xsmm.h>\n\n";
  } else {
    code << tab << "#include <ceed/jit-source/cpu-gen/cpu-gen-tensor-contract-templates-ref.h>\n\n";
  }
  code << tab << "#include <ceed/jit-source/cpu-gen/cpu-gen-basis-templates.h>\n\n";

  // C++ needs to know this size at compile time because it doesn't support reshaping via VLA
  code << "// Ceed QFunction VLA array reshaping\n";
  code << tab << "#undef CEED_Q_VLA\n";
  if (is_at_points) {
    code << tab << "#define CEED_Q_VLA " << max_num_points * block_size << "\n\n";
  } else {
    CeedInt Q;

    CeedCallBackend(CeedOperatorGetNumQuadraturePoints(op, &Q));
    code << tab << "#define CEED_Q_VLA " << Q * block_size << "\n\n";
  }

  // Add user QFunction source
  {
    const char *source_path;

    CeedCallBackend(CeedQFunctionGetSourcePath(qf, &source_path));
    CeedCheck(source_path, ceed, CEED_ERROR_UNSUPPORTED, "/cpu/self/gen backends require QFunction source code file");

    code << tab << "// User QFunction source\n";
    code << tab << "#include \"" << source_path << "\"\n\n";
  }

  // Get QFunction name
  std::string operator_name;

  CeedCallBackend(CeedQFunctionGetKernelName(qf, &qfunction_name));
  operator_name = "CeedOperator_" + std::string(qfunction_name) + "_Cpu_Gen" + (is_xsmm ? "_Xsmm" : "");

  // Open function body
  code << tab << "// Operator function\n";
  code << tab << "static inline int " << operator_name
       << "(Ceed ceed, void *ctx, const PointsData_Cpu_Gen *points, const InputFieldData_Cpu_Gen *inputs, OutputFieldData_Cpu_Gen *outputs) {\n";
  tab.push();

  // Get problem info
  code << tab << "// Operator constants\n";
  code << tab << "constexpr CeedInt block_size = " << block_size << ";\n";
  if (!is_at_points) {
    CeedInt Q;

    CeedCallBackend(CeedOperatorGetNumQuadraturePoints(op, &Q));
    code << tab << "constexpr CeedInt Q = " << Q << ";\n";
  } else {
    code << tab << "constexpr CeedInt Q = " << max_num_points << ";\n";
  }
  {
    CeedInt Q_1d = -1;

    for (CeedInt i = 0; (Q_1d == -1) && (i < num_input_fields); i++) {
      bool      is_tensor;
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (is_tensor) {
        CeedCallBackend(CeedBasisGetNumQuadraturePoints1D(basis, &Q_1d));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    for (CeedInt i = 0; (Q_1d == -1) && (i < num_output_fields); i++) {
      bool      is_tensor;
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (is_tensor) {
        CeedCallBackend(CeedBasisGetNumQuadraturePoints1D(basis, &Q_1d));
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    if (Q_1d != -1) {
      code << tab << "constexpr CeedInt Q_1d = " << Q_1d << ";\n";
    }
    CeedInt max_P_1d = 0, max_num_comp = 0;

    for (CeedInt i = 0; i < num_input_fields; i++) {
      bool      is_tensor;
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_input_fields[i], &basis));
      CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (is_tensor) {
        CeedInt P_1d, num_comp, dim;

        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
        max_P_1d = CeedIntMax(max_P_1d, P_1d);
        CeedCallBackend(CeedBasisGetNumComponents(basis, &num_comp));
        max_num_comp = CeedIntMax(max_num_comp, num_comp);
        CeedCallBackend(CeedBasisGetDimension(basis, &dim));
        max_dim = CeedIntMax(max_dim, dim);
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      bool      is_tensor;
      CeedBasis basis;

      CeedCallBackend(CeedOperatorFieldGetBasis(op_output_fields[i], &basis));
      CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor));
      if (is_tensor) {
        CeedInt P_1d, num_comp, dim;

        CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
        max_P_1d = CeedIntMax(max_P_1d, P_1d);
        CeedCallBackend(CeedBasisGetNumComponents(basis, &num_comp));
        max_num_comp = CeedIntMax(max_num_comp, num_comp);
        CeedCallBackend(CeedBasisGetDimension(basis, &dim));
        max_dim = CeedIntMax(max_dim, dim);
      }
      CeedCallBackend(CeedBasisDestroy(&basis));
    }
    if (max_P_1d != 0 && max_num_comp > 0) {
      code << tab << "constexpr CeedInt dim = " << max_dim << ";\n";
      code << tab << "constexpr CeedInt max_P_1d = " << max_P_1d << ";\n";
      code << tab << "constexpr CeedInt max_num_comp = " << max_num_comp << ";\n";
      code << tab << "constexpr CeedInt max_contract_buffer_size = block_size * max_num_comp * Q_1d "
           << (max_dim > 1 ? " * (max_P_1d > Q_1d ? max_P_1d : Q_1d)" : "") << (max_dim > 2 ? " * (max_P_1d > Q_1d ? max_P_1d : Q_1d)" : "") << ";\n";
      if (max_dim > 1) {
        code << tab << "CeedVector t_vec_0;\n";
        code << tab << "CeedScalar *t_arr_0;\n";
        code << tab << "CeedGetWorkVector(ceed, max_contract_buffer_size, &t_vec_0);\n";
        code << tab << "CeedVectorGetArrayWrite(t_vec_0, CEED_MEM_HOST, &t_arr_0);\n";
      }
      if (max_dim > 2) {
        code << tab << "CeedVector t_vec_1;\n";
        code << tab << "CeedScalar *t_arr_1;\n";
        code << tab << "CeedGetWorkVector(ceed, max_contract_buffer_size, &t_vec_1);\n";
        code << tab << "CeedVectorGetArrayWrite(t_vec_1, CEED_MEM_HOST, &t_arr_1);\n";
      }
    }
  }
  if (is_at_points) {
    for (CeedInt i = 0; i < num_input_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
      has_interp_at_points = has_interp_at_points || eval_mode == CEED_EVAL_INTERP;
      has_grad_at_points   = has_grad_at_points || eval_mode == CEED_EVAL_GRAD;
    }
    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedEvalMode eval_mode;

      CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
      has_interp_at_points = has_interp_at_points || eval_mode == CEED_EVAL_INTERP;
      has_grad_at_points   = has_grad_at_points || eval_mode == CEED_EVAL_GRAD;
    }
    code << tab << "constexpr CeedInt max_num_points = " << max_num_points << ";\n";
    code << tab << "constexpr CeedInt dim_points = " << dim_points << ";\n";
    code << tab << "CeedVector t_cheby_vec;\n";
    code << tab << "CeedScalar *t_cheby_arr;\n";
    code << tab << "constexpr CeedInt cheby_buffer_size = block_size * max_num_comp * Q_1d" << (max_dim > 1 ? " * Q_1d" : "")
         << (max_dim > 2 ? " * Q_1d" : "") << ";\n";
    code << tab << "CeedGetWorkVector(ceed, cheby_buffer_size, &t_cheby_vec);\n";
    code << tab << "CeedVectorGetArrayWrite(t_cheby_vec, CEED_MEM_HOST, &t_cheby_arr);\n";
  }
  {
    CeedInt num_elem;

    CeedCallBackend(CeedOperatorGetNumElements(op, &num_elem));
    code << tab << "constexpr CeedInt num_elem = " << num_elem << ";\n";
    code << tab << "constexpr CeedInt num_blocks = (num_elem / block_size) + !!(num_elem % block_size);\n\n";
  }

  // Determine best input field processing order
  CeedInt field_rstr_in_buffer[CEED_FIELD_MAX], input_field_order[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_input_fields; i++) {
    field_rstr_in_buffer[i] = -1;
    input_field_order[i]    = -1;
  }
  {
    bool    is_ordered[CEED_FIELD_MAX];
    CeedInt curr_index = 0;

    for (CeedInt i = 0; i < num_input_fields; i++) is_ordered[i] = false;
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

  // And best output field order
  bool    output_skip_rstr[CEED_FIELD_MAX] = {false}, output_apply_add_basis[CEED_FIELD_MAX] = {false};
  CeedInt output_field_order[CEED_FIELD_MAX];

  for (CeedInt i = 0; i < num_output_fields; i++) output_field_order[i] = -1;
  {
    bool    is_ordered[CEED_FIELD_MAX];
    CeedInt curr_index = 0;

    for (CeedInt i = 0; i < num_output_fields; i++) is_ordered[i] = false;
    for (CeedInt i = 0; i < num_output_fields; i++) {
      CeedVector          vec_i;
      CeedElemRestriction rstr_i;

      if (is_ordered[i]) continue;
      is_ordered[i]                  = true;
      output_field_order[curr_index] = i;
      curr_index++;
      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec_i));
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &rstr_i));
      for (CeedInt j = i + 1; j < num_output_fields; j++) {
        CeedVector          vec_j;
        CeedElemRestriction rstr_j;

        CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[j], &vec_j));
        CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[j], &rstr_j));
        if (rstr_i == rstr_j && vec_i == vec_j) {
          is_ordered[j]                  = true;
          output_field_order[curr_index] = j;
          curr_index++;
        }
        CeedCallBackend(CeedVectorDestroy(&vec_j));
        CeedCallBackend(CeedElemRestrictionDestroy(&rstr_j));
      }
      CeedCallBackend(CeedVectorDestroy(&vec_i));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_i));
    }
  }
  for (CeedInt i = num_output_fields - 1; i >= 0; i--) {
    CeedVector          vec_i;
    CeedElemRestriction rstr_i;

    CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[i], &vec_i));
    CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &rstr_i));
    for (CeedInt j = i - 1; j >= 0; j--) {
      CeedVector          vec_j;
      CeedElemRestriction rstr_j;

      CeedCallBackend(CeedOperatorFieldGetVector(op_output_fields[j], &vec_j));
      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[j], &rstr_j));
      if (vec_i == vec_j && rstr_i == rstr_j) {
        output_skip_rstr[j]       = true;
        output_apply_add_basis[i] = true;
      }
      CeedCallBackend(CeedVectorDestroy(&vec_j));
      CeedCallBackend(CeedElemRestrictionDestroy(&rstr_j));
    }
    CeedCallBackend(CeedVectorDestroy(&vec_i));
    CeedCallBackend(CeedElemRestrictionDestroy(&rstr_i));
  }

  // Field info
  code << tab << "// Field constants\n";
  code << tab << "// -- Input Fields\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedInt field = input_field_order[i];

    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cpu_Gen(code, data, tab, field, op_input_fields[field], qf_input_fields[field], true));
  }
  code << tab << "\n";
  code << tab << "// -- Output Fields\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedOperatorBuildKernelFieldData_Cpu_Gen(code, data, tab, i, op_output_fields[i], qf_output_fields[i], false));
  }
  code << "\n";

  if (data->use_fallback) {
    // LCOV_EXCL_START
    *is_good_build = false;
    CeedCallBackend(CeedOperatorSetSetupDone(op));
    CeedCallBackend(CeedDestroy(&ceed));
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    return CEED_ERROR_SUCCESS;
    // LCOV_EXCL_STOP
  }

  // Compute minimum buffer space needed
  CeedInt max_rstr_buffer_size = 1;

  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE && eval_mode != CEED_EVAL_WEIGHT) {
      CeedInt             num_comp, elem_size;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size));
      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * elem_size);
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedEvalMode eval_mode;

    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_output_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_NONE) {
      CeedInt             num_comp, elem_size;
      CeedElemRestriction elem_rstr;

      CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_output_fields[i], &elem_rstr));
      CeedCallBackend(CeedElemRestrictionGetNumComponents(elem_rstr, &num_comp));
      CeedCallBackend(CeedElemRestrictionGetElementSize(elem_rstr, &elem_size);
                      max_rstr_buffer_size = CeedIntMax(max_rstr_buffer_size, num_comp * elem_size));
      CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
    }
  }
  code << tab << "// Scratch restriction buffer space\n";
  code << tab << "constexpr CeedInt max_e_buffer_size = " << max_rstr_buffer_size << ";\n";
  CeedCallBackend(CeedOperatorGetWorkVectorAndArrayHelper(code, tab, "_scratch", "max_e_buffer_size", true));
  code << "\n";

  // Loop over blocks
  code << tab << "// Loop over blocks\n";
  code << tab << "for (CeedInt block = 0; block < num_blocks; block++) {\n";
  tab.push();

  // AtPoints data
  if (is_at_points) {
    code << tab << "// -- Points ElemRestriction\n";
    code << tab << "CeedScalar e_arr_points[block_size * max_num_points * dim_points];\n";
    code << tab
         << "CeedElemRestriction_Apply_NoTranspose_AtPoints<block_size, max_num_points, dim_points>(block, points->offsets, points->l_arr, "
            "e_arr_points);\n";
    code << tab << "// -- Points Chebyshev polynomials\n";
    if (has_interp_at_points || has_grad_at_points) {
      code << tab << "CeedScalar e_arr_points_cheby[block_size * max_num_points * dim_points * Q_1d];\n";
    }
    if (has_grad_at_points) {
      code << tab << "CeedScalar e_arr_points_dcheby[block_size * max_num_points * dim_points * Q_1d];\n";
    }
    if (has_interp_at_points || has_grad_at_points) {
      code << tab << "CeedBasis_ChebyshevPolynomialEval<block_size, max_num_points, dim_points, Q_1d>(e_arr_points, e_arr_points_cheby);\n";
    }
    if (has_grad_at_points) {
      code << tab << "CeedBasis_ChebyshevDerivativeEval<block_size, max_num_points, dim_points, Q_1d>(e_arr_points, e_arr_points_dcheby);\n";
    }
    code << tab << "\n";
  }

  // Apply ElemRestrictions
  code << tab << "// -- Input ElemRestrictions and Bases\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedInt field = input_field_order[i];

    CeedCallBackend(CeedOperatorBuildKernelRestriction_Cpu_Gen(code, data, tab, field, field_rstr_in_buffer, op_input_fields[field],
                                                               qf_input_fields[field], true, block_size));
    CeedCallBackend(CeedOperatorBuildKernelBasis_Cpu_Gen(code, data, tab, field, NULL, op_input_fields[field], qf_input_fields[field], true,
                                                         is_at_points));
  }
  code << tab << "\n";

  // Apply QFunction
  code << tab << "// -- QFunction\n";
  CeedCallBackend(CeedOperatorBuildKernelQFunction_Cpu_Gen(code, data, tab, num_input_fields, op_input_fields, qf_input_fields, num_output_fields,
                                                           op_output_fields, qf_output_fields, qfunction_name, is_at_points));

  // Clean up input e/q scratch
  code << tab << "// -- Clean up input scratch\n";
  for (CeedInt i = 0; i < num_input_fields; i++) {
    CeedEvalMode        eval_mode = CEED_EVAL_NONE;
    CeedRestrictionType rstr_type = CEED_RESTRICTION_STANDARD;
    CeedElemRestriction elem_rstr;

    CeedCallBackend(CeedOperatorFieldGetElemRestriction(op_input_fields[i], &elem_rstr));
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qf_input_fields[i], &eval_mode));
    if (eval_mode != CEED_EVAL_WEIGHT && (rstr_type == CEED_RESTRICTION_POINTS || eval_mode == CEED_EVAL_NONE)) {
      CeedCallBackend(CeedOperatorRestoreWorkVectorAndArrayHelper(code, tab, "_in_" + std::to_string(i), true));
    } else {
      CeedCallBackend(CeedOperatorRestoreWorkVectorAndArrayHelper(code, tab, "_in_" + std::to_string(i), false));
    }
    CeedCallBackend(CeedElemRestrictionDestroy(&elem_rstr));
  }
  code << "\n";

  // Apply ElemRestrictions Transpose
  code << tab << "// -- Output Bases and ElemRestrictions\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedInt field = output_field_order[i];

    CeedCallBackend(CeedOperatorBuildKernelBasis_Cpu_Gen(code, data, tab, field, output_apply_add_basis, op_output_fields[field],
                                                         qf_output_fields[field], false, is_at_points));
    if (!output_skip_rstr[field]) {
      CeedCallBackend(CeedOperatorBuildKernelRestriction_Cpu_Gen(code, data, tab, field, NULL, op_output_fields[field], qf_output_fields[field],
                                                                 false, block_size));
    }
  }
  code << "\n";

  // Clean up output e/q scratch
  code << tab << "// -- Clean up output scratch\n";
  for (CeedInt i = 0; i < num_output_fields; i++) {
    CeedCallBackend(CeedOperatorRestoreWorkVectorAndArrayHelper(code, tab, "_out_" + std::to_string(i), false));
  }

  // Close loop over blocks
  tab.pop();
  code << tab << "}\n";

  // Clean up e-vec scratch
  CeedCallBackend(CeedOperatorRestoreWorkVectorAndArrayHelper(code, tab, "_scratch", true));
  if (max_dim > 1) {
    code << tab << "CeedVectorRestoreArray(t_vec_0, &t_arr_0);\n";
    code << tab << "CeedRestoreWorkVector(ceed, &t_vec_0);\n";
  }
  if (max_dim > 2) {
    code << tab << "CeedVectorRestoreArray(t_vec_1, &t_arr_1);\n";
    code << tab << "CeedRestoreWorkVector(ceed, &t_vec_1);\n";
  }
  if (is_at_points) {
    code << tab << "CeedVectorRestoreArray(t_cheby_vec, &t_cheby_arr);\n";
    code << tab << "CeedRestoreWorkVector(ceed, &t_cheby_vec);\n";
  }

  // Return
  code << tab << "return CEED_ERROR_SUCCESS;\n";

  // Close function body
  tab.pop();
  code << tab << "}\n\n";

  // Compute key
  {
    std::size_t hash = std::hash<std::string>{}(code.str());

    // Wrapper function with hash
    code << tab << "extern \"C\" int " << operator_name << "_" << hash
         << "(Ceed ceed, void *ctx, const PointsData_Cpu_Gen *points, const InputFieldData_Cpu_Gen *inputs, OutputFieldData_Cpu_Gen *outputs) {\n";
    tab.push();
    code << tab << "CeedCall(" << operator_name << "(ceed, ctx, points, inputs, outputs));\n";
    code << tab << "return CEED_ERROR_SUCCESS;\n";
    tab.pop();
    code << tab << "}\n\n";
    operator_name += "_" + std::to_string(hash);
  }

  // Compile
  CeedCallBackend(CeedTryCompile_Cpu(ceed, code.str().c_str(), operator_name.c_str(), is_good_build, &data->handle, &data->function, 0));
  if (!*is_good_build) data->use_fallback = true;

  // Cleanup
  CeedCallBackend(CeedOperatorSetSetupDone(op));
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}
