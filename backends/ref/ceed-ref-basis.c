// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <ceed.h>
#include <ceed/backend.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "ceed-ref.h"

//------------------------------------------------------------------------------
// Check user setting or default to order rule of thumb
//------------------------------------------------------------------------------
static inline bool CeedBasisUseEvenOdd_Ref(const Ceed ceed, CeedSymmetryType symmetry_type, CeedInt B, CeedInt J) {
  bool is_set;

  if (symmetry_type != CEED_SYMMETRY_SYMMETRIC && symmetry_type != CEED_SYMMETRY_ANTISYMMETRIC) return false;
  CeedCallBackend(CeedGetIsSetContractUseEvenOdd(ceed, &is_set));
  if (is_set) {
    bool use_even_odd;

    CeedCallBackend(CeedGetContractUseEvenOdd(ceed, &use_even_odd));
    return use_even_odd;
  }
  return B >= CEED_EVEN_ODD_MIN_DIM && J >= CEED_EVEN_ODD_MIN_DIM;
}

//------------------------------------------------------------------------------
// Basis Apply
//------------------------------------------------------------------------------
static int CeedBasisApplyCore_Ref(CeedBasis basis, bool apply_add, CeedInt num_elem, CeedTransposeMode t_mode, CeedEvalMode eval_mode, CeedVector U,
                                  CeedVector V) {
  bool               is_tensor_basis, is_collocated, has_collocated_grad, add = apply_add || (t_mode == CEED_TRANSPOSE);
  CeedInt            dim, num_comp, q_comp, num_nodes, num_qpts;
  const CeedScalar  *u;
  CeedScalar        *v;
  Ceed               ceed;
  CeedTensorContract contract;

  CeedCallBackend(CeedBasisGetCeed(basis, &ceed));
  CeedCheck(num_elem <= 8, ceed, CEED_ERROR_BACKEND, "CPU CeedBasisApply designed for at most 8 elements at a time");

  CeedCallBackend(CeedBasisGetDimension(basis, &dim));
  CeedCallBackend(CeedBasisGetNumComponents(basis, &num_comp));
  CeedCallBackend(CeedBasisGetNumQuadratureComponents(basis, eval_mode, &q_comp));
  CeedCallBackend(CeedBasisGetNumNodes(basis, &num_nodes));
  CeedCallBackend(CeedBasisGetNumQuadraturePoints(basis, &num_qpts));
  CeedCallBackend(CeedBasisGetTensorContract(basis, &contract));
  if (U != CEED_VECTOR_NONE) {
    CeedCallBackend(CeedVectorGetArrayRead(U, CEED_MEM_HOST, &u));
  } else {
    CeedCheck(eval_mode == CEED_EVAL_WEIGHT, ceed, CEED_ERROR_BACKEND, "An input vector is required for this CeedEvalMode");
  }
  // Clear v if operating in transpose
  if (apply_add) {
    CeedCallBackend(CeedVectorGetArray(V, CEED_MEM_HOST, &v));
  } else {
    CeedCallBackend(CeedVectorGetArrayWrite(V, CEED_MEM_HOST, &v));
  }

  if (t_mode == CEED_TRANSPOSE && !apply_add) {
    CeedSize len;

    CeedCallBackend(CeedVectorGetLength(V, &len));
    for (CeedInt i = 0; i < len; i++) v[i] = 0.0;
  }

  CeedCallBackend(CeedBasisIsTensor(basis, &is_tensor_basis));
  CeedCallBackend(CeedBasisIsCollocated(basis, &is_collocated));
  CeedCallBackend(CeedBasisHasCollocatedGrad(basis, &has_collocated_grad));
  if (is_tensor_basis) {
    // Tensor basis
    CeedInt     P_1d, Q_1d;
    CeedScalar *scratch_arr_1 = NULL, *scratch_arr_2 = NULL;
    CeedVector  scratch_vec_1, scratch_vec_2;

    CeedCallBackend(CeedBasisGetNumNodes1D(basis, &P_1d));
    CeedCallBackend(CeedBasisGetNumQuadraturePoints1D(basis, &Q_1d));
    if (eval_mode != CEED_EVAL_WEIGHT) {
      CeedSize len = num_elem * num_comp * Q_1d * CeedIntPow(P_1d > Q_1d ? P_1d : Q_1d, dim - 1);

      CeedCallBackend(CeedGetWorkVector(ceed, len, &scratch_vec_1));
      CeedCallBackend(CeedGetWorkVector(ceed, len, &scratch_vec_2));
      CeedCallBackend(CeedVectorGetArrayWrite(scratch_vec_1, CEED_MEM_HOST, &scratch_arr_1));
      CeedCallBackend(CeedVectorGetArrayWrite(scratch_vec_2, CEED_MEM_HOST, &scratch_arr_2));
    }
    CeedScalar *scratch[2] = {scratch_arr_1, scratch_arr_2};

    switch (eval_mode) {
      // Interpolate to/from quadrature points
      case CEED_EVAL_INTERP: {
        if (is_collocated) {
          memcpy(v, u, num_elem * num_comp * num_nodes * sizeof(u[0]));
        } else {
          CeedInt P = P_1d, Q = Q_1d;

          if (t_mode == CEED_TRANSPOSE) {
            P = Q_1d;
            Q = P_1d;
          }

          CeedInt           pre = num_comp * CeedIntPow(P, dim - 1), post = num_elem;
          const CeedScalar *interp_1d;
          CeedSymmetryType  interp_1d_symmetry;
          const CeedScalar *interp_1d_even = NULL, *interp_1d_odd = NULL;

          CeedCallBackend(CeedBasisGetInterp1D(basis, &interp_1d));

          // Use user preference or FLOP counting heuristic
          CeedCallBackend(CeedBasisGetSymmetryTypeInterp1D(basis, &interp_1d_symmetry));
          const bool use_even_odd = CeedBasisUseEvenOdd_Ref(ceed, interp_1d_symmetry, P, Q);

          if (use_even_odd) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionInterp1D(basis, &interp_1d_even, &interp_1d_odd));
          }

          // Contract per dimension
          for (CeedInt d = 0; d < dim; d++) {
            if (use_even_odd) {
              CeedCallBackend(CeedTensorContractApplyEvenOdd(contract, pre, P, post, Q, interp_1d_even, interp_1d_odd, interp_1d_symmetry, t_mode,
                                                             add && (d == dim - 1), d == 0 ? u : scratch[d % 2],
                                                             d == dim - 1 ? v : scratch[(d + 1) % 2]));
            } else {
              CeedCallBackend(CeedTensorContractApply(contract, pre, P, post, Q, interp_1d, t_mode, add && (d == dim - 1),
                                                      d == 0 ? u : scratch[d % 2], d == dim - 1 ? v : scratch[(d + 1) % 2]));
            }
            pre /= P;
            post *= Q;
          }
        }
      } break;
      // Evaluate the gradient to/from quadrature points
      case CEED_EVAL_GRAD: {
        // In CEED_NOTRANSPOSE mode:
        // u has shape [dim, num_comp, P^dim, num_elem], row-major layout
        // v has shape [dim, num_comp, Q^dim, num_elem], row-major layout
        // In CEED_TRANSPOSE mode, the sizes of u and v are switched.
        CeedInt P = P_1d, Q = Q_1d;

        if (t_mode == CEED_TRANSPOSE) {
          P = Q_1d;
          Q = Q_1d;
        }
        CeedInt pre = num_comp * CeedIntPow(P, dim - 1), post = num_elem;

        if (is_collocated) {  // Qpts collocated with nodes
          const CeedScalar *grad_1d;
          CeedSymmetryType  grad_1d_symmetry;
          const CeedScalar *grad_1d_even = NULL, *grad_1d_odd = NULL;

          CeedCallBackend(CeedBasisGetGrad1D(basis, &grad_1d));

          // Use user preference or FLOP counting heuristic
          CeedCallBackend(CeedBasisGetSymmetryTypeGrad1D(basis, &grad_1d_symmetry));
          const bool use_even_odd = CeedBasisUseEvenOdd_Ref(ceed, grad_1d_symmetry, P, Q);

          if (use_even_odd) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionGrad1D(basis, &grad_1d_even, &grad_1d_odd));
          }

          // Dim contractions, identity in other directions
          CeedInt pre = num_comp * CeedIntPow(P, dim - 1), post = num_elem;

          for (CeedInt d = 0; d < dim; d++) {
            const CeedScalar *in  = t_mode == CEED_NOTRANSPOSE ? u : &u[d * num_comp * num_qpts * num_elem];
            CeedScalar       *out = t_mode == CEED_TRANSPOSE ? v : &v[d * num_comp * num_qpts * num_elem];

            if (use_even_odd) {
              CeedCallBackend(CeedTensorContractApplyEvenOdd(contract, pre, P, post, Q, grad_1d_even, grad_1d_odd, grad_1d_symmetry, t_mode,
                                                             add && (d > 0), in, out));
            } else {
              CeedCallBackend(CeedTensorContractApply(contract, pre, P, post, Q, grad_1d, t_mode, add && (d > 0), in, out));
            }
            pre /= P;
            post *= Q;
          }
        } else if (has_collocated_grad && dim == 3) {  // Use Collocated gradient to cut FLOPs
          CeedScalar       *interp_scratch;
          CeedVector        interp_scratch_vec;
          CeedSymmetryType  interp_1d_symmetry;
          const CeedScalar *interp_1d;
          const CeedScalar *interp_1d_even = NULL, *interp_1d_odd = NULL;
          CeedSymmetryType  collo_grad_1d_symmetry;
          const CeedScalar *collo_grad_1d;
          const CeedScalar *collo_grad_1d_even = NULL, *collo_grad_1d_odd = NULL;

          CeedCallBackend(CeedGetWorkVector(ceed, num_elem * num_comp * CeedIntPow(Q_1d, dim), &interp_scratch_vec));
          CeedCallBackend(CeedVectorGetArrayWrite(interp_scratch_vec, CEED_MEM_HOST, &interp_scratch));

          CeedCallBackend(CeedBasisGetInterp1D(basis, &interp_1d));
          CeedCallBackend(CeedBasisGetCollocatedGrad1D(basis, &collo_grad_1d));

          // Use user preference or FLOP counting heuristic
          CeedCallBackend(CeedBasisGetSymmetryTypeInterp1D(basis, &interp_1d_symmetry));
          const bool use_even_odd_interp = CeedBasisUseEvenOdd_Ref(ceed, interp_1d_symmetry, P, Q);

          if (use_even_odd_interp) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionInterp1D(basis, &interp_1d_even, &interp_1d_odd));
          }

          CeedCallBackend(CeedBasisGetSymmetryTypeCollocatedGrad1D(basis, &collo_grad_1d_symmetry));
          const bool use_even_odd_collo_grad = CeedBasisUseEvenOdd_Ref(ceed, collo_grad_1d_symmetry, P, Q);

          if (use_even_odd_collo_grad) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionCollocatedGrad1D(basis, &collo_grad_1d_even, &collo_grad_1d_odd));
          }

          // Interpolate to quadrature points (NoTranspose)
          //  or Grad to quadrature points (Transpose)
          {
            const bool             is_notranspose = t_mode == CEED_NOTRANSPOSE;
            const bool             use_even_odd   = is_notranspose ? use_even_odd_interp : use_even_odd_collo_grad;
            const CeedScalar      *t_matrix       = is_notranspose ? interp_1d : collo_grad_1d;
            const CeedSymmetryType t_symmetry     = is_notranspose ? interp_1d_symmetry : collo_grad_1d_symmetry;
            const CeedScalar      *t_even         = is_notranspose ? interp_1d_even : collo_grad_1d_even;
            const CeedScalar      *t_odd          = is_notranspose ? interp_1d_odd : collo_grad_1d_odd;

            for (CeedInt d = 0; d < dim; d++) {
              const CeedInt     is_add = (t_mode == CEED_TRANSPOSE) && (d > 0);
              const CeedScalar *in     = is_notranspose ? (d == 0 ? u : scratch[d % 2]) : &u[d * num_qpts * num_comp * num_elem];
              CeedScalar       *out    = is_notranspose ? (d == dim - 1 ? interp_scratch : scratch[(d + 1) % 2]) : interp_scratch;

              if (use_even_odd) {
                CeedCallBackend(CeedTensorContractApplyEvenOdd(contract, pre, P, post, Q, t_even, t_odd, t_symmetry, t_mode, is_add, in, out));
              } else {
                CeedCallBackend(CeedTensorContractApply(contract, pre, P, post, Q, t_matrix, t_mode, is_add, in, out));
              }
              pre /= P;
              post *= Q;
            }
          }
          // Grad to quadrature points (NoTranspose)
          //  or Interpolate to nodes (Transpose)
          P = Q_1d, Q = Q_1d;
          if (t_mode == CEED_TRANSPOSE) {
            P = Q_1d;
            Q = P_1d;
          }
          pre = num_comp * CeedIntPow(P, dim - 1), post = num_elem;
          {
            const bool             is_notranspose = t_mode == CEED_NOTRANSPOSE;
            const bool             use_even_odd   = is_notranspose ? use_even_odd_collo_grad : use_even_odd_interp;
            const CeedScalar      *t_matrix       = is_notranspose ? collo_grad_1d : interp_1d;
            const CeedSymmetryType t_symmetry     = is_notranspose ? collo_grad_1d_symmetry : interp_1d_symmetry;
            const CeedScalar      *t_even         = is_notranspose ? collo_grad_1d_even : interp_1d_even;
            const CeedScalar      *t_odd          = is_notranspose ? collo_grad_1d_odd : interp_1d_odd;

            for (CeedInt d = 0; d < dim; d++) {
              const CeedInt     is_add = (t_mode == CEED_NOTRANSPOSE && apply_add) || (t_mode == CEED_TRANSPOSE && (d == dim - 1));
              const CeedScalar *in     = is_notranspose ? interp_scratch : (d == 0 ? interp_scratch : scratch[d % 2]);
              CeedScalar       *out    = is_notranspose ? &v[d * num_qpts * num_comp * num_elem] : (d == dim - 1 ? v : scratch[(d + 1) % 2]);

              if (use_even_odd) {
                CeedCallBackend(CeedTensorContractApplyEvenOdd(contract, pre, P, post, Q, t_even, t_odd, t_symmetry, t_mode, is_add, in, out));
              } else {
                CeedCallBackend(CeedTensorContractApply(contract, pre, P, post, Q, t_matrix, t_mode, is_add, in, out));
              }
              pre /= P;
              post *= Q;
            }
          }
          CeedCallBackend(CeedVectorRestoreArray(interp_scratch_vec, &interp_scratch));
          CeedCallBackend(CeedRestoreWorkVector(ceed, &interp_scratch_vec));
        } else {  // Underintegration, P > Q
          CeedSymmetryType  interp_1d_symmetry;
          const CeedScalar *interp_1d;
          const CeedScalar *interp_1d_even = NULL, *interp_1d_odd = NULL;
          CeedSymmetryType  grad_1d_symmetry;
          const CeedScalar *grad_1d;
          const CeedScalar *grad_1d_even = NULL, *grad_1d_odd = NULL;

          CeedCallBackend(CeedBasisGetInterp1D(basis, &interp_1d));
          CeedCallBackend(CeedBasisGetGrad1D(basis, &grad_1d));

          // Use user preference or FLOP counting heuristic
          CeedCallBackend(CeedBasisGetSymmetryTypeInterp1D(basis, &interp_1d_symmetry));
          const bool use_even_odd_interp = CeedBasisUseEvenOdd_Ref(ceed, interp_1d_symmetry, P, Q);

          if (use_even_odd_interp) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionInterp1D(basis, &interp_1d_even, &interp_1d_odd));
          }

          CeedCallBackend(CeedBasisGetSymmetryTypeGrad1D(basis, &grad_1d_symmetry));
          const bool use_even_odd_grad = CeedBasisUseEvenOdd_Ref(ceed, grad_1d_symmetry, P, Q);

          if (use_even_odd_grad) {
            CeedCallBackend(CeedBasisGetEvenOddDecompositionGrad1D(basis, &grad_1d_even, &grad_1d_odd));
          }

          if (t_mode == CEED_TRANSPOSE) {
            P = Q_1d;
            Q = P_1d;
          }

          // Dim**2 contractions, apply grad when pass == dim
          for (CeedInt p = 0; p < dim; p++) {
            CeedInt pre = num_comp * CeedIntPow(P, dim - 1), post = num_elem;

            for (CeedInt d = 0; d < dim; d++) {
              const bool             use_even_odd = (p == d) ? use_even_odd_grad : use_even_odd_interp;
              const CeedScalar      *t_matrix     = (p == d) ? grad_1d : interp_1d;
              const CeedSymmetryType t_symmetry   = (p == d) ? grad_1d_symmetry : interp_1d_symmetry;
              const CeedScalar      *t_even       = (p == d) ? grad_1d_even : interp_1d_even;
              const CeedScalar      *t_odd        = (p == d) ? grad_1d_odd : interp_1d_odd;
              const CeedScalar      *in = d == 0 ? (t_mode == CEED_NOTRANSPOSE ? u : &u[p * num_comp * num_qpts * num_elem]) : scratch[d % 2];
              CeedScalar *out = d == dim - 1 ? (t_mode == CEED_TRANSPOSE ? v : &v[p * num_comp * num_qpts * num_elem]) : scratch[(d + 1) % 2];

              if (use_even_odd) {
                CeedCallBackend(CeedTensorContractApplyEvenOdd(contract, pre, P, post, Q, t_even, t_odd, t_symmetry, t_mode, add && (d == dim - 1),
                                                               in, out));
              } else {
                CeedCallBackend(CeedTensorContractApply(contract, pre, P, post, Q, t_matrix, t_mode, add && (d == dim - 1), in, out));
              }
              pre /= P;
              post *= Q;
            }
          }
        }
      } break;
      // Retrieve interpolation weights
      case CEED_EVAL_WEIGHT: {
        CeedInt           Q = Q_1d;
        const CeedScalar *q_weight_1d;

        CeedCheck(t_mode == CEED_NOTRANSPOSE, ceed, CEED_ERROR_BACKEND, "CEED_EVAL_WEIGHT incompatible with CEED_TRANSPOSE");
        CeedCallBackend(CeedBasisGetQWeights(basis, &q_weight_1d));
        for (CeedInt d = 0; d < dim; d++) {
          CeedInt pre = CeedIntPow(Q, dim - d - 1), post = CeedIntPow(Q, d);

          for (CeedInt i = 0; i < pre; i++) {
            for (CeedInt j = 0; j < Q; j++) {
              for (CeedInt k = 0; k < post; k++) {
                const CeedScalar w = q_weight_1d[j] * (d == 0 ? 1 : v[((i * Q + j) * post + k) * num_elem]);

                CeedPragmaSIMD for (CeedInt e = 0; e < num_elem; e++) v[((i * Q + j) * post + k) * num_elem + e] = w;
              }
            }
          }
        }
      } break;
      // LCOV_EXCL_START
      case CEED_EVAL_DIV:
      case CEED_EVAL_CURL:
        return CeedError(ceed, CEED_ERROR_BACKEND, "%s not supported", CeedEvalModes[eval_mode]);
      case CEED_EVAL_NONE:
        return CeedError(ceed, CEED_ERROR_BACKEND, "CEED_EVAL_NONE does not make sense in this context");
        // LCOV_EXCL_STOP
    }
    if (eval_mode != CEED_EVAL_WEIGHT) {
      CeedCallBackend(CeedVectorRestoreArray(scratch_vec_1, &scratch_arr_1));
      CeedCallBackend(CeedVectorRestoreArray(scratch_vec_2, &scratch_arr_2));
      CeedCallBackend(CeedRestoreWorkVector(ceed, &scratch_vec_1));
      CeedCallBackend(CeedRestoreWorkVector(ceed, &scratch_vec_2));
    }
  } else {
    // Non-tensor basis
    CeedInt P = num_nodes, Q = num_qpts;

    switch (eval_mode) {
      // Interpolate to/from quadrature points
      case CEED_EVAL_INTERP: {
        const CeedScalar *interp;

        CeedCallBackend(CeedBasisGetInterp(basis, &interp));
        CeedCallBackend(CeedTensorContractStridedApply(contract, num_comp, P, num_elem, q_comp, Q, interp, t_mode, add, u, v));
      } break;
      // Evaluate the gradient to/from quadrature points
      case CEED_EVAL_GRAD: {
        const CeedScalar *grad;

        CeedCallBackend(CeedBasisGetGrad(basis, &grad));
        CeedCallBackend(CeedTensorContractStridedApply(contract, num_comp, P, num_elem, q_comp, Q, grad, t_mode, add, u, v));
      } break;
      // Evaluate the divergence to/from the quadrature points
      case CEED_EVAL_DIV: {
        const CeedScalar *div;

        CeedCallBackend(CeedBasisGetDiv(basis, &div));
        CeedCallBackend(CeedTensorContractStridedApply(contract, num_comp, P, num_elem, q_comp, Q, div, t_mode, add, u, v));
      } break;
      // Evaluate the curl to/from the quadrature points
      case CEED_EVAL_CURL: {
        const CeedScalar *curl;

        CeedCallBackend(CeedBasisGetCurl(basis, &curl));
        CeedCallBackend(CeedTensorContractStridedApply(contract, num_comp, P, num_elem, q_comp, Q, curl, t_mode, add, u, v));
      } break;
      // Retrieve interpolation weights
      case CEED_EVAL_WEIGHT: {
        const CeedScalar *q_weight;

        CeedCheck(t_mode == CEED_NOTRANSPOSE, ceed, CEED_ERROR_BACKEND, "CEED_EVAL_WEIGHT incompatible with CEED_TRANSPOSE");
        CeedCallBackend(CeedBasisGetQWeights(basis, &q_weight));
        for (CeedInt i = 0; i < num_qpts; i++) {
          for (CeedInt e = 0; e < num_elem; e++) v[i * num_elem + e] = q_weight[i];
        }
      } break;
      // LCOV_EXCL_START
      case CEED_EVAL_NONE:
        return CeedError(ceed, CEED_ERROR_BACKEND, "CEED_EVAL_NONE does not make sense in this context");
        // LCOV_EXCL_STOP
    }
  }
  if (U != CEED_VECTOR_NONE) {
    CeedCallBackend(CeedVectorRestoreArrayRead(U, &u));
  }
  CeedCallBackend(CeedVectorRestoreArray(V, &v));
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

static int CeedBasisApply_Ref(CeedBasis basis, CeedInt num_elem, CeedTransposeMode t_mode, CeedEvalMode eval_mode, CeedVector U, CeedVector V) {
  CeedCallBackend(CeedBasisApplyCore_Ref(basis, false, num_elem, t_mode, eval_mode, U, V));
  return CEED_ERROR_SUCCESS;
}

static int CeedBasisApplyAdd_Ref(CeedBasis basis, CeedInt num_elem, CeedTransposeMode t_mode, CeedEvalMode eval_mode, CeedVector U, CeedVector V) {
  CeedCallBackend(CeedBasisApplyCore_Ref(basis, true, num_elem, t_mode, eval_mode, U, V));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis Create Tensor
//------------------------------------------------------------------------------
int CeedBasisCreateTensorH1_Ref(CeedInt dim, CeedInt P_1d, CeedInt Q_1d, const CeedScalar *interp_1d, const CeedScalar *grad_1d,
                                const CeedScalar *q_ref_1d, const CeedScalar *q_weight_1d, CeedBasis basis) {
  Ceed               ceed, ceed_parent;
  CeedTensorContract contract;

  CeedCallBackend(CeedBasisGetCeed(basis, &ceed));
  CeedCallBackend(CeedGetParent(ceed, &ceed_parent));

  CeedCallBackend(CeedTensorContractCreate(ceed_parent, &contract));
  CeedCallBackend(CeedBasisSetTensorContract(basis, contract));
  CeedCallBackend(CeedTensorContractDestroy(&contract));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "Apply", CeedBasisApply_Ref));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "ApplyAdd", CeedBasisApplyAdd_Ref));

  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedDestroy(&ceed_parent));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis Create Non-Tensor H^1
//------------------------------------------------------------------------------
int CeedBasisCreateH1_Ref(CeedElemTopology topo, CeedInt dim, CeedInt num_nodes, CeedInt num_qpts, const CeedScalar *interp, const CeedScalar *grad,
                          const CeedScalar *q_ref, const CeedScalar *q_weight, CeedBasis basis) {
  Ceed               ceed, ceed_parent;
  CeedTensorContract contract;

  CeedCallBackend(CeedBasisGetCeed(basis, &ceed));
  CeedCallBackend(CeedGetParent(ceed, &ceed_parent));

  CeedCallBackend(CeedTensorContractCreate(ceed_parent, &contract));
  CeedCallBackend(CeedBasisSetTensorContract(basis, contract));
  CeedCallBackend(CeedTensorContractDestroy(&contract));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "Apply", CeedBasisApply_Ref));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "ApplyAdd", CeedBasisApplyAdd_Ref));
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedDestroy(&ceed_parent));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis Create Non-Tensor H(div)
//------------------------------------------------------------------------------
int CeedBasisCreateHdiv_Ref(CeedElemTopology topo, CeedInt dim, CeedInt num_nodes, CeedInt num_qpts, const CeedScalar *interp, const CeedScalar *div,
                            const CeedScalar *q_ref, const CeedScalar *q_weight, CeedBasis basis) {
  Ceed               ceed, ceed_parent;
  CeedTensorContract contract;

  CeedCallBackend(CeedBasisGetCeed(basis, &ceed));
  CeedCallBackend(CeedGetParent(ceed, &ceed_parent));

  CeedCallBackend(CeedTensorContractCreate(ceed_parent, &contract));
  CeedCallBackend(CeedBasisSetTensorContract(basis, contract));
  CeedCallBackend(CeedTensorContractDestroy(&contract));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "Apply", CeedBasisApply_Ref));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "ApplyAdd", CeedBasisApplyAdd_Ref));
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedDestroy(&ceed_parent));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Basis Create Non-Tensor H(curl)
//------------------------------------------------------------------------------
int CeedBasisCreateHcurl_Ref(CeedElemTopology topo, CeedInt dim, CeedInt num_nodes, CeedInt num_qpts, const CeedScalar *interp,
                             const CeedScalar *curl, const CeedScalar *q_ref, const CeedScalar *q_weight, CeedBasis basis) {
  Ceed               ceed, ceed_parent;
  CeedTensorContract contract;

  CeedCallBackend(CeedBasisGetCeed(basis, &ceed));
  CeedCallBackend(CeedGetParent(ceed, &ceed_parent));

  CeedCallBackend(CeedTensorContractCreate(ceed_parent, &contract));
  CeedCallBackend(CeedBasisSetTensorContract(basis, contract));
  CeedCallBackend(CeedTensorContractDestroy(&contract));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "Apply", CeedBasisApply_Ref));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Basis", basis, "ApplyAdd", CeedBasisApplyAdd_Ref));
  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedDestroy(&ceed_parent));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
