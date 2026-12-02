// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <ceed-impl.h>
#include <ceed.h>
#include <ceed/backend.h>
#include <stddef.h>

/// @file
/// Implementation of CeedTensorContract interfaces

/// ----------------------------------------------------------------------------
/// CeedTensorContract Library Internal Functions
/// ----------------------------------------------------------------------------
/// @addtogroup CeedTensorContractDeveloper
/// @{

/**
  @brief Destroy a `CeedTensorContract` passed as a `CeedObject`

  @param[in,out] contract Address of `CeedTensorContract` to destroy

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
static int CeedTensorContractDestroy_Object(CeedObject *contract) {
  CeedCall(CeedTensorContractDestroy((CeedTensorContract *)contract));
  return CEED_ERROR_SUCCESS;
}

/// @}

/// ----------------------------------------------------------------------------
/// CeedTensorContract Backend API
/// ----------------------------------------------------------------------------
/// @addtogroup CeedBasisBackend
/// @{

/**
  @brief Create a `CeedTensorContract` object for a `CeedBasis`

  @param[in]  ceed     `Ceed` object used to create the `CeedTensorContract`
  @param[out] contract Address of the variable where the newly created `CeedTensorContract` will be stored.

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractCreate(Ceed ceed, CeedTensorContract *contract) {
  if (!ceed->TensorContractCreate) {
    Ceed delegate;

    CeedCall(CeedGetObjectDelegate(ceed, &delegate, "TensorContract"));
    CeedCheck(delegate, ceed, CEED_ERROR_UNSUPPORTED, "Backend does not implement CeedTensorContractCreate");
    CeedCall(CeedTensorContractCreate(delegate, contract));
    CeedCall(CeedDestroy(&delegate));
    return CEED_ERROR_SUCCESS;
  }

  CeedCall(CeedCalloc(1, contract));
  CeedCall(CeedObjectCreate(ceed, NULL, CeedTensorContractDestroy_Object, &(*contract)->obj));
  CeedCall(ceed->TensorContractCreate(*contract));
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Apply tensor contraction

  Contracts on the middle index
  NOTRANSPOSE: `v_ajc = t_jb u_abc`
  TRANSPOSE:   `v_ajc = t_bj u_abc`
  If `add != 0`, `=` is replaced by `+=`

  @param[in]  contract `CeedTensorContract` to use
  @param[in]  A        First index of `u`, `v`
  @param[in]  B        Middle index of `u`, one index of `t`
  @param[in]  C        Last index of `u`, `v`
  @param[in]  J        Middle index of `v`, one index of `t`
  @param[in]  t        Tensor array to contract against
  @param[in]  t_mode   Transpose mode for `t`, @ref CEED_NOTRANSPOSE for `t_jb` @ref CEED_TRANSPOSE for `t_bj`
  @param[in]  add      Add mode
  @param[in]  u        Input array
  @param[out] v        Output array

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractApply(CeedTensorContract contract, CeedInt A, CeedInt B, CeedInt C, CeedInt J, const CeedScalar *restrict t,
                            CeedTransposeMode t_mode, const CeedInt add, const CeedScalar *restrict u, CeedScalar *restrict v) {
  CeedCall(contract->Apply(contract, A, B, C, J, t, t_mode, add, u, v));
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Apply tensor contraction using even-odd (centro-symmetry) decomposition.

  Exploits the centro-symmetry of the 1D basis matrix to halve the contraction work.
  The input is folded into even/odd components, two half-size contractions are performed,
  and the output is unfolded by recombining the results.

  @param[in]  contract      `CeedTensorContract` to use
  @param[in]  A             First index of `u`, `v`
  @param[in]  B             Middle index of `u`, one index of `t`
  @param[in]  C             Last index of `u`, `v`
  @param[in]  J             Middle index of `v`, one index of `t`
  @param[in]  t_even        Even half-matrix
  @param[in]  t_odd         Odd half-matrix
  @param[in]  symmetry_type Centro-symmetry type (must be SYMMETRIC or ANTISYMMETRIC)
  @param[in]  t_mode        Transpose mode for `t`
  @param[in]  add           Add mode
  @param[in]  u             Input array
  @param[out] v             Output array

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractApplyEvenOdd(CeedTensorContract contract, CeedInt A, CeedInt B, CeedInt C, CeedInt J, const CeedScalar *restrict t_even,
                                   const CeedScalar *restrict t_odd, CeedSymmetryType symmetry_type, CeedTransposeMode t_mode, const CeedInt add,
                                   const CeedScalar *restrict u, CeedScalar *restrict v) {
  const CeedInt B_half = (B + 1) / 2;
  const CeedInt J_half = (J + 1) / 2;
  CeedVector    scratch_vec;
  CeedScalar   *scratch_arr;

  CeedCheck(symmetry_type == CEED_SYMMETRY_SYMMETRIC || symmetry_type == CEED_SYMMETRY_ANTISYMMETRIC, CeedTensorContractReturnCeed(contract),
            CEED_ERROR_MINOR, "Invalid symmetry type for even-odd application of TensorContraction");

  CeedCall(CeedGetWorkVector(CeedTensorContractReturnCeed(contract), A * B_half * C * 2 + A * J_half * C * 2, &scratch_vec));
  CeedCall(CeedVectorGetArrayWrite(scratch_vec, CEED_MEM_HOST, &scratch_arr));
  CeedScalar *u_even = scratch_arr, *u_odd = &scratch_arr[A * B_half * C];
  CeedScalar *w_even = &scratch_arr[A * B_half * C * 2], *w_odd = &scratch_arr[A * B_half * C * 2 + A * J_half * C];

  for (CeedInt a = 0; a < A; a++) {
    for (CeedInt b = 0; b < B / 2; b++) {
      const CeedInt index_lower  = (a * B + b) * C;
      const CeedInt index_upper  = (a * B + (B - 1 - b)) * C;
      const CeedInt index_folded = (a * B_half + b) * C;

      CeedPragmaSIMD for (CeedInt c = 0; c < C; c++) {
        u_even[index_folded + c] = u[index_lower + c] + u[index_upper + c];
        u_odd[index_folded + c]  = u[index_lower + c] - u[index_upper + c];
      }
    }
  }
  // Middle column, if B is odd
  if (B % 2) {
    for (CeedInt a = 0; a < A; a++) {
      const CeedInt index_middle_in  = (a * B + B / 2) * C;
      const CeedInt index_middle_out = (a * B_half + B / 2) * C;

      CeedPragmaSIMD for (CeedInt c = 0; c < C; c++) {
        u_even[index_middle_out + c] = u[index_middle_in + c];
        u_odd[index_middle_out + c]  = (CeedScalar)0.0;
      }
    }
  }

  // For antisymmetric matrices in TRANSPOSE mode, the column-folded half-matrices must be
  // swapped: t_odd pairs with u_even and t_even pairs with u_odd, and the symmetric unfold is used.
  const bool is_antisymetric_transpose = (symmetry_type == CEED_SYMMETRY_ANTISYMMETRIC && t_mode == CEED_TRANSPOSE);

  if (is_antisymetric_transpose) {
    CeedCall(CeedTensorContractApply(contract, A, B_half, C, J_half, t_odd, t_mode, false, u_even, w_even));
    CeedCall(CeedTensorContractApply(contract, A, B_half, C, J_half, t_even, t_mode, false, u_odd, w_odd));
  } else {
    CeedCall(CeedTensorContractApply(contract, A, B_half, C, J_half, t_even, t_mode, false, u_even, w_even));
    CeedCall(CeedTensorContractApply(contract, A, B_half, C, J_half, t_odd, t_mode, false, u_odd, w_odd));
  }

  // Clear output buffers if overwriting
  if (!add) {
    CeedPragmaSIMD for (CeedInt q = 0; q < A * J * C; q++) v[q] = (CeedScalar)0.0;
  }

  const bool is_antisymetric_unfold = (symmetry_type == CEED_SYMMETRY_ANTISYMMETRIC);

  for (CeedInt a = 0; a < A; a++) {
    for (CeedInt j = 0; j < J / 2; j++) {
      const CeedInt index_half  = (a * J_half + j) * C;
      const CeedInt index_lower = (a * J + j) * C;
      const CeedInt index_upper = (a * J + (J - 1 - j)) * C;

      CeedPragmaSIMD for (CeedInt c = 0; c < C; c++) {
        CeedScalar w_sum  = w_even[index_half + c] + w_odd[index_half + c];
        CeedScalar w_diff = w_even[index_half + c] - w_odd[index_half + c];

        v[index_lower + c] += w_sum;
        v[index_upper + c] += w_diff * (is_antisymetric_unfold ? -1.0 : 1.0);
      }
    }
    // Middle column, if J is odd
    if (J % 2) {
      const CeedInt index_half   = (a * J_half + J / 2) * C;
      const CeedInt index_middle = (a * J + J / 2) * C;

      CeedPragmaSIMD for (CeedInt c = 0; c < C; c++) {
        CeedScalar w_mid = w_even[index_half + c] + w_odd[index_half + c];

        v[index_middle + c] += w_mid;
      }
    }
  }
  CeedCall(CeedVectorRestoreArray(scratch_vec, &scratch_arr));
  CeedCall(CeedRestoreWorkVector(CeedTensorContractReturnCeed(contract), &scratch_vec));
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Apply tensor contraction

  Contracts on the middle index
  NOTRANSPOSE: `v_dajc = t_djb u_abc`
  TRANSPOSE:   `v_ajc  = t_dbj u_dabc`
  If `add != 0`, `=` is replaced by `+=`

  @param[in]  contract `CeedTensorContract` to use
  @param[in]  A        First index of `u`, second index of `v`
  @param[in]  B        Middle index of `u`, one of last two indices of `t`
  @param[in]  C        Last index of `u`, `v`
  @param[in]  D        First index of `v`, first index of `t`
  @param[in]  J        Third index of `v`, one of last two indices of `t`
  @param[in]  t        Tensor array to contract against
  @param[in]  t_mode   Transpose mode for `t`, @ref CEED_NOTRANSPOSE for `t_djb` @ref CEED_TRANSPOSE for `t_dbj`
  @param[in]  add      Add mode
  @param[in]  u        Input array
  @param[out] v        Output array

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractStridedApply(CeedTensorContract contract, CeedInt A, CeedInt B, CeedInt C, CeedInt D, CeedInt J, const CeedScalar *restrict t,
                                   CeedTransposeMode t_mode, const CeedInt add, const CeedScalar *restrict u, CeedScalar *restrict v) {
  if (t_mode == CEED_TRANSPOSE) {
    for (CeedInt d = 0; d < D; d++) {
      CeedCall(contract->Apply(contract, A, J, C, B, t + d * B * J, t_mode, add, u + d * A * J * C, v));
    }
  } else {
    for (CeedInt d = 0; d < D; d++) {
      CeedCall(contract->Apply(contract, A, B, C, J, t + d * B * J, t_mode, add, u, v + d * A * J * C));
    }
  }
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Get the `Ceed` associated with a `CeedTensorContract`

  @param[in]  contract `CeedTensorContract`
  @param[out] ceed     Variable to store `Ceed`

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractGetCeed(CeedTensorContract contract, Ceed *ceed) {
  CeedCall(CeedObjectGetCeed((CeedObject)contract, ceed));
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Return the `Ceed` associated with a `CeedTensorContract`

  @param[in]  contract `CeedTensorContract`

  @return `Ceed` associated with `contract`

  @ref Backend
**/
Ceed CeedTensorContractReturnCeed(CeedTensorContract contract) { return CeedObjectReturnCeed((CeedObject)contract); }

/**
  @brief Get backend data of a `CeedTensorContract`

  @param[in]  contract `CeedTensorContract`
  @param[out] data     Variable to store data

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractGetData(CeedTensorContract contract, void *data) {
  *(void **)data = contract->data;
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Set backend data of a `CeedTensorContract`

  @param[in,out] contract `CeedTensorContract`
  @param[in]     data     Data to set

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractSetData(CeedTensorContract contract, void *data) {
  contract->data = data;
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Increment the reference counter for a `CeedTensorContract`

  @param[in,out] contract `CeedTensorContract` to increment the reference counter

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractReference(CeedTensorContract contract) {
  CeedCall(CeedObjectReference((CeedObject)contract));
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Copy the pointer to a `CeedTensorContract`.

  Both pointers should be destroyed with @ref CeedTensorContractDestroy().

  Note: If the value of `*tensor_copy` passed to this function is non-`NULL`, then it is assumed that `*tensor_copy` is a pointer to a `CeedTensorContract`.
        This `CeedTensorContract` will be destroyed if `*tensor_copy` is the only reference to this `CeedTensorContract`.

  @param[in]     tensor      `CeedTensorContract` to copy reference to
  @param[in,out] tensor_copy Variable to store copied reference

  @return An error code: 0 - success, otherwise - failure

  @ref User
**/
int CeedTensorContractReferenceCopy(CeedTensorContract tensor, CeedTensorContract *tensor_copy) {
  CeedCall(CeedTensorContractReference(tensor));
  CeedCall(CeedTensorContractDestroy(tensor_copy));
  *tensor_copy = tensor;
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Destroy a `CeedTensorContract`

  @param[in,out] contract `CeedTensorContract` to destroy

  @return An error code: 0 - success, otherwise - failure

  @ref Backend
**/
int CeedTensorContractDestroy(CeedTensorContract *contract) {
  if (!*contract || CeedObjectDereference((CeedObject)*contract) > 0) {
    *contract = NULL;
    return CEED_ERROR_SUCCESS;
  }
  if ((*contract)->Destroy) {
    CeedCall((*contract)->Destroy(*contract));
  }
  CeedCall(CeedObjectDestroy_Private(&(*contract)->obj));
  CeedCall(CeedFree(contract));
  return CEED_ERROR_SUCCESS;
}

/// @}
