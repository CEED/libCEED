// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include "ceed-kokkos.hpp"

//------------------------------------------------------------------------------
// Get the execution instance kernels run on: on CUDA, the instance on the null stream (same stream as cuda-ref),
// otherwise the default instance
//------------------------------------------------------------------------------
static int CeedVectorGetExec_Kokkos(CeedVector vec, Kokkos::DefaultExecutionSpace *exec) {
#ifdef KOKKOS_ENABLE_CUDA
  Ceed         ceed;
  Ceed_Kokkos *data;

  CeedCallBackend(CeedVectorGetCeed(vec, &ceed));
  CeedCallBackend(CeedGetData(ceed, &data));
  *exec = *data->exec;
  CeedCallBackend(CeedDestroy(&ceed));
#else
  (void)vec;
  *exec = Kokkos::DefaultExecutionSpace();
#endif
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Has Valid Array
//------------------------------------------------------------------------------
static int CeedVectorHasValidArray_Kokkos(CeedVector vec, bool *has_valid_array) {
  CeedVector_Kokkos *impl;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  *has_valid_array = impl->valid;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Vector Destroy
//------------------------------------------------------------------------------
static int CeedVectorDestroy_Kokkos(CeedVector vec) {
  CeedVector_Kokkos *impl;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  delete impl->dv;
  CeedCallBackend(CeedFree(&impl));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Drop a borrowed array on one side: if that side is a user's array (from an earlier USE_POINTER), replace it with
// our own memory. The other side is kept as it is (same as cuda-ref, where each side has its own pointers).
// That side's old data is lost, so callers only use this when that side is overwritten or handed back to the user.
//------------------------------------------------------------------------------
static int CeedVectorDropBorrowed_Kokkos(CeedVector_Kokkos *impl, CeedSize length, CeedMemType mem_type) {
  switch (mem_type) {
    case CEED_MEM_HOST: {
      if (!impl->h_array_borrowed) return CEED_ERROR_SUCCESS;
      CeedDualView_Kokkos::t_dev  d = impl->dv->view_device();                                           // keep the device side
      CeedDualView_Kokkos::t_host h = CeedDualView_Kokkos::t_host("CeedVector_Kokkos", (size_t)length);  // our own host memory

      delete impl->dv;
      impl->dv               = new CeedDualView_Kokkos(d, h);  // fresh flags, both 0
      impl->h_array_borrowed = NULL;
      break;
    }
    case CEED_MEM_DEVICE: {
      if (!impl->d_array_borrowed) return CEED_ERROR_SUCCESS;
      CeedDualView_Kokkos::t_dev  d = CeedDualView_Kokkos::t_dev("CeedVector_Kokkos", (size_t)length);  // our own device memory
      CeedDualView_Kokkos::t_host h = impl->dv->view_host();                                            // keep the host side

      delete impl->dv;
      impl->dv               = new CeedDualView_Kokkos(d, h);  // fresh flags, both 0
      impl->d_array_borrowed = NULL;
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Vector Set Array (here is some data, and put it in the vector)
//------------------------------------------------------------------------------
static int CeedVectorSetArray_Kokkos(CeedVector vec, CeedMemType mem_type, CeedCopyMode copy_mode, CeedScalar *array) {
  CeedVector_Kokkos *impl;
  CeedSize           length;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));

  // Borrowed arrays: only the side being set can change. COPY_VALUES copies into that side, even if it is a user's
  // borrowed array (same as cuda-ref); OWN_POINTER and USE_POINTER replace that side. The other side is always kept.
  switch (mem_type) {
    case CEED_MEM_HOST: {
      if (copy_mode == CEED_COPY_VALUES ||
          copy_mode == CEED_OWN_POINTER) {  // copy into DualView for the 2 modes, but one extra step for CEED_OWN_POINTER
        // OWN_POINTER: copy into our own memory, not into an older borrowed array
        if (copy_mode == CEED_OWN_POINTER) CeedCallBackend(CeedVectorDropBorrowed_Kokkos(impl, length, CEED_MEM_HOST));
        // new data replaces everything, therefore neither side (host or device) is newer anymore
        impl->dv->clear_sync_state();
        if (array) {
          CeedDualView_Kokkos::t_host_um user_view(array, (size_t)length);  // wrapping the given array into unmanaged host view
          Kokkos::deep_copy(impl->dv->view_host(), user_view);              // copying user_view into host part of the impl DualView
        }
        if (copy_mode == CEED_OWN_POINTER) CeedCallBackend(CeedFree(&array));  // extra step for CEED_OWN_POINTER

      } else {  // CEED_USE_POINTER
        if (!array) {
          // nothing to borrow: stop using any old borrowed host array, but there is no valid data (same as cuda-ref)
          CeedCallBackend(CeedVectorDropBorrowed_Kokkos(impl, length, CEED_MEM_HOST));
          impl->dv->clear_sync_state();
          impl->valid = false;
          return CEED_ERROR_SUCCESS;
        }
        CeedDualView_Kokkos::t_dev     d = impl->dv->view_device();  // keep the device side (a handle, nothing is copied)
        CeedDualView_Kokkos::t_host_um h(array, (size_t)length);     // the user's array becomes the host side, never freed by Kokkos

        delete impl->dv;
        impl->dv               = new CeedDualView_Kokkos(d, h);  // fresh flags, both 0
        impl->h_array_borrowed = array;
      }
      impl->dv->modify_host();  // host now has the newest data
      break;
    }
    case CEED_MEM_DEVICE: {
      if (copy_mode == CEED_COPY_VALUES || copy_mode == CEED_OWN_POINTER) {
        // OWN_POINTER: copy into our own memory, not into an older borrowed array
        if (copy_mode == CEED_OWN_POINTER) CeedCallBackend(CeedVectorDropBorrowed_Kokkos(impl, length, CEED_MEM_DEVICE));
        impl->dv->clear_sync_state();
        if (array) {
          CeedDualView_Kokkos::t_dev_um user_view(array, (size_t)length);  // wrapping the given array into unmanaged device view
          Kokkos::deep_copy(impl->dv->view_device(), user_view);           // copying user_view into device part of the impl DualView
        }
        if (copy_mode == CEED_OWN_POINTER) {  // extra step for CEED_OWN_POINTER
#ifdef KOKKOS_ENABLE_CUDA
          CeedCheck(cudaFree(array) == cudaSuccess, CeedVectorReturnCeed(vec), CEED_ERROR_BACKEND, "cudaFree failed");
#else
          // TODO: hipFree when HIP is added
          CeedCallBackend(CeedFree(&array));  // host-only build: "device" memory is host memory
#endif
        }
      } else {  // CEED_USE_POINTER
        if (!array) {
          // nothing to borrow: stop using any old borrowed device array, but there is no valid data (same as cuda-ref)
          CeedCallBackend(CeedVectorDropBorrowed_Kokkos(impl, length, CEED_MEM_DEVICE));
          impl->dv->clear_sync_state();
          impl->valid = false;
          return CEED_ERROR_SUCCESS;
        }
        CeedDualView_Kokkos::t_host   h = impl->dv->view_host();  // keep the host side
        CeedDualView_Kokkos::t_dev_um d(array, (size_t)length);   // the user's array becomes the device side

        delete impl->dv;
        impl->dv               = new CeedDualView_Kokkos(d, h);
        impl->d_array_borrowed = array;
      }
      impl->dv->modify_device();  // device now has the newest data
      break;
    }
  }
  impl->valid = true;  // was false by default
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Shared helper: sync the requested vector to the latest data(if not already) and hand out its pointer to the data
//------------------------------------------------------------------------------
static int CeedVectorGetArrayCore_Kokkos(CeedVector vec, CeedMemType mem_type, CeedScalar **array) {
  CeedVector_Kokkos *impl;
  CeedCallBackend(CeedVectorGetData(vec, &impl));

  switch (mem_type) {
    case CEED_MEM_HOST: {
      impl->dv->sync_host();
      *array = impl->dv->view_host().data();
      break;
    }
    case CEED_MEM_DEVICE: {
      impl->dv->sync_device();
      *array = impl->dv->view_device().data();
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Get Array- Read only
//------------------------------------------------------------------------------
static int CeedVectorGetArrayRead_Kokkos(CeedVector vec, CeedMemType mem_type, const CeedScalar **array) {
  CeedCallBackend(CeedVectorGetArrayCore_Kokkos(vec, mem_type, (CeedScalar **)array));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Get Array- Read and write
//------------------------------------------------------------------------------
static int CeedVectorGetArray_Kokkos(CeedVector vec, CeedMemType mem_type, CeedScalar **array) {
  CeedVector_Kokkos *impl;
  CeedCallBackend(CeedVectorGetArrayCore_Kokkos(vec, mem_type, array));
  CeedCallBackend(CeedVectorGetData(vec, &impl));

  switch (mem_type) {
    case CEED_MEM_HOST: {
      impl->dv->modify_host();
      break;
    }
    case CEED_MEM_DEVICE: {
      impl->dv->modify_device();
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Get Array- overwrite regardless of previous state
//------------------------------------------------------------------------------
static int CeedVectorGetArrayWrite_Kokkos(CeedVector vec, CeedMemType mem_type, CeedScalar **array) {
  CeedVector_Kokkos *impl;
  CeedCallBackend(CeedVectorGetData(vec, &impl));
  impl->dv->clear_sync_state();
  switch (mem_type) {
    case CEED_MEM_HOST: {
      impl->dv->modify_host();
      *array = impl->dv->view_host().data();
      break;
    }
    case CEED_MEM_DEVICE: {
      impl->dv->modify_device();
      *array = impl->dv->view_device().data();
      break;
    }
  }
  impl->valid = true;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Sync Array
//------------------------------------------------------------------------------
static int CeedVectorSyncArray_Kokkos(CeedVector vec, CeedMemType mem_type) {
  CeedVector_Kokkos *impl;
  CeedCallBackend(CeedVectorGetData(vec, &impl));
  switch (mem_type) {
    case CEED_MEM_HOST: {
      impl->dv->sync_host();
      break;
    }
    case CEED_MEM_DEVICE: {
      impl->dv->sync_device();
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Has Borrowed Array of Type
//------------------------------------------------------------------------------
static int CeedVectorHasBorrowedArrayOfType_Kokkos(CeedVector vec, CeedMemType mem_type, bool *has_borrowed_array_of_type) {
  CeedVector_Kokkos *impl;
  CeedCallBackend(CeedVectorGetData(vec, &impl));
  switch (mem_type) {
    case CEED_MEM_HOST: {
      *has_borrowed_array_of_type = (impl->h_array_borrowed != NULL);
      break;
    }
    case CEED_MEM_DEVICE: {
      *has_borrowed_array_of_type = (impl->d_array_borrowed != NULL);
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Take Array
//------------------------------------------------------------------------------
static int CeedVectorTakeArray_Kokkos(CeedVector vec, CeedMemType mem_type, CeedScalar **array) {
  CeedVector_Kokkos *impl;
  CeedSize           length;
  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));

  switch (mem_type) {
    case CEED_MEM_HOST: {
      impl->dv->sync_host();
      *array = impl->h_array_borrowed;
      break;
    }
    case CEED_MEM_DEVICE: {
      impl->dv->sync_device();
      *array = impl->d_array_borrowed;
      break;
    }
  }

  CeedCallBackend(CeedVectorDropBorrowed_Kokkos(impl, length, mem_type));  // only the side handed back to the user
  impl->valid = false;
  return CEED_ERROR_SUCCESS;
}

// Kokkos Kernels
//------------------------------------------------------------------------------
// Set Value: x[i] = val
//------------------------------------------------------------------------------
static int CeedVectorSetValue_Kokkos(CeedVector vec, CeedScalar val) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  impl->dv->clear_sync_state();  // since we are about to overwrite every entry, regardless of the old data
  auto d = impl->dv->view_device();
  Kokkos::parallel_for("CeedVectorSetValue_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i) { d(i) = val; });
  impl->dv->modify_device();
  impl->valid = true;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Scale: x[i] = alpha * x[i]
//------------------------------------------------------------------------------
static int CeedVectorScale_Kokkos(CeedVector vec, CeedScalar alpha) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  impl->dv->sync_device();  // we read the old values, so the device side must be current
  auto d = impl->dv->view_device();
  Kokkos::parallel_for("CeedVectorScale_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i) { d(i) *= alpha; });
  impl->dv->modify_device();
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Reciprocal: x[i] = 1 / x[i], skipping entries that are (nearly) zero
//------------------------------------------------------------------------------
static int CeedVectorReciprocal_Kokkos(CeedVector vec) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  impl->dv->sync_device();  // we read the old values, so the device side must be current
  auto d = impl->dv->view_device();
  Kokkos::parallel_for(
      "CeedVectorReciprocal_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i) {
        if (Kokkos::fabs(d(i)) > CEED_EPSILON) d(i) = 1. / d(i);
      });
  impl->dv->modify_device();
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Filter: x[i] = 0 if |x[i]| <= threshold
//------------------------------------------------------------------------------
static int CeedVectorFilter_Kokkos(CeedVector vec, CeedScalar threshold) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  impl->dv->sync_device();  // we read the old values, so the device side must be current
  auto d = impl->dv->view_device();
  Kokkos::parallel_for(
      "CeedVectorFilter_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i) {
        if (Kokkos::fabs(d(i)) <= threshold) d(i) = 0.0;
      });
  impl->dv->modify_device();
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// AXPY
//------------------------------------------------------------------------------
static int CeedVectorAXPY_Kokkos(CeedVector y, CeedScalar alpha, CeedVector x) {
  CeedVector_Kokkos            *y_impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(y, &y_impl));
  CeedCallBackend(CeedVectorGetLength(y, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(y, &exec));

  const CeedScalar *x_array;
  CeedCallBackend(CeedVectorGetArrayRead(x, CEED_MEM_DEVICE, &x_array));  // read x through the interface and lock read

  y_impl->dv->sync_device();  // we read the old values, so the device side must be current
  auto d_y = y_impl->dv->view_device();
  Kokkos::parallel_for(
      "CeedVectorAXPY_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i) { d_y(i) += alpha * x_array[i]; });
  y_impl->dv->modify_device();
  CeedCallBackend(CeedVectorRestoreArrayRead(x, &x_array));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// AXPBY
//------------------------------------------------------------------------------
static int CeedVectorAXPBY_Kokkos(CeedVector y, CeedScalar alpha, CeedScalar beta, CeedVector x) {
  CeedVector_Kokkos            *y_impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(y, &y_impl));
  CeedCallBackend(CeedVectorGetLength(y, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(y, &exec));

  const CeedScalar *x_array;
  CeedCallBackend(CeedVectorGetArrayRead(x, CEED_MEM_DEVICE, &x_array));  // read x through the interface and lock read

  y_impl->dv->sync_device();  // we read the old values, so the device side must be current
  auto d_y = y_impl->dv->view_device();
  Kokkos::parallel_for(
      "CeedVectorAXPBY_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length),
      KOKKOS_LAMBDA(const CeedSize i) { d_y(i) = alpha * x_array[i] + beta * d_y(i); });
  y_impl->dv->modify_device();
  CeedCallBackend(CeedVectorRestoreArrayRead(x, &x_array));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// PointwiseMult
//------------------------------------------------------------------------------
static int CeedVectorPointwiseMult_Kokkos(CeedVector w, CeedVector x, CeedVector y) {
  CeedVector_Kokkos            *w_impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(w, &w_impl));
  CeedCallBackend(CeedVectorGetLength(w, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(w, &exec));

  const CeedScalar *x_array;
  const CeedScalar *y_array;
  CeedCallBackend(CeedVectorGetArrayRead(x, CEED_MEM_DEVICE, &x_array));  // read x through the interface and lock read
  CeedCallBackend(CeedVectorGetArrayRead(y, CEED_MEM_DEVICE, &y_array));  // read y through the interface and lock read

  w_impl->dv->clear_sync_state();  // every value of w is overwritten
  auto d_w = w_impl->dv->view_device();
  Kokkos::parallel_for(
      "CeedVectorPointwiseMult_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length),
      KOKKOS_LAMBDA(const CeedSize i) { d_w(i) = x_array[i] * y_array[i]; });
  w_impl->dv->modify_device();
  w_impl->valid = true;  // w may have had no data before; it is fully written now
  CeedCallBackend(CeedVectorRestoreArrayRead(x, &x_array));
  CeedCallBackend(CeedVectorRestoreArrayRead(y, &y_array));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Norm
//------------------------------------------------------------------------------
static int CeedVectorNorm_Kokkos(CeedVector vec, CeedNormType type, CeedScalar *norm) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  impl->dv->sync_device();  // load the latest values on the device
  auto       d      = impl->dv->view_device();
  CeedScalar result = 0.0;
  switch (type) {
    case CEED_NORM_1: {
      Kokkos::parallel_reduce(
          "CeedVectorNorm1_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length),
          KOKKOS_LAMBDA(const CeedSize i, CeedScalar &sum) { sum += Kokkos::fabs(d(i)); }, result);

      *norm = result;
      break;
    }
    case CEED_NORM_2: {
      Kokkos::parallel_reduce(
          "CeedVectorNorm2_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length), KOKKOS_LAMBDA(const CeedSize i, CeedScalar &sum) { sum += d(i) * d(i); },
          result);

      *norm = sqrt(result);
      break;
    }
    case CEED_NORM_MAX: {
      Kokkos::parallel_reduce(
          "CeedVectorNormMax_Kokkos", CeedRangePolicy_Kokkos(exec, 0, length),
          KOKKOS_LAMBDA(const CeedSize i, CeedScalar &m) { m = Kokkos::fmax(m, Kokkos::fabs(d(i))); }, Kokkos::Max<CeedScalar>(result));

      *norm = result;
      break;
    }
  }
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// SetValueStrided
//------------------------------------------------------------------------------
static int CeedVectorSetValueStrided_Kokkos(CeedVector vec, CeedSize start, CeedSize stop, CeedSize step, CeedScalar val) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length;
  Kokkos::DefaultExecutionSpace exec;
  CeedSize                      count;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &length));
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  if (stop == -1) stop = length;
  CeedCheck(impl->valid, CeedVectorReturnCeed(vec), CEED_ERROR_BACKEND, "CeedVector must have a valid data set");
  count = (stop > start) ? (stop - start + step - 1) / step : 0;
  impl->dv->sync_device();
  auto d = impl->dv->view_device();

  Kokkos::parallel_for(
      "CeedVectorSetValueStrided_Kokkos", CeedRangePolicy_Kokkos(exec, 0, count), KOKKOS_LAMBDA(const CeedSize k) { d(start + k * step) = val; });

  impl->dv->modify_device();
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// CopyValueStrided
//------------------------------------------------------------------------------
static int CeedVectorCopyStrided_Kokkos(CeedVector vec, CeedSize start, CeedSize stop, CeedSize step, CeedVector vec_copy) {
  CeedVector_Kokkos            *impl;
  CeedSize                      length, lengthVec, lengthVecCopy;
  Kokkos::DefaultExecutionSpace exec;
  CeedSize                      count;

  CeedCallBackend(CeedVectorGetData(vec, &impl));
  CeedCallBackend(CeedVectorGetLength(vec, &lengthVec));
  CeedCallBackend(CeedVectorGetLength(vec_copy, &lengthVecCopy));
  length = std::min(lengthVec, lengthVecCopy);
  CeedCallBackend(CeedVectorGetExec_Kokkos(vec, &exec));

  if (stop == -1) stop = length;
  CeedCheck(impl->valid, CeedVectorReturnCeed(vec), CEED_ERROR_BACKEND, "CeedVector must have a valid data set");
  count = (stop > start) ? (stop - start + step - 1) / step : 0;
  impl->dv->sync_device();
  auto        d = impl->dv->view_device();
  CeedScalar *copy_array;
  CeedCallBackend(CeedVectorGetArray(vec_copy, CEED_MEM_DEVICE, &copy_array));

  Kokkos::parallel_for(
      "CeedVectorCopyValueStrided_Kokkos", CeedRangePolicy_Kokkos(exec, 0, count),
      KOKKOS_LAMBDA(const CeedSize k) { copy_array[start + k * step] = d(start + k * step); });

  CeedCallBackend(CeedVectorRestoreArray(vec_copy, &copy_array));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Vector Create
//------------------------------------------------------------------------------
int CeedVectorCreate_Kokkos(CeedSize n, CeedVector vec) {
  Ceed               ceed;
  CeedVector_Kokkos *impl;

  CeedCallBackend(CeedVectorGetCeed(vec, &ceed));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "HasValidArray", CeedVectorHasValidArray_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "Destroy", CeedVectorDestroy_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "SetArray", CeedVectorSetArray_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "GetArrayRead", CeedVectorGetArrayRead_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "GetArray", CeedVectorGetArray_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "GetArrayWrite", CeedVectorGetArrayWrite_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "SyncArray", CeedVectorSyncArray_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "HasBorrowedArrayOfType", CeedVectorHasBorrowedArrayOfType_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "TakeArray", CeedVectorTakeArray_Kokkos));

  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "SetValue", CeedVectorSetValue_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "Scale", CeedVectorScale_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "Reciprocal", CeedVectorReciprocal_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "Filter", CeedVectorFilter_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "AXPY", CeedVectorAXPY_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "AXPBY", CeedVectorAXPBY_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "PointwiseMult", CeedVectorPointwiseMult_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "Norm", CeedVectorNorm_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "SetValueStrided", CeedVectorSetValueStrided_Kokkos));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Vector", vec, "CopyStrided", CeedVectorCopyStrided_Kokkos));

  CeedCallBackend(CeedDestroy(&ceed));
  CeedCallBackend(CeedCalloc(1, &impl));
  impl->dv = new CeedDualView_Kokkos("CeedVector_Kokkos", n);  // valid = false from previous step (Calloc)
  CeedCallBackend(CeedVectorSetData(vec, impl));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
