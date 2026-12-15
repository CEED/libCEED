// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <ceed/types.h>

// LCOV_EXCL_START
CEED_QFUNCTION(mass_diff)(void *ctx, const CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  // in[0] is gradient u, shape [2, 2, Q]
  // in[1] is u, shape [2, Q]
  // in[2] is quadrature data, size (4*Q)
  const CeedScalar *du = in[0], *u = in[1], *qd = in[2];

  // out[0] is output to multiply against gradient v, shape [2, 2, Q]
  // out[1] is output to multiply against v, shape [2, Q]
  CeedScalar *dv = out[0];
  CeedScalar *v  = out[1];

  // Quadrature point loop
  for (CeedInt i = 0; i < Q; i++) {
    for (CeedInt c = 0; c < 2; c++) {
      const CeedScalar du0 = du[i + Q * (2 * c + 0)];
      const CeedScalar du1 = du[i + Q * (2 * c + 1)];

      dv[i + Q * (2 * c + 0)] = qd[i + Q * 1] * du0 + qd[i + Q * 3] * du1;
      dv[i + Q * (2 * c + 1)] = qd[i + Q * 3] * du0 + qd[i + Q * 2] * du1;
      v[i + Q * c]            = qd[i + Q * 0] * u[i + Q * c];
    }
  }
  return CEED_ERROR_SUCCESS;
}
// LCOV_EXCL_STOP
