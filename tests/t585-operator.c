/// @file
/// Test assembly of mixed H(div)-L2 operator diagonal with multiple active bases
/// \test Test assembly of mixed H(div)-L2 operator diagonal with multiple active bases
#include "t585-operator.h"

#include <ceed.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "t330-basis.h"

int main(int argc, char **argv) {
  Ceed                ceed;
  CeedElemRestriction elem_restriction_x, elem_restriction_u, elem_restriction_p;
  CeedBasis           basis_x, basis_u, basis_p;
  CeedQFunction       qf_mixed_Hdiv_L2;
  CeedOperator        op_mixed_Hdiv_L2;
  CeedVector          x, assembled, u, v;
  CeedInt             dim = 2, p = 8, q = 3, px = 2;
  CeedInt             n_x = 3, n_y = 2;
  CeedInt             row, column, offset;
  CeedInt             num_elem = n_x * n_y, num_faces = (n_x + 1) * n_y + (n_y + 1) * n_x;
  CeedInt             num_dofs_x = (n_x + 1) * (n_y + 1), num_dofs_u = num_faces * 2, num_qpts = q * q;
  CeedInt             num_dofs_p = num_elem, l_size = num_dofs_u + num_dofs_p;
  CeedInt             ind_x[num_elem * px * px], ind_u[num_elem * p], ind_p[num_elem];
  bool                orient_u[num_elem * p];
  CeedScalar          assembled_true[l_size];
  CeedScalar          q_ref[dim * num_qpts], q_weight[num_qpts];
  CeedScalar          interp[dim * p * num_qpts], div[p * num_qpts], interp_p[num_qpts], grad_p[dim * num_qpts];

  CeedInit(argv[1], &ceed);

  // Vectors
  CeedVectorCreate(ceed, dim * num_dofs_x, &x);
  {
    CeedScalar x_array[dim * num_dofs_x];

    for (CeedInt i = 0; i < n_x + 1; i++) {
      for (CeedInt j = 0; j < n_y + 1; j++) {
        x_array[i + j * (n_x + 1) + 0 * num_dofs_x] = i / (CeedScalar)n_x;
        x_array[i + j * (n_x + 1) + 1 * num_dofs_x] = j / (CeedScalar)n_y;
      }
    }
    CeedVectorSetArray(x, CEED_MEM_HOST, CEED_COPY_VALUES, x_array);
  }
  CeedVectorCreate(ceed, l_size, &u);
  CeedVectorCreate(ceed, l_size, &v);

  // Restrictions
  for (CeedInt i = 0; i < num_elem; i++) {
    column = i % n_x;
    row    = i / n_x;
    offset = column * (px - 1) + row * (n_x + 1) * (px - 1);

    for (CeedInt j = 0; j < px; j++) {
      for (CeedInt k = 0; k < px; k++) {
        ind_x[px * (px * i + k) + j] = offset + k * (n_x + 1) + j;
      }
    }
  }
  bool orient_u_local[8] = {false, false, false, false, true, true, true, true};
  for (CeedInt j = 0; j < n_y; j++) {
    for (CeedInt i = 0; i < n_x; i++) {
      const CeedInt e = i + j * n_x, bottom = i + j * n_x, top = bottom + n_x;
      const CeedInt left = n_x * (n_y + 1) + i + j * (n_x + 1), right = left + 1;
      // Local order (see t330-basis.h): bottom (0,1), right (2,3), top (4,5), left (6,7)
      const CeedInt ind_u_local[8] = {2 * bottom, 2 * bottom + 1, 2 * right, 2 * right + 1, 2 * top, 2 * top + 1, 2 * left, 2 * left + 1};

      for (CeedInt k = 0; k < p; k++) {
        ind_u[p * e + k]    = ind_u_local[k];
        orient_u[p * e + k] = orient_u_local[k];
      }
    }
  }
  CeedElemRestrictionCreate(ceed, num_elem, px * px, dim, num_dofs_x, dim * num_dofs_x, CEED_MEM_HOST, CEED_USE_POINTER, ind_x, &elem_restriction_x);
  CeedElemRestrictionCreateOriented(ceed, num_elem, p, 1, 1, l_size, CEED_MEM_HOST, CEED_COPY_VALUES, ind_u, orient_u, &elem_restriction_u);
  for (CeedInt e = 0; e < num_elem; e++) ind_p[e] = num_dofs_u + e;
  CeedElemRestrictionCreate(ceed, num_elem, 1, 1, 1, l_size, CEED_MEM_HOST, CEED_COPY_VALUES, ind_p, &elem_restriction_p);

  // Bases
  CeedBasisCreateTensorH1Lagrange(ceed, dim, dim, px, q, CEED_GAUSS, &basis_x);

  BuildHdivQuadrilateral(q, q_ref, q_weight, interp, div, CEED_GAUSS);
  CeedBasisCreateHdiv(ceed, CEED_TOPOLOGY_QUAD, 1, p, num_qpts, interp, div, q_ref, q_weight, &basis_u);
  for (CeedInt i = 0; i < num_qpts; i++) interp_p[i] = 1.0;
  for (CeedInt i = 0; i < dim * num_qpts; i++) grad_p[i] = 0.0;
  CeedBasisCreateH1(ceed, CEED_TOPOLOGY_QUAD, 1, 1, num_qpts, interp_p, grad_p, q_ref, q_weight, &basis_p);

  // QFunctions
  CeedQFunctionCreateInterior(ceed, 1, mixed_Hdiv_L2, mixed_Hdiv_L2_loc, &qf_mixed_Hdiv_L2);
  CeedQFunctionAddInput(qf_mixed_Hdiv_L2, "weight", 1, CEED_EVAL_WEIGHT);
  CeedQFunctionAddInput(qf_mixed_Hdiv_L2, "dx", dim * dim, CEED_EVAL_GRAD);
  CeedQFunctionAddInput(qf_mixed_Hdiv_L2, "u", dim, CEED_EVAL_INTERP);
  CeedQFunctionAddInput(qf_mixed_Hdiv_L2, "div_u", 1, CEED_EVAL_DIV);
  CeedQFunctionAddInput(qf_mixed_Hdiv_L2, "p", 1, CEED_EVAL_INTERP);
  CeedQFunctionAddOutput(qf_mixed_Hdiv_L2, "q", 1, CEED_EVAL_INTERP);
  CeedQFunctionAddOutput(qf_mixed_Hdiv_L2, "v", dim, CEED_EVAL_INTERP);
  CeedQFunctionAddOutput(qf_mixed_Hdiv_L2, "div_v", 1, CEED_EVAL_DIV);

  // Operators
  CeedOperatorCreate(ceed, qf_mixed_Hdiv_L2, CEED_QFUNCTION_NONE, CEED_QFUNCTION_NONE, &op_mixed_Hdiv_L2);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "weight", CEED_ELEMRESTRICTION_NONE, basis_x, CEED_VECTOR_NONE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "dx", elem_restriction_x, basis_x, x);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "u", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "div_u", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "p", elem_restriction_p, basis_p, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "q", elem_restriction_p, basis_p, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "v", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mixed_Hdiv_L2, "div_v", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);

  // Assemble diagonal
  CeedVectorCreate(ceed, l_size, &assembled);
  CeedOperatorLinearAssembleDiagonal(op_mixed_Hdiv_L2, assembled, CEED_REQUEST_IMMEDIATE);

  // Manually assemble diagonal
  CeedVectorSetValue(u, 0.0);
  for (int i = 0; i < l_size; i++) {
    CeedScalar       *u_array;
    const CeedScalar *v_array;

    // Set input
    CeedVectorGetArray(u, CEED_MEM_HOST, &u_array);
    u_array[i] = 1.0;
    if (i) u_array[i - 1] = 0.0;
    CeedVectorRestoreArray(u, &u_array);

    // Compute diag entry for DoF i
    CeedOperatorApply(op_mixed_Hdiv_L2, u, v, CEED_REQUEST_IMMEDIATE);

    // Retrieve entry
    CeedVectorGetArrayRead(v, CEED_MEM_HOST, &v_array);
    assembled_true[i] = v_array[i];
    CeedVectorRestoreArrayRead(v, &v_array);
  }

  // Check output
  {
    const CeedScalar *assembled_array;

    CeedVectorGetArrayRead(assembled, CEED_MEM_HOST, &assembled_array);
    for (int i = 0; i < l_size; i++) {
      if (fabs(assembled_array[i] - assembled_true[i]) > 100. * CEED_EPSILON) {
        // LCOV_EXCL_START
        printf("[%" CeedInt_FMT "] Error in assembly: %f != %f\n", i, assembled_array[i], assembled_true[i]);
        // LCOV_EXCL_STOP
      }
    }
    CeedVectorRestoreArrayRead(assembled, &assembled_array);
  }

  // Cleanup
  CeedVectorDestroy(&x);
  CeedVectorDestroy(&assembled);
  CeedVectorDestroy(&u);
  CeedVectorDestroy(&v);
  CeedElemRestrictionDestroy(&elem_restriction_u);
  CeedElemRestrictionDestroy(&elem_restriction_p);
  CeedElemRestrictionDestroy(&elem_restriction_x);
  CeedBasisDestroy(&basis_u);
  CeedBasisDestroy(&basis_p);
  CeedBasisDestroy(&basis_x);
  CeedQFunctionDestroy(&qf_mixed_Hdiv_L2);
  CeedOperatorDestroy(&op_mixed_Hdiv_L2);
  CeedDestroy(&ceed);
  return 0;
}
