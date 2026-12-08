/// @file
/// Test diagonal assembly of mass matrix operator at points
/// \test Test diagonal assembly of mass matrix operator at points
#include <ceed.h>
#include <ceed/backend.h>
#include <math.h>
#include <stdio.h>

#include "t596-operator.h"

int main(int argc, char **argv) {
  Ceed                      ceed;
  const CeedInt             num_rstr_types = 2;
  const CeedRestrictionType rstr_types[2]  = {CEED_RESTRICTION_STANDARD, CEED_RESTRICTION_STRIDED};

  CeedInit(argv[1], &ceed);

  for (CeedInt num_comp = 1; num_comp <= 3; num_comp++) {
    CeedElemRestriction elem_restriction_x, elem_restriction_x_points, elem_restriction_q_data;
    CeedBasis           basis_x, basis_u;
    CeedQFunction       qf_setup, qf_mass;
    CeedOperator        op_setup, op_mass;
    CeedVector          q_data, x, x_points;
    CeedInt             p = 3, q = 4, dim = 2;
    CeedInt             n_x = 3, n_y = 2;
    CeedInt             num_elem = n_x * n_y;
    CeedInt             num_dofs = (n_x * 2 + 1) * (n_y * 2 + 1), num_points_per_elem = 4, num_points = num_elem * num_points_per_elem;
    CeedInt             ind_x[num_elem * p * p];

    // Points
    CeedVectorCreate(ceed, dim * num_points, &x_points);
    {
      CeedScalar x_array[dim * num_points];

      for (CeedInt e = 0; e < num_elem; e++) {
        for (CeedInt d = 0; d < dim; d++) {
          x_array[num_points_per_elem * (e * dim + d) + 0] = 0.25;
          x_array[num_points_per_elem * (e * dim + d) + 1] = d == 0 ? -0.25 : 0.25;
          x_array[num_points_per_elem * (e * dim + d) + 2] = d == 0 ? 0.25 : -0.25;
          x_array[num_points_per_elem * (e * dim + d) + 3] = 0.25;
        }
      }
      CeedVectorSetArray(x_points, CEED_MEM_HOST, CEED_COPY_VALUES, x_array);
    }
    {
      CeedInt ind_x[num_elem + 1 + num_points];

      for (CeedInt i = 0; i <= num_elem; i++) ind_x[i] = num_elem + 1 + i * num_points_per_elem;
      for (CeedInt i = 0; i < num_points; i++) ind_x[num_elem + 1 + i] = i;
      CeedElemRestrictionCreateAtPoints(ceed, num_elem, num_points, dim, num_points * dim, CEED_MEM_HOST, CEED_COPY_VALUES, ind_x,
                                        &elem_restriction_x_points);
      CeedElemRestrictionCreateAtPoints(ceed, num_elem, num_points, 1, num_points, CEED_MEM_HOST, CEED_COPY_VALUES, ind_x, &elem_restriction_q_data);
    }

    // Vectors
    CeedVectorCreate(ceed, dim * num_dofs, &x);
    {
      CeedScalar x_array[dim * num_dofs];

      for (CeedInt i = 0; i < n_x * 2 + 1; i++) {
        for (CeedInt j = 0; j < n_y * 2 + 1; j++) {
          x_array[i + j * (n_x * 2 + 1) + 0 * num_dofs] = (CeedScalar)i / (2 * n_x);
          x_array[i + j * (n_x * 2 + 1) + 1 * num_dofs] = (CeedScalar)j / (2 * n_y);
        }
      }
      CeedVectorSetArray(x, CEED_MEM_HOST, CEED_COPY_VALUES, x_array);
    }
    CeedVectorCreate(ceed, num_points, &q_data);

    // Restrictions
    for (CeedInt i = 0; i < num_elem; i++) {
      CeedInt col, row, offset;
      col    = i % n_x;
      row    = i / n_x;
      offset = col * (p - 1) + row * (n_x * 2 + 1) * (p - 1);
      for (CeedInt j = 0; j < p; j++) {
        for (CeedInt k = 0; k < p; k++) ind_x[p * (p * i + k) + j] = offset + k * (n_x * 2 + 1) + j;
      }
    }
    CeedElemRestrictionCreate(ceed, num_elem, p * p, dim, num_dofs, dim * num_dofs, CEED_MEM_HOST, CEED_USE_POINTER, ind_x, &elem_restriction_x);

    // Bases
    CeedBasisCreateTensorH1Lagrange(ceed, dim, dim, p, q, CEED_GAUSS, &basis_x);
    CeedBasisCreateTensorH1Lagrange(ceed, dim, num_comp, p, q, CEED_GAUSS, &basis_u);

    // QFunctions
    CeedQFunctionCreateInterior(ceed, 1, setup, setup_loc, &qf_setup);
    CeedQFunctionAddInput(qf_setup, "weight", 1, CEED_EVAL_WEIGHT);
    CeedQFunctionAddInput(qf_setup, "dx", dim * dim, CEED_EVAL_GRAD);
    CeedQFunctionAddOutput(qf_setup, "rho", 1, CEED_EVAL_NONE);

    CeedQFunctionCreateInterior(ceed, 1, mass, mass_loc, &qf_mass);
    CeedQFunctionAddInput(qf_mass, "rho", 1, CEED_EVAL_NONE);
    CeedQFunctionAddInput(qf_mass, "u", num_comp, CEED_EVAL_INTERP);
    CeedQFunctionAddOutput(qf_mass, "v", num_comp, CEED_EVAL_INTERP);
    {
      CeedQFunctionContext qf_context;

      CeedQFunctionContextCreate(ceed, &qf_context);
      CeedQFunctionContextSetData(qf_context, CEED_MEM_HOST, CEED_COPY_VALUES, sizeof(CeedInt), &num_comp);
      CeedQFunctionSetContext(qf_mass, qf_context);
      CeedQFunctionContextDestroy(&qf_context);
    }

    // Operators
    CeedOperatorCreateAtPoints(ceed, qf_setup, CEED_QFUNCTION_NONE, CEED_QFUNCTION_NONE, &op_setup);
    CeedOperatorSetField(op_setup, "weight", CEED_ELEMRESTRICTION_NONE, basis_x, CEED_VECTOR_NONE);
    CeedOperatorSetField(op_setup, "dx", elem_restriction_x, basis_x, CEED_VECTOR_ACTIVE);
    CeedOperatorSetField(op_setup, "rho", elem_restriction_q_data, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE);
    CeedOperatorAtPointsSetPoints(op_setup, elem_restriction_x_points, x_points);

    // Apply Setup Operator
    CeedOperatorApply(op_setup, x, q_data, CEED_REQUEST_IMMEDIATE);

    for (CeedInt type_index = 0; type_index < num_rstr_types; type_index++) {
      CeedRestrictionType rstr_type = rstr_types[type_index];
      CeedElemRestriction elem_restriction_u;
      CeedVector          u, v, assembled, assembled_true;
      CeedScalar         *assembled_true_array;
      bool                is_at_points;
      CeedInt             l_size;

      switch (rstr_type) {
        case CEED_RESTRICTION_STANDARD:
          l_size = num_dofs * num_comp;
          CeedElemRestrictionCreate(ceed, num_elem, p * p, num_comp, num_dofs, l_size, CEED_MEM_HOST, CEED_USE_POINTER, ind_x, &elem_restriction_u);
          break;
        case CEED_RESTRICTION_STRIDED: {
          const CeedInt strides[3] = {num_comp, 1, num_comp * p * p};

          l_size = num_elem * p * p * num_comp;
          CeedElemRestrictionCreateStrided(ceed, num_elem, p * p, num_comp, l_size, strides, &elem_restriction_u);
          break;
        }
        default:
          // LCOV_EXCL_START
          printf("Unsupported output restriction type: %s", CeedRestrictionTypes[rstr_type]);
          return 1;
          // LCOV_EXCL_STOP
      }

      CeedVectorCreate(ceed, l_size, &u);
      CeedVectorCreate(ceed, l_size, &v);
      CeedVectorCreate(ceed, l_size, &assembled);
      CeedVectorCreate(ceed, l_size, &assembled_true);

      CeedOperatorCreateAtPoints(ceed, qf_mass, CEED_QFUNCTION_NONE, CEED_QFUNCTION_NONE, &op_mass);
      CeedOperatorSetField(op_mass, "rho", elem_restriction_q_data, CEED_BASIS_NONE, q_data);
      CeedOperatorSetField(op_mass, "u", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
      CeedOperatorSetField(op_mass, "v", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
      CeedOperatorAtPointsSetPoints(op_mass, elem_restriction_x_points, x_points);

      CeedOperatorIsAtPoints(op_mass, &is_at_points);
      if (!is_at_points) printf("Error: Operator should be at points\n");

      // Assemble diagonal
      CeedOperatorLinearAssembleDiagonal(op_mass, assembled, CEED_REQUEST_IMMEDIATE);

      // Manually assemble diagonal
      CeedVectorSetValue(u, 0.0);
      CeedVectorGetArrayWrite(assembled_true, CEED_MEM_HOST, &assembled_true_array);
      for (CeedInt i = 0; i < l_size; i++) {
        CeedScalar       *u_array;
        const CeedScalar *v_array;

        // Set input
        CeedVectorGetArray(u, CEED_MEM_HOST, &u_array);
        u_array[i] = 1.0;
        if (i) u_array[i - 1] = 0.0;
        CeedVectorRestoreArray(u, &u_array);

        // Compute diag entry for DoF i
        CeedOperatorApply(op_mass, u, v, CEED_REQUEST_IMMEDIATE);

        // Retrieve entry
        CeedVectorGetArrayRead(v, CEED_MEM_HOST, &v_array);
        assembled_true_array[i] = v_array[i];
        CeedVectorRestoreArrayRead(v, &v_array);
      }

      // Check output
      {
        const CeedScalar *assembled_array;

        CeedVectorGetArrayRead(assembled, CEED_MEM_HOST, &assembled_array);
        for (CeedInt i = 0; i < l_size; i++) {
          if (fabs(assembled_array[i] - assembled_true_array[i]) > 100. * CEED_EPSILON) {
            // LCOV_EXCL_START
            printf("[%" CeedInt_FMT "] Error in assembly: %f != %f\n", i, assembled_array[i], assembled_true_array[i]);
            // LCOV_EXCL_STOP
          }
        }
        CeedVectorRestoreArrayRead(assembled, &assembled_array);
      }

      CeedVectorRestoreArray(assembled_true, &assembled_true_array);

      // Cleanup
      CeedElemRestrictionDestroy(&elem_restriction_u);
      CeedVectorDestroy(&u);
      CeedVectorDestroy(&v);
      CeedVectorDestroy(&assembled);
      CeedVectorDestroy(&assembled_true);
      CeedOperatorDestroy(&op_mass);
    }

    // Cleanup
    CeedVectorDestroy(&x);
    CeedVectorDestroy(&x_points);
    CeedVectorDestroy(&q_data);
    CeedElemRestrictionDestroy(&elem_restriction_x);
    CeedElemRestrictionDestroy(&elem_restriction_x_points);
    CeedElemRestrictionDestroy(&elem_restriction_q_data);
    CeedBasisDestroy(&basis_u);
    CeedBasisDestroy(&basis_x);
    CeedQFunctionDestroy(&qf_setup);
    CeedQFunctionDestroy(&qf_mass);
    CeedOperatorDestroy(&op_setup);
  }
  CeedDestroy(&ceed);
  return 0;
}
