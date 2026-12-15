/// @file
/// Test apply and assembly FLOP estimation for mass-diff operator at points
/// \test Test apply and assembly FLOP estimation for mass-diff operator at points
#include "t595-operator.h"

#include <ceed.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
  Ceed                ceed;
  CeedInt             num_elem_1d = 3, num_elem = num_elem_1d * num_elem_1d, dim = 2, p = 3, q = 5, num_comp_u = 2;
  CeedInt             num_nodes = (num_elem_1d * (p - 1) + 1) * (num_elem_1d * (p - 1) + 1), num_points = 36;
  CeedSize            flop_estimate = 0;
  CeedVector          x_points, q_data;
  CeedElemRestriction elem_restriction_x_points, elem_restriction_q_data, elem_restriction_u;
  CeedBasis           basis_x, basis_u;
  CeedQFunction       qf_mass;
  CeedOperator        op_mass;
  bool                is_at_points, is_gpu, is_gpu_gen, is_gpu_shared;

  CeedInit(argv[1], &ceed);

  // Point reference coordinates
  CeedVectorCreate(ceed, dim * num_points, &x_points);
  {
    CeedScalar x_array[dim * num_points];

    for (CeedInt i = 0; i < dim * num_points; i++) x_array[i] = 0.25;
    CeedVectorSetArray(x_points, CEED_MEM_HOST, CEED_COPY_VALUES, x_array);
  }
  {
    const CeedInt num_points_per_elem[] = {1, 2, 3, 4, 5, 6, 7, 4, 4};
    CeedInt       ind_x[num_elem + 1 + num_points], offset = num_elem + 1;

    for (CeedInt e = 0; e < num_elem; e++) {
      ind_x[e] = offset;
      for (CeedInt i = 0; i < num_points_per_elem[e]; i++) ind_x[offset + i] = offset - num_elem - 1 + i;
      offset += num_points_per_elem[e];
    }
    ind_x[num_elem] = offset;
    CeedElemRestrictionCreateAtPoints(ceed, num_elem, num_points, dim, num_points * dim, CEED_MEM_HOST, CEED_COPY_VALUES, ind_x,
                                      &elem_restriction_x_points);
    CeedElemRestrictionCreateAtPoints(ceed, num_elem, num_points, 4, num_points * 4, CEED_MEM_HOST, CEED_COPY_VALUES, ind_x,
                                      &elem_restriction_q_data);
  }

  // Q data
  CeedVectorCreate(ceed, num_points * 4, &q_data);

  CeedBasisCreateTensorH1Lagrange(ceed, dim, dim, 2, q, CEED_GAUSS, &basis_x);

  // Cell solution
  {
    CeedInt ind_u[num_elem * p * p];

    for (CeedInt i = 0; i < num_elem; i++) {
      CeedInt col, row, offset;
      col    = i % num_elem_1d;
      row    = i / num_elem_1d;
      offset = col * (p - 1) + row * (num_elem_1d * 2 + 1) * (p - 1);
      for (CeedInt j = 0; j < p; j++) {
        for (CeedInt k = 0; k < p; k++) ind_u[p * (p * i + k) + j] = offset + k * (num_elem_1d * 2 + 1) + j;
      }
    }
    CeedElemRestrictionCreate(ceed, num_elem, p * p, num_comp_u, num_nodes, num_comp_u * num_nodes, CEED_MEM_HOST, CEED_COPY_VALUES, ind_u,
                              &elem_restriction_u);
  }
  CeedBasisCreateTensorH1Lagrange(ceed, dim, num_comp_u, p, q, CEED_GAUSS, &basis_u);

  // Mass operator
  CeedQFunctionCreateInterior(ceed, 1, mass_diff, mass_diff_loc, &qf_mass);
  CeedQFunctionAddInput(qf_mass, "du", num_comp_u * dim, CEED_EVAL_GRAD);
  CeedQFunctionAddInput(qf_mass, "u", num_comp_u, CEED_EVAL_INTERP);
  CeedQFunctionAddInput(qf_mass, "rho", 4, CEED_EVAL_NONE);
  CeedQFunctionAddOutput(qf_mass, "dv", num_comp_u * dim, CEED_EVAL_GRAD);
  CeedQFunctionAddOutput(qf_mass, "v", num_comp_u, CEED_EVAL_INTERP);

  CeedOperatorCreateAtPoints(ceed, qf_mass, CEED_QFUNCTION_NONE, CEED_QFUNCTION_NONE, &op_mass);
  CeedOperatorSetField(op_mass, "du", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mass, "u", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mass, "rho", elem_restriction_q_data, CEED_BASIS_NONE, q_data);
  CeedOperatorSetField(op_mass, "dv", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(op_mass, "v", elem_restriction_u, basis_u, CEED_VECTOR_ACTIVE);
  CeedOperatorAtPointsSetPoints(op_mass, elem_restriction_x_points, x_points);

  CeedOperatorIsAtPoints(op_mass, &is_at_points);
  if (!is_at_points) printf("Error: Operator should be at points\n");

  // Estimate FLOPs
  CeedQFunctionSetUserFlopsEstimate(qf_mass, 7);

  {
    const char *op_resource, *basis_resource;
    CeedMemType mem_type;

    CeedGetPreferredMemType(ceed, &mem_type);
    CeedCall(CeedGetResource(CeedOperatorReturnCeed(op_mass), &op_resource));
    CeedCall(CeedGetResource(CeedBasisReturnCeed(basis_u), &basis_resource));
    is_gpu        = mem_type == CEED_MEM_DEVICE;
    is_gpu_gen    = is_gpu && (!strncmp(op_resource, "/gpu/cuda/gen", 13) || !strncmp(op_resource, "/gpu/hip/gen", 12));
    is_gpu_shared = is_gpu && (!strncmp(basis_resource, "/gpu/cuda/shared", 16) || !strncmp(basis_resource, "/gpu/hip/shared", 15));
  }

  // Device backends pad each element to seven points.
  const CeedSize expected_flops_apply    = is_gpu ? (is_gpu_gen ? 41112 : (is_gpu_shared ? 68571 : 75627)) : 46728;
  const CeedSize expected_flops_full     = is_gpu ? (is_gpu_gen ? 559224 : (is_gpu_shared ? 1228446 : 1355454)) : 835272;
  const CeedSize expected_flops_diagonal = is_gpu ? (is_gpu_gen ? 374868 : (is_gpu_shared ? 1228608 : 1355616)) : 838188;
  CeedOperatorGetFlopsEstimate(op_mass, &flop_estimate);

  // Check output
  if (flop_estimate != expected_flops_apply) {
    // LCOV_EXCL_START
    printf("Incorrect FLOP estimate computed, %" CeedSize_FMT " != %" CeedSize_FMT "\n", flop_estimate, expected_flops_apply);
    // LCOV_EXCL_STOP
  }
  // Check assembly FLOP estimates
  CeedOperatorLinearAssembleGetFlopsEstimate(op_mass, &flop_estimate);
  if (flop_estimate != expected_flops_full) {
    // LCOV_EXCL_START
    printf("Incorrect AtPoints full assembly FLOP estimate, %" CeedSize_FMT " != %" CeedSize_FMT "\n", flop_estimate, expected_flops_full);
    // LCOV_EXCL_STOP
  }
  CeedOperatorLinearAssembleDiagonalGetFlopsEstimate(op_mass, &flop_estimate);
  if (flop_estimate != expected_flops_diagonal) {
    // LCOV_EXCL_START
    printf("Incorrect AtPoints diagonal assembly FLOP estimate, %" CeedSize_FMT " != %" CeedSize_FMT "\n", flop_estimate, expected_flops_diagonal);
    // LCOV_EXCL_STOP
  }

  CeedVectorDestroy(&x_points);
  CeedVectorDestroy(&q_data);
  CeedElemRestrictionDestroy(&elem_restriction_x_points);
  CeedElemRestrictionDestroy(&elem_restriction_q_data);
  CeedElemRestrictionDestroy(&elem_restriction_u);
  CeedBasisDestroy(&basis_x);
  CeedBasisDestroy(&basis_u);
  CeedQFunctionDestroy(&qf_mass);
  CeedOperatorDestroy(&op_mass);
  CeedDestroy(&ceed);
  return 0;
}
