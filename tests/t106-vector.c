/// @file
/// Test syncing device data to host pointer and host data to device pointer
/// \test Test syncing device data to host pointer and host data to device pointer
#include <ceed.h>
#include <stdio.h>

int main(int argc, char **argv) {
  Ceed       ceed;
  CeedVector x_source;
  CeedInt    len = 10, num_test_mem_types = 2;

  CeedInit(argv[1], &ceed);

  // Initialize vector to borrow from
  CeedVectorCreate(ceed, len, &x_source);
  {
    CeedScalar array_source[len];

    for (CeedInt i = 0; i < len; i++) array_source[i] = len + i;
    CeedVectorSetArray(x_source, CEED_MEM_HOST, CEED_COPY_VALUES, array_source);
    // CPU only backends will stop here with an error message the tests accept
    CeedVectorSyncArray(x_source, CEED_MEM_DEVICE);
  }

  // Loop to test both HOST and DEVICE, as needed
  for (CeedInt m = 0; m < num_test_mem_types; m++) {
    // First sync to a borrowed host array, then to a borrowed device array
    CeedMemType borrow_mem_type = m == 0 ? CEED_MEM_HOST : CEED_MEM_DEVICE;
    CeedMemType write_mem_type  = m == 0 ? CEED_MEM_DEVICE : CEED_MEM_HOST;
    CeedVector  x_borrow, x_write;
    CeedScalar *array_source;

    // Initialize with zeroed memory
    CeedVectorCreate(ceed, len, &x_borrow);
    CeedVectorSetValue(x_borrow, 0.0);
    CeedVectorSyncArray(x_borrow, CEED_MEM_DEVICE);
    CeedVectorCreate(ceed, len, &x_write);
    CeedVectorSetValue(x_write, 0.0);
    CeedVectorSyncArray(x_write, CEED_MEM_DEVICE);

    // Borrow an array in the memory type being tested
    CeedVectorGetArray(x_source, borrow_mem_type, &array_source);
    CeedVectorSetArray(x_borrow, borrow_mem_type, CEED_USE_POINTER, array_source);

    // Copy values in the opposite memory type, requiring copy in x_borrow
    {
      const CeedScalar *array_borrow;

      CeedVectorGetArrayRead(x_borrow, write_mem_type, &array_borrow);
      CeedVectorSetArray(x_write, write_mem_type, CEED_COPY_VALUES, (CeedScalar *)array_borrow);
      CeedVectorRestoreArrayRead(x_borrow, &array_borrow);
    }

    // Check the copied values match the borrowed array
    {
      const CeedScalar *array;

      CeedVectorGetArrayRead(x_write, CEED_MEM_HOST, &array);
      for (CeedInt i = 0; i < len; i++) {
        if (array[i] != len + i) printf("Error reading array[%" CeedInt_FMT "] = %f\n", i, (CeedScalar)array[i]);
      }
      CeedVectorRestoreArrayRead(x_write, &array);
    }
    // Cleanup
    CeedVectorTakeArray(x_borrow, borrow_mem_type, &array_source);
    CeedVectorRestoreArray(x_source, &array_source);
    CeedVectorDestroy(&x_borrow);
    CeedVectorDestroy(&x_write);
  }

  CeedVectorDestroy(&x_source);
  CeedDestroy(&ceed);
  return 0;
}
