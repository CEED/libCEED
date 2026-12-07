// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include "ceed-hip-compile.h"

#include <ceed.h>
#include <ceed/backend.h>
#include <ceed/jit-source/hip/hip-chipstar.h>
#include <ceed/jit-tools.h>
#include <ceed/jit-cache.hpp>
#include <ceed/jit-system.hpp>
#include <iomanip>
#include <stdarg.h>
#include <string.h>
#include <hip/hiprtc.h>

#include <random>
#include <sstream>

#include "ceed-hip-common.h"

const char *CeedHipDir = CEED_HIP_DIR;

#define CeedChk_hiprtc(ceed, x)                                                                               \
  do {                                                                                                        \
    hiprtcResult result = static_cast<hiprtcResult>(x);                                                       \
    if (result != HIPRTC_SUCCESS) return CeedError((ceed), CEED_ERROR_BACKEND, hiprtcGetErrorString(result)); \
  } while (0)

#define CeedCallHiprtc(ceed, ...)  \
  do {                             \
    int ierr_q_ = __VA_ARGS__;     \
    CeedChk_hiprtc(ceed, ierr_q_); \
  } while (0)

//------------------------------------------------------------------------------
// Compiler setting helpers
//------------------------------------------------------------------------------
static int CeedGetHipcc_Hip(Ceed ceed, const char **hipcc_out) {
  Ceed_Hip            *ceed_data;
  CeedCallSystemResult result;

  CeedCallBackend(CeedGetData(ceed, &ceed_data));

  // First check for user HIPCC compiler
  if (!ceed_data->hipcc) {
    const char *user_hipcc;

    CeedCallBackend(CeedGetHipcc(ceed, &user_hipcc));
    CeedDebug(ceed, "Attempting to detect user specified HIPCC compiler\nUser HIPCC compiler: %s\n", user_hipcc);

    // Check if valid HIPCC
    result.is_success = false;
    if (user_hipcc && *user_hipcc != '\0') {
      CeedDebug(ceed, "Checking user HIPCC compiler...");
      CeedCallBackend(CeedCallSystemUnchecked(ceed, std::string(user_hipcc) + " --version", "checking user HIPCC compiler", result));
    }
    if (result.is_success) {
      CeedDebug(ceed, "User specified HIPCC compiler is valid\n");
      CeedCallBackend(CeedStringAllocCopy(user_hipcc, &ceed_data->hipcc));
    } else {
      // LCOV_EXCL_START
      CeedDebug(ceed, "Could not invoke user specified HIPCC compiler\n");
      // LCOV_EXCL_STOP
    }
  }
  // Default to hipcc
  if (!ceed_data->hipcc) {
    // LCOV_EXCL_START
    std::string hipcc_default = std::string(CeedHipDir) + "/bin/hipcc";

    CeedDebug(ceed, "Default HIPCC compiler: %s\n", hipcc_default.c_str());
    CeedDebug(ceed, "Checking default HIPCC compiler...");
    CeedCallBackend(CeedCallSystemUnchecked(ceed, hipcc_default + " --version", "checking default HIPCC compiler", result));
    if (result.is_success) {
      CeedDebug(ceed, "Default HIPCC compiler is valid\n");
      CeedCallBackend(CeedStringAllocCopy(hipcc_default.c_str(), &ceed_data->hipcc));
    }
    // LCOV_EXCL_STOP
  }
  *hipcc_out = ceed_data->hipcc;
  return CEED_ERROR_SUCCESS;
}

static inline int CeedJitGetOpts_Hip(Ceed ceed, const char ***opts, int *num_opts) {
  // Standard options
#if CEED_HIP_USE_CHIPSTAR
  int opts_count = 1;

  CeedCallBackend(CeedCalloc(opts_count, opts));
  CeedCallBackend(CeedStringAllocCopy("-DCEED_RUNNING_JIT_PASS=1", (char **)&(*opts)[0]));
#else
  int opts_count = 4;

  CeedCallBackend(CeedCalloc(opts_count, opts));
  CeedCallBackend(CeedStringAllocCopy("-default-device", (char **)&(*opts)[0]));
  {
    Ceed_Hip              *ceed_data;
    struct hipDeviceProp_t prop;

    CeedCallBackend(CeedGetData(ceed, (void **)&ceed_data));
    CeedCallHip(ceed, hipGetDeviceProperties(&prop, ceed_data->device_id));
    std::string arch_arg = "--offload-arch=" + std::string(prop.gcnArchName);
    CeedCallBackend(CeedStringAllocCopy(arch_arg.c_str(), (char **)&(*opts)[1]));
  }
  CeedCallBackend(CeedStringAllocCopy("-munsafe-fp-atomics", (char **)&(*opts)[2]));
  CeedCallBackend(CeedStringAllocCopy("-DCEED_RUNNING_JIT_PASS=1", (char **)&(*opts)[3]));
#endif

  // Additional include dirs
  {
    const char **jit_source_dirs;
    CeedInt      num_jit_source_dirs;

    CeedCallBackend(CeedGetJitSourceRoots(ceed, &num_jit_source_dirs, &jit_source_dirs));
    CeedCallBackend(CeedRealloc(opts_count + num_jit_source_dirs, opts));
    for (CeedInt i = 0; i < num_jit_source_dirs; i++) {
      std::ostringstream include_dir_arg;

      include_dir_arg << "-I" << jit_source_dirs[i];
      CeedCallBackend(CeedStringAllocCopy(include_dir_arg.str().c_str(), (char **)&(*opts)[opts_count + i]));
    }
    CeedCallBackend(CeedRestoreJitSourceRoots(ceed, &jit_source_dirs));
    opts_count += num_jit_source_dirs;
  }

  // User defines
  {
    const char **jit_defines;
    CeedInt      num_jit_defines;

    CeedCallBackend(CeedGetJitDefines(ceed, &num_jit_defines, &jit_defines));
    CeedCallBackend(CeedRealloc(opts_count + num_jit_defines, opts));
    for (CeedInt i = 0; i < num_jit_defines; i++) {
      std::ostringstream define_arg;

      define_arg << "-D" << jit_defines[i];
      CeedCallBackend(CeedStringAllocCopy(define_arg.str().c_str(), (char **)&(*opts)[opts_count + i]));
    }
    CeedCallBackend(CeedRestoreJitDefines(ceed, &jit_defines));
    opts_count += num_jit_defines;
  }
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Compile HIP kernel
//------------------------------------------------------------------------------
static int CeedCompileCore_Hip(Ceed ceed, const char *source, const char *name, const bool throw_error, bool *is_compile_good, hipModule_t *module,
                               const CeedInt num_defines, va_list args) {
  const char       **opts;
  int                num_opts;
  hiprtcProgram      prog;
  std::ostringstream code;

  // Make sure a Context exists for hiprtc
  hipFree(0);

  // Add hip runtime include statement for generation if runtime < 40400000 (implies ROCm < 4.5)
  {
    int runtime_version;

    CeedCallHip(ceed, hipRuntimeGetVersion(&runtime_version));
    if (runtime_version < 40400000) {
      code << "#include <hip/hip_runtime.h>\n\n";
    } else if (runtime_version < 70000000) {
      code << "#include <stddef.h>\n";
      // With ROCm 4.5+, need to include these definitions specifically for hiprtc (but cannot include the runtime header)
      code << "#define __forceinline__ inline __attribute__((always_inline))\n";
      code << "#define HIP_DYNAMIC_SHARED(type, var) extern __shared__ type var[];\n\n";
    } else {
      // ROCm 7 removed stddef header, so we use the internal HIP types
      code << "#define NULL nullptr\n";
      code << "using __hip_internal::int32_t;\n";
      code << "using __hip_internal::int64_t;\n";
      // With ROCm 4.5+, need to include these definitions specifically for hiprtc (but cannot include the runtime header)
      code << "#define __forceinline__ inline __attribute__((always_inline))\n";
      code << "#define HIP_DYNAMIC_SHARED(type, var) extern __shared__ type var[];\n\n";
    }
  }

  // Kernel specific options, such as kernel constants
  if (num_defines > 0) {
    char *name;
    int   val;

    for (int i = 0; i < num_defines; i++) {
      name = va_arg(args, char *);
      val  = va_arg(args, int);
      code << "#define " << name << " " << val << "\n";
    }
  }

  // Standard libCEED definitions for HIP backends
  code << "#include <ceed/jit-source/hip/hip-jit.h>\n\n";

  // Add string source argument provided in call
  code << source;

  // Write to disk in debug mode
  if (CeedDebugFlag(ceed)) {
    // Create filename with path and 'function_' prefix with uuid
    std::random_device         r;
    std::default_random_engine gen(r());
    // Place lower bound for uniformity of ids
    std::uniform_int_distribution<CeedInt> dist(1000000000);
    const CeedInt                          build_id = dist(gen);
    std::string                            filename;

    {
      const char *dir;

      CeedCallBackend(CeedGetCacheDir(ceed, &dir));
      filename = std::string(dir) + "/function_" + std::to_string(build_id) + "_" + name + ".hip";
      CeedCallBackend(CeedRestoreCacheDir(ceed, &dir));
    }

    // Write code to temp file
    if (CeedDebugFlag(ceed)) {
      // LCOV_EXCL_START
      FILE *file = fopen(filename.c_str(), "w");

      CeedCheck(file, ceed, CEED_ERROR_BACKEND, "Failed to create file. Write access is required for cpu-jit");
      fputs(code.str().c_str(), file);
      fclose(file);
      // LCOV_EXCL_STOP
    }
  }

  // Get compile options
  CeedCallBackend(CeedJitGetOpts_Hip(ceed, &opts, &num_opts));

  std::string hipcc_opts_str;

  // Add flags to source
  code << "\n";
  code << "volatile const char *__ceed_compile_options[] = {\n";
  for (CeedInt i = 0; i < num_opts; i++) {
    code << "  \"" << opts[i] << "\",\n";
    hipcc_opts_str += " " + std::string(opts[i]);
  }
  code << "};\n";
  code << "volatile const char *__hip_version = \"" CEED_STRINGIFY(HIP_VERSION) "\";\n";

  int major, minor;

  CeedCallHiprtc(ceed, hiprtcVersion(&major, &minor));
  code << "volatile const char *__hiprtc_version = \"" << major << "." << minor << "\";\n";

  std::string code_str = code.str();
  std::string hipbin_path;
  std::size_t source_hash;
  std::string extension = ".hsaco";

  // Check for in-memory/disk cache
  {
    const std::vector<char> *binary = NULL;

    CeedCall(CeedJitCacheFindHot(ceed, code_str, &binary, &source_hash));

    // Check disk cache
    if (!binary) {
      CeedCallSystemResult result;
      const char          *hipcc;

      CeedCallBackend(CeedGetHipcc_Hip(ceed, &hipcc));

      // Check if identical file has been compiled
      if (hipcc) {
        // -E: preprocess only
        // -P: exclude line info (needed to support different filenames)
        // -x c++: don't include cuda_runtime.h (instead use cuda version as tracker)
        CeedCallSystemResult result;
        std::string          command = std::string(hipcc) + hipcc_opts_str + " -x c++ -E -P - -o -";

        CeedCallBackend(CeedCallSystem(ceed, command, "JiT preprocess function source into memory", code_str, result));

        // Search cache with preprocessed source
        CeedCallBackend(CeedJitCacheFind(ceed, source_hash, result.output, name, extension, hipbin_path, &binary));
      }
    }
    if (binary) {
      // Load module from final binary
      for (CeedInt i = 0; i < num_opts; i++) CeedCallBackend(CeedFree(&opts[i]));
      CeedCallBackend(CeedFree(&opts));

      int load_result = hipModuleLoadData(module, binary->data());

      *is_compile_good = load_result == 0;
      if (!*is_compile_good) {
        // LCOV_EXCL_START
        bool should_error_on_failure;

        CeedCallBackend(CeedGetJitErrorOnFailure(ceed, &should_error_on_failure));
        if (throw_error || should_error_on_failure) {
          return CeedError(ceed, CEED_ERROR_BACKEND, "Failed to load module data");
        } else {
          CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- COMPILE ERROR DETECTED ----------\n");
          CeedDebug(ceed, "Error: Failed to load module data");
          CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- BACKEND MAY FALLBACK ----------\n");
          return CEED_ERROR_SUCCESS;
        }
        // LCOV_EXCL_STOP
      }
      return CEED_ERROR_SUCCESS;
    }
  }

  // Create Program
  CeedCallHiprtc(ceed, hiprtcCreateProgram(&prog, code.str().c_str(), NULL, 0, NULL, NULL));

  // Compile kernel
  CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- ATTEMPTING TO COMPILE JIT SOURCE ----------\n");
  CeedDebug(ceed, "Name:\n  %s\n", name);
  CeedDebug(ceed, "Source:\n%s\n", code.str().c_str());
  CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JIT SOURCE ----------\n");
  if (CeedDebugFlag(ceed)) {
    // LCOV_EXCL_START
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- JiT COMPILER OPTIONS ----------\n");
    for (CeedInt i = 0; i < num_opts; i++) CeedDebug(ceed, "Option %d: %s", i, opts[i]);
    CeedDebug(ceed, "");
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JiT COMPILER OPTIONS ----------\n");
    // LCOV_EXCL_STOP
  }
  hiprtcResult result = hiprtcCompileProgram(prog, num_opts, opts);

  for (CeedInt i = 0; i < num_opts; i++) CeedCallBackend(CeedFree(&opts[i]));
  CeedCallBackend(CeedFree(&opts));

  *is_compile_good = result == HIPRTC_SUCCESS;
  if (!*is_compile_good) {
    // LCOV_EXCL_START
    size_t log_size;
    char  *log;
    bool   should_error_on_failure;

    CeedChk_hiprtc(ceed, hiprtcGetProgramLogSize(prog, &log_size));
    CeedCallBackend(CeedMalloc(log_size, &log));
    CeedCallHiprtc(ceed, hiprtcGetProgramLog(prog, log));

    CeedCallBackend(CeedGetJitErrorOnFailure(ceed, &should_error_on_failure));
    if (throw_error || should_error_on_failure) {
      return CeedError(ceed, CEED_ERROR_BACKEND, "%s\n%s", hiprtcGetErrorString(result), log);
    } else {
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- COMPILE ERROR DETECTED ----------\n");
      CeedDebug(ceed, "Error: %s\nCompile log:\n%s\n", hiprtcGetErrorString(result), log);
      CeedDebug256(ceed, CEED_DEBUG_COLOR_WARNING, "---------- BACKEND MAY FALLBACK ----------\n");
      CeedCallBackend(CeedFree(&log));
      CeedCallHiprtc(ceed, hiprtcDestroyProgram(&prog));
      return CEED_ERROR_SUCCESS;
    }
    // LCOV_EXCL_STOP
  }

  std::vector<char> binary;
  size_t            bin_size;

  CeedCallHiprtc(ceed, hiprtcGetCodeSize(prog, &bin_size));
  binary.resize(bin_size);
  CeedCallHiprtc(ceed, hiprtcGetCode(prog, binary.data()));
  CeedCallHiprtc(ceed, hiprtcDestroyProgram(&prog));
  CeedCallHip(ceed, hipModuleLoadData(module, binary.data()));
  CeedCallBackend(CeedJitCacheSet(ceed, source_hash, hipbin_path, std::move(binary)));
  return CEED_ERROR_SUCCESS;
}

template <typename ArrayT>
struct CeedArrayView {
  const ArrayT *array;
  CeedInt       size;

  CeedArrayView(const ArrayT *array_, CeedInt size_) : array(array_), size(size_) {}
};

template <typename OStream, typename ArrayT>
OStream &operator<<(OStream &ostream, const CeedArrayView<ArrayT> &view) {
  ostream << "{";
  for (CeedInt i = 0; i < view.size; i++) ostream << std::setprecision(17) << view.array[i] << (i == view.size - 1 ? "}" : ", ");
  return ostream;
}

int CeedBuildArrayConstantSize_Hip(Ceed ceed, const char *name, CeedInt length, const CeedSize *array, char **line) {
  std::ostringstream code;

  code << "constexpr CeedSize " << name << "[" << length << "] = " << CeedArrayView<CeedSize>(array, length) << ";";
  CeedCallBackend(CeedStringAllocCopy(code.str().c_str(), line));
  return CEED_ERROR_SUCCESS;
}

int CeedCompile_Hip(Ceed ceed, const char *source, const char *name, hipModule_t *module, const CeedInt num_defines, ...) {
  bool    is_compile_good = true;
  va_list args;

  va_start(args, num_defines);
  const CeedInt ierr = CeedCompileCore_Hip(ceed, source, name, true, &is_compile_good, module, num_defines, args);

  va_end(args);
  CeedCallBackend(ierr);
  return CEED_ERROR_SUCCESS;
}

int CeedTryCompile_Hip(Ceed ceed, const char *source, const char *name, bool *is_compile_good, hipModule_t *module, const CeedInt num_defines, ...) {
  va_list args;

  va_start(args, num_defines);
  const CeedInt ierr = CeedCompileCore_Hip(ceed, source, name, false, is_compile_good, module, num_defines, args);

  va_end(args);
  CeedCallBackend(ierr);
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Get HIP kernel
//------------------------------------------------------------------------------
int CeedGetKernel_Hip(Ceed ceed, hipModule_t module, const char *name, hipFunction_t *kernel) {
  CeedCallHip(ceed, hipModuleGetFunction(kernel, module, name));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run HIP kernel
//------------------------------------------------------------------------------
int CeedRunKernel_Hip(Ceed ceed, hipFunction_t kernel, const int grid_size, const int block_size, void **args) {
  CeedCallHip(ceed, hipModuleLaunchKernel(kernel, grid_size, 1, 1, block_size, 1, 1, 0, NULL, args, NULL));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run HIP kernel for spatial dimension
//------------------------------------------------------------------------------
int CeedRunKernelDim_Hip(Ceed ceed, hipFunction_t kernel, const int grid_size, const int block_size_x, const int block_size_y, const int block_size_z,
                         void **args) {
  CeedCallHip(ceed, hipModuleLaunchKernel(kernel, grid_size, 1, 1, block_size_x, block_size_y, block_size_z, 0, NULL, args, NULL));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run HIP kernel for spatial dimension with shared memory
//------------------------------------------------------------------------------
static int CeedRunKernelDimSharedCore_Hip(Ceed ceed, hipFunction_t kernel, hipStream_t stream, const int grid_size, const int block_size_x,
                                          const int block_size_y, const int block_size_z, const int shared_mem_size, const bool throw_error,
                                          bool *is_good_run, void **args) {
  hipError_t result = hipModuleLaunchKernel(kernel, grid_size, 1, 1, block_size_x, block_size_y, block_size_z, shared_mem_size, stream, args, NULL);

  if (result == hipSuccess) {
    *is_good_run = true;
  } else {
    // LCOV_EXCL_START
    if (throw_error) {
      CeedCallHip(ceed, result);
    } else {
      const char *message = hipGetErrorName(result);

      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- LAUNCH ERROR DETECTED ----------\n");
      CeedDebug(ceed, "%s\n", message);
      CeedDebug256(ceed, CEED_DEBUG_COLOR_WARNING, "---------- BACKEND MAY FALLBACK ----------\n");
    }
    *is_good_run = false;
    // LCOV_EXCL_STOP
  }
  return CEED_ERROR_SUCCESS;
}

int CeedRunKernelDimShared_Hip(Ceed ceed, hipFunction_t kernel, hipStream_t stream, const int grid_size, const int block_size_x,
                               const int block_size_y, const int block_size_z, const int shared_mem_size, void **args) {
  bool is_good_run = true;

  CeedCallBackend(CeedRunKernelDimSharedCore_Hip(ceed, kernel, stream, grid_size, block_size_x, block_size_y, block_size_z, shared_mem_size, true,
                                                 &is_good_run, args));
  return CEED_ERROR_SUCCESS;
}

int CeedTryRunKernelDimShared_Hip(Ceed ceed, hipFunction_t kernel, hipStream_t stream, const int grid_size, const int block_size_x,
                                  const int block_size_y, const int block_size_z, const int shared_mem_size, bool *is_good_run, void **args) {
  CeedCallBackend(CeedRunKernelDimSharedCore_Hip(ceed, kernel, stream, grid_size, block_size_x, block_size_y, block_size_z, shared_mem_size, false,
                                                 is_good_run, args));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
