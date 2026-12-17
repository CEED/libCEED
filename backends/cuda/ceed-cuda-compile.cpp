// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include "ceed-cuda-compile.h"

#include <ceed.h>
#include <ceed/backend.h>
#include <ceed/jit-tools.h>
#include <ceed/jit-cache.hpp>
#include <ceed/jit-system.hpp>
#include <cuda_runtime.h>
#include <dirent.h>
#include <nvrtc.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "ceed-cuda-common.h"

const char *CeedCudaDir = CEED_CUDA_DIR;

#define CeedChk_Nvrtc(ceed, x)                                                                              \
  do {                                                                                                      \
    nvrtcResult result = static_cast<nvrtcResult>(x);                                                       \
    if (result != NVRTC_SUCCESS) return CeedError((ceed), CEED_ERROR_BACKEND, nvrtcGetErrorString(result)); \
  } while (0)

#define CeedCallNvrtc(ceed, ...)  \
  do {                            \
    int ierr_q_ = __VA_ARGS__;    \
    CeedChk_Nvrtc(ceed, ierr_q_); \
  } while (0)

//------------------------------------------------------------------------------
// Compiler setting helpers
//------------------------------------------------------------------------------
static int CeedGetNvcc_Cuda(Ceed ceed, const char **nvcc_out) {
  Ceed_Cuda           *ceed_data;
  CeedCallSystemResult result;

  CeedCallBackend(CeedGetData(ceed, &ceed_data));

  // First check for user NVCC compiler
  if (!ceed_data->nvcc) {
    const char *user_nvcc;

    CeedCallBackend(CeedGetCudaNvcc(ceed, &user_nvcc));
    CeedDebug(ceed, "Attempting to detect user specified NVCC compiler\nUser NVCC compiler: %s\n", user_nvcc);

    // Check if valid NVCC
    result.is_success = false;
    if (user_nvcc && *user_nvcc != '\0') {
      CeedDebug(ceed, "Checking user NVCC compiler...");
      CeedCallBackend(CeedCallSystemUnchecked(ceed, std::string(user_nvcc) + " --version", "checking user NVCC compiler", result));
    }
    if (result.is_success) {
      CeedDebug(ceed, "User specified NVCC compiler is valid\n");
      CeedCallBackend(CeedStringAllocCopy(user_nvcc, &ceed_data->nvcc));
    } else {
      // LCOV_EXCL_START
      CeedDebug(ceed, "Could not invoke user specified NVCC compiler\n");
      // LCOV_EXCL_STOP
    }
  }
  // Default to nvcc
  if (!ceed_data->nvcc) {
    // LCOV_EXCL_START
    std::string nvcc_default = std::string(CeedCudaDir) + "/bin/nvcc";

    CeedDebug(ceed, "Default NVCC compiler: %s\n", nvcc_default.c_str());
    CeedDebug(ceed, "Checking default NVCC compiler...");
    CeedCallBackend(CeedCallSystemUnchecked(ceed, nvcc_default + " --version", "checking default NVCC compiler", result));
    if (result.is_success) {
      CeedDebug(ceed, "Default NVCC compiler is valid\n");
      CeedCallBackend(CeedStringAllocCopy(nvcc_default.c_str(), &ceed_data->nvcc));
    }
    // LCOV_EXCL_STOP
  }
  *nvcc_out = ceed_data->nvcc;
  return CEED_ERROR_SUCCESS;
}

static int CeedGetLLVMCXX_Cuda(Ceed ceed, const char **cxx_out) {
  Ceed_Cuda           *ceed_data;
  CeedCallSystemResult result;

  CeedCallBackend(CeedGetData(ceed, &ceed_data));
  char *llvm_cxx = ceed_data->llvm_cxx;

  // First check for user LLVM version
  if (!llvm_cxx) {
    const char *user_cxx;

    CeedCallBackend(CeedGetCudaClangCxx(ceed, &user_cxx));
    CeedDebug(ceed, "Attempting to detect user specified LLVM compiler\nUser LLVM compiler: %s\n", user_cxx);

    // Check if valid Clang
    result.is_success = false;
    if (user_cxx && *user_cxx != '\0') {
      CeedDebug(ceed, "Checking user LLVM compiler...");
      CeedCallBackend(CeedCallSystemUnchecked(ceed, std::string(user_cxx) + " --version", "checking user LLVM compiler", result));
    }
    if (result.is_success) {
      CeedDebug(ceed, "User specified LLVM compiler is valid\n");
      CeedCallBackend(CeedStringAllocCopy(user_cxx, &ceed_data->llvm_cxx));
      llvm_cxx = ceed_data->llvm_cxx;
    } else {
      CeedDebug(ceed, "Could not invoke user specified LLVM compiler\n");
    }
  }
  // Next query Rust for LLVM version
  if (!llvm_cxx) {
    const char *rust_toolchain;

    CeedCallBackend(CeedGetCudaRustupToolchain(ceed, &rust_toolchain));
    CeedCallBackend(CeedCallSystemUnchecked(ceed,
                                            "$(find $(rustup run " + std::string(rust_toolchain) +
                                                " rustc --print sysroot) -name llvm-link) --version",
                                            "detect Rust LLVM version", result));

    if (result.is_success) {
      CeedDebug(ceed, "output:\n%s", result.output.c_str());

      auto version_substring_start = result.output.find("LLVM version ");
      if (version_substring_start != std::string::npos) version_substring_start += 13;
      auto version_substring_end = result.output.find(".", version_substring_start);

      if (version_substring_end > version_substring_start && version_substring_start != std::string::npos &&
          version_substring_end != std::string::npos) {
        auto llvm_version_str = result.output.substr(version_substring_start, version_substring_end - version_substring_start);
        CeedDebug(ceed, "Detected Rust LLVM version: %s", llvm_version_str.c_str());
        CeedInt llvm_version = std::stoi(llvm_version_str);
        CeedDebug(ceed, "Detected Rust LLVM version: %d", llvm_version);

        // Check if valid Clang
        std::string rust_cxx = std::string("clang++-") + std::to_string(llvm_version);

        CeedDebug(ceed, "Checking Rust LLVM compiler...");
        CeedCallBackend(CeedCallSystemUnchecked(ceed, std::string(rust_cxx) + " --version", "checking Rust LLVM compiler", result));

        if (result.is_success) {
          // LCOV_EXCL_START
          CeedDebug(ceed, "Detected Rust LLVM compiler: %s\n", rust_cxx.c_str());
          CeedCallBackend(CeedStringAllocCopy(rust_cxx.c_str(), &ceed_data->llvm_cxx));
          llvm_cxx = ceed_data->llvm_cxx;
          // LCOV_EXCL_STOP
        }
      }
      if (!llvm_cxx) CeedDebug(ceed, "Could not invoke detected Rust LLVM compiler\n");
    }
  }
  // Default to clang++
  if (!llvm_cxx) {
    CeedDebug(ceed, "Default LLVM compiler: clang++\n");
    CeedDebug(ceed, "Checking default LLVM compiler...");
    CeedCallBackend(CeedCallSystemUnchecked(ceed, "clang++ --version", "checking default LLVM compiler", result));
    if (result.is_success) {
      CeedCallBackend(CeedStringAllocCopy("clang++", &ceed_data->llvm_cxx));
      llvm_cxx = ceed_data->llvm_cxx;
    }
  }
  *cxx_out = llvm_cxx;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Build array of JIT flags
//------------------------------------------------------------------------------
static inline int CeedJitGetOpts_NVRTC(Ceed ceed, const char ***opts, int *num_opts) {
  bool warn_double = false;

#ifdef CEED_SCALAR_IS_FP32
  CeedCallBackend(CeedGetCudaErrorOnDoublePrecisionUse(ceed, &warn_double));
#endif
  // NVRTC only emits SASS, and so runs ptxas, since CUDA 11.1
  warn_double    = warn_double && CUDA_VERSION >= 11010;
  int opts_count = (warn_double ? 7 : 3) + (CeedDebugFlag(ceed) ? 1 : 0);

  // Standard options
  CeedCallBackend(CeedCalloc(opts_count, opts));
  CeedCallBackend(CeedStringAllocCopy("-default-device", (char **)&(*opts)[0]));
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallCuda(ceed, cudaGetDeviceProperties(&prop, ceed_data->device_id));
    std::string arch_arg =
#if CUDA_VERSION >= 11010
        // NVRTC used to support only virtual architectures through the option
        // -arch, since it was only emitting PTX. It will now support actual
        // architectures as well to emit SASS.
        // https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#dynamic-code-generation
        "-arch=sm_"
#else
        "-arch=compute_"
#endif
        + std::to_string(prop.major) + std::to_string(prop.minor);

    CeedCallBackend(CeedStringAllocCopy(arch_arg.c_str(), (char **)&(*opts)[1]));
  }
  CeedCallBackend(CeedStringAllocCopy("-Dint32_t=int", (char **)&(*opts)[2]));
  // In single precision, a double precision instruction in a kernel is a compile error
  if (warn_double) {
    CeedCallBackend(CeedStringAllocCopy("-Xptxas", (char **)&(*opts)[3]));
    CeedCallBackend(CeedStringAllocCopy("-Werror", (char **)&(*opts)[4]));
    CeedCallBackend(CeedStringAllocCopy("-Xptxas", (char **)&(*opts)[5]));
    CeedCallBackend(CeedStringAllocCopy("--warn-on-double-precision-use", (char **)&(*opts)[6]));
  }
  if (CeedDebugFlag(ceed)) CeedCallBackend(CeedStringAllocCopy("-G", (char **)&(*opts)[opts_count - 1]));
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

static inline int CeedJitGetOpts_NVCC(Ceed ceed, const char ***opts, int *num_opts) {
  int opts_count = 2 + (CeedDebugFlag(ceed) ? 1 : 0);

  // Standard options
  CeedCallBackend(CeedCalloc(opts_count, opts));
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallCuda(ceed, cudaGetDeviceProperties(&prop, ceed_data->device_id));
    std::string arch_arg =
#if CUDA_VERSION >= 11010
        // NVRTC used to support only virtual architectures through the option
        // -arch, since it was only emitting PTX. It will now support actual
        // architectures as well to emit SASS.
        // https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#dynamic-code-generation
        "-arch=sm_"
#else
        "-arch=compute_"
#endif
        + std::to_string(prop.major) + std::to_string(prop.minor);

    CeedCallBackend(CeedStringAllocCopy(arch_arg.c_str(), (char **)&(*opts)[0]));
  }
  CeedCallBackend(CeedStringAllocCopy("-Dint32_t=int", (char **)&(*opts)[1]));
  if (CeedDebugFlag(ceed)) CeedCallBackend(CeedStringAllocCopy("-G", (char **)&(*opts)[2]));
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

static inline int CeedJitGetOpts_LLVM(Ceed ceed, const char ***opts, int *num_opts) {
  int opts_count = 4;

  // Standard options
  CeedCallBackend(CeedCalloc(opts_count, opts));
  {
    std::string cuda_path_arg = "--cuda-path=" + std::string(CeedCudaDir);

    CeedCallBackend(CeedStringAllocCopy(cuda_path_arg.c_str(), (char **)&(*opts)[0]));
  }
  CeedCallBackend(CeedStringAllocCopy("-flto=thin", (char **)&(*opts)[1]));
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallCuda(ceed, cudaGetDeviceProperties(&prop, ceed_data->device_id));
    std::string arch_arg = "--cuda-gpu-arch=sm_" + std::to_string(prop.major) + std::to_string(prop.minor);

    CeedCallBackend(CeedStringAllocCopy(arch_arg.c_str(), (char **)&(*opts)[2]));
  }
  CeedCallBackend(CeedStringAllocCopy("--cuda-device-only", (char **)&(*opts)[3]));
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

static inline int CeedJitGetOpts_Clang(Ceed ceed, const char ***opts, int *num_opts) {
  int opts_count = 5;

  // Standard options
  CeedCallBackend(CeedCalloc(opts_count, opts));
  {
    std::string cuda_path_arg = "--cuda-path=" + std::string(CeedCudaDir);

    CeedCallBackend(CeedStringAllocCopy(cuda_path_arg.c_str(), (char **)&(*opts)[0]));
  }
  CeedCallBackend(CeedStringAllocCopy(CeedDebugFlag(ceed) ? "-g" : "-DNDEBUG", (char **)&(*opts)[1]));
  {
    Ceed_Cuda            *ceed_data;
    struct cudaDeviceProp prop;

    CeedCallBackend(CeedGetData(ceed, &ceed_data));
    CeedCallCuda(ceed, cudaGetDeviceProperties(&prop, ceed_data->device_id));
    std::string arch_arg = "--cuda-gpu-arch=sm_" + std::to_string(prop.major) + std::to_string(prop.minor);

    CeedCallBackend(CeedStringAllocCopy(arch_arg.c_str(), (char **)&(*opts)[2]));
  }
  CeedCallBackend(CeedStringAllocCopy("--cuda-device-only", (char **)&(*opts)[3]));
  CeedCallBackend(CeedStringAllocCopy("-O3", (char **)&(*opts)[4]));
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

static inline int CeedJitGetAdditionalOpts_Ceed(Ceed ceed, const char ***opts, int *num_opts) {
  int opts_count = *num_opts + 1;

  CeedCallBackend(CeedRealloc(opts_count, opts));
  CeedCallBackend(CeedStringAllocCopy("-DCEED_RUNNING_JIT_PASS=1", (char **)&(*opts)[opts_count - 1]));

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
  // User flags, last so that they take precedence
  {
    const char *jit_flags;

    CeedCallBackend(CeedGetCudaJitFlags(ceed, &jit_flags));
    if (jit_flags) {
      std::istringstream flags_stream(jit_flags);
      std::string        flag;

      // NVRTC requires each flag to be a separate option
      // Note: flags are split on whitespace, so quoted arguments and escaped spaces are not supported
      while (flags_stream >> flag) {
        CeedCallBackend(CeedRealloc(opts_count + 1, opts));
        CeedCallBackend(CeedStringAllocCopy(flag.c_str(), (char **)&(*opts)[opts_count]));
        opts_count++;
      }
    }
  }
  *num_opts = opts_count;
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Compile CUDA kernel
//------------------------------------------------------------------------------
using std::ifstream;
using std::ofstream;
using std::ostringstream;

// NVRTC compiler driver
static int CeedCompileCore_Cuda_NVRTC(Ceed ceed, const std::string &source, const std::string &name, const bool throw_error, bool *is_compile_good,
                                      CUmodule *module) {
  const char      **opts;
  int               num_opts;
  std::string       extension;
  std::stringstream code(source, std::ios_base::in | std::ios_base::out | std::ios_base::ate);
  nvrtcProgram      prog;

#if CUDA_VERSION >= 11010
  extension = "cubin";
#else
  extension = "ptx";
#endif

  // Get compile options
  CeedCallBackend(CeedJitGetOpts_NVRTC(ceed, &opts, &num_opts));
  CeedCallBackend(CeedJitGetAdditionalOpts_Ceed(ceed, &opts, &num_opts));

  // Add flags to source
  code << "\n";
  code << "volatile const char *__ceed_compile_options[] = {\n";
  for (CeedInt i = 0; i < num_opts; i++) {
    code << "  \"" << opts[i] << "\",\n";
  }
  code << "};\n";
  code << "volatile const char *__cuda_version = \"" CEED_STRINGIFY(CUDA_VERSION) "\";\n";

  int major, minor;

  CeedCallNvrtc(ceed, nvrtcVersion(&major, &minor));
  code << "volatile const char *__nvrtc_version = \"" << major << "." << minor << "\";\n";

  std::string code_str = code.str();
  std::string ptx_path;
  std::size_t source_hash;

  // Write to disk in debug mode
  if (CeedDebugFlag(ceed)) CeedCallBackend(CeedJitCacheWriteSource(ceed, code_str, name, "cu"));

  // Check for in-memory/disk cache
  {
    const std::vector<char> *binary = NULL;

    CeedCall(CeedJitCacheFindHot(ceed, code_str, &binary, &source_hash));

    // Check disk cache
    if (!binary) {
      CeedCallSystemResult result;
      const char          *nvcc;

      CeedCallBackend(CeedGetNvcc_Cuda(ceed, &nvcc));

      // Check if identical file has been compiled
      if (nvcc) {
        // Get NVCC opts
        const char **nvcc_opts;
        int          num_nvcc_opts;
        std::string  nvcc_opts_str = " ";

        CeedCallBackend(CeedJitGetOpts_NVCC(ceed, &nvcc_opts, &num_nvcc_opts));
        CeedCallBackend(CeedJitGetAdditionalOpts_Ceed(ceed, &nvcc_opts, &num_nvcc_opts));
        for (CeedInt i = 0; i < num_nvcc_opts; i++) nvcc_opts_str += std::string(nvcc_opts[i]) + " ";

        // -E: preprocess only
        // -P: exclude line info (needed to support different filenames)
        // -x c++: don't include cuda_runtime.h (instead use cuda version as tracker)
        CeedCallSystemResult result;
        std::string          command = std::string(nvcc) + nvcc_opts_str + " -x c++ -E --compiler-options=-P - -o -";

        CeedCallBackend(CeedCallSystem(ceed, command, "JiT preprocess function source into memory", code_str, result));
        for (CeedInt i = 0; i < num_nvcc_opts; i++) CeedCallBackend(CeedFree(&nvcc_opts[i]));
        CeedCallBackend(CeedFree(&nvcc_opts));

        // Search cache with preprocessed source
        CeedCallBackend(CeedJitCacheFind(ceed, source_hash, result.output, name, extension, ptx_path, &binary));
      }
    }
    if (binary) {
      // Load module from final PTX
      int load_result = cuModuleLoadData(module, binary->data());

      if (load_result == 0) {
        for (CeedInt i = 0; i < num_opts; i++) CeedCallBackend(CeedFree(&opts[i]));
        CeedCallBackend(CeedFree(&opts));
        *is_compile_good = true;
        return CEED_ERROR_SUCCESS;
      }
      // if failed to load, the cached binary must be bad
      // we need to recompile and update it
      CeedCallBackend(CeedJitCacheInvalidate(ceed, source_hash, ptx_path));
    }
  }

  // Fallback to building the binary
  CeedCallNvrtc(ceed, nvrtcCreateProgram(&prog, code_str.c_str(), NULL, 0, NULL, NULL));

  // Compile kernel
  if (CeedDebugFlag(ceed)) {
    // LCOV_EXCL_START
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- ATTEMPTING TO COMPILE JIT SOURCE ----------\n");
    CeedDebug(ceed, "Name:\n  %s\n", name.c_str());
    CeedDebug(ceed, "Source:\n%s\n", code.str().c_str());
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JIT SOURCE ----------\n");
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- JiT COMPILER OPTIONS ----------\n");
    for (CeedInt i = 0; i < num_opts; i++) CeedDebug(ceed, "Option %d: %s", i, opts[i]);
    CeedDebug(ceed, "");
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JiT COMPILER OPTIONS ----------\n");
    // LCOV_EXCL_STOP
  }
  nvrtcResult result = nvrtcCompileProgram(prog, num_opts, opts);

  for (CeedInt i = 0; i < num_opts; i++) CeedCallBackend(CeedFree(&opts[i]));
  CeedCallBackend(CeedFree(&opts));

  *is_compile_good = result == NVRTC_SUCCESS;
  if (!*is_compile_good) {
    // LCOV_EXCL_START
    char  *log;
    size_t log_size;
    bool   should_error_on_failure;

    CeedCallNvrtc(ceed, nvrtcGetProgramLogSize(prog, &log_size));
    CeedCallBackend(CeedMalloc(log_size, &log));
    CeedCallNvrtc(ceed, nvrtcGetProgramLog(prog, log));
    CeedCallBackend(CeedGetJitErrorOnFailure(ceed, &should_error_on_failure));
    if (throw_error || should_error_on_failure) {
      return CeedError(ceed, CEED_ERROR_BACKEND, "%s\n%s", nvrtcGetErrorString(result), log);
    } else {
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- COMPILE ERROR DETECTED ----------\n");
      CeedDebug(ceed, "Error: %s\nCompile log:\n%s\n", nvrtcGetErrorString(result), log);
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- BACKEND MAY FALLBACK ----------\n");
      CeedCallBackend(CeedFree(&log));
      CeedCallNvrtc(ceed, nvrtcDestroyProgram(&prog));
      return CEED_ERROR_SUCCESS;
    }
    // LCOV_EXCL_STOP
  }

  std::vector<char> ptx;
  std::size_t       ptx_size;

#if CUDA_VERSION >= 11010
  CeedCallNvrtc(ceed, nvrtcGetCUBINSize(prog, &ptx_size));
  ptx.resize(ptx_size);
  CeedCallNvrtc(ceed, nvrtcGetCUBIN(prog, ptx.data()));
#else
  CeedCallNvrtc(ceed, nvrtcGetPTXSize(prog, &ptx_size));
  ptx.resize(ptx_size);
  CeedCallNvrtc(ceed, nvrtcGetPTX(prog, ptx.data()));
#endif
  CeedCallNvrtc(ceed, nvrtcDestroyProgram(&prog));
  CeedCallCuda(ceed, cuModuleLoadData(module, ptx.data()));
  // Update cache
  CeedCallBackend(CeedJitCacheSet(ceed, source_hash, ptx_path, std::move(ptx)));
  return CEED_ERROR_SUCCESS;
}

// CUDA-Clang compiler driver
static int CeedCompileCore_Cuda_Clang(Ceed ceed, const std::string &source, const std::string &name, const bool throw_error, bool *is_compile_good,
                                      CUmodule *module) {
  struct cudaDeviceProp    prop;
  std::string              filename_ptx;
  std::stringstream        code(source, std::ios_base::in | std::ios_base::out | std::ios_base::ate);
  const char              *rust_toolchain;
  const char             **rust_source_dirs     = nullptr;
  int                      num_rust_source_dirs = 0;
  std::vector<std::string> rust_dirs;
  std::string              toolchain;
  CeedCallSystemResult     result;

  // Get rust crate directories
  CeedCallBackend(CeedGetRustSourceRoots(ceed, &num_rust_source_dirs, &rust_source_dirs));
  for (CeedInt i = 0; i < num_rust_source_dirs; i++) {
    rust_dirs.push_back(rust_source_dirs[i]);
  }
  CeedCallBackend(CeedRestoreRustSourceRoots(ceed, &rust_source_dirs));
  CeedCallBackend(CeedGetCudaRustupToolchain(ceed, &rust_toolchain));

  // Compile Rust crate(s) needed
  for (CeedInt i = 0; i < num_rust_source_dirs; i++) {
    std::string command = "cargo +" + std::string(rust_toolchain) + " build --release --target nvptx64-nvidia-cuda --config " + rust_dirs[i] +
                          "/.cargo/config.toml --manifest-path " + rust_dirs[i] + "/Cargo.toml";
    CeedCallBackend(CeedCallSystem(ceed, command, "build Rust crate", result));
  }

  // Get Clang version
  Ceed_Cuda *ceed_data;

  CeedCallBackend(CeedGetData(ceed, &ceed_data));
  const char *llvm_cxx;

  CeedCallBackend(CeedGetLLVMCXX_Cuda(ceed, &llvm_cxx));
  if (!llvm_cxx) {
    // LCOV_EXCL_START
    *is_compile_good = false;
    if (throw_error) {
      return CeedError(ceed, CEED_ERROR_BACKEND, "Failed to find LLVM compiler");
    } else {
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- COMPILE ERROR DETECTED ----------\n");
      CeedDebug(ceed, "Error: Failed to find LLVM compiler");
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- BACKEND MAY FALLBACK ----------\n");
      return CEED_ERROR_SUCCESS;
    }
    // LCOV_EXCL_STOP
  }

  std::string opts_str = " ";
  {
    const char **opts;
    int          num_opts;

    // Get compile options
    if (rust_dirs.size() > 0) {
      CeedCallBackend(CeedJitGetOpts_LLVM(ceed, &opts, &num_opts));
    } else {
      CeedCallBackend(CeedJitGetOpts_Clang(ceed, &opts, &num_opts));
    }
    CeedCallBackend(CeedJitGetAdditionalOpts_Ceed(ceed, &opts, &num_opts));
    for (CeedInt i = 0; i < num_opts; i++) opts_str += std::string(opts[i]) + " ";
    // Add flags to source
    code << "\n";
    code << "volatile const char *__ceed_compile_options[] = {\n";
    for (CeedInt i = 0; i < num_opts; i++) {
      code << "  \"" << opts[i] << "\",\n";
    }
    code << "};\n";
    for (CeedInt i = 0; i < num_opts; i++) CeedCallBackend(CeedFree(&opts[i]));
    CeedCallBackend(CeedFree(&opts));
  }
  // Add cuda version to source
  code << "volatile const char *__cuda_version = \"" CEED_STRINGIFY(CUDA_VERSION) "\";\n";
  code << "\n";
  // Add rust source roots, if any, to source
  code << "volatile const char *__ceed_rust_source_roots[] = {\n";
  for (const std::string &root : rust_dirs) {
    code << "  \"" << root << "\",\n";
  }
  code << "};\n";

  CeedCallBackend(CeedCallSystemUnchecked(ceed, std::string(llvm_cxx) + " --version", "getting LLVM version string", result));
  std::replace(result.output.begin(), result.output.end(), '\n', ' ');
  code << "volatile const char *__llvm_version = \"" << result.output << "\";\n";

  std::string code_str = code.str();
  std::string ptx_path;
  std::size_t source_hash;
  std::string extension = rust_dirs.size() > 0 ? "clang.ptx" : "clang.cubin";

  if (CeedDebugFlag(ceed)) CeedCallBackend(CeedJitCacheWriteSource(ceed, code_str, name, "clang.cu"));
  // Check for in-memory/disk cache
  {
    const std::vector<char> *binary = NULL;

    CeedCall(CeedJitCacheFindHot(ceed, code_str, &binary, &source_hash));

    // Check disk cache
    if (!binary) {
      // Check if identical file has been compiled
      // -E: preprocess only
      // -P: exclude line info (needed to support different filenames)
      // -x c++: don't include cuda_runtime.h (instead use cuda version as tracker)
      CeedCallSystemResult result;
      std::string          command = std::string(llvm_cxx) + opts_str + "-x c++ -E -P - -o -";

      CeedCallBackend(CeedCallSystem(ceed, command, "JiT preprocess function source into memory", code_str, result));

      // Search cache with preprocessed source
      CeedCallBackend(CeedJitCacheFind(ceed, source_hash, result.output, name, extension, ptx_path, &binary));
    }
    if (binary) {
      // Load module from final PTX
      int load_result = cuModuleLoadData(module, binary->data());

      if (load_result == 0) {
        *is_compile_good = true;
        return CEED_ERROR_SUCCESS;
      }
      // if failed to load, the cached binary must be bad
      // we need to recompile and update it
      CeedCallBackend(CeedJitCacheInvalidate(ceed, source_hash, ptx_path));
    }
  }

  if (CeedDebugFlag(ceed)) {
    // LCOV_EXCL_START
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- ATTEMPTING TO COMPILE JIT SOURCE ----------\n");
    CeedDebug(ceed, "Name:\n  %s\n", name.c_str());
    CeedDebug(ceed, "Source:\n%s\n", code.str().c_str());
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JIT SOURCE ----------\n");
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- JiT COMPILER OPTIONS ----------\n");
    CeedDebug(ceed, "%s", opts_str.c_str());
    CeedDebug(ceed, "");
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- END OF JiT COMPILER OPTIONS ----------\n");
    // LCOV_EXCL_STOP
  }

  CeedCallCuda(ceed, cudaGetDeviceProperties(&prop, ceed_data->device_id));

  std::vector<char> binary;

  // Compile wrapper kernel
  if (rust_dirs.size() > 0) {
    // Compile using Rust toolchain to enable LTO
    std::string command = std::string(llvm_cxx) + opts_str + " -emit-llvm -x cuda -S - -o -";

    CeedCallBackend(CeedCallSystem(ceed, command, "JiT kernel source", code_str, result));

    // Find Rust's llvm-link tool and run it
    command = "$(find $(rustup run " + std::string(rust_toolchain) +
              " rustc --print sysroot) -name llvm-link) - --ignore-non-bitcode --internalize --only-needed -S ";
    // Searches for .a files in Rust directory
    // Note: Rust crate names may not match the folder they are in
    // TODO: If libCEED switches to c++17, use std::filesystem here
    for (CeedInt i = 0; i < num_rust_source_dirs; i++) {
      std::string dir = rust_dirs[i] + "/target/nvptx64-nvidia-cuda/release";
      DIR        *dp  = opendir(dir.c_str());

      CeedCheck(dp != nullptr, ceed, CEED_ERROR_BACKEND, "Could not open directory: %s", dir.c_str());
      struct dirent *entry;

      // Find files ending in .a
      while ((entry = readdir(dp)) != nullptr) {
        std::string filename(entry->d_name);

        if (filename.size() >= 2 && filename.substr(filename.size() - 2) == ".a") {
          command += dir + "/" + filename + " ";
        }
      }
      closedir(dp);
    }
    command += "-o -";

    // Link, optimize, and compile final CUDA kernel
    CeedCallBackend(CeedCallSystem(ceed, command, "link C and Rust source", result.output, result));
    command = "$(find $(rustup run " + std::string(rust_toolchain) + " rustc --print sysroot) -name opt) --passes internalize,inline - -o - ";
    CeedCallBackend(CeedCallSystem(ceed, command, "Optimize linked C and Rust source", result.output, result));
    command = "$(find $(rustup run " + std::string(rust_toolchain) + " rustc --print sysroot) -name llc) -O3 -march=nvptx64 -mcpu=sm_" +
              std::to_string(prop.major) + std::to_string(prop.minor) + " - -o -";
    CeedCallBackend(CeedCallSystem(ceed, command, "compile final CUDA kernel to PTX", result.output, result));

    // Store compiled PTX with NULL termination
    binary = std::vector<char>{result.output.begin(), result.output.end()};
    binary.emplace_back('\0');
  } else {
    // Avoid extra syscalls (and rust dependency) and just compile single source directly to CUBIN
    std::string   temp_filename;
    std::uint64_t hash;

    CeedCallBackend(ceed::internal::CeedJitCacheFileGetParts(ptx_path, &hash, NULL, NULL));
    CeedCallBackend(CeedJitCacheGetTemporaryPath(ceed, hash, name, extension, temp_filename));
    std::string command = std::string(llvm_cxx) + opts_str + "-x cuda -c - -o " + temp_filename;

    CeedCallBackend(CeedCallSystem(ceed, command, "Compile CUDA module to CUBIN", code_str, result));

    // Read compiled CUBIN
    ifstream ptxfile(temp_filename, std::ios::binary);
    binary = std::vector<char>{std::istreambuf_iterator<char>(ptxfile), {}};

    // Remove temporary file
    int err = errno;

    unlink(temp_filename.c_str());
    errno = err;
  }

  // Load module from final PTX
  CUresult load_result = cuModuleLoadData(module, binary.data());

  *is_compile_good = load_result == CUDA_SUCCESS;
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
  CeedCallBackend(CeedJitCacheSet(ceed, source_hash, ptx_path, std::move(binary)));
  return CEED_ERROR_SUCCESS;
}

static int CeedCompileCore_Cuda(Ceed ceed, const char *source, const char *name, const bool throw_error, bool *is_compile_good, CUmodule *module,
                                const CeedInt num_defines, va_list args) {
  bool               using_clang;
  std::ostringstream code;

  // Make sure a Context exists for nvrtc
  cudaFree(0);

  CeedCallBackend(CeedGetCudaUseClang(ceed, &using_clang));
  CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS,
               using_clang ? "Compiling CUDA with Clang backend (with Rust QFunction support)"
                           : "Compiling CUDA with NVRTC backend (without Rust QFunction support)."
                             "\nTo use the Clang backend, set the environment variable CEED_USE_CLANG_CUDA=1"
                             " or CEED_CLANG_CUDA_CXX=my_clang++");

  // Get kernel specific options, such as kernel constants
  if (num_defines > 0) {
    char *name;
    int   val;

    for (int i = 0; i < num_defines; i++) {
      name = va_arg(args, char *);
      val  = va_arg(args, int);
      code << "#define " << name << " " << val << "\n\n";
    }
  }

  // Standard libCEED definitions for CUDA backends
  code << "#include <ceed/jit-source/cuda/cuda-jit.h>\n\n";

  // Add string source argument provided in call
  code << source;

  if (using_clang) {
    CeedCallBackend(CeedCompileCore_Cuda_Clang(ceed, code.str(), name, throw_error, is_compile_good, module));
  } else {
    CeedCallBackend(CeedCompileCore_Cuda_NVRTC(ceed, code.str(), name, throw_error, is_compile_good, module));
  }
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

int CeedBuildArrayConstantSize_Cuda(Ceed ceed, const char *name, CeedInt length, const CeedSize *array, char **line) {
  std::ostringstream code;

  code << "constexpr CeedSize " << name << "[" << length << "] = " << CeedArrayView<CeedSize>(array, length) << ";";
  CeedCallBackend(CeedStringAllocCopy(code.str().c_str(), line));
  return CEED_ERROR_SUCCESS;
}

int CeedCompile_Cuda(Ceed ceed, const char *source, const char *name, CUmodule *module, const CeedInt num_defines, ...) {
  bool    is_compile_good = true;
  va_list args;

  va_start(args, num_defines);
  const CeedInt ierr = CeedCompileCore_Cuda(ceed, source, name, true, &is_compile_good, module, num_defines, args);

  va_end(args);
  CeedCallBackend(ierr);
  return CEED_ERROR_SUCCESS;
}

int CeedTryCompile_Cuda(Ceed ceed, const char *source, const char *name, bool *is_compile_good, CUmodule *module, const CeedInt num_defines, ...) {
  va_list args;

  va_start(args, num_defines);
  const CeedInt ierr = CeedCompileCore_Cuda(ceed, source, name, false, is_compile_good, module, num_defines, args);

  va_end(args);
  CeedCallBackend(ierr);
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Get CUDA kernel
//------------------------------------------------------------------------------
int CeedGetKernel_Cuda(Ceed ceed, CUmodule module, const char *name, CUfunction *kernel) {
  CeedCallCuda(ceed, cuModuleGetFunction(kernel, module, name));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run CUDA kernel with block size selected automatically based on the kernel
//     (which may use enough registers to require a smaller block size than the
//      hardware is capable)
//------------------------------------------------------------------------------
int CeedRunKernelAutoblockCuda(Ceed ceed, CUfunction kernel, size_t points, void **args) {
  int min_grid_size, max_block_size;

  CeedCallCuda(ceed, cuOccupancyMaxPotentialBlockSize(&min_grid_size, &max_block_size, kernel, NULL, 0, 0x10000));
  CeedCallBackend(CeedRunKernel_Cuda(ceed, kernel, CeedDivUpInt(points, max_block_size), max_block_size, args));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run CUDA kernel
//------------------------------------------------------------------------------
int CeedRunKernel_Cuda(Ceed ceed, CUfunction kernel, const int grid_size, const int block_size, void **args) {
  CeedCallBackend(CeedRunKernelDimShared_Cuda(ceed, kernel, NULL, grid_size, block_size, 1, 1, 0, args));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run CUDA kernel for spatial dimension
//------------------------------------------------------------------------------
int CeedRunKernelDim_Cuda(Ceed ceed, CUfunction kernel, const int grid_size, const int block_size_x, const int block_size_y, const int block_size_z,
                          void **args) {
  CeedCallBackend(CeedRunKernelDimShared_Cuda(ceed, kernel, NULL, grid_size, block_size_x, block_size_y, block_size_z, 0, args));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
// Run CUDA kernel for spatial dimension with shared memory
//------------------------------------------------------------------------------
static int CeedRunKernelDimSharedCore_Cuda(Ceed ceed, CUfunction kernel, CUstream stream, const int grid_size, const int block_size_x,
                                           const int block_size_y, const int block_size_z, const int shared_mem_size, const bool throw_error,
                                           bool *is_good_run, void **args) {
#if CUDA_VERSION >= 9000
  cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_mem_size);
#endif
  CUresult result = cuLaunchKernel(kernel, grid_size, 1, 1, block_size_x, block_size_y, block_size_z, shared_mem_size, stream, args, NULL);

  if (result == CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES) {
    // LCOV_EXCL_START
    int max_threads_per_block, shared_size_bytes, num_regs;

    cuFuncGetAttribute(&max_threads_per_block, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel);
    cuFuncGetAttribute(&shared_size_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel);
    cuFuncGetAttribute(&num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel);
    if (throw_error) {
      return CeedError(ceed, CEED_ERROR_BACKEND,
                       "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: max_threads_per_block %d on block size (%d,%d,%d), shared_size %d, num_regs %d",
                       max_threads_per_block, block_size_x, block_size_y, block_size_z, shared_size_bytes, num_regs);
    } else {
      CeedDebug256(ceed, CEED_DEBUG_COLOR_ERROR, "---------- LAUNCH ERROR DETECTED ----------\n");
      CeedDebug(ceed, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: max_threads_per_block %d on block size (%d,%d,%d), shared_size %d, num_regs %d\n",
                max_threads_per_block, block_size_x, block_size_y, block_size_z, shared_size_bytes, num_regs);
      CeedDebug256(ceed, CEED_DEBUG_COLOR_WARNING, "---------- BACKEND MAY FALLBACK ----------\n");
    }
    *is_good_run = false;
    // LCOV_EXCL_STOP
  } else {
    CeedChk_Cu(ceed, result);
  }
  return CEED_ERROR_SUCCESS;
}

int CeedRunKernelDimShared_Cuda(Ceed ceed, CUfunction kernel, CUstream stream, const int grid_size, const int block_size_x, const int block_size_y,
                                const int block_size_z, const int shared_mem_size, void **args) {
  bool is_good_run = true;

  CeedCallBackend(CeedRunKernelDimSharedCore_Cuda(ceed, kernel, stream, grid_size, block_size_x, block_size_y, block_size_z, shared_mem_size, true,
                                                  &is_good_run, args));
  return CEED_ERROR_SUCCESS;
}

int CeedTryRunKernelDimShared_Cuda(Ceed ceed, CUfunction kernel, CUstream stream, const int grid_size, const int block_size_x, const int block_size_y,
                                   const int block_size_z, const int shared_mem_size, bool *is_good_run, void **args) {
  CeedCallBackend(CeedRunKernelDimSharedCore_Cuda(ceed, kernel, stream, grid_size, block_size_x, block_size_y, block_size_z, shared_mem_size, false,
                                                  is_good_run, args));
  return CEED_ERROR_SUCCESS;
}

//------------------------------------------------------------------------------
