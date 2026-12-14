/// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
/// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
///
/// SPDX-License-Identifier: BSD-2-Clause
///
/// This file is part of CEED:  http://github.com/ceed

/// @file
/// Header for declaring environment variables used by libCEED.
// No #pragma once because this file will be included twice to generate the necessary function declarations/definitions

#if defined(CEED_ENV_FLAG) && defined(CEED_ENV_STRING)
#ifndef CEED_ENV_ONLY_FLAG
#define UNSET_ONLY_FLAG
#define CEED_ENV_ONLY_FLAG(suffix, default, ...) CEED_ENV_FLAG(suffix, default, ##__VA_ARGS__)
#endif
#ifndef CEED_ENV_ONLY_STRING
#define UNSET_ONLY_STRING
#define CEED_ENV_ONLY_STRING(suffix, default, ...) CEED_ENV_STRING(suffix, default, ##__VA_ARGS__)
#endif

// Common environment variables
CEED_ENV_ONLY_FLAG(EnableDebug, false, "CEED_DEBUG", "DEBUG", "DBG")
CEED_ENV_ONLY_STRING(ErrorHandler, "abort", "CEED_ERROR_HANDLER")

// JiT Cache Dir
CEED_ENV_STRING(CacheBaseDir, "$HOME/.cache", "CEED_CACHE_BASE_DIR", "XDG_CACHE_HOME")

// Error if JiT compiler not found or compilation error
CEED_ENV_FLAG(JitErrorOnFailure, false, "CEED_JIT_ERROR_ON_FAILURE")

// CPU JiT backend
CEED_ENV_STRING(CpuJitCxx, CEED_STRINGIFY(CEED_CPU_JIT_CXX), "CEED_CPU_JIT_CXX")
CEED_ENV_STRING(CpuJitOpt, CEED_STRINGIFY(CEED_CPU_JIT_OPT), "CEED_CPU_JIT_OPT")

// CUDA backends
CEED_ENV_STRING(CudaNvcc, CEED_STRINGIFY(CEED_NVCC), "CEED_NVCC")

// HIP backends
CEED_ENV_STRING(Hipcc, CEED_STRINGIFY(CEED_HIPCC), "CEED_HIPCC")

// Tensor contraction even-odd decomposition
CEED_ENV_FLAG(ContractUseEvenOdd, false, "CEED_CONTRACT_USE_EVEN_ODD")

// CeedOperatorApply overwrites its active output where supported; disable for binary-equivalent benchmarking
CEED_ENV_FLAG(OperatorOverwriteOutput, true, "CEED_OPERATOR_OVERWRITE_OUTPUT")

// HIP backend environment variables
CEED_ENV_ONLY_FLAG(HipHsaXnack, false, "HSA_XNACK")
CEED_ENV_STRING(HipJitFlags, NULL, "CEED_HIP_JIT_FLAGS")

// CUDA backend environment variables
CEED_ENV_FLAG(CudaEnableGraph, true, "CEED_CUDA_ENABLE_GRAPH", "CEED_ENABLE_CUDA_GRAPH")
CEED_ENV_FLAG(CudaErrorOnDoublePrecisionUse, false, "CEED_CUDA_ERROR_ON_DOUBLE_PRECISION_USE", "CEED_CUDA_ERR_ON_DOUBLE")
CEED_ENV_FLAG(CudaUseClang, false, "CEED_CUDA_USE_CLANG", "CEED_USE_CLANG_CUDA")
CEED_ENV_STRING(CudaClangCxx, NULL, "CEED_CUDA_CLANG_CXX", "CEED_CLANG_CUDA_CXX")
CEED_ENV_STRING(CudaJitFlags, NULL, "CEED_CUDA_JIT_FLAGS")
CEED_ENV_STRING(CudaRustupToolchain, "nightly", "CEED_CUDA_RUSTUP_TOOLCHAIN", "RUSTUP_TOOLCHAIN")

#ifdef UNSET_ONLY_FLAG
#undef CEED_ENV_ONLY_FLAG
#undef UNSET_ONLY_FLAG
#endif
#ifdef UNSET_ONLY_STRING
#undef CEED_ENV_ONLY_STRING
#undef UNSET_ONLY_STRING
#endif
#endif
