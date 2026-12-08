// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

/// @file
/// Internal header for the caches of the NVRTC and hipRTC JiT compilations of the CUDA and HIP backends
#pragma once

#include <ceed/backend.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>

// In internal namespace to avoid polluting files that include this
namespace ceed {
namespace internal {

// State for the in-memory cache
struct JitCacheState {
  std::mutex                                                                  mutex;
  std::unordered_map<std::uint64_t, std::shared_ptr<const std::vector<char>>> binaries;
  std::unordered_map<std::uint64_t, std::uint64_t>                            hot_to_disk;  // hash of source -> hash of preprocessed source
};

// The state has static linkage, so it outlives any use of the binaries but gets cleaned up automatically at exit
CEED_VISIBILITY(hidden) inline JitCacheState &CeedGetJitCacheState() {
  static JitCacheState state{};
  return state;
}

/**
  @brief Get the thread ID of the current running thread, portably across threading implementations

  @return A unique identifier for the current thread
**/
CEED_VISIBILITY(hidden) inline std::uint32_t CeedGetThreadId() {
  // counter is initialized once, then id is computed atomically
  // no promises about thread ordering, just that each new thread call will be unique
  static std::atomic<std::uint32_t> counter{0};
  // thread_local is like static, but for a single thread lifetime
  thread_local const std::uint32_t id = counter.fetch_add(1, std::memory_order_relaxed);
  return id;
}

/**
  @brief Hash data using the 64-bit FNV-1a hash algorithm

  @param[in] data Buffer of data (type agnostic)
  @param[in] len  Size of buffer in bytes

  @note This is needed because std::hash does not have to be deterministic (thanks C++)

  @return Computed hash value
**/
inline std::uint64_t CeedHash(const void *data, std::size_t len) {
  // FNV offset basis
  std::uint64_t        hash  = 14695981039346656037ULL;
  const unsigned char *bytes = static_cast<const unsigned char *>(data);
  for (std::size_t i = 0; i < len; ++i) {
    hash ^= static_cast<std::uint64_t>(bytes[i]);
    // FNV prime
    hash *= 1099511628211ULL;
  }
  return hash;
}

/**
  @brief Hash string using the 64-bit FNV-1a hash algorithm

  @param[in] string Buffer of data, stored in a string

  @note This is needed because std::hash does not have to be deterministic (thanks C++)

  @return Computed hash value
**/
inline std::uint64_t CeedHash(const std::string &string) { return CeedHash(string.data(), string.length()); }

/**
  @brief Parse a cache filename

  @param[in]  filename  Filename to parse
  @param[out] hash      Hash of preprocessed source
  @param[out] kernel    Kernel name
  @param[out] extension File extension

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheFileGetParts(const std::string &filename, std::size_t *hash, std::string *kernel, std::string *extension) {
  // Filename has the format
  // [kernel].[hash].[extension]
  char          kernel_str[1024], extension_str[16];
  std::uint64_t hash_local;

  // sscanf to split into tokens:
  // - single char, uncaptured (underscore)
  // - single char, uncaptured (period)
  // - std::uint64_t value, in hexadecimal (hash)
  // - single char, uncaptured (period)
  // - string, length <= 15 (extension)
  sscanf(filename.c_str(), "%1023[^.]%*c%" SCNx64 "%*c%15s", kernel_str, &hash_local, extension_str);
  if (hash) *hash = hash_local;
  if (kernel) *kernel = std::string(kernel_str);
  if (extension) *extension = std::string(extension_str);
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Get the full path for a cache file

  @param[in]  ceed        `Ceed` context
  @param[in]  hash        Hash of preprocessed source
  @param[in]  kernel_name Kernel name
  @param[in]  extension   File extension
  @param[out] path        Location to write the path

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheGetPath(Ceed ceed, std::size_t hash, const std::string &kernel_name, const std::string &extension, std::string &path) {
  const char       *cache_dir;
  std::stringstream path_stream;

  CeedCall(CeedGetCacheDir(ceed, &cache_dir));
  path_stream << cache_dir << "/" << kernel_name << "." << std::hex << std::setw(16) << std::setfill('0') << hash << '.' << extension;
  CeedCall(CeedRestoreCacheDir(ceed, &cache_dir));
  path = path_stream.str();
  return CEED_ERROR_SUCCESS;
}

}  // namespace internal
}  // namespace ceed

inline int CeedJitCacheGetTemporaryPath(Ceed ceed, std::size_t hash, const std::string &kernel_name, const std::string &extension,
                                        std::string &path) {
  const char         *cache_dir;
  std::stringstream   path_stream;
  const pid_t         pid       = getpid();
  const std::uint32_t thread_id = ceed::internal::CeedGetThreadId();

  CeedCall(CeedGetCacheDir(ceed, &cache_dir));
  path_stream << std::string(cache_dir) << "/.tmp_" << kernel_name << '.' << std::hex << hash << '.' << pid << '.' << thread_id << '.' << extension;
  CeedCall(CeedRestoreCacheDir(ceed, &cache_dir));
  path = path_stream.str();
  return CEED_ERROR_SUCCESS;
}

// LCOV_EXCL_START
/**
  @brief Write JiT source path for debugging purposes, file is unique across process, thread, and calls to this function

  @param[in]  ceed         `Ceed` context
  @param[in]  source       String containing source to be written
  @param[in]  kernel_name  Name of kernel, used to name file
  @param[in]  extension    Extension of source file

  @return An error code: 0 - success, otherwise - failure
**/
inline int CeedJitCacheWriteSource(Ceed ceed, const std::string &source, const std::string kernel_name, const std::string &extension) {
  thread_local uint32_t num_source_written = 0;
  std::string           filename;
  {
    const char         *dir;
    const pid_t         pid       = getpid();
    const std::uint32_t thread_id = ceed::internal::CeedGetThreadId();
    std::stringstream   filename_stream;

    CeedCallBackend(CeedGetCacheDir(ceed, &dir));
    // Filename is:
    // CEED_CACHE_BASE_DIR/libCEED/KERNEL_NAME.source.PID.THREAD_ID.NUM_FILES_WRITTEN_BY_THREAD.EXTENSION
    filename_stream << std::string(dir) << "/" << kernel_name << ".source." << pid << '.' << thread_id << '.' << num_source_written << '.'
                    << extension;
    CeedCallBackend(CeedRestoreCacheDir(ceed, &dir));
    filename = filename_stream.str();
  }

  std::ofstream output_stream(filename);
  output_stream << source;
  num_source_written++;
  return CEED_ERROR_SUCCESS;
}
// LCOV_EXCL_STOP

/**
  @brief Try to find the given file in the in-memory (hot) cache. Uses hash of the source file, not preprocessed source.

  @param[in]  ceed   `Ceed` context
  @param[in]  source Full source of JiT file, including inserted configuration information
  @param[out] binary Pointer to `const std::vector<char>` in which to store the cached binary, set to `nullptr` if not found
  @param[out] hash   Computed hash of the source file

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheFindHot(Ceed ceed, const std::string &source, const std::vector<char> **binary, size_t *hash) {
  // Find in the in-memory map based on the source (and compiler/options) alone
  ceed::internal::JitCacheState &state          = ceed::internal::CeedGetJitCacheState();
  std::uint64_t                  local_hash     = ceed::internal::CeedHash(source.c_str(), source.size());
  const auto                     found_location = state.hot_to_disk.find(local_hash);

  if (hash) *hash = local_hash;
  *binary = NULL;
  if (found_location != state.hot_to_disk.end()) {
    *binary = state.binaries[found_location->second].get();
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- USING CACHED JiT BINARY BASED ON SOURCE HASH: %zu->%zu ----------\n", hash,
                 found_location->second);
  }
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Try to find the JiT binary for a preprocessed source, either from the cache or from disk
  @param[in]  ceed                `Ceed` context
  @param[in]  source_hash         Hash of the (not preprocessed) source file
  @param[in]  preprocessed_source Full preprocessed source file
  @param[in]  kernel_name         Kernel name
  @param[in]  extension           File extension for compiled binary
  @param[out] path                Path that the compiled binary is/should be stored at
  @param[out] binary              Pointer to `const std::vector<char>` in which to store the cached binary, set to `nullptr` if not found

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheFind(Ceed ceed, std::size_t source_hash, const std::string &preprocessed_source, const std::string &kernel_name,
                            const std::string &extension, std::string &path, const std::vector<char> **binary) {
  // Check the disk cache
  ceed::internal::JitCacheState &state = ceed::internal::CeedGetJitCacheState();
  std::uint64_t                  hash  = ceed::internal::CeedHash(preprocessed_source.c_str(), preprocessed_source.size());
  struct stat                    buffer;

  path.clear();
  const auto found_location = state.binaries.find(hash);
  if (found_location != state.binaries.end()) {
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- USING CACHED JiT BINARY: %s ----------\n", kernel_name.c_str());
    *binary = found_location->second.get();
    return CEED_ERROR_SUCCESS;
  }

  CeedCall(ceed::internal::CeedJitCacheGetPath(ceed, hash, kernel_name, extension, path));
  bool file_exists = (stat(path.c_str(), &buffer) == 0);

  if (file_exists) {
    bool              is_binary = extension == "clang.cubin" || extension == "cubin" || extension == "hsaco" || extension == "so";
    std::ifstream     in_stream = is_binary ? std::ifstream(path, std::ios::binary) : std::ifstream(path);
    std::vector<char> buf(std::istreambuf_iterator<char>(in_stream), {});

    {
      std::lock_guard<std::mutex> lock(state.mutex);

      state.binaries[hash]           = std::make_shared<std::vector<char>>(std::move(buf));
      state.hot_to_disk[source_hash] = hash;
      *binary                        = state.binaries[hash].get();
    }
    CeedDebug256(ceed, CEED_DEBUG_COLOR_SUCCESS, "---------- USING JiT BINARY CACHED ON DISK: %s ----------", kernel_name.c_str());
    CeedDebug(ceed, "Entry file (%s): %s (hash: %zu)", is_binary ? "binary" : "utf-8", path.c_str(), hash);
  }
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Set an entry in the cache

  @param[in]   ceed         `Ceed` context
  @param[in]   source_hash  Hash of (not preprocessed) source file
  @param[in]   path         Path to store cached binary
  @param[out]  binary       Binary to store, pass with `std::move`, ownership is transferred to the cache

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheSet(Ceed ceed, std::size_t source_hash, const std::string &path, std::vector<char> &&binary) {
  ceed::internal::JitCacheState &state = ceed::internal::CeedGetJitCacheState();
  std::uint64_t                  hash;
  std::size_t                    last_slash = path.rfind('/');
  std::string                    filename   = last_slash == std::string::npos ? path : path.substr(last_slash + 1), extension, name;

  CeedCall(ceed::internal::CeedJitCacheFileGetParts(filename, &hash, &name, &extension));
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    struct stat                 buffer;
    bool                        file_exists = (stat(path.c_str(), &buffer) == 0);
    bool                        is_binary   = extension == "clang.cubin" || extension == "cubin" || extension == "hsaco" || extension == "so";

    // Check within the lock to make sure only one thread writes
    if (!file_exists) {
      std::string filename_tmp;

      CeedCallBackend(CeedJitCacheGetTemporaryPath(ceed, hash, name, extension, filename_tmp));
      std::ofstream out_stream = is_binary ? std::ofstream(filename_tmp, std::ios::binary) : std::ofstream(filename_tmp);

      out_stream.write(binary.data(), binary.size());

      // Atomically try to move to final location
      if (link(filename_tmp.c_str(), path.c_str()) < 0) {
        // EEXIST means another process beat us to it, so succeed silently
        CeedCheck(errno == EEXIST, ceed, CEED_ERROR_BACKEND, "Failed to rename '%s' to '%s' on disk: %s", filename_tmp.c_str(), path.c_str(),
                  strerror(errno));
        errno = 0;
      }

      // Remove temporary file
      {
        int err = errno;

        unlink(filename_tmp.c_str());
        errno = err;
      }

      // Add to in-memory cache
      state.binaries[hash]           = std::make_shared<std::vector<char>>(binary);
      state.hot_to_disk[source_hash] = hash;
    }
  }
  return CEED_ERROR_SUCCESS;
}

/**
  @brief Invalidate and delete an entry in the cache

  @param[in]   ceed         `Ceed` context
  @param[in]   source_hash  Hash of (not preprocessed) source file
  @param[in]   path         Path to store cached binary
  @param[out]  binary       Binary to store, pass with `std::move`, ownership is transferred to the cache

  @return An error code: 0 - success, otherwise - failure

  @ref Developer
**/
inline int CeedJitCacheInvalidate(Ceed ceed, std::size_t source_hash, const std::string &path) {
  ceed::internal::JitCacheState &state = ceed::internal::CeedGetJitCacheState();
  std::uint64_t                  hash;
  std::size_t                    last_slash = path.rfind('/');
  std::string                    filename   = last_slash == std::string::npos ? path : path.substr(last_slash + 1), extension, name;

  CeedCall(ceed::internal::CeedJitCacheFileGetParts(filename, &hash, &name, &extension));
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    struct stat                 buffer;
    bool                        file_exists = (stat(path.c_str(), &buffer) == 0);

    // We're choosing chaos here and unlinking the file regardless of whether other processes are writing to it
    // This will still remove the file on unix-like kernels
    if (file_exists) unlink(path.c_str());
    errno = 0;

    // Update the in-memory cache (erase fails silently if not found)
    state.binaries.erase(hash);
    state.hot_to_disk.erase(source_hash);
    CeedDebug(ceed, "Cache: Invalidated cache for bad binary\n  > '%s'", path.c_str());
  }
  return CEED_ERROR_SUCCESS;
}
