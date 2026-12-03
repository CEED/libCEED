# Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
# All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
#
# SPDX-License-Identifier: BSD-2-Clause
#
# This file is part of CEED:  http://github.com/ceed

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

# config.mk stores cached configuration variables
CONFIG ?= config.mk
-include $(CONFIG)

# common.mk holds definitions used in various makefiles throughout the project
COMMON ?= common.mk
-include $(COMMON)

# Quiet, color output
quiet ?= $($(1))

# Cancel built-in and old-fashioned implicit rules which we don't use
.SUFFIXES:

.SECONDEXPANSION: # to expand $$(@D)/.DIR

%/.DIR :
	@mkdir -p $(@D)
	@touch $@

.PRECIOUS: %/.DIR

XDG_CACHE_HOME      ?= $(HOME)/.cache
CEED_CACHE_BASE_DIR ?= $(XDG_CACHE_HOME)

DARWIN  := $(filter Darwin,$(shell uname -s))
FREEBSD := $(filter FreeBSD,$(shell uname -s))


# ------------------------------------------------------------
# Root directories for backend dependencies
# ------------------------------------------------------------

# XSMM_DIR env variable should point to XSMM main (github.com/hfp/libxsmm)
XSMM_DIR ?= ../libxsmm

# Often /opt/cuda or /usr/local/cuda, but sometimes present on machines that don't support CUDA
CUDA_DIR  ?=
CUDA_ARCH ?=
CUDA_TARGETS ?=

# Often /opt/rocm, but sometimes present on machines that don't support HIP
ROCM_DIR ?=
HIP_ARCH ?=

# env variable MAGMA_DIR can be used too
MAGMA_DIR ?= ../magma
# env variable CUTLASS_DIR can be used too
CUTLASS_DIR ?= ../cutlass

# env variable to point the location of KOKKOS installation built with CUDA
KOKKOS_DIR ?=

# ------------------------------------------------------------
# Compiler flags
# ------------------------------------------------------------

# Detect user compiler options and set defaults
ifeq (,$(filter-out undefined default,$(origin CC)))
  CC = gcc
endif
ifeq (,$(filter-out undefined default,$(origin CXX)))
  CXX = g++
endif
ifeq (,$(filter-out undefined default,$(origin FC)))
  FC = gfortran
endif
ifeq (,$(filter-out undefined default,$(origin LINK)))
  LINK = $(CC)
endif
ifeq (,$(filter-out undefined default,$(origin AR)))
  AR = ar
endif
ifeq (,$(filter-out undefined default,$(origin ARFLAGS)))
  ARFLAGS = $(if $(DARWIN),cr,crD)
endif
# chipStar sets HIP_DIR instead of ROCM_DIR
ROCM_DIR ?= ${HIP_DIR}
NVCC ?= $(CUDA_DIR)/bin/nvcc
NVCC_CXX ?= $(CXX)
HIPCC ?= $(ROCM_DIR)/bin/hipcc
SYCLCXX ?= $(CXX)
SED ?= sed
ifneq ($(EMSCRIPTEN),)
  STATIC = 1
  EXE_SUFFIX = .wasm
  EM_LDFLAGS = -s TOTAL_MEMORY=256MB
endif

# Detect chipStar (SPIR-V HIP) vs AMD ROCm
HIP_LIB_NAME = amdhip64
ifneq ($(ROCM_DIR),)
  ifneq ($(wildcard $(ROCM_DIR)/bin/hipconfig),)
    ifneq (,$(findstring __HIP_PLATFORM_SPIRV__,$(shell $(ROCM_DIR)/bin/hipconfig 2>/dev/null)))
      HIP_LIB_NAME = CHIP
    endif
  endif
endif
# ASAN must be left empty if you don't want to use it
ASAN ?=

# These are the values automatically detected here in the makefile. They are
# augmented with LDFLAGS and LDLIBS from the environment/passed by command line,
# if any. If the user sets CEED_LDFLAGS or CEED_LDLIBS, they are used *instead
# of* what we populate here (thus that's advanced usage and not recommended).
CEED_LDFLAGS ?=
CEED_LDLIBS  ?=

UNDERSCORE ?= 1

# Verbose mode, V or VERBOSE
V ?= $(VERBOSE)

# SANTIZ options
AFLAGS ?= -fsanitize=address #-fsanitize=undefined -fno-omit-frame-pointer

# Note: Intel oneAPI C/C++ compiler is now icx/icpx
CC_VENDOR := $(firstword $(filter gcc (GCC) clang cc icc icc_orig oneAPI XL emcc,$(subst -, ,$(shell $(CC) --version))))
CC_VENDOR := $(subst (GCC),gcc,$(subst icc_orig,icc,$(CC_VENDOR)))
CC_VENDOR := $(if $(filter cc,$(CC_VENDOR)),gcc,$(CC_VENDOR))
FC_VENDOR := $(if $(FC),$(firstword $(filter GNU ifort ifx XL,$(shell $(FC) --version 2>&1 || $(FC) -qversion))))

# Host architecture for setting appropriate flags
UNAME_M := $(shell uname -m)

# Default extra flags by vendor
# GCC: use -march=native only on x86 (where -mcpu doesn't exist); use -mcpu=native elsewhere
MARCHFLAG.gcc           := $(if $(filter x86_64 i%86,$(UNAME_M)),-march=native,-mcpu=native)
MARCHFLAG.clang         := $(MARCHFLAG.gcc)
MARCHFLAG.icc           :=
MARCHFLAG.oneAPI        := $(MARCHFLAG.clang)
OMP_SIMD_FLAG.gcc       := -fopenmp-simd
OMP_SIMD_FLAG.clang     := $(OMP_SIMD_FLAG.gcc)
OMP_SIMD_FLAG.icc       := -qopenmp-simd
OMP_SIMD_FLAG.oneAPI    := $(OMP_SIMD_FLAG.icc)
OMP_FLAG.gcc            := -fopenmp
OMP_FLAG.clang          := $(OMP_FLAG.gcc)
OMP_FLAG.icc            := -qopenmp
OMP_FLAG.oneAPI         := $(OMP_FLAG.icc)
SYCL_FLAG.gcc           :=
SYCL_FLAG.clang         := -fsycl
SYCL_FLAG.icc           :=
SYCL_FLAG.oneAPI        := -fsycl -fno-sycl-id-queries-fit-in-int
OPT.gcc                 := -g -ffp-contract=fast
OPT.clang               := $(OPT.gcc)
OPT.icc                 := $(OPT.gcc)
OPT.oneAPI              := $(OPT.clang)
OPT.emcc                :=
CFLAGS.gcc              := -std=c11 -Wall -Wextra -Wno-unused-parameter -MMD -MP
CFLAGS.clang            := $(CFLAGS.gcc)
CFLAGS.icc              := $(CFLAGS.gcc)
CFLAGS.oneAPI           := $(CFLAGS.clang)
CFLAGS.XL               := -MMD
CFLAGS.emcc             := $(CFLAGS.clang)
CXXFLAGS.gcc            := -std=c++11 -Wall -Wextra -Wno-unused-parameter -MMD -MP
CXXFLAGS.clang          := $(CXXFLAGS.gcc)
CXXFLAGS.icc            := $(CXXFLAGS.gcc)
CXXFLAGS.oneAPI         := $(CXXFLAGS.clang)
CXXFLAGS.XL             := -std=c++11 -MMD
CXXFLAGS.emcc           := $(CXXFLAGS.clang)
FFLAGS.GNU              := -Wall -Wextra -Wno-unused-parameter -Wno-unused-dummy-argument -MMD -MP
FFLAGS.ifort            := 
FFLAGS.ifx              := $(FFLAGS.ifort)
FFLAGS.XL               := -ffree-form -qextname -MMD
CFLAGS.freebsd          := -std=c11 -MMD -MP
CXXFLAGS.freebsd        := -std=c++11 -MMD -MP
FFLAGS.freebsd          := -MMD -MP

# This check works with compilers that use gcc and clang.  It fails with some
# compilers; e.g., xlc apparently ignores all options when -E is passed, thus
# succeeds with any flags.  Users can pass MARCHFLAG=... if desired.
cc_check_flag = $(shell $(CC) -E -Werror $(1) -x c /dev/null > /dev/null 2>&1 && echo 1)
MARCHFLAG := $(MARCHFLAG.$(CC_VENDOR))
MARCHFLAG := $(if $(call cc_check_flag,$(MARCHFLAG)),$(MARCHFLAG),-mcpu=native)
MARCHFLAG := $(if $(call cc_check_flag,$(MARCHFLAG)),$(MARCHFLAG))

OMP_SIMD_FLAG := $(OMP_SIMD_FLAG.$(CC_VENDOR))
OMP_SIMD_FLAG := $(if $(call cc_check_flag,$(OMP_SIMD_FLAG)),$(OMP_SIMD_FLAG))

# Compiler flags
OPT      ?= -O $(MARCHFLAG) $(OPT.$(CC_VENDOR)) $(OMP_SIMD_FLAG)
CFLAGS   ?= $(OPT) $(CFLAGS.$(CC_VENDOR))
CXXFLAGS ?= $(OPT) $(CXXFLAGS.$(CC_VENDOR))
FFLAGS   ?= $(OPT) $(FFLAGS.$(FC_VENDOR))

# Add common flags needed for all non-XL compilers
ifneq ($(CC_VENDOR),XL)
  CFLAGS   += $(if $(STATIC),,-fPIC)
  CXXFLAGS += $(if $(STATIC),,-fPIC)
  FFLAGS   += -cpp
else
  CFLAGS   += $(if $(STATIC),,-qpic)
  CXXFLAGS += $(if $(STATIC),,-qpic)
  FFLAGS   += $(if $(STATIC),,-qpic) -qpreprocess
endif

# CUDA flags
NVCCFLAGS ?= -ccbin $(CXX) -Xcompiler '$(OPT)' -Xcompiler -fPIC
CUDA_TARGETS_UNKNOWN := $(filter-out sm_%,$(CUDA_TARGETS))
CUDA_SMS := $(patsubst sm_%,%,$(filter sm_%,$(CUDA_TARGETS)))
CUDA_SMS := $(shell printf "%s\n" $(CUDA_SMS) | sort -n)
cuda_gencode_sm = -gencode arch=compute_$(1),code=sm_$(1)
cuda_gencode_compute = -gencode arch=compute_$(1),code=compute_$(1)
ifneq ($(strip $(CUDA_TARGETS)),)
  ifneq ($(strip $(CUDA_TARGETS_UNKNOWN)),)
    $(error Unknown CUDA target(s): $(CUDA_TARGETS_UNKNOWN); expected targets such as sm_80)
  endif
  NVCCFLAGS += $(foreach sm,$(CUDA_SMS),$(call cuda_gencode_sm,$(sm))) \
    $(call cuda_gencode_compute,$(lastword $(CUDA_SMS)))
else ifneq ($(strip $(CUDA_ARCH)),)
  NVCCFLAGS += -arch=$(CUDA_ARCH)
endif

# HIP Flags
HIPCCFLAGS ?= $(filter-out $(OMP_SIMD_FLAG),$(OPT)) -fPIC -munsafe-fp-atomics
ifneq ($(HIP_ARCH),)
  HIPCCFLAGS += --offload-arch=$(HIP_ARCH)
endif

# SYCL Flags
SYCL_FLAG := $(SYCL_FLAG.$(CC_VENDOR))
SYCLFLAGS ?= $(SYCL_FLAG) -fPIC -std=c++17 $(filter-out -std=c++11,$(CXXFLAGS)) $(filter-out $(OMP_SIMD_FLAG),$(OPT))

# OpenMP Flags
OPENMP ?=
ifneq ($(OPENMP),)
  OMP_FLAG     := $(OMP_FLAG.$(CC_VENDOR))
  OMP_FLAG     := $(if $(call cc_check_flag,$(OMP_FLAG)),$(OMP_FLAG))
  CFLAGS       += $(OMP_FLAG)
  CEED_LDFLAGS += $(OMP_FLAG)
  PKG_LIBS     += $(OMP_FLAG)
endif

# Coverage flags
ifeq ($(COVERAGE),1)
  CFLAGS       += --coverage
  CXXFLAGS     += --coverage
  CEED_LDFLAGS += --coverage
  FFLAGS       += --coverage -fprofile-abs-path
endif

# ASAN flags
CFLAGS += $(if $(ASAN),$(AFLAGS))
FFLAGS += $(if $(ASAN),$(AFLAGS))

# Error checking flags
PEDANTIC      ?=
PEDANTICFLAGS ?= -Werror -pedantic
ifeq ($(PEDANTIC),1)
  CFLAGS   += $(PEDANTICFLAGS)
  CXXFLAGS += $(PEDANTICFLAGS)
endif

# MacOS linker flags
ifeq ($(shell uname -s),Darwin)
    LIBCXX ?= -lc++
else
    LIBCXX ?= -lstdc++
endif

## Fix FreeBSD
# FreeBSD intentionally clobbers CFLAGS, CXXFLAGS, and FFLAGS
# We need to fix the clobbering ourselves to work around FreeBSD
ifneq ($(FREEBSD),)
  CFLAGS   += $(CFLAGS.freebsd)
  CXXFLAGS += $(CXXFLAGS.freebsd)
  FFLAGS   += $(FFLAGS.freebsd)
endif

# Finish building flags
CPPFLAGS     += -I$(abspath ./include)
CEED_LDFLAGS += $(OMP_SIMD_FLAG) $(if $(ASAN),$(AFLAGS))
CEED_LDLIBS  += -lm
OBJDIR       := build
for_install  := $(filter install,$(MAKECMDGOALS))
LIBDIR       := $(if $(for_install),$(OBJDIR),lib)

# Installation variables
prefix ?= /usr/local
bindir = $(prefix)/bin
libdir = $(prefix)/lib
includedir = $(prefix)/include
pkgconfigdir = $(libdir)/pkgconfig
INSTALL = install
INSTALL_PROGRAM = $(INSTALL)
INSTALL_DATA = $(INSTALL) -m644

# Get number of processors of the machine
NPROCS := $(shell getconf _NPROCESSORS_ONLN)
# prepare make options to run in parallel
MFLAGS := -j $(NPROCS) --warn-undefined-variables \
                       --no-print-directory --no-keep-going

PYTHON     ?= python3
PROVE      ?= prove
PROVE_OPTS ?= -j $(NPROCS)
SO_EXT     := $(if $(DARWIN),dylib,so)

ceed.pc    := $(LIBDIR)/pkgconfig/ceed.pc
libceed.so := $(LIBDIR)/libceed.$(SO_EXT)
libceed.a  := $(LIBDIR)/libceed.a
libceed    := $(if $(STATIC),$(libceed.a),$(libceed.so))
CEED_LIBS   = -lceed
BACKENDS_BUILTIN := /cpu/self/ref/serial /cpu/self/ref/blocked /cpu/self/opt/serial /cpu/self/opt/blocked /cpu/self/gen/serial /cpu/self/gen/blocked
BACKENDS_MAKE    := $(BACKENDS_BUILTIN)
PKGCONF ?= pkgconf
pkgconf = $(shell env PKG_CONFIG_PATH=$(PKG_CONFIG_PATH) $(PKGCONF) $1 | $(SED) -e 's/^"//g' -e 's/"$$//g')

# ------------------------------------------------------------
# Root directories for examples using external libraries
# ------------------------------------------------------------

# DEAL_II_DIR env variable should point to sibling directory
ifneq ($(wildcard ../dealii/install/lib/libdeal_II.*),)
  DEAL_II_DIR ?= ../dealii/install
endif
# Export for deal.II testing
export DEAL_II_DIR

# MFEM_DIR env variable should point to sibling directory
ifneq ($(wildcard ../mfem/libmfem.*),)
  MFEM_DIR ?= ../mfem
endif

# NEK5K_DIR env variable should point to sibling directory
ifneq ($(wildcard ../Nek5000/*),)
  NEK5K_DIR ?= $(abspath ../Nek5000)
endif
# Exports for NEK5K testing
export CEED_DIR = $(abspath .)
export NEK5K_DIR
MPI ?= 1

# Check for PETSc in ../petsc
ifneq ($(wildcard ../petsc/lib/libpetsc.*),)
  PETSC_DIR ?= ../petsc
endif

# ------------------------------------------------------------
# Build the library (default target)
# ------------------------------------------------------------

lib: $(libceed) $(ceed.pc)
# run 'lib' target in parallel
par:;@$(MAKE) $(MFLAGS) V=$(V) lib

$(libceed.so) : CEED_LDFLAGS += $(if $(DARWIN), -install_name @rpath/$(notdir $(libceed.so)))

# ------------------------------------------------------------
# Source files
# ------------------------------------------------------------

# Interface and gallery
libceed.c := $(filter-out interface/ceed-cuda.c interface/ceed-hip.c interface/ceed-jit-tools-deprecated.c interface/ceed-jit-source-root-$(if $(for_install),default,install).c, $(wildcard interface/ceed*.c backends/weak/*.c gallery/*.c))
gallery.c := $(wildcard gallery/*/ceed*.c)
libceed.c += $(gallery.c)
libceed.h := $(shell git ls-files 'include/**/*.h')

libceed.cpp :=
libceed.hpp := $(shell git ls-files 'include/**/*.hpp')

# Backends
# - CPU
ref.c          := $(sort $(wildcard backends/ref/*.c))
ref.h          := $(sort $(wildcard backends/ref/*.h))
blocked.c      := $(sort $(wildcard backends/blocked/*.c))
blocked.h      := $(sort $(wildcard backends/blocked/*.h))
ceedmemcheck.c := $(sort $(wildcard backends/memcheck/*.c))
ceedmemcheck.h := $(sort $(wildcard backends/memcheck/*.h))
opt.c          := $(sort $(wildcard backends/opt/*.c))
opt.h          := $(sort $(wildcard backends/opt/*.h))
avx.c          := $(sort $(wildcard backends/avx/*.c))
avx.h          := $(sort $(wildcard backends/avx/*.h))
sve.c          := $(sort $(wildcard backends/sve/*.c))
sve.h          := $(sort $(wildcard backends/sve/*.h))
sme.c          := $(sort $(wildcard backends/sme/*.c))
sme.h          := $(sort $(wildcard backends/sme/*.h))
xsmm.c         := $(sort $(wildcard backends/xsmm/*.c))
xsmm.h         := $(sort $(wildcard backends/xsmm/*.h))
xsmm-gen.c     := $(sort $(wildcard backends/xsmm-gen/*.c))
cpu-gen.c      := $(sort $(wildcard backends/cpu-gen/*.c))
cpu-gen.cpp    := $(sort $(wildcard backends/cpu-gen/*.cpp))
cpu-gen.h      := $(sort $(wildcard backends/cpu-gen/*.h))
# - GPU
cuda.c         := $(sort $(wildcard backends/cuda/*.c))
cuda.cpp       := $(sort $(wildcard backends/cuda/*.cpp))
cuda-ref.c     := $(sort $(wildcard backends/cuda-ref/*.c))
cuda-ref.cpp   := $(sort $(wildcard backends/cuda-ref/*.cpp))
cuda-ref.cu    := $(sort $(wildcard backends/cuda-ref/kernels/*.cu))
cuda-cublas.c  := $(sort $(wildcard backends/cuda-cublas/*.c))
cuda-shared.c  := $(sort $(wildcard backends/cuda-shared/*.c))
cuda-gen.c     := $(sort $(wildcard backends/cuda-gen/*.c))
cuda-gen.cpp   := $(sort $(wildcard backends/cuda-gen/*.cpp))
cuda-all.c     := interface/ceed-cuda.c $(cuda.c) $(cuda-ref.c) $(cuda-cublas.c) $(cuda-shared.c) $(cuda-gen.c)
cuda-all.cpp   := $(cuda.cpp) $(cuda-ref.cpp) $(cuda-gen.cpp)
cuda-all.cu    := $(cuda-ref.cu)
cuda-all.h     := include/ceed/cuda.h $(sort $(wildcard backends/cuda*/*.h))
cuda-all.hpp   := $(sort $(wildcard backends/cuda*/*.hpp))
hip.c          := $(sort $(wildcard backends/hip/*.c))
hip.cpp        := $(sort $(wildcard backends/hip/*.cpp))
hip-ref.c      := $(sort $(wildcard backends/hip-ref/*.c))
hip-ref.cpp    := $(sort $(wildcard backends/hip-ref/*.cpp))
hip-ref.hip    := $(sort $(wildcard backends/hip-ref/kernels/*.hip.cpp))
hip-shared.c   := $(sort $(wildcard backends/hip-shared/*.c))
hip-gen.c      := $(sort $(wildcard backends/hip-gen/*.c))
hip-gen.cpp    := $(sort $(wildcard backends/hip-gen/*.cpp))
hip-hipblas.c  := $(sort $(wildcard backends/hip-hipblas/*.c))
hip-all.c      := interface/ceed-hip.c $(hip.c) $(hip-ref.c) $(hip-shared.c) $(hip-gen.c) $(hip-hipblas.c)
hip-all.cpp    := $(hip.cpp) $(hip-ref.cpp) $(hip-gen.cpp)
hip-all.hip    := $(hip-ref.hip)
hip-all.h      := include/ceed/hip.h $(sort $(wildcard backends/hip*/*.h))
hip-all.hpp    := $(sort $(wildcard backends/hip*/*.hpp))
sycl-core.cpp  := $(sort $(wildcard backends/sycl/*.sycl.cpp))
sycl-ref.cpp   := $(sort $(wildcard backends/sycl-ref/*.sycl.cpp))
sycl-shared.cpp:= $(sort $(wildcard backends/sycl-shared/*.sycl.cpp))
sycl-gen.cpp   := $(sort $(wildcard backends/sycl-gen/*.sycl.cpp))
magma.c        := $(sort $(wildcard backends/magma/*.c))
magma.cpp      := $(sort $(wildcard backends/magma/*.cpp))
magma.h        := $(sort $(wildcard backends/magma/*.h))
magma.hpp      := $(sort $(wildcard backends/magma/*.hpp))
cutlass.c      := $(sort $(wildcard backends/cutlass/*.c))
cutlass.h      := $(sort $(wildcard backends/cutlass/*.h))
kokkos.cpp     := $(sort $(wildcard backends/kokkos/*.cpp))
kokkos.hpp     := $(sort $(wildcard backends/kokkos/*.hpp))

# Tests
tests.c := $(sort $(wildcard tests/t[0-9][0-9][0-9]-*.c))
tests.f := $(if $(FC),$(sort $(wildcard tests/t[0-9][0-9][0-9]-*.f90)))
tests   := $(tests.c:tests/%.c=$(OBJDIR)/%$(EXE_SUFFIX))
ctests  := $(tests)
tests   += $(tests.f:tests/%.f90=$(OBJDIR)/%$(EXE_SUFFIX))

# Examples
examples.c := $(sort $(wildcard examples/ceed/*.c))
examples.f := $(if $(FC),$(sort $(wildcard examples/ceed/*.f90)))
examples   := $(examples.c:examples/ceed/%.c=$(OBJDIR)/%$(EXE_SUFFIX))
examples   += $(examples.f:examples/ceed/%.f90=$(OBJDIR)/%$(EXE_SUFFIX))

# deal.II Examples
dealiiexamples.cc := $(sort $(wildcard examples/deal.II/*.cc))
dealiiexamples    := $(dealiiexamples.cc:examples/deal.II/%.cc=$(OBJDIR)/dealii-%)

# MFEM Examples
mfemexamples.cpp := $(sort $(wildcard examples/mfem/*.cpp))
mfemexamples     := $(mfemexamples.cpp:examples/mfem/%.cpp=$(OBJDIR)/mfem-%)

# Nek5K Examples
nekexamples := $(OBJDIR)/nek-bps

# Rust QFunction Examples
rustqfunctions.c       := $(sort $(wildcard examples/rust-qfunctions/*.c))
rustqfunctionsexamples := $(rustqfunctions.c:examples/rust-qfunctions/%.c=$(OBJDIR)/rustqfunctions-%)

# PETSc Examples
petscexamples.c := $(wildcard examples/petsc/*.c)
petscexamples   := $(petscexamples.c:examples/petsc/%.c=$(OBJDIR)/petsc-%)

# Fluid Dynamics Example
fluidsexamples.c := $(sort $(wildcard examples/fluids/*.c))
fluidsexamples   := $(fluidsexamples.c:examples/fluids/%.c=$(OBJDIR)/fluids-%)

# Solid Mechanics Example
solidsexamples.c := $(sort $(wildcard examples/solids/*.c))
solidsexamples   := $(solidsexamples.c:examples/solids/%.c=$(OBJDIR)/solids-%)


# ------------------------------------------------------------
# View configuration options
# ------------------------------------------------------------

backend_status = $(if $(filter $1,$(BACKENDS_MAKE)), [backends: $1], [not found])

info-basic:
	$(info -----------------------------------------)
	$(info |     ___ __    ______________________  |)
	$(info |    / (_) /_  / ____/ ____/ ____/ __ \ |)
	$(info |   / / / __ \/ /   / __/ / __/ / / / / |)
	$(info |  / / / /_/ / /___/ /___/ /___/ /_/ /  |)
	$(info | /_/_/_.___/\____/_____/_____/_____/   |)
	$(info -----------------------------------------)
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Built-in Backends:)
	$(info   $(BACKENDS_BUILTIN))
	$(info )
	$(info Additional Backends:)
	$(info   $(filter-out $(BACKENDS_BUILTIN),$(BACKENDS)))
	$(info )
	$(info -----------------------------------------)
	$(info )
	@true

info:
	$(info -----------------------------------------)
	$(info |     ___ __    ______________________  |)
	$(info |    / (_) /_  / ____/ ____/ ____/ __ \ |)
	$(info |   / / / __ \/ /   / __/ / __/ / / / / |)
	$(info |  / / / /_/ / /___/ /___/ /___/ /_/ /  |)
	$(info | /_/_/_.___/\____/_____/_____/_____/   |)
	$(info -----------------------------------------)
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Built-in Backends:)
	$(info   $(BACKENDS_BUILTIN))
	$(info )
	$(info Additional Backends:)
	$(info   $(filter-out $(BACKENDS_BUILTIN),$(BACKENDS)))
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Compiler Flags:)
	$(info CC                  = $(CC))
	$(info CXX                 = $(CXX))
	$(info FC                  = $(FC))
	$(info CFLAGS              = $(CFLAGS))
	$(info CPPFLAGS            = $(CPPFLAGS))
	$(info CXXFLAGS            = $(CXXFLAGS))
	$(info FFLAGS              = $(FFLAGS))
	$(info NVCCFLAGS           = $(NVCCFLAGS))
	$(info HIPCCFLAGS          = $(HIPCCFLAGS))
	$(info SYCLFLAGS           = $(SYCLFLAGS))
	$(info CEED_LDFLAGS        = $(CEED_LDFLAGS))
	$(info CEED_LDLIBS         = $(CEED_LDLIBS))
	$(info AR                  = $(AR))
	$(info ARFLAGS             = $(ARFLAGS))
	$(info OPT                 = $(OPT))
	$(info CEED_CACHE_BASE_DIR = $(CEED_CACHE_BASE_DIR))
	$(info AFLAGS              = $(AFLAGS))
	$(info ASAN                = $(or $(ASAN),(empty)))
	$(info VERBOSE             = $(or $(V),(empty)) [verbose=$(if $(V),on,off)])
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Backend Dependencies:)
	$(info MEMCHK_STATUS = $(MEMCHK_STATUS)$(call backend_status,$(MEMCHK_BACKENDS)))
	$(info AVX_STATUS    = $(AVX_STATUS)$(call backend_status,$(AVX_BACKENDS)))
	$(info SVE_STATUS    = $(SVE_STATUS)$(call backend_status,$(SVE_BACKENDS)))
	$(info SME_STATUS    = $(SME_STATUS)$(call backend_status,$(SME_BACKENDS)))
	$(info XSMM_DIR      = $(XSMM_DIR)$(call backend_status,$(XSMM_BACKENDS)))
	$(info CUDA_DIR      = $(CUDA_DIR)$(call backend_status,$(CUDA_BACKENDS)))
	$(info ROCM_DIR      = $(ROCM_DIR)$(call backend_status,$(HIP_BACKENDS)))
	$(info SYCL_DIR      = $(SYCL_DIR)$(call backend_status,$(SYCL_BACKENDS)))
	$(info MAGMA_DIR     = $(MAGMA_DIR)$(call backend_status,$(MAGMA_BACKENDS)))
	$(info CUTLASS_DIR   = $(CUTLASS_DIR)$(call backend_status,$(CUTLASS_BACKENDS)))    
	$(info KOKKOS_DIR    = $(KOKKOS_DIR)$(call backend_status,$(KOKKOS_BACKENDS)))
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Example Dependencies:)
	$(info MFEM_DIR      = $(MFEM_DIR))
	$(info NEK5K_DIR     = $(NEK5K_DIR))
	$(info PETSC_DIR     = $(PETSC_DIR))
	$(info DEAL_II_DIR   = $(DEAL_II_DIR))
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Install Options:)
	$(info prefix        = $(prefix))
	$(info includedir    = $(value includedir))
	$(info libdir        = $(value libdir))
	$(info pkgconfigdir  = $(value pkgconfigdir))
	$(info )
	$(info -----------------------------------------)
	$(info )
	$(info Git:)
	$(info describe      = $(GIT_DESCRIBE))
	$(info )
	$(info -----------------------------------------)
	@true

info-backends:
	$(info make: 'lib' with optional backends: $(filter-out $(BACKENDS_BUILTIN),$(BACKENDS)))
	@true

info-backends-all:
	$(info make: 'lib' with backends: $(BACKENDS))
	@true


# ------------------------------------------------------------
# Backends
# ------------------------------------------------------------

# Standard Backends
libceed.c += $(ref.c)
libceed.c += $(blocked.c)
libceed.c += $(opt.c)
libceed.h += $(ref.h) $(blocked.h) $(opt.h)

# CPU Codegen Backends
LIBCEED_CONTAINS_CXX = 1
libceed.c           += $(cpu-gen.c)
libceed.cpp         += $(cpu-gen.cpp)
libceed.h           += $(cpu-gen.h)
CEED_CPU_JIT_CXX    ?= $(CXX)
CEED_CPU_JIT_OPT    ?= $(OPT)
CPPFLAGS            += -DCEED_CPU_JIT_OPT='$(CEED_CPU_JIT_OPT)' -DCEED_CPU_JIT_CXX='$(CEED_CPU_JIT_CXX)'
CEED_CPU_LINK_ARGS  ?=

# Memcheck Backends
MEMCHK_STATUS   = Disabled
MEMCHK         := $(shell echo "$(HASH)include <valgrind/memcheck.h>" | $(CC) $(CPPFLAGS) -E - >/dev/null 2>&1 && echo 1)
MEMCHK_BACKENDS = /cpu/self/memcheck/serial /cpu/self/memcheck/blocked
ifeq ($(MEMCHK),1)
  MEMCHK_STATUS = Enabled
  libceed.c += $(ceedmemcheck.c)
  libceed.h += $(ceedmemcheck.h)
  BACKENDS_MAKE += $(MEMCHK_BACKENDS)
endif

# AVX Backeds
AVX_STATUS   = Disabled
AVX_FLAG    := $(if $(filter clang,$(CC_VENDOR)),+avx,-mavx)
AVX         := $(filter $(AVX_FLAG),$(shell $(CC) $(CFLAGS:-M%=) -v -E -x c /dev/null 2>&1))
AVX_BACKENDS = /cpu/self/avx/serial /cpu/self/avx/blocked
ifneq ($(AVX),)
  AVX_STATUS = Enabled
  libceed.c += $(avx.c)
  libceed.h += $(avx.h)
  BACKENDS_MAKE += $(AVX_BACKENDS)
endif

# ARM SVE Backends
SVE_STATUS   = Disabled
SVE         := $(shell printf '%s\n' \
  '$(HASH)include <arm_sve.h>' \
  '$(HASH)include <stdint.h>' \
  'void f32(float *v, const float *u, uint64_t n) { svbool_t p = svwhilelt_b32((uint64_t)0, n); svfloat32_t x = svld1_f32(p, u); svst1_f32(p, v, svmla_f32_m(p, x, x, x)); }' \
  'void f64(double *v, const double *u, uint64_t n) { svbool_t p = svwhilelt_b64((uint64_t)0, n); svfloat64_t x = svld1_f64(p, u); svst1_f64(p, v, svmla_f64_m(p, x, x, x)); }' \
  | $(CC) $(CPPFLAGS) $(filter-out --coverage,$(CFLAGS:-M%=)) -Werror -x c -c -o /dev/null - >/dev/null 2>&1 && echo 1)
SVE_BACKENDS = /cpu/self/sve/serial /cpu/self/sve/blocked
ifeq ($(SVE),1)
  SVE_STATUS = Enabled
  libceed.c += $(sve.c)
  libceed.h += $(sve.h)
  BACKENDS_MAKE += $(SVE_BACKENDS)
endif

# ARM SME Backends
# Check the SME intrinsics and streaming/ZA attributes for the configured precision.
SME_STATUS   = Disabled
SME         := $(shell printf '%s\n' \
  '$(HASH)include <ceed/types.h>' \
  '$(HASH)include <arm_sve.h>' \
  '$(HASH)include <arm_sme.h>' \
  '$(HASH)include <stdint.h>' \
  '__arm_new("za") void f(CeedScalar *v) __arm_streaming {' \
  '  svzero_za();' \
  '$(HASH)ifdef CEED_SCALAR_IS_FP64' \
  '  svbool_t p = svwhilelt_b64((int64_t)0, (int64_t)1);' \
  '  svfloat64_t x = svld1_f64(p, v);' \
  '  svld1_hor_za64(0, 0, p, v);' \
  '  svmopa_za64_f64_m(0, p, p, x, x);' \
  '  svst1_hor_za64(0, 0, p, v);' \
  '$(HASH)else' \
  '  svbool_t p = svwhilelt_b32((int64_t)0, (int64_t)1);' \
  '  svfloat32_t x = svld1_f32(p, v);' \
  '  svld1_hor_za32(0, 0, p, v);' \
  '  svmopa_za32_f32_m(0, p, p, x, x);' \
  '  svst1_hor_za32(0, 0, p, v);' \
  '$(HASH)endif' \
  '}' \
  | $(CC) $(CPPFLAGS) $(filter-out --coverage,$(CFLAGS:-M%=)) -x c -c -o /dev/null - >/dev/null 2>&1 && echo 1)
SME_BACKENDS = /cpu/self/sme/serial /cpu/self/sme/blocked
ifeq ($(SME),1)
  SME_STATUS     = Enabled
  libceed.c     += $(sme.c)
  libceed.h     += $(sme.h)
  BACKENDS_MAKE += $(SME_BACKENDS)
endif

# Collect list of libraries and paths for use in linking and pkgconf
PKG_LIBS = $(OMP_SIMD_FLAG) -lm
# Stubs that will not be RPATH'd
PKG_STUBS_LIBS =

# OpenMP support
ifneq ($(OPENMP),)
  PKG_LIBS += $(OMP_FLAG)
endif

# libXSMM Backends
XSMM_BACKENDS = /cpu/self/xsmm/serial /cpu/self/xsmm/blocked
ifneq ($(wildcard $(XSMM_DIR)/lib/libxsmm.*),)
  # Prefer the pkg-config file, which has the installed include directory (include/libxsmm
  # for LIBXSMM 2.x) and the libraries LIBXSMM needs
  ifneq ($(wildcard $(XSMM_DIR)/lib/pkgconfig/libxsmm.pc),)
    XSMM_PC =
    ifneq ($(wildcard $(XSMM_DIR)/lib/pkgconfig/libxsmm-shared.pc),)
      XSMM_PC        = $(abspath $(XSMM_DIR))/lib/pkgconfig/libxsmm-shared.pc
      XSMM_BACKENDS += /cpu/self/gen/xsmm/serial /cpu/self/gen/xsmm/blocked
    else
      XSMM_PC = $(abspath $(XSMM_DIR))/lib/pkgconfig/libxsmm.pc
    endif
    XSMM_CFLAGS ?= $(call pkgconf, --cflags $(XSMM_PC))
    XSMM_LIBS ?= $(call pkgconf, --libs $(XSMM_PC))
  else
    XSMM_CFLAGS ?= -I$(abspath $(XSMM_DIR))/include -I$(abspath $(XSMM_DIR))/include/libxsmm
    XSMM_LIBS   ?= -L$(abspath $(XSMM_DIR))/lib -lxsmm
  endif
  # LIBXSMM 2.0 has no BLAS fallback (libxsmm/libxsmm#981); builds of earlier main snapshots
  # with BLAS enabled can pass the BLAS library here
  BLAS_LIB  ?=
  XSMM_LIBS += $(BLAS_LIB)
  PKG_LIBS  += $(XSMM_LIBS)
  libceed.c += $(xsmm.c)
  libceed.h += $(xsmm.h)
  ifneq ($(wildcard $(XSMM_DIR)/lib/pkgconfig/libxsmm-shared.pc),)
    libceed.c += $(xsmm-gen.c)
  endif
  $(xsmm.c:%.c=$(OBJDIR)/%.o) $(xsmm.c:%=%.tidy) $(xsmm.c:%=%.tidy-fix) $(xsmm.h:%=%.tidy-fix): CPPFLAGS += $(XSMM_CFLAGS)
  CFLAGS             += -DCEED_XSMM_C_FLAGS='$(XSMM_CFLAGS)'
  CEED_CPU_LINK_ARGS += $(XSMM_LIBS)
  BACKENDS_MAKE      += $(XSMM_BACKENDS)
endif

# CUDA Backends
ifneq ($(CUDA_DIR),)
  CUDA_LIB_DIR := $(wildcard $(foreach d,lib lib64 lib/x86_64-linux-gnu,$(CUDA_DIR)/$d/libcudart.${SO_EXT}))
  CUDA_LIB_DIR := $(patsubst %/,%,$(dir $(firstword $(CUDA_LIB_DIR))))
endif
CUDA_LIB_DIR_STUBS := $(CUDA_LIB_DIR)/stubs
CUDA_BACKENDS = /gpu/cuda/ref /gpu/cuda/cublas /gpu/cuda/cublas/det /gpu/cuda/shared /gpu/cuda/gen
ifneq ($(CUDA_LIB_DIR),)
  CUDA_CPPFLAGS := -I$(CUDA_DIR)/include -isystem $(CUDA_DIR)/include -DCEED_CUDA_DIR=\"$(CUDA_DIR)\"
  $(cuda-all.c:%.c=$(OBJDIR)/%.o) $(cuda-all.c:%=%.tidy) $(cuda-all.c:%=%.tidy-fix) $(cuda-all.h:%=%.tidy-fix) : CPPFLAGS += $(CUDA_CPPFLAGS)
  $(cuda-all.cpp:%.cpp=$(OBJDIR)/%.o) $(cuda-all.cpp:%=%.tidy) $(cuda-all.cpp:%=%.tidy-fix) $(cuda-all.hpp:%=%.tidy-fix) : CPPFLAGS += $(CUDA_CPPFLAGS)
  $(cuda-all.cu:%.cu=$(OBJDIR)/%.o) : CPPFLAGS += $(CUDA_CPPFLAGS)
  PKG_LIBS += -L$(abspath $(CUDA_LIB_DIR)) -lcudart -lnvrtc -lcuda -lcublas
  PKG_STUBS_LIBS += -L$(CUDA_LIB_DIR_STUBS)
  LIBCEED_CONTAINS_CXX = 1
  CPPFLAGS      += -DCEED_NVCC='$(NVCC)'
  libceed.c     += interface/ceed-cuda.c
  libceed.c     += $(cuda-all.c)
  libceed.h     += $(cuda-all.h)
  libceed.cpp   += $(cuda-all.cpp)
  libceed.hpp   += $(cuda-all.hpp)
  libceed.cu    += $(cuda-all.cu)
  BACKENDS_MAKE += $(CUDA_BACKENDS)
endif

# HIP Backends
HIP_LIB_DIR := $(wildcard $(foreach d,lib lib64,$(ROCM_DIR)/$d/lib${HIP_LIB_NAME}.${SO_EXT}))
HIP_LIB_DIR := $(patsubst %/,%,$(dir $(firstword $(HIP_LIB_DIR))))
HIP_BACKENDS = /gpu/hip/ref /gpu/hip/shared /gpu/hip/gen /gpu/hip/hipblas /gpu/hip/hipblas/det
ifneq ($(HIP_LIB_DIR),)
  HIP_CONFIG := $(ROCM_DIR)/bin/hipconfig
  ifeq ($(HIP_LIB_NAME),CHIP)
    # chipStar hipconfig -C emits clang-only flags; keep only -D/-I/-include for gcc
    HIPCONFIG_CPPFLAGS := $(shell $(HIP_CONFIG) -C)
    HIPCONFIG_CPPFLAGS_C := $(filter-out --offload% -nohipwrapperinc --hip-path% --target%,$(HIPCONFIG_CPPFLAGS)) -I$(ROCM_DIR)/include -isystem $(ROCM_DIR)/include
  else
    HIPCONFIG_CPPFLAGS := $(subst =,,$(shell $(HIP_CONFIG) -C))
    HIPCONFIG_CPPFLAGS_C := $(HIPCONFIG_CPPFLAGS)
  endif
  $(hip-all.c:%.c=$(OBJDIR)/%.o) $(hip-all.c:%=%.tidy) $(hip-all.c:%=%.tidy-fix) $(hip-all.h:%=%.tidy-fix): CPPFLAGS += $(HIPCONFIG_CPPFLAGS_C)
  ifneq ($(CXX), $(HIPCC))
    $(hip-all.cpp:%.cpp=$(OBJDIR)/%.o) $(hip-all.cpp:%=%.tidy) $(hip-all.cpp:%=%.tidy-fix) $(hip-all.hpp:%=%.tidy-fix): CPPFLAGS += $(HIPCONFIG_CPPFLAGS_C)
  endif
  PKG_LIBS += -L$(abspath $(HIP_LIB_DIR)) -l${HIP_LIB_NAME} -lhipblas
  HIP_MAJOR_VERSION := $(shell $(HIP_CONFIG) --version | cut -d'.' -f1)
  ifeq ($(HIP_MAJOR_VERSION),7)
    PKG_LIBS += -lhiprtc
  endif
  LIBCEED_CONTAINS_CXX = 1
  libceed.c     += $(hip-all.c)
  libceed.h     += $(hip-all.h)
  libceed.cpp   += $(hip-all.cpp)
  libceed.hpp   += $(hip-all.hpp)
  libceed.hip   += $(hip-all.hip)
  BACKENDS_MAKE += $(HIP_BACKENDS)
endif

# SYCL Backends
SYCL_BACKENDS = /gpu/sycl/ref /gpu/sycl/shared /gpu/sycl/gen
ifneq ($(SYCL_DIR),)
  SYCL_LIB_DIR := $(wildcard $(foreach d,lib lib64,$(SYCL_DIR)/$d/libsycl.${SO_EXT}))
  SYCL_LIB_DIR := $(patsubst %/,%,$(dir $(firstword $(SYCL_LIB_DIR))))
endif
ifneq ($(SYCL_LIB_DIR),)
  PKG_LIBS += $(filter -fsycl -fno-sycl-id-queries-fit-in-int,$(SYCLFLAGS)) -lze_loader
  LIBCEED_CONTAINS_CXX = 1
  libceed.c     += interface/ceed-jit-tools-deprecated.c
  libceed.sycl  += $(sycl-core.cpp) $(sycl-ref.cpp) $(sycl-shared.cpp) $(sycl-gen.cpp)
  BACKENDS_MAKE += $(SYCL_BACKENDS)
endif

# MAGMA Backends
ifneq ($(wildcard $(MAGMA_DIR)/lib/libmagma.*),)
  MAGMA_ARCH=$(shell nm -g $(MAGMA_DIR)/lib/libmagma.* | grep -c "hipblas")
  ifeq ($(MAGMA_ARCH), 0)  # CUDA MAGMA
    ifneq ($(CUDA_LIB_DIR),)
      cuda_link_static = -L$(CUDA_LIB_DIR) -lcublas -lcusparse -lcudart
      cuda_link_shared = -Wl,-rpath,$(CUDA_LIB_DIR) -L$(CUDA_LIB_DIR) -lcublas -lcusparse -lcudart
      cuda_link = $(if $(wildcard $(CUDA_LIB_DIR)/libcublas.${SO_EXT}),$(cuda_link_shared),$(cuda_link_static))
      omp_link  = -fopenmp
      magma_link_static = -L$(MAGMA_DIR)/lib -lmagma $(cuda_link) $(omp_link)
      magma_link_shared = -L$(MAGMA_DIR)/lib $(cuda_link) $(omp_link) -Wl,-rpath,$(abspath $(MAGMA_DIR)/lib) -lmagma
      magma_link  := $(if $(wildcard $(MAGMA_DIR)/lib/libmagma.${SO_EXT}),$(magma_link_shared),$(magma_link_static))
      PKG_LIBS    += $(magma_link)
      libceed.c   += $(magma.c)
      libceed.h   += $(magma.h)
      libceed.cpp += $(magma.cpp)
      libceed.hpp += $(magma.hpp)
      MAGMA_CUDA_CPPFLAGS := -DADD_ -I$(MAGMA_DIR)/include -isystem $(MAGMA_DIR)/include $(CUDA_CPPFLAGS)
      $(magma.c:%.c=$(OBJDIR)/%.o) $(magma.c:%=%.tidy) $(magma.c:%=%.tidy-fix) $(magma.h:%=%.tidy-fix): CPPFLAGS += $(MAGMA_CUDA_CPPFLAGS)
      $(magma.cpp:%.cpp=$(OBJDIR)/%.o) $(magma.cpp:%=%.tidy) $(magma.cpp:%=%.tidy-fix) $(magma.hpp:%=%.tidy-fix): CPPFLAGS += $(MAGMA_CUDA_CPPFLAGS)
      MAGMA_BACKENDS = /gpu/cuda/magma /gpu/cuda/magma/det
    endif
  else  # HIP MAGMA
    ifneq ($(HIP_LIB_DIR),)
      omp_link = -fopenmp
      hip_link_static = -L$(HIP_LIB_DIR) -lhipblas -lhipsparse -lamdhip64
      hip_link_shared = -Wl,-rpath,$(HIP_LIB_DIR) -L$(HIP_LIB_DIR) -lhipblas -lhipsparse -lamdhip64
      hip_link = $(if $(wildcard $(HIP_LIB_DIR)/libhipblas.${SO_EXT}),$(hip_link_shared),$(hip_link_static))
      magma_link_static = -L$(MAGMA_DIR)/lib -lmagma $(hip_link) $(omp_link)
      magma_link_shared = -L$(MAGMA_DIR)/lib $(hip_link) $(omp_link) -Wl,-rpath,$(abspath $(MAGMA_DIR)/lib) -lmagma
      magma_link  := $(if $(wildcard $(MAGMA_DIR)/lib/libmagma.${SO_EXT}),$(magma_link_shared),$(magma_link_static))
      PKG_LIBS    += $(magma_link)
      libceed.c   += $(magma.c)
      libceed.h   += $(magma.h)
      libceed.cpp += $(magma.cpp)
      libceed.hpp += $(magma.hpp)
      MAGMA_HIP_CPPFLAGS := -DADD_ -DCEED_MAGMA_USE_HIP -I$(MAGMA_DIR)/include -isystem $(MAGMA_DIR)/include $(HIPCONFIG_CPPFLAGS_C)
      $(magma.c:%.c=$(OBJDIR)/%.o) $(magma.c:%=%.tidy) $(magma.c:%=%.tidy-fix) $(magma.h:%=%.tidy-fix): CPPFLAGS += $(MAGMA_HIP_CPPFLAGS)
      $(magma.cpp:%.cpp=$(OBJDIR)/%.o) $(magma.cpp:%=%.tidy) $(magma.cpp:%=%.tidy-fix) $(magma.hpp:%=%.tidy-fix): CPPFLAGS += $(MAGMA_HIP_CPPFLAGS)
      MAGMA_BACKENDS = /gpu/hip/magma /gpu/hip/magma/det
    endif
  endif
  LIBCEED_CONTAINS_CXX = 1
  BACKENDS_MAKE += $(MAGMA_BACKENDS)
endif

# CUTLASS Backend
ifneq ($(wildcard $(CUTLASS_DIR)/include/cutlass/cutlass.h),)
  ifneq ($(CUDA_LIB_DIR),)
    libceed.c  += $(cutlass.c)
    libceed.h  += $(cutlass.h)
    $(cutlass.c:%.c=$(OBJDIR)/%.o) $(cutlass.c:%=%.tidy) $(cutlass.c:%=%.tidy-fix) $(cutlass.h:%=%.tidy-fix) : CPPFLAGS += $(CUDA_CPPFLAGS) -DCEED_CUTLASS_DIR=\"$(abspath $(CUTLASS_DIR))\"
    CUTLASS_BACKENDS = /gpu/cuda/cutlass
  endif
endif
BACKENDS_MAKE += $(CUTLASS_BACKENDS)

CPPFLAGS += -DCEED_CPU_LINK_ARGS='$(CEED_CPU_LINK_ARGS)'

# Kokkos Backend (requires Kokkos built with CUDA)
KOKKOS_CUDA := $(shell grep -qsE '^$(HASH)define KOKKOS_ENABLE_CUDA( |$$)' $(KOKKOS_DIR)/include/KokkosCore_config.h && echo 1) # looks for '#define KOKKOS_ENABLE_CUDA' in the kokkos config file
ifneq ($(and $(KOKKOS_CUDA),$(CUDA_LIB_DIR)),) # enters inside if kokkos has cuda enabled & cuda is installed
  KOKKOS_CXXFLAGS ?= -std=c++20 --extended-lambda # extra compiler flags
  kokkos.o := $(kokkos.cpp:%.cpp=$(OBJDIR)/%.o) # converting the list of kokkos .cpp backend files to .o, so that we can append the nvcc_wrapper
  $(kokkos.o) : CXX := $(abspath $(KOKKOS_DIR))/bin/nvcc_wrapper
  $(kokkos.o) : CXXFLAGS := $(filter-out -std=c++11 -MMD -MP,$(CXXFLAGS)) $(KOKKOS_CXXFLAGS) $(if $(strip $(CUDA_ARCH)),-arch=$(CUDA_ARCH)) # without -arch, nvcc_wrapper defaults to sm_80
  $(kokkos.o) $(kokkos.cpp:%=%.tidy) $(kokkos.cpp:%=%.tidy-fix) $(kokkos.hpp:%=%.tidy-fix) : CPPFLAGS += -isystem $(abspath $(KOKKOS_DIR))/include $(CUDA_CPPFLAGS)
  PKG_LIBS            += -L$(abspath $(KOKKOS_DIR))/lib -L$(abspath $(KOKKOS_DIR))/lib64 -lkokkoscontainers -lkokkoscore -ldl
  LIBCEED_CONTAINS_CXX = 1
  libceed.cpp         += $(kokkos.cpp)
  libceed.hpp         += $(kokkos.hpp)
  KOKKOS_BACKENDS      = /gpu/cuda/kokkos
endif
BACKENDS_MAKE += $(KOKKOS_BACKENDS)

BACKENDS ?= $(BACKENDS_MAKE)
export BACKENDS

# ------------------------------------------------------------
# CXX
# ------------------------------------------------------------

ifeq ($(LIBCEED_CONTAINS_CXX),1)
  PKG_LIBS += $(LIBCXX)
  ifneq ($(SYCL_LIB_DIR),)
    $(libceed) : LINK = $(SYCLCXX)
    $(libceed) : CEED_LDFLAGS += $(filter -fsycl -fno-sycl-id-queries-fit-in-int,$(SYCLFLAGS))
  else
    $(libceed) : LINK = $(CXX)
  endif
endif

# ------------------------------------------------------------
# Linker Flags
# ------------------------------------------------------------

_pkg_ldflags = $(sort $(filter -L%,$(PKG_LIBS)))
_pkg_ldlibs = $(sort $(filter-out -Wl%,$(filter-out -L%,$(PKG_LIBS))))
pkgconfig-libs-private = $(_pkg_ldflags) $(sort $(CEED_LDFLAGS) $(_pkg_ldlibs) $(CEED_LDLIBS))

$(libceed) : CEED_LDFLAGS += $(_pkg_ldflags) $(_pkg_ldflags:-L%=-Wl,-rpath,%) $(PKG_STUBS_LIBS)
$(libceed) : CEED_LDLIBS  += $(_pkg_ldlibs)
ifeq ($(STATIC),1)
  $(examples) $(tests) : CEED_LDFLAGS += $(EM_LDFLAGS) $(_pkg_ldflags) $(_pkg_ldflags:-L%=-Wl,-rpath,%) $(PKG_STUBS_LIBS)
  $(examples) $(tests) : CEED_LDLIBS  += $(_pkg_ldlibs)
endif

# ------------------------------------------------------------
# Building core library components
# ------------------------------------------------------------

# File names *-weak.c contain weak symbol definitions, which must be listed last
# when creating shared or static libraries.
weak_last = $(filter-out %-weak.o,$(1)) $(filter %-weak.o,$(1))

libceed.o = $(libceed.c:%.c=$(OBJDIR)/%.o) $(libceed.cpp:%.cpp=$(OBJDIR)/%.o) $(libceed.cu:%.cu=$(OBJDIR)/%.o) $(libceed.hip:%.hip.cpp=$(OBJDIR)/%.o) $(libceed.sycl:%.sycl.cpp=$(OBJDIR)/%.o)
$(filter %fortran.o,$(libceed.o)) : CPPFLAGS += $(if $(filter 1,$(UNDERSCORE)),-DUNDERSCORE)
$(libceed.o): | info-backends
$(libceed.so) : $(call weak_last,$(libceed.o)) | $$(@D)/.DIR
	$(call quiet,LINK) $(LDFLAGS) $(CEED_LDFLAGS) -shared -o $@ $^ $(CEED_LDLIBS) $(LDLIBS)

$(libceed.a) : $(call weak_last,$(libceed.o)) | $$(@D)/.DIR
	$(call quiet,AR) $(ARFLAGS) $@ $^

$(OBJDIR)/%.o : $(CURDIR)/%.c | $$(@D)/.DIR
	$(call quiet,CC) $(CPPFLAGS) $(CFLAGS) $(CONFIGFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%.o : $(CURDIR)/%.cpp | $$(@D)/.DIR
	$(call quiet,CXX) $(CPPFLAGS) $(CXXFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%.o : $(CURDIR)/%.cu | $$(@D)/.DIR
	$(call quiet,NVCC) $(filter-out -Wno-unused-function, $(CPPFLAGS)) $(NVCCFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%.o : $(CURDIR)/%.hip.cpp | $$(@D)/.DIR
	$(call quiet,HIPCC) $(CPPFLAGS) $(HIPCCFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%.o : $(CURDIR)/%.sycl.cpp | $$(@D)/.DIR
	$(call quiet,SYCLCXX) $(SYCLFLAGS) $(CPPFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%.o : $(CURDIR)/%.sycl.cpp | $$(@D)/.DIR
	$(call quiet,SYCLCXX) $(SYCLFLAGS) $(CPPFLAGS) -c -o $@ $(abspath $<)

$(OBJDIR)/%$(EXE_SUFFIX) : tests/%.c | $$(@D)/.DIR
	$(call quiet,LINK.c) $(CEED_LDFLAGS) -o $@ $(abspath $<) $(CEED_LIBS) $(CEED_LDLIBS) $(LDLIBS) -I./tests/test-include

$(OBJDIR)/%$(EXE_SUFFIX) : tests/%.f90 | $$(@D)/.DIR
	$(call quiet,LINK.F) -DSOURCE_DIR='"$(abspath $(<D))/"' $(CEED_LDFLAGS) -o $@ $(abspath $<) $(CEED_LIBS) $(CEED_LDLIBS) $(LDLIBS)

$(OBJDIR)/%$(EXE_SUFFIX) : examples/ceed/%.f90 | $$(@D)/.DIR
	$(call quiet,LINK.F) -DSOURCE_DIR='"$(abspath $(<D))/"' $(CEED_LDFLAGS) -o $@ $(abspath $<) $(CEED_LIBS) $(CEED_LDLIBS) $(LDLIBS)

# ------------------------------------------------------------
# Building examples
# ------------------------------------------------------------

# CEED examples
$(OBJDIR)/%$(EXE_SUFFIX) : examples/ceed/%.c lib | $$(@D)/.DIR
	+$(MAKE) -C examples/ceed CEED_DIR="$(PWD)" OPT="$(OPT)" LDFLAGS="$(CEED_LDFLAGS)" $*
	cp examples/ceed/$* $@

# deal.II
# Note: Invoking deal.II's CMAKE build system here
.NOPARALLEL: dealii
dealii :
	mkdir -p examples/deal.II/build
	cmake -B examples/deal.II/build -S examples/deal.II -DDEAL_II_DIR=$(DEAL_II_DIR) -DCEED_DIR="$(PWD)"
	+$(call quiet,MAKE) -C examples/deal.II/build

$(OBJDIR)/dealii-% : examples/deal.II/*.cc examples/deal.II/*.h lib dealii | $$(@D)/.DIR
	cp examples/deal.II/build/$* $@

# MFEM
$(OBJDIR)/mfem-% : examples/mfem/%.cpp lib | $$(@D)/.DIR
	+$(MAKE) -C examples/mfem CEED_DIR="$(PWD)" MFEM_DIR="$(abspath $(MFEM_DIR))" CXX=$(CXX) $*
	cp examples/mfem/$* $@

# Nek5000
# Note: Multiple Nek files cannot be built in parallel. The '+' here enables
#       this single Nek bps file to be built in parallel with other examples,
#       such as when calling `make prove-all -j2`.
$(OBJDIR)/nek-bps : examples/nek/bps/bps.usr examples/nek/nek-examples.sh lib | $$(@D)/.DIR
	+$(MAKE) -C examples MPI=$(MPI) CEED_DIR="$(PWD)" NEK5K_DIR="$(abspath $(NEK5K_DIR))" nek
	mv examples/nek/build/bps $(OBJDIR)/bps
	cp examples/nek/nek-examples.sh $(OBJDIR)/nek-bps

# Rust QFunctions
$(OBJDIR)/rustqfunctions-% : examples/rust-qfunctions/%.c lib | $$(@D)/.DIR
	+$(MAKE) -C examples/rust-qfunctions CEED_DIR="$(PWD)"
	cp examples/rust-qfunctions/$* $@

# PETSc
# Several executables have common utilities, but we can't build the utilities
# from separate submake invocations because they'll compete with each
# other/corrupt output. So we put it in this utility library, but we don't want
# to manually list source dependencies up at this level, so we'll just always
# call recursive make to check that this utility is up to date.
examples/petsc/libutils.a.PHONY: lib
	+$(call quiet,MAKE) -C examples/petsc CEED_DIR=`pwd` AR=$(AR) ARFLAGS=$(ARFLAGS) \
	  PETSC_DIR="$(abspath $(PETSC_DIR))" OPT="$(OPT)" $(basename $(@F))

$(OBJDIR)/petsc-% : examples/petsc/%.c examples/petsc/libutils.a.PHONY lib | $$(@D)/.DIR
	+$(call quiet,MAKE) -C examples/petsc CEED_DIR=`pwd` \
	  PETSC_DIR="$(abspath $(PETSC_DIR))" OPT="$(OPT)" $*
	cp examples/petsc/$* $@

# Fluid dynamics proxy application
$(OBJDIR)/fluids-% : examples/fluids/%.c examples/fluids/src/*.c examples/fluids/*.h examples/fluids/include/*.h examples/fluids/problems/*.c examples/fluids/qfunctions/*.h lib examples/fluids/Makefile | $$(@D)/.DIR
	+$(call quiet,MAKE) -C examples/fluids CEED_DIR=`pwd` \
	  PETSC_DIR="$(abspath $(PETSC_DIR))" OPT="$(OPT)" $*
	cp examples/fluids/$* $@

# Solid mechanics proxy application
$(OBJDIR)/solids-% : examples/solids/%.c examples/solids/%.h \
    examples/solids/problems/*.c examples/solids/src/*.c \
    examples/solids/include/*.h examples/solids/problems/*.h examples/solids/qfunctions/*.h \
    lib | $$(@D)/.DIR
	+$(call quiet,MAKE) -C examples/solids CEED_DIR=`pwd` \
	  PETSC_DIR="$(abspath $(PETSC_DIR))" OPT="$(OPT)" $*
	cp examples/solids/$* $@

examples      : $(allexamples)
ceedexamples  : $(examples)
nekexamples   : $(nekexamples)
mfemexamples  : $(mfemexamples)
petscexamples : $(petscexamples)

rustqfunctionsexamples : $(rustqfunctionsexamples)

external_examples := \
	$(if $(MFEM_DIR),$(mfemexamples)) \
	$(if $(PETSC_DIR),$(petscexamples)) \
	$(if $(NEK5K_DIR),$(nekexamples)) \
	$(if $(DEAL_II_DIR),$(dealiiexamples)) \
	$(if $(PETSC_DIR),$(fluidsexamples)) \
	$(if $(PETSC_DIR),$(solidsexamples)) \
	$(if $(or $(CEED_USE_CLANG_CUDA),$(CEED_CLANG_CUDA_CXX)),$(rustqfunctionsexamples))

allexamples = $(examples) $(external_examples)

$(examples) : lib
$(tests) : lib
$(tests) $(examples) : override LDFLAGS += $(if $(STATIC),,-Wl,-rpath,$(abspath $(LIBDIR))) -L$(LIBDIR)


# ------------------------------------------------------------
# Testing
# ------------------------------------------------------------

# Set number processes for testing
NPROC_TEST ?= 1
export NPROC_TEST

# Set pool size for testing
NPROC_POOL ?= 1
export NPROC_POOL

run-% : $(OBJDIR)/%
	@$(PYTHON) tests/junit.py --mode tap --ceed-backends $(BACKENDS) --nproc $(NPROC_TEST) --pool-size $(NPROC_POOL) --search '$(subsearch)' $(<:$(OBJDIR)/%=%)

# The test and prove targets can be controlled via pattern searches.  The
# default is to run tests and those examples that have no external dependencies.
# Examples of finer grained control:
#
#   make test search='petsc mfem'      # PETSc and MFEM examples
#   make prove search='t3'             # t3xx series tests
#   make junit search='ex petsc'       # core ex* and PETSc tests
search ?= t ex
realsearch = $(search:%=%%)
matched = $(foreach pattern,$(realsearch),$(filter $(OBJDIR)/$(pattern),$(tests) $(allexamples)))
subsearch ?= .*
JUNIT_BATCH ?= ''

# Test core libCEED
test : $(matched:$(OBJDIR)/%=run-%)

# Run test target in parallel
tst : ;@$(MAKE) $(MFLAGS) V=$(V) test
# CPU C tests only for backend %
ctc-% : $(ctests);@$(foreach tst,$(ctests),$(tst) /cpu/$*;)

# Testing with TAP format
# https://testanything.org/tap-specification.html
prove : $(matched)
	$(info Testing backends: $(BACKENDS))
	$(PROVE) $(PROVE_OPTS) --exec '$(PYTHON) tests/junit.py' $(matched:$(OBJDIR)/%=%) :: --mode tap --ceed-backends $(BACKENDS) --nproc $(NPROC_TEST) --pool-size $(NPROC_POOL) --search '$(subsearch)'
# Run prove target in parallel
prv : ;@$(MAKE) $(MFLAGS) V=$(V) prove

prove-all :
	+$(MAKE) prove realsearch=%

junit-% : $(OBJDIR)/%
	@printf "  %10s %s\n" TEST $(<:$(OBJDIR)/%=%); $(PYTHON) tests/junit.py --ceed-backends $(BACKENDS) --nproc $(NPROC_TEST) --pool-size $(NPROC_POOL) --search '$(subsearch)' --junit-batch $(JUNIT_BATCH) $(<:$(OBJDIR)/%=%)

junit : $(matched:$(OBJDIR)/%=junit-%)

all: $(alltests)

# Benchmarks
allbenchmarks = petsc-bps
bench_targets = $(addprefix bench-,$(allbenchmarks))
.PHONY: $(bench_targets) benchmarks
$(bench_targets): bench-%: $(OBJDIR)/%
	cd benchmarks && ./benchmark.sh --ceed "$(BACKENDS)" -r $(*).sh
benchmarks: $(bench_targets)

COLON := :
ESCAPED_COLON := \:
pkgconfig-libs-private.clean = $(shell echo $(pkgconfig-libs-private) | $(SED) 's/:/\\:/g')
$(ceed.pc) : pkgconfig-prefix = $(abspath .)
$(OBJDIR)/ceed.pc : pkgconfig-prefix = $(prefix)
.INTERMEDIATE : $(OBJDIR)/ceed.pc
%/ceed.pc : ceed.pc.template | $$(@D)/.DIR
	@$(SED) \
	    -e "s:%prefix%:$(pkgconfig-prefix):" \
	    -e "s:%opt%:$(OPT):" \
	    -e "s:%libs_private%:$(pkgconfig-libs-private.clean):" $< > $@

GIT_DESCRIBE = $(shell git -c safe.directory=$PWD describe --always --dirty 2>/dev/null || printf "unknown\n")

$(OBJDIR)/interface/ceed-config.o: Makefile
$(OBJDIR)/interface/ceed-config.o: CONFIGFLAGS += -DCEED_GIT_VERSION="\"$(GIT_DESCRIBE)\""
$(OBJDIR)/interface/ceed-config.o: CONFIGFLAGS += -DCEED_BUILD_CONFIGURATION="\"// Build Configuration:$(foreach v,$(CONFIG_VARS),\n$(v) = $($(v)))\""

$(OBJDIR)/interface/ceed-jit-source-root-default.o : CPPFLAGS += -DCEED_JIT_SOURCE_ROOT_DEFAULT="\"$(abspath ./include)/\""
$(OBJDIR)/interface/ceed-jit-source-root-install.o : CPPFLAGS += -DCEED_JIT_SOURCE_ROOT_DEFAULT="\"$(abspath $(includedir))/\""


# ------------------------------------------------------------
# Installation
# ------------------------------------------------------------

install : lib $(OBJDIR)/ceed.pc
	$(INSTALL) -d $(addprefix $(if $(DESTDIR),"$(DESTDIR)"),"$(includedir)"\
	  "$(includedir)/ceed/" "$(includedir)/ceed/jit-source/"\
	  "$(includedir)/ceed/jit-source/cpu-gen/"\
	  "$(includedir)/ceed/jit-source/cuda/" "$(includedir)/ceed/jit-source/hip/"\
	  "$(includedir)/ceed/jit-source/gallery/" "$(includedir)/ceed/jit-source/magma/"\
	  "$(includedir)/ceed/jit-source/sycl/" "$(libdir)" "$(pkgconfigdir)")
	$(INSTALL_DATA) include/ceed/ceed.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/deprecated.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/types.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/ceed-f32.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/ceed-f64.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/fortran.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/backend.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/macros.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/ceed-env.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/ceed-env-list.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/cuda.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) include/ceed/hip.h "$(DESTDIR)$(includedir)/ceed/"
	$(INSTALL_DATA) $(libceed) "$(DESTDIR)$(libdir)/"
	$(INSTALL_DATA) $(OBJDIR)/ceed.pc "$(DESTDIR)$(pkgconfigdir)/"
	$(INSTALL_DATA) include/ceed.h "$(DESTDIR)$(includedir)/"
	$(INSTALL_DATA) include/ceedf.h "$(DESTDIR)$(includedir)/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/cpu-gen/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/cpu-gen/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/cuda/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/cuda/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/hip/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/hip/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/gallery/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/gallery/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/magma/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/magma/"
	$(INSTALL_DATA) $(wildcard include/ceed/jit-source/sycl/*.h) "$(DESTDIR)$(includedir)/ceed/jit-source/sycl/"


# ------------------------------------------------------------
# Cleaning
# ------------------------------------------------------------

cln clean :
	$(RM) -r $(OBJDIR) $(LIBDIR) dist *egg* .pytest_cache *cffi*
	$(call quiet,MAKE) -C examples clean NEK5K_DIR="$(abspath $(NEK5K_DIR))"
	$(call quiet,MAKE) -C python/tests clean

distclean : clean clean-cache
	$(RM) -r doc/html doc/sphinx/build $(CONFIG)

clean-cache:
	rm -rf $(CEED_CACHE_BASE_DIR)/libCEED


# ------------------------------------------------------------
# Documentation
# ------------------------------------------------------------

DOXYGEN ?= doxygen

doxygen :
	$(DOXYGEN) -q Doxyfile

doc-html doc-latexpdf doc-epub doc-livehtml : doc-% : doxygen
	make -C doc/sphinx $*

doc : doc-html


# ------------------------------------------------------------
# Linting utilities
# ------------------------------------------------------------

# Tidy-fix for hard to handle formatting fixes
CLANG_TIDY      ?= clang-tidy
TIDY_FIX_OPTS   ?= --quiet --header-filter='$(abspath .)/.*' --config-file=.clang-tidy-fix --format-style=file --fix

# clang-tidy doesn't like the missing AD includes or the model lists
tidy-fix-excl.h := include/ceedf.h include/ceed/fortran.h include/ceed/cuda.h include/ceed/hip.h include/ceed/deprecated.h $(wildcard tests/t*-f.h) $(wildcard examples/ceed/ex*-f.h) $(wildcard backends/ceed-backend-list*.h)
tidy-fix-excl.h += $(wildcard $(wildcard include/ceed/jit-source/cpu-gen/*.h) $(wildcard include/ceed/jit-source/cuda/*.h) $(wildcard include/ceed/jit-source/hip/*.h) include/ceed/jit-source/sycl/*.h) $(wildcard include/ceed/jit-source/magma/*.h)
tidy-fix.h      := $(filter-out $(tidy-fix-excl.h), $(libceed.h))

tidy-fix-h   : $(tidy-fix.h:%=%.tidy-fix)
tidy-fix-hpp : $(libceed.hpp:%=%.tidy-fix)
tidy-fix-c   : $(libceed.c:%=%.tidy-fix)
tidy-fix-cpp : $(libceed.cpp:%=%.tidy-fix)

%.h.tidy-fix : %.h
	$(call quiet,CLANG_TIDY) $(TIDY_FIX_OPTS) $^ -- $(CPPFLAGS) --std=c11 -DCEED_JIT_SOURCE_ROOT_DEFAULT="\"$(abspath ./include)/\"" -DCEED_GIT_VERSION="\"$(GIT_DESCRIBE)\"" -DCEED_BUILD_CONFIGURATION="\"// Build Configuration:$(foreach v,$(CONFIG_VARS),\n$(v) = $($(v)))\"" 2>&1 1>/dev/null

%.c.tidy-fix : %.c
	$(call quiet,CLANG_TIDY) $(TIDY_FIX_OPTS) $^ -- $(CPPFLAGS) --std=c11 -DCEED_JIT_SOURCE_ROOT_DEFAULT="\"$(abspath ./include)/\"" -DCEED_GIT_VERSION="\"$(GIT_DESCRIBE)\"" -DCEED_BUILD_CONFIGURATION="\"// Build Configuration:$(foreach v,$(CONFIG_VARS),\n$(v) = $($(v)))\"" 2>&1 1>/dev/null

%.hpp.tidy-fix : %.hpp
	$(call quiet,CLANG_TIDY) $(TIDY_FIX_OPTS) $^ -- $(CPPFLAGS) --std=c++11 2>&1 1>/dev/null

%.cpp.tidy-fix : %.cpp
	$(call quiet,CLANG_TIDY) $(TIDY_FIX_OPTS) $^ -- $(CPPFLAGS) --std=c++11 2>&1 1>/dev/null

# note, headers need to be done first
tidy-fix : tidy-fix-h tidy-fix-hpp tidy-fix-c tidy-fix-cpp

# Style/Format
CLANG_FORMAT      ?= clang-format
CLANG_FORMAT_OPTS += -style=file -i
AUTOPEP8          ?= autopep8
AUTOPEP8_OPTS     += --in-place --aggressive --max-line-length 120

format.ch := $(filter-out include/ceedf.h $(wildcard tests/t*-f.h) $(wildcard examples/ceed/ex*-f.h), $(shell git ls-files '*.[ch]pp' '*.[ch]' '*.cu'))
format.py := $(filter-out tests/junit-xml/junit_xml/__init__.py, $(shell git ls-files '*.py'))
format.ot := $(filter-out doc/sphinx/source/CHANGELOG.md doc/sphinx/source/CODE_OF_CONDUCT.md doc/sphinx/source/CONTRIBUTING.md, $(shell git ls-files '*.md' '*.f90'))

format-c  :
	$(call quiet,CLANG_FORMAT) $(CLANG_FORMAT_OPTS) $(format.ch)
	@$(MAKE) -j1 --no-print-directory --no-keep-going tidy-fix

format-py :
	$(call quiet,AUTOPEP8) $(AUTOPEP8_OPTS) $(format.py)

format-ot :
	@$(call quiet,SED) -r 's/\s+$$//' -i $(format.ot)

format : format-c format-py format-ot

# Tidy
CLANG_TIDY ?= clang-tidy

%.c.tidy  : %.c
	$(call quiet,CLANG_TIDY) $(TIDY_OPTS) $^ -- $(CPPFLAGS) --std=c11 -I$(CUDA_DIR)/include -I$(ROCM_DIR)/include -DCEED_JIT_SOURCE_ROOT_DEFAULT="\"$(abspath ./include)/\"" -DCEED_GIT_VERSION="\"$(GIT_DESCRIBE)\"" -DCEED_BUILD_CONFIGURATION="\"// Build Configuration:$(foreach v,$(CONFIG_VARS),\n$(v) = $($(v)))\""
%.cpp.tidy : %.cpp
	$(call quiet,CLANG_TIDY) $(TIDY_OPTS) $^ -- $(CPPFLAGS) --std=c++11 -I$(CUDA_DIR)/include -I$(ROCM_DIR)/include

tidy-c   : $(libceed.c:%=%.tidy)
tidy-cpp : $(libceed.cpp:%=%.tidy)

tidy : tidy-c tidy-cpp

# Combined
lint : format tidy

# Vermin - python version requirements
VERMIN      ?= vermin
VERMIN_OPTS += -t=3.8- --violations

vermin :
	$(VERMIN) $(VERMIN_OPTS) $(format.py)

# Include-What-You-Use
ifneq ($(wildcard ../iwyu/*),)
  IWYU_DIR ?= ../iwyu
  IWYU_CC  ?= $(IWYU_DIR)/build/bin/include-what-you-use
endif
iwyu :
	$(MAKE) -B CC=$(IWYU_CC)

print :
	@echo $(VAR)=$($(VAR))

# ------------------------------------------------------------
# Configuration caching
# ------------------------------------------------------------

# "make configure" detects any variables passed on the command line or
# previously set in config.mk, caching them in config.mk as simple
# (:=) variables.  Variables set in config.mk or on the command line
# take precedence over the defaults provided in the file.  Typical
# usage:
#
#   make configure CC=/path/to/my/cc CUDA_DIR=/opt/cuda
#   make
#   make prove
#
# The values in the file can be updated by passing them on the command
# line, e.g.,
#
#   make configure CC=/path/to/other/clang

# All variables to consider for caching
CONFIG_VARS = CC CXX FC NVCC NVCC_CXX HIPCC \
  OPT CFLAGS CPPFLAGS CXXFLAGS FFLAGS NVCCFLAGS HIPCCFLAGS SYCLFLAGS \
  AR ARFLAGS LDFLAGS LDLIBS LIBCXX SED \
  MAGMA_DIR CUTLASS_DIR XSMM_DIR CUDA_DIR CUDA_ARCH CUDA_TARGETS \
  MFEM_DIR PETSC_DIR NEK5K_DIR ROCM_DIR HIP_ARCH SYCL_DIR \
  KOKKOS_DIR KOKKOS_CXXFLAGS

# $(call needs_save,CFLAGS) returns true (a nonempty string) if CFLAGS
# was set on the command line or in config.mk (where it will appear as
# a simple variable).
needs_save = $(or $(filter command line,$(origin $(1))),$(filter simple,$(flavor $(1))))

configure :
	$(file > $(CONFIG))
	$(foreach v,$(CONFIG_VARS),$(if $(call needs_save,$(v)),$(file >> $(CONFIG),$(v) := $($(v)))))
	@echo "Configuration cached in $(CONFIG):"
	@cat $(CONFIG)


# ------------------------------------------------------------
# Building Python wheels for deployment
# ------------------------------------------------------------

wheel : export MARCHFLAG = -march=generic
wheel : export WHEEL_PLAT = manylinux2010_x86_64
wheel :
	docker run -it --user $(shell id -u):$(shell id -g) --rm -v $(PWD):/io -w /io \
	  -e MARCHFLAG -e WHEEL_PLAT \
	  quay.io/pypa/$(WHEEL_PLAT) python/make-wheels.sh

# ------------------------------------------------------------
# Phony targets
# ------------------------------------------------------------

# These targets are not files but rather commands to run
.PHONY : all cln clean doxygen doc format lib install par print test tst prove prv prove-all junit examples tidy iwyu info info-backends info-backends-all configure wheel


# Include *.d deps when not -B = --always-make: useful if the paths are wonky in a container
-include $(if $(filter B,$(MAKEFLAGS)),,$(libceed.c:%.c=$(OBJDIR)/%.d) $(libceed.cpp:%.cpp=$(OBJDIR)/%.d) $(tests.c:tests/%.c=$(OBJDIR)/%.d))
