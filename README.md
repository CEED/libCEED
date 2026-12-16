# libCEED: Efficient Extensible Discretization

[![GitHub Actions][github-badge]][github-link]
[![GitLab-CI][gitlab-badge]][gitlab-link]
[![Code coverage][codecov-badge]][codecov-link]
[![BSD-2-Clause][license-badge]][license-link]
[![Documentation][doc-badge]][doc-link]
[![JOSS paper][joss-badge]][joss-link]
[![Binder][binder-badge]][binder-link]

## Summary and Purpose

<!-- summary-inclusion -->

libCEED provides fast algebra for element-based discretizations, designed for performance portability, run-time flexibility, and clean embedding in higher level libraries and applications.
It offers a C99 interface as well as bindings for Fortran, Python, Julia, and Rust.
While our focus is on high-order finite elements, the approach is mostly algebraic and thus applicable to other discretizations in factored form, as explained in the implementation portion of the [documentation](https://libceed.org/en/latest/api) and the [user manual](https://libceed.org/_/downloads/en/latest/pdf/).

One of the challenges with high-order methods is that a global sparse matrix is no longer a good representation of a high-order linear operator, both with respect to the FLOPs needed for its evaluation, as well as the memory transfer needed for a matvec.
Thus, high-order methods require a new "format" that still represents a linear (or more generally non-linear) operator, but not through a sparse matrix.

The goal of libCEED is to propose such a format, as well as supporting implementations and data structures, that enable efficient operator evaluation on a variety of computational device types (CPUs, GPUs, etc.).
This new operator description is based on algebraically [factored form](https://libceed.org/en/latest/libCEEDapi/#finite-element-operator-decomposition), which is easy to incorporate in a wide variety of applications, without significant refactoring of their own discretization infrastructure.

<!-- summary-inclusion-end -->

The repository is part of the [CEED software suite](http://ceed.exascaleproject.org/software/), a collection of software benchmarks, miniapps, libraries and APIs for efficient exascale discretizations based on high-order finite element and spectral element methods.
See <http://github.com/ceed> for more information and source code availability.

The CEED research was supported by the [Exascale Computing Project](https://exascaleproject.org/exascale-computing-project) (17-SC-20-SC), a collaborative effort of two U.S. Department of Energy organizations (Office of Science and the National Nuclear Security Administration) responsible for the planning and preparation of a [capable exascale ecosystem](https://exascaleproject.org/what-is-exascale), including software, applications, hardware, advanced system engineering and early testbed platforms, in support of the nation’s exascale computing imperative.

For more details on the CEED API see the [documentation](https://libceed.org/en/latest) and the [user manual](https://libceed.org/_/downloads/en/latest/pdf/).

<!-- getting-started-inclusion -->

## Building

The CEED library, `libceed`, is a C99 library with no required dependencies, and with Fortran, Python, Julia, and Rust interfaces.
It can be built using:

```console
$ make
```

or, with optimization flags:

```console
$ make OPT='-O3 -march=skylake-avx512 -ffp-contract=fast'
```

These optimization flags are used by all languages (C, C++, Fortran) and this makefile variable can also be set for testing and examples (below).

The library attempts to automatically detect support for the AVX instruction set using gcc-style compiler options for the host.
Support may need to be manually specified via:

```console
$ make AVX=1
```

or:

```console
$ make AVX=0
```

Similarly, the library attempts to automatically detect support for SVE and SME instructions.
Support may be manually specified via `SVE=1` and `SME=1` as above.

if your compiler does not support gcc-style options, if you are cross compiling, etc.

To enable CUDA support, add `CUDA_DIR=/opt/cuda` or an appropriate directory to your `make` invocation.
To target one or more CUDA architectures, pass a space-separated `CUDA_TARGETS` list:

```console
$ make CUDA_DIR=/opt/cuda CUDA_TARGETS='sm_80 sm_90'
```

To enable HIP support, add `ROCM_DIR=/opt/rocm` or an appropriate directory.
To enable SYCL support, add `SYCL_DIR=/opt/sycl` or an appropriate directory.
Note that SYCL backends require building with oneAPI compilers as well:

```console
$ . /opt/intel/oneapi/setvars.sh
$ make SYCL_DIR=/opt/intel/oneapi/compiler/latest/linux SYCLCXX=icpx CC=icx CXX=icpx
```

The library can be configured for host applications which use OpenMP paralellism via:

```console
$ make OPENMP=1
```

which will allow operators created and applied from different threads inside an `omp parallel` region.

To store these or other arguments as defaults for future invocations of `make`, use:

```console
$ make configure CUDA_DIR=/usr/local/cuda ROCM_DIR=/opt/rocm OPT='-O3 -march=znver2'
```

which stores these variables in `config.mk`.

### WebAssembly

libCEED can be built for WASM using [Emscripten](https://emscripten.org). For example, one can build the library and run a standalone WASM executable using

``` console
$ emmake make build/ex2-surface.wasm
$ wasmer build/ex2-surface.wasm -- -s 200000
```

## Additional Language Interfaces

The Fortran interface is built alongside the library automatically.

Python users can install using:

```console
$ pip install libceed
```

or in a clone of the repository via `pip install .`.

Julia users can install using:

```console
$ julia
julia> ]
pkg> add LibCEED
```

See the [LibCEED.jl documentation](http://ceed.exascaleproject.org/libCEED-julia-docs/dev) for more information.

Rust users can include libCEED via `Cargo.toml`:

```toml
[dependencies]
libceed = "1.1.2"
```

See the [Cargo documentation](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#specifying-dependencies-from-git-repositories) for details.

## Testing

The test suite produces [TAP](https://testanything.org) output and is run by:

```console
$ make test
```

or, using the `prove` tool distributed with Perl (recommended):

```console
$ make prove
```

## Backends

There are multiple supported backends, which can be selected at runtime in the examples:

| CEED resource                | Backend                                                | Deterministic Capable |
| :--------------------------- | :----------------------------------------------------- | :-------------------- |
| **CPU Native**               |                                                        |                       |
| `/cpu/self/ref/serial`       | Serial reference implementation                        | Yes                   |
| `/cpu/self/ref/blocked`      | Blocked reference implementation                       | Yes                   |
| `/cpu/self/opt/serial`       | Serial optimized C implementation                      | Yes                   |
| `/cpu/self/opt/blocked`      | Blocked optimized C implementation                     | Yes                   |
| `/cpu/self/gen/serial`       | Optimized serial implementation using code generation  | Yes                   |
| `/cpu/self/gen/blocked`      | Optimized blocked implementation using code generation | Yes                   |
| **CPU Valgrind**             |                                                        |                       |
| `/cpu/self/memcheck/*`       | Memcheck backends, undefined value checks              | Yes                   |
| **CPU AVX Intrinsics**       |                                                        |                       |
| `/cpu/self/avx/serial`       | Serial AVX implementation                              | Yes                   |
| `/cpu/self/avx/blocked`      | Blocked AVX implementation                             | Yes                   |
| **CPU ARM Intrinsics**       |                                                        |                       |
| `/cpu/self/sve/serial`       | Serial ARM SVE implementation                          | Yes                   |
| `/cpu/self/sve/blocked`      | Blocked ARM SVE implementation                         | Yes                   |
| `/cpu/self/sme/serial`       | Serial ARM SME implementation                          | Yes                   |
| `/cpu/self/sme/blocked`      | Blocked ARM SME implementation                         | Yes                   |
| **CPU LIBXSMM**              |                                                        |                       |
| `/cpu/self/xsmm/serial`      | Serial LIBXSMM implementation                          | Yes                   |
| `/cpu/self/xsmm/blocked`     | Blocked LIBXSMM implementation                         | Yes                   |
| `/cpu/self/gen/xsmm/serial`  | Optimized serial implementation using code generation  | Yes                   |
| `/cpu/self/gen/xsmm/blocked` | Optimized blocked implementation using code generation | Yes                   |
| **CUDA Native**              |                                                        |                       |
| `/gpu/cuda/ref`              | Reference pure CUDA kernels                            | Yes                   |
| `/gpu/cuda/shared`           | Optimized pure CUDA kernels using shared memory        | Yes                   |
| `/gpu/cuda/cublas`           | Uses cuBLAS GEMM for non-tensor basis operations       | No                    |
| `/gpu/cuda/cublas/det`       | Uses cuBLAS GEMM for non-tensor basis operations       | Yes                   |
| `/gpu/cuda/gen`              | Optimized pure CUDA kernels using code generation      | No                    |
| **HIP Native**               |                                                        |                       |
| `/gpu/hip/ref`               | Reference pure HIP kernels                             | Yes                   |
| `/gpu/hip/shared`            | Optimized pure HIP kernels using shared memory         | Yes                   |
| `/gpu/hip/hipblas`           | Uses hipBLAS GEMM for non-tensor basis operations      | No                    |
| `/gpu/hip/hipblas/det`       | Uses hipBLAS GEMM for non-tensor basis operations      | Yes                   |
| `/gpu/hip/gen`               | Optimized pure HIP kernels using code generation       | No                    |
| **SYCL Native**              |                                                        |                       |
| `/gpu/sycl/ref`              | Reference pure SYCL kernels                            | Yes                   |
| `/gpu/sycl/shared`           | Optimized pure SYCL kernels using shared memory        | Yes                   |
| **MAGMA**                    |                                                        |                       |
| `/gpu/cuda/magma`            | CUDA MAGMA kernels                                     | No                    |
| `/gpu/cuda/magma/det`        | CUDA MAGMA kernels                                     | Yes                   |
| `/gpu/hip/magma`             | HIP MAGMA kernels                                      | No                    |
| `/gpu/hip/magma/det`         | HIP MAGMA kernels                                      | Yes                   |
| **CUTLASS**                  |                                                        |                       |
| `/gpu/cuda/cutlass`          | CUDA CUTLASS CuTe GEMM kernels for non-tensor bases    | Yes                   |

The `/cpu/self/*/serial` backends process one element at a time and are intended for meshes with a smaller number of high order elements.
The `/cpu/self/*/blocked` backends process blocked batches of eight interlaced elements and are intended for meshes with higher numbers of elements.

The `/cpu/self/ref/*` backends are written in pure C and provide basic functionality.

The `/cpu/self/opt/*` backends are written in pure C and use partial e-vectors to improve performance.

The `/cpu/self/gen/*` backends use code generation to write a function to perform the action of the Operator and compile it at runtime.
You can configure the compiler and optimization options at compile or runtime with the options `CEED_CPU_JIT_CXX` and `CEED_CPU_JIT_OPT`, respectively.

The `/cpu/self/memcheck/*` backends rely upon the [Valgrind](https://valgrind.org) Memcheck tool to help verify that user QFunctions have no undefined values.
To use, run your code with Valgrind and the Memcheck backends, e.g. `valgrind ./build/ex1 -ceed /cpu/self/ref/memcheck`.
A 'development' or 'debugging' version of Valgrind with headers is required to use this backend.
This backend can be run in serial or blocked mode and defaults to running in the serial mode if `/cpu/self/memcheck` is selected at runtime.

The `/cpu/self/avx/*` backends rely upon AVX instructions to provide vectorized CPU performance.

The `/cpu/self/sve/*` backends use vector-length-agnostic ARM SVE instructions for tensor contractions, delegating other operations to the corresponding `/cpu/self/opt/*` backend.
They are built when the active compiler target supports SVE.

The `/cpu/self/sme/*` backends use vector-length-agnostic ARM Scalable Matrix Extension (SME) outer-product instructions for tensor contractions in single or double precision, delegating other operations to the corresponding `/cpu/self/opt/*` backend.
These backends are built when the configured compiler and target can compile the required SME intrinsics and streaming/ZA attributes.

The `/cpu/self/xsmm/*` backends rely upon the [LIBXSMM](https://github.com/libxsmm/libxsmm) package to provide vectorized CPU performance.
The `/cpu/self/gen/xsmm/*` backends require LIBXSMM to be built as a shared library.
The LIBXSMM version 2.0 or newer is required for all LIBXSMM based backends.

The `/gpu/cuda/*` backends provide GPU performance strictly using CUDA.
For tensor elements (quadrilaterals, hexahedra) with H1 tensor product bases or non-tensor bases of degree 2 or less, the `/gpu/cuda/gen` backend provides the best performance.
For simplicial elements (triangles, tetrahedra) and/or H1 non-tensor, H(div), or H(curl) bases with polynomial degree of 3 or more, the `/gpu/cuda/cublas` backend provides the best performance.
CUDA kernels are compiled at runtime with NVRTC by default.
Set `CEED_CUDA_CLANG_CXX` to compile them with Clang instead, and `CEED_CUDA_JIT_FLAGS` to pass additional flags to the compiler in use.
Flags are separated by whitespace; quoted arguments and escaped spaces are not supported.

The `/gpu/hip/*` backends provide GPU performance strictly using HIP.
They are based on the `/gpu/cuda/*` backends.
ROCm version 4.2 or newer is required.
For tensor elements (quadrilaterals, hexahedra) with H1 tensor product bases or non-tensor bases of degree 2 or less, the `/gpu/hip/gen` backend provides the best performance.
For simplicial elements (triangles, tetrahedra) and/or H1 non-tensor, H(div), or H(curl) bases with polynomial degree of 3 or more, the `/gpu/hip/hipblas` backend provides the best performance.
Set `CEED_HIP_JIT_FLAGS` to pass additional flags when compiling HIP kernels at runtime.
Flags are separated by whitespace; quoted arguments and escaped spaces are not supported.

The `/gpu/hip/*` backends can also run on non-AMD GPUs (e.g., Intel) via [chipStar](https://github.com/CHIP-SPV/chipStar), which implements HIP on top of SPIR-V through Level Zero or OpenCL.
To build against chipStar, set `HIP_DIR` to the chipStar install prefix (in place of `ROCM_DIR`); libCEED's Makefile detects chipStar by inspecting `hipconfig` and automatically enables the required code paths.
At runtime, chipStar's own environment variables (e.g., `CHIP_BE=level0` or `CHIP_BE=opencl`, `CHIP_DEVICE_TYPE`, `CHIP_PLATFORM`) select the backend and device — see the chipStar documentation for details.

The `/gpu/sycl/*` backends provide GPU performance strictly using SYCL.
They are based on the `/gpu/cuda/*` and `/gpu/hip/*` backends.

The `/gpu/*/magma/*` backends rely upon the [MAGMA](https://github.com/icl-utk-edu/magma) package.
To enable the MAGMA backends, the environment variable `MAGMA_DIR` must point to the top-level MAGMA directory, with the MAGMA library located in `$(MAGMA_DIR)/lib/`.
By default, `MAGMA_DIR` is set to `../magma`; to build the MAGMA backends with a MAGMA installation located elsewhere, create a link to `magma/` in libCEED's parent directory, or set `MAGMA_DIR` to the proper location.
MAGMA version 2.5.0 or newer is required.
Currently, each MAGMA library installation is only built for either CUDA or HIP.
The corresponding set of libCEED backends (`/gpu/cuda/magma/*` or `/gpu/hip/magma/*`) will automatically be built for the version of the MAGMA library found in `MAGMA_DIR`.

The `/gpu/cuda/cutlass` backend relies upon the header-only [CUTLASS](https://github.com/NVIDIA/cutlass) library, which is not included with a basic CUDA install.
It applies non-tensor bases with CuTe GEMM kernels, which are JiT compiled for each basis, and delegates all other operations to `/gpu/cuda/shared`.
To enable the CUTLASS backend, the environment variable `CUTLASS_DIR` must point to the top-level CUTLASS directory, with the CUTLASS headers located in `$(CUTLASS_DIR)/include/`.
By default, `CUTLASS_DIR` is set to `../cutlass`; to build the CUTLASS backend with a CUTLASS installation located elsewhere, create a link to `cutlass/` in libCEED's parent directory, or set `CUTLASS_DIR` to the proper location.
The CUTLASS headers are read by the JiT compiler at runtime, so they must remain in `$(CUTLASS_DIR)/include/` after libCEED is built.

Users can specify a device for all CUDA, HIP, and MAGMA backends through adding `:device_id=#` after the resource name.
For example:

> - `/gpu/cuda/gen:device_id=1`

Bit-for-bit reproducibility is important in some applications.
However, some libCEED backends use non-deterministic operations, such as `atomicAdd` for increased performance.
The backends which are capable of generating reproducible results, with the proper compilation options, are highlighted in the list above.

<!-- getting-started-exclusion -->

## Examples

libCEED comes with several examples of its usage, ranging from standalone C codes in the `/examples/ceed` directory to examples based on external packages, such as MFEM, PETSc, and Nek5000.
Nek5000 v18.0 or greater is required.

To build the examples, set the `MFEM_DIR`, `PETSC_DIR` (and optionally `PETSC_ARCH`), and `NEK5K_DIR` variables and run:

```console
$ cd examples/
```

<!-- running-examples-inclusion -->

```console
# libCEED examples on CPU and GPU
$ cd ceed/
$ make
$ ./ex1-volume -ceed /cpu/self
$ ./ex1-volume -ceed /gpu/cuda
$ ./ex2-surface -ceed /cpu/self
$ ./ex2-surface -ceed /gpu/cuda
$ cd ..

# MFEM+libCEED examples on CPU and GPU
$ cd mfem/
$ make
$ ./bp1 -ceed /cpu/self -no-vis
$ ./bp3 -ceed /gpu/cuda -no-vis
$ cd ..

# Nek5000+libCEED examples on CPU and GPU
$ cd nek/
$ make
$ ./nek-examples.sh -e bp1 -ceed /cpu/self -b 3
$ ./nek-examples.sh -e bp3 -ceed /gpu/cuda -b 3
$ cd ..

# PETSc+libCEED examples on CPU and GPU
$ cd petsc/
$ make
$ ./bps -problem bp1 -ceed /cpu/self
$ ./bps -problem bp2 -ceed /gpu/cuda
$ ./bps -problem bp3 -ceed /cpu/self
$ ./bps -problem bp4 -ceed /gpu/cuda
$ ./bps -problem bp5 -ceed /cpu/self
$ ./bps -problem bp6 -ceed /gpu/cuda
$ cd ..

$ cd petsc/
$ make
$ ./bpsraw -problem bp1 -ceed /cpu/self
$ ./bpsraw -problem bp2 -ceed /gpu/cuda
$ ./bpsraw -problem bp3 -ceed /cpu/self
$ ./bpsraw -problem bp4 -ceed /gpu/cuda
$ ./bpsraw -problem bp5 -ceed /cpu/self
$ ./bpsraw -problem bp6 -ceed /gpu/cuda
$ cd ..

$ cd petsc/
$ make
$ ./bpssphere -problem bp1 -ceed /cpu/self
$ ./bpssphere -problem bp2 -ceed /gpu/cuda
$ ./bpssphere -problem bp3 -ceed /cpu/self
$ ./bpssphere -problem bp4 -ceed /gpu/cuda
$ ./bpssphere -problem bp5 -ceed /cpu/self
$ ./bpssphere -problem bp6 -ceed /gpu/cuda
$ cd ..

$ cd petsc/
$ make
$ ./area -problem cube -ceed /cpu/self -degree 3
$ ./area -problem cube -ceed /gpu/cuda -degree 3
$ ./area -problem sphere -ceed /cpu/self -degree 3 -dm_refine 2
$ ./area -problem sphere -ceed /gpu/cuda -degree 3 -dm_refine 2

$ cd fluids/
$ make
$ ./navierstokes -ceed /cpu/self -degree 1
$ ./navierstokes -ceed /gpu/cuda -degree 1
$ cd ..

$ cd solids/
$ make
$ ./elasticity -ceed /cpu/self -mesh [.exo file] -degree 2 -E 1 -nu 0.3 -problem Linear -forcing mms
$ ./elasticity -ceed /gpu/cuda -mesh [.exo file] -degree 2 -E 1 -nu 0.3 -problem Linear -forcing mms
$ cd ..
```

For the last example shown, sample meshes to be used in place of `[.exo file]` can be found at <https://github.com/jeremylt/ceedSampleMeshes>

The above code assumes a GPU-capable machine with the CUDA backends enabled.
Depending on the available backends, other CEED resource specifiers can be provided with the `-ceed` option.
Other command line arguments can be found in [examples/petsc](https://github.com/CEED/libCEED/blob/main/examples/petsc/README.md).

<!-- running-examples-exclusion -->

## Benchmarks

A sequence of benchmarks for all enabled backends can be run using:

```console
$ make benchmarks
```

The results from the benchmarks are stored inside the `benchmarks/` directory and they can be viewed using the commands (requires python with matplotlib):

```console
$ cd benchmarks
$ python postprocess-plot.py petsc-bps-bp1-*-output.txt
$ python postprocess-plot.py petsc-bps-bp3-*-output.txt
```

Using the `benchmarks` target runs a comprehensive set of benchmarks which may take some time to run.
Subsets of the benchmarks can be run using the scripts in the `benchmarks` folder.

For more details about the benchmarks, see the `benchmarks/README.md` file.

## Install

To install libCEED, run:

```console
$ make install prefix=/path/to/install/dir
```

or (e.g., if creating packages):

```console
$ make install prefix=/usr DESTDIR=/packaging/path
```

To build and install in separate steps, run:

```console
$ make for_install=1 prefix=/path/to/install/dir
$ make install prefix=/path/to/install/dir
```

The usual variables like `CC` and `CFLAGS` are used, and optimization flags for all languages can be set using the likes of `OPT='-O3 -march=native'`.
Use `STATIC=1` to build static libraries (`libceed.a`).

To install libCEED for Python, run:

```console
$ pip install libceed
```

with the desired setuptools options, such as `--user`.

### pkg-config

In addition to library and header, libCEED provides a [pkg-config](https://en.wikipedia.org/wiki/Pkg-config) file that can be used to easily compile and link.
[For example](https://people.freedesktop.org/~dbn/pkg-config-guide.html#faq), if `$prefix` is a standard location or you set the environment variable `PKG_CONFIG_PATH`:

```console
$ cc `pkg-config --cflags --libs ceed` -o myapp myapp.c
```

will build `myapp` with libCEED.
This can be used with the source or installed directories.
Most build systems have support for pkg-config.

## Contact

You can reach the libCEED team by leaving an issue in the [issue tracker](https://github.com/CEED/libCEED/issues).

## How to Cite

If you utilize libCEED please cite:

```bibtex
@article{libceed-joss-paper,
  author       = {
    Brown, Jed and
    Abdelfattah, Ahmad and
    Barra, Valeria and
    Beams, Natalie and
    Camier, Jean-Sylvain and
    Dobrev, Veselin and
    Dudouit, Yohann and
    Ghaffari, Leila and
    Kolev, Tzanio and
    Medina, David and
    Pazner, Will and
    Ratnayaka, Thilina and
    Thompson, Jeremy L. and
    Tomov, Stan
  },
  title        = {{libCEED}: Fast algebra for high-order element-based discretizations},
  journal      = {Journal of Open Source Software},
  year         = {2021},
  publisher    = {The Open Journal},
  volume       = {6},
  number       = {63},
  pages        = {2945},
  doi          = {10.21105/joss.02945}
}
```

The archival copy of the libCEED user manual is maintained on [Zenodo](https://doi.org/10.5281/zenodo.4302736).
To cite the user manual:

```bibtex
@misc{libceed-user-manual,
  author       = {
    Abdelfattah, Ahmad and
    Atkins, Zachary R. and
    Barra, Valeria and
    Beams, Natalie and
    Brown, Jed and
    Camier, Jean-Sylvain and
    Dobrev, Veselin and
    Dudouit, Yohann and
    Ghaffari, Leila and
    Grimberg, Sebastian and
    Kolev, Tzanio and
    Medina, David and
    Pazner, Will and
    Ratnayaka, Thilina and
    Shakeri, Rezgar and
    Thompson, Jeremy L. and
    Tomov, Stanimire and
    Wright III, James
  },
  title        = {{libCEED} User Manual},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.1.2},
  doi          = {10.5281/zenodo.4302736}
}
```

For libCEED's Python interface please cite:

```bibtex
@InProceedings{libceed-scipy,
  author    = {
    Barra, Valeria and
    Brown, Jed and
    Thompson, Jeremy L. and
    Dudouit, Yohann
  },
  title     = {{H}igh-performance operator evaluations with ease of use: {libCEED}'s {P}ython interface},
  booktitle = {{P}roceedings of the 19th {P}ython in {S}cience {C}onference},
  pages     = {85 - 90},
  year      = {2020},
  editor    = {{M}eghann {A}garwal and {C}hris {C}alloway and {D}illon {N}iederhut and {D}avid {S}hupe},
  doi       = {10.25080/Majora-342d178e-00c}
}
```

The BibTeX entries for these references can be found in the `doc/bib/references.bib` file.

## Copyright

The following copyright applies to each file in the CEED software suite, unless otherwise stated in the file:

> Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
> All rights reserved.

See files LICENSE and NOTICE for details.

[github-badge]: https://github.com/CEED/libCEED/workflows/C/Fortran/badge.svg
[github-link]: https://github.com/CEED/libCEED/actions
[gitlab-badge]: https://gitlab.com/libceed/libCEED/badges/main/pipeline.svg?key_text=GitLab-CI
[gitlab-link]: https://gitlab.com/libceed/libCEED/-/pipelines?page=1&scope=all&ref=main
[codecov-badge]: https://codecov.io/gh/CEED/libCEED/branch/main/graphs/badge.svg
[codecov-link]: https://codecov.io/gh/CEED/libCEED/
[license-badge]: https://img.shields.io/badge/License-BSD%202--Clause-orange.svg
[license-link]: https://opensource.org/licenses/BSD-2-Clause
[doc-badge]: https://readthedocs.org/projects/libceed/badge/?version=latest
[doc-link]: https://libceed.org/en/latest/?badge=latest
[joss-badge]: https://joss.theoj.org/papers/10.21105/joss.02945/status.svg
[joss-link]: https://doi.org/10.21105/joss.02945
[binder-badge]: http://mybinder.org/badge_logo.svg
[binder-link]: https://mybinder.org/v2/gh/CEED/libCEED/main?urlpath=lab/tree/examples/python/tutorial-0-ceed.ipynb
