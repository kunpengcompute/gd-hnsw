# Installation Guide

<!-- md-trans-meta sourceCommit=800b8a1a0e5017ab44eb178c77ec60b5608337f7 translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-03T11:46:57.406Z -->

This document describes the environment requirements, dependency installation, and compilation methods for gd_hnsw.

## Environment Requirements

The following lists the verification environment and build tool requirements at the time of this release. For the specific versions of UB (UnifiedBus) components and drivers, see [Installing UB Components and Drivers](#installing-ub-components-and-drivers) below.

**Table 1** Hardware environment requirements

| Item | Requirement |
| --- | --- |
| Processor | Kunpeng 950 processor (AArch64) |
| Communication device | UB devices that support URMA, with the devices and links already configured; for check steps, see [Quick Start](./quick_start.md#checking-urma-devices-and-links). |

**Table 2** OS and software requirements

| Item | Requirement |
| --- | --- |
| OS | openEuler 24.03 LTS SP3 |
| Compiler | GCC 12.3; the compiler and standard library support C++20 |
| Build tool | CMake 3.22 or later |

>![icon note](./public_sys-resources/icon-note.gif) **NOTE**
>
> - The gd_hnsw core code uses C++20 (`std::jthread`, `std::span`, `std::stop_token`, etc.), so the compiler and standard library must support C++20.
> - The cross-node data plane depends on UMDK (Unified Memory Development Kit)/URMA (Unified Remote Memory Access), so `ENABLE_URMA` must be enabled at build time. A library built with `ENABLE_URMA=OFF` (the default) does not include the URMA data plane: calling the interface that enables distributed search returns `kInvalidArgument`, and distributed search is unavailable.

## Dependencies

The compilation dependencies of the gd_hnsw algorithm library are as follows. For compiler and build tool version requirements, see [Environment Requirements](#environment-requirements).

**Table 3** gd_hnsw dependencies

| Dependency | Description | How to Obtain |
| --- | --- | --- |
| fmt | Logging backend (`core/log.hpp`), required | System package manager (such as fmt-devel) or conan |
| UMDK/URMA and UB components | Cross-node data plane (READ/WRITE_NOTIFY), required when `ENABLE_URMA=ON` | See [Installing UB Components and Drivers](./installation_guide.md#installing-ub-components-and-drivers) below |

Index construction dependencies (Faiss/OpenBLAS (Open Basic Linear Algebra Subprograms), etc.) are handled by host-side build components and are outside the build scope of this library.

## Compiling and Installing gd_hnsw

### Installing System Dependencies

   Take openEuler 24.03 LTS SP3 as an example.

   ```bash
   yum install make cmake gcc g++ fmt-devel
   ```

   If the system repositories do not provide the fmt development package, install fmt via conan or from source, and add its CMake package path to `CMAKE_PREFIX_PATH`.

### Installing UB Components and Drivers

   The related version dependencies are as follows.

   **Table 4** Versions of UB components and drivers

   | Software | Version | How to Obtain |
   | --- | --- | --- |
   | kernel | 6.6.0-145.3.24.155.oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | umdk | 25.12.0-B122.oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | obmm | 1.0-3oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | libummu | 1.0.3-3oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | libcdma | 1.0.4-4oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | ubutils | 1.0.2-6oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | ubctl | 1.0.3-4oe2403sp3 | Released with the latest openEuler 24.03 LTS SP3 version; install via `yum install` |
   | UBM | 2.0.0.B023-1 | [Obtain from the Support website](https://support.huawei.com/enterprise/zh/doc/EDOC1100621906/5e967bc6?idPath=23710424%7C251364417%7C251364851%7C254884027%7C269670789) |
   | UBE | 1.1.10.0.b142-openeuler24.03 | [Obtain from the Support website](https://support.huawei.com/enterprise/zh/doc/EDOC1100621906/5e967bc6?idPath=23710424%7C251364417%7C251364851%7C254884027%7C269670789) |
   | BIOS (Basic Input/Output System) | 2.16.0.B013 | [Obtain from the Support website](https://support.huawei.com/enterprise/zh/doc/EDOC1100621906/5e967bc6?idPath=23710424%7C251364417%7C251364851%7C254884027%7C269670789) |

   >![icon note](./public_sys-resources/icon-note.gif) **NOTE:**
   >The specific matching versions of UB components are subject to the version mapping table of the release.

### Obtaining the Source Code

   ```bash
   git clone https://gitcode.com/boostkit/gd-hnsw.git
   cd gd-hnsw
   ```

### Compiling gd_hnsw

   The algorithm library is delivered as a standalone CMake project (the `gd_hnsw_urma/` directory). The project does not initialize GNUInstallDirs by itself, so installation directory variables must be provided explicitly for a standalone build. The following example uses the `lib` directory and is run from the repository root.

   ```bash
   install_prefix="$PWD/install"
   cmake -S gd_hnsw_urma -B build \
       -DCMAKE_BUILD_TYPE=Release -DENABLE_URMA=ON \
       -DCMAKE_INSTALL_PREFIX="$install_prefix" \
       -DCMAKE_INSTALL_LIBDIR=lib \
       -DCMAKE_INSTALL_BINDIR=bin \
       -DCMAKE_INSTALL_FULL_LIBDIR="$install_prefix/lib" \
       -DCMAKE_INSTALL_FULL_INCLUDEDIR="$install_prefix/include" || exit 1
   cmake --build build --parallel "$(nproc)" || exit 1
   test -s build/libub_hnsw.so || exit 1
   printf 'BUILD_OK\n'

   cmake --install build || exit 1
   test -s "$install_prefix/lib/libub_hnsw.so" || exit 1
   test -s "$install_prefix/include/ub_hnsw/ub_c_api.h" || exit 1
   test -s "$install_prefix/lib/pkgconfig/ub_hnsw.pc" || exit 1
   test -s "$install_prefix/lib/cmake/ub_hnsw/ub_hnsw-config.cmake" || exit 1
   printf 'INSTALL_OK\n'
   ```

   The commands above exit immediately if configuration, build, or installation fails. In addition to CMake's own logs, the following check markers are printed in order on success.

   ```text
   BUILD_OK
   INSTALL_OK
   ```

   `BUILD_OK` indicates that the build command succeeded and the dynamic library in the build directory is non-empty; `INSTALL_OK` indicates that the installation command succeeded and the dynamic library, C ABI header, pkg-config file, and CMake package configuration file in the installation directory all exist and are non-empty. If a marker is not printed, address the errors reported in that step's log first, and then run the step again. These checks do not replace link and search verification in the target environment.

   >![icon note](./public_sys-resources/icon-note.gif) **NOTE**
   >
   > - `ENABLE_URMA` defaults to `OFF`; when enabled, the build must be able to find the UMDK/URMA headers and libraries (system paths are searched by default; the installation path can also be specified via the `UMDK_ROOT` environment variable or `CMAKE_PREFIX_PATH`).
   > - A library built with `ENABLE_URMA=OFF` does not include the cross-node data plane; it is only for compilation and quick verification and cannot enable distributed search.
   > - The installation prefix must be specified with `-DCMAKE_INSTALL_PREFIX` during the **configuration phase**: the pkg-config and CMake package configuration files fix the installation path at configuration time, so using `--prefix` only during `cmake --install` results in paths inside the packages that do not match the actual installation location.
   > - The installation rules in this version do not initialize GNUInstallDirs. For a standalone build, the installation directory variables must be provided explicitly as in the example.
   > - When `CMAKE_INSTALL_LIBDIR` is empty, some installation targets expand to absolute paths such as `/pkgconfig` and `/cmake/ub_hnsw`.
   > - When `CMAKE_INSTALL_FULL_LIBDIR` is empty, the generated pkg-config file lacks the library directory. When `CMAKE_INSTALL_FULL_INCLUDEDIR` is empty, the file lacks the header directory.
   > - If `lib64` is used, adjust `CMAKE_INSTALL_LIBDIR` and `CMAKE_INSTALL_FULL_LIBDIR` accordingly; the installation prefix must be an absolute path.
   > - After installation, check the `libdir` and `includedir` in `lib/pkgconfig/ub_hnsw.pc` and the header paths in `lib/cmake/ub_hnsw/ub_hnsw-config.cmake` to confirm they match the actual installation location; replace the directory name accordingly when using `lib64`. Build and link verification must still be completed in the target Linux/URMA environment before host integration.

   On the Milvus side, this library is referenced via `find_package(ub_hnsw)` (imported target `ub_hnsw::ub_hnsw`); for integration details, see Milvus documentation.

### Build Artifacts

**Table 5** gd_hnsw Build Artifacts

| Artifact | Type | Description |
| --- | --- | --- |
| libub_hnsw.so | Library | Search runtime (core/index/compute/search/transport/runtime/protocol/control), external C ABI, and C++ interfaces |
| Public headers | Header files | `include/hnsw_urma/` (algorithm interfaces) and `include/ub_hnsw/ub_c_api.h` (C ABI) |
| ub_hnsw.pc | pkg-config file | Used by CGO and other tools to link via pkg-config (`-lub_hnsw`) |
| ub_hnsw CMake package | Package configuration | Supports `find_package(ub_hnsw)` and exposes the imported target `ub_hnsw::ub_hnsw` |

## Abbreviations

| Abbreviation | Full Spelling |
|--------|----------|
| BIOS | Basic Input/Output System |
| CMake | Cross-platform Make |
| GCC | GNU Compiler Collection |
| LTS | Long Term Support |
| OpenBLAS | Open Basic Linear Algebra Subprograms |
| UB | UnifiedBus |
| UMDK | Unified Memory Development Kit |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
| --- | --- | --- |
| 01 | 2026-12-30 | This is the first official release. |
