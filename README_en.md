# Introduction to gd_hnsw Global Distributed Search

<!-- md-trans-meta sourceCommit=ec1e8ca5dd3eea133e664ca2e073ec69d6f4555f translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-01T11:46:57.406Z -->

This document introduces the core design, code directory, learning documents, and open-source collaboration information of gd_hnsw.

## Latest News

\[2026-12-30\]: gd_hnsw provides global distributed search capabilities based on URMA (Unified Remote Memory Access).

## Project Introduction

**gd_hnsw** is a **global distributed search algorithm** designed for the Kunpeng Arm architecture. Compared with traditional shard-based search (where each shard performs independent search and then aggregates the results, amplifying the total computation), this algorithm builds a single HNSW global graph over all data and stores it by shard, preserving cross-shard graph edges. It leverages the high-bandwidth, low-latency remote memory access capability of UnifiedBus to implement distributed global search, reducing computation and improving throughput.

The core design ideas are as follows.

- **One process per shard**: All processes are deployed peer-to-peer, and any process can initiate a query and maintain all search states for that query.
- **Global graph cross-shard search**: The search proceeds along the same global graph, without requiring each shard to complete a local top-K search and then merge the results.
- **URMA data plane**: Remote adjacency lists/vectors are read via one-sided URMA READ; each shard publishes registered memory in five roles (topology/vectors/distance-tasks/distance-results/distance-notify).
- **Distance pushdown**: Distance computations for remote shard vectors can be offloaded to the **remote process that owns the shard** for local execution, returning only the ID and distance.
- **Five types of runtime threads**: Control/Search/Distance/READ Progress/RPC Progress. Communication overlaps with computation; while a query waits for a remote operation, the Search thread switches to process other queries.
- **Integrated Milvus access**: Connect to Milvus QueryNode via the C ABI (Application Binary Interface) (`ub_c_api.h`); the access layer takes over search requests by routing them according to switches. Currently only raw vector search is supported. For details on access behavior, refer to Milvus documentation.

The underlying HNSW graph is built based on [Faiss](https://github.com/facebookresearch/faiss).

## Directory Structure

### Repository Project Directory

 [Quick Start](./docs/en/quick_start.md) uses the `gd_hnsw_urma/` algorithm source code of the `master` branch; see "[Standalone Library Delivery Directory](#standalone-library-delivery-directory)" below for the directory description. When obtaining source code and compiling, check the directories against the selected branch and the actual commit, and do not mix build entries from different branches.

```text
gd-hnsw/
├─ .clang-format                                         // Code formatting configuration
├─ .gitcode/                                             // CI configuration
│  ├─ dockerfiles/                                       // CI build images
│  │  └─ Dockerfile.openeuler_24.03_LTS_SP3
│  └─ workflows/                                         // Build and test pipelines
│     ├─ PR-pipeline_gd-hnsw.yml
│     ├─ pr_build.yml
│     └─ pr_ut.yml
├─ .gitignore                                            // Git ignore rules
├─ .gitmodules                                           // Git submodule configuration
├─ .pre-commit-config.yaml                               // Pre-commit check configuration
├─ 3rdparty/                                             // Third-party dependencies
│  ├─ CMakeLists.txt                                     // Third-party dependency build entries
│  ├─ faiss/                                             // Faiss build configuration and submodule
│  │  ├─ CMakeLists.txt
│  │  └─ faiss/                                          // Faiss submodule
│  └─ googletest/                                        // GoogleTest build configuration and submodule
│     ├─ CMakeLists.txt
│     └─ googletest/                                     // GoogleTest submodule
├─ CMakeLists.txt                                        // Top-level build entry
├─ LICENSE                                               // Code license
├─ README.md                                             // Project introduction
├─ benchmarks/                                           // Index construction tools and performance benchmarks
│  ├─ CMakeLists.txt
│  ├─ ann_dataset.h
│  ├─ bench_report.cpp                                   // Recall, throughput, and latency reporting
│  ├─ bench_report.h
│  ├─ bench_runner.cpp                                   // Benchmark execution and warm-up
│  ├─ bench_runner.h
│  ├─ bin_loader.h
│  ├─ build_index.cpp                                    // Offline index construction tool
│  ├─ config_parser.h                                    // Dataset and parameter configuration parsing
│  ├─ hdf5_loader.h
│  └─ main.cpp                                           // Benchmark test entry
├─ configs/                                              // Dataset and build/search parameter configuration
│  ├─ bge-1024.config
│  ├─ bigann-128.config
│  └─ gist-960-euclidean.config
├─ docs/                                                 // Documentation
│  ├─ LICENSE                                            // Document license
│  └─ en/                                                // English documents
│     ├─ FAQ.md                                          // FAQs
│     ├─ api_reference.md                                // API Reference
│     ├─ best_practices.md                               // Best Practices
│     ├─ feature_introduction.md                         // Feature Introduction
│     ├─ installation_guide.md                           // Installation Guide
│     ├─ public_sys-resources/                           // Public icons
│     │  ├─ icon-caution.gif
│     │  ├─ icon-danger.gif
│     │  ├─ icon-note.gif
│     │  ├─ icon-notice.gif
│     │  ├─ icon-tip.gif
│     │  └─ icon-warning.gif
│     ├─ quick_start.md                                  // Quick Start
│     └─ release_notes.md                                // Release Notes
├─ include/                                              // Public header files
│  ├─ ann_dataset.h
│  ├─ bin_loader.h
│  ├─ build.h                                            // Offline build interface
│  ├─ dist_service.h                                     // Distance pushdown service
│  ├─ distance_kernel.h                                  // L2 distance computation
│  ├─ distance_kernel_dot_norm.h                         // Inner product and norm distance computation
│  ├─ faiss_extractor.h                                  // Faiss graph structure extraction
│  ├─ gd_hnsw_api.h                                      // Host access interface
│  ├─ gd_hnsw_search.h                                   // Graph search interface
│  ├─ gd_layout.h                                        // Shared memory layout
│  ├─ hdf5_loader.h
│  ├─ index_io.h                                         // Index read/write and verification
│  ├─ ls64_copy.h
│  └─ status.h                                           // Status codes
├─ scripts/                                              // Build and auxiliary scripts
│  └─ build.sh                                           // Dependency initialization, compilation, and unit tests
├─ src/                                                  // Algorithm and access implementation
│  ├─ core/                                              // Graph search, memory layout, and index read/write
│  │  ├─ gd_hnsw_search.cpp
│  │  ├─ gd_layout.cpp
│  │  └─ index_io.cpp
│  ├─ deploy/                                            // Host access implementation
│  │  └─ gd_hnsw_api.cpp
│  └─ index/                                             // Index construction and Faiss graph extraction
│     ├─ build.cpp
│     └─ faiss_extractor.cpp
└─ tests/                                                // Unit tests and integration tests
   ├─ CMakeLists.txt
   ├─ run_deploy_test.sh                                 // Deployment access test script
   ├─ test_build.cpp
   ├─ test_concurrency.cpp
   ├─ test_config_parser.cpp
   ├─ test_deploy_e2e.cpp                                // Deployment access end-to-end test
   ├─ test_distance_common.hpp
   ├─ test_doorbell.cpp
   ├─ test_dot_norm.cpp
   ├─ test_faiss_extract.cpp
   ├─ test_index_io.cpp
   ├─ test_l2_kernel.cpp
   ├─ test_layout_compute.cpp
   ├─ test_main.cpp
   ├─ test_minimax_heap.cpp
   ├─ test_pushdown_fork.cpp
   ├─ test_pushdown_protocol.cpp
   ├─ test_pushdown_search.cpp
   ├─ test_search_algorithm.cpp
   ├─ test_search_e2e.cpp
   ├─ test_superblock.cpp
   ├─ test_superblock_full.cpp
   ├─ test_visited_table.cpp
   └─ ubs_mem_stub.cpp
```

### Standalone Library Delivery Directory

The URMA runtime of this version is delivered as a standalone CMake project `gd_hnsw_urma/`, whose public header files, source code, and package configuration files are as follows. For the compilation and interface description of the library, refer to [Installation Guide](./docs/en/installation_guide.md) and [API Reference](./docs/en/api_reference.md).

```text
gd_hnsw_urma/
├─ CMakeLists.txt                                        // Library build entry
├─ include/
│  └─ hnsw_urma/                                         // Library public header files
│     ├─ compute/                                        // Dataset loading and distance computation
│     │  ├─ dataset.hpp
│     │  └─ distance.hpp
│     ├─ control/                                        // Cluster control plane
│     │  └─ mpi_control.hpp
│     ├─ core/                                           // Fundamental components including status, shard mapping, queues, and memory
│     │  ├─ checked_math.hpp
│     │  ├─ log.hpp
│     │  ├─ minimax_heap.hpp
│     │  ├─ mpmc_ring.hpp
│     │  ├─ page_aligned_buffer.hpp
│     │  ├─ query_key.hpp
│     │  ├─ shard_map.hpp
│     │  ├─ spsc_ring.hpp
│     │  ├─ status.hpp
│     │  ├─ types.hpp
│     │  └─ visited_table.hpp
│     ├─ index/                                          // Index triplet format and reference build interface
│     │  ├─ builder.hpp
│     │  └─ format.hpp
│     ├─ milvus_query_executor.hpp
│     ├─ milvus_ub_runtime.hpp
│     ├─ milvus_ub_runtime_impl.hpp
│     ├─ protocol/                                       // Distance batch request and response formats
│     │  └─ distance_batch_wire.hpp
│     ├─ runtime/                                        // Thread orchestration, scheduling, distance pushdown, and runtime management
│     │  ├─ benchmark.hpp
│     │  ├─ config.hpp
│     │  ├─ counting_notification.hpp
│     │  ├─ drain.hpp
│     │  ├─ git_commit.hpp
│     │  ├─ hybrid_distance.hpp
│     │  ├─ load_balancing.hpp
│     │  ├─ rpc/                                         // RPC mailbox, transport, and distance service
│     │  │  ├─ distance_oracle.hpp
│     │  │  ├─ mailbox.hpp
│     │  │  └─ transport.hpp
│     │  ├─ rpc_runtime.hpp
│     │  ├─ scheduler.hpp
│     │  ├─ search_event.hpp
│     │  ├─ thread_group.hpp
│     │  └─ topology.hpp
│     ├─ search/                                         // Search state machine, query pool, and local/remote I/O
│     │  ├─ io.hpp
│     │  ├─ local_io.hpp
│     │  ├─ mock_io.hpp
│     │  ├─ query_context.hpp
│     │  ├─ query_slot_pool.hpp
│     │  ├─ read_resources.hpp
│     │  ├─ remote_io.hpp
│     │  └─ search.hpp
│     ├─ transport/                                      // Transport abstraction, batch read, and shared memory transport
│     │  ├─ mock_lane_post_engine.hpp
│     │  ├─ read_batch_lane.hpp
│     │  ├─ shared_memory_transport.hpp
│     │  ├─ transport.hpp
│     │  ├─ urma/                                        // URMA transport
│     │  │  └─ urma_transport.hpp
│     │  └─ urma_resources.hpp
│     └─ ub_c_api.h                                      // External C ABI
├─ src/                                                  // Library module implementations and Milvus access implementation
│  ├─ compute/
│  │  ├─ dataset.cpp
│  │  └─ distance.cpp
│  ├─ control/
│  │  └─ mpi_control.cpp
│  ├─ core/
│  │  ├─ minimax_heap.cpp
│  │  ├─ page_aligned_buffer.cpp
│  │  ├─ query_key.cpp
│  │  ├─ shard_map.cpp
│  │  ├─ status.cpp
│  │  └─ visited_table.cpp
│  ├─ index/
│  │  ├─ builder.cpp
│  │  ├─ format.cpp
│  │  └─ index.cpp
│  ├─ milvus_distributed_runtime.cpp
│  ├─ milvus_query_executor.cpp
│  ├─ milvus_runtime_config.cpp
│  ├─ milvus_ub_runtime.cpp
│  ├─ protocol/
│  │  └─ distance_batch_wire.cpp
│  ├─ runtime/
│  │  ├─ benchmark.cpp
│  │  ├─ config.cpp
│  │  ├─ drain.cpp
│  │  ├─ hybrid_distance.cpp
│  │  ├─ load_balancing.cpp
│  │  ├─ rpc/
│  │  │  ├─ distance_oracle.cpp
│  │  │  ├─ mailbox.cpp
│  │  │  └─ transport.cpp
│  │  ├─ rpc_runtime.cpp
│  │  ├─ scheduler.cpp
│  │  ├─ thread_group.cpp
│  │  └─ topology.cpp
│  ├─ search/
│  │  ├─ local_io.cpp
│  │  ├─ mock_io.cpp
│  │  ├─ query_context.cpp
│  │  ├─ query_slot_pool.cpp
│  │  ├─ read_resources.cpp
│  │  ├─ remote_io.cpp
│  │  └─ search.cpp
│  ├─ transport/
│  │  ├─ mock_lane_post_engine.cpp
│  │  ├─ read_batch_lane.cpp
│  │  ├─ shared_memory_transport.cpp
│  │  ├─ transport.cpp
│  │  ├─ urma/
│  │  │  └─ urma_transport.cpp
│  │  └─ urma_resources.cpp
│  └─ ub_c_api.cpp                                       // External C ABI implementation
├─ ub_hnsw-config.cmake.in                               // CMake package configuration template
├─ ub_hnsw.pc.in                                         // pkg-config template
└─ upstream-source.json                                  // Library source record
```

## Version Description

For version updates of gd_hnsw, refer to [Release Notes](./docs/en/release_notes.md).

## Learning Documents

| Document Name | Description |
| --- | --- |
| [Feature Introduction](./docs/en/feature_introduction.md) | Provides an introduction to the gd_hnsw architecture, core algorithm principles, and feature descriptions. |
| [Release Notes](./docs/en/release_notes.md) | Provides basic information, supporting environment, and feature updates for each gd_hnsw release. |
| [Quick Start](./docs/en/quick_start.md) | Provides a quick start guide for gd_hnsw, including environment preparation, index construction, and Milvus access examples. |
| [Installation Guide](./docs/en/installation_guide.md) | Provides guidance on dependency installation and compilation methods for gd_hnsw. |
| [API Reference](./docs/en/api_reference.md) | Provides the external C ABI interface definitions, parameter descriptions, and return values of gd_hnsw. |
| [Best Practices](./docs/en/best_practices.md) | Provides a deployment checklist and tuning recommendations for using gd_hnsw. |
| [FAQs](./docs/en/FAQ.md) | Summarizes frequently asked questions and answers encountered when using gd_hnsw. |

## Abbreviations

| Abbreviation | Full Spelling |
| --- | --- |
| ABI | Application Binary Interface |
| ARM | Advanced RISC Machine |
| CC-BY | Creative Commons Attribution |
| HNSW | Hierarchical Navigable Small World |
| IP | Inner Product |
| L2 | L2 Norm |
| PR | Pull Request |
| PSL | Permissive Software License |
| RPC | Remote Procedure Call |
| URMA | Unified Remote Memory Access |

## Disclaimer

This project is optimized for the Kunpeng Arm architecture, and the underlying HNSW graph is built on the open-source Faiss implementation (the graph structure is extracted after the graph is built with `faiss::IndexHNSWFlat`). For any vulnerabilities or security issues in the software, those involving the Faiss upstream shall be resolved by the corresponding upstream community in accordance with its vulnerability and security response mechanisms. Please pay close attention to notifications and version updates released by the upstream community. This project assumes no responsibility for software vulnerabilities or security issues, and users must assess and bear the risks of using this software in their production environments.

## License

gd_hnsw is licensed under Mulan PSL v2, which allows code modification and re-open-sourcing. For details, refer to [LICENSE](./LICENSE).

The documents of this project are licensed under CC-BY 4.0. For details, refer to [LICENSE](./docs/LICENSE).

## Contribution Statement

Contributions to the community are welcome. If you have any questions or suggestions during use, or need to report feature requests or bugs, submit an issue to contact us. For details about how to contribute, see the [contribution guide](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md). You are also welcome to join the discussions in [Discussions](https://gitcode.com/boostkit/gd-hnsw/discussions).

## Acknowledgements

gd_hnsw has benefited from the open-source community in the following aspects.

- [Faiss](https://github.com/facebookresearch/faiss) provides HNSW index construction capability.

Thank you for every PR from the community. Contributions to gd_hnsw are welcome!
