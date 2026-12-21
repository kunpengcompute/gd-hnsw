# Release Notes

<!-- md-trans-meta sourceCommit=b661b922f1221ba01b5f7c4d18c54509da995d58 translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-03T11:46:57.406Z -->

This document provides basic information, the supporting environment, and feature update information for each release of gd_hnsw.

## Version Mapping

### Product Version Information

| Item | Description |
| --- | --- |
| Product Name | Kunpeng BoostKit |
| Product Version | 26.3.0 |
| Software Name | gd_hnsw |
| Software Version | V1.0.0 |

### OS, Compiler, and Processor

**Table 1** gd_hnsw release verification environment

| OS | Processor | Compiler | CMake |
| --- | --- | --- | --- |
| openEuler 24.03 LTS SP3 | Kunpeng 950 processor | GCC 12.3 | CMake 3.22 or later |

>![icon note](./public_sys-resources/icon-note.gif) **NOTE**
>
> - The gd_hnsw cross-node data plane depends on UMDK/URMA, so it must be deployed in a Kunpeng environment equipped with URMA devices and the algorithm library must be built with `ENABLE_URMA=ON`. A build without the URMA data plane cannot provide distributed search services.
> - The table above lists the verification environment and build tool requirements at the time of this release; for versions of UB components and drivers, see [Installation Guide](./installation_guide.md#installing-ub-components-and-drivers).

## Important Notes

### Usage Notes

See [Prerequisites](./best_practices.md#prerequisites) in the *Best Practices*.

## V1.0.0

### Change Description

**New Features**

- Distributed HNSW global search algorithm based on the URMA communication capability of UnifiedBus: a global graph is built over all data and then stored by shard, preserving cross-shard graph edges, and a single query directly produces global Top-K results.
- URMA data plane: remote adjacency lists/vectors are read one-sided via URMA READ and distance tasks are delivered via WRITE_NOTIFY; each shard publishes registered memory in five roles (topology/vectors/distance-tasks/distance-results/distance-notify).
- Distance pushdown: distance computation for remote shard vectors is dispatched to the process where the data resides for local execution, combined with intra-group ID sorting and upper-bound result filtering to reduce cross-node traffic.
- Five-thread-type runtime: Control/Search/Distance/READ Progress/RPC Progress; the thread count supports automatic resolution based on built-in formulas using available CPUs, and supports CPU pinning, topology layout, and progress mode configuration.
- Concurrency resource management: query pool (`max_active_queries`), query-level and operation-level timeouts, and graceful exit (drain).
- Index file format V2 and offline build: triplet organization (global.meta/upper_graph.index/shard_N.index); large-scale builds in production environments are handled by host-side build components, while this library provides a deterministic reference build.
- Runtime profiling: profiling counters such as stage-wise latency and queue watermarks to identify whether the bottleneck lies in search, communication, or distance service.
- C ABI (`ub_c_api.h`) and integrated Milvus access: the access layer takes over raw vector search requests based on a switch; for details of the access behavior, see Milvus documentation.

### Known Limitations

- The cross-node data plane depends on UMDK/URMA; the target platform is Kunpeng AArch64, and the build environment must support C++20.
- A peer-to-peer deployment of "one process per shard" is adopted: the number of algorithm worker processes participating in the same global graph must equal the number of global graph shards. For Milvus integration, this corresponds to the worker QueryNodes holding the graph shards, excluding proxy, coordinator components, and other data processing components. The *Quick Start* uses eight worker QueryNodes to host eight global graph shards.
- The index must be fully built before search; online addition or removal of vectors in a loaded global graph is not supported. The Milvus integration flow is to import data first, then build the global index via `create_index`, and search after the load completes. When changing data or the graph, handle the original collection and runtime state as described in [Restarting the Process and Reloading](./best_practices.md#restarting-the-process-and-reloading) in the *Best Practices*.
- The Milvus integration pipeline currently supports only raw vector search on a single FloatVector field, and a single request can contain multiple query vectors. Scalar filtering, group-by, and iterators are not supported. `search_params` accepts only declared fields and requires `0 < topk <= ef`. The request field `ef` corresponds to the interface parameter `ef_search` of this library.
- The underlying index and the C ABI support two distance metrics: L2 (L2 Norm) and IP (Inner Product).

#### Constraints

| Scenario | Constraint |
| --- | --- |
| Repeated data import or storing data from different business scenarios together | The algorithm runtime uses a process-level singleton design, does not support coexistence of multiple collections, and does not support dynamic online incremental index insertion. |
| Faults in the URMA runtime environment (device or link errors) | The algorithm runtime has no fault recovery or resumable execution capability. After an environment fault, it cannot continue running and must be reinitialized and rerun from the beginning. |
| The algorithm enters an abnormal branch during query execution (such as a fatal transport-layer error or a protocol error) | The runtime has no self-healing capability: once the fatal state is set, it cannot be cleared, and the faulty worker threads exit directly. Queries cannot recover automatically, and the runtime must be restarted to recover. |
| QueryNode running idle (no query tasks) | Runtime threads use busy polling (busy mode) by default to reduce query latency, so CPU is still consumed when idle. |

## Abbreviations

| Abbreviation | Full Spelling |
|--------|----------|
| ABI | Application Binary Interface |
| ARM | Advanced RISC Machine |
| CMake | Cross-platform Make |
| CPU | Central Processing Unit |
| GCC | GNU Compiler Collection |
| HNSW | Hierarchical Navigable Small World |
| IP | Inner Product |
| L2 | L2 Norm |
| LTS | Long Term Support |
| RPC | Remote Procedure Call |
| UMDK | Unified Memory Development Kit |
| URMA | Unified Remote Memory Access |

## Related Documents

### V1.0.0 Related Documents

| Document | Description | Delivery Form |
| --- | --- | --- |
| Release Notes | Provides release information for gd_hnsw. | Open-source repository |
| Quick Start | Provides a quick start guide for gd_hnsw. | Open-source repository |
| Installation Guide | Provides compilation and installation guidance for gd_hnsw. | Open-source repository |
| API Reference | Provides definitions and descriptions of the external interfaces of gd_hnsw. | Open-source repository |
| Best Practices | Provides practical examples of using gd_hnsw. | Open-source repository |
| Feature Introduction | Describes the architecture, core algorithm principles, and feature optimizations of gd_hnsw. | Open-source repository |
| FAQs and Troubleshooting Cases | Collects frequently asked questions and answers encountered when using gd_hnsw. | Open-source repository |

### Obtaining Documentation

You can browse and obtain related documents by visiting the [gd_hnsw repository](https://gitcode.com/boostkit/gd-hnsw).

## Change History

| Version | Date | Description |
| --- | --- | --- |
| 01 | 2026-12-30 | This is the first official release. |
