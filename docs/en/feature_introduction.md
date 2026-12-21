# Feature Introduction

<!-- md-trans-meta sourceCommit=800b8a1a0e5017ab44eb178c77ec60b5608337f7 translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-02T11:46:57.406Z -->

This document describes the system architecture, core algorithm principles, and key features of gd_hnsw (code namespace `hnsw_urma`), helping developers understand how it works and use it correctly.

## Overview

gd_hnsw is an algorithm library that supports global distributed vector search. It uses an HNSW (Hierarchical Navigable Small World) graph index and enables cross-node data access through URMA (Unified Remote Memory Access). Multiple processes jointly hold a single HNSW global graph covering all data (stored by shard). Any process can initiate a query: during graph traversal, it directly reads the graph structure and vectors of remote processes through URMA READ, and can push down distance computation to the process where the data resides for local execution. The core is implemented in C++20, cross-node communication is based on UMDK (Unified Memory Development Kit)/URMA, and the library is delivered in standalone form for integration by hosts (such as Milvus) through the C ABI.

## Architecture Overview

The current architecture is described from four aspects: layered structure, functional modules, deployment model, and thread model.

### Layered Structure

- **Access layer**: `ub_c_api.h` exposes runtime capabilities (configuration, load, resource publish/import, enable, search, release) through a pure C ABI (Application Binary Interface), for integration by hosts such as Milvus.
- **Runtime layer** (`runtime/`): orchestration and scheduling of five thread types (config/thread_group/scheduler/topology), as well as distance pushdown (hybrid_distance), load balancing (load_balancing), graceful exit (drain), and the RPC runtime (rpc).
- **Search layer** (`search/`): the search state machine of query tasks, the query pool, and local/remote I/O paths (query_context/query_slot_pool/local_io/remote_io/read_resources).
- **Transport layer** (`transport/`): wrappers and batching for URMA READ/WRITE_NOTIFY (urma_transport/read_batch_lane/urma_resources), and intra-node shared memory transport (shared_memory_transport).
- **Core layer** (`core/`): shard mapping, access tables, dual heaps, lock-free rings, page-aligned buffers, and unified `Status`/`Result` returns.
- **Index layer** (`index/`): index file format V2 and the reference build interface; large-scale builds in production environments are handled by host-side build components.
- **Compute layer** (`compute/`): dataset abstraction and distance computation.
- **Protocol layer** (`protocol/`): wire-format encoding and decoding of distance tasks (distance_batch_wire).

The underlying dependencies are UMDK/URMA (cross-node data plane) and fmt (logging).

### Functional Modules

**Table 1** gd_hnsw functional modules

| Module | Description |
|----------|----------|
| Access interface (ub_c_api.h) | External C ABI: context injection, configuration, load, resource publish/import, enable, search, and release across the full lifecycle. |
| Shard mapping (ShardMap) | Converts a global node ID into "owning shard + intra-shard ID" to support direct data addressing. |
| Upper graph replica (UpperGraphReplica) | Each process materializes a complete replica of upper graph adjacency, allowing local reads of neighbors of any upper-layer node. |
| Local shard data (LocalShard) | Layer-0 adjacency lists and raw vectors, including vector norm cache and prefetching. |
| Search task (HnswSearchTask) | Stateful search: maintains the result set, candidate set, and expanded set, iterating through "fetch adjacency list → compute distance → update sets". |
| Query pool (QuerySlotPool) | A fixed number of query slots that controls concurrent query occupancy. |
| Distance pushdown (HybridDistanceOracle) | Dispatches distance computation for remote neighbors to the process where the data resides for local execution. |
| Scheduler | Query admission and assignment: admission queue, readiness notification, retry, and timeout management. |
| Distance thread (Distance) | Handles distance requests pushed down by other processes, computing distances for specified IDs using local vectors. |
| Communication thread (READ/RPC Progress) | Advances URMA READ of remote adjacency lists/vectors, and sends/receives RPC distance requests and results. |
| Distance mailbox (RpcMailbox) | Three registered memory regions for requests/responses/notify (resource roles 2/3/4), together with the graph and vector regions (roles 0/1) forming the five types of registered memory published by the shard; carries distance tasks, results, and completion notifications. |
| Index file (index format V2) | A fixed-length 4 KB header plus data blocks with checksums; three file types form a triplet. |

The five types of registered memory above are counted by published resource roles. The runtime also registers a local READ result buffer, which is not published to peers and therefore is not counted among these five resource types.

### Deployment Model

gd_hnsw uses peer-to-peer deployment: **one process is responsible for one data shard**.

- Each process runs the same program, loads its own shard, and holds a complete upper-layer graph replica and global metadata.
- Any process can accept a query and maintain all of its search state; when a cross-shard edge is encountered, it accesses the data of the process holding the neighbor through URMA and continues the same search.
- Shard boundaries determine only where data resides, not the scope of graph search. A single query can access multiple or even all shards, but each shard does not need to perform a separate local top-K search.

### Thread Model

Each process runs five types of threads.

**Table 2** Responsibilities of the five thread types

| Thread | Main Responsibility |
|------|----------|
| Control | Accepts queries, assigns Search threads, manages the number of active queries and timeouts, and reclaims query resources; exactly one Control thread exists. |
| Search | Advances queries, maintains search state, computes distances for local and fetched vectors, and produces final results. |
| Distance | Handles distance computation requests from other processes, computing distances for specified IDs using local vectors. |
| READ Progress | Advances URMA READ of remote adjacency lists and vectors, and participates in readiness notification during the query phase. |
| RPC Progress | Sends distance requests from the local process, receives returned results, and sends the local Distance computation results back to the requester. |

The thread count is automatically resolved (auto) based on the number of available CPUs (Central Processing Unit) by default, and can also be configured explicitly; threads support CPU affinity, topology layout, and progress mode configuration. While a query waits for remote operations, Search threads can continue processing other ready queries. For tuning details, see [Best Practices](./best_practices.md).

## Algorithm Principles

### HNSW Algorithm Overview

HNSW is an approximate nearest neighbor search algorithm based on a multi-layer graph.

- **Multi-layer graph structure**: upper layers are sparse and lower layers are dense (level 0 contains all nodes). A query starts from the entry point, greedily descends layer by layer to level 0, and performs beam search at level 0 (maintaining a candidate set of width `ef_search`).
- **Key parameters**
  - `M`: maximum number of neighbors per upper layer (defaults to 16).
  - `M0`: maximum number of neighbors at level 0 (defaults to 32).
  - `ef_construction`: candidate width for graph construction; a larger value improves graph quality but slows construction.
  - `ef_search`: candidate width for queries; a larger value improves recall but increases latency.
- **Distance metrics**: two types are supported, L2 (L2 Norm) and IP (Inner Product); the runtime provides an optional dot+norm optimized path (L2 metric only).

### Comparison Between the Global Graph Index and the Sharded Baseline

Traditional sharded search divides data into multiple shards, builds a graph and performs search independently in each shard, and then aggregates and re-ranks results at a coordinator node. gd_hnsw instead first builds a complete HNSW graph over all data and then stores the graph by shard, **preserving cross-shard graph edges**.

**Table 3** Comparison between the sharded baseline and the gd_hnsw global graph approach

| Item | Sharded Baseline | gd_hnsw Global Graph |
|--------|--------------|-------------------|
| Index organization | Data is partitioned first, and each shard builds a local graph independently. | The graph is built over all data and then stored by shard. |
| Graph connectivity | Each local graph connects only vectors within its own shard. | Connections between different shards are preserved, so the graph remains a single complete graph logically. |
| Single query | Search each local graph separately and then aggregate results. | Search across shards along the same global graph, producing one result set. |
| Total cluster distance computation (scale model) | P·log(N/P) | log N |

Search workload is measured by the number of distance computations. Assume a dataset of N vectors evenly distributed across P shards. To illustrate how the workload changes, assume that graph search workload grows logarithmically with data size.

Under this scale model, an independent sharded index needs to perform P local searches, and the total computation grows as `P·log(N/P)`. The global graph performs only one search, and the computation grows as `log N`. Reducing the data size to 1/P does not mean that the computation of a single local graph search is also reduced to 1/P, so multiple local searches may amplify the total cluster workload. The two expressions are used to compare growth trends and do not imply that a fixed size relationship exists for any N and P.

The global graph retains cross-shard navigation paths, so a single search can continuously advance toward closer regions, reducing the extra overhead of navigating each local graph separately.

>![icon note](./public_sys-resources/icon-note.gif) **NOTE:**
>The logarithmic relationships above are used to explain why the computation is amplified; they cannot be directly converted into parallel query latency. Actual comparisons should use the same target recall.

### Distance Pushdown

Distance computation for remote neighbors can be dispatched to the process where the vectors reside, whose Distance thread computes it locally and returns "ID + distance". Distance pushdown converts "moving large vectors across nodes" into "returning a small amount of distance results across nodes", reducing cross-node transfer of raw vectors and offloading the search threads of the query process. When the result set is full, the pushdown request also carries the distance of the current worst result as an upper bound; the remote side returns only IDs and distances not greater than that bound, reducing the response size.

## Key Features

- **Global graph index**: an HNSW graph is built over all data and then stored by shard, preserving cross-shard edges; a query searches along the global graph and directly produces global top-K results, with no need for per-shard recall and merge.
- **Distance pushdown**: distance computation for remote shard vectors is dispatched to the process where the data resides for local execution, combined with intra-group sorting and upper-bound result filtering to reduce cross-node traffic.
- **URMA data plane**: remote adjacency lists/vectors are read one-sided via URMA READ and distance tasks are delivered via WRITE_NOTIFY; together with five registered memory regions and the resource directory, this enables zero-copy cross-node access.
- **Multithreaded parallelism and inter-query overlap**: the five thread types handle different responsibilities, and communication overlaps with computation. While a query waits for a remote operation, the Search thread switches to handle other queries.
- **Concurrency resource management**: the query pool limits in-flight queries; query-level and operation-level timeouts keep long tails under control; graceful exit (drain) is supported.
- **Observability**: the runtime has built-in profiling counters such as stage-wise latency and queue watermarks to identify whether the bottleneck lies in search, communication, or distance service.
- **Integrated Milvus access**: connects to Milvus QueryNode through the C ABI (`ub_c_api.h`); the access layer takes over raw vector search requests based on a switch; for details of the access behavior, see Milvus documentation.

## Abbreviations

| Abbreviation | Full Spelling |
|--------|----------|
| ABI | Application Binary Interface |
| CPU | Central Processing Unit |
| HNSW | Hierarchical Navigable Small World |
| IP | Inner Product |
| L2 | L2 Norm |
| LTS | Long Term Support |
| RPC | Remote Procedure Call |
| UMDK | Unified Memory Development Kit |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
|------|----------|------------|
| 01 | 2026-12-30 | This is the first official release. |
