# API Reference

<!-- md-trans-meta sourceCommit=ec1e8ca5dd3eea133e664ca2e073ec69d6f4555f translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-01T11:46:57.406Z -->

This document describes the external interface definitions, descriptions, and calling conventions of gd_hnsw.

## Overview

This document describes the APIs of gd_hnsw. gd_hnsw uses an HNSW graph index, and cross-node communication is based on URMA (Unified Remote Memory Access).

This document describes the C interfaces provided by the header file `ub_c_api.h`, which allow hosts such as Milvus to integrate with the retrieval runtime.

Calling sequence: Inject the URMA context and configure it first, then load shards and create the mailbox, publish and import resources, enable and execute retrieval, and finally release. For the complete integration procedure, see [Quick Start](./quick_start.md#integrating-the-c-abi).

The calling conventions are as follows.

- Unless otherwise specified, C interfaces return `0` for success and a non-zero value for failure.
- Configuration and output structures must be zero-initialized, and the `reserved` field must remain 0.
- The host should perform loading, resource publishing, enabling, and releasing sequentially, and avoid concurrently changing the runtime state.

## Status Codes

| Status Code | Description |
|--------|------|
| kOk (0) | Success |
| kInvalidArgument | Invalid argument |
| kInvalidFormat | Invalid index format |
| kOutOfRange | Value out of range |
| kResourceExhausted | Insufficient resources |
| kProtocolError | Protocol error |
| kTimeout | Operation timed out |
| kCancelled | Operation cancelled |
| kTransportError | Communication error |
| kInternalError | Internal error |

## Configuration Interfaces

### UbSetUrmaContext

**Interface Definition**

```cpp
int UbSetUrmaContext(void* urma_context);
```

**Interface Purpose**

Sets the URMA context (`urma_context_t*`) created by the host. The library borrows the context, and the host is responsible for creating and releasing it.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| urma_context | void* | Must be a valid context in service mode; set it before enabling retrieval. |

The context cannot be changed after the runtime is enabled. The host must release the context only after the runtime has been stopped successfully.

### UbConfigure

**Interface Definition**

```cpp
int UbConfigure(const UbConfig* cfg);
```

**Interface Purpose**

Saves runtime configuration such as threads, CPU, and memory budgets. Call this interface before loading shards for the first time. `cfg` must not be NULL. The configuration cannot be modified after retrieval is enabled.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| cfg | const UbConfig* | Non-NULL pointer to a configuration structure; see the table below for fields. |

**UbConfig Field Description**

| Field | Type | Description |
|------|------|------|
| search_workers | uint32_t | Number of Search threads; 0 = automatic |
| distance_workers | uint32_t | Number of Distance threads; 0 = automatic |
| read_progress_workers | uint32_t | Number of READ Progress threads; 0 = automatic |
| rpc_progress_workers | uint32_t | Number of RPC Progress threads; 0 = automatic |
| cpu_bind_mode | const char* | `auto` or `none`; NULL = `auto` |
| cpu_layout | const char* | `auto`, `contiguous`, `llc-isolated`, or `llc-spread`; NULL = `contiguous` |
| progress_mode | const char* | `busy` or `adaptive`; NULL = `busy` |
| allowed_cpus | const uint32_t* | Required; non-empty list of CPUs available to the process |
| allowed_cpu_count | uint32_t | Length of the CPU list, must be greater than 0 |
| max_active_queries | uint32_t | Maximum number of in-flight queries, must be greater than or equal to 1; an initial value of 16 is recommended |
| read_jfs_depth | uint32_t | Depth of the URMA READ send queue; 0 = automatic |
| queue_memory_budget_bytes | uint64_t | Queue memory budget; 0 = 1 GiB (Gibibyte) by default |
| registered_rpc_memory_budget_bytes | uint64_t | Registered RPC memory budget; 0 = 8 GiB by default |
| query_timeout_ms | uint32_t | Query timeout in milliseconds; 0 = 30000 by default |
| operation_timeout_ms | uint32_t | Operation timeout in milliseconds; 0 = 5000 by default, must not exceed the query timeout |
| expand_batch | uint32_t | Number of nodes expanded per round; 0 = 1 by default; explicit value range: [1,64] |
| runtime_options | const char* | Optional configuration string that overrides the corresponding fields; NULL = empty string |
| urma_device_name | const char* | A valid non-empty URMA device name must be provided before enabling distributed retrieval |
| urma_eid_index | uint32_t | Index of the EID (Endpoint Identifier) on the URMA device; can be 0 |

>![icon note](./public_sys-resources/icon-note.gif) **NOTE:**
>Do not start with an all-zero configuration. Fill in the device name, CPU list and its length, and `max_active_queries`. `UbConfigure` only temporarily stores the configuration; loading interfaces do not parse the runtime configuration. It is recommended to call `UbEstimateRuntimeMemory` before loading for early validation: `max_active_queries=0` returns `kOutOfRange` at this step. If the memory estimation interface is not called, this error is returned when the mailbox is created (`UbEnsureRpcMailbox`); the enabling interface also parses the configuration again. An empty CPU list causes memory estimation or mailbox creation to fail.

`runtime_options` uses space-separated values. Example:

```text
--use-dot-norm --layer0-sort local-only --request-ring-depth 32
```

The following table lists common options; unsupported options are rejected during configuration parsing.

| Option | Default Value | Description |
|------|--------|------|
| --use-dot-norm | Disabled | Enables the squared distance optimization for L2 (L2 Norm, Euclidean distance); applies only to L2 |
| --layer0-sort | all | Sorting scope for level 0: `all`, `local-only`, or `upper-only` |
| --request-ring-depth | 8 | Depth of the RPC request ring, must be a positive power of two |
| --drain-timeout-ms | 30000 | Timeout in milliseconds for waiting for in-flight tasks to drain during stop |
| --profile | Disabled | Enables runtime profiling statistics |

### UbEstimateRuntimeMemory

**Interface Definition**

```cpp
int UbEstimateRuntimeMemory(const char* root, uint32_t shard, uint64_t* bytes);
```

**Interface Purpose**

Validates the runtime configuration and estimates memory after `UbConfigure` and before loading shards. The returned value includes queues, RPC and READ buffers, operation pools, and access tables, but excludes the index graph, vectors, and all host-side overhead.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| root | const char* | Index triplet directory |
| shard | uint32_t | Local shard ID |
| bytes | uint64_t* | Non-NULL output pointer that returns the estimated number of bytes |

## Loading Interfaces

### UbSeedFromDir

**Interface Definition**

```cpp
int UbSeedFromDir(const char* triple_dir,
                  const uint32_t* shard_ids, uint32_t count);
```

**Interface Purpose**

Loads all shards or specified shards from the index triplet directory. Difference from `UbLoadShardFromDir`: `UbSeedFromDir` is designed for loading all shards or a subset of shards at once, suitable for local debugging and verification; `UbLoadShardFromDir` loads a single shard, includes a built-in consistency check that the sum of row counts across shards equals `ntotal`, and can write metadata back. It is recommended for "one shard per process" service deployments.

Loading is idempotent per shard for the same index; when starting from an empty runtime, if shard loading returns an error, the data loaded in this call is rolled back.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| triple_dir | const char* | Directory containing `global.meta`, `upper_graph.index`, and shard files |
| shard_ids | const uint32_t* | Array of shard IDs to load; each shard ID must be greater than or equal to 0 and less than `num_shards` |
| count | uint32_t | Length of the array; when `shard_ids==NULL` or `count==0`, all shards are loaded |

In distributed services, each process keeps only one local shard, which can be determined by calling `UbSetLocalShard` after loading.

### UbLoadShardFromDir

**Interface Definition**

```cpp
int UbLoadShardFromDir(const char* triple_dir, uint32_t shard_id,
                       UbIndexMeta* out_meta);
```

**Interface Purpose**

Loads one shard, verifies that the shard exists and that the sum of the declared row counts of all shards equals `ntotal`. It is suitable for "one shard per process" service deployments. When metadata needs to be read and loaded, pass `out_meta`.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| triple_dir | const char* | Non-empty directory path containing the index triplet |
| shard_id | uint32_t | Local shard ID, must be a valid shard declared in the index |
| out_meta | UbIndexMeta* | Can be NULL; when non-NULL, returns the loaded metadata |

**UbIndexMeta Output Fields**

| Field | Type | Description |
|------|------|------|
| dim | uint32_t | Vector dimension |
| ntotal | uint64_t | Total number of global vectors |
| shard_count | uint32_t | Number of global shards |
| local_count | uint64_t | Number of vectors in the specified shard |
| reserved | uint64_t | Reserved field, returns 0 |

### UbReadIndexMeta

**Interface Definition**

```cpp
int UbReadIndexMeta(const char* triple_dir,
                    uint32_t shard_id,
                    UbIndexMeta* out_meta);
```

**Interface Purpose**

Only reads metadata from `global.meta` without loading shards. It is suitable for reading the index size, dimension, or number of shards.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| triple_dir | const char* | Non-empty directory path containing the index triplet |
| shard_id | uint32_t | Selects the shard to inspect; if out of range, `local_count` returns 0 |
| out_meta | UbIndexMeta* | Non-NULL output pointer; for fields, see the output field table in [UbLoadShardFromDir](#ubloadshardfromdir) |

### UbSetLocalShard

**Interface Definition**

```cpp
int UbSetLocalShard(uint32_t shard_id);
```

**Interface Purpose**

Specifies the shard served by this process; it must be called before enabling retrieval. The shard must already be loaded; if multiple shards have been loaded, only the specified shard is retained after this call. After enabling, the shard cannot be changed through this interface; the runtime must be successfully shut down first.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| shard_id | uint32_t | ID of the shard served by this process, must be loaded |

### UbGetShardStatus

**Interface Definition**

```cpp
int UbGetShardStatus(UbShardStatus* out);
```

**Interface Purpose**

Reads a snapshot of the loading status of this process; avoid concurrent loading or shutdown while reading.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| out | UbShardStatus* | Non-NULL pointer to an output structure |

**UbShardStatus Output Fields**

| Output Structure | Field | Type | Description |
|------------|------|------|------|
| UbShardStatus | local_shard_id | uint32_t | Unique local shard ID; `UB_NO_LOCAL_SHARD` if no unique shard has been determined |
| UbShardStatus | loaded_count | uint32_t | Number of loaded shards |
| UbShardStatus | expected_count | uint32_t | Number of global shards |
| UbShardStatus | reserved | uint32_t | Reserved field, returns 0 |

### UbBindGlobalGraphIdentity

**Interface Definition**

```cpp
int UbBindGlobalGraphIdentity(const char* graph_id, uint64_t epoch);
```

**Interface Purpose**

Binds the graph identity after successful loading. Repeated calls with the same graph identity are idempotent; to change the identity, the runtime must be successfully shut down first.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| graph_id | const char* | Non-empty graph identity string |
| epoch | uint64_t | Graph version, must be greater than 0 |

### UbReuseGlobalGraphShard

**Interface Definition**

```cpp
int UbReuseGlobalGraphShard(const char* graph_id, uint64_t epoch,
                            uint32_t shard, int* out_reused,
                            UbSeededShardInfo* out_info);
```

**Interface Purpose**

Checks whether the bound graph identity and the target shard can be reused. On a reuse hit, `out_reused=1` and `out_info` is filled. If no graph identity has been bound, the call succeeds with `out_reused=0`, and the host continues loading normally; an error is returned if the identity does not match or the target shard is not loaded locally.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| graph_id | const char* | Non-empty graph identity string |
| epoch | uint64_t | Graph version to match, must be the same as the bound version |
| shard | uint32_t | ID of the shard to reuse |
| out_reused | int* | Non-NULL output pointer; `1` indicates a hit, and `0` indicates a miss |
| out_info | UbSeededShardInfo* | Non-NULL pointer to an output structure; read its fields only on a hit |

**UbSeededShardInfo Output Fields**

| Output Structure | Field | Type | Description |
|------------|------|------|------|
| UbSeededShardInfo | dim | uint32_t | Vector dimension of the loaded shard |
| UbSeededShardInfo | count | uint64_t | Number of vectors in the loaded shard |
| UbSeededShardInfo | reserved | uint32_t | Reserved field, returns 0 on a hit |

## Resource Publishing and Import Interfaces

### UbEnsureRpcMailbox

**Interface Definition**

```cpp
int UbEnsureRpcMailbox(UbRpcMailboxRegions* out);
```

**Interface Purpose**

Creates the local RPC mailbox after shards are loaded and returns memory information for the host to register and publish. It can be called repeatedly.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| out | UbRpcMailboxRegions* | Non-NULL output structure that returns the addresses/byte sizes of the three registered memory regions and the ring depth |

**UbRpcMailboxRegions Output Fields**

| Field | Type | Description |
|------|------|------|
| requests_address / requests_bytes | void* / uint64_t | Request memory address/byte size, corresponding to role 2 |
| responses_address / responses_bytes | void* / uint64_t | Response memory address/byte size, corresponding to role 3 |
| notify_address / notify_bytes | void* / uint64_t | Notification memory address/byte size, corresponding to role 4 |
| ring_depth | uint32_t | Mailbox ring depth |
| reserved | uint32_t | Reserved field, returns 0 |

### UbGetGraphPublishSnapshot

**Interface Definition**

```cpp
int UbGetGraphPublishSnapshot(uint32_t capacity,
                              UbShardRegion* out_regions,
                              UbGraphPublishSnapshot* out_snapshot);
```

**Interface Purpose**

Obtains the graph and vector memory addresses of local shards and the global entry information for the host to publish resources.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| capacity | uint32_t | Capacity of the `out_regions` array |
| out_regions | UbShardRegion* | Array of shard memory information allocated by the caller |
| out_snapshot | UbGraphPublishSnapshot* | Non-NULL output structure |

First pass `capacity=0` and `out_regions=NULL` to query `region_count`, then allocate an array with sufficient capacity and call again. Read the results from `out_regions`; `out_snapshot->regions` is always NULL.

| Output Structure | Field | Type | Description |
|------------|------|------|------|
| UbShardRegion | shard_id | uint32_t | Shard ID |
| UbShardRegion | graph_address / graph_bytes | void* / uint64_t | Layer-0 graph memory address/byte size |
| UbShardRegion | vector_address / vector_bytes | void* / uint64_t | Vector memory address/byte size |
| UbGraphPublishSnapshot | regions | const UbShardRegion* | Always NULL; read results from the caller-provided `out_regions` |
| UbGraphPublishSnapshot | region_count | uint32_t | Number of returned shard memory information entries |
| UbGraphPublishSnapshot | shard_count | uint32_t | Number of global shards |
| UbGraphPublishSnapshot | entry_shard_id | uint32_t | Shard containing the global entry point |
| UbGraphPublishSnapshot | entry_vertex_id / entry_level | uint64_t / int32_t | ID/level of the global entry point |
| UbGraphPublishSnapshot | reserved | uint32_t | Reserved field, returns 0 |

Determine the local shard with `UbSetLocalShard` before reading and publishing resources. The memory is managed by the runtime and is valid only while the corresponding shards remain loaded; re-obtain it after the set of loaded shards changes.

### UbValidateShardLayout

**Interface Definition**

```cpp
int UbValidateShardLayout(uint32_t shard_id,
                          uint32_t shard_count,
                          uint32_t entry_shard_id,
                          uint64_t entry_vertex_id);
```

**Interface Purpose**

Before importing peer resources, validates that their shard count, shard IDs, and entry point ownership are consistent with the local index. This interface returns 0 on success. This check alone cannot confirm that the resources come from the same index construction.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| shard_id | uint32_t | ID of the shard to which the peer resource belongs |
| shard_count | uint32_t | Number of global shards published by the peer |
| entry_shard_id | uint32_t | Shard containing the global entry point published by the peer |
| entry_vertex_id | uint64_t | ID of the global entry point published by the peer |

### UbImportPeerHandles

**Interface Definition**

```cpp
int UbImportPeerHandles(uint32_t shard_id,
                        uint32_t role,
                        const void* rjetty_descriptor,
                        uint32_t descriptor_bytes,
                        uint32_t jetty_token,
                        void* target_segment);
```

**Interface Purpose**

Imports peer resource handles already activated by the host; returns 0 on success. The runtime borrows the target segment, and the host should retain the link resources until the runtime has been stopped successfully and drained.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| shard_id | uint32_t | Peer shard ID |
| role | uint32_t | Resource role, ranging from 0 to 4; see the table below |
| rjetty_descriptor | const void* | Non-NULL peer endpoint descriptor data |
| descriptor_bytes | uint32_t | Size of the descriptor data in bytes, must be greater than 0 |
| jetty_token | uint32_t | Peer endpoint token |
| target_segment | void* | Valid target segment pointer provided by the host, must not be NULL |

**Resource Role Description**

| Role | Resource |
|------|------|
| 0 | topology: layer-0 graph structure |
| 1 | vectors: base vectors |
| 2 | distance-tasks: distance requests, corresponding to the mailbox requests region |
| 3 | distance-results: distance responses, corresponding to the mailbox responses region |
| 4 | distance-notify: completion notifications, corresponding to the mailbox notify region |

>![icon note](./public_sys-resources/icon-note.gif) **NOTE:**
>Handles are managed by the host. The host may release link resources only after the runtime has been stopped successfully and drained; if stopping fails, the resources must continue to be retained.

### UbRemovePeerHandles

**Interface Definition**

```cpp
void UbRemovePeerHandles(uint32_t shard_id, uint32_t role);
```

**Interface Purpose**

Removes the temporarily stored handle of the specified peer resource without releasing the resource held by the host. This interface returns no value and does not stop the runtime that is using the resource; the runtime must still be stopped successfully and drained before the resource is released.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| shard_id | uint32_t | Peer shard ID |
| role | uint32_t | Role of the resource to remove; for details, see the resource role description table in [UbImportPeerHandles](#ubimportpeerhandles) |

## Enabling and Search Interfaces

### UbEnableDistributedSearch

**Interface Definition**

```cpp
int UbEnableDistributedSearch(char* msg, int msg_capacity);
```

**Interface Purpose**

Starts distributed search for typical enabling scenarios where the host has no startup deadline and needs to read the failure reason. On failure, the reason is written to a valid `msg` buffer and `UbLastError` is updated. Use [UbEnableDistributedSearchWithTimeout](#ubenabledistributedsearchwithtimeout) when the host has a startup deadline.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| msg | char* | Optional buffer for the failure reason, can be NULL |
| msg_capacity | int | Size of the buffer in bytes; if greater than 0, at most this capacity is written, including the string terminator |

Before calling, provide a valid non-empty URMA device name, inject the context, retain only one local shard, create the mailbox, and import all five types of resource handles from every remote shard. If resources are not ready, you can retry after supplying the missing resources. If a runtime already exists, repeated calls return its current status, which is 0 when healthy.

### UbEnableDistributedSearchWithTimeout

**Interface Definition**

```cpp
int UbEnableDistributedSearchWithTimeout(int64_t timeout_ns);
```

**Interface Purpose**

Starts distributed search within the remaining startup budget given by the caller. This interface is recommended when the host has a startup deadline (such as a liveness probe window), to avoid waiting beyond the host budget. This variant does not provide a `msg` buffer and does not guarantee that `UbLastError` is updated. When troubleshooting, rely on the return code of this call and the host logs.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| timeout_ns | int64_t | Startup budget in nanoseconds; -1 = no limit, 0 = immediate timeout, less than -1 = invalid argument |

Before calling, provide a valid non-empty URMA device name, inject the context, retain only one local shard, create the mailbox, and import all five types of resource handles from every remote shard. If resources are not ready, you can retry after supplying the missing resources. If a runtime already exists, repeated calls return its current status, which is 0 when healthy.

### UbSearch

**Interface Definition**

```cpp
int UbSearch(const float* query, uint32_t nq, uint32_t dim, uint32_t topk,
             uint32_t ef_search, const char* metric_name,
             int64_t* out_ids, float* out_dists);
```

**Interface Purpose**

Performs a global search on a batch of query vectors and synchronously returns the top-K results. Distributed search must be enabled successfully first. This interface uses the configured timeout `query_timeout_ms` and is equivalent to [UbSearchWithTimeout](#ubsearchwithtimeout) with `timeout_ns=-1`. Use the timeout version when the host has a request deadline.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| query | const float* | Non-NULL, `nq × dim` consecutive float values, with no NaN (Not a Number) or infinity |
| nq | uint32_t | Number of query vectors in this batch, ranging from 1 to 4096; call in batches for more vectors |
| dim | uint32_t | Vector dimension, must be consistent with the index |
| topk | uint32_t | Number of results returned per query, must be greater than 0 |
| ef_search | uint32_t | Search candidate set width, must be greater than or equal to `topk` |
| metric_name | const char* | L2 or IP (Inner Product), must be consistent with the index |
| out_ids | int64_t* | Non-NULL, `nq × topk` entries allocated by the caller |
| out_dists | float* | Non-NULL, `nq × topk` entries allocated by the caller |

**Output Convention**: Results are arranged consecutively in query order; when fewer than top-K results are available, they are padded with `id=-1` and `distance=+inf`.

### UbSearchWithTimeout

**Interface Definition**

```cpp
int UbSearchWithTimeout(const float* query, uint32_t nq, uint32_t dim, uint32_t topk,
                        uint32_t ef_search, const char* metric_name,
                        int64_t timeout_ns, int64_t* out_ids, float* out_dists);
```

**Interface Purpose**

Executes a batch of queries within the remaining time budget of this request and synchronously returns the global top-K. Distributed search must be enabled successfully first; queries in the same batch share a deadline, and queuing and execution are limited by both the configured timeout and the remaining request budget.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| query | const float* | Non-NULL, `nq × dim` consecutive float values, with no NaN (Not a Number) or infinity |
| nq | uint32_t | Number of query vectors in this batch, ranging from 1 to 4096; call in batches for more vectors |
| dim | uint32_t | Vector dimension, must be consistent with the index |
| topk | uint32_t | Number of results returned per query, must be greater than 0 |
| ef_search | uint32_t | Search candidate set width, must be greater than or equal to topk |
| metric_name | const char* | L2 or IP (Inner Product), must be consistent with the index |
| timeout_ns | int64_t | Remaining request budget in nanoseconds; -1 = use the configured timeout, 0 = immediate timeout, less than -1 = invalid argument |
| out_ids | int64_t* | Non-NULL, `nq × topk` entries allocated by the caller |
| out_dists | float* | Non-NULL, `nq × topk` entries allocated by the caller |

**Output Convention**: Results are arranged consecutively in query order; when fewer than top-K results are available, they are padded with `id=-1` and `distance=+inf`.

## Release Interfaces

### UbStopDistributedSearch

**Interface Definition**

```cpp
int UbStopDistributedSearch(void);
```

**Interface Purpose**

Stops accepting queries, waits for in-flight tasks to drain, and stops the runtime.

**Parameter Description**

None

### UbShutdown

**Interface Definition**

```cpp
int UbShutdown(void);
```

**Interface Purpose**

Stops the runtime and releases the loaded index, mailbox, and temporarily stored handles; they can be reloaded after a successful stop.

**Parameter Description**

None

Both interfaces can be called repeatedly. Check the return code; if stopping or shutdown fails, do not release the URMA context or link resources held by the host.

## Diagnostic Interfaces

### UbPing

**Interface Definition**

```cpp
int UbPing(int x);
```

**Interface Purpose**

Returns `x + 1` to verify whether the interface call is reachable.

**Parameter Description**

| Parameter | Type | Description |
|------|------|------|
| x | int | Integer used for connectivity verification; ensure that `x + 1` does not exceed the int range |

### UbRpcDistanceReady

**Interface Definition**

```cpp
int UbRpcDistanceReady(void);
```

**Interface Purpose**

Returns 1 if the runtime object exists, otherwise 0; it cannot replace a health check.

**Parameter Description**

None

### UbLastError

**Interface Definition**

```cpp
const char* UbLastError(void);
```

**Interface Purpose**

Returns error details stored for the calling thread; returns NULL if empty. Some failure branches do not update the details and may retain an old value, so the return code of this call should prevail. The string is managed by the library and must not be freed by the caller; it should be copied promptly before the next library call on the same thread.

**Parameter Description**

None

### UbRpcLayout

**Interface Definition**

```cpp
const char* UbRpcLayout(void);
```

**Interface Purpose**

Returns a string describing the layout of the local RPC mailbox; an empty string is returned if the mailbox has not been created. The string is managed by the library and must not be freed by the caller; it should be copied before the next call to this interface on the same thread.

**Parameter Description**

None

## Abbreviations

| Abbreviation | Full Spelling |
|--------|----------|
| API | Application Programming Interface |
| CPU | Central Processing Unit |
| EID | Endpoint Identifier |
| GiB | Gibibyte |
| HNSW | Hierarchical Navigable Small World |
| ID | Identifier |
| IP | Inner Product |
| L2 | L2 Norm |
| NaN | Not a Number |
| RPC | Remote Procedure Call |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
|------|----------|------------|
| 01 | 2026-12-30 | This is the first official release. |
