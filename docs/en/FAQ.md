# FAQs and Troubleshooting Cases

<!-- md-trans-meta sourceCommit=704ebe1b8d304bccf4c2eea2d81a1063bacaee22 translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-02T11:46:57.406Z -->

This document provides FAQs and troubleshooting cases for gd_hnsw, covering installation and compilation, deployment environment, principles, and usage. (Cases are continuously being added.)

## Installation and Compilation Issues

### Milvus URMA Patch Check Failure

**Issue**

Running `git apply --check` as described in [Obtaining the Source Code and Patches](./quick_start.md#obtaining-the-source-code-and-patches) in the *Quick Start* fails, or `PATCH_CHECK_OK` is not output.

**Answer**

The check command only verifies whether the patch can be applied; it does not modify the source code. If the check fails, stop the subsequent application and build, and troubleshoot in the following order.

1. Confirm that the current directory is the selected Milvus source repository and check the output of `git describe --tags --always` and `git rev-parse HEAD`. This example requires Milvus v3.0.0 and its matching URMA patch.
2. Check that the patch file is complete, confirm that the downloaded content is the raw patch rather than an HTML page, and record the SHA-256 checksum of the file. If `No valid patches in input` is reported, first verify the file content and download method.
3. Run `git status --short` to check the working tree. If `patch does not apply` appears, verify the source version, existing modifications, and whether the patch has already been applied. You can use `git apply --reverse --check <patch_path>` to check whether reverse application is possible, but do not use this result to directly revert the source code or discard existing modifications.
4. After confirming that the source code matches the patch and that the working tree is in the required state, rerun the check command in the *Quick Start*. Apply the patch only after `PATCH_CHECK_OK` appears. If it still fails, retain the version, patch checksum, and complete error message, and ask the provider of the matching patch for confirmation.

### Build Error: UMDK/URMA Not Found ("ENABLE_URMA requires the URMA library, headers and bonding header")

**Issue**

When building the algorithm library, CMake (Cross-platform Make) reports the error: "ENABLE_URMA requires the URMA library, headers and bonding header".

**Answer**

This error means that after enabling `ENABLE_URMA`, the UMDK (Unified Memory Development Kit) / URMA (Unified Remote Memory Access) headers and libraries were not found. Confirm that the UB (UnifiedBus) components and drivers are installed (see "Installing UB Components and Drivers" in [Installation Guide](./installation_guide.md)). If UMDK is installed in a non-default path, specify it through the `UMDK_ROOT` environment variable or `CMAKE_PREFIX_PATH`. If the cross-node data plane is not needed, you can build with `ENABLE_URMA=OFF` instead (the build artifacts will not include cross-node capabilities).

### Build Error: fmt Not Found ("ub_hnsw requires fmt")

**Issue**

When building the algorithm library, CMake reports the error: "ub_hnsw requires fmt".

**Answer**

Confirm that the fmt development package is installed (such as `fmt-devel`); if fmt was installed through conan or from source, add its CMake package path to `CMAKE_PREFIX_PATH`.

### Build Error: Missing C++20 Features

**Issue**

The build reports missing C++20 features (such as `std::jthread`).

**Answer**

The compiler or standard library is too old. Use GCC 12.3 or later, and confirm that the build uses C++20 or a later standard.

## Deployment Environment Issues

### No Cross-Node Traffic at Runtime

**Issue**

After deployment, searches generate no cross-node traffic and cross-node capabilities are not in effect.

**Answer**

Confirm the following items one by one:

1. The algorithm library is built with `ENABLE_URMA=ON`.
2. URMA devices are available on each node. Enumerate them with `urma_admin show`, and check device attributes, EIDs, and inter-node send/receive tests as described in [Quick Start](./quick_start.md#checking-urma-devices-and-links);
3. The transport mode matches the device capabilities (the current driver requires the `rm` reliable messaging mode);
4. Peer resources have been published in the resource directory and imported.

### Cross-Node Ping Works but TCP/HTTP Fails

**Issue**

Ping tests between cluster nodes succeed, but cross-node service communication (TCP/HTTP) fails.

**Answer**

Ping only verifies ICMP reachability and does not indicate service connectivity. Use actual TCP/HTTP tests as the basis, and troubleshoot in the following order:

1. Confirm whether the two nodes are directly connected at Layer 2: `ip route get <peer_ip>`. The route should go directly through the local NIC, without an additional gateway.
2. Confirm that the neighbor table can resolve the peer address: `ip neigh show <peer_ip>`.
3. Use tools such as `nc` and `wget` to test cross-node TCP/HTTP connectivity.
4. If the link uses tunnel encapsulation, check whether intermediate network devices restrict tunnel packets or large packets; if necessary, use host routes for direct connectivity.

The URMA cross-node data plane is sensitive to network quality. For network acceptance, all items should be subject to actual test results.

### What Happens When the URMA Environment Does Not Meet Requirements?

**Issue**

What happens to the algorithm library when the deployment environment lacks URMA devices or is improperly configured?

**Answer**

There are three typical symptoms, depending on the scenario:

1. The library was built with `ENABLE_URMA=OFF`: calling an enabling or search interface returns `kInvalidArgument` ("built without URMA support"). Rebuild with `ENABLE_URMA=ON`.
2. URMA devices cannot be enumerated or the transport mode does not match device capabilities: enabling distributed search fails. The current driver requires the `rm` reliable messaging mode.
3. No URMA context has been injected (`UbSetUrmaContext` was not called): enabling distributed search returns `kInvalidArgument`.

Troubleshooting suggestions: confirm devices, EIDs, and RM capabilities as described in [Quick Start](./quick_start.md#checking-urma-devices-and-links), confirm that the library is built with `ENABLE_URMA=ON`, and check that the context has been injected in the integration flow.

### Troubleshooting Run-Through Path Verification Failures

**Issue**

When verifying the run-through path step by step as described in [Quick Start](./quick_start.md), a step fails. How can I locate the cause?

**Answer**

First identify the failing step, then troubleshoot against the following table. When an algorithm library interface returns a non-zero value, rely on that return code and read any error details available from `UbLastError`. Some interfaces do not update this string; if the details are empty or contain an old value, locate the cause using the phase of the call and the host logs.

**Log Access**

By default, the algorithm library writes logs with prefixes such as `[ub_hnsw INFO]` to the process standard error and does not use a fixed log file. The host can take over log output. When Milvus's `log.file.rootPath` is empty, logs are output to standard output and standard error by default; after this item is configured, check the logs in the configured directory.

The *Quick Start* runs etcd, MinIO, and Pulsar through Docker Compose, and starts Milvus components directly as processes. The startup commands redirect standard output and standard error to component logs under `$LOG_DIR` and record PIDs in `$PID_DIR`. Check these logs and PIDs first, along with the status of the Compose middleware.

When using other deployment methods, add log checks according to the actual environment: for Docker, use `docker logs <container_name> --tail 200`; for Kubernetes, use `kubectl logs -n <namespace> <pod_name> -c <container_name> --tail=200`. After a container restarts, add `--previous` to view the previous container logs.

| Step | Common Failure Causes | Self-Check Commands/Interfaces |
| --- | --- | --- |
| Environment preparation | URMA devices not recognized, invalid EID, transport mode mismatch, inter-node communication failure | Check URMA devices and links as described in the *Quick Start*; also use `nc`/`wget` to check TCP/HTTP connectivity of the database service. |
| Build/obtain the algorithm library | UMDK/URMA headers and libraries not found, fmt missing, compiler too old | See the "Installation and Compilation Issues" section of this document. |
| Deploy the cluster | Components exited, middleware connection failures, number of worker QueryNodes not matching the number of global graph shards | Check PIDs, component logs, and Compose status; in this example, 8 worker QueryNodes correspond to 8 global graph shards, excluding Proxy, coordinator components, and other data processing components. |
| Import data | Connection failure, write failure, data status or row count mismatch | Check client output, datanode and middleware logs, and confirm `IMPORT_OK` and 1 million data records. |
| Build the global index | Build job not completed, abnormal parameters or build components | Check the `create_index` result, index build progress, and datanode logs; confirm `INDEX_OK` and the number of indexed rows. |
| Load and enable | Shards not loaded, resources not published, peer resources not imported, URMA context not injected | Check load progress and QueryNode logs, verify ownership of the 8 global shards, resource publishing, and peer imports; client load completion alone does not prove that the algorithm is enabled. |
| Verify queries | Query parameters out of range, collection not loaded, runtime not enabled | Check client errors, `SEARCH_COMPLETED`, and the corresponding QueryNode algorithm completion logs; verify the distance, top-K, and `ef`. |

When developing your own host and calling the C ABI directly, check `global.meta`, `upper_graph.index`, and the local `shard_N.index` against [API Reference](./api_reference.md), and use `UbGetShardStatus`, `UbEnableDistributedSearch`, and `UbLastError` to help locate the issue. `UbRpcDistanceReady` only indicates whether a runtime object exists, and `UbPing` only verifies interface call reachability; neither can replace actual search verification. In the *Quick Start*, the index is built and loaded by the Milvus access layer, so there is no need to manually place index triplets in `INDEX_DIR`.

**Common Self-Check Commands**

The following directories follow the *Quick Start*. Modify paths and service addresses according to your actual configuration. In this example, the proxy port is 16745 and the etcd access port is 31114, which may differ from the internal container ports. `nc` checks TCP ports, while `wget` is only for HTTP services; do not use HTTP probing commands to test interfaces that provide only gRPC.

```bash
export QS_ROOT=/opt/milvus-urma
export MILVUS_HOME="$QS_ROOT/milvus"
export LOG_DIR="$MILVUS_HOME/logs"
export PID_DIR="$MILVUS_HOME/run"
export COMPOSE_DIR="$MILVUS_HOME"  # Directory containing the complete Compose configuration
PROXY_HOST=127.0.0.1              # Change to the actual proxy address
ETCD_HOST=replace-with-the-actual-etcd-address-in-milvus.yaml

# Check URMA devices. For the complete procedure, see the Quick Start.
urma_admin show

# Check TCP connectivity from the client to the Milvus proxy and from nodes to etcd.
nc -vz "$PROXY_HOST" 16745
nc -vz "$ETCD_HOST" 31114

# Check local listening ports and time synchronization status.
ss -lntp
timedatectl status

# Check the Milvus processes started this time and their logs.
for pid_file in "$PID_DIR"/*.pid; do
    test -s "$pid_file" || { printf 'Check the PID directory: %s\n' "$PID_DIR"; exit 1; }
    pid=$(cat "$pid_file")
    if kill -0 "$pid" 2>/dev/null; then
        ps -p "$pid" -o pid,args
    else
        printf 'Process exited: %s\n' "$pid_file"
    fi
done
tail -n 50 "$LOG_DIR/mixcoord.log" "$LOG_DIR/proxy.log" "$LOG_DIR/datanode.log"
tail -n 50 "$LOG_DIR"/querynode_*.log

# Check the Compose middleware; the directory should contain the complete deployment configuration identical to that at startup.
(cd "$COMPOSE_DIR" && docker compose ps && \
  docker compose logs --tail=50 etcd minio pulsar)
```

## Principles and Usage Issues

### What Is the Difference Between a Global Index and a Sharded Index?

**Issue**

How does the global index of gd_hnsw differ from a traditional shard index?

**Answer**

Traditional sharded search divides data into multiple shards, builds a graph and performs search independently for each shard, and then aggregates and re-ranks results at a coordinator node. gd_hnsw first builds a complete graph over all data, then stores it by shard while preserving cross-shard graph edges; a query searches along the same global graph and directly produces the global top-K. In terms of the number of distance computations, assuming N vectors are evenly distributed across P shards, the total computation of the sharded approach grows as `P·log(N/P)`, while the global graph approach is `log N`. For a detailed comparison, see "Comparison Between the Global Graph Index and the Sharded Baseline" in [Feature Introduction](./feature_introduction.md).

### Why Does an Idle Query Process Still Consume CPU?

**Issue**

Why does a query process still consume CPU when no query tasks are running?

**Answer**

This is a design trade-off for lower query latency: Search threads and READ/RPC Progress threads use busy polling (busy mode) by default, continuously polling instead of sleeping when no tasks are available, so they still consume CPU when idle. The READ/RPC Progress threads can be configured with `progress_mode=adaptive` to switch to sleeping when idle and reduce CPU usage; the spinning behavior of Search threads cannot be disabled through configuration.

## Abbreviations

| Abbreviation | Full Spelling |
| --- | --- |
| CMake | Cross-platform Make |
| CPU | Central Processing Unit |
| FAQ | Frequently Asked Questions |
| GCC | GNU Compiler Collection |
| HTTP | HyperText Transfer Protocol |
| RPC | Remote Procedure Call |
| TCP | Transmission Control Protocol |
| UB | UnifiedBus |
| UMDK | Unified Memory Development Kit |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
| --- | --- | --- |
| 01 | 2026-12-30 | This is the first official release. |
