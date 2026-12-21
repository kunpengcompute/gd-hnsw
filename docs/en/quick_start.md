# Quick Start

<!-- md-trans-meta sourceCommit=cb9b1c083a6a59a9b817888a0da2eae5fe3488b0 translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-03T11:46:57.406Z -->

This document describes the function verification procedure for integrating gd_hnsw with Milvus, and the procedure for integrating the algorithm library through the C ABI.

## Integrating Milvus

### Feature Overview

gd_hnsw is an algorithm-side global distributed HNSW search library that provides cross-shard graph search and distance computation capabilities through URMA. Milvus is a vector database that manages vector data, builds and loads indexes, and provides search interfaces to users. After the two are integrated, users perform data import, index building, loading, and search through Milvus, while gd_hnsw executes the global graph search.

### Environment Deployment

This example directly runs Milvus processes and starts 8 worker QueryNodes on a Kunpeng server with URMA devices, using 8 global graph shards. The reference environment and supporting software are as follows.

**Table 1** Reference environment and supporting software

| Item | Environment and Software Requirements |
| ---- | -------------------- |
| Server | Kunpeng 950 processor, AArch64 architecture, with URMA devices |
| CPU and NUMA allocation | This example uses 4 NUMA nodes, and each worker QueryNode is allocated 48 logical CPUs. For the allocation method, see [Planning QueryNode CPUs and NUMA](#planning-querynode-cpus-and-numa). |
| OS | openEuler 24.03 LTS SP3 |
| Compiler | GCC 12.3. The compiler and standard library must support C++20. |
| Build tool | CMake 3.22 or later |
| Database | Milvus v3.0.0, with the supporting URMA patch applied and built together with gd_hnsw |
| Container mode | Docker and Docker Compose are used to run etcd, MinIO, and Pulsar; Milvus components run directly as processes on the host. |
| etcd image | `milvusdb/etcd:3.5.5-r2` |
| MinIO image | `minio/minio:RELEASE.2024-05-28T17-19-04Z` |
| Pulsar image | `apachepulsar/pulsar:2.8.2` |
| Verification client | Python 3.9 or later, PyMilvus 3.0.1, h5py, and NumPy |
| Other tools | Bash, Git, make, numactl, and curl. For complete database build dependencies, see [database documentation](https://gitcode.com/boostkit/milvus/tree/master). |

This example runs in the Kunpeng 950 and openEuler 24.03 LTS SP3 environment described above and is provided only as a functional verification reference. Actual operations are not bound to a specific server name or service IP; use a server that meets the requirements, and fill in subsequent parameters according to the local CPU/NUMA topology, deployment directory, and service addresses. The CPU allocation in the table is the configuration for this example and does not serve as a fixed minimum requirement for all deployment scenarios. The middleware images are taken from the Compose configuration provided with this example.

For URMA device and software requirements, see [Environment Requirements](./installation_guide.md#environment-requirements) and [Installing UB Components and Drivers](./installation_guide.md#installing-ub-components-and-drivers) in the *Installation Guide*.

### Functional Verification Procedure

The functional verification procedure after integrating gd_hnsw with Milvus is as follows.

1. [Preparing the Source Code and Operating Environment](#preparing-the-source-code-and-operating-environment)
2. [Preparing Database Middleware](#preparing-database-middleware)
3. [Configuring the Milvus Process Environment](#configuring-the-milvus-process-environment)
4. [Starting the Cluster in Order](#starting-the-cluster-in-order)
5. [Preparing GIST Data and Clients](#preparing-gist-data-and-clients)
6. [Verifying That the Algorithm Takes Effect](#verifying-that-the-algorithm-takes-effect)
7. [FAQs](#faqs)

#### Preparing the Source Code and Operating Environment

##### Obtaining the Source Code and Patches

**Table 2** Source code and supporting materials

| Material | How to Obtain |
| ---- | -------- |
| Official Milvus source code | [Milvus v3.0.0](https://github.com/milvus-io/milvus/releases/tag/v3.0.0) |
| Milvus URMA patch | [0001-milvus-add-urma-global-hnsw-search.patch](https://gitcode.com/boostkit/milvus/blob/master/src/milvus-3.0.0/feature-patches/0001-milvus-add-urma-global-hnsw-search.patch) |
| gd_hnsw algorithm source code | [gd-hnsw repository](https://gitcode.com/boostkit/gd-hnsw), the `gd_hnsw_urma/` directory of the `master` branch |
| Milvus build environment and complete dependencies | See the build environment and dependency instructions in [database documentation](https://gitcode.com/boostkit/milvus/tree/master). |
| Database operating environment | The complete `configs/milvus.yaml` matching the patch, the Docker Compose deployment configuration and its environment variables, and the override files. See [database documentation](https://gitcode.com/boostkit/milvus/tree/master). |

This document collectively refers to the documentation provided by the database team and matching the patch version in use as the [database documentation](https://gitcode.com/boostkit/milvus/tree/master). Obtain the build environment and dependency instructions, and the database and middleware deployment configurations from that repository. Before use, verify the complete `milvus.yaml`, Compose configuration, environment variables, override files, data volumes, and running user permissions, as well as the actual service endpoints and port mappings. Do not assume that the complete deployment configuration is in place based solely on the basic Compose files.

In a terminal that already has the supporting build environment, set the working directory and obtain the source code.

```bash
export QS_ROOT=/opt/milvus-urma
export MILVUS_HOME="$QS_ROOT/milvus"
export ALGO_REPO="$QS_ROOT/gd-hnsw"
mkdir -p "$QS_ROOT/patches"

git clone --branch v3.0.0 --single-branch \
  https://github.com/milvus-io/milvus.git "$MILVUS_HOME"
git clone --branch master --single-branch \
  https://gitcode.com/boostkit/gd-hnsw.git "$ALGO_REPO"
test -f "$ALGO_REPO/gd_hnsw_urma/CMakeLists.txt"
```

Download the raw patch file from the patch page provided in the preceding table and save it as `$QS_ROOT/patches/0001-milvus-add-urma-global-hnsw-search.patch`. Do not save the web page HTML as the patch.

1. Go to the Milvus source code directory and check whether the patch can be applied. Proceed to the next step only if the check succeeds.

   ```bash
   cd "$MILVUS_HOME"
   git apply --check "$QS_ROOT/patches/0001-milvus-add-urma-global-hnsw-search.patch" && \
     printf 'PATCH_CHECK_OK\n'
   ```

   By default, `git apply --check` outputs nothing when it succeeds. The preceding command outputs the following marker after the check succeeds.

   ```output
   PATCH_CHECK_OK
   ```

2. After confirming that `PATCH_CHECK_OK` is displayed, apply the patch and record the versions.

   ```bash
   git apply "$QS_ROOT/patches/0001-milvus-add-urma-global-hnsw-search.patch" || exit 1
   git rev-parse HEAD
   git -C "$ALGO_REPO" rev-parse HEAD
   sha256sum "$QS_ROOT/patches/0001-milvus-add-urma-global-hnsw-search.patch"
   ```

Keep the commits of both repositories and the patch checksum for tracing the running version. For handling patch check failures, see [Milvus URMA Patch Check Failure](./FAQ.md#milvus-urma-patch-check-failure) in the *FAQs and Troubleshooting Cases*.

##### Placing the Algorithm Source Code and Building Together

The patched project uses `internal/core/thirdparty/ub_hnsw` as the algorithm source code directory. This directory should directly contain the algorithm's `CMakeLists.txt`, `include/`, and `src/`, avoiding an extra nested `gd_hnsw_urma` layer.

For a new working directory where the algorithm source code has not been placed yet, run the following commands.

```bash
export ALGO_TARGET="$MILVUS_HOME/internal/core/thirdparty/ub_hnsw"
mkdir -p "$ALGO_TARGET"
cp -a "$ALGO_REPO/gd_hnsw_urma/." "$ALGO_TARGET/"
test -f "$ALGO_TARGET/CMakeLists.txt"
test -d "$ALGO_TARGET/include"
test -d "$ALGO_TARGET/src"

cd "$MILVUS_HOME"
ENABLE_URMA=ON make
```

If the patch or the supporting project has already placed the algorithm code, first verify that the directory matches the selected algorithm version, and then build. For building the algorithm library independently, see [Installation Guide](./installation_guide.md#compiling-gd_hnsw). The subsequent steps of this procedure run the Milvus built together with the algorithm.

Check the build artifacts.

```bash
test -x "$MILVUS_HOME/bin/milvus"
test -f "$MILVUS_HOME/internal/core/output/lib/libmilvus_core.so"
test -f "$MILVUS_HOME/internal/core/output/lib/libjemalloc.so"
LD_LIBRARY_PATH="$MILVUS_HOME/internal/core/output/lib:${LD_LIBRARY_PATH:-}" \
  ldd "$MILVUS_HOME/internal/core/output/lib/libmilvus_core.so"
```

**Pass criteria**: The build succeeds, the program and dynamic libraries exist, and the dynamic link dependencies contain no `not found`. If the Milvus build environment, headers, or other database build dependencies are missing, see the build environment and dependency instructions in [database documentation](https://gitcode.com/boostkit/milvus/tree/master). For URMA components and the dependencies for compiling the algorithm independently, see [Installing UB Components and Drivers](./installation_guide.md#installing-ub-components-and-drivers) and [Compiling gd_hnsw](./installation_guide.md#compiling-gd_hnsw) in the *Installation Guide* respectively.

##### Checking URMA Devices and Links

First install the supporting drivers and UMDK/URMA components as described in [Installation Guide](./installation_guide.md#installing-ub-components-and-drivers). On each node running a QueryNode, perform the following checks as the user who will start Milvus later. In this example, the 8 worker QueryNodes are deployed on the same server, so performing the checks on that server is sufficient. For cross-server deployment, perform the checks on each server.

1. Check whether the tools are available and enumerate the devices.

   ```bash
   command -v urma_admin || exit 1
   command -v urma_perftest || exit 1
   urma_admin show
   ```

   **Pass criteria**: The commands return normally and the URMA devices planned for use are listed. If the tools are not found, install the supporting tools. If no devices are listed, first check the driver installation, device configuration, and access permissions of the current user.

2. View the complete attributes of the target device, and check the port status, valid EIDs, and transport mode. Set `URMA_DEVICE` to the actual device name output in the previous step. The following uses `bonding_dev_0` as an example.

   ```bash
   export URMA_DEVICE=bonding_dev_0
   urma_admin show --dev "$URMA_DEVICE" --whole
   ```

   **Pass criteria**: The target device exists, the port in use is active, the EID index planned for use corresponds to a valid EID, and the device supports RM (Reliable Message) mode. Fill the device name and EID index into `queryNode.urma.device` and `queryNode.urma.eidIdx` in the subsequent sections. Do not assume that the index is 0 just because devices have the same name. If `trans_mode` is output as a bitmap, the lowest bit being 1 indicates RM support. For example, both `0x1` and `0x7` include the RM capability. For command and field descriptions, see [openEuler URMA User Guide](https://docs.openeuler.org/zh/docs/24.03_LTS_SP3/unifiedbus/unifiedbus/urma/URMA%20User%20Guide.ch.html).

3. For cross-server deployment, perform the URMA send/receive test on both ends.

   1. First run the following commands in the server terminal. Set `URMA_DEVICE` and `URMA_EID_IDX` to the actual device name and valid EID index on the server. The following uses `bonding_dev_0` and `0` as an example.

      ```bash
      export URMA_DEVICE=bonding_dev_0
      export URMA_EID_IDX=0
      urma_perftest send_lat -d "$URMA_DEVICE" --eid_idx "$URMA_EID_IDX" \
        -p 0 -n 1000 -I 64 --ctp
      ```

   2. Then run the following commands in the client terminal. Set the device name and EID index to the actual local values on the client, and set `SERVER_URMA_IP` to the actual URMA communication IP of the server.

      ```bash
      export URMA_DEVICE=bonding_dev_0
      export URMA_EID_IDX=0
      SERVER_URMA_IP="Replace with the server URMA communication IP"
      urma_perftest send_lat -d "$URMA_DEVICE" --eid_idx "$URMA_EID_IDX" \
        -p 0 -n 1000 -I 64 --ctp -S "$SERVER_URMA_IP"
      ```

   Here, `-p 0` specifies the RM mode, `-I 64` specifies the inline size, and the EID index is specified separately by `--eid_idx`.

   **Pass criteria**: Both ends complete 1000 send/receive tests, output latency results normally, and exit successfully, with no device opening, link setup, or timeout errors. Cover the links between nodes according to the actual communication relationships. If the test fails, fix device, link, or permission issues before starting Milvus. This section only verifies basic communication. Whether the algorithm is successfully integrated still depends on completing the subsequent sections.

##### Verifying the Database Connection and Algorithm Configuration

Place the complete database configuration in `$MILVUS_HOME/configs/milvus.yaml`. For the database service addresses, credentials, data volumes, and other database parameters, see the deployment configuration instructions in [database documentation](https://gitcode.com/boostkit/milvus/tree/master). This document lists only the connection information and algorithm fields directly related to subsequent operations.

The access ports used by the verified configuration are as follows. Replace the addresses with the actual accessible middleware addresses in this environment.

**Table 3** Access ports of the database and middleware

| Field | Access Port |
| ---- | ------------ |
| `etcd.endpoints` | 31114 |
| `minio.address`, `minio.port` | 9008 |
| `pulsar.address`, `pulsar.port` | 6659 |
| `proxy.port` | 16745; the subsequent `MILVUS_URI` is consistent with this port. |

These are ports used by Milvus to access the services and are not necessarily the container internal ports. Check the host port mappings in the complete Compose configuration or the actual endpoints of the existing services item by item, and make them consistent with `milvus.yaml`. For the port mapping and service endpoint configuration, see [database documentation](https://gitcode.com/boostkit/milvus/tree/master). Keep the actual values of the credentials, authentication, and database storage configurations in the supporting files.

At minimum, check the following algorithm fields. The following is an excerpt from the complete `milvus.yaml`. Apply it into the corresponding locations instead of replacing the entire configuration file.

```yaml
queryNode:
  urma:
    enabled: true
    device: "bonding_dev_0"
    eidIdx: 0
    transportMode: rm
    globalIndex:
      enabled: true
      builder: faiss
  ub:
    enabled: true
    queryTimeoutMs: 120000
    operationTimeoutMs: 120000
    runtimeOptions: "--distance-policy pushdown --use-dot-norm --layer0-sort local-only --request-ring-depth 32 --profile"
```

`bonding_dev_0` is the device name in the supporting configuration. Replace it with the actual device. The EID index must also correspond to the actual device. The two timeout fields are in milliseconds. Keep the other resource parameters already verified in this version, and restart the related processes after modification for the changes to take effect.

The subsequent QueryNode startup commands override some YAML fields: the Distance/RPC thread counts in the configuration file are 15/7, while this procedure uses 14/5 at runtime; `cpuLayout` is overridden from `contiguous` to `llc-spread`, and the CPU source is overridden from `cgroup` to an explicit CPU list. `expandBatch=42` and `maxActiveQueries=32` are also set by the startup environment. `--profile` in the runtime options is used for timing information output. Whether the functions succeed is still determined by the four verification modules and the service logs.

#### Preparing Database Middleware

See the deployment configuration instructions in [database documentation](https://gitcode.com/boostkit/milvus/tree/master) to prepare the complete Compose deployment configuration, environment variables, and required override files, and complete the data volume and running user permission configuration. The following assumes that these files are placed in the Milvus project root directory. If the actual directory differs, modify `COMPOSE_DIR`.

```bash
export COMPOSE_DIR="$MILVUS_HOME"
cd "$COMPOSE_DIR"
docker compose config --services
docker compose up -d etcd minio pulsar
docker compose ps etcd minio pulsar
docker compose logs --tail=80 etcd minio pulsar
```

**Pass criteria**: The three middleware components run normally, and the actual service endpoints are consistent with the preceding table and `milvus.yaml`. If the operating environment already provides ready middleware, verify the connections and continue.

The basic Compose files provided with this example also contain the build container definitions and do not directly list the host port mappings of etcd, MinIO, or Pulsar. Before startup, obtain the complete deployment configuration and confirm that the port mappings, environment variables, override files, data volumes, and running user permissions are all configured. For details, see [database documentation](https://gitcode.com/boostkit/milvus/tree/master). This document continues to use the prepared database environment and does not cover the internal configuration of the database components.

#### Configuring the Milvus Process Environment

Run the subsequent startup commands in the same Bash terminal in sequence. Paths use the current working directory, and logs and PIDs are stored separately.

```bash
export MILVUS_BIN="$MILVUS_HOME/bin/milvus"
export MILVUS_YAML="$MILVUS_HOME/configs/milvus.yaml"
export INDEX_DIR="$QS_ROOT/index/gist"
export LOG_DIR="$MILVUS_HOME/logs"
export PID_DIR="$MILVUS_HOME/run"
mkdir -p "$INDEX_DIR" "$LOG_DIR" "$PID_DIR"

export LD_LIBRARY_PATH="$MILVUS_HOME/internal/core/output/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$MILVUS_HOME/internal/core/output/lib/libjemalloc.so"
export MALLOC_CONF=background_thread:true
export GODEBUG=madvdontneed=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ftp_proxy PROXY_IP
export no_proxy=127.0.0.1,localhost

cd "$MILVUS_HOME"
ps -eo pid,args | grep -F "$MILVUS_BIN run" | grep -v grep || true
ss -lntp | grep -E ':(16745|183[0-9]|184[01])\b' || true
```

`INDEX_DIR` follows the local index directory parameter in the supporting startup environment. The directory name does not indicate the actual number of shards. In this example, the global graph is built by the subsequent `create_index`, and the target number of shards is explicitly set to 8. Use the global index configuration matching the patch, and avoid accidentally using offline indexes left over from other tests.

##### Planning QueryNode CPUs and NUMA

The startup parameters use 8 QueryNodes, with 48 logical CPUs allocated per process. The following is the allocation used by the verified startup commands. Check the actual topology before execution.

```bash
lscpu
numactl --hardware
```

**Table 4** Example CPU and NUMA allocation of QueryNodes

| QueryNode ID | Service Port | Example CPU Range | Example NUMA Node |
| ------------- | -------- | ----------- | ------------ |
| 0 | 1832 | 0-47 | 0 |
| 1 | 1833 | 48-95 | 0 |
| 2 | 1834 | 96-143 | 1 |
| 3 | 1835 | 144-191 | 1 |
| 4 | 1836 | 192-239 | 2 |
| 5 | 1837 | 240-287 | 2 |
| 6 | 1838 | 288-335 | 3 |
| 7 | 1839 | 336-383 | 3 |

The CPU IDs in the table must exist, be within the range allowed for the process, and correspond to the selected NUMA nodes. For other CPU topologies, modify the arrays below. This 48-core allocation is an example configuration and must not be regarded as the fixed resource requirement of the algorithm in all scenarios.

```bash
QN_CPU_RANGES=(0-47 48-95 96-143 144-191 192-239 240-287 288-335 336-383)
QN_NUMA_NODES=(0 0 1 1 2 2 3 3)
```

#### Starting the Cluster in Order

The following order follows the process startup method verified in this run. Processes started earlier may retry connections while waiting for the coordination service. Therefore, check the processes and logs at each step, and verify service availability uniformly after all components have started. The waiting time is used to reproduce the startup pacing and must not be used alone as a health criterion.

1. Start the streamingnode.

   ```bash
   cd "$MILVUS_HOME"
   METRICS_PORT=1830 nohup "$MILVUS_BIN" run streamingnode --run-with-subprocess \
     > "$LOG_DIR/streamingnode.log" 2>&1 &
   echo "$!" > "$PID_DIR/streamingnode.pid"
   sleep 15
   kill -0 "$(cat "$PID_DIR/streamingnode.pid")"
   tail -n 30 "$LOG_DIR/streamingnode.log"
   ```

2. Start the datanode.

   ```bash
   METRICS_PORT=1831 nohup "$MILVUS_BIN" run datanode --run-with-subprocess \
     > "$LOG_DIR/datanode.log" 2>&1 &
   echo "$!" > "$PID_DIR/datanode.pid"
   sleep 10
   kill -0 "$(cat "$PID_DIR/datanode.pid")"
   tail -n 30 "$LOG_DIR/datanode.log"
   ```

3. Start the 8 worker QueryNodes.

   Each process uses an independent service port and CPU set. Keep the algorithm parameters in the verified commands: `expandBatch=42`, `maxActiveQueries=32`, and Search/Distance/READ/RPC worker threads of 10/14/2/5 respectively.

   ```bash
   for n in 0 1 2 3 4 5 6 7; do
       port=$((1832 + n))
       cpu_range="${QN_CPU_RANGES[$n]}"
       numa_node="${QN_NUMA_NODES[$n]}"
       nohup numactl --physcpubind="$cpu_range" --membind="$numa_node" \
         env MILVUS_CONF_querynodeport="$port" \
         MILVUS_CONF_querynodeUbSeedDir="$INDEX_DIR" \
         MILVUS_CONF_querynodeUbExpandBatch=42 \
         MILVUS_CONF_querynodeUbMaxActiveQueries=32 \
         MILVUS_CONF_querynodeUbThreadsSearch=10 \
         MILVUS_CONF_querynodeUbThreadsDistance=14 \
         MILVUS_CONF_querynodeUbThreadsReadProgress=2 \
         MILVUS_CONF_querynodeUbThreadsRpcProgress=5 \
         MILVUS_CONF_querynodeUbCpuBindMode=auto \
         MILVUS_CONF_querynodeUbCpuLayout=llc-spread \
         MILVUS_CONF_querynodeUbAllowedCpusSource=yaml \
         MILVUS_CONF_querynodeUbAllowedCpus="$cpu_range" \
         METRICS_PORT="$port" \
         "$MILVUS_BIN" run querynode --run-with-subprocess \
         > "$LOG_DIR/querynode_$port.log" 2>&1 &
       echo "$!" > "$PID_DIR/querynode_$port.pid"
       sleep 2
       kill -0 "$(cat "$PID_DIR/querynode_$port.pid")" || exit 1
   done
   sleep 20
   ```

   Ports are used to distinguish processes and must not be directly used as global graph shard IDs. The actual shard assignment is determined by the loading and allocation logic of the access layer in this version. In the subsequent Load and algorithm logs, verify the mapping between the 8 global shards and the participating processes.

4. Start the mixcoord.

   ```bash
   METRICS_PORT=1840 nohup "$MILVUS_BIN" run mixcoord --run-with-subprocess \
     > "$LOG_DIR/mixcoord.log" 2>&1 &
   echo "$!" > "$PID_DIR/mixcoord.pid"
   sleep 20
   kill -0 "$(cat "$PID_DIR/mixcoord.pid")"
   tail -n 30 "$LOG_DIR/mixcoord.log"
   ```

5. Start the proxy.

   ```bash
   METRICS_PORT=1841 nohup "$MILVUS_BIN" run proxy --run-with-subprocess \
     > "$LOG_DIR/proxy.log" 2>&1 &
   echo "$!" > "$PID_DIR/proxy.pid"
   sleep 30
   kill -0 "$(cat "$PID_DIR/proxy.pid")"
   tail -n 30 "$LOG_DIR/proxy.log"
   ```

6. Check the processes and logs.

   ```bash
   for pid_file in "$PID_DIR"/*.pid; do
       pid=$(cat "$pid_file")
       kill -0 "$pid" || { printf 'Process exited: %s\n' "$pid_file"; exit 1; }
   done
   ps -eo pid,args | grep -F "$MILVUS_BIN run" | grep -v grep
   ss -lntp | grep -E ':(16745|183[0-9]|184[01])\b' || true
   tail -n 50 "$LOG_DIR/mixcoord.log" "$LOG_DIR/proxy.log"
   ```

   **Pass criteria**: The components started in this run and the 8 QueryNodes keep running, without persistent connection, device, or resource errors, and the proxy listening port is consistent with the configuration. Because subprocess startup is used, the number of `ps` lines does not equal the number of logical components; you also need to continue verifying the entire pipeline through client connections and the four functional modules.

#### Preparing GIST Data and Clients

This step prepares the client and GIST data. After completion, perform the four verification modules of data import, global index building, loading, and search in order.

##### Installing Python Dependencies

This example uses Milvus v3.0.0 and PyMilvus 3.0.1. PyMilvus is the Python SDK of Milvus. The client and server version numbers are not required to be exactly the same. The compatibility table in the official [Milvus v3.0.0 release notes](https://github.com/milvus-io/milvus/releases/tag/v3.0.0) lists the Python SDK version as 3.0.1, and the [PyMilvus v3.0.1 release notes](https://github.com/milvus-io/pymilvus/releases/tag/v3.0.1) also recommend it for Milvus 3.0. Therefore, the installation command below is fixed to `pymilvus==3.0.1`, consistent with the environment table. The SDK requires Python 3.9 or later. If the supporting patch version has other requirements, follow its instructions.

```bash
python3 -m venv "$QS_ROOT/.venv"
source "$QS_ROOT/.venv/bin/activate"
python -m pip install 'pymilvus==3.0.1' h5py numpy
python -c 'import pymilvus, h5py, numpy; print("pymilvus", pymilvus.__version__)'
```

##### Obtaining Data and Setting Common Parameters

This example directly reads GIST data in HDF5 format, which contains `train`, `test`, and `neighbors`, and does not need to be converted to the VectorDBBench format. For the data source and format, see [ANN-Benchmarks datasets](https://github.com/erikbern/ann-benchmarks#data-sets).

```bash
export MILVUS_HDF5="$QS_ROOT/datasets/gist-960-euclidean.hdf5"
mkdir -p "$(dirname "$MILVUS_HDF5")"
# If the same data file already exists, skip the download and modify the preceding path
curl -fL https://ann-benchmarks.com/gist-960-euclidean.hdf5 -o "$MILVUS_HDF5"

export MILVUS_URI=http://127.0.0.1:16745
export MILVUS_COLLECTION="gist_smoke_$(date +%Y%m%d_%H%M%S)_$RANDOM"
export MILVUS_DIM=960
export MILVUS_TOPK=10
export MILVUS_NQ=1
export MILVUS_EF=200
export MILVUS_M=64
export MILVUS_EFC=40
export MILVUS_SHARDS=8
export MILVUS_GLOBAL_SHARDS=8
export MILVUS_INSERT_BATCH=10000
export MILVUS_RPC_TIMEOUT=600
export MILVUS_TIMEOUT=86400
printf 'Current collection: %s\n' "$MILVUS_COLLECTION"
```

`MILVUS_URI` uses the actual address and port of the current proxy. This connection example uses an isolated functional test environment without authentication enabled. For the authentication configuration matching this patch, see [database documentation](https://gitcode.com/boostkit/milvus/tree/master). For how to enable authentication and configure connection credentials, see [Authenticate User Access](https://milvus.io/docs/authenticate.md#Authenticate-User-Access) in the official Milvus documentation. After authentication is enabled, `connections.connect` in each of the following modules must be configured with the actual credentials. For connection examples, see the descriptions of the `token`, `user`, and `password` parameters in the official [connect()](https://milvus.io/api-reference/pymilvus/v3.0.x/ORM/Connections/connect.md#connect) instructions.

The following four modules are executed sequentially in the same terminal with an activated virtual environment, always using the same `MILVUS_COLLECTION`. When switching terminals, set the same value again; do not regenerate the collection name between steps. Each module connects to Milvus separately to facilitate locating the failed stage.

#### Module 1: Creating a Collection and Importing GIST

This module imports all 1 million training vectors and uses the training row numbers as primary keys, ensuring that they can be mapped to the HDF5 ground truth IDs later. Each batch contains 10,000 records, about 36.6 MiB of raw float32 vector data per batch. The RPC message and serialization overhead still need to be considered.

```bash
python - <<'PY'
import os
import h5py
import numpy as np
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

uri = os.environ["MILVUS_URI"]
name = os.environ["MILVUS_COLLECTION"]
rpc_timeout = float(os.environ["MILVUS_RPC_TIMEOUT"])
stage_timeout = float(os.environ["MILVUS_TIMEOUT"])
dim = int(os.environ["MILVUS_DIM"])
batch_size = int(os.environ["MILVUS_INSERT_BATCH"])
assert batch_size > 0
connections.connect(uri=uri, timeout=rpc_timeout)
if utility.has_collection(name):
    raise RuntimeError(f"Collection {name} already exists. Confirm its status and do not import it repeatedly")

with h5py.File(os.environ["MILVUS_HDF5"], "r") as h5:
    for key in ("train", "test", "neighbors"):
        assert key in h5, f"{key} is missing in the HDF5 file"
    rows, actual_dim = h5["train"].shape
    assert rows == 1_000_000 and actual_dim == dim == 960
    schema = CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ], description="GIST global HNSW functional verification")
    col = Collection(name=name, schema=schema, consistency_level="Strong",
                     shards_num=int(os.environ["MILVUS_SHARDS"]), timeout=rpc_timeout)
    for begin in range(0, rows, batch_size):
        end = min(begin + batch_size, rows)
        vectors = np.asarray(h5["train"][begin:end], dtype=np.float32)
        ids = np.arange(begin, end, dtype=np.int64)
        result = col.insert([ids.tolist(), vectors.tolist()], timeout=stage_timeout)
        assert result.insert_count == end - begin
        if end % 100000 == 0 or end == rows:
            print(f"inserted {end}/{rows}", flush=True)
    col.flush(timeout=stage_timeout)
    assert col.num_entities == rows, f"Row count mismatch: {col.num_entities}"
    print("IMPORT_OK", name, "rows=", col.num_entities)
connections.disconnect("default")
PY
```

**Pass criteria**: The final output is `IMPORT_OK` and the number of rows is 1,000,000. On failure, first check the connection, message size, storage, and write status. Do not repeat the import, which may confuse the data state.

#### Module 2: Building the 8-Shard Global HNSW Index

Set `index_type` to `HNSW` and pass `global_index_shard_count` in the index parameters; the matching Milvus access layer then creates the global graph. The number of collection write shards and the number of global graph shards are different parameters. In this example, both are set to 8, and the number of processes participating in the global graph should also match 8.

```bash
python - <<'PY'
import os
from pymilvus import Collection, connections, utility

name = os.environ["MILVUS_COLLECTION"]
rpc_timeout = float(os.environ["MILVUS_RPC_TIMEOUT"])
stage_timeout = float(os.environ["MILVUS_TIMEOUT"])
connections.connect(uri=os.environ["MILVUS_URI"], timeout=rpc_timeout)
col = Collection(name)
assert col.num_entities == 1_000_000
col.create_index(
    field_name="vector", index_name="idx_vector",
    index_params={
        "index_type": "HNSW",
        "metric_type": "L2",
        "params": {
            "M": int(os.environ["MILVUS_M"]),
            "efConstruction": int(os.environ["MILVUS_EFC"]),
            "global_index_shard_count": str(int(os.environ["MILVUS_GLOBAL_SHARDS"])),
        },
    },
    timeout=stage_timeout,
)
utility.wait_for_index_building_complete(name, index_name="idx_vector", timeout=stage_timeout)
progress = utility.index_building_progress(name, index_name="idx_vector", timeout=rpc_timeout)
print("index progress:", progress)
assert int(progress.get("indexed_rows", -1)) >= 1_000_000
print("INDEX_OK")
connections.disconnect("default")
PY
```

**Pass criteria**: Wait for index building to complete. The number of indexed rows covers 1 million records, and `INDEX_OK` is output. When building times out, check the datanode and related build logs. Do not regard a successfully submitted index request as completion of building.

#### Module 3: Loading the Collection

Load the index built just now, wait for the data to be ready, and print the replica and QueryNode information for verification.

```bash
python - <<'PY'
import os
from pymilvus import Collection, connections, utility

name = os.environ["MILVUS_COLLECTION"]
rpc_timeout = float(os.environ["MILVUS_RPC_TIMEOUT"])
stage_timeout = float(os.environ["MILVUS_TIMEOUT"])
connections.connect(uri=os.environ["MILVUS_URI"], timeout=rpc_timeout)
col = Collection(name)
col.load(replica_number=1, timeout=stage_timeout)
utility.wait_for_loading_complete(name, timeout=stage_timeout)
print("loading progress:", utility.loading_progress(name, timeout=rpc_timeout))
print("load state:", utility.load_state(name))
try:
    replicas = col.get_replicas()
    groups = getattr(replicas, "groups", [replicas]) if not isinstance(replicas, (list, tuple)) else replicas
    for group in groups:
        node_ids = getattr(group, "node_ids", getattr(group, "group_nodes", []))
        print("replica group nodes:", sorted(int(x) for x in node_ids))
except Exception as exc:
    print("replica information unavailable:", exc)
print("LOAD_OK")
connections.disconnect("default")
PY
```

**Pass criteria**: The loading wait completes with progress at 100%, the collection is loaded, and `LOAD_OK` is output. Check the QueryNode logs to verify the actual assignment of the 8 global graph shards and resource publishing. Client-side replica information can only assist the check and cannot alone prove that the algorithm pipeline is enabled.

#### Module 4: Searching and Calculating the Sample Recall

Read the first `MILVUS_NQ` query vectors and the corresponding ground truth from the HDF5 file, and perform raw vector search with `ef=200` and a top-K of 10. By default, only one query is executed as a functional smoke test, and QPS is not collected.

```bash
python - <<'PY'
import os
import h5py
import numpy as np
from pymilvus import Collection, connections

name = os.environ["MILVUS_COLLECTION"]
topk = int(os.environ["MILVUS_TOPK"])
nq = int(os.environ["MILVUS_NQ"])
ef = int(os.environ["MILVUS_EF"])
rpc_timeout = float(os.environ["MILVUS_RPC_TIMEOUT"])
assert 1 <= nq <= 100
assert 0 < topk <= ef
with h5py.File(os.environ["MILVUS_HDF5"], "r") as h5:
    rows = h5["train"].shape[0]
    assert topk <= h5["neighbors"].shape[1]
    queries = min(nq, h5["test"].shape[0])
    assert queries > 0
    vectors = np.asarray(h5["test"][:queries], dtype=np.float32)
    ground_truth = np.asarray(h5["neighbors"][:queries, :topk], dtype=np.int64)

connections.connect(uri=os.environ["MILVUS_URI"], timeout=rpc_timeout)
col = Collection(name)
results = col.search(
    data=vectors.tolist(), anns_field="vector",
    param={"metric_type": "L2", "params": {"ef": ef}},
    limit=topk, consistency_level="Strong", timeout=rpc_timeout,
)
assert len(results) == queries
matches = 0
for i, hits in enumerate(results):
    ids = [int(hit.id) for hit in hits]
    distances = [float(hit.distance) for hit in hits]
    assert len(ids) == topk and len(set(ids)) == topk
    assert all(0 <= value < rows for value in ids)
    assert np.isfinite(distances).all()
    truth = set(int(value) for value in ground_truth[i])
    assert len(truth) == topk and all(0 <= value < rows for value in truth)
    count = len(set(ids) & truth)
    matches += count
    print(f"query={i} recall@{topk}={count / topk:.4f}")
    print("ids:", ids)
    print("distances:", distances)
recall = matches / (queries * topk)
print(f"SEARCH_COMPLETED recall@{topk}={recall:.4f} nq={queries}")
connections.disconnect("default")
PY
```

**Pass criteria**: Each query returns 10 valid and unique IDs with finite distances, outputs `SEARCH_COMPLETED` and the sample Recall@10, and has no search exceptions. The sample recall is used to check the current queries. Do not use the result of a single query to represent the recall of the entire dataset, and do not claim that the quality meets the requirement based on an arbitrary low threshold.

#### Verifying That the Algorithm Takes Effect

After the four functional modules are completed, check the service logs corresponding to this collection.

```bash
for port in 1832 1833 1834 1835 1836 1837 1838 1839; do
    printf '\n=== querynode %s ===\n' "$port"
    grep -Ei 'URMA|global.*shard|UB effective|UB worker path search done|mailbox|UbEnableDistributedSearch' \
      "$LOG_DIR/querynode_$port.log" | tail -50
done
```

Check the actually running version and configuration, the assignment of the 8 global shards to the participating processes, the URMA resource publishing and peer import, and the algorithm completion records of the current queries. Merely returning top-K results or the appearance of `URMA` in logs cannot replace pipeline verification. The log names are subject to the deployed version.

After this procedure is complete, retain the collection, index, and logs for review. When repeating the test, do not automatically delete all collections with the same name prefix. First confirm the status of the old collections and graphs, release or reset them according to the supporting database procedure, and then start a new round.

#### FAQs

**Table 5** FAQs and check directions for integrating Milvus

| Symptom | Check Direction |
| ---- | -------- |
| The patch cannot be applied or the joint build fails | Whether the Milvus version, patch, algorithm directory, and interfaces match, and whether all build dependencies are installed |
| Pulsar fails to start | Actual Compose data volumes, runtime UID/GID, and directory permissions; check container logs |
| The Milvus process exits immediately after startup | Dynamic libraries, configuration files, ports, and URMA devices; check the corresponding component logs |
| numactl or CPU binding fails | Whether the CPU IDs exist and are allowed to be used, and whether the CPU range matches the NUMA node |
| The client cannot connect | Actual proxy listening port, address, proxy settings, and authentication configuration |
| Import or index building times out | Write batch size, middleware status, storage, build logs, and the progress of the current phase |
| Load or search waits or reports that resources are not ready | 8 worker QueryNodes, actual number of global shards, URMA links, and the graph resource publishing status |
| Abnormal recall | Whether all data is imported, whether the primary keys are consistent with the training row numbers, whether the queries and ground truth come from the same HDF5 file, and whether the actual algorithm and `ef` take effect |

For FAQs and troubleshooting methods during the integration of Milvus, see [Troubleshooting Run-Through Path Verification Failures](./FAQ.md#troubleshooting-run-through-path-verification-failures) in the *FAQs and Troubleshooting Cases*. For more algorithm interface semantics, see [calling conventions](./api_reference.md#overview), [Configuration Interfaces](./api_reference.md#configuration-interfaces), and [Enabling and Search Interfaces](./api_reference.md#enabling-and-search-interfaces) in the *API Reference*.

## Integrating the C ABI

C ABI refers to an application binary interface that follows the C language calling convention. gd_hnsw provides C-compatible interfaces through the public header file `ub_c_api.h` for hosts such as Milvus to call the algorithm library and complete runtime configuration, shard loading, resource exchange, and search.

In this example, the Milvus access layer completes the algorithm library calls, so manual C interface calls are not required during deployment and testing. When developing a host by yourself, integrate according to the following lifecycle. For the parameters and prerequisites of each interface, see [Configuration Interfaces](./api_reference.md#configuration-interfaces), [Loading Interfaces](./api_reference.md#loading-interfaces), [Resource Publishing and Import Interfaces](./api_reference.md#resource-publishing-and-import-interfaces), [Enabling and Search Interfaces](./api_reference.md#enabling-and-search-interfaces), and [Release Interfaces](./api_reference.md#release-interfaces) in the *API Reference*. For calling conventions and error handling, see [Overview](./api_reference.md#overview), [Status Codes](./api_reference.md#status-codes), and [UbLastError](./api_reference.md#ublasterror).

1. Inject the URMA context held by the host through `UbSetUrmaContext`.
2. Configure the runtime through `UbConfigure`, and call `UbEstimateRuntimeMemory` to check the configuration and estimate memory usage.
3. Load the shard of this process through `UbLoadShardFromDir`, and set the local shard identity through `UbSetLocalShard`.
4. Bind the global graph identity through `UbBindGlobalGraphIdentity`.
5. Create the distance request, response, and notification mailbox through `UbEnsureRpcMailbox`.
6. Obtain the graph and vector snapshots through `UbGetGraphPublishSnapshot`, and have the host publish the five types of registered memory resources of this shard.
7. The host discovers peer records and activates links, and imports peer resource handles through `UbImportPeerHandles`.
8. After the resources are ready, call `UbEnableDistributedSearch` to enable distributed search.
9. Call `UbSearch` or `UbSearchWithTimeout` to initiate queries.
10. Stop the runtime through `UbStopDistributedSearch`, and release the state through `UbShutdown`.

## Abbreviations

| Abbreviation | Full Spelling |
| ------ | -------- |
| ABI | Application Binary Interface |
| HNSW | Hierarchical Navigable Small World |
| NUMA | Non-Uniform Memory Access |
| QN | QueryNode |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
| -------- | -------- | -------- |
| 01 | 2026-12-30 | This is the first official release. |
