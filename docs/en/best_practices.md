# Best Practices

<!-- md-trans-meta sourceCommit=ec1e8ca5dd3eea133e664ca2e073ec69d6f4555f translatedAt=2026-12-01T03:46:57.406Z pushedAt=2026-12-02T11:46:57.406Z -->

This document provides a practical case of integrating gd_hnsw with Milvus, aiming to help users call the gd_hnsw algorithm in specific scenarios.

## Constraints

- This example follows the GIST data, 8 worker QueryNodes, and 8 global graph shards used in the *Quick Start*.
- For database compilation, middleware deployment, and complete configuration, see [Milvus documentation](https://gitcode.com/boostkit/milvus/tree/master). Fill in the paths, addresses, and CPU allocation with the actual values in your environment.
- First run through the procedure with the quick start parameters, and then modify one parameter at a time, so that you can identify which modification affects the result.

## Integrating Milvus

### Environment Deployment

See [Environment Deployment](./quick_start.md#environment-deployment) in the *Quick Start*. The middleware is run by Docker Compose, and the Milvus components are started directly as processes.

Operate in the same Bash terminal, and keep the Python virtual environment and environment variables used in the *Quick Start*. When switching terminals, first restore the original directory, service address, data path, and collection name. Set `MILVUS_COLLECTION` to the name of the collection that has been created; when reusing the original index, do not regenerate the collection name.

### Prerequisites

Before adjusting parameters, confirm the following items.

- The four modules in the quick start (import, index construction, loading, and search) have been completed, and the collection contains 1 million GIST records.
- The 8 worker QueryNodes run normally, and the URMA devices and links are available.
- Check the logs as described in [Verifying That the Algorithm Takes Effect](./quick_start.md#verifying-that-the-algorithm-takes-effect) to confirm that the current queries actually use gd_hnsw.
- Record the current collection name and parameters. The same data will be used later to compare the results before and after modification.

### Procedure

First distinguish the following three types of parameters, and then decide which steps to perform after modification.

| Parameter | Where to Modify | What to Do After Modification |
| ---- | ---------- | ------------ |
| Graph construction parameters, such as `M` and `efConstruction` | The `create_index` parameters when creating the index | Build the graph again, and then load and search |
| Startup parameters, such as the number of threads, CPU allocation, and `expandBatch` | `milvus.yaml` or the QueryNode startup command | Restart the related processes, and then load and search |
| Query parameters, such as `ef` | The parameters each time `search` is called | Search again directly |

#### Setting Graph Construction Parameters

Graph construction parameters determine how the index is built and are used only when the index is created. Use the quick start settings first.

| Parameter | Initial Value | Description |
| ---- | ------ | ---- |
| `M` | 64 | Controls the number of connections of each node in the graph |
| `efConstruction` | 40 | Controls the candidate search range during graph construction |
| `global_index_shard_count` | 8 | Divides the global graph into 8 shards, corresponding to the 8 worker QueryNodes participating in the search in this example |

The quick start passes the parameters to `create_index` through the following environment variables.

```bash
export MILVUS_M=64
export MILVUS_EFC=40
export MILVUS_GLOBAL_SHARDS=8
```

For the exact call location, see [Module 2: Building the 8-Shard Global HNSW Index](./quick_start.md#module-2-building-the-8-shard-global-hnsw-index). For example, to compare `efConstruction=40` with `80`, change `MILVUS_EFC` to `80` and rebuild the graph. The value `80` is only an example. Whether it suits the current data depends on the actual results.

Changing only environment variables does not change the index that has been built. When you need to use a new set of graph construction parameters, first release the old collection and restart the processes holding the old graph as described in [Restarting the Process and Reloading](#restarting-the-process-and-reloading), then use a new collection name and perform [Creating a Collection and Importing GIST](./quick_start.md#module-1-creating-a-collection-and-importing-gist) and [Building the 8-Shard Global HNSW Index](./quick_start.md#module-2-building-the-8-shard-global-hnsw-index) in the *Quick Start* in sequence. Then load and search again. Retain the original collection for later verification.

If you only adjust startup parameters or the query parameter `ef`, continue to use the original collection and index. Re-import or graph construction is not required.

#### Setting Process Startup Parameters

The following parameters are read when the QueryNodes start. Keep the initial values first, confirm that the procedure runs through, and then adjust them as needed.

| Parameter | Initial Value | Description |
| ---- | ------ | ---- |
| `expandBatch` | 42 | Controls the number of nodes expanded in each round |
| `maxActiveQueries` | 32 | Controls the maximum number of queries that the algorithm process can process concurrently |
| Search thread | 10 | Handles graph search |
| Distance thread | 14 | Handles distance computation tasks |
| READ Progress thread | 2 | Advances remote reads |
| RPC Progress thread | 5 | Advances request and response sending and receiving |
| CPU/NUMA allocation | Same as the allocation in the *Quick Start* | Fill in based on the available CPUs and NUMA nodes on the local machine |

In the *Quick Start*, these values are set by the commands in [Starting the Cluster in Order](./quick_start.md#starting-the-cluster-in-order). For example, to adjust the number of Distance threads, modify `MILVUS_CONF_querynodeUbThreadsDistance=14` in the startup command.

Variables with the same names in the startup command override the YAML configuration. If you modify only `milvus.yaml` while the startup command still contains the old values, the old values are used. Do not assume that a running process has been updated only because you ran `export` in another terminal.

For YAML fields such as the timeout values and `runtimeOptions`, see [Verifying the Database Connection and Algorithm Configuration](./quick_start.md#verifying-the-database-connection-and-algorithm-configuration). For the specific configuration and process maintenance operations, see [Milvus documentation](https://gitcode.com/boostkit/milvus/tree/master).

Change one item each time, for example only the number of Distance threads, and keep the other parameters unchanged. After the change, perform the next step.

#### Restarting the Process and Reloading

If graph construction parameters or startup parameters are changed, proceed as follows. If only the query parameter `ef` is changed, skip to [Adjusting ef and Searching Again](#adjusting-ef-and-searching-again).

1. Stop the current queries and release the loading state of the old collection. This step does not delete the collection, data, or index.

   ```bash
   python - <<'PY'
   import os
   from pymilvus import Collection, connections

   connections.connect(uri=os.environ["MILVUS_URI"], timeout=600)
   try:
       Collection(os.environ["MILVUS_COLLECTION"]).release(timeout=600)
       print("RELEASE_OK")
   finally:
       connections.disconnect("default")
   PY
   ```

2. Stop the Milvus processes that need to be restarted in this deployment normally as described in [Milvus documentation](https://gitcode.com/boostkit/milvus/tree/master). Confirm that the old processes have exited, and then start them with the modified configuration. For the startup order, see [Configuring the Milvus Process Environment](./quick_start.md#configuring-the-milvus-process-environment), [Planning QueryNode CPUs and NUMA](./quick_start.md#planning-querynode-cpus-and-numa), and [Starting the Cluster in Order](./quick_start.md#starting-the-cluster-in-order) in the *Quick Start*. In this example, all the 8 worker QueryNodes are started with the updated configuration, and the middleware remains the original deployment.

3. If graph construction parameters are changed, re-import and build the graph with a new collection as described in [Setting Graph Construction Parameters](#setting-graph-construction-parameters), and wait for `INDEX_OK`. If only startup parameters are changed, keep the original `MILVUS_COLLECTION` and skip re-import and graph construction.

4. Perform load again on the collection to be tested in this round, and wait for the loading to complete.

   ```bash
   python - <<'PY'
   import os
   from pymilvus import Collection, connections, utility

   name = os.environ["MILVUS_COLLECTION"]
   connections.connect(uri=os.environ["MILVUS_URI"], timeout=600)
   try:
       Collection(name).load(replica_number=1, timeout=86400)
       utility.wait_for_loading_complete(name, timeout=86400)
       print("loading progress:", utility.loading_progress(name))
       print("LOAD_OK")
   finally:
       connections.disconnect("default")
   PY
   ```

After the loading progress reaches 100% and `LOAD_OK` is displayed, perform search, and check whether the parameters and global graph resources in the QueryNode logs are correct.

#### Adjusting ef and Searching Again

`ef` is a parameter set for each query. It can be understood as "the candidate range to search for this query". When the index is unchanged, search again directly after modifying `ef`. Restarting, reloading, or rebuilding the graph is not required.

First use `ef=200` to check whether the queries work properly, and then try `128, 200, 400` for comparison. The following uses the same batch of 1000 queries, with top-K fixed to 10. Send one query at a time, and send the next query only after receiving the result; then collect the recall, average query time, and QPS.

```bash
export MILVUS_EF_LIST=200
export MILVUS_EVAL_NQ=1000
export MILVUS_TOPK=10
export MILVUS_RPC_TIMEOUT=600
```

Run the following search code.

```bash
python - <<'PY'
import os
import time
import h5py
import numpy as np
from pymilvus import Collection, connections

nq = int(os.environ["MILVUS_EVAL_NQ"])
topk = int(os.environ["MILVUS_TOPK"])
efs = [int(value) for value in os.environ["MILVUS_EF_LIST"].split(",")]
timeout = float(os.environ["MILVUS_RPC_TIMEOUT"])
assert nq > 0 and topk > 0 and efs and all(ef >= topk for ef in efs)
with h5py.File(os.environ["MILVUS_HDF5"], "r") as h5:
    assert h5["train"].shape == (1_000_000, 960)
    assert nq <= h5["test"].shape[0] and nq <= h5["neighbors"].shape[0]
    assert topk <= h5["neighbors"].shape[1]
    queries = np.asarray(h5["test"][:nq], dtype=np.float32)
    truth = [set(int(value) for value in row)
             for row in h5["neighbors"][:nq, :topk]]
assert all(len(row) == topk and all(0 <= value < 1_000_000 for value in row)
           for row in truth)

connections.connect(uri=os.environ["MILVUS_URI"], timeout=timeout)
try:
    col = Collection(os.environ["MILVUS_COLLECTION"])
    assert col.num_entities == 1_000_000
    for ef in efs:
        matches = 0
        query_seconds = 0.0
        begin = time.perf_counter()
        for i, query in enumerate(queries):
            query_begin = time.perf_counter()
            result = col.search(
                data=[query.tolist()], anns_field="vector",
                param={"metric_type": "L2", "params": {"ef": ef}},
                limit=topk, consistency_level="Strong", timeout=timeout,
            )
            query_seconds += time.perf_counter() - query_begin
            assert len(result) == 1 and len(result[0]) == topk
            ids = [int(hit.id) for hit in result[0]]
            assert len(set(ids)) == topk and all(0 <= value < 1_000_000 for value in ids)
            assert np.isfinite([float(hit.distance) for hit in result[0]]).all()
            matches += len(set(ids) & truth[i])
        elapsed = time.perf_counter() - begin
        print(f"ef={ef} queries={nq} Recall@{topk}={matches / (nq * topk):.4f} "
              f"avg_ms={query_seconds * 1000 / nq:.3f} QPS={nq / elapsed:.2f}", flush=True)
finally:
    connections.disconnect("default")
PY
```

After a single `ef` runs through, modify the following parameter and run the same search code to compare the three groups of results.

```bash
export MILVUS_EF_LIST=128,200,400
```

`MILVUS_EF_LIST` is only the list of `ef` values to be tested in sequence in this client example, not a startup parameter of the Milvus process. Each value must satisfy `ef ≥ top-K`. When comparing, keep the data, collection, number of queries, and other parameters unchanged.

### Test Results

#### Output

Each `ef` outputs one line of results. Focus on the following items.

- **Recall@10**: The recall, that is, the proportion of the returned results that hit the GIST ground-truth nearest neighbors. The closer to 1, the more complete the results of the current query.
- **avg_ms**: The average time of each query in milliseconds, measured from when the client sends the request to when the result is received, including communication and service processing time.
- **QPS**: The number of queries divided by the total time of this group of tests, including the client processing and result verification time. In this example, only one request is sent at a time, so the results are used to compare parameters under the same test method and do not represent the maximum concurrent throughput of the system.

First check whether there are errors and whether the number of records and the loading state are correct. Then check whether the recall meets the business requirements. Finally, compare the time and QPS.

To improve the recall, try increasing `ef` first. If the queries slow down or QPS drops, select an appropriate value based on the recall requirement. If increasing `ef` still does not meet the requirement, check the data, ground truth, and algorithm pipeline. After confirming that they are correct, consider adjusting `M` or `efConstruction` and rebuilding the graph. Parameter effectiveness is subject to actual test results.

#### Result Recording and Acceptance Checklist

This procedure checks whether Milvus can complete data import, graph construction, load, and search, whether queries actually enter gd_hnsw, and how the recall, elapsed time, and QPS change after parameter adjustment.

- **Functionality**: The collection contains 1 million records, index construction and loading are completed, the 8 worker QueryNodes and global graph resources are normal, search returns results, and the logs confirm that gd_hnsw is used.
- **Quality**: Use the same batch of queries and the corresponding ground truth to calculate **Recall@10** and check whether it meets business requirements.
- **Response**: Record the number of queries, `ef`, average time, and QPS, and compare the results before and after modification in the same way.
- **Stability**: After the parameters are preliminarily selected, run at least 3 rounds repeatedly, and observe whether there are errors, abnormal restarts, or obvious fluctuations.
- **Traceability**: Keep the collection name, graph construction parameters, startup parameters, `ef`, terminal results, and corresponding logs for review.

If there is a problem, first go back to the corresponding step in the *Quick Start* for checking. For troubleshooting methods, see [Troubleshooting Run-Through Path Verification Failures](./FAQ.md#troubleshooting-run-through-path-verification-failures) in the *FAQs and Troubleshooting Cases*.

## Abbreviations

| Abbreviation | Full Spelling |
| ------ | -------- |
| HNSW | Hierarchical Navigable Small World |
| NUMA | Non-Uniform Memory Access |
| QPS | Queries Per Second |
| RPC | Remote Procedure Call |
| URMA | Unified Remote Memory Access |

## Change History

| Version | Date | Description |
| -------- | -------- | -------- |
| 01 | 2026-12-30 | This is the first official release. |
