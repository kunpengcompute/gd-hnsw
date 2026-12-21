/*
 * gd-hnsw UT: runtime config guard branches.
 */
#include <array>
#include <string>

#include "hnsw_urma/runtime/config.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

namespace {
GlobalIndexMeta
MakeMeta(std::uint32_t shards = 2) {
    GlobalIndexMeta meta;
    meta.ntotal = 128;
    meta.dim = 4;
    meta.M = 4;
    meta.M0 = 8;
    meta.ef_search_default = 16;
    meta.num_shards = shards;
    return meta;
}

RuntimeConfig
MakeConfig() {
    RuntimeConfig c;
    c.topk = 3;
    c.expand_batch = 3;
    c.max_active_queries = 2;
    c.search_workers = {false, 1};
    c.distance_workers = {false, 1};
    c.read_progress_threads = {false, 1};
    c.rpc_progress_threads = {false, 1};
    c.cpu_bind = CpuBindMode::kNone;
    return c;
}

const std::array<std::uint32_t, 8> kCpus{0, 1, 2, 3, 4, 5, 6, 7};
}  // namespace

// 场景: world_size 为 0 / local_rank 越界 / 分片数不一致 / CPU 集为空
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsInconsistentWorldSizeAndCpuSet) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 0, kCpus, 0).ok());
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, kCpus, 2).ok());
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, MakeMeta(3), 2, kCpus, 0).ok());
    const std::span<const std::uint32_t> empty{};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, empty, 0).ok());
}

// 场景: max_active_queries 为 0
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsZeroMaxActiveQueries) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.max_active_queries = 0;
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, kCpus, 0).ok());
}

// 场景: --urma-device 与 --urma-device-map 同时设置
// 预期: InvalidArgument（互斥）
TEST(ConfigGuard, RejectsMutuallyExclusiveDeviceOptions) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.urma_device = "udma0";
    c.urma_device_map.emplace(0, "udma1");
    auto result = ResolveRuntimeConfig(c, meta, 2, kCpus, 0);
    UB_REQUIRE_FALSE(result.ok());
    UB_REQUIRE_EQ(result.status().code(), StatusCode::kInvalidArgument);
}

// 场景: allowed_cpus 含重复项
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsDuplicateAllowedCpus) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    const std::array<std::uint32_t, 4> duplicated{0, 1, 1, 2};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, duplicated, 0).ok());
}

// 场景: 配置 urma_device_map 但亲和性覆盖多个 NUMA 节点
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsDeviceMapCoveringMultipleNumaNodes) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.urma_device_map.emplace(0, "udma0");
    const std::array<std::uint32_t, 2> two_nodes{0, 1};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, kCpus, 0, two_nodes).ok());
}

// 场景: urma_device_map 缺少当前 NUMA 节点条目
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsDeviceMapWithoutLocalNumaEntry) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.urma_device_map.emplace(0, "udma0");
    const std::array<std::uint32_t, 1> node_one{1};
    auto result = ResolveRuntimeConfig(c, meta, 2, kCpus, 0, node_one);
    UB_REQUIRE_FALSE(result.ok());
    UB_REQUIRE_EQ(result.status().code(), StatusCode::kInvalidArgument);
}

// 场景: urma_device_map 命中当前 NUMA 节点
// 预期: 解析成功，设备取自映射表
TEST(ConfigGuard, AcceptsDeviceMapForLocalNumaNode) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.urma_device_map.emplace(0, "udma0");
    const std::array<std::uint32_t, 1> node_zero{0};
    auto result = ResolveRuntimeConfig(c, meta, 2, kCpus, 0, node_zero);
    UB_REQUIRE_TRUE(result.ok());
    UB_REQUIRE_EQ(result.value().urma_device, std::string("udma0"));
}

// 场景: 多 rank 时 distance worker 数超过远端请求槽位
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsDistanceWorkersExceedingRemoteSlots) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    c.request_ring_depth = 1;
    c.distance_workers = {false, 64};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, kCpus, 0).ok());
}

// 场景: CPU 数量过少，非搜索线程已占满
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsTooFewCpusForNonSearchThreads) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    const std::array<std::uint32_t, 2> tiny{0, 1};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, meta, 2, tiny, 0).ok());
}

// 场景: 合法配置
// 预期: 解析成功且通信线程数大于 0
TEST(ConfigGuard, AcceptsBaselineConfiguration) {
    auto meta = MakeMeta();
    auto c = MakeConfig();
    auto result = ResolveRuntimeConfig(c, meta, 2, kCpus, 0);
    UB_REQUIRE_TRUE(result.ok());
    UB_REQUIRE_TRUE(result.value().read_progress_threads > 0U);
    UB_REQUIRE_TRUE(result.value().rpc_progress_threads > 0U);
}
// 场景: 每 lane JFS 数显式为 0
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsZeroJfsPerLane) {
    auto c = MakeConfig();
    c.request_jfs_per_rpc_lane = 0;
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, MakeMeta(), 2, kCpus, 0).ok());
    auto d = MakeConfig();
    d.response_jfs_per_rpc_lane = 0;
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(d, MakeMeta(), 2, kCpus, 0).ok());
}

// 场景: JFS 深度与每 lane 数相乘溢出 uint32
// 预期: OutOfRange
TEST(ConfigGuard, RejectsJfsDepthOverflow) {
    auto c = MakeConfig();
    c.request_jfs_depth = {false, 0x10000U};
    c.request_jfs_per_rpc_lane = 0x10000U;
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, MakeMeta(), 2, kCpus, 0).ok());
}

// 场景: request RFS 深度按 world-1 自动放大后溢出
// 预期: OutOfRange
TEST(ConfigGuard, RejectsAutomaticRequestJfsOverflow) {
    auto c = MakeConfig();
    c.request_ring_depth = 0xFFFFFFFFU;
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, MakeMeta(8), 8, kCpus, 0).ok());
}

// 场景: 显式 ef-search 小于 topk
// 预期: InvalidArgument
TEST(ConfigGuard, RejectsEfSearchBelowTopk) {
    auto c = MakeConfig();
    c.topk = 5;
    c.ef_search = {false, 3};
    UB_REQUIRE_FALSE(ResolveRuntimeConfig(c, MakeMeta(), 2, kCpus, 0).ok());
}

// 场景: RPC 内存规划在各种规模下的伸缩与溢出
// 预期: 合法规模成功，极端规模报错
TEST(ConfigGuard, BuildRpcMemoryPlanScales) {
    UB_REQUIRE_TRUE(BuildRpcMemoryPlan(1, 1, 8, 8, 4096, 4096).ok());
    UB_REQUIRE_FALSE(BuildRpcMemoryPlan(0, 0, 0, 0, 0, 0).ok());
}

// 场景: 由有效运行配置生成规范化配置
// 预期: 成功并保留关键字段
TEST(ConfigGuard, BuildsCanonicalConfigFromEffective) {
    auto c = MakeConfig();
    auto eff = ResolveRuntimeConfig(c, MakeMeta(), 2, kCpus, 0);
    UB_REQUIRE_TRUE(eff.ok());
    auto canon = BuildCanonicalRuntimeConfig(c, eff.value());
    UB_REQUIRE_TRUE(canon.ok());
}
